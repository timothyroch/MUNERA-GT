#!/usr/bin/env python3
"""
Resolve the remaining Montréal wastewater-overflow site locations by applying a
small, explicit, authoritative override table and revalidating every mapped
point against the 540 benchmark census tracts.

This stage does not search the web, geocode names, infer coordinates, or modify
raw source files. It only accepts reviewed coordinates whose provenance is
recorded in ``site_location_overrides.csv``.

Required override columns
-------------------------
site_no
    Annual overflow ``Site No`` value, for example ``3350-12D``.
longitude
    WGS84 longitude (EPSG:4326).
latitude
    WGS84 latitude (EPSG:4326).
source_url
    Authoritative source URL supporting the coordinate.
evidence_note
    Concise explanation of how the source proves the location.

Optional override columns
-------------------------
source_title, authority, source_date, retrieved_at, location_name, notes

Normal outputs
--------------
output_dir/
    remaining_site_location_resolution_audit.csv
    overflow_site_mapping_resolved.csv
    overflow_site_mapping_resolved.gpkg
    applied_site_location_overrides.csv
    unresolved_overflow_sites_after_overrides.csv
    spatial_resolution_summary.json
    spatial_resolution_report.md

Readiness criterion
-------------------
By default, the stage passes only when every site with positive overflow
minutes in the annual file has exactly one benchmark tract and 100% of overflow
duration is spatially assignable. Inactive unresolved sites are retained and
reported. Pass ``--require-all-sites`` to require every site, active or not, to
be spatially resolved.

Template mode
-------------
Use ``--write-override-template`` to create a template populated with the
currently unresolved sites and exit without applying overrides.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

SCRIPT_VERSION = "3.2.0"
AUDIT_FILENAME = "remaining_site_location_resolution_audit.csv"
OVERRIDE_REQUIRED_COLUMNS = [
    "site_no",
    "longitude",
    "latitude",
    "source_url",
    "evidence_note",
]
OVERRIDE_OPTIONAL_COLUMNS = [
    "source_title",
    "authority",
    "source_date",
    "retrieved_at",
    "location_name",
    "notes",
]


@dataclass(frozen=True)
class AuditRow:
    section: str
    record_type: str
    source_path: str = ""
    item: str = ""
    field: str = ""
    value: Any = ""
    status: str = ""
    severity: str = ""
    details: Mapping[str, Any] | None = None

    def csv_values(self) -> list[str]:
        details_json = json.dumps(
            dict(self.details or {}),
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        value = "" if self.value is None else str(self.value)
        return [
            self.section,
            self.record_type,
            self.source_path,
            self.item,
            self.field,
            value,
            self.status,
            self.severity,
            details_json,
        ]


def text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def canonical_column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", text(value).casefold())


def canonical_site_no(value: Any) -> str:
    """Normalize formatting while preserving the municipal site-number meaning."""
    raw = text(value).upper().replace(" ", "")
    match = re.fullmatch(r"0*(\d+)[-_/]0*(\d+)([A-Z]+)", raw)
    if not match:
        return raw
    base = int(match.group(1))
    suffix = int(match.group(2))
    letters = match.group(3)
    return f"{base:04d}-{suffix:02d}{letters}"


def resolve_column(
    columns: Sequence[str], aliases: Sequence[str], required: bool = True
) -> str | None:
    by_key = {canonical_column(column): column for column in columns}
    for alias in aliases:
        key = canonical_column(alias)
        if key in by_key:
            return by_key[key]
    if required:
        raise KeyError(
            f"None of the expected columns {list(aliases)} were found. "
            f"Available columns: {list(columns)}"
        )
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv_flexible(path: Path) -> tuple[pd.DataFrame, str, str]:
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1"]
    errors: list[str] = []
    for encoding in encodings:
        try:
            frame = pd.read_csv(
                path,
                dtype=str,
                encoding=encoding,
                sep=None,
                engine="python",
                keep_default_na=False,
            )
            frame.columns = [text(column) for column in frame.columns]
            with path.open("r", encoding=encoding, newline="") as handle:
                sample = handle.read(65536)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = "unknown"
            return frame, encoding, delimiter
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{encoding}: {exc}")
    raise RuntimeError(f"Could not read CSV {path}. Attempts: {' | '.join(errors)}")


def parse_numeric(series: pd.Series, field_name: str) -> pd.Series:
    raw = series.map(text)

    def normalize_one(value: str) -> str:
        if not value:
            return ""
        compact = value.replace(" ", "")
        if "," in compact and "." not in compact:
            compact = compact.replace(",", ".")
        return compact

    normalized = raw.map(normalize_one)
    parsed = pd.to_numeric(normalized, errors="coerce")
    invalid = raw.ne("") & parsed.isna()
    if invalid.any():
        examples = raw.loc[invalid].drop_duplicates().head(10).tolist()
        raise ValueError(
            f"Column {field_name!r} contains {int(invalid.sum())} nonnumeric values. "
            f"Examples: {examples}"
        )
    return parsed


def normalize_join_id(series: pd.Series) -> pd.Series:
    def one(value: Any) -> str:
        raw = text(value)
        if re.fullmatch(r"\d+\.0+", raw):
            return raw.split(".")[0]
        return raw

    return series.map(one)


def load_benchmark_tracts(
    benchmark_path: Path,
    geometry_path: Path,
    benchmark_id_column: str,
    geometry_id_column: str,
    expected_tract_count: int,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    benchmark = pd.read_parquet(benchmark_path)
    geometries = gpd.read_parquet(geometry_path)

    if benchmark_id_column not in benchmark.columns:
        raise KeyError(f"Benchmark ID column {benchmark_id_column!r} not found.")
    if geometry_id_column not in geometries.columns:
        raise KeyError(f"Geometry ID column {geometry_id_column!r} not found.")
    if geometries.crs is None:
        raise RuntimeError("Census-tract geometry table has no CRS.")

    benchmark_ids = normalize_join_id(benchmark[benchmark_id_column])
    if benchmark_ids.eq("").any() or benchmark_ids.isna().any():
        raise RuntimeError("Benchmark contains blank/null tract identifiers.")
    if benchmark_ids.duplicated().any():
        duplicates = benchmark_ids.loc[benchmark_ids.duplicated(keep=False)].unique()
        raise RuntimeError(
            f"Benchmark tract identifiers are not unique. Examples: {duplicates[:10].tolist()}"
        )
    if len(benchmark_ids) != expected_tract_count:
        raise RuntimeError(
            f"Expected {expected_tract_count} benchmark tracts, found {len(benchmark_ids)}."
        )

    geometries = geometries.copy()
    geometries["_geometry_join_id"] = normalize_join_id(geometries[geometry_id_column])
    selected = geometries.loc[
        geometries["_geometry_join_id"].isin(set(benchmark_ids))
    ].copy()
    if selected["_geometry_join_id"].duplicated().any():
        duplicates = selected.loc[
            selected["_geometry_join_id"].duplicated(keep=False), "_geometry_join_id"
        ].unique()
        raise RuntimeError(
            f"Duplicate tract geometries detected. Examples: {duplicates[:10].tolist()}"
        )

    missing = sorted(set(benchmark_ids) - set(selected["_geometry_join_id"]))
    if missing:
        raise RuntimeError(
            f"{len(missing)} benchmark tracts lack geometry. Examples: {missing[:10]}"
        )
    if len(selected) != expected_tract_count:
        raise RuntimeError(
            f"Expected {expected_tract_count} selected tract geometries, "
            f"found {len(selected)}."
        )

    selected = selected.rename(columns={"_geometry_join_id": "benchmark_zone_id"})
    return selected[["benchmark_zone_id", "geometry"]].copy(), benchmark


def build_annual_activity(annual: pd.DataFrame) -> pd.DataFrame:
    site_col = resolve_column(annual.columns, ["Site No"])
    duration_col = resolve_column(annual.columns, ["Surverses Durée", "Surverse Durée"])
    date_col = resolve_column(annual.columns, ["Date"], required=False)

    work = annual.copy()
    work["site_no"] = work[site_col].map(canonical_site_no)
    if work["site_no"].eq("").any():
        raise RuntimeError("Annual file contains blank Site No values.")

    work["duration_minutes"] = parse_numeric(work[duration_col], duration_col).fillna(0.0)
    if (work["duration_minutes"] < 0).any():
        raise RuntimeError("Annual file contains negative overflow duration values.")

    if date_col:
        work["_date"] = pd.to_datetime(work[date_col], errors="coerce")
        invalid_dates = work[date_col].map(text).ne("") & work["_date"].isna()
        if invalid_dates.any():
            raise RuntimeError(
                f"Annual file contains {int(invalid_dates.sum())} invalid dates."
            )
    else:
        work["_date"] = pd.NaT

    grouped = (
        work.groupby("site_no", sort=True)
        .agg(
            annual_observation_count=("site_no", "size"),
            positive_duration_row_count=(
                "duration_minutes",
                lambda values: int((values > 0).sum()),
            ),
            total_overflow_duration_minutes=("duration_minutes", "sum"),
            max_daily_overflow_duration_minutes=("duration_minutes", "max"),
            min_date=("_date", "min"),
            max_date=("_date", "max"),
        )
        .reset_index()
    )
    return grouped


def prepare_mapping(mapping: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    site_col = resolve_column(mapping.columns, ["site_no", "Site No"])
    mapping = mapping.copy()
    mapping["site_no"] = mapping[site_col].map(canonical_site_no)
    if mapping["site_no"].eq("").any():
        raise RuntimeError("Existing mapping contains blank site numbers.")
    if mapping["site_no"].duplicated().any():
        duplicates = mapping.loc[
            mapping["site_no"].duplicated(keep=False), "site_no"
        ].unique()
        raise RuntimeError(
            f"Existing mapping is not one row per site. Examples: {duplicates[:10].tolist()}"
        )

    activity_sites = set(activity["site_no"])
    mapping_sites = set(mapping["site_no"])
    missing = sorted(activity_sites - mapping_sites)
    extra = sorted(mapping_sites - activity_sites)
    if missing:
        raise RuntimeError(
            f"Existing mapping lacks {len(missing)} annual sites. Examples: {missing[:10]}"
        )
    if extra:
        raise RuntimeError(
            f"Existing mapping contains {len(extra)} sites absent from the annual file. "
            f"Examples: {extra[:10]}"
        )

    activity_columns = [
        "annual_observation_count",
        "positive_duration_row_count",
        "total_overflow_duration_minutes",
        "max_daily_overflow_duration_minutes",
        "min_date",
        "max_date",
    ]
    mapping = mapping.drop(columns=[c for c in activity_columns if c in mapping.columns])
    mapping = mapping.merge(activity, on="site_no", how="left", validate="one_to_one")

    for column in ["longitude", "latitude"]:
        if column not in mapping.columns:
            mapping[column] = np.nan
        mapping[column] = pd.to_numeric(mapping[column], errors="coerce")

    if "final_status" not in mapping.columns:
        mapping["final_status"] = "review"
    mapping["final_status"] = mapping["final_status"].map(text)
    return mapping


def prepare_overrides(
    overrides: pd.DataFrame,
    mapping: pd.DataFrame,
    allow_ready_overrides: bool,
) -> pd.DataFrame:
    overrides = overrides.copy()
    missing_columns = [
        column for column in OVERRIDE_REQUIRED_COLUMNS if column not in overrides.columns
    ]
    if missing_columns:
        raise KeyError(
            f"Override table is missing required columns: {missing_columns}. "
            f"Required: {OVERRIDE_REQUIRED_COLUMNS}"
        )

    for column in OVERRIDE_OPTIONAL_COLUMNS:
        if column not in overrides.columns:
            overrides[column] = ""

    overrides["site_no"] = overrides["site_no"].map(canonical_site_no)
    if overrides["site_no"].eq("").any():
        raise RuntimeError("Override table contains blank site numbers.")
    if overrides["site_no"].duplicated().any():
        duplicates = overrides.loc[
            overrides["site_no"].duplicated(keep=False), "site_no"
        ].unique()
        raise RuntimeError(
            f"Override table contains duplicate site numbers: {duplicates.tolist()}"
        )

    mapping_by_site = mapping.set_index("site_no", drop=False)
    unknown = sorted(set(overrides["site_no"]) - set(mapping_by_site.index))
    if unknown:
        raise RuntimeError(
            f"Override table references sites absent from the mapping: {unknown}"
        )

    overrides["longitude"] = parse_numeric(overrides["longitude"], "longitude")
    overrides["latitude"] = parse_numeric(overrides["latitude"], "latitude")
    if overrides[["longitude", "latitude"]].isna().any().any():
        raise RuntimeError("Every override must contain longitude and latitude.")
    if not overrides["longitude"].between(-180, 180).all():
        raise RuntimeError("Override longitudes must be between -180 and 180.")
    if not overrides["latitude"].between(-90, 90).all():
        raise RuntimeError("Override latitudes must be between -90 and 90.")

    for column in ["source_url", "evidence_note"]:
        blank = overrides[column].map(text).eq("")
        if blank.any():
            sites = overrides.loc[blank, "site_no"].tolist()
            raise RuntimeError(f"Overrides for {sites} have blank {column} values.")

    invalid_url = ~overrides["source_url"].map(text).str.match(r"^https?://", na=False)
    if invalid_url.any():
        sites = overrides.loc[invalid_url, "site_no"].tolist()
        raise RuntimeError(
            f"Overrides for {sites} must contain an http(s) provenance URL."
        )

    if not allow_ready_overrides:
        ready_sites = set(mapping.loc[mapping["final_status"] == "ready", "site_no"])
        forbidden = sorted(set(overrides["site_no"]) & ready_sites)
        if forbidden:
            raise RuntimeError(
                "Overrides may only resolve previously unresolved sites unless "
                f"--allow-ready-overrides is supplied. Ready sites requested: {forbidden}"
            )

    return overrides


def assign_points_to_tracts(
    sites: pd.DataFrame,
    tracts: gpd.GeoDataFrame,
) -> pd.DataFrame:
    usable = sites.loc[
        sites["longitude"].notna() & sites["latitude"].notna(),
        ["site_no", "longitude", "latitude"],
    ].copy()
    if usable.empty:
        return pd.DataFrame(
            columns=[
                "site_no",
                "recomputed_tract_assignment_status",
                "recomputed_benchmark_zone_id",
                "recomputed_intersecting_tract_count",
                "recomputed_intersecting_tracts",
            ]
        )

    points = gpd.GeoDataFrame(
        usable,
        geometry=[Point(xy) for xy in zip(usable["longitude"], usable["latitude"])],
        crs="EPSG:4326",
    ).to_crs(tracts.crs)

    joined = gpd.sjoin(
        points,
        tracts[["benchmark_zone_id", "geometry"]],
        how="left",
        predicate="intersects",
    )

    records: list[dict[str, Any]] = []
    for site_no, group in joined.groupby("site_no", sort=False):
        zones = sorted({text(value) for value in group["benchmark_zone_id"] if text(value)})
        if len(zones) == 1:
            status = "assigned"
            zone_id = zones[0]
        elif len(zones) == 0:
            status = "outside_benchmark_tracts"
            zone_id = ""
        else:
            status = "boundary_ambiguous"
            zone_id = ""
        records.append(
            {
                "site_no": site_no,
                "recomputed_tract_assignment_status": status,
                "recomputed_benchmark_zone_id": zone_id,
                "recomputed_intersecting_tract_count": len(zones),
                "recomputed_intersecting_tracts": "|".join(zones),
            }
        )
    return pd.DataFrame.from_records(records)


def apply_overrides(mapping: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    resolved = mapping.copy()

    # CSV inputs are intentionally read as strings. Recent pandas versions may
    # keep those columns in a strict string extension dtype, which rejects
    # integer/float assignments. Normalize every column mutated below first.
    float_columns = ["longitude", "latitude", "point_match_score"]
    for column in float_columns:
        if column not in resolved.columns:
            resolved[column] = np.nan
        resolved[column] = pd.to_numeric(
            resolved[column], errors="coerce"
        ).astype("Float64")

    integer_columns = [
        "candidate_count",
        "candidate_geometry_count",
        "intersecting_benchmark_tract_count",
    ]
    for column in integer_columns:
        if column not in resolved.columns:
            resolved[column] = 0
        resolved[column] = (
            pd.to_numeric(resolved[column], errors="coerce")
            .fillna(0)
            .astype("Int64")
        )

    mutable_text_columns = [
        "point_match_status",
        "point_match_method",
        "candidate_id",
        "spatial_source",
        "spatial_identifier_column",
        "spatial_identifier_value",
        "spatial_name",
        "tract_assignment_status",
        "benchmark_zone_id",
        "intersecting_benchmark_tracts",
        "final_status",
    ]
    for column in mutable_text_columns:
        if column not in resolved.columns:
            resolved[column] = ""
        resolved[column] = resolved[column].astype(object)

    override_by_site = overrides.set_index("site_no", drop=False)

    provenance_columns = {
        "override_applied": False,
        "override_source_url": "",
        "override_evidence_note": "",
        "override_source_title": "",
        "override_authority": "",
        "override_source_date": "",
        "override_retrieved_at": "",
        "override_notes": "",
    }
    for column, default in provenance_columns.items():
        if column not in resolved.columns:
            resolved[column] = default

    for index, row in resolved.iterrows():
        site_no = row["site_no"]
        if site_no not in override_by_site.index:
            continue
        override = override_by_site.loc[site_no]
        resolved.at[index, "longitude"] = float(override["longitude"])
        resolved.at[index, "latitude"] = float(override["latitude"])
        resolved.at[index, "point_match_status"] = "matched"
        resolved.at[index, "point_match_method"] = "authoritative_location_override"
        resolved.at[index, "point_match_score"] = np.nan
        resolved.at[index, "candidate_count"] = 1
        resolved.at[index, "candidate_geometry_count"] = 1
        resolved.at[index, "candidate_id"] = f"override:{site_no}"
        resolved.at[index, "spatial_source"] = "site_location_overrides.csv"
        resolved.at[index, "spatial_identifier_column"] = "site_no"
        resolved.at[index, "spatial_identifier_value"] = site_no
        resolved.at[index, "spatial_name"] = (
            text(override["location_name"])
            or text(row.get("site_name", ""))
            or site_no
        )
        resolved.at[index, "tract_assignment_status"] = "pending_revalidation"
        resolved.at[index, "benchmark_zone_id"] = ""
        resolved.at[index, "intersecting_benchmark_tract_count"] = 0
        resolved.at[index, "intersecting_benchmark_tracts"] = ""
        resolved.at[index, "final_status"] = "pending_override_revalidation"
        resolved.at[index, "override_applied"] = True
        resolved.at[index, "override_source_url"] = text(override["source_url"])
        resolved.at[index, "override_evidence_note"] = text(override["evidence_note"])
        resolved.at[index, "override_source_title"] = text(override["source_title"])
        resolved.at[index, "override_authority"] = text(override["authority"])
        resolved.at[index, "override_source_date"] = text(override["source_date"])
        resolved.at[index, "override_retrieved_at"] = text(override["retrieved_at"])
        resolved.at[index, "override_notes"] = text(override["notes"])

    return resolved


def finalize_spatial_assignments(
    mapping: pd.DataFrame,
    assignments: pd.DataFrame,
) -> pd.DataFrame:
    resolved = mapping.merge(assignments, on="site_no", how="left", validate="one_to_one")

    has_coords = resolved["longitude"].notna() & resolved["latitude"].notna()
    resolved["tract_assignment_status"] = np.where(
        has_coords,
        resolved["recomputed_tract_assignment_status"].fillna("outside_benchmark_tracts"),
        "not_applicable",
    )
    resolved["benchmark_zone_id"] = np.where(
        resolved["tract_assignment_status"] == "assigned",
        resolved["recomputed_benchmark_zone_id"].fillna(""),
        "",
    )
    resolved["intersecting_benchmark_tract_count"] = np.where(
        has_coords,
        resolved["recomputed_intersecting_tract_count"].fillna(0).astype(int),
        0,
    )
    resolved["intersecting_benchmark_tracts"] = np.where(
        has_coords,
        resolved["recomputed_intersecting_tracts"].fillna(""),
        "",
    )

    resolved["final_status"] = np.select(
        [
            has_coords & (resolved["tract_assignment_status"] == "assigned"),
            has_coords & (resolved["tract_assignment_status"] == "boundary_ambiguous"),
            has_coords & (resolved["tract_assignment_status"] == "outside_benchmark_tracts"),
            ~has_coords,
        ],
        [
            "ready",
            "ambiguous_tract_boundary",
            "point_outside_benchmark",
            "unresolved_location",
        ],
        default="review",
    )

    drop_columns = [
        "recomputed_tract_assignment_status",
        "recomputed_benchmark_zone_id",
        "recomputed_intersecting_tract_count",
        "recomputed_intersecting_tracts",
    ]
    return resolved.drop(columns=[c for c in drop_columns if c in resolved.columns])


def compare_original_ready_assignments(
    original: pd.DataFrame,
    resolved: pd.DataFrame,
    overridden_sites: set[str],
) -> pd.DataFrame:
    original_columns = original[["site_no"]].copy()
    original_columns["original_final_status"] = original.get("final_status", "").map(text)
    original_columns["original_benchmark_zone_id"] = original.get(
        "benchmark_zone_id", ""
    ).map(text)
    comparison = original_columns.merge(
        resolved[["site_no", "final_status", "benchmark_zone_id"]],
        on="site_no",
        how="left",
        validate="one_to_one",
    )
    stable_scope = (
        comparison["original_final_status"].eq("ready")
        & ~comparison["site_no"].isin(overridden_sites)
    )
    comparison["assignment_changed"] = stable_scope & (
        ~comparison["final_status"].eq("ready")
        | comparison["benchmark_zone_id"].map(text).ne(
            comparison["original_benchmark_zone_id"]
        )
    )
    return comparison


def write_override_template(path: Path, mapping: pd.DataFrame) -> None:
    unresolved = mapping.loc[mapping["final_status"] != "ready"].copy()
    columns = [
        "site_no",
        "site_name",
        "positive_duration_row_count",
        "total_overflow_duration_minutes",
        "longitude",
        "latitude",
        "source_url",
        "evidence_note",
        "source_title",
        "authority",
        "source_date",
        "retrieved_at",
        "location_name",
        "notes",
    ]
    for column in columns:
        if column not in unresolved.columns:
            unresolved[column] = ""
    unresolved["longitude"] = ""
    unresolved["latitude"] = ""
    unresolved["source_url"] = ""
    unresolved["evidence_note"] = ""
    unresolved["source_title"] = ""
    unresolved["authority"] = ""
    unresolved["source_date"] = ""
    unresolved["retrieved_at"] = ""
    unresolved["location_name"] = ""
    unresolved["notes"] = ""
    unresolved[columns].sort_values("site_no").to_csv(path, index=False)


def write_audit(path: Path, rows: Iterable[AuditRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "section",
                "record_type",
                "source_path",
                "item",
                "field",
                "value",
                "status",
                "severity",
                "details_json",
            ]
        )
        for row in rows:
            writer.writerow(row.csv_values())


def add_file_audit(
    rows: list[AuditRow],
    path: Path,
    frame: pd.DataFrame | gpd.GeoDataFrame,
    encoding: str = "",
    delimiter: str = "",
) -> None:
    rows.extend(
        [
            AuditRow("source", "file", str(path), path.name, "size_bytes", path.stat().st_size, "pass"),
            AuditRow("source", "file", str(path), path.name, "sha256", sha256_file(path), "pass"),
            AuditRow("source", "schema", str(path), path.name, "row_count", len(frame), "pass"),
            AuditRow(
                "source",
                "schema",
                str(path),
                path.name,
                "columns",
                "|".join(str(column) for column in frame.columns),
                "pass",
                details={"column_count": len(frame.columns)},
            ),
        ]
    )
    if encoding:
        rows.append(AuditRow("source", "file", str(path), path.name, "encoding", encoding, "pass"))
    if delimiter:
        rows.append(AuditRow("source", "file", str(path), path.name, "delimiter", repr(delimiter), "pass"))


def safe_json_number(value: float) -> float | None:
    return value if math.isfinite(value) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annual-csv", type=Path, required=True)
    parser.add_argument("--existing-site-mapping", type=Path, required=True)
    parser.add_argument("--site-location-overrides", type=Path)
    parser.add_argument("--benchmark-table", type=Path, required=True)
    parser.add_argument("--tract-geometries", type=Path, required=True)
    parser.add_argument("--benchmark-id-column", default="zone_id")
    parser.add_argument("--geometry-id-column", default="unit_id")
    parser.add_argument("--expected-tract-count", type=int, default=540)
    parser.add_argument("--expected-site-count", type=int, default=None)
    parser.add_argument("--expected-active-site-count", type=int, default=None)
    parser.add_argument(
        "--minimum-duration-coverage",
        type=float,
        default=1.0,
        help="Minimum fraction of annual overflow duration that must be spatially assigned.",
    )
    parser.add_argument(
        "--maximum-active-unresolved-sites",
        type=int,
        default=0,
        help="Maximum number of active sites allowed to remain unresolved.",
    )
    parser.add_argument("--require-all-sites", action="store_true")
    parser.add_argument("--allow-ready-overrides", action="store_true")
    parser.add_argument("--write-override-template", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.minimum_duration_coverage <= 1.0:
        parser.error("--minimum-duration-coverage must be between 0 and 1.")
    if args.maximum_active_unresolved_sites < 0:
        parser.error("--maximum-active-unresolved-sites must be nonnegative.")

    required_paths = [
        args.annual_csv,
        args.existing_site_mapping,
        args.benchmark_table,
        args.tract_geometries,
    ]
    if not args.write_override_template:
        if args.site_location_overrides is None:
            parser.error(
                "--site-location-overrides is required unless "
                "--write-override-template is used."
            )
        required_paths.append(args.site_location_overrides)

    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required input files: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running remaining site-location resolution v{SCRIPT_VERSION}")

    annual, annual_encoding, annual_delimiter = read_csv_flexible(args.annual_csv)
    mapping_raw, mapping_encoding, mapping_delimiter = read_csv_flexible(
        args.existing_site_mapping
    )
    activity = build_annual_activity(annual)
    mapping = prepare_mapping(mapping_raw, activity)

    if args.expected_site_count is not None and len(mapping) != args.expected_site_count:
        raise RuntimeError(
            f"Expected {args.expected_site_count} annual sites, found {len(mapping)}."
        )

    active_site_count = int((mapping["total_overflow_duration_minutes"] > 0).sum())
    if (
        args.expected_active_site_count is not None
        and active_site_count != args.expected_active_site_count
    ):
        raise RuntimeError(
            f"Expected {args.expected_active_site_count} active sites, "
            f"found {active_site_count}."
        )

    if args.write_override_template:
        template_path = args.output_dir / "site_location_overrides_template.csv"
        write_override_template(template_path, mapping)
        print(f"Wrote override template: {template_path}")
        return 0

    assert args.site_location_overrides is not None
    overrides_raw, overrides_encoding, overrides_delimiter = read_csv_flexible(
        args.site_location_overrides
    )
    overrides = prepare_overrides(
        overrides_raw,
        mapping,
        allow_ready_overrides=args.allow_ready_overrides,
    )

    tracts, benchmark = load_benchmark_tracts(
        args.benchmark_table,
        args.tract_geometries,
        args.benchmark_id_column,
        args.geometry_id_column,
        args.expected_tract_count,
    )

    original_mapping = mapping.copy()
    resolved = apply_overrides(mapping, overrides)
    assignments = assign_points_to_tracts(resolved, tracts)
    resolved = finalize_spatial_assignments(resolved, assignments)

    comparison = compare_original_ready_assignments(
        original_mapping,
        resolved,
        overridden_sites=set(overrides["site_no"]),
    )
    changed_existing_assignments = comparison.loc[
        comparison["assignment_changed"]
    ].copy()

    total_sites = len(resolved)
    active_mask = resolved["total_overflow_duration_minutes"].fillna(0).astype(float) > 0
    ready_mask = resolved["final_status"] == "ready"
    active_sites = int(active_mask.sum())
    active_ready_sites = int((active_mask & ready_mask).sum())
    total_duration = float(
        resolved["total_overflow_duration_minutes"].fillna(0).astype(float).sum()
    )
    ready_duration = float(
        resolved.loc[ready_mask, "total_overflow_duration_minutes"]
        .fillna(0)
        .astype(float)
        .sum()
    )
    duration_coverage = ready_duration / total_duration if total_duration > 0 else 1.0
    unresolved = resolved.loc[~ready_mask].copy()
    active_unresolved = unresolved.loc[
        unresolved["total_overflow_duration_minutes"].fillna(0).astype(float) > 0
    ].copy()
    override_ready_count = int(
        (resolved["override_applied"].fillna(False).astype(bool) & ready_mask).sum()
    )
    override_failed_count = int(
        (resolved["override_applied"].fillna(False).astype(bool) & ~ready_mask).sum()
    )
    outside_count = int((resolved["final_status"] == "point_outside_benchmark").sum())
    boundary_count = int((resolved["final_status"] == "ambiguous_tract_boundary").sum())

    strict_active_complete = active_ready_sites == active_sites and math.isclose(
        duration_coverage, 1.0, rel_tol=0.0, abs_tol=1e-12
    )
    coverage_requirement_met = (
        duration_coverage + 1e-12 >= args.minimum_duration_coverage
    )
    unresolved_site_requirement_met = (
        len(active_unresolved) <= args.maximum_active_unresolved_sites
    )
    active_policy_met = (
        coverage_requirement_met and unresolved_site_requirement_met
    )
    all_sites_complete = int(ready_mask.sum()) == total_sites
    ready_for_aggregation = (
        active_policy_met
        and override_failed_count == 0
        and len(changed_existing_assignments) == 0
        and (all_sites_complete if args.require_all_sites else True)
    )

    audit: list[AuditRow] = [
        AuditRow(
            "run",
            "script_metadata",
            item="remaining_site_location_resolution",
            field="script_version",
            value=SCRIPT_VERSION,
        ),
        AuditRow(
            "run",
            "script_metadata",
            item="remaining_site_location_resolution",
            field="coordinate_crs",
            value="EPSG:4326",
        ),
        AuditRow(
            "run",
            "script_metadata",
            item="remaining_site_location_resolution",
            field="readiness_policy",
            value=(
                "all_sites"
                if args.require_all_sites
                else (
                    f"minimum_duration_coverage={args.minimum_duration_coverage};"
                    f"maximum_active_unresolved_sites={args.maximum_active_unresolved_sites}"
                )
            ),
        ),
    ]
    add_file_audit(audit, args.annual_csv, annual, annual_encoding, annual_delimiter)
    add_file_audit(
        audit,
        args.existing_site_mapping,
        mapping_raw,
        mapping_encoding,
        mapping_delimiter,
    )
    add_file_audit(
        audit,
        args.site_location_overrides,
        overrides_raw,
        overrides_encoding,
        overrides_delimiter,
    )
    audit.extend(
        [
            AuditRow("benchmark", "alignment", str(args.benchmark_table), "tracts", "benchmark_row_count", len(benchmark), "pass"),
            AuditRow("benchmark", "alignment", str(args.tract_geometries), "tracts", "selected_geometry_count", len(tracts), "pass"),
            AuditRow("sites", "summary", str(args.annual_csv), "annual_sites", "site_count", total_sites, "pass"),
            AuditRow("sites", "summary", str(args.annual_csv), "annual_sites", "active_site_count", active_sites, "pass"),
            AuditRow("overrides", "summary", str(args.site_location_overrides), "site_location_overrides", "override_row_count", len(overrides), "pass"),
            AuditRow(
                "overrides",
                "summary",
                str(args.site_location_overrides),
                "site_location_overrides",
                "override_ready_count",
                override_ready_count,
                "pass" if override_ready_count == len(overrides) else "blocked",
                "" if override_ready_count == len(overrides) else "error",
            ),
            AuditRow(
                "overrides",
                "summary",
                str(args.site_location_overrides),
                "site_location_overrides",
                "override_failed_count",
                override_failed_count,
                "pass" if override_failed_count == 0 else "blocked",
                "" if override_failed_count == 0 else "error",
            ),
            AuditRow(
                "revalidation",
                "summary",
                str(args.existing_site_mapping),
                "existing_ready_sites",
                "changed_assignment_count",
                len(changed_existing_assignments),
                "pass" if len(changed_existing_assignments) == 0 else "blocked",
                "" if len(changed_existing_assignments) == 0 else "error",
                details={
                    "examples": changed_existing_assignments.head(10).to_dict(orient="records")
                },
            ),
            AuditRow("resolution", "summary", item="all_sites", field="ready_site_count", value=int(ready_mask.sum()), status="pass" if all_sites_complete else "review", severity="" if all_sites_complete else "warning"),
            AuditRow("resolution", "summary", item="all_sites", field="unresolved_site_count", value=len(unresolved), status="pass" if len(unresolved) == 0 else "review", severity="" if len(unresolved) == 0 else "warning"),
            AuditRow(
                "resolution",
                "summary",
                item="active_sites",
                field="active_ready_site_count",
                value=active_ready_sites,
                status="pass" if unresolved_site_requirement_met else "blocked",
                severity="" if unresolved_site_requirement_met else "error",
            ),
            AuditRow(
                "resolution",
                "summary",
                item="active_sites",
                field="active_unresolved_site_count",
                value=len(active_unresolved),
                status="pass" if unresolved_site_requirement_met else "blocked",
                severity="" if unresolved_site_requirement_met else "error",
                details={
                    "sites": active_unresolved["site_no"].tolist(),
                    "maximum_allowed": args.maximum_active_unresolved_sites,
                },
            ),
            AuditRow("resolution", "summary", item="geometry", field="point_outside_benchmark_count", value=outside_count, status="pass" if outside_count == 0 else "blocked", severity="" if outside_count == 0 else "error"),
            AuditRow("resolution", "summary", item="geometry", field="boundary_ambiguous_count", value=boundary_count, status="pass" if boundary_count == 0 else "blocked", severity="" if boundary_count == 0 else "error"),
            AuditRow("activity_coverage", "summary", item="annual_overflow", field="total_duration_minutes", value=total_duration),
            AuditRow("activity_coverage", "summary", item="annual_overflow", field="spatially_assignable_duration_minutes", value=ready_duration),
            AuditRow(
                "activity_coverage",
                "summary",
                item="annual_overflow",
                field="spatially_assignable_duration_fraction",
                value=duration_coverage,
                status="pass" if coverage_requirement_met else "blocked",
                severity="" if coverage_requirement_met else "error",
                details={
                    "minimum_required": args.minimum_duration_coverage,
                    "strict_100_percent_complete": strict_active_complete,
                },
            ),
            AuditRow(
                "conclusion",
                "readiness",
                item="tract_month_aggregation",
                field="ready_for_tract_month_aggregation",
                value=ready_for_aggregation,
                status="pass" if ready_for_aggregation else "blocked",
                severity="" if ready_for_aggregation else "error",
                details={
                    "strict_active_sites_complete": strict_active_complete,
                    "active_policy_met": active_policy_met,
                    "minimum_duration_coverage": args.minimum_duration_coverage,
                    "maximum_active_unresolved_sites": args.maximum_active_unresolved_sites,
                    "all_sites_complete": all_sites_complete,
                    "require_all_sites": args.require_all_sites,
                    "override_failed_count": override_failed_count,
                    "changed_existing_assignment_count": len(changed_existing_assignments),
                },
            ),
        ]
    )

    for _, row in overrides.sort_values("site_no").iterrows():
        resolved_row = resolved.loc[resolved["site_no"] == row["site_no"]].iloc[0]
        audit.append(
            AuditRow(
                "override",
                "site",
                str(args.site_location_overrides),
                row["site_no"],
                "final_status",
                resolved_row["final_status"],
                "pass" if resolved_row["final_status"] == "ready" else "blocked",
                "" if resolved_row["final_status"] == "ready" else "error",
                details={
                    "longitude": safe_json_number(float(row["longitude"])),
                    "latitude": safe_json_number(float(row["latitude"])),
                    "benchmark_zone_id": text(resolved_row["benchmark_zone_id"]),
                    "source_url": text(row["source_url"]),
                    "evidence_note": text(row["evidence_note"]),
                },
            )
        )

    output_mapping = args.output_dir / "overflow_site_mapping_resolved.csv"
    resolved.sort_values("site_no").to_csv(output_mapping, index=False)

    applied_columns = [
        "site_no",
        "site_name",
        "longitude",
        "latitude",
        "benchmark_zone_id",
        "final_status",
        "override_source_url",
        "override_evidence_note",
        "override_source_title",
        "override_authority",
        "override_source_date",
        "override_retrieved_at",
        "override_notes",
    ]
    for column in applied_columns:
        if column not in resolved.columns:
            resolved[column] = ""
    resolved.loc[resolved["override_applied"].fillna(False).astype(bool), applied_columns].sort_values(
        "site_no"
    ).to_csv(args.output_dir / "applied_site_location_overrides.csv", index=False)

    unresolved.sort_values("site_no").to_csv(
        args.output_dir / "unresolved_overflow_sites_after_overrides.csv",
        index=False,
    )

    ready_points = resolved.loc[
        ready_mask,
        [
            "site_no",
            "site_name",
            "benchmark_zone_id",
            "longitude",
            "latitude",
            "override_applied",
        ],
    ].copy()
    ready_gdf = gpd.GeoDataFrame(
        ready_points,
        geometry=[
            Point(xy) for xy in zip(ready_points["longitude"], ready_points["latitude"])
        ],
        crs="EPSG:4326",
    )
    gpkg_path = args.output_dir / "overflow_site_mapping_resolved.gpkg"
    if gpkg_path.exists():
        gpkg_path.unlink()
    ready_gdf.to_file(gpkg_path, layer="overflow_sites", driver="GPKG")

    summary = {
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "site_count": total_sites,
        "ready_site_count": int(ready_mask.sum()),
        "unresolved_site_count": len(unresolved),
        "active_site_count": active_sites,
        "active_ready_site_count": active_ready_sites,
        "active_unresolved_site_count": len(active_unresolved),
        "active_unresolved_sites": active_unresolved["site_no"].tolist(),
        "override_row_count": len(overrides),
        "override_ready_count": override_ready_count,
        "override_failed_count": override_failed_count,
        "changed_existing_assignment_count": len(changed_existing_assignments),
        "total_duration_minutes": total_duration,
        "spatially_assignable_duration_minutes": ready_duration,
        "spatially_assignable_duration_fraction": duration_coverage,
        "require_all_sites": args.require_all_sites,
        "ready_for_tract_month_aggregation": ready_for_aggregation,
    }
    (args.output_dir / "spatial_resolution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    report_lines = [
        "# Remaining wastewater-overflow site-location resolution",
        "",
        f"- Script version: `{SCRIPT_VERSION}`",
        f"- Sites: **{total_sites}**",
        f"- Ready sites: **{int(ready_mask.sum())}**",
        f"- Active sites: **{active_sites}**",
        f"- Active sites ready: **{active_ready_sites}**",
        f"- Overrides supplied: **{len(overrides)}**",
        f"- Overrides resolved: **{override_ready_count}**",
        f"- Spatial duration coverage: **{duration_coverage:.12%}**",
        f"- Ready for tract-month aggregation: **{ready_for_aggregation}**",
        "",
    ]
    if not unresolved.empty:
        report_lines.extend(
            [
                "## Remaining unresolved sites",
                "",
                "| Site | Positive rows | Duration (minutes) | Status |",
                "|---|---:|---:|---|",
            ]
        )
        for _, row in unresolved.sort_values("site_no").iterrows():
            report_lines.append(
                f"| {row['site_no']} | {int(row['positive_duration_row_count'])} | "
                f"{float(row['total_overflow_duration_minutes']):.1f} | "
                f"{row['final_status']} |"
            )
        report_lines.append("")
    if not changed_existing_assignments.empty:
        report_lines.extend(
            [
                "## Existing assignments that changed during revalidation",
                "",
                changed_existing_assignments.to_markdown(index=False),
                "",
            ]
        )
    (args.output_dir / "spatial_resolution_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    write_audit(args.output_dir / AUDIT_FILENAME, audit)

    print(f"Wrote {output_mapping}")
    print(f"Wrote {args.output_dir / AUDIT_FILENAME}")
    print(
        "Readiness: "
        f"active {active_ready_sites}/{active_sites}, "
        f"duration coverage {duration_coverage:.12%}, "
        f"ready={ready_for_aggregation}"
    )
    return 0 if ready_for_aggregation else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
