#!/usr/bin/env python3
"""
Link Montréal daily wastewater-overflow sites to the exact 540 benchmark tracts.

This stage is a deterministic linkage and spatial-readiness audit. It does not
aggregate monthly features and does not modify any source file.

Inputs
------
- One representative annual overflow CSV (2025 is appropriate for inspection).
- The companion Montréal overflow-structure inventory CSV.
- The companion trop-plein GeoJSON (preferred point geometry).
- The companion emissary GeoJSON (audited, but not used for tract assignment).
- The benchmark tract-static table and census-tract geometry table.

Outputs
-------
output_dir/
    overflow_site_spatial_linkage_audit.csv
    overflow_site_mapping.csv
    overflow_site_mapping.gpkg
    unmatched_overflow_sites.csv
    ambiguous_overflow_sites.csv
    spatial_linkage_summary.json
    spatial_linkage_report.md

The consolidated audit CSV is the only file that needs to be returned for the
next decision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

SCRIPT_VERSION = "2.1.0"
AUDIT_FILENAME = "overflow_site_spatial_linkage_audit.csv"

TRUE_VALUES = {"vrai", "true", "1", "oui", "yes", "y", "t"}
FALSE_VALUES = {"faux", "false", "0", "non", "no", "n", "f"}
NULL_VALUES = {"", "null", "none", "nan", "na", "n/a", "<na>"}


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
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def ascii_fold(value: Any) -> str:
    value = text(value)
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", value) if not unicodedata.combining(ch)
    )


def canonical(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", ascii_fold(value).casefold())


def normalize_identifier(value: Any) -> str:
    return canonical(value)


def normalize_numeric_token(value: Any) -> str:
    raw = text(value)
    if not raw:
        return ""
    match = re.fullmatch(r"[+-]?(\d+)(?:\.0+)?", raw.replace(" ", ""))
    if not match:
        return ""
    return str(int(match.group(1)))


def site_number_parts(value: Any) -> dict[str, str]:
    raw = text(value)
    folded = ascii_fold(raw).upper().replace(" ", "")
    full = canonical(folded)
    match = re.match(r"^0*(\d+)(?:[-_/]?0*(\d+))?([A-Z]*)$", folded)
    if not match:
        numeric_tokens = re.findall(r"\d+", folded)
        base = str(int(numeric_tokens[0])) if numeric_tokens else ""
        suffix = str(int(numeric_tokens[1])) if len(numeric_tokens) > 1 else ""
        letters = "".join(re.findall(r"[A-Z]+", folded))
    else:
        base = str(int(match.group(1)))
        suffix = str(int(match.group(2))) if match.group(2) else ""
        letters = match.group(3) or ""
    return {
        "raw": raw,
        "full": full,
        "base": base,
        "suffix": suffix,
        "letters": letters,
        "base_suffix": f"{base}{suffix}" if base and suffix else base,
    }


def normalize_name(value: Any) -> str:
    folded = ascii_fold(value).casefold()
    replacements = {
        "station de pompage": "sp",
        "station depuration": "step",
        "trop plein": "tp",
        "trop-plein": "tp",
        "ouvrage de regulation": "reg",
        "ouvrage dinterception": "interc",
        "ouvrage d interc": "interc",
        "regulation": "reg",
        "regul": "reg",
        "derive": "deriv",
        "derivation": "deriv",
        "avenue": "av",
        "boulevard": "boul",
        "riviere des prairies": "rdp",
        "pointe aux trembles": "pat",
        "ile des soeurs": "ids",
    }
    for src, dst in replacements.items():
        folded = folded.replace(src, dst)
    tokens = re.findall(r"[a-z0-9]+", folded)
    stop = {"de", "du", "des", "la", "le", "les", "d", "l", "et", "a", "au"}
    return " ".join(token for token in tokens if token not in stop)


def name_similarity(a: Any, b: Any) -> float:
    aa = normalize_name(a)
    bb = normalize_name(b)
    if not aa or not bb:
        return 0.0
    seq = SequenceMatcher(None, aa, bb).ratio()
    a_tokens = set(aa.split())
    b_tokens = set(bb.split())
    jac = len(a_tokens & b_tokens) / max(1, len(a_tokens | b_tokens))
    return max(seq, jac)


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
            # Determine the delimiter only for audit readability.
            with path.open("r", encoding=encoding, newline="") as handle:
                sample = handle.read(65536)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = "unknown"
            frame.columns = [text(column) for column in frame.columns]
            return frame, encoding, delimiter
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{encoding}: {exc}")
    raise RuntimeError(f"Could not read CSV {path}. Attempts: {' | '.join(errors)}")


def resolve_column(columns: Sequence[str], aliases: Sequence[str], required: bool = True) -> str | None:
    by_canonical = {canonical(column): column for column in columns}
    for alias in aliases:
        key = canonical(alias)
        if key in by_canonical:
            return by_canonical[key]
    if required:
        raise KeyError(
            f"None of the expected columns {list(aliases)} were found. Available columns: {list(columns)}"
        )
    return None


def candidate_identifier_columns(columns: Sequence[str]) -> list[str]:
    strong_keys = {
        "noouvrage",
        "numeroouvrage",
        "nosomaeu",
        "noenvcanada",
        "noenvironnementcanada",
        "site no",
        "siteno",
        "nosurverse",
        "cle",
    }
    selected: list[str] = []
    for column in columns:
        key = canonical(column)
        if key in {canonical(v) for v in strong_keys}:
            selected.append(column)
            continue
        if ("ouvrage" in key or "surverse" in key or "somaeu" in key) and (
            key.startswith("no") or "numero" in key or key.endswith("id")
        ):
            selected.append(column)
    return list(dict.fromkeys(selected))


def candidate_name_columns(columns: Sequence[str]) -> list[str]:
    priorities = ["Nom_Ouvrage", "Site Nom", "Nom ouvrage", "name", "nom"]
    result: list[str] = []
    canon = {canonical(column): column for column in columns}
    for wanted in priorities:
        if canonical(wanted) in canon:
            result.append(canon[canonical(wanted)])
    for column in columns:
        key = canonical(column)
        if "nom" in key or "name" in key:
            result.append(column)
    return list(dict.fromkeys(result))


def is_true(value: Any) -> bool | None:
    key = text(value).casefold()
    if key in TRUE_VALUES:
        return True
    if key in FALSE_VALUES:
        return False
    return None


def parse_float_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )


def geometry_key(geometry: Any, precision: int = 7) -> str:
    if geometry is None or geometry.is_empty:
        return ""
    point = geometry if geometry.geom_type == "Point" else geometry.representative_point()
    return f"{round(point.x, precision)}|{round(point.y, precision)}"


def ensure_point_geodata(frame: gpd.GeoDataFrame, source_label: str) -> gpd.GeoDataFrame:
    result = frame.copy()
    result = result.loc[result.geometry.notna() & ~result.geometry.is_empty].copy()
    if result.empty:
        raise RuntimeError(f"{source_label} contains no usable geometry.")
    invalid_types = sorted(set(result.geometry.geom_type) - {"Point", "MultiPoint"})
    if invalid_types:
        raise RuntimeError(
            f"{source_label} contains non-point geometry types {invalid_types}; refusing an implicit centroid conversion."
        )
    if "MultiPoint" in set(result.geometry.geom_type):
        result = result.explode(index_parts=False, ignore_index=True)
    if result.crs is None:
        bounds = result.total_bounds
        plausible_wgs84 = (
            -180 <= bounds[0] <= 180
            and -90 <= bounds[1] <= 90
            and -180 <= bounds[2] <= 180
            and -90 <= bounds[3] <= 90
        )
        if plausible_wgs84:
            result = result.set_crs("EPSG:4326")
        else:
            raise RuntimeError(
                f"{source_label} has no CRS and its bounds are not plausibly WGS84: {bounds.tolist()}"
            )
    return result


def build_points_from_inventory(inventory: pd.DataFrame) -> gpd.GeoDataFrame | None:
    columns = list(inventory.columns)
    by_key = {canonical(column): column for column in columns}

    lon_col = next((by_key[key] for key in ["troppleinlon", "troppleinlongitude"] if key in by_key), None)
    lat_col = next((by_key[key] for key in ["troppleinlat", "troppleinlatitude"] if key in by_key), None)

    if lon_col and lat_col:
        a = parse_float_series(inventory[lon_col])
        b = parse_float_series(inventory[lat_col])
        # The official dictionary historically swaps the verbal descriptions of Lat/Lon.
        # Infer the actual axis from Montréal-like ranges rather than trusting labels blindly.
        a_lon_score = ((a >= -80) & (a <= -60)).mean()
        b_lat_score = ((b >= 40) & (b <= 55)).mean()
        b_lon_score = ((b >= -80) & (b <= -60)).mean()
        a_lat_score = ((a >= 40) & (a <= 55)).mean()
        if a_lon_score + b_lat_score >= b_lon_score + a_lat_score:
            lon, lat = a, b
        else:
            lon, lat = b, a
        valid = lon.notna() & lat.notna()
        if valid.any():
            result = inventory.loc[valid].copy()
            result["geometry"] = [Point(x, y) for x, y in zip(lon[valid], lat[valid])]
            return gpd.GeoDataFrame(result, geometry="geometry", crs="EPSG:4326")

    x_col = next((by_key[key] for key in ["troppleinx", "xcoordtropplein"] if key in by_key), None)
    y_col = next((by_key[key] for key in ["troppleiny", "ycoordtropplein"] if key in by_key), None)
    if x_col and y_col:
        x = parse_float_series(inventory[x_col])
        y = parse_float_series(inventory[y_col])
        valid = x.notna() & y.notna()
        if valid.any():
            result = inventory.loc[valid].copy()
            result["geometry"] = [Point(xx, yy) for xx, yy in zip(x[valid], y[valid])]
            # NAD83 / MTM zone 8, as documented by Ville de Montréal.
            return gpd.GeoDataFrame(result, geometry="geometry", crs="EPSG:32188")
    return None


def prepare_spatial_candidates(
    trop_points: gpd.GeoDataFrame,
    inventory_points: gpd.GeoDataFrame | None,
) -> gpd.GeoDataFrame:
    frames: list[gpd.GeoDataFrame] = []

    primary = trop_points.copy()
    primary["_spatial_source"] = "localisation-des-trops-plein.geojson"
    primary["_source_priority"] = 2
    frames.append(primary)

    if inventory_points is not None:
        fallback = inventory_points.copy()
        fallback["_spatial_source"] = "ouvrages-surverses.csv coordinates"
        fallback["_source_priority"] = 1
        if fallback.crs != primary.crs:
            fallback = fallback.to_crs(primary.crs)
        frames.append(fallback)

    all_columns = sorted(set().union(*(set(frame.columns) for frame in frames)))
    aligned: list[gpd.GeoDataFrame] = []
    for frame in frames:
        copy = frame.copy()
        for column in all_columns:
            if column not in copy.columns:
                copy[column] = ""
        aligned.append(copy[all_columns])

    combined = gpd.GeoDataFrame(
        pd.concat(aligned, ignore_index=True),
        geometry="geometry",
        crs=primary.crs,
    )
    combined = combined.loc[combined.geometry.notna() & ~combined.geometry.is_empty].copy()
    combined["_geometry_key"] = combined.geometry.map(geometry_key)
    combined["_candidate_id"] = [f"P{i:05d}" for i in range(len(combined))]
    return combined


def spatial_row_metadata(row: pd.Series, id_columns: Sequence[str], name_columns: Sequence[str]) -> dict[str, Any]:
    id_values: dict[str, str] = {}
    normalized_values: set[str] = set()
    numeric_values: set[str] = set()
    for column in id_columns:
        value = text(row.get(column, ""))
        if not value:
            continue
        id_values[column] = value
        normalized = normalize_identifier(value)
        if normalized:
            normalized_values.add(normalized)
        numeric = normalize_numeric_token(value)
        if numeric:
            numeric_values.add(numeric)
        numeric_values.update(str(int(token)) for token in re.findall(r"\d+", value) if int(token) >= 0)
    names = [text(row.get(column, "")) for column in name_columns if text(row.get(column, ""))]
    return {
        "id_values": id_values,
        "normalized_values": normalized_values,
        "numeric_values": numeric_values,
        "name": names[0] if names else "",
    }


def score_candidate(
    annual_site: pd.Series,
    candidate_row: pd.Series,
    metadata: dict[str, Any],
    id_columns: Sequence[str],
) -> tuple[float, str, str, str, float]:
    parts = site_number_parts(annual_site["site_no"])
    spatial_normalized = metadata["normalized_values"]
    spatial_numeric = metadata["numeric_values"]
    annual_name = annual_site["site_name"]
    candidate_name = metadata["name"]
    similarity = name_similarity(annual_name, candidate_name)

    score = 0.0
    method_parts: list[str] = []
    matched_column = ""
    matched_value = ""

    for column in id_columns:
        value = text(candidate_row.get(column, ""))
        if not value:
            continue
        normalized = normalize_identifier(value)
        if parts["full"] and normalized == parts["full"]:
            score = max(score, 120.0)
            method_parts.append("exact_full_site_number")
            matched_column, matched_value = column, value
        numeric = normalize_numeric_token(value)
        if parts["base"] and numeric == parts["base"]:
            if score < 100.0:
                score = max(score, 90.0)
                method_parts.append("base_number_to_spatial_identifier")
                matched_column, matched_value = column, value

    if parts["full"] in spatial_normalized:
        score = max(score, 120.0)
        method_parts.append("exact_full_site_number")
    if parts["base"] and parts["base"] in spatial_numeric:
        score = max(score, 80.0)
        method_parts.append("base_numeric_token")
    if parts["suffix"] and parts["suffix"] in spatial_numeric:
        score += 8.0
        method_parts.append("suffix_numeric_token")

    # Name evidence is supporting evidence, never the sole basis for a spatial match.
    score += 25.0 * similarity
    if similarity >= 0.75:
        method_parts.append("strong_name_agreement")
    elif similarity >= 0.50:
        method_parts.append("moderate_name_agreement")

    score += float(candidate_row.get("_source_priority", 0))
    method = "+".join(dict.fromkeys(method_parts))
    return score, method, matched_column, matched_value, similarity


def build_annual_sites(annual: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    site_no_col = resolve_column(annual.columns, ["Site No"])
    site_name_col = resolve_column(annual.columns, ["Site Nom"])
    site_id_col = resolve_column(annual.columns, ["Site Id"], required=False)
    site_omaeu_col = resolve_column(annual.columns, ["Site OMAEU"], required=False)

    annual = annual.copy()
    annual[site_no_col] = annual[site_no_col].map(text)
    annual[site_name_col] = annual[site_name_col].map(text)
    if (annual[site_no_col] == "").any():
        raise RuntimeError("Annual CSV contains blank Site No values; cannot establish site identity.")

    issues: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for site_no, group in annual.groupby(site_no_col, sort=True, dropna=False):
        names = sorted({text(v) for v in group[site_name_col] if text(v)})
        ids = sorted({text(v) for v in group[site_id_col] if text(v)}) if site_id_col else []
        omaeus = sorted({text(v) for v in group[site_omaeu_col] if text(v)}) if site_omaeu_col else []
        if len(names) != 1:
            issues.append({"site_no": site_no, "field": "Site Nom", "values": names})
        if site_id_col and len(ids) != 1:
            issues.append({"site_no": site_no, "field": "Site Id", "values": ids})
        records.append(
            {
                "site_no": site_no,
                "site_name": names[0] if names else "",
                "site_id": ids[0] if ids else "",
                "site_omaeu": omaeus[0] if len(omaeus) == 1 else "|".join(omaeus),
                "annual_row_count": len(group),
            }
        )
    return pd.DataFrame.from_records(records), issues



def canonical_site_number(value: Any) -> str:
    """Normalize a municipal site number while preserving base/suffix meaning."""
    parts = site_number_parts(value)
    if not parts["base"]:
        return ""
    suffix = f"-{parts['suffix']}" if parts["suffix"] else ""
    letters = parts["letters"]
    return f"{parts['base']}{suffix}{letters}"


def embedded_site_numbers(value: Any) -> set[str]:
    """Extract site-number tokens such as 801-09D from a spatial site name."""
    folded = ascii_fold(value).upper()
    matches = re.findall(r"(?<!\d)(0*\d{3,4})\s*[-_/]\s*(0*\d{1,2})\s*([A-Z])\b", folded)
    result: set[str] = set()
    for base, suffix, letters in matches:
        result.add(
            f"{int(base)}-{int(suffix)}{letters}"
        )
    return result

def link_sites_to_points(
    annual_sites: pd.DataFrame,
    candidates: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Link annual observations to the official trop-plein points.

    Primary key:
        (Site OMAEU, Site Id) -> (ID_SOMAEU, ID_ouvrage)

    This composite key is preferred because Site Id is not globally unique and
    Site No can change between publication vintages. Exact Site No evidence is
    retained only as a strict fallback and as a consistency audit.
    """
    public_columns = [c for c in candidates.columns if not c.startswith("_")]
    name_columns = candidate_name_columns(public_columns)

    spatial_somaeu_col = resolve_column(
        public_columns,
        ["ID_SOMAEU", "No_SOMAEU", "No SOMAEU", "Site OMAEU"],
        required=False,
    )
    spatial_ouvrage_col = resolve_column(
        public_columns,
        ["ID_ouvrage", "No_ouvrage", "No ouvrage", "Site Id"],
        required=False,
    )
    if not spatial_somaeu_col or not spatial_ouvrage_col:
        raise RuntimeError(
            "The official composite spatial key could not be resolved. "
            f"Expected ID_SOMAEU and ID_ouvrage; columns are {public_columns}"
        )

    id_columns = candidate_identifier_columns(public_columns)
    for required_col in [spatial_somaeu_col, spatial_ouvrage_col]:
        if required_col not in id_columns:
            id_columns.append(required_col)

    candidate_meta = {
        row["_candidate_id"]: spatial_row_metadata(row, id_columns, name_columns)
        for _, row in candidates.iterrows()
    }

    mappings: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []

    for _, site in annual_sites.iterrows():
        annual_somaeu = canonical(site["site_omaeu"])
        annual_ouvrage = normalize_numeric_token(site["site_id"]) or canonical(site["site_id"])
        annual_site_no = canonical_site_number(site["site_no"])

        exact_pair: list[dict[str, Any]] = []
        exact_site_no: list[dict[str, Any]] = []

        for _, candidate in candidates.iterrows():
            candidate_id = candidate["_candidate_id"]
            metadata = candidate_meta[candidate_id]
            candidate_name = metadata["name"]
            candidate_somaeu = canonical(candidate.get(spatial_somaeu_col, ""))
            candidate_ouvrage = (
                normalize_numeric_token(candidate.get(spatial_ouvrage_col, ""))
                or canonical(candidate.get(spatial_ouvrage_col, ""))
            )
            embedded_numbers = embedded_site_numbers(candidate_name)
            similarity = name_similarity(site["site_name"], candidate_name)

            common = {
                "site_no": site["site_no"],
                "candidate_id": candidate_id,
                "matched_identifier_column": (
                    f"{spatial_somaeu_col}+{spatial_ouvrage_col}"
                ),
                "matched_identifier_value": (
                    f"{text(candidate.get(spatial_somaeu_col, ''))}|"
                    f"{text(candidate.get(spatial_ouvrage_col, ''))}"
                ),
                "spatial_somaeu_id": text(candidate.get(spatial_somaeu_col, "")),
                "spatial_ouvrage_id": text(candidate.get(spatial_ouvrage_col, "")),
                "name_similarity": similarity,
                "spatial_name": candidate_name,
                "spatial_source": candidate["_spatial_source"],
                "geometry_key": candidate["_geometry_key"],
                "embedded_site_numbers": "|".join(sorted(embedded_numbers)),
            }

            if (
                annual_somaeu
                and annual_ouvrage
                and candidate_somaeu == annual_somaeu
                and candidate_ouvrage == annual_ouvrage
            ):
                exact_pair.append(
                    {
                        **common,
                        "score": 200.0 + 10.0 * similarity
                        + float(candidate.get("_source_priority", 0)),
                        "method": "exact_somaeu_ouvrage_key",
                    }
                )
                continue

            if annual_site_no and annual_site_no in embedded_numbers:
                exact_site_no.append(
                    {
                        **common,
                        "score": 150.0 + 10.0 * similarity
                        + float(candidate.get("_source_priority", 0)),
                        "method": "exact_site_number_fallback",
                    }
                )

        if exact_pair:
            plausible = exact_pair
        else:
            plausible = exact_site_no

        plausible.sort(
            key=lambda row: (
                -row["score"],
                0 if row["spatial_source"] == "localisation-des-trops-plein.geojson" else 1,
                row["candidate_id"],
            )
        )
        score_rows.extend(plausible)

        if not plausible:
            mappings.append(
                {
                    **site.to_dict(),
                    "point_match_status": "unmatched",
                    "point_match_method": "",
                    "point_match_score": np.nan,
                    "candidate_count": 0,
                    "candidate_geometry_count": 0,
                    "candidate_id": "",
                    "spatial_source": "",
                    "spatial_identifier_column": "",
                    "spatial_identifier_value": "",
                    "spatial_somaeu_id": "",
                    "spatial_ouvrage_id": "",
                    "spatial_name": "",
                    "name_similarity": np.nan,
                    "spatial_embedded_site_no": "",
                    "site_number_consistency": "not_available",
                    "geometry_key": "",
                }
            )
            continue

        distinct_geometries = sorted(
            {row["geometry_key"] for row in plausible if row["geometry_key"]}
        )
        chosen = plausible[0]

        if len(distinct_geometries) == 1:
            status = "matched"
            chosen_id = chosen["candidate_id"]
        else:
            status = "ambiguous"
            chosen_id = ""

        embedded = chosen["embedded_site_numbers"]
        if not embedded:
            site_number_consistency = "not_available"
        elif annual_site_no in set(embedded.split("|")):
            site_number_consistency = "agree"
        else:
            site_number_consistency = "disagree_publication_vintage"

        mappings.append(
            {
                **site.to_dict(),
                "point_match_status": status,
                "point_match_method": chosen["method"] if status == "matched" else "",
                "point_match_score": chosen["score"] if status == "matched" else np.nan,
                "candidate_count": len(plausible),
                "candidate_geometry_count": len(distinct_geometries),
                "candidate_id": chosen_id,
                "spatial_source": chosen["spatial_source"] if status == "matched" else "",
                "spatial_identifier_column": (
                    chosen["matched_identifier_column"] if status == "matched" else ""
                ),
                "spatial_identifier_value": (
                    chosen["matched_identifier_value"] if status == "matched" else ""
                ),
                "spatial_somaeu_id": chosen["spatial_somaeu_id"] if status == "matched" else "",
                "spatial_ouvrage_id": chosen["spatial_ouvrage_id"] if status == "matched" else "",
                "spatial_name": chosen["spatial_name"] if status == "matched" else "",
                "name_similarity": chosen["name_similarity"] if status == "matched" else np.nan,
                "spatial_embedded_site_no": embedded if status == "matched" else "",
                "site_number_consistency": (
                    site_number_consistency if status == "matched" else "not_applicable"
                ),
                "geometry_key": chosen["geometry_key"] if status == "matched" else "",
            }
        )

    return pd.DataFrame.from_records(mappings), pd.DataFrame.from_records(score_rows)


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
    geometry_ids = normalize_join_id(geometries[geometry_id_column])

    if benchmark_ids.isna().any() or (benchmark_ids == "").any():
        raise RuntimeError("Benchmark contains null/blank tract identifiers.")
    if benchmark_ids.duplicated().any():
        raise RuntimeError("Benchmark tract identifiers are not unique.")
    if len(benchmark_ids) != expected_tract_count:
        raise RuntimeError(
            f"Expected {expected_tract_count} benchmark tracts, found {len(benchmark_ids)}."
        )

    geometries = geometries.copy()
    geometries["_geometry_join_id"] = geometry_ids
    selected = geometries.loc[geometries["_geometry_join_id"].isin(set(benchmark_ids))].copy()
    if selected["_geometry_join_id"].duplicated().any():
        duplicates = selected.loc[
            selected["_geometry_join_id"].duplicated(keep=False), "_geometry_join_id"
        ].unique()
        raise RuntimeError(f"Duplicate tract geometries for identifiers: {duplicates[:10].tolist()}")
    missing = sorted(set(benchmark_ids) - set(selected["_geometry_join_id"]))
    if missing:
        raise RuntimeError(f"{len(missing)} benchmark tracts lack geometry. Examples: {missing[:10]}")
    if len(selected) != expected_tract_count:
        raise RuntimeError(
            f"Expected {expected_tract_count} selected tract geometries, found {len(selected)}."
        )
    selected = selected.rename(columns={"_geometry_join_id": "benchmark_zone_id"})
    return selected[["benchmark_zone_id", "geometry"]].copy(), benchmark


def assign_candidates_to_tracts(
    candidates: gpd.GeoDataFrame,
    tracts: gpd.GeoDataFrame,
) -> pd.DataFrame:
    points = candidates[["_candidate_id", "_geometry_key", "_spatial_source", "geometry"]].copy()
    points = points.to_crs(tracts.crs)
    joined = gpd.sjoin(
        points,
        tracts[["benchmark_zone_id", "geometry"]],
        how="left",
        predicate="intersects",
    )

    records: list[dict[str, Any]] = []
    for candidate_id, group in joined.groupby("_candidate_id", sort=False):
        zones = sorted({text(value) for value in group["benchmark_zone_id"] if text(value)})
        base = group.iloc[0]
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
                "candidate_id": candidate_id,
                "tract_assignment_status": status,
                "benchmark_zone_id": zone_id,
                "intersecting_benchmark_tract_count": len(zones),
                "intersecting_benchmark_tracts": "|".join(zones),
            }
        )
    return pd.DataFrame.from_records(records)


def annual_activity_by_site(annual: pd.DataFrame) -> pd.DataFrame:
    site_no_col = resolve_column(annual.columns, ["Site No"])
    duration_col = resolve_column(annual.columns, ["Surverses Durée", "Surverse Durée"])
    date_col = resolve_column(annual.columns, ["Date"])
    non_followed_col = resolve_column(annual.columns, ["Non suivi"], required=False)
    valid_col = resolve_column(annual.columns, ["OMAEU Valide"], required=False)

    work = annual.copy()
    work["_site_no"] = work[site_no_col].map(text)
    work["_duration"] = parse_float_series(work[duration_col]).fillna(0.0)
    work["_date"] = pd.to_datetime(work[date_col], errors="coerce")
    work["_positive"] = work["_duration"] > 0
    work["_non_followed"] = (
        work[non_followed_col].map(is_true).fillna(False) if non_followed_col else False
    )
    work["_omaeu_valid"] = (
        work[valid_col].map(is_true).fillna(False) if valid_col else True
    )

    grouped = work.groupby("_site_no", sort=True).agg(
        annual_observation_count=("_site_no", "size"),
        positive_duration_row_count=("_positive", "sum"),
        total_overflow_duration_minutes=("_duration", "sum"),
        max_daily_overflow_duration_minutes=("_duration", "max"),
        non_followed_row_count=("_non_followed", "sum"),
        invalid_omaeu_row_count=("_omaeu_valid", lambda values: int((~values).sum())),
        min_date=("_date", "min"),
        max_date=("_date", "max"),
    )
    grouped = grouped.reset_index().rename(columns={"_site_no": "site_no"})
    return grouped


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


def add_source_audit(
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
                "|".join(str(c) for c in frame.columns),
                "pass",
                details={"column_count": len(frame.columns)},
            ),
        ]
    )
    if encoding:
        rows.append(AuditRow("source", "file", str(path), path.name, "encoding", encoding, "pass"))
    if delimiter:
        rows.append(AuditRow("source", "file", str(path), path.name, "delimiter", repr(delimiter), "pass"))
    if isinstance(frame, gpd.GeoDataFrame):
        rows.extend(
            [
                AuditRow("source", "spatial", str(path), path.name, "crs", str(frame.crs), "pass"),
                AuditRow(
                    "source",
                    "spatial",
                    str(path),
                    path.name,
                    "null_or_empty_geometry_count",
                    int(frame.geometry.isna().sum() + frame.geometry.map(lambda g: g is not None and g.is_empty).sum()),
                    "pass" if frame.geometry.notna().all() else "review",
                    "" if frame.geometry.notna().all() else "warning",
                ),
                AuditRow(
                    "source",
                    "spatial",
                    str(path),
                    path.name,
                    "geometry_types",
                    json.dumps(frame.geometry.geom_type.value_counts(dropna=False).to_dict(), ensure_ascii=False),
                    "pass",
                ),
            ]
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annual-csv", type=Path, required=True)
    parser.add_argument("--spatial-inventory-csv", type=Path, required=True)
    parser.add_argument("--trop-plein-geojson", type=Path, required=True)
    parser.add_argument("--emissary-geojson", type=Path, required=True)
    parser.add_argument("--benchmark-table", type=Path, required=True)
    parser.add_argument("--tract-geometries", type=Path, required=True)
    parser.add_argument("--benchmark-id-column", default="zone_id")
    parser.add_argument("--geometry-id-column", default="unit_id")
    parser.add_argument("--expected-tract-count", type=int, default=540)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    required_paths = [
        args.annual_csv,
        args.spatial_inventory_csv,
        args.trop_plein_geojson,
        args.emissary_geojson,
        args.benchmark_table,
        args.tract_geometries,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required input files: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running overflow spatial linkage v{SCRIPT_VERSION}")

    annual, annual_encoding, annual_delimiter = read_csv_flexible(args.annual_csv)
    inventory, inventory_encoding, inventory_delimiter = read_csv_flexible(args.spatial_inventory_csv)
    trop_raw = gpd.read_file(args.trop_plein_geojson)
    emissary_raw = gpd.read_file(args.emissary_geojson)
    trop = ensure_point_geodata(trop_raw, "trop-plein GeoJSON")
    emissary = ensure_point_geodata(emissary_raw, "emissary GeoJSON")
    inventory_points = build_points_from_inventory(inventory)

    audit: list[AuditRow] = [
        AuditRow("run", "script_metadata", item="overflow_spatial_linkage", field="script_version", value=SCRIPT_VERSION),
        AuditRow("run", "script_metadata", item="overflow_spatial_linkage", field="preferred_geometry", value="trop-plein point"),
        AuditRow("run", "script_metadata", item="overflow_spatial_linkage", field="emissary_geometry_role", value="audit only; not used for tract assignment"),
    ]
    add_source_audit(audit, args.annual_csv, annual, annual_encoding, annual_delimiter)
    add_source_audit(audit, args.spatial_inventory_csv, inventory, inventory_encoding, inventory_delimiter)
    add_source_audit(audit, args.trop_plein_geojson, trop_raw)
    add_source_audit(audit, args.emissary_geojson, emissary_raw)

    annual_sites, annual_identity_issues = build_annual_sites(annual)
    activity = annual_activity_by_site(annual)
    annual_sites = annual_sites.merge(activity, on="site_no", how="left", validate="one_to_one")

    candidates = prepare_spatial_candidates(trop, inventory_points)
    mapping, candidate_scores = link_sites_to_points(annual_sites, candidates)

    tracts, benchmark = load_benchmark_tracts(
        args.benchmark_table,
        args.tract_geometries,
        args.benchmark_id_column,
        args.geometry_id_column,
        args.expected_tract_count,
    )
    candidate_tracts = assign_candidates_to_tracts(candidates, tracts)
    mapping = mapping.merge(candidate_tracts, on="candidate_id", how="left", validate="many_to_one")
    mapping["tract_assignment_status"] = mapping["tract_assignment_status"].fillna("not_applicable")
    mapping["benchmark_zone_id"] = mapping["benchmark_zone_id"].fillna("")

    # Add WGS84 output coordinates for review.
    candidate_wgs84 = candidates[["_candidate_id", "geometry"]].to_crs("EPSG:4326").copy()
    candidate_wgs84["longitude"] = candidate_wgs84.geometry.x
    candidate_wgs84["latitude"] = candidate_wgs84.geometry.y
    coords = candidate_wgs84.rename(columns={"_candidate_id": "candidate_id"})[
        ["candidate_id", "longitude", "latitude"]
    ]
    mapping = mapping.merge(coords, on="candidate_id", how="left", validate="many_to_one")

    mapping["final_status"] = np.select(
        [
            (mapping["point_match_status"] == "matched")
            & (mapping["tract_assignment_status"] == "assigned"),
            mapping["point_match_status"] == "ambiguous",
            mapping["point_match_status"] == "unmatched",
            (mapping["point_match_status"] == "matched")
            & (mapping["tract_assignment_status"] == "outside_benchmark_tracts"),
            (mapping["point_match_status"] == "matched")
            & (mapping["tract_assignment_status"] == "boundary_ambiguous"),
        ],
        [
            "ready",
            "ambiguous_point_match",
            "unmatched_point",
            "point_outside_benchmark",
            "ambiguous_tract_boundary",
        ],
        default="review",
    )

    output_columns = [
        "site_no",
        "site_name",
        "site_id",
        "site_omaeu",
        "annual_row_count",
        "annual_observation_count",
        "positive_duration_row_count",
        "total_overflow_duration_minutes",
        "max_daily_overflow_duration_minutes",
        "non_followed_row_count",
        "invalid_omaeu_row_count",
        "min_date",
        "max_date",
        "point_match_status",
        "point_match_method",
        "point_match_score",
        "candidate_count",
        "candidate_geometry_count",
        "candidate_id",
        "spatial_source",
        "spatial_identifier_column",
        "spatial_identifier_value",
        "spatial_somaeu_id",
        "spatial_ouvrage_id",
        "spatial_name",
        "name_similarity",
        "spatial_embedded_site_no",
        "site_number_consistency",
        "longitude",
        "latitude",
        "tract_assignment_status",
        "benchmark_zone_id",
        "intersecting_benchmark_tract_count",
        "intersecting_benchmark_tracts",
        "final_status",
    ]
    for column in output_columns:
        if column not in mapping.columns:
            mapping[column] = ""
    mapping = mapping[output_columns].sort_values("site_no").reset_index(drop=True)

    total_sites = len(mapping)
    matched_points = int((mapping["point_match_status"] == "matched").sum())
    ambiguous_points = int((mapping["point_match_status"] == "ambiguous").sum())
    unmatched_points = int((mapping["point_match_status"] == "unmatched").sum())
    ready_sites = int((mapping["final_status"] == "ready").sum())
    outside_sites = int((mapping["final_status"] == "point_outside_benchmark").sum())
    boundary_sites = int((mapping["final_status"] == "ambiguous_tract_boundary").sum())

    active = mapping["positive_duration_row_count"].fillna(0).astype(float) > 0
    active_sites = int(active.sum())
    active_ready = int((active & (mapping["final_status"] == "ready")).sum())
    total_duration = float(mapping["total_overflow_duration_minutes"].fillna(0).sum())
    ready_duration = float(
        mapping.loc[mapping["final_status"] == "ready", "total_overflow_duration_minutes"]
        .fillna(0)
        .sum()
    )
    duration_coverage = ready_duration / total_duration if total_duration > 0 else 1.0

    ready_for_2025 = (
        active_sites == active_ready
        and ambiguous_points == 0
        and boundary_sites == 0
        and duration_coverage >= 0.999999
    )

    audit.extend(
        [
            AuditRow("benchmark", "alignment", str(args.benchmark_table), "tracts", "benchmark_row_count", len(benchmark), "pass"),
            AuditRow("benchmark", "alignment", str(args.tract_geometries), "tracts", "selected_geometry_count", len(tracts), "pass"),
            AuditRow("sites", "identity", str(args.annual_csv), "annual_sites", "unique_site_no_count", total_sites, "pass"),
            AuditRow(
                "sites",
                "identity",
                str(args.annual_csv),
                "annual_sites",
                "site_identity_inconsistency_count",
                len(annual_identity_issues),
                "pass" if not annual_identity_issues else "review",
                "" if not annual_identity_issues else "warning",
                details={"examples": annual_identity_issues[:20]},
            ),
            AuditRow("spatial", "candidate_points", str(args.trop_plein_geojson), "trop_points", "usable_trop_point_count", len(trop), "pass"),
            AuditRow(
                "spatial",
                "candidate_points",
                str(args.spatial_inventory_csv),
                "inventory_coordinates",
                "usable_inventory_coordinate_count",
                0 if inventory_points is None else len(inventory_points),
                "pass" if inventory_points is not None else "review",
                "" if inventory_points is not None else "warning",
            ),
            AuditRow("linkage", "summary", item="annual_to_trop_point", field="matched_site_count", value=matched_points, status="pass" if matched_points == total_sites else "review", severity="" if matched_points == total_sites else "warning"),
            AuditRow("linkage", "summary", item="annual_to_trop_point", field="ambiguous_site_count", value=ambiguous_points, status="pass" if ambiguous_points == 0 else "blocked", severity="" if ambiguous_points == 0 else "error"),
            AuditRow("linkage", "summary", item="annual_to_trop_point", field="unmatched_site_count", value=unmatched_points, status="pass" if unmatched_points == 0 else "review", severity="" if unmatched_points == 0 else "warning"),
            AuditRow("tract_assignment", "summary", item="benchmark_tracts", field="ready_site_count", value=ready_sites, status="pass" if ready_sites == total_sites else "review", severity="" if ready_sites == total_sites else "warning"),
            AuditRow("tract_assignment", "summary", item="benchmark_tracts", field="point_outside_benchmark_count", value=outside_sites, status="pass" if outside_sites == 0 else "review", severity="" if outside_sites == 0 else "warning"),
            AuditRow("tract_assignment", "summary", item="benchmark_tracts", field="boundary_ambiguous_count", value=boundary_sites, status="pass" if boundary_sites == 0 else "blocked", severity="" if boundary_sites == 0 else "error"),
            AuditRow("activity_coverage", "summary", item="2025_positive_overflow", field="active_site_count", value=active_sites),
            AuditRow("activity_coverage", "summary", item="2025_positive_overflow", field="active_site_ready_count", value=active_ready, status="pass" if active_ready == active_sites else "blocked", severity="" if active_ready == active_sites else "error"),
            AuditRow("activity_coverage", "summary", item="2025_positive_overflow", field="total_duration_minutes", value=total_duration),
            AuditRow("activity_coverage", "summary", item="2025_positive_overflow", field="spatially_assignable_duration_minutes", value=ready_duration),
            AuditRow("activity_coverage", "summary", item="2025_positive_overflow", field="spatially_assignable_duration_fraction", value=duration_coverage, status="pass" if duration_coverage >= 0.999999 else "blocked", severity="" if duration_coverage >= 0.999999 else "error"),
            AuditRow(
                "conclusion",
                "readiness",
                item="2025_tract_level_processing",
                field="ready_for_tract_month_aggregation",
                value=ready_for_2025,
                status="pass" if ready_for_2025 else "blocked",
                severity="" if ready_for_2025 else "error",
                details={
                    "criterion": "all 2025 positive-duration sites map uniquely to one benchmark tract; no active duration is lost",
                    "note": "Historical annual files must still be audited because their site roster may differ from 2025.",
                },
            ),
        ]
    )

    for _, row in mapping.iterrows():
        audit.append(
            AuditRow(
                "site_mapping",
                "site",
                str(args.annual_csv),
                row["site_no"],
                "final_status",
                row["final_status"],
                "pass" if row["final_status"] == "ready" else "review",
                "" if row["final_status"] == "ready" else "warning",
                details={
                    "site_name": row["site_name"],
                    "spatial_name": row["spatial_name"],
                    "point_match_method": row["point_match_method"],
                    "point_match_score": row["point_match_score"],
                    "name_similarity": row["name_similarity"],
                    "longitude": row["longitude"],
                    "latitude": row["latitude"],
                    "benchmark_zone_id": row["benchmark_zone_id"],
                    "positive_duration_row_count": row["positive_duration_row_count"],
                    "total_overflow_duration_minutes": row["total_overflow_duration_minutes"],
                },
            )
        )

    audit_path = args.output_dir / AUDIT_FILENAME
    mapping_path = args.output_dir / "overflow_site_mapping.csv"
    gpkg_path = args.output_dir / "overflow_site_mapping.gpkg"
    unmatched_path = args.output_dir / "unmatched_overflow_sites.csv"
    ambiguous_path = args.output_dir / "ambiguous_overflow_sites.csv"
    summary_path = args.output_dir / "spatial_linkage_summary.json"
    report_path = args.output_dir / "spatial_linkage_report.md"

    write_audit(audit_path, audit)
    mapping.to_csv(mapping_path, index=False)
    mapping.loc[mapping["point_match_status"] == "unmatched"].to_csv(unmatched_path, index=False)
    mapping.loc[
        mapping["final_status"].isin(["ambiguous_point_match", "ambiguous_tract_boundary"])
    ].to_csv(ambiguous_path, index=False)

    ready_mapping = mapping.loc[mapping["candidate_id"].astype(str) != ""].copy()
    if not ready_mapping.empty:
        mapping_geo = ready_mapping.merge(
            candidates[["_candidate_id", "geometry"]].rename(columns={"_candidate_id": "candidate_id"}),
            on="candidate_id",
            how="left",
            validate="many_to_one",
        )
        mapping_geo = gpd.GeoDataFrame(mapping_geo, geometry="geometry", crs=candidates.crs)
        mapping_geo.to_file(gpkg_path, layer="overflow_sites", driver="GPKG")

    summary = {
        "script_version": SCRIPT_VERSION,
        "annual_site_count": total_sites,
        "matched_point_site_count": matched_points,
        "ambiguous_point_site_count": ambiguous_points,
        "unmatched_point_site_count": unmatched_points,
        "ready_site_count": ready_sites,
        "active_site_count": active_sites,
        "active_ready_site_count": active_ready,
        "total_overflow_duration_minutes": total_duration,
        "spatially_assignable_duration_minutes": ready_duration,
        "spatially_assignable_duration_fraction": duration_coverage,
        "ready_for_2025_tract_month_aggregation": ready_for_2025,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Montréal wastewater-overflow spatial linkage

- Script version: `{SCRIPT_VERSION}`
- Annual sites: **{total_sites}**
- Sites matched to a trop-plein point: **{matched_points}**
- Ambiguous point matches: **{ambiguous_points}**
- Unmatched sites: **{unmatched_points}**
- Sites assigned to one benchmark tract: **{ready_sites}**
- 2025 sites with positive overflow duration: **{active_sites}**
- Active sites assigned to one benchmark tract: **{active_ready}**
- Assignable positive-duration fraction: **{duration_coverage:.6f}**
- Ready for 2025 tract-month aggregation: **{ready_for_2025}**

The emissary layer is audited but is not used to assign a site to a census tract.
The trop-plein location represents the overflow structure and is the preferred
point for tract assignment.

Historical files still require a union-of-sites audit because sites may be
added, removed, or renamed across years.
"""
    report_path.write_text(report, encoding="utf-8")

    print(f"Annual sites: {total_sites}")
    print(f"Matched to trop-plein points: {matched_points}")
    print(f"Ready tract assignments: {ready_sites}")
    print(f"Active-duration coverage: {duration_coverage:.6f}")
    print(f"Ready for 2025 tract-month aggregation: {ready_for_2025}")
    print(f"Audit: {audit_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
