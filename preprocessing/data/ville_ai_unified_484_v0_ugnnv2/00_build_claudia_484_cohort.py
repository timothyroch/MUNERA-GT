#!/usr/bin/env python3
"""
Build the exact 484-tract City of Montréal cohort used by Claudia and reconcile
it against the existing 540-tract VILLE_IA benchmark universe.

Repository target
-----------------
    data/ville_ai_unified_484_v0_ugnnv2/
        00_build_claudia_484_cohort.py

This is the geographic lock for the unified UGNN V2 release. It does not alter
or replace any upstream 540-tract artifact. It:

* extracts Claudia's exact tract identity set from a finalized 484-row table;
* validates CTUID, CTNAME, and DGUID agreement without float-based ID logic;
* proves that the 484 tracts are an exact subset of the current 540 benchmark;
* verifies that Claudia's other finalized census/static/remote-sensing tables
  use the same tract cohort, including per-year checks for longitudinal tables;
* writes a deterministic 540-to-484 crosswalk, the included 484 cohort, and the
  excluded 56 tracts;
* writes matching GeoParquet layers from the authoritative 2021 tract geometry;
* records source/output hashes, schemas, and a fail-fast audit.

The 484 membership is defined by Claudia's exact IDs, not reconstructed from a
spatial boundary rule. The declared study scope is the City of Montréal's 19
boroughs. Spatial municipality validation can be added later as a diagnostic,
but it is not allowed to change cohort membership silently.

Typical execution
-----------------
    python data/ville_ai_unified_484_v0_ugnnv2/\
        00_build_claudia_484_cohort.py

Dependencies
------------
    pandas, geopandas, numpy, pyarrow, shapely
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
except ImportError as exc:  # pragma: no cover - environment failure
    raise SystemExit(
        "Missing dependency. Install pandas, geopandas, numpy, pyarrow, and "
        "shapely in the active environment."
    ) from exc


SCRIPT_NAME = "00_build_claudia_484_cohort.py"
SCRIPT_VERSION = "1.0.1"
SCHEMA_VERSION = "1.0"

EXPECTED_CLAUDIA_TRACTS = 484
EXPECTED_BENCHMARK_TRACTS = 540
EXPECTED_EXCLUDED_TRACTS = 56
CMA_PREFIX = "462"
COHORT_NAME = "claudia_city_montreal_19_boroughs_484"
COHORT_SCOPE = "City of Montréal proper: 19 boroughs"
COHORT_MEMBERSHIP_POLICY = "exact_id_set_from_claudia_finalized_484_table"

DEFAULT_RELEASE_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2"
)
DEFAULT_OUTPUT_DIR = DEFAULT_RELEASE_ROOT / "geography"
DEFAULT_CLAUDIA_ROOT = Path(
    "data/ville_ia_long_term_forecasting_models/modeling inputs/datasets"
)
DEFAULT_CLAUDIA_REFERENCE_TABLE = (
    DEFAULT_CLAUDIA_ROOT
    / "static_covariates"
    / "ville_montreal_ct_static_covariates.csv"
)
DEFAULT_BENCHMARK_TABLE = Path(
    "urban_graph_benchmark/outputs/mtl_311_water_v0/datasets/"
    "tract_static_features.parquet"
)
DEFAULT_TRACT_GEOMETRIES = Path(
    "data/spatial_frame_population_2021/output/"
    "clean_quebec_census_tract_spatial_frame_with_population_2021.parquet"
)

DEFAULT_VERIFICATION_TABLES = (
    # Claudia census panel.
    DEFAULT_CLAUDIA_ROOT
    / "census_panel"
    / "montreal_panel_full_2001_2021.csv",
    # Claudia finalized static tables.
    DEFAULT_CLAUDIA_ROOT
    / "static_covariates"
    / "montreal_accessibility_variables_final.csv",
    DEFAULT_CLAUDIA_ROOT
    / "static_covariates"
    / "montreal_road_density_variables_final.csv",
    DEFAULT_CLAUDIA_ROOT
    / "static_covariates"
    / "ville_montreal_ct_catchbasins.csv",
    DEFAULT_CLAUDIA_ROOT
    / "static_covariates"
    / "ville_montreal_ct_flood.csv",
    DEFAULT_CLAUDIA_ROOT
    / "static_covariates"
    / "ville_montreal_ct_hydrology.csv",
    # Claudia finalized remote-sensing tables.
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_ndvi_green_2000_2011.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_ndvi_green_2012.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_ndvi_green_2013_2025.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_lst_2000_2011.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_lst_2012.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_lst_2013_2025.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_ndbi_imperv_2000_2011.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_ndbi_imperv_2012.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_ndbi_imperv_2013_2025 (1).csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_canopy_2000_2011.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_canopy_2012.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_canopy_2013_2025.csv",
    DEFAULT_CLAUDIA_ROOT
    / "remote_sensing_variables"
    / "ville_montreal_ct_ghsl_builtup_epochs.csv",
)

TIME_COLUMN_CANDIDATES = (
    "year",
    "census_year",
    "snapshot_year",
    "epoch",
    "period_year",
)


@dataclass(slots=True)
class IdentityDiagnostics:
    source_path: str
    row_count: int
    identity_columns: list[str]
    mismatch_count: int
    missing_identity_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "row_count": self.row_count,
            "identity_columns": self.identity_columns,
            "mismatch_count": self.mismatch_count,
            "missing_identity_count": self.missing_identity_count,
        }


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def atomic_write_geoparquet(frame: gpd.GeoDataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def find_column(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    *,
    required: bool = False,
) -> str | None:
    exact = {str(column): str(column) for column in frame.columns}
    folded = {str(column).casefold(): str(column) for column in frame.columns}
    for candidate in candidates:
        if candidate in exact:
            return exact[candidate]
        if candidate.casefold() in folded:
            return folded[candidate.casefold()]
    if required:
        raise KeyError(
            f"None of the required columns {tuple(candidates)} were found. "
            f"Observed columns: {tuple(str(column) for column in frame.columns)}"
        )
    return None


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input table not found: {path}")

    suffix = path.suffix.casefold()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, low_memory=False)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str)
    if suffix in {".geojson", ".json", ".gpkg", ".shp"}:
        return gpd.read_file(path)
    raise ValueError(f"Unsupported table format for {path}")


# ---------------------------------------------------------------------------
# Census-tract identifier normalization
# ---------------------------------------------------------------------------


def _clean_scalar(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def canonical_zone_id(value: Any) -> str:
    """Return a canonical CTUID/zone_id as seven digits plus two decimals.

    Accepted examples:
        4620164
        4620164.0
        4620164.00
        2021S05074620164.00

    Parsing is deliberately *fully anchored*. A malformed or lossy value such
    as ``46204216`` is rejected instead of interpreting its trailing seven
    digits as another tract. Claudia's CSV contains some such CTUID renderings
    for decimal CTNAMEs; those rows are still identified safely through their
    agreeing DGUID and CTNAME fields.

    The function never removes arbitrary ``.0`` substrings and never converts
    string IDs through floating point.
    """

    text = _clean_scalar(value)
    if not text:
        return ""

    match = re.fullmatch(
        r"(?:2021S0507)?(\d{7})(?:\.(\d{1,2}))?",
        text,
    )
    if not match:
        return ""

    integer_part = match.group(1)
    decimal_part = (match.group(2) or "00").ljust(2, "0")
    return f"{integer_part}.{decimal_part}"


def canonical_ctname(value: Any) -> str:
    """Return canonical CTNAME as four digits plus two decimals."""

    text = _clean_scalar(value)
    if not text:
        return ""

    full_zone = canonical_zone_id(text)
    if full_zone:
        return full_zone[3:]

    match = re.search(r"(\d{1,4})(?:\.(\d{1,2}))?$", text)
    if not match:
        return ""
    integer_part = match.group(1).zfill(4)
    decimal_part = (match.group(2) or "00").ljust(2, "0")
    return f"{integer_part}.{decimal_part}"


def canonical_dguid(zone_id: str) -> str:
    if not re.fullmatch(r"\d{7}\.\d{2}", zone_id):
        raise ValueError(f"Cannot derive DGUID from invalid zone_id {zone_id!r}.")
    return f"2021S0507{zone_id}"


def derive_zone_ids(
    frame: pd.DataFrame,
    *,
    source_path: Path,
) -> tuple[pd.Series, IdentityDiagnostics]:
    """Derive one canonical zone_id per row and cross-check all available IDs."""

    identity_series: dict[str, pd.Series] = {}

    for column_name in (
        find_column(frame, ("DGUID", "dguid")),
        find_column(frame, ("zone_id", "unit_id")),
        find_column(frame, ("CTUID", "ctuid")),
    ):
        if column_name and column_name not in identity_series:
            identity_series[column_name] = frame[column_name].map(canonical_zone_id)

    ct_2021_column = find_column(frame, ("ct_2021",))
    if ct_2021_column:
        identity_series[ct_2021_column] = frame[ct_2021_column].map(
            lambda value: (
                f"{CMA_PREFIX}{canonical_ctname(value)}"
                if canonical_ctname(value)
                else ""
            )
        )

    ctname_column = find_column(frame, ("CTNAME", "ctname"))
    if ctname_column:
        identity_series[ctname_column] = frame[ctname_column].map(
            lambda value: (
                f"{CMA_PREFIX}{canonical_ctname(value)}"
                if canonical_ctname(value)
                else ""
            )
        )

    if not identity_series:
        raise KeyError(
            f"No tract identity column found in {source_path}. Expected one of "
            "DGUID, zone_id, unit_id, CTUID, ct_2021, or CTNAME."
        )

    identity_frame = pd.DataFrame(identity_series, index=frame.index)
    nonempty_counts = identity_frame.ne("").sum(axis=1)
    missing_identity_count = int((nonempty_counts == 0).sum())

    mismatch_rows: list[int] = []
    for index, row in identity_frame.iterrows():
        observed = {str(value) for value in row.tolist() if str(value)}
        if len(observed) > 1:
            mismatch_rows.append(int(index) if isinstance(index, (int, np.integer)) else -1)

    if missing_identity_count:
        raise ValueError(
            f"{source_path} contains {missing_identity_count} rows without a valid tract ID."
        )
    if mismatch_rows:
        preview = mismatch_rows[:20]
        raise ValueError(
            f"{source_path} contains {len(mismatch_rows)} rows whose identity "
            f"columns disagree. Row indices: {preview}"
        )

    # Use the leftmost available non-empty identity after all identities agree.
    canonical = identity_frame.replace("", pd.NA).bfill(axis=1).iloc[:, 0].astype("string")
    diagnostics = IdentityDiagnostics(
        source_path=str(source_path),
        row_count=int(len(frame)),
        identity_columns=list(identity_frame.columns),
        mismatch_count=0,
        missing_identity_count=0,
    )
    return canonical, diagnostics


# ---------------------------------------------------------------------------
# Cohort inputs and verification
# ---------------------------------------------------------------------------


def load_claudia_reference(
    path: Path,
    *,
    expected_count: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = read_table(path)
    zone_ids, identity_diagnostics = derive_zone_ids(frame, source_path=path)

    duplicate_ids = sorted(
        zone_ids[zone_ids.duplicated(keep=False)].dropna().astype(str).unique().tolist()
    )
    if duplicate_ids:
        raise ValueError(f"Claudia reference has duplicate tract IDs: {duplicate_ids[:20]}")
    if len(zone_ids) != expected_count:
        raise ValueError(
            f"Expected {expected_count} Claudia reference rows, observed {len(zone_ids)}."
        )
    if zone_ids.nunique(dropna=False) != expected_count:
        raise ValueError(
            "Claudia reference does not contain the expected number of unique tract IDs."
        )

    reference = pd.DataFrame(
        {
            "claudia_source_order": np.arange(len(zone_ids), dtype=np.int64),
            "zone_id": zone_ids.astype(str),
        }
    )
    reference["CTUID"] = reference["zone_id"]
    reference["CTNAME"] = reference["zone_id"].str[3:]
    reference["DGUID"] = reference["zone_id"].map(canonical_dguid)

    # Require all three original Claudia identity fields in the authoritative
    # reference table. This makes accidental use of a weak one-column file fail.
    original_identity_columns = {
        name.casefold() for name in identity_diagnostics.identity_columns
    }
    for required_name in ("ctuid", "ctname", "dguid"):
        if required_name not in original_identity_columns:
            raise ValueError(
                f"Authoritative Claudia reference must include CTUID, CTNAME, and "
                f"DGUID. Missing {required_name.upper()} in {path}."
            )

    diagnostics = {
        **identity_diagnostics.as_dict(),
        "sha256": sha256_file(path),
        "unique_tract_count": int(reference["zone_id"].nunique()),
        "first_zone_id": str(reference.iloc[0]["zone_id"]),
        "last_zone_id": str(reference.iloc[-1]["zone_id"]),
    }
    return reference, diagnostics


def load_benchmark_universe(
    path: Path,
    *,
    expected_count: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = read_table(path)
    zone_ids, identity_diagnostics = derive_zone_ids(frame, source_path=path)

    duplicate_ids = sorted(
        zone_ids[zone_ids.duplicated(keep=False)].dropna().astype(str).unique().tolist()
    )
    if duplicate_ids:
        raise ValueError(f"Benchmark universe has duplicate tract IDs: {duplicate_ids[:20]}")
    if len(zone_ids) != expected_count:
        raise ValueError(
            f"Expected {expected_count} benchmark tracts, observed {len(zone_ids)}."
        )

    universe = pd.DataFrame(
        {
            "source_universe_index": np.arange(len(zone_ids), dtype=np.int64),
            "zone_id": zone_ids.astype(str),
        }
    )
    universe["CTUID"] = universe["zone_id"]
    universe["CTNAME"] = universe["zone_id"].str[3:]
    universe["DGUID"] = universe["zone_id"].map(canonical_dguid)

    diagnostics = {
        **identity_diagnostics.as_dict(),
        "sha256": sha256_file(path),
        "unique_tract_count": int(universe["zone_id"].nunique()),
    }
    return universe, diagnostics


def verify_claudia_table(
    path: Path,
    *,
    expected_zone_ids: set[str],
) -> dict[str, Any]:
    frame = read_table(path)
    zone_ids, identity_diagnostics = derive_zone_ids(frame, source_path=path)
    working = frame.copy()
    working["__zone_id"] = zone_ids.astype(str)

    time_column = find_column(working, TIME_COLUMN_CANDIDATES)
    groups: list[dict[str, Any]] = []

    if time_column:
        if working[time_column].isna().any():
            raise ValueError(f"{path} has missing values in time column {time_column}.")
        for time_value, group in working.groupby(time_column, sort=True, dropna=False):
            group_ids = group["__zone_id"].astype(str)
            duplicates = sorted(
                group_ids[group_ids.duplicated(keep=False)].unique().tolist()
            )
            observed = set(group_ids)
            missing = sorted(expected_zone_ids - observed)
            extra = sorted(observed - expected_zone_ids)
            if duplicates or missing or extra:
                raise ValueError(
                    f"{path} cohort mismatch for {time_column}={time_value!r}: "
                    f"duplicates={duplicates[:10]}, missing={missing[:10]}, "
                    f"extra={extra[:10]}."
                )
            groups.append(
                {
                    "time_value": str(time_value),
                    "row_count": int(len(group)),
                    "unique_tract_count": int(group_ids.nunique()),
                }
            )
    else:
        duplicates = sorted(
            working.loc[
                working["__zone_id"].duplicated(keep=False), "__zone_id"
            ].unique().tolist()
        )
        observed = set(working["__zone_id"].astype(str))
        missing = sorted(expected_zone_ids - observed)
        extra = sorted(observed - expected_zone_ids)
        if duplicates or missing or extra:
            raise ValueError(
                f"{path} cohort mismatch: duplicates={duplicates[:10]}, "
                f"missing={missing[:10]}, extra={extra[:10]}."
            )
        if len(working) != len(expected_zone_ids):
            raise ValueError(
                f"Static Claudia table {path} should contain exactly "
                f"{len(expected_zone_ids)} rows; observed {len(working)}."
            )

    return {
        **identity_diagnostics.as_dict(),
        "sha256": sha256_file(path),
        "status": "PASS",
        "time_column": time_column,
        "time_group_count": len(groups) if time_column else None,
        "time_groups": groups,
        "unique_tract_count": int(working["__zone_id"].nunique()),
    }


def verify_claudia_tables(
    paths: Iterable[Path],
    *,
    expected_zone_ids: set[str],
    allow_missing: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in paths:
        path = Path(path)
        if path in seen:
            continue
        seen.add(path)
        if not path.exists():
            if allow_missing:
                results.append(
                    {
                        "source_path": str(path),
                        "status": "SKIPPED_MISSING",
                    }
                )
                continue
            raise FileNotFoundError(
                f"Required Claudia verification table not found: {path}"
            )
        results.append(
            verify_claudia_table(path, expected_zone_ids=expected_zone_ids)
        )
    return results


# ---------------------------------------------------------------------------
# Crosswalk and geometry construction
# ---------------------------------------------------------------------------


def build_crosswalk(
    universe: pd.DataFrame,
    claudia_reference: pd.DataFrame,
    *,
    reference_path: Path,
    reference_sha256: str,
    expected_excluded_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    universe_ids = set(universe["zone_id"].astype(str))
    claudia_ids = set(claudia_reference["zone_id"].astype(str))

    unmatched_claudia = sorted(claudia_ids - universe_ids)
    if unmatched_claudia:
        raise ValueError(
            "Claudia cohort is not a subset of the benchmark universe. "
            f"Unmatched IDs: {unmatched_claudia[:20]}"
        )

    crosswalk = universe.copy()
    crosswalk["included_in_claudia_484"] = crosswalk["zone_id"].isin(claudia_ids)

    claudia_source_order = dict(
        zip(
            claudia_reference["zone_id"].astype(str),
            claudia_reference["claudia_source_order"].astype(int),
            strict=True,
        )
    )
    crosswalk["claudia_source_order"] = crosswalk["zone_id"].map(claudia_source_order)

    included_ids_in_benchmark_order = crosswalk.loc[
        crosswalk["included_in_claudia_484"], "zone_id"
    ].astype(str).tolist()
    benchmark_index = {
        zone_id: index for index, zone_id in enumerate(included_ids_in_benchmark_order)
    }
    crosswalk["benchmark_tract_index"] = (
        crosswalk["zone_id"].map(benchmark_index).astype("Int64")
    )

    crosswalk["cohort_name"] = COHORT_NAME
    crosswalk["cohort_scope"] = COHORT_SCOPE
    crosswalk["cohort_membership_policy"] = COHORT_MEMBERSHIP_POLICY
    crosswalk["cohort_membership_source_path"] = str(reference_path)
    crosswalk["cohort_membership_source_sha256"] = reference_sha256
    crosswalk["exclusion_reason"] = pd.Series(pd.NA, index=crosswalk.index, dtype="string")
    crosswalk.loc[
        ~crosswalk["included_in_claudia_484"], "exclusion_reason"
    ] = "not_in_claudia_city_montreal_19_boroughs_cohort"

    cohort = crosswalk[crosswalk["included_in_claudia_484"]].copy()
    cohort = cohort.sort_values("benchmark_tract_index", kind="stable").reset_index(drop=True)
    excluded = crosswalk[~crosswalk["included_in_claudia_484"]].copy()
    excluded = excluded.sort_values("source_universe_index", kind="stable").reset_index(drop=True)

    if len(excluded) != expected_excluded_count:
        raise ValueError(
            f"Expected {expected_excluded_count} excluded tracts, observed {len(excluded)}."
        )

    return crosswalk, cohort, excluded


def load_and_align_geometries(
    path: Path,
    *,
    crosswalk: pd.DataFrame,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Tract geometry source not found: {path}")

    geometries = gpd.read_parquet(path)
    if geometries.crs is None:
        raise ValueError(f"Tract geometry source has no CRS: {path}")

    zone_ids, identity_diagnostics = derive_zone_ids(geometries, source_path=path)
    working = geometries[[geometries.geometry.name]].copy()
    working["zone_id"] = zone_ids.astype(str)

    target_ids = set(crosswalk["zone_id"].astype(str))
    working = working[working["zone_id"].isin(target_ids)].copy()

    duplicate_ids = sorted(
        working.loc[working["zone_id"].duplicated(keep=False), "zone_id"]
        .astype(str)
        .unique()
        .tolist()
    )
    observed_ids = set(working["zone_id"].astype(str))
    missing_ids = sorted(target_ids - observed_ids)
    if duplicate_ids or missing_ids:
        raise ValueError(
            f"Geometry alignment failed: duplicates={duplicate_ids[:20]}, "
            f"missing={missing_ids[:20]}."
        )

    aligned = crosswalk.merge(
        working[["zone_id", working.geometry.name]],
        on="zone_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    aligned = gpd.GeoDataFrame(
        aligned,
        geometry=working.geometry.name,
        crs=geometries.crs,
    )

    if aligned.geometry.isna().any() or aligned.geometry.is_empty.any():
        raise ValueError("Aligned tract geometry output contains missing or empty geometry.")
    if (~aligned.geometry.is_valid).any():
        invalid_ids = aligned.loc[~aligned.geometry.is_valid, "zone_id"].tolist()
        raise ValueError(f"Aligned tract geometries are invalid: {invalid_ids[:20]}")

    aligned["geometry_sha256"] = aligned.geometry.map(
        lambda geometry: hashlib.sha256(geometry.wkb).hexdigest()
    )
    aligned = aligned.sort_values("source_universe_index", kind="stable").reset_index(drop=True)

    diagnostics = {
        **identity_diagnostics.as_dict(),
        "sha256": sha256_file(path),
        "source_row_count": int(len(geometries)),
        "matched_geometry_count": int(len(aligned)),
        "crs": str(geometries.crs),
        "geometry_type_counts": {
            str(key): int(value)
            for key, value in aligned.geometry.geom_type.value_counts().items()
        },
        "invalid_geometry_count": int((~aligned.geometry.is_valid).sum()),
        "empty_geometry_count": int(aligned.geometry.is_empty.sum()),
    }
    return aligned, diagnostics


# ---------------------------------------------------------------------------
# Output schemas, reports, and audit
# ---------------------------------------------------------------------------


def schema_payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "cohort_definition": {
            "name": COHORT_NAME,
            "scope": COHORT_SCOPE,
            "membership_policy": COHORT_MEMBERSHIP_POLICY,
            "membership_rule": (
                "Exact canonical tract IDs from Claudia's finalized 484-tract "
                "table. Membership is not inferred from a spatial boundary."
            ),
        },
        "identifier_contract": {
            "zone_id": "Canonical CTUID: seven digits plus two decimals.",
            "CTUID": "Alias of canonical zone_id for external census compatibility.",
            "CTNAME": "Four-digit census-tract name plus two decimals.",
            "DGUID": "2021 census-tract DGUID derived as 2021S0507 + zone_id.",
            "warning": "Identifiers are opaque strings and must never be cast to float.",
        },
        "crosswalk": {
            "primary_key": ["zone_id"],
            "row_contract": "Exactly one row per tract in the 540 source universe.",
            "fields": {
                "source_universe_index": "Zero-based order from the frozen 540 benchmark table.",
                "included_in_claudia_484": "Whether the tract belongs to the publication cohort.",
                "claudia_source_order": "Original order in Claudia's reference table; null if excluded.",
                "benchmark_tract_index": "Contiguous 0..483 index in benchmark order; null if excluded.",
                "exclusion_reason": "Null for included rows; explicit reason for excluded rows.",
            },
        },
        "cohort_table": {
            "primary_key": ["zone_id"],
            "row_contract": "Exactly 484 rows, ordered by benchmark_tract_index.",
        },
        "excluded": {
            "primary_key": ["zone_id"],
            "row_contract": "Exactly 56 benchmark tracts absent from Claudia's City cohort.",
        },
        "geometry_layers": {
            "crs": "Inherited unchanged from the authoritative 2021 tract geometry source.",
            "geometry_hash": "SHA-256 of each geometry's WKB representation.",
        },
    }


def build_report(
    *,
    crosswalk: pd.DataFrame,
    cohort: pd.DataFrame,
    excluded: pd.DataFrame,
    verification_results: Sequence[Mapping[str, Any]],
    inputs: Mapping[str, Any],
) -> str:
    verified_count = sum(result.get("status") == "PASS" for result in verification_results)
    skipped_count = sum(
        result.get("status") == "SKIPPED_MISSING" for result in verification_results
    )

    lines = [
        "# Claudia 484-tract cohort build report",
        "",
        f"- **Status:** PASS",
        f"- **Generated at:** {utc_now_iso()}",
        f"- **Cohort:** `{COHORT_NAME}`",
        f"- **Declared scope:** {COHORT_SCOPE}",
        f"- **540 source-universe tracts:** {len(crosswalk)}",
        f"- **Included cohort tracts:** {len(cohort)}",
        f"- **Excluded tracts retained in source universe:** {len(excluded)}",
        f"- **Claudia tables verified:** {verified_count}",
        f"- **Optional missing tables skipped:** {skipped_count}",
        "",
        "## Membership rule",
        "",
        "The cohort is the exact canonical tract-ID set observed in Claudia's "
        "finalized 484-row static-covariate table. The declared study scope is "
        "the City of Montréal's 19 boroughs. No boundary-derived selection is "
        "allowed to change membership silently.",
        "",
        "## Core invariants",
        "",
        "- 484 unique Claudia tract IDs.",
        "- 540 unique benchmark tract IDs.",
        "- Claudia's 484 IDs are an exact subset of the benchmark universe.",
        "- Exactly 56 benchmark tracts are retained but excluded from this cohort.",
        "- All available Claudia verification tables use the same 484-ID set.",
        "- Every 540 tract has one valid authoritative geometry.",
        "",
        "## Input artifacts",
        "",
        f"- Claudia reference: `{inputs['claudia_reference']['path']}`",
        f"- Benchmark universe: `{inputs['benchmark_universe']['path']}`",
        f"- Tract geometries: `{inputs['tract_geometries']['path']}`",
        "",
        "## Verification tables",
        "",
        "| Status | Rows | Unique tracts | Time column | Path |",
        "|---|---:|---:|---|---|",
    ]
    for result in verification_results:
        lines.append(
            "| {status} | {rows} | {tracts} | {time} | `{path}` |".format(
                status=result.get("status", "UNKNOWN"),
                rows=result.get("row_count", ""),
                tracts=result.get("unique_tract_count", ""),
                time=result.get("time_column") or "—",
                path=result.get("source_path", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Downstream contract",
            "",
            "Every tract-keyed source in `ville_ai_unified_484_v0_ugnnv2` must "
            "be filtered by an exact semi-join to "
            "`claudia_city_montreal_484_cohort.parquet`. Upstream 540-row "
            "artifacts remain untouched.",
            "",
        ]
    )
    return "\n".join(lines)


def output_metadata(path: Path, row_count: int | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "path": str(path),
        "sha256": sha256_file(path),
    }
    if row_count is not None:
        payload["row_count"] = int(row_count)
    return payload


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--claudia-reference-table",
        type=Path,
        default=DEFAULT_CLAUDIA_REFERENCE_TABLE,
    )
    parser.add_argument(
        "--benchmark-table",
        type=Path,
        default=DEFAULT_BENCHMARK_TABLE,
    )
    parser.add_argument(
        "--tract-geometries",
        type=Path,
        default=DEFAULT_TRACT_GEOMETRIES,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--verification-table",
        type=Path,
        action="append",
        default=[],
        help="Additional Claudia table whose unique tract set must equal the cohort.",
    )
    parser.add_argument(
        "--skip-default-verification-tables",
        action="store_true",
        help="Use only explicitly supplied --verification-table paths.",
    )
    parser.add_argument(
        "--allow-missing-verification-tables",
        action="store_true",
        help="Record missing verification tables instead of failing. Not recommended for release builds.",
    )
    parser.add_argument(
        "--expected-claudia-count",
        type=int,
        default=EXPECTED_CLAUDIA_TRACTS,
    )
    parser.add_argument(
        "--expected-universe-count",
        type=int,
        default=EXPECTED_BENCHMARK_TRACTS,
    )
    parser.add_argument(
        "--expected-excluded-count",
        type=int,
        default=EXPECTED_EXCLUDED_TRACTS,
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    claudia_reference, claudia_diagnostics = load_claudia_reference(
        args.claudia_reference_table,
        expected_count=args.expected_claudia_count,
    )
    benchmark_universe, benchmark_diagnostics = load_benchmark_universe(
        args.benchmark_table,
        expected_count=args.expected_universe_count,
    )

    reference_zone_ids = set(claudia_reference["zone_id"].astype(str))
    verification_paths: list[Path] = []
    if not args.skip_default_verification_tables:
        verification_paths.extend(DEFAULT_VERIFICATION_TABLES)
    verification_paths.extend(args.verification_table)
    verification_results = verify_claudia_tables(
        verification_paths,
        expected_zone_ids=reference_zone_ids,
        allow_missing=args.allow_missing_verification_tables,
    )

    crosswalk, cohort, excluded = build_crosswalk(
        benchmark_universe,
        claudia_reference,
        reference_path=args.claudia_reference_table,
        reference_sha256=claudia_diagnostics["sha256"],
        expected_excluded_count=args.expected_excluded_count,
    )

    if len(cohort) != args.expected_claudia_count:
        raise ValueError(
            f"Expected {args.expected_claudia_count} included rows, observed {len(cohort)}."
        )
    if len(crosswalk) != args.expected_universe_count:
        raise ValueError(
            f"Expected {args.expected_universe_count} crosswalk rows, observed {len(crosswalk)}."
        )
    expected_indices = list(range(args.expected_claudia_count))
    observed_indices = cohort["benchmark_tract_index"].astype(int).tolist()
    if observed_indices != expected_indices:
        raise ValueError("benchmark_tract_index is not contiguous from 0 to 483.")

    geometry_universe, geometry_diagnostics = load_and_align_geometries(
        args.tract_geometries,
        crosswalk=crosswalk,
    )
    geometry_cohort = geometry_universe[
        geometry_universe["included_in_claudia_484"]
    ].copy()
    geometry_cohort = geometry_cohort.sort_values(
        "benchmark_tract_index", kind="stable"
    ).reset_index(drop=True)
    geometry_excluded = geometry_universe[
        ~geometry_universe["included_in_claudia_484"]
    ].copy()
    geometry_excluded = geometry_excluded.sort_values(
        "source_universe_index", kind="stable"
    ).reset_index(drop=True)

    paths = {
        "crosswalk": output_dir / "tract_540_to_claudia_484_crosswalk.parquet",
        "cohort": output_dir / "claudia_city_montreal_484_cohort.parquet",
        "excluded": output_dir / "benchmark_540_excluded_from_city_484.parquet",
        "geometry_universe": output_dir / "tract_universe_540_geometries.parquet",
        "geometry_cohort": output_dir / "claudia_city_montreal_484_geometries.parquet",
        "geometry_excluded": output_dir / "benchmark_540_excluded_geometries.parquet",
        "schema": output_dir / "cohort_schema.json",
        "report": output_dir / "cohort_build_report.md",
        "audit": output_dir / "cohort_audit.json",
    }

    atomic_write_parquet(crosswalk, paths["crosswalk"])
    atomic_write_parquet(cohort, paths["cohort"])
    atomic_write_parquet(excluded, paths["excluded"])
    atomic_write_geoparquet(geometry_universe, paths["geometry_universe"])
    atomic_write_geoparquet(geometry_cohort, paths["geometry_cohort"])
    atomic_write_geoparquet(geometry_excluded, paths["geometry_excluded"])
    atomic_write_json(paths["schema"], schema_payload())

    inputs = {
        "claudia_reference": {
            "path": str(args.claudia_reference_table),
            **claudia_diagnostics,
        },
        "benchmark_universe": {
            "path": str(args.benchmark_table),
            **benchmark_diagnostics,
        },
        "tract_geometries": {
            "path": str(args.tract_geometries),
            **geometry_diagnostics,
        },
    }
    report = build_report(
        crosswalk=crosswalk,
        cohort=cohort,
        excluded=excluded,
        verification_results=verification_results,
        inputs=inputs,
    )
    atomic_write_text(paths["report"], report)

    script_path = Path(__file__).resolve()
    audit = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "generated_at_utc": utc_now_iso(),
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "path": str(script_path),
            "sha256": sha256_file(script_path),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "geopandas_version": gpd.__version__,
        },
        "cohort_contract": {
            "name": COHORT_NAME,
            "scope": COHORT_SCOPE,
            "membership_policy": COHORT_MEMBERSHIP_POLICY,
            "expected_claudia_tract_count": int(args.expected_claudia_count),
            "expected_universe_tract_count": int(args.expected_universe_count),
            "expected_excluded_tract_count": int(args.expected_excluded_count),
        },
        "inputs": inputs,
        "verification_tables": verification_results,
        "validation": {
            "source_universe_row_count": int(len(crosswalk)),
            "source_universe_unique_zone_ids": int(crosswalk["zone_id"].nunique()),
            "cohort_row_count": int(len(cohort)),
            "cohort_unique_zone_ids": int(cohort["zone_id"].nunique()),
            "excluded_row_count": int(len(excluded)),
            "excluded_unique_zone_ids": int(excluded["zone_id"].nunique()),
            "unmatched_claudia_ids": [],
            "duplicate_crosswalk_ids": int(crosswalk["zone_id"].duplicated().sum()),
            "duplicate_cohort_ids": int(cohort["zone_id"].duplicated().sum()),
            "contiguous_benchmark_tract_index": True,
            "geometry_count": int(len(geometry_universe)),
            "invalid_geometry_count": int((~geometry_universe.geometry.is_valid).sum()),
        },
        "outputs": {
            "crosswalk": output_metadata(paths["crosswalk"], len(crosswalk)),
            "cohort": output_metadata(paths["cohort"], len(cohort)),
            "excluded": output_metadata(paths["excluded"], len(excluded)),
            "geometry_universe": output_metadata(
                paths["geometry_universe"], len(geometry_universe)
            ),
            "geometry_cohort": output_metadata(
                paths["geometry_cohort"], len(geometry_cohort)
            ),
            "geometry_excluded": output_metadata(
                paths["geometry_excluded"], len(geometry_excluded)
            ),
            "schema": output_metadata(paths["schema"]),
            "report": output_metadata(paths["report"]),
        },
    }
    atomic_write_json(paths["audit"], audit)
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        audit = run(args)
    except Exception as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        fail_audit = {
            "schema_version": SCHEMA_VERSION,
            "status": "FAIL",
            "generated_at_utc": utc_now_iso(),
            "script": {
                "name": SCRIPT_NAME,
                "version": SCRIPT_VERSION,
                "path": str(Path(__file__).resolve()),
            },
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            "requested_inputs": {
                "claudia_reference_table": str(args.claudia_reference_table),
                "benchmark_table": str(args.benchmark_table),
                "tract_geometries": str(args.tract_geometries),
            },
        }
        atomic_write_json(args.output_dir / "cohort_audit.json", fail_audit)
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    validation = audit["validation"]
    print(
        "PASS: built Claudia City cohort with "
        f"{validation['cohort_row_count']} included tracts and "
        f"{validation['excluded_row_count']} retained excluded tracts."
    )
    print(f"Audit: {args.output_dir / 'cohort_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
