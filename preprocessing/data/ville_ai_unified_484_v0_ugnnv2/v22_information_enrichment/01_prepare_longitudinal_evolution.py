#!/usr/bin/env python3
"""Prepare causal longitudinal census and remote-sensing state for G2.2.

Repository target
-----------------
    data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/
        01_prepare_longitudinal_evolution.py

This stage is additive. It never changes the frozen G2/G2.1 materialization or
training-input pack. It reads the frozen 484-tract supervision index, validates
and normalizes the authoritative longitudinal sources, then materializes a
causal as-of state for every tract and prediction origin.

The source families are:

* harmonized census panel, 2001--2021
* Landsat canopy, 2000--2025
* GHSL built-up epochs
* Landsat land-surface temperature, 2000--2025
* Landsat NDBI / imperviousness, 2000--2025
* Landsat NDVI / green cover, 2000--2025

No future observation is interpolated backward. Annual remote-sensing values
become available in January of the following year by default. Census values
become available in January two years after the census year by default. Both
lags are explicit CLI parameters and are recorded in the audit.

For each source feature, the output contains:

* latest causally available level
* change from the previous available observation
* recent annualized slope
* change from the first available observation
* OLS long-term annualized slope

Missing values remain missing. This stage does not impute, scale, normalize,
select on a train/test split, or fit a predictive model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCRIPT_NAME = "01_prepare_longitudinal_evolution.py"
SCRIPT_VERSION = "1.0.2"
SCHEMA_VERSION = "1.0"
STAGE_NAME = "G2.2 longitudinal evolution preparation"

EXPECTED_TRACTS = 484
EXPECTED_TARGET_MONTHS = 53
EXPECTED_OUTPUT_ROWS = EXPECTED_TRACTS * EXPECTED_TARGET_MONTHS

RELEASE_ROOT = Path("data/ville_ai_unified_484_v0_ugnnv2")
WORKSPACE_ROOT = RELEASE_ROOT / "v22_information_enrichment"
BASELINE_MATERIALIZED_ROOT = RELEASE_ROOT / "materialized/present_prediction_v0"
BASELINE_MODEL_INPUT_ROOT = RELEASE_ROOT / "model_inputs/v2_pluvial_drainage_graph_v0"

SUPERVISION_PATH = (
    BASELINE_MATERIALIZED_ROOT
    / "supervision/tract_month_supervision_index.parquet"
)
NODE_INDEX_PATH = BASELINE_MODEL_INPUT_ROOT / "indices/node_index.parquet"
BASELINE_FEATURE_CONTRACT_PATH = (
    BASELINE_MODEL_INPUT_ROOT / "metadata/feature_contract.json"
)
BASELINE_MATERIALIZATION_AUDIT_PATH = (
    BASELINE_MATERIALIZED_ROOT / "metadata/materialization_audit.json"
)

LONGITUDINAL_DIRNAME = "longitudinal"
METADATA_DIRNAME = "metadata"
NORMALIZED_OBSERVATIONS_FILENAME = "normalized_longitudinal_observations.parquet"
STATE_FILENAME = "tract_month_longitudinal_state.parquet"
MASK_FILENAME = "tract_month_longitudinal_observed_mask.parquet"
FEATURE_SCHEMA_FILENAME = "longitudinal_feature_schema.json"
AUDIT_FILENAME = "longitudinal_preparation_audit.json"
VARIABLE_STATS_FILENAME = "longitudinal_variable_stats.csv"
SOURCE_INVENTORY_FILENAME = "longitudinal_source_inventory.csv"

IDENTITY_COLUMNS = (
    "zone_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
)
SUPERVISION_COLUMNS = (
    "example_id",
    *IDENTITY_COLUMNS,
    "history_cutoff_period_month",
    "prediction_origin_period_month",
    "target_period_month",
    "forecast_horizon_months",
)

DERIVATIONS = (
    "latest",
    "recent_delta",
    "recent_slope_per_year",
    "long_term_delta",
    "long_term_slope_per_year",
)

SOURCE_BASE = Path(
    "data/ville_ia_long_term_forecasting_models/modeling inputs/datasets"
)
CENSUS_PATH = SOURCE_BASE / "census_panel/montreal_panel_full_2001_2021.csv"
REMOTE_ROOT = SOURCE_BASE / "remote_sensing_variables"

EXPECTED_SOURCE_HASHES: dict[str, str] = {
    str(CENSUS_PATH): "47596d0e5a4d60553a1b86e82608588628734f02e18f727af8173b7f7156c01c",
    str(REMOTE_ROOT / "ville_montreal_ct_canopy_2000_2011.csv"): "ba7dc920b8c7625fceaf4322d49049f21a85d5813ad139631eb616403e9cf8aa",
    str(REMOTE_ROOT / "ville_montreal_ct_canopy_2012.csv"): "c20458660f268e239880e35f2a06350b5ee2310e2627b3f20f61479b92729033",
    str(REMOTE_ROOT / "ville_montreal_ct_canopy_2013_2025.csv"): "6a2aea4220d70da79c04ff24d579328bd1e845a2c42711a1585982a5d8f3807b",
    str(REMOTE_ROOT / "ville_montreal_ct_ghsl_builtup_epochs.csv"): "cfe3412e752a1feb28b4f860468263c290812f281f91f3f7d19ef302fdf0c787",
    str(REMOTE_ROOT / "ville_montreal_ct_lst_2000_2011.csv"): "0752a46d661a1554f0e02fd1c462c9782e7026c8f4ae0bfbcd132d9a9fb31183",
    str(REMOTE_ROOT / "ville_montreal_ct_lst_2012.csv"): "01a4434c372c23adc523f946e3efbfe95c01d41d329a7e323595f24b0a769630",
    str(REMOTE_ROOT / "ville_montreal_ct_lst_2013_2025.csv"): "ef16b77fa65b70d68e5be4c87a9864e02165011705cf9cd309f7309e3f5d6ef5",
    str(REMOTE_ROOT / "ville_montreal_ct_ndbi_imperv_2000_2011.csv"): "bb1daedf690f8d0f0512793a0c599bf7b1d7a33df8d83b1bab0f08c2debff9e8",
    str(REMOTE_ROOT / "ville_montreal_ct_ndbi_imperv_2012.csv"): "f49aa20e8444a16e0aa288e919be8afc764c27a968716c4aee90beace0206bad",
    str(REMOTE_ROOT / "ville_montreal_ct_ndbi_imperv_2013_2025 (1).csv"): "7d2aa71bf63eae97aef9347be2a592ba3f49e0f715db13a8910cf938d433dfb6",
    str(REMOTE_ROOT / "ville_montreal_ct_ndvi_green_2000_2011.csv"): "0a75c864142ed89a7593876036617288b1834c4bccb418d5e6dd3d55095198a1",
    str(REMOTE_ROOT / "ville_montreal_ct_ndvi_green_2012.csv"): "dca432d70a02154dcbfe33630c530f3a22c3c97e85a88874897cc5ed9f39a032",
    str(REMOTE_ROOT / "ville_montreal_ct_ndvi_green_2013_2025.csv"): "8093097fd30307b68dc61312a56d6ae390453e266d8ad023039bc6a9641bacc5",
}


class LongitudinalPreparationError(RuntimeError):
    """Raised when a source or output violates the frozen G2.2 contract."""


@dataclass(frozen=True)
class FamilySpec:
    name: str
    paths: tuple[Path, ...]
    explicit_feature_columns: tuple[str, ...] | None
    release_lag_years: int
    identity_candidates: tuple[str, ...]
    time_column: str
    quality_columns: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


REMOTE_FAMILY_TEMPLATES: tuple[FamilySpec, ...] = (
    FamilySpec(
        name="canopy",
        paths=(
            REMOTE_ROOT / "ville_montreal_ct_canopy_2000_2011.csv",
            REMOTE_ROOT / "ville_montreal_ct_canopy_2012.csv",
            REMOTE_ROOT / "ville_montreal_ct_canopy_2013_2025.csv",
        ),
        explicit_feature_columns=("canopy_percent", "canopy_area_km2"),
        release_lag_years=1,
        identity_candidates=("DGUID", "CTUID", "CTNAME"),
        time_column="year",
        quality_columns=("n_scenes", "satellite"),
        notes=(
            "Satellite canopy is source-defined and is retained separately from the existing LiDAR canopy snapshot.",
        ),
    ),
    FamilySpec(
        name="ghsl_builtup",
        paths=(REMOTE_ROOT / "ville_montreal_ct_ghsl_builtup_epochs.csv",),
        explicit_feature_columns=("ghsl_built", "ghsl_built_percent"),
        release_lag_years=1,
        identity_candidates=("DGUID", "CTUID", "CTNAME"),
        time_column="year",
        quality_columns=("source",),
        notes=("GHSL values are irregular epochs. Slopes use actual year spacing.",),
    ),
    FamilySpec(
        name="land_surface_temperature",
        paths=(
            REMOTE_ROOT / "ville_montreal_ct_lst_2000_2011.csv",
            REMOTE_ROOT / "ville_montreal_ct_lst_2012.csv",
            REMOTE_ROOT / "ville_montreal_ct_lst_2013_2025.csv",
        ),
        explicit_feature_columns=(
            "lst_median_c",
            "lst_max_c",
            "lst_median_rel",
            "lst_max_rel",
        ),
        release_lag_years=1,
        identity_candidates=("DGUID", "CTUID", "CTNAME"),
        time_column="year",
        quality_columns=("n_scenes", "satellite"),
        notes=(
            "Absolute and source-relative Landsat temperature measures are preserved without cross-sensor correction.",
        ),
    ),
    FamilySpec(
        name="ndbi_impervious",
        paths=(
            REMOTE_ROOT / "ville_montreal_ct_ndbi_imperv_2000_2011.csv",
            REMOTE_ROOT / "ville_montreal_ct_ndbi_imperv_2012.csv",
            REMOTE_ROOT / "ville_montreal_ct_ndbi_imperv_2013_2025 (1).csv",
        ),
        explicit_feature_columns=(
            "NDBI",
            "builtup",
            "imperv_percent",
            "imperv_area_km2",
        ),
        release_lag_years=1,
        identity_candidates=("DGUID", "CTUID", "CTNAME"),
        time_column="year",
        quality_columns=("n_scenes", "satellite", "tract_area_km2"),
        notes=("NDBI and imperviousness measures retain their source-defined scale.",),
    ),
    FamilySpec(
        name="ndvi_green",
        paths=(
            REMOTE_ROOT / "ville_montreal_ct_ndvi_green_2000_2011.csv",
            REMOTE_ROOT / "ville_montreal_ct_ndvi_green_2012.csv",
            REMOTE_ROOT / "ville_montreal_ct_ndvi_green_2013_2025.csv",
        ),
        explicit_feature_columns=(
            "NDVI",
            "green_cover",
            "green_cover_percent",
            "veg_area_km2",
        ),
        release_lag_years=1,
        identity_candidates=("DGUID", "CTUID", "CTNAME"),
        time_column="year",
        quality_columns=("n_scenes", "satellite", "tract_area_km2"),
        notes=("NDVI and green-cover measures retain their source-defined scale.",),
    ),
)

CENSUS_EXCLUDED_COLUMNS = {
    # Source and derived identity/time/provenance fields must never enter the
    # numeric census feature axis. In v1.0.1, the derived canonical ``zone_id``
    # was accidentally selected as numeric, converted from e.g. 4620002.00 to
    # float 4620002.0, and then failed exact cohort-string matching.
    "zone_id",
    "benchmark_tract_index",
    "source_year",
    "source_path",
    "ct_2021",
    "census_year",
    "land_area_km2",
    "source_quality",
    "lowincome_basis",
    "living_alone_basis",
    "hh_method",
    "income_basis",
    "value_basis",
    "rent_basis",
    "shelter30_basis",
    "govtransfer_basis",
    "education_universe",
    "qc_flags",
}

FEATURE_PREFIX = "longitudinal__"
FAMILY_METADATA_SUFFIXES = (
    "latest_source_year",
    "latest_effective_from_period_month",
    "observation_age_months",
    "available_observation_count",
    "latest_n_scenes",
)


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Period):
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
    temporary.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise LongitudinalPreparationError(f"{label} is missing columns: {missing}")


def require_unique(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    duplicated = frame.duplicated(list(columns), keep=False)
    if bool(duplicated.any()):
        examples = frame.loc[duplicated, list(columns)].head(20).to_dict("records")
        raise LongitudinalPreparationError(
            f"{label} contains duplicate keys {tuple(columns)}. Examples: {examples}"
        )


def resolve_repo_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not (root / RELEASE_ROOT).is_dir():
            raise LongitudinalPreparationError(
                f"--repo-root does not contain {RELEASE_ROOT}: {root}"
            )
        return root

    candidates = [Path.cwd(), *Path.cwd().parents]
    script = Path(__file__).resolve()
    candidates.extend([script.parent, *script.parents])
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / RELEASE_ROOT).is_dir():
            return candidate
    raise LongitudinalPreparationError(
        "Could not discover the repository root. Run from the repository root "
        "or pass --repo-root."
    )


def relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise LongitudinalPreparationError(f"Expected JSON object in {path}")
    return payload


def audit_status(payload: Mapping[str, Any]) -> str | None:
    for key in ("status", "overall_status", "validation_status"):
        value = payload.get(key)
        if value is not None:
            return str(value).strip().upper()
    return None


def period_ordinal(value: Any, label: str) -> int:
    try:
        return pd.Period(str(value), freq="M").ordinal
    except Exception as exc:
        raise LongitudinalPreparationError(
            f"Invalid monthly period in {label}: {value!r}"
        ) from exc


def slug(value: str) -> str:
    text = re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_").lower()
    if not text:
        raise LongitudinalPreparationError(f"Could not create feature slug from {value!r}")
    return text


def canonical_zone_id(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise LongitudinalPreparationError("Missing census-tract identifier")
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "<na>"}:
        raise LongitudinalPreparationError("Missing census-tract identifier")

    # Prefer the terminal CTUID component when a full Statistics Canada DGUID is used.
    if "S0507" in text:
        text = text.split("S0507", 1)[1]

    # pandas may render integer-valued CTUIDs as 4620001.0 or scientific notation.
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
        try:
            numeric = float(text)
        except ValueError:
            numeric = math.nan
        if math.isfinite(numeric):
            text = f"{numeric:.2f}"

    match = re.search(r"(\d{7})(?:\.(\d{1,2}))?$", text)
    if not match:
        raise LongitudinalPreparationError(
            f"Could not canonicalize census-tract identifier {value!r}"
        )
    fraction = (match.group(2) or "00").ljust(2, "0")
    return f"{match.group(1)}.{fraction}"


def canonical_montreal_ctname(value: Any) -> str:
    """Expand a short Montréal CTNAME to the canonical 2021 CTUID.

    Claudia's longitudinal census panel stores ``ct_2021`` as a short tract
    name, for example ``6.0`` or ``12.01``, rather than as a complete CTUID.
    Under the frozen Montréal CMA contract these become ``4620006.00`` and
    ``4620012.01`` respectively.
    """

    if value is None:
        raise LongitudinalPreparationError("Missing Montréal CTNAME")
    try:
        if pd.isna(value):
            raise LongitudinalPreparationError("Missing Montréal CTNAME")
    except (TypeError, ValueError):
        pass

    raw = str(value).strip()
    if not raw or raw.casefold() in {"nan", "none", "<na>"}:
        raise LongitudinalPreparationError("Missing Montréal CTNAME")

    # Accept a complete identifier as a defensive convenience, but reduce it
    # to its CTNAME suffix before applying the frozen Montréal prefix.
    try:
        full_zone = canonical_zone_id(raw)
    except LongitudinalPreparationError:
        full_zone = None
    if full_zone is not None:
        short_name = full_zone[3:]
        return f"462{short_name}"

    match = re.fullmatch(r"(\d{1,4})(?:\.(\d{1,2}))?", raw)
    if not match:
        raise LongitudinalPreparationError(
            f"Could not canonicalize Montréal CTNAME {value!r}"
        )

    integer_part = match.group(1).zfill(4)
    decimal_part = (match.group(2) or "00").ljust(2, "0")
    return f"462{integer_part}.{decimal_part}"


def derive_zone_ids(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    label: str,
    *,
    frozen_cohort_zone_ids: set[str] | None = None,
) -> pd.Series:
    for column in candidates:
        if column not in frame.columns:
            continue
        values: list[str | None] = []
        failed = 0
        for value in frame[column].tolist():
            try:
                if str(column).casefold() == "ct_2021":
                    zone_id = canonical_montreal_ctname(value)
                    if (
                        frozen_cohort_zone_ids is not None
                        and zone_id not in frozen_cohort_zone_ids
                    ):
                        raise LongitudinalPreparationError(
                            f"Expanded Montréal CTNAME is outside the frozen cohort: "
                            f"{value!r} -> {zone_id}"
                        )
                else:
                    zone_id = canonical_zone_id(value)
                values.append(zone_id)
            except LongitudinalPreparationError:
                values.append(None)
                failed += 1
        result = pd.Series(values, index=frame.index, dtype="string")
        if failed == 0 and result.notna().all():
            return result
    raise LongitudinalPreparationError(
        f"{label} has no fully valid tract identifier among {tuple(candidates)}"
    )


def coerce_numeric(series: pd.Series, label: str) -> pd.Series:
    original_non_null = series.notna()
    numeric = pd.to_numeric(series, errors="coerce")
    bad = original_non_null & numeric.isna()
    if bool(bad.any()):
        examples = series[bad].astype(str).head(10).tolist()
        raise LongitudinalPreparationError(
            f"{label} contains nonnumeric values. Examples: {examples}"
        )
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise LongitudinalPreparationError(f"{label} contains infinite values")
    return numeric.astype("float64")


def validate_source_hashes(
    repo_root: Path,
    *,
    skip: bool,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative_path, expected_hash in EXPECTED_SOURCE_HASHES.items():
        path = repo_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Required longitudinal source is missing: {path}")
        actual_hash = sha256_file(path)
        matched = actual_hash == expected_hash
        if not skip and not matched:
            raise LongitudinalPreparationError(
                f"Source hash mismatch for {relative_path}: "
                f"expected={expected_hash}, actual={actual_hash}"
            )
        records.append(
            {
                "path": relative_path,
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "hash_matched": matched,
                "size_bytes": path.stat().st_size,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Frozen baseline contract
# ---------------------------------------------------------------------------


def load_frozen_supervision(repo_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    supervision_path = repo_root / SUPERVISION_PATH
    node_index_path = repo_root / NODE_INDEX_PATH
    feature_contract_path = repo_root / BASELINE_FEATURE_CONTRACT_PATH
    materialization_audit_path = repo_root / BASELINE_MATERIALIZATION_AUDIT_PATH

    for path in (
        supervision_path,
        node_index_path,
        feature_contract_path,
        materialization_audit_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Frozen baseline artifact is missing: {path}")

    materialization_audit = read_json(materialization_audit_path)
    status = audit_status(materialization_audit)
    if status != "PASS":
        raise LongitudinalPreparationError(
            f"Frozen Stage 02 materialization audit is not PASS: {status!r}"
        )

    feature_contract = read_json(feature_contract_path)
    if str(feature_contract.get("profile_name")) != "v2_pluvial_drainage_graph_v0":
        raise LongitudinalPreparationError("Unexpected frozen feature-contract profile")

    supervision = pd.read_parquet(supervision_path)
    require_columns(supervision, SUPERVISION_COLUMNS, "frozen supervision index")
    supervision = supervision.loc[:, list(SUPERVISION_COLUMNS)].copy()

    for column in (
        "history_cutoff_period_month",
        "prediction_origin_period_month",
        "target_period_month",
    ):
        supervision[column] = pd.Series(
            [str(pd.Period(str(value), freq="M")) for value in supervision[column]],
            index=supervision.index,
            dtype="string",
        )
    supervision["zone_id"] = supervision["zone_id"].map(canonical_zone_id).astype("string")
    supervision["benchmark_tract_index"] = pd.to_numeric(
        supervision["benchmark_tract_index"], errors="raise"
    ).astype("int64")

    require_unique(supervision, ("zone_id", "target_period_month"), "supervision")
    require_unique(supervision, ("example_id",), "supervision")
    if len(supervision) != EXPECTED_OUTPUT_ROWS:
        raise LongitudinalPreparationError(
            f"Expected {EXPECTED_OUTPUT_ROWS} supervision rows, found {len(supervision)}"
        )
    if supervision["zone_id"].nunique() != EXPECTED_TRACTS:
        raise LongitudinalPreparationError("Supervision does not contain exactly 484 tracts")
    if supervision["target_period_month"].nunique() != EXPECTED_TARGET_MONTHS:
        raise LongitudinalPreparationError("Supervision does not contain exactly 53 target months")

    expected_order = supervision.sort_values(
        ["target_period_month", "benchmark_tract_index"], kind="stable"
    ).index
    if not np.array_equal(expected_order.to_numpy(), np.arange(len(supervision))):
        raise LongitudinalPreparationError(
            "Frozen supervision is not ordered by target month then benchmark tract index"
        )

    cohort_columns = list(IDENTITY_COLUMNS)
    cohort = (
        supervision[cohort_columns]
        .drop_duplicates("benchmark_tract_index")
        .sort_values("benchmark_tract_index", kind="stable")
        .reset_index(drop=True)
    )
    if cohort["benchmark_tract_index"].tolist() != list(range(EXPECTED_TRACTS)):
        raise LongitudinalPreparationError("Frozen benchmark tract index is not 0..483")
    require_unique(cohort, ("zone_id",), "frozen cohort")

    node_index = pd.read_parquet(node_index_path)
    require_columns(node_index, ("zone_id", "benchmark_tract_index"), "node index")
    node_view = node_index[["zone_id", "benchmark_tract_index"]].copy()
    node_view["zone_id"] = node_view["zone_id"].map(canonical_zone_id).astype("string")
    node_view["benchmark_tract_index"] = pd.to_numeric(
        node_view["benchmark_tract_index"], errors="raise"
    ).astype("int64")
    node_view = node_view.sort_values("benchmark_tract_index", kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        cohort[["zone_id", "benchmark_tract_index"]],
        node_view,
        check_dtype=False,
        check_like=False,
    )

    baseline_contract = {
        "supervision_path": relative_to_repo(supervision_path, repo_root),
        "supervision_sha256": sha256_file(supervision_path),
        "node_index_path": relative_to_repo(node_index_path, repo_root),
        "node_index_sha256": sha256_file(node_index_path),
        "feature_contract_path": relative_to_repo(feature_contract_path, repo_root),
        "feature_contract_sha256": sha256_file(feature_contract_path),
        "materialization_audit_path": relative_to_repo(materialization_audit_path, repo_root),
        "materialization_audit_sha256": sha256_file(materialization_audit_path),
        "tract_count": int(supervision["zone_id"].nunique()),
        "target_month_count": int(supervision["target_period_month"].nunique()),
        "row_count": int(len(supervision)),
        "target_start_month": str(supervision["target_period_month"].min()),
        "target_end_month": str(supervision["target_period_month"].max()),
        "prediction_origin_start_month": str(
            supervision["prediction_origin_period_month"].min()
        ),
        "prediction_origin_end_month": str(
            supervision["prediction_origin_period_month"].max()
        ),
    }
    return supervision, cohort, baseline_contract


# ---------------------------------------------------------------------------
# Source normalization
# ---------------------------------------------------------------------------


def census_feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[dict[str, str]]]:
    features: list[str] = []
    exclusions: list[dict[str, str]] = []
    protected_derived_columns = {
        "zone_id",
        "benchmark_tract_index",
        "source_year",
        "source_path",
        "effective_from_period_month",
        "effective_ordinal",
        "family",
    }
    for column in frame.columns:
        name = str(column)
        if name in CENSUS_EXCLUDED_COLUMNS or name in protected_derived_columns:
            exclusions.append(
                {
                    "column": name,
                    "reason": "identity, time, provenance, area, or source-quality field",
                }
            )
            continue
        if name.endswith("_pctile") or name.endswith("_z"):
            exclusions.append(
                {
                    "column": name,
                    "reason": "deterministic percentile or z-score duplicate of a retained raw census measure",
                }
            )
            continue
        numeric = pd.to_numeric(frame[name], errors="coerce")
        non_null = frame[name].notna()
        if bool((non_null & numeric.isna()).any()):
            exclusions.append({"column": name, "reason": "nonnumeric source field"})
            continue
        if not bool(numeric.notna().any()):
            exclusions.append({"column": name, "reason": "all-null source field"})
            continue
        features.append(name)
    if not features:
        raise LongitudinalPreparationError("No census numeric features were selected")
    return features, exclusions


def normalize_family(
    repo_root: Path,
    spec: FamilySpec,
    cohort: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], dict[str, Any], list[dict[str, str]]]:
    source_frames: list[pd.DataFrame] = []
    source_records: list[dict[str, Any]] = []
    excluded_columns: list[dict[str, str]] = []

    for relative_path in spec.paths:
        path = repo_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, low_memory=False)
        require_columns(frame, (spec.time_column,), str(path))
        frame = frame.copy()
        frame["zone_id"] = derive_zone_ids(
            frame,
            spec.identity_candidates,
            str(path),
            frozen_cohort_zone_ids=set(cohort["zone_id"].astype(str)),
        )
        years = pd.to_numeric(frame[spec.time_column], errors="coerce")
        if bool(years.isna().any()):
            raise LongitudinalPreparationError(f"Invalid years in {path}")
        if not bool(np.equal(years.to_numpy(), np.floor(years.to_numpy())).all()):
            raise LongitudinalPreparationError(f"Noninteger years in {path}")
        frame["source_year"] = years.astype("int64")
        frame["source_path"] = relative_to_repo(path, repo_root)
        source_frames.append(frame)
        source_records.append(
            {
                "path": relative_to_repo(path, repo_root),
                "sha256": sha256_file(path),
                "input_rows": int(len(frame)),
                "input_zone_count": int(frame["zone_id"].nunique()),
                "year_min": int(frame["source_year"].min()),
                "year_max": int(frame["source_year"].max()),
                "year_count": int(frame["source_year"].nunique()),
            }
        )

    combined = pd.concat(source_frames, ignore_index=True, sort=False)
    if spec.explicit_feature_columns is None:
        features, excluded_columns = census_feature_columns(combined)
    else:
        features = list(spec.explicit_feature_columns)
    require_columns(combined, features, f"{spec.name} combined source")

    forbidden_feature_columns = {
        "zone_id",
        "benchmark_tract_index",
        "source_year",
        "source_path",
        "effective_from_period_month",
        "effective_ordinal",
        "family",
        spec.time_column,
        *spec.identity_candidates,
    }
    leaked_contract_columns = sorted(
        set(features) & {str(column) for column in forbidden_feature_columns}
    )
    if leaked_contract_columns:
        raise LongitudinalPreparationError(
            f"{spec.name} feature selection leaked identity/time/provenance columns: "
            f"{leaked_contract_columns}"
        )

    for column in features:
        combined[column] = coerce_numeric(combined[column], f"{spec.name}::{column}")

    require_unique(combined, ("zone_id", "source_year"), f"{spec.name} source")

    cohort_ids = set(cohort["zone_id"].astype(str))
    selected = combined[combined["zone_id"].astype(str).isin(cohort_ids)].copy()
    if selected["zone_id"].nunique() != EXPECTED_TRACTS:
        missing = sorted(cohort_ids - set(selected["zone_id"].astype(str)))
        raise LongitudinalPreparationError(
            f"{spec.name} does not cover all frozen tracts. Missing examples: {missing[:20]}"
        )

    selected = selected.merge(
        cohort[["zone_id", "benchmark_tract_index"]],
        on="zone_id",
        how="left",
        validate="many_to_one",
    )
    selected["effective_from_period_month"] = selected["source_year"].map(
        lambda year: f"{int(year) + int(spec.release_lag_years):04d}-01"
    ).astype("string")
    selected["effective_ordinal"] = selected["effective_from_period_month"].map(
        lambda value: period_ordinal(value, f"{spec.name} effective month")
    ).astype("int64")
    selected["family"] = spec.name

    keep_columns = [
        "family",
        "zone_id",
        "benchmark_tract_index",
        "source_year",
        "effective_from_period_month",
        "effective_ordinal",
        "source_path",
        *features,
    ]
    for quality_column in spec.quality_columns:
        if quality_column in selected.columns and quality_column not in keep_columns:
            keep_columns.append(quality_column)
    selected = selected[keep_columns].sort_values(
        ["source_year", "benchmark_tract_index"], kind="stable"
    ).reset_index(drop=True)

    coverage_rows: list[dict[str, Any]] = []
    for year, group in selected.groupby("source_year", sort=True):
        coverage_rows.append(
            {
                "source_year": int(year),
                "cohort_tract_count": int(group["zone_id"].nunique()),
                "row_count": int(len(group)),
                "coverage_fraction": float(group["zone_id"].nunique() / EXPECTED_TRACTS),
            }
        )

    family_record = {
        "family": spec.name,
        "release_lag_years": int(spec.release_lag_years),
        "feature_columns": features,
        "feature_count": len(features),
        "normalized_rows": int(len(selected)),
        "normalized_zone_count": int(selected["zone_id"].nunique()),
        "year_min": int(selected["source_year"].min()),
        "year_max": int(selected["source_year"].max()),
        "year_count": int(selected["source_year"].nunique()),
        "source_files": source_records,
        "coverage_by_year": coverage_rows,
        "quality_columns_retained_for_audit": [
            column for column in spec.quality_columns if column in selected.columns
        ],
        "notes": list(spec.notes),
    }
    return selected, features, family_record, excluded_columns


def normalized_observations_long(
    normalized_by_family: Mapping[str, pd.DataFrame],
    feature_columns_by_family: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    keys = [
        "family",
        "zone_id",
        "benchmark_tract_index",
        "source_year",
        "effective_from_period_month",
        "source_path",
    ]
    for family, frame in normalized_by_family.items():
        features = list(feature_columns_by_family[family])
        part = frame[keys + features].melt(
            id_vars=keys,
            value_vars=features,
            var_name="source_feature_name",
            value_name="source_feature_value",
        )
        part["canonical_source_feature_name"] = part["source_feature_name"].map(slug)
        part["source_feature_observed"] = part["source_feature_value"].notna()
        chunks.append(part)
    result = pd.concat(chunks, ignore_index=True)
    result = result.sort_values(
        ["family", "source_year", "benchmark_tract_index", "source_feature_name"],
        kind="stable",
    ).reset_index(drop=True)
    require_unique(
        result,
        ("family", "zone_id", "source_year", "source_feature_name"),
        "normalized long observations",
    )
    return result


# ---------------------------------------------------------------------------
# Causal state derivation
# ---------------------------------------------------------------------------


def ols_slope(years: np.ndarray, values: np.ndarray) -> float:
    finite = np.isfinite(years) & np.isfinite(values)
    x = years[finite].astype(np.float64, copy=False)
    y = values[finite].astype(np.float64, copy=False)
    if x.size < 2 or np.unique(x).size < 2:
        return math.nan
    x_centered = x - x.mean()
    denominator = float(np.dot(x_centered, x_centered))
    if denominator <= 0.0:
        return math.nan
    return float(np.dot(x_centered, y - y.mean()) / denominator)


def derive_feature_state(years: np.ndarray, values: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(values)
    x = years[finite].astype(np.float64, copy=False)
    y = values[finite].astype(np.float64, copy=False)
    if y.size == 0:
        return {name: math.nan for name in DERIVATIONS}

    latest = float(y[-1])
    earliest = float(y[0])
    if y.size >= 2:
        recent_year_delta = float(x[-1] - x[-2])
        recent_delta = float(y[-1] - y[-2])
        recent_slope = (
            recent_delta / recent_year_delta if recent_year_delta > 0.0 else math.nan
        )
        long_term_delta = float(y[-1] - y[0])
    else:
        recent_delta = math.nan
        recent_slope = math.nan
        long_term_delta = math.nan

    return {
        "latest": latest,
        "recent_delta": recent_delta,
        "recent_slope_per_year": recent_slope,
        "long_term_delta": long_term_delta,
        "long_term_slope_per_year": ols_slope(x, y),
    }


def feature_output_name(family: str, source_feature: str, derivation: str) -> str:
    return f"{FEATURE_PREFIX}{slug(family)}__{slug(source_feature)}__{derivation}"


def metadata_output_name(family: str, suffix: str) -> str:
    return f"{FEATURE_PREFIX}{slug(family)}__{suffix}"


def family_state_at_origin(
    observations: pd.DataFrame,
    *,
    family: str,
    feature_columns: Sequence[str],
    origin_period_month: str,
    cohort: pd.DataFrame,
) -> pd.DataFrame:
    origin_ordinal = period_ordinal(origin_period_month, "prediction origin")
    available = observations[observations["effective_ordinal"] <= origin_ordinal].copy()
    if available.empty:
        result = cohort[["zone_id", "benchmark_tract_index"]].copy()
        result["prediction_origin_period_month"] = origin_period_month
        for feature in feature_columns:
            for derivation in DERIVATIONS:
                result[feature_output_name(family, feature, derivation)] = np.nan
        for suffix in FAMILY_METADATA_SUFFIXES:
            result[metadata_output_name(family, suffix)] = np.nan
        result[metadata_output_name(family, "family_available")] = False
        return result

    available = available.sort_values(
        ["benchmark_tract_index", "source_year"], kind="stable"
    )
    records: list[dict[str, Any]] = []
    for benchmark_index, group in available.groupby("benchmark_tract_index", sort=True):
        group = group.sort_values("source_year", kind="stable")
        latest_row = group.iloc[-1]
        record: dict[str, Any] = {
            "zone_id": str(latest_row["zone_id"]),
            "benchmark_tract_index": int(benchmark_index),
            "prediction_origin_period_month": origin_period_month,
            metadata_output_name(family, "latest_source_year"): float(
                latest_row["source_year"]
            ),
            metadata_output_name(
                family, "latest_effective_from_period_month"
            ): str(latest_row["effective_from_period_month"]),
            metadata_output_name(family, "observation_age_months"): float(
                origin_ordinal - int(latest_row["effective_ordinal"])
            ),
            metadata_output_name(family, "available_observation_count"): float(
                len(group)
            ),
            metadata_output_name(family, "family_available"): True,
        }
        if "n_scenes" in group.columns:
            latest_n_scenes = pd.to_numeric(latest_row.get("n_scenes"), errors="coerce")
            record[metadata_output_name(family, "latest_n_scenes")] = (
                float(latest_n_scenes) if pd.notna(latest_n_scenes) else math.nan
            )
        else:
            record[metadata_output_name(family, "latest_n_scenes")] = math.nan

        years = group["source_year"].to_numpy(dtype=np.float64)
        for feature in feature_columns:
            values = pd.to_numeric(group[feature], errors="coerce").to_numpy(dtype=np.float64)
            state = derive_feature_state(years, values)
            for derivation, value in state.items():
                record[feature_output_name(family, feature, derivation)] = value
        records.append(record)

    state = pd.DataFrame(records)
    state = cohort[["zone_id", "benchmark_tract_index"]].merge(
        state,
        on=["zone_id", "benchmark_tract_index"],
        how="left",
        validate="one_to_one",
    )
    state["prediction_origin_period_month"] = origin_period_month
    family_available_column = metadata_output_name(family, "family_available")
    state[family_available_column] = state[family_available_column].fillna(False).astype(bool)
    return state


def materialize_target_aligned_state(
    supervision: pd.DataFrame,
    cohort: pd.DataFrame,
    normalized_by_family: Mapping[str, pd.DataFrame],
    features_by_family: Mapping[str, Sequence[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    origins = sorted(
        supervision["prediction_origin_period_month"].astype(str).unique().tolist(),
        key=lambda value: pd.Period(value, freq="M").ordinal,
    )

    family_target_states: list[pd.DataFrame] = []
    causal_checks: list[dict[str, Any]] = []
    for family, observations in normalized_by_family.items():
        origin_states: list[pd.DataFrame] = []
        for origin in origins:
            origin_state = family_state_at_origin(
                observations,
                family=family,
                feature_columns=features_by_family[family],
                origin_period_month=origin,
                cohort=cohort,
            )
            latest_effective_column = metadata_output_name(
                family, "latest_effective_from_period_month"
            )
            available_effective = origin_state[latest_effective_column].dropna().astype(str)
            future_count = sum(
                period_ordinal(value, latest_effective_column)
                > period_ordinal(origin, "prediction origin")
                for value in available_effective
            )
            if future_count:
                raise LongitudinalPreparationError(
                    f"{family} selected {future_count} future observations at origin {origin}"
                )
            causal_checks.append(
                {
                    "family": family,
                    "prediction_origin_period_month": origin,
                    "available_tract_count": int(
                        origin_state[metadata_output_name(family, "family_available")].sum()
                    ),
                    "future_selection_count": int(future_count),
                }
            )
            origin_states.append(origin_state)
        family_state = pd.concat(origin_states, ignore_index=True)
        require_unique(
            family_state,
            ("zone_id", "prediction_origin_period_month"),
            f"{family} target-aligned state",
        )
        family_target_states.append(family_state)

    result = supervision[list(SUPERVISION_COLUMNS)].copy()
    for family_state in family_target_states:
        payload = [
            column
            for column in family_state.columns
            if column not in {"benchmark_tract_index"}
        ]
        result = result.merge(
            family_state[payload],
            on=["zone_id", "prediction_origin_period_month"],
            how="left",
            validate="many_to_one",
        )

    if len(result) != len(supervision):
        raise LongitudinalPreparationError("Target-aligned state changed supervision row count")
    if result["example_id"].astype(str).tolist() != supervision["example_id"].astype(str).tolist():
        raise LongitudinalPreparationError("Target-aligned state changed supervision order")
    require_unique(result, ("example_id",), "target-aligned state")

    feature_columns = [column for column in result.columns if column.startswith(FEATURE_PREFIX)]
    value_feature_columns = [
        column
        for column in feature_columns
        if any(column.endswith(f"__{derivation}") for derivation in DERIVATIONS)
    ]
    if not value_feature_columns:
        raise LongitudinalPreparationError("No longitudinal value features were produced")

    mask = result[list(SUPERVISION_COLUMNS)].copy()
    for column in value_feature_columns:
        numeric = pd.to_numeric(result[column], errors="coerce")
        finite = numeric.notna() & np.isfinite(
            numeric.to_numpy(dtype=float, na_value=np.nan)
        )
        mask[column] = finite.astype(bool)

    output_contract = {
        "origin_count": len(origins),
        "origin_start_month": origins[0],
        "origin_end_month": origins[-1],
        "row_count": int(len(result)),
        "value_feature_count": len(value_feature_columns),
        "metadata_feature_count": len(feature_columns) - len(value_feature_columns),
        "causal_checks": causal_checks,
    }
    return result, mask, output_contract


# ---------------------------------------------------------------------------
# Schema, statistics, and audit
# ---------------------------------------------------------------------------


def variable_statistics(
    state: pd.DataFrame,
    mask: pd.DataFrame,
    feature_provenance: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column, provenance in feature_provenance.items():
        values = pd.to_numeric(state[column], errors="coerce")
        finite_mask = values.notna() & np.isfinite(
            values.to_numpy(dtype=float, na_value=np.nan)
        )
        finite = values[finite_mask]
        rows.append(
            {
                "feature_name": column,
                "family": provenance["family"],
                "source_feature_name": provenance["source_feature_name"],
                "derivation": provenance["derivation"],
                "row_count": int(len(values)),
                "observed_count": int(finite_mask.sum()),
                "missing_count": int((~finite_mask).sum()),
                "missing_fraction": float((~finite_mask).mean()),
                "unique_non_null_count": int(finite.nunique(dropna=True)),
                "is_constant_non_null": bool(finite.nunique(dropna=True) <= 1),
                "minimum": float(finite.min()) if len(finite) else None,
                "maximum": float(finite.max()) if len(finite) else None,
                "mean": float(finite.mean()) if len(finite) else None,
                "standard_deviation": float(finite.std(ddof=0)) if len(finite) else None,
                "mask_true_count": int(mask[column].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["family", "source_feature_name", "derivation"], kind="stable"
    ).reset_index(drop=True)


def build_feature_provenance(
    features_by_family: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for family, features in features_by_family.items():
        for source_feature in features:
            for derivation in DERIVATIONS:
                name = feature_output_name(family, source_feature, derivation)
                result[name] = {
                    "family": family,
                    "source_feature_name": source_feature,
                    "canonical_source_feature_name": slug(source_feature),
                    "derivation": derivation,
                    "temporal_role": "causal_asof_longitudinal_state",
                    "model_role": "current_node_enrichment",
                }
    return result


def source_inventory_frame(
    family_records: Sequence[Mapping[str, Any]],
    hash_records: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    expected_by_path = {str(record["path"]): record for record in hash_records}
    rows: list[dict[str, Any]] = []
    for family_record in family_records:
        for source_file in family_record["source_files"]:
            path = str(source_file["path"])
            hash_record = expected_by_path.get(path, {})
            rows.append(
                {
                    "family": family_record["family"],
                    "path": path,
                    "expected_sha256": hash_record.get("expected_sha256"),
                    "actual_sha256": hash_record.get("actual_sha256"),
                    "hash_matched": hash_record.get("hash_matched"),
                    "size_bytes": hash_record.get("size_bytes"),
                    "input_rows": source_file["input_rows"],
                    "input_zone_count": source_file["input_zone_count"],
                    "year_min": source_file["year_min"],
                    "year_max": source_file["year_max"],
                    "year_count": source_file["year_count"],
                    "release_lag_years": family_record["release_lag_years"],
                    "selected_feature_count": family_record["feature_count"],
                }
            )
    return pd.DataFrame(rows).sort_values(["family", "path"], kind="stable")


def output_hashes(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in paths.items()
    }


# ---------------------------------------------------------------------------
# Main stage
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = resolve_repo_root(args.repo_root)
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else (repo_root / WORKSPACE_ROOT).resolve()
    )
    longitudinal_root = output_root / LONGITUDINAL_DIRNAME
    metadata_root = output_root / METADATA_DIRNAME

    print("Verifying frozen G2.1 supervision and tract order")
    supervision, cohort, baseline_contract = load_frozen_supervision(repo_root)

    print("Verifying sealed longitudinal source hashes")
    hash_records = validate_source_hashes(
        repo_root,
        skip=bool(args.skip_source_hash_checks),
    )

    census_spec = FamilySpec(
        name="census",
        paths=(CENSUS_PATH,),
        explicit_feature_columns=None,
        release_lag_years=int(args.census_release_lag_years),
        identity_candidates=("ct_2021",),
        time_column="census_year",
        quality_columns=(
            "source_quality",
            "lowincome_basis",
            "living_alone_basis",
            "hh_method",
            "income_basis",
            "value_basis",
            "rent_basis",
            "shelter30_basis",
            "govtransfer_basis",
            "education_universe",
            "qc_flags",
        ),
        notes=(
            "Raw census measures are retained. Source-provided percentile and z-score duplicates are excluded.",
            "The source ct_2021 field is a short Montréal CTNAME and is expanded with the frozen CMA 462 prefix only when the resulting CTUID belongs to the frozen 484-tract cohort.",
            "Derived identity, time, and provenance fields such as zone_id, source_year, and source_path are explicitly forbidden from the model feature axis.",
            "No inflation adjustment or basis reconciliation is introduced by this stage.",
        ),
    )
    remote_specs = tuple(
        FamilySpec(
            name=spec.name,
            paths=spec.paths,
            explicit_feature_columns=spec.explicit_feature_columns,
            release_lag_years=int(args.remote_sensing_release_lag_years),
            identity_candidates=spec.identity_candidates,
            time_column=spec.time_column,
            quality_columns=spec.quality_columns,
            notes=spec.notes,
        )
        for spec in REMOTE_FAMILY_TEMPLATES
    )
    family_specs = (census_spec, *remote_specs)

    normalized_by_family: dict[str, pd.DataFrame] = {}
    features_by_family: dict[str, list[str]] = {}
    family_records: list[dict[str, Any]] = []
    exclusions_by_family: dict[str, list[dict[str, str]]] = {}

    for spec in family_specs:
        print(f"Normalizing longitudinal family: {spec.name}")
        normalized, features, record, exclusions = normalize_family(
            repo_root,
            spec,
            cohort,
        )
        normalized_by_family[spec.name] = normalized
        features_by_family[spec.name] = features
        family_records.append(record)
        exclusions_by_family[spec.name] = exclusions

    print("Writing normalized source-observation ledger")
    normalized_long = normalized_observations_long(
        normalized_by_family,
        features_by_family,
    )

    print("Materializing causal as-of state for every target month")
    state, mask, output_contract = materialize_target_aligned_state(
        supervision,
        cohort,
        normalized_by_family,
        features_by_family,
    )

    feature_provenance = build_feature_provenance(features_by_family)
    value_feature_names = list(feature_provenance)
    require_columns(state, value_feature_names, "longitudinal state")
    require_columns(mask, value_feature_names, "longitudinal mask")

    print("Computing longitudinal feature statistics")
    stats = variable_statistics(state, mask, feature_provenance)
    default_model_features = stats.loc[
        stats["observed_count"].gt(0) & ~stats["is_constant_non_null"],
        "feature_name",
    ].astype(str).tolist()
    all_null_features = stats.loc[
        stats["observed_count"].eq(0), "feature_name"
    ].astype(str).tolist()
    constant_features = stats.loc[
        stats["observed_count"].gt(0) & stats["is_constant_non_null"],
        "feature_name",
    ].astype(str).tolist()

    family_metadata_columns = [
        column
        for column in state.columns
        if column.startswith(FEATURE_PREFIX) and column not in value_feature_names
    ]

    feature_schema = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE_NAME,
        "script_name": SCRIPT_NAME,
        "script_version": SCRIPT_VERSION,
        "status": "PASS",
        "causal_contract": {
            "selection_time_column": "prediction_origin_period_month",
            "rule": "effective_from_period_month <= prediction_origin_period_month",
            "future_interpolation": False,
            "backward_asof_only": True,
            "remote_sensing_release_lag_years": int(
                args.remote_sensing_release_lag_years
            ),
            "census_release_lag_years": int(args.census_release_lag_years),
        },
        "output_role": "current_node_enrichment",
        "output_grain": "one row per frozen tract and target month",
        "identity_columns": list(SUPERVISION_COLUMNS),
        "source_families": family_records,
        "source_feature_columns_by_family": features_by_family,
        "source_column_exclusions_by_family": exclusions_by_family,
        "derivations": list(DERIVATIONS),
        "all_value_feature_names": value_feature_names,
        "all_value_feature_count": len(value_feature_names),
        "default_model_feature_names": default_model_features,
        "default_model_feature_count": len(default_model_features),
        "constant_feature_names_excluded_from_default": constant_features,
        "all_null_feature_names_excluded_from_default": all_null_features,
        "family_metadata_columns": family_metadata_columns,
        "family_metadata_model_policy": "audit_and_quality_only_not_default_model_input",
        "observed_mask_table": f"{LONGITUDINAL_DIRNAME}/{MASK_FILENAME}",
        "state_table": f"{LONGITUDINAL_DIRNAME}/{STATE_FILENAME}",
        "normalized_observation_table": (
            f"{LONGITUDINAL_DIRNAME}/{NORMALIZED_OBSERVATIONS_FILENAME}"
        ),
        "preprocessing_contract": {
            "imputation": "none",
            "scaling": "none",
            "normalization": "none",
            "train_dependent_transformation": "none",
            "missing_values": "preserved_as_null_with_explicit_observed_mask",
        },
    }

    source_inventory = source_inventory_frame(family_records, hash_records)

    normalized_path = longitudinal_root / NORMALIZED_OBSERVATIONS_FILENAME
    state_path = longitudinal_root / STATE_FILENAME
    mask_path = longitudinal_root / MASK_FILENAME
    schema_path = metadata_root / FEATURE_SCHEMA_FILENAME
    stats_path = metadata_root / VARIABLE_STATS_FILENAME
    source_inventory_path = metadata_root / SOURCE_INVENTORY_FILENAME
    audit_path = metadata_root / AUDIT_FILENAME

    print("Writing longitudinal Parquet tables and metadata")
    atomic_write_parquet(normalized_long, normalized_path)
    atomic_write_parquet(state, state_path)
    atomic_write_parquet(mask, mask_path)
    atomic_write_json(schema_path, feature_schema)
    atomic_write_csv(stats, stats_path)
    atomic_write_csv(source_inventory, source_inventory_path)

    pre_audit_output_paths = {
        "normalized_observations": normalized_path,
        "target_aligned_state": state_path,
        "observed_mask": mask_path,
        "feature_schema": schema_path,
        "variable_statistics": stats_path,
        "source_inventory": source_inventory_path,
    }

    audit = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE_NAME,
        "script_name": SCRIPT_NAME,
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": utc_now_iso(),
        "status": "PASS",
        "repository_root": str(repo_root),
        "output_root": str(output_root),
        "source_hash_checks_skipped": bool(args.skip_source_hash_checks),
        "source_hash_records": hash_records,
        "frozen_baseline_contract": baseline_contract,
        "family_records": family_records,
        "source_column_exclusions_by_family": exclusions_by_family,
        "normalized_observation_contract": {
            "row_count": int(len(normalized_long)),
            "family_count": int(normalized_long["family"].nunique()),
            "tract_count": int(normalized_long["zone_id"].nunique()),
            "duplicate_key_count": int(
                normalized_long.duplicated(
                    ["family", "zone_id", "source_year", "source_feature_name"]
                ).sum()
            ),
        },
        "target_aligned_output_contract": output_contract,
        "state_shape": [int(state.shape[0]), int(state.shape[1])],
        "mask_shape": [int(mask.shape[0]), int(mask.shape[1])],
        "target_row_count": int(len(state)),
        "tract_count": int(state["zone_id"].nunique()),
        "target_month_count": int(state["target_period_month"].nunique()),
        "value_feature_count": len(value_feature_names),
        "default_model_feature_count": len(default_model_features),
        "all_null_feature_count": len(all_null_features),
        "constant_feature_count": len(constant_features),
        "future_observation_selection_count": int(
            sum(
                check["future_selection_count"]
                for check in output_contract["causal_checks"]
            )
        ),
        "no_imputation_or_scaling": True,
        "ready_for_information_enrichment_overlay": True,
        "ready_for_longitudinal_ablation": True,
        "output_hashes": output_hashes(pre_audit_output_paths),
    }
    atomic_write_json(audit_path, audit)

    print("Status: PASS")
    print(
        f"Target-aligned longitudinal state: {len(state):,} rows = "
        f"{state['zone_id'].nunique():,} tracts x "
        f"{state['target_period_month'].nunique():,} target months"
    )
    print(
        f"Prepared longitudinal value features: {len(value_feature_names):,} total, "
        f"{len(default_model_features):,} nonconstant default candidates"
    )
    print(f"Future observation selections: 0")
    print(f"State output: {state_path}")
    print(f"Observed mask: {mask_path}")
    print(f"Feature schema: {schema_path}")
    print(f"Preparation audit: {audit_path}")
    return audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare causal census and remote-sensing longitudinal state for "
            "the frozen 484-tract G2.2 release."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root. Auto-discovered by default.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "G2.2 information-enrichment workspace. Defaults to "
            "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment."
        ),
    )
    parser.add_argument(
        "--remote-sensing-release-lag-years",
        type=int,
        default=1,
        help=(
            "Years after a source year before annual remote-sensing values "
            "become causally available. Default: 1."
        ),
    )
    parser.add_argument(
        "--census-release-lag-years",
        type=int,
        default=2,
        help=(
            "Years after a census year before census values become causally "
            "available. Default: 2."
        ),
    )
    parser.add_argument(
        "--skip-source-hash-checks",
        action="store_true",
        help="Debugging only. Do not use when sealing the G2.2 release.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.remote_sensing_release_lag_years < 0:
        parser.error("--remote-sensing-release-lag-years must be nonnegative")
    if args.census_release_lag_years < 0:
        parser.error("--census-release-lag-years must be nonnegative")
    try:
        run(args)
    except Exception as exc:
        print("Status: FAIL", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
