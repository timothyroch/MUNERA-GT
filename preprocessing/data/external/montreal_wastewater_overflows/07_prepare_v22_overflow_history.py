#!/usr/bin/env python3
"""Prepare the sealed Montréal wastewater-overflow history for G2.2.

This stage is an additive, read-only preparation overlay. It does not rebuild
or modify the v5.1.1 wastewater source release. It consumes the PASS Stage 06
validation release, extracts the frozen 484-tract cohort, preserves every
validated source measurement, creates deterministic log1p model candidates,
and extends the source-support calendar through April 2026 without inventing
zero observations.

Inputs
------
* outputs/historical_memory_v5_1/
  tract_month_wastewater_memory_2013_2025.parquet
* outputs/v22_validation/overflow_v22_source_validation_audit.json
* outputs/v22_validation/overflow_v22_source_schema.json
* outputs/v22_validation/overflow_v22_variable_stats.csv
* 06_validate_v22_overflow_source.py
* data/ville_ai_unified_484_v0_ugnnv2/geography/
  claudia_city_montreal_484_geometries.parquet

Outputs
-------
* outputs/v22_prepared/overflow_v22_canonical_tract_month.parquet
* outputs/v22_prepared/overflow_v22_extended_tract_month.parquet
* outputs/v22_prepared/overflow_v22_preparation_audit.json
* outputs/v22_prepared/overflow_v22_feature_schema.json

Output contracts
----------------
Canonical table
    484 tracts x 120 observed source months, January 2016 through December
    2025. Every source measurement and month-level quality field is preserved.

Extended table
    484 tracts x 124 source-support months, January 2016 through April 2026.
    January-April 2026 rows have overflow_data_available == 0 and null source,
    transformed, and quality-control values. They are unavailable observations,
    not observed zeros.

Temporal safety
    period_month remains the source-memory month. A downstream target-month
    builder must select only period_month < target_month. This script does not
    expose same-target-month or future overflow values.

Feature policy
--------------
All 19 validated local measurements are preserved as raw source columns. A
log1p transform is created for every local measurement because each is
nonnegative and strongly zero-inflated. The default model view uses the 17
nonconstant log1p channels. The two source-defined discharge-direction fields
are retained but excluded from the default view because they are identically
zero over the sealed 2016-2025 release. Month-wide quality-control fields are
provenance and missingness diagnostics, not local physical predictors.

No rolling windows, lagging, imputation, normalization, clipping, or learned
preprocessing are performed here. The later unified history overlay owns
history-window selection, masks, train-only scaling, and model tensor creation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


SCRIPT_NAME = "07_prepare_v22_overflow_history.py"
SCRIPT_VERSION = "1.0.1"
SCHEMA_VERSION = "1.0"

UPSTREAM_VALIDATOR_VERSION = "2.0.0"
UPSTREAM_BUILDER_VERSION = "5.1.1"

EXPECTED_VALIDATOR_SHA256 = (
    "a2223c3c42fb4e1858d370de3f7c224e87bb171d8c108b90e22ca7cf7419d76d"
)
EXPECTED_VALIDATION_AUDIT_SHA256 = (
    "b3175c29b032bcab77953f55d9779346f8aa9ee21ab0cf73c4b99b0206837045"
)
EXPECTED_SOURCE_SCHEMA_SHA256 = (
    "8a7ce623eccedcb48b1ea3963d8645219a36f94009eb9dbb2eeb3eacd73c8312"
)
EXPECTED_VARIABLE_STATS_SHA256 = (
    "f6aa75c794e59c17cbbf84e294d07f7103209ab853a3170beb983196e8b5927c"
)
EXPECTED_SOURCE_PANEL_SHA256 = (
    "5ba023f760f45baa98c57c346cd74ccc3f9d1defa22cd659350f08e6221f6f23"
)
EXPECTED_COHORT_SHA256 = (
    "85ac091d9560d9eeb330533a6f10c978d2eb5ae6ebc0f2073379c2d783fd4d61"
)

EXPECTED_SOURCE_ZONES = 540
EXPECTED_FROZEN_TRACTS = 484
EXPECTED_OBSERVED_MONTHS = 120
EXPECTED_EXTENDED_MONTHS = 124
EXPECTED_CANONICAL_ROWS = EXPECTED_FROZEN_TRACTS * EXPECTED_OBSERVED_MONTHS
EXPECTED_EXTENDED_ROWS = EXPECTED_FROZEN_TRACTS * EXPECTED_EXTENDED_MONTHS
EXPECTED_UNAVAILABLE_EXTENSION_ROWS = (
    EXPECTED_FROZEN_TRACTS * (EXPECTED_EXTENDED_MONTHS - EXPECTED_OBSERVED_MONTHS)
)

SOURCE_START_MONTH = "2016-01"
SOURCE_END_MONTH = "2025-12"
EXTENDED_END_MONTH = "2026-04"

KEY_COLUMNS = ("zone_id", "period_month")
OUTPUT_IDENTITY_COLUMNS = (
    "zone_id",
    "benchmark_tract_index",
    "period_month",
)

LOCAL_MEASUREMENT_COLUMNS = (
    "overflow_total_duration_minutes",
    "overflow_event_day_count",
    "overflow_positive_site_count",
    "overflow_positive_site_day_count",
    "overflow_observed_site_count",
    "overflow_max_site_day_duration_minutes",
    "overflow_mean_positive_site_day_duration_minutes",
    "overflow_non_followed_site_day_count",
    "overflow_invalid_omaeu_site_day_count",
    "overflow_unknown_duration_event_day_count",
    "overflow_uncertain_event_day_count",
    "overflow_rain_duration_minutes",
    "overflow_snowmelt_duration_minutes",
    "overflow_planned_work_duration_minutes",
    "overflow_dry_weather_duration_minutes",
    "overflow_emergency_duration_minutes",
    "overflow_north_discharge_duration_minutes",
    "overflow_south_discharge_duration_minutes",
    "overflow_other_context_duration_minutes",
)

QUALITY_CONTROL_COLUMNS = (
    "overflow_month_total_duration_minutes",
    "overflow_month_mapped_duration_minutes",
    "overflow_month_unresolved_duration_minutes",
    "overflow_month_spatial_duration_coverage_fraction",
    "overflow_month_positive_row_coverage_fraction",
)

AVAILABILITY_COLUMN = "overflow_data_available"

CONSTANT_SOURCE_COLUMNS = (
    "overflow_north_discharge_duration_minutes",
    "overflow_south_discharge_duration_minutes",
)

FEATURE_UNITS: dict[str, str] = {
    "overflow_total_duration_minutes": "minute",
    "overflow_event_day_count": "count",
    "overflow_positive_site_count": "count",
    "overflow_positive_site_day_count": "count",
    "overflow_observed_site_count": "count",
    "overflow_max_site_day_duration_minutes": "minute",
    "overflow_mean_positive_site_day_duration_minutes": "minute",
    "overflow_non_followed_site_day_count": "count",
    "overflow_invalid_omaeu_site_day_count": "count",
    "overflow_unknown_duration_event_day_count": "count",
    "overflow_uncertain_event_day_count": "count",
    "overflow_rain_duration_minutes": "minute",
    "overflow_snowmelt_duration_minutes": "minute",
    "overflow_planned_work_duration_minutes": "minute",
    "overflow_dry_weather_duration_minutes": "minute",
    "overflow_emergency_duration_minutes": "minute",
    "overflow_north_discharge_duration_minutes": "minute",
    "overflow_south_discharge_duration_minutes": "minute",
    "overflow_other_context_duration_minutes": "minute",
}

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2] if len(BASE_DIR.parents) > 2 else BASE_DIR

DEFAULT_SOURCE_DIR = BASE_DIR / "outputs" / "historical_memory_v5_1"
DEFAULT_VALIDATION_DIR = BASE_DIR / "outputs" / "v22_validation"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs" / "v22_prepared"

DEFAULT_SOURCE_PANEL = (
    DEFAULT_SOURCE_DIR / "tract_month_wastewater_memory_2013_2025.parquet"
)
DEFAULT_VALIDATION_AUDIT = (
    DEFAULT_VALIDATION_DIR / "overflow_v22_source_validation_audit.json"
)
DEFAULT_SOURCE_SCHEMA = (
    DEFAULT_VALIDATION_DIR / "overflow_v22_source_schema.json"
)
DEFAULT_VARIABLE_STATS = (
    DEFAULT_VALIDATION_DIR / "overflow_v22_variable_stats.csv"
)
DEFAULT_VALIDATOR_SCRIPT = BASE_DIR / "06_validate_v22_overflow_source.py"
DEFAULT_COHORT = (
    REPO_ROOT
    / "data"
    / "ville_ai_unified_484_v0_ugnnv2"
    / "geography"
    / "claudia_city_montreal_484_geometries.parquet"
)

DEFAULT_CANONICAL_OUTPUT = (
    DEFAULT_OUTPUT_DIR / "overflow_v22_canonical_tract_month.parquet"
)
DEFAULT_EXTENDED_OUTPUT = (
    DEFAULT_OUTPUT_DIR / "overflow_v22_extended_tract_month.parquet"
)
DEFAULT_AUDIT_OUTPUT = (
    DEFAULT_OUTPUT_DIR / "overflow_v22_preparation_audit.json"
)
DEFAULT_SCHEMA_OUTPUT = (
    DEFAULT_OUTPUT_DIR / "overflow_v22_feature_schema.json"
)


class PreparationError(RuntimeError):
    """Raised when a G2.2 overflow preparation contract is violated."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not path.is_file():
        raise PreparationError(f"{label} is not a regular file: {path}")
    if path.stat().st_size == 0:
        raise PreparationError(f"{label} is empty: {path}")


def read_json(path: Path, label: str) -> dict[str, Any]:
    require_file(path, label)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreparationError(f"Cannot read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PreparationError(f"{label} root must be a JSON object: {path}")
    return payload


def read_csv(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as exc:
        raise PreparationError(f"Cannot read {label} {path}: {exc}") from exc


def read_parquet(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    try:
        frame = pd.read_parquet(path, engine="pyarrow")
    except ImportError as exc:
        raise PreparationError(
            "Parquet input requires pyarrow in the active environment."
        ) from exc
    except Exception as exc:
        raise PreparationError(f"Cannot read {label} {path}: {exc}") from exc
    if not isinstance(frame, pd.DataFrame):
        raise PreparationError(f"{label} did not decode as a DataFrame.")
    return frame


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            default=json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    if temporary.exists():
        temporary.unlink()
    try:
        frame.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
            compression="zstd",
        )
    except ImportError as exc:
        raise PreparationError(
            "Parquet output requires pyarrow in the active environment."
        ) from exc
    except Exception as exc:
        if temporary.exists():
            temporary.unlink()
        raise PreparationError(f"Cannot write Parquet output {path}: {exc}") from exc
    temporary.replace(path)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.Period):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def canonical_zone_id(value: Any) -> str:
    text = str(value).strip()
    if text.startswith("2021S0507"):
        text = text[len("2021S0507") :]
    match = re.fullmatch(r"(\d{7})(?:\.(\d{1,2}))?", text)
    if not match:
        raise PreparationError(f"Invalid census-tract identifier: {value!r}")
    decimals = (match.group(2) or "00").ljust(2, "0")
    return f"{match.group(1)}.{decimals}"


def month_axis(start: str, end: str) -> list[str]:
    periods = pd.period_range(start=start, end=end, freq="M")
    return [str(period) for period in periods]


def normalize_month(values: pd.Series, label: str) -> pd.Series:
    try:
        periods = pd.PeriodIndex(values.astype(str), freq="M")
    except Exception as exc:
        raise PreparationError(f"{label} contains invalid monthly values.") from exc
    return pd.Series(periods.astype(str), index=values.index, dtype="string")


def require_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
    label: str,
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise PreparationError(f"{label} is missing columns: {missing}")


def require_unique(
    frame: pd.DataFrame,
    columns: Sequence[str],
    label: str,
) -> None:
    duplicated = frame.duplicated(list(columns), keep=False)
    if bool(duplicated.any()):
        examples = frame.loc[duplicated, list(columns)].head(20).to_dict("records")
        raise PreparationError(
            f"{label} contains duplicate keys {tuple(columns)}. Examples: {examples}"
        )


def transformed_feature_name(source_column: str) -> str:
    prefix = "overflow_"
    if not source_column.startswith(prefix):
        raise PreparationError(
            f"Cannot derive transformed name for {source_column!r}."
        )
    return "overflow_log1p_" + source_column[len(prefix) :]


TRANSFORMED_FEATURE_COLUMNS = tuple(
    transformed_feature_name(column) for column in LOCAL_MEASUREMENT_COLUMNS
)
TRANSFORMED_BY_SOURCE = dict(
    zip(LOCAL_MEASUREMENT_COLUMNS, TRANSFORMED_FEATURE_COLUMNS, strict=True)
)
DEFAULT_MODEL_FEATURE_COLUMNS = tuple(
    TRANSFORMED_BY_SOURCE[column]
    for column in LOCAL_MEASUREMENT_COLUMNS
    if column not in CONSTANT_SOURCE_COLUMNS
)

OUTPUT_VALUE_COLUMNS = (
    *LOCAL_MEASUREMENT_COLUMNS,
    *TRANSFORMED_FEATURE_COLUMNS,
    *QUALITY_CONTROL_COLUMNS,
)
OUTPUT_COLUMNS = (
    *OUTPUT_IDENTITY_COLUMNS,
    *LOCAL_MEASUREMENT_COLUMNS,
    *TRANSFORMED_FEATURE_COLUMNS,
    *QUALITY_CONTROL_COLUMNS,
    AVAILABILITY_COLUMN,
)


def verify_fixed_seal_hashes(
    *,
    validator_script: Path,
    validation_audit: Path,
    source_schema: Path,
    variable_stats: Path,
    source_panel: Path,
    cohort: Path,
    enabled: bool,
) -> dict[str, Any]:
    paths = {
        "validator_script": validator_script,
        "validation_audit": validation_audit,
        "source_schema": source_schema,
        "variable_stats": variable_stats,
        "source_panel": source_panel,
        "frozen_484_tract_cohort": cohort,
    }
    expected = {
        "validator_script": EXPECTED_VALIDATOR_SHA256,
        "validation_audit": EXPECTED_VALIDATION_AUDIT_SHA256,
        "source_schema": EXPECTED_SOURCE_SCHEMA_SHA256,
        "variable_stats": EXPECTED_VARIABLE_STATS_SHA256,
        "source_panel": EXPECTED_SOURCE_PANEL_SHA256,
        "frozen_484_tract_cohort": EXPECTED_COHORT_SHA256,
    }
    observed: dict[str, str] = {}
    mismatches: dict[str, dict[str, str]] = {}
    for key, path in paths.items():
        require_file(path, key.replace("_", " "))
        digest = sha256_file(path)
        observed[key] = digest
        if enabled and digest != expected[key]:
            mismatches[key] = {
                "expected": expected[key],
                "observed": digest,
            }
    if mismatches:
        raise PreparationError(
            "The sealed Stage 06 release changed. Hash mismatches: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return {
        "status": "PASS",
        "fixed_seal_hash_check_enabled": enabled,
        "all_hashes_match": not mismatches,
        "expected_sha256": expected,
        "observed_sha256": observed,
        "mismatches": mismatches,
    }


def validate_stage06_release(
    audit: Mapping[str, Any],
    schema: Mapping[str, Any],
    stats: pd.DataFrame,
    *,
    source_panel: Path,
    source_schema_path: Path,
    variable_stats_path: Path,
    validator_script: Path,
) -> dict[str, Any]:
    if audit.get("status") != "PASS":
        raise PreparationError("Stage 06 validation status is not PASS.")

    processor = audit.get("processor")
    if not isinstance(processor, Mapping):
        raise PreparationError("Stage 06 audit has no processor object.")
    if processor.get("version") != UPSTREAM_VALIDATOR_VERSION:
        raise PreparationError(
            "Expected Stage 06 validator version "
            f"{UPSTREAM_VALIDATOR_VERSION}, found {processor.get('version')!r}."
        )
    if processor.get("sha256") != sha256_file(validator_script):
        raise PreparationError(
            "Stage 06 audit processor hash does not match the validator script."
        )

    readiness = audit.get("readiness")
    if not isinstance(readiness, Mapping):
        raise PreparationError("Stage 06 audit has no readiness object.")
    required_readiness = {
        "all_19_measurements_reconstructed_from_daily": True,
        "ready_for_07_prepare_v22_overflow_history": True,
        "v22_2016_2025_source_ready": True,
        "v22_frozen_484_membership_ready": True,
    }
    for key, expected_value in required_readiness.items():
        if readiness.get(key) is not expected_value:
            raise PreparationError(f"Stage 06 readiness.{key} is not true.")

    upstream = audit.get("upstream_audit_validation")
    if not isinstance(upstream, Mapping):
        raise PreparationError("Stage 06 audit has no upstream validation object.")
    if upstream.get("script_version") != UPSTREAM_BUILDER_VERSION:
        raise PreparationError(
            "Expected overflow builder version "
            f"{UPSTREAM_BUILDER_VERSION}, found {upstream.get('script_version')!r}."
        )
    if upstream.get("production_ready") is not True:
        raise PreparationError("The upstream 2016-2025 source is not production-ready.")

    reaggregation = audit.get("independent_daily_to_monthly_reaggregation")
    if not isinstance(reaggregation, Mapping):
        raise PreparationError("Stage 06 audit has no independent reconstruction.")
    if reaggregation.get("all_19_measurements_reproduced") is not True:
        raise PreparationError("Stage 06 did not reproduce all 19 measurements.")
    if reaggregation.get("all_5_month_quality_fields_reproduced") is not True:
        raise PreparationError("Stage 06 did not reproduce all five quality fields.")
    if int(reaggregation.get("total_feature_value_mismatch_count", -1)) != 0:
        raise PreparationError("Stage 06 recorded feature reconstruction mismatches.")

    panel_validation = audit.get("panel_validation")
    if not isinstance(panel_validation, Mapping):
        raise PreparationError("Stage 06 audit has no panel_validation object.")
    expected_panel_values = {
        "zone_count": EXPECTED_SOURCE_ZONES,
        "production_rows": EXPECTED_SOURCE_ZONES * EXPECTED_OBSERVED_MONTHS,
        "duplicate_key_count": 0,
    }
    for key, expected_value in expected_panel_values.items():
        if int(panel_validation.get(key, -1)) != expected_value:
            raise PreparationError(
                f"Stage 06 panel_validation.{key} does not equal {expected_value}."
            )

    frozen = audit.get("frozen_cohort_alignment")
    if not isinstance(frozen, Mapping):
        raise PreparationError("Stage 06 audit has no frozen cohort alignment.")
    if int(frozen.get("frozen_tract_count", -1)) != EXPECTED_FROZEN_TRACTS:
        raise PreparationError("Stage 06 frozen cohort is not exactly 484 tracts.")
    if int(frozen.get("frozen_production_row_count", -1)) != EXPECTED_CANONICAL_ROWS:
        raise PreparationError("Stage 06 frozen production row count changed.")

    if schema.get("schema_version") != "2.0":
        raise PreparationError("Unexpected Stage 06 source schema version.")
    if schema.get("local_measurement_columns") != list(LOCAL_MEASUREMENT_COLUMNS):
        raise PreparationError("Stage 06 local measurement axis changed.")
    if schema.get("quality_control_columns") != list(QUALITY_CONTROL_COLUMNS):
        raise PreparationError("Stage 06 quality-control axis changed.")
    if schema.get("availability_column") != AVAILABILITY_COLUMN:
        raise PreparationError("Stage 06 availability column changed.")

    period_contract = schema.get("period_contract")
    if not isinstance(period_contract, Mapping):
        raise PreparationError("Stage 06 schema has no period contract.")
    if period_contract.get("production_start") != SOURCE_START_MONTH:
        raise PreparationError("Stage 06 production start month changed.")
    if period_contract.get("production_end") != SOURCE_END_MONTH:
        raise PreparationError("Stage 06 production end month changed.")

    temporal_contract = schema.get("temporal_contract")
    if not isinstance(temporal_contract, Mapping):
        raise PreparationError("Stage 06 schema has no temporal contract.")
    if temporal_contract.get("memory_month_must_be_strictly_before_target_month") is not True:
        raise PreparationError("Stage 06 temporal leakage contract changed.")

    outputs = audit.get("outputs")
    if not isinstance(outputs, Mapping):
        raise PreparationError("Stage 06 audit has no outputs object.")
    for key, path in (
        ("source_schema", source_schema_path),
        ("variable_stats", variable_stats_path),
    ):
        record = outputs.get(key)
        if not isinstance(record, Mapping):
            raise PreparationError(f"Stage 06 audit has no outputs.{key} record.")
        if record.get("sha256") != sha256_file(path):
            raise PreparationError(f"Stage 06 outputs.{key} hash mismatch.")

    inputs = audit.get("inputs")
    if not isinstance(inputs, Mapping):
        raise PreparationError("Stage 06 audit has no inputs object.")
    source_record = inputs.get("tract_month_parquet")
    if not isinstance(source_record, Mapping):
        raise PreparationError("Stage 06 audit has no tract-month input record.")
    if source_record.get("sha256") != sha256_file(source_panel):
        raise PreparationError("Source panel hash differs from the Stage 06 release.")

    require_columns(
        stats,
        (
            "feature_name",
            "feature_role",
            "unit",
            "production_non_null_count",
            "production_min",
            "production_max",
        ),
        "Stage 06 variable statistics",
    )
    expected_stats_axis = (
        *LOCAL_MEASUREMENT_COLUMNS,
        *QUALITY_CONTROL_COLUMNS,
        AVAILABILITY_COLUMN,
    )
    observed_stats_axis = tuple(stats["feature_name"].astype(str).tolist())
    if observed_stats_axis != expected_stats_axis:
        raise PreparationError("Stage 06 variable-statistics feature axis changed.")

    by_feature = stats.set_index("feature_name", drop=False)
    for column in LOCAL_MEASUREMENT_COLUMNS:
        row = by_feature.loc[column]
        if str(row["feature_role"]) != "local_measurement":
            raise PreparationError(f"Unexpected role for {column}.")
        if int(row["production_non_null_count"]) != (
            EXPECTED_SOURCE_ZONES * EXPECTED_OBSERVED_MONTHS
        ):
            raise PreparationError(f"Incomplete production statistics for {column}.")
        minimum = float(row["production_min"])
        if minimum < -1.0e-12:
            raise PreparationError(f"{column} is negative in Stage 06 statistics.")

    observed_constant = tuple(
        column
        for column in LOCAL_MEASUREMENT_COLUMNS
        if np.isclose(
            float(by_feature.loc[column, "production_min"]),
            float(by_feature.loc[column, "production_max"]),
            rtol=0.0,
            atol=0.0,
        )
    )
    if observed_constant != CONSTANT_SOURCE_COLUMNS:
        raise PreparationError(
            "The constant local-feature set changed. "
            f"Expected {CONSTANT_SOURCE_COLUMNS}, observed {observed_constant}."
        )

    return {
        "status": "PASS",
        "validator_version": processor.get("version"),
        "builder_version": upstream.get("script_version"),
        "all_19_measurements_reconstructed": True,
        "all_5_quality_fields_reconstructed": True,
        "stage07_readiness_confirmed": True,
        "constant_source_columns": list(observed_constant),
    }


def normalize_source_panel(
    frame: pd.DataFrame,
    source_schema: Mapping[str, Any],
) -> pd.DataFrame:
    expected_columns = tuple(source_schema.get("panel_columns_in_physical_order", ()))
    if not expected_columns:
        raise PreparationError("Source schema has no physical panel column order.")
    if tuple(frame.columns) != expected_columns:
        raise PreparationError(
            "Source panel physical column order differs from the Stage 06 schema."
        )

    normalized = frame.copy()
    normalized["zone_id"] = normalized["zone_id"].map(canonical_zone_id).astype("string")
    normalized["period_month"] = normalize_month(
        normalized["period_month"],
        "source panel period_month",
    )
    for column in (*LOCAL_MEASUREMENT_COLUMNS, *QUALITY_CONTROL_COLUMNS):
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    normalized[AVAILABILITY_COLUMN] = pd.to_numeric(
        normalized[AVAILABILITY_COLUMN],
        errors="raise",
    ).astype("int8")
    return normalized


def load_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    require_columns(frame, ("zone_id", "benchmark_tract_index"), "frozen cohort")
    cohort = frame.loc[:, ["zone_id", "benchmark_tract_index"]].copy()
    cohort["zone_id"] = cohort["zone_id"].map(canonical_zone_id).astype("string")
    cohort["benchmark_tract_index"] = pd.to_numeric(
        cohort["benchmark_tract_index"],
        errors="raise",
    )
    if not np.equal(cohort["benchmark_tract_index"] % 1, 0).all():
        raise PreparationError("Frozen benchmark indices are not integers.")
    cohort["benchmark_tract_index"] = cohort["benchmark_tract_index"].astype("int64")

    if len(cohort) != EXPECTED_FROZEN_TRACTS:
        raise PreparationError("Frozen cohort does not contain exactly 484 rows.")
    require_unique(cohort, ("zone_id",), "frozen cohort")
    require_unique(cohort, ("benchmark_tract_index",), "frozen cohort")
    expected_indices = list(range(EXPECTED_FROZEN_TRACTS))
    if sorted(cohort["benchmark_tract_index"].tolist()) != expected_indices:
        raise PreparationError("Frozen benchmark indices are not exactly 0..483.")

    return cohort.sort_values("benchmark_tract_index", kind="stable").reset_index(drop=True)


def validate_source_production_panel(
    source: pd.DataFrame,
    cohort: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    production = source.loc[
        source["period_month"].between(SOURCE_START_MONTH, SOURCE_END_MONTH)
    ].copy()

    expected_source_rows = EXPECTED_SOURCE_ZONES * EXPECTED_OBSERVED_MONTHS
    if len(production) != expected_source_rows:
        raise PreparationError(
            f"Production source expected {expected_source_rows:,} rows, "
            f"found {len(production):,}."
        )
    if production["zone_id"].nunique() != EXPECTED_SOURCE_ZONES:
        raise PreparationError("Production source does not contain 540 zones.")
    if production["period_month"].nunique() != EXPECTED_OBSERVED_MONTHS:
        raise PreparationError("Production source does not contain 120 months.")
    require_unique(production, KEY_COLUMNS, "production source panel")

    expected_months = month_axis(SOURCE_START_MONTH, SOURCE_END_MONTH)
    observed_months = sorted(production["period_month"].unique().tolist())
    if observed_months != expected_months:
        raise PreparationError("Production source month axis is not continuous.")
    if not production[AVAILABILITY_COLUMN].eq(1).all():
        raise PreparationError("At least one 2016-2025 source row is unavailable.")

    values = production.loc[
        :, [*LOCAL_MEASUREMENT_COLUMNS, *QUALITY_CONTROL_COLUMNS]
    ].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise PreparationError("Production source contains null or infinite values.")
    local_values = production.loc[:, LOCAL_MEASUREMENT_COLUMNS].to_numpy(dtype=np.float64)
    if (local_values < 0.0).any():
        raise PreparationError("Production local measurements contain negative values.")

    source_zones = set(production["zone_id"].astype(str))
    missing = sorted(set(cohort["zone_id"].astype(str)) - source_zones)
    if missing:
        raise PreparationError(f"Frozen cohort zones missing from source: {missing}")

    frozen = production.merge(
        cohort,
        on="zone_id",
        how="inner",
        validate="many_to_one",
    )
    if len(frozen) != EXPECTED_CANONICAL_ROWS:
        raise PreparationError(
            f"Frozen source subset expected {EXPECTED_CANONICAL_ROWS:,} rows, "
            f"found {len(frozen):,}."
        )
    counts = frozen.groupby("period_month", sort=True)["zone_id"].nunique()
    if not counts.eq(EXPECTED_FROZEN_TRACTS).all():
        raise PreparationError("At least one observed month lacks all 484 tracts.")

    return frozen, {
        "status": "PASS",
        "source_zone_count": int(production["zone_id"].nunique()),
        "source_month_count": int(production["period_month"].nunique()),
        "source_row_count": int(len(production)),
        "frozen_tract_count": int(frozen["zone_id"].nunique()),
        "frozen_month_count": int(frozen["period_month"].nunique()),
        "frozen_row_count": int(len(frozen)),
        "missing_frozen_zone_ids": missing,
    }


def add_deterministic_transforms(frame: pd.DataFrame) -> pd.DataFrame:
    transformed = frame.copy()
    for source_column, output_column in TRANSFORMED_BY_SOURCE.items():
        values = pd.to_numeric(transformed[source_column], errors="coerce")
        available = values.notna()
        if bool((values.loc[available] < 0.0).any()):
            raise PreparationError(
                f"Cannot apply log1p to negative values in {source_column}."
            )
        result = pd.Series(np.nan, index=transformed.index, dtype="float64")
        result.loc[available] = np.log1p(values.loc[available].to_numpy(dtype=np.float64))
        transformed[output_column] = result
    return transformed


def build_canonical_table(frozen_source: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    canonical = frozen_source.loc[
        :,
        [
            "zone_id",
            "benchmark_tract_index",
            "period_month",
            *LOCAL_MEASUREMENT_COLUMNS,
            *QUALITY_CONTROL_COLUMNS,
            AVAILABILITY_COLUMN,
        ],
    ].copy()
    canonical = add_deterministic_transforms(canonical)
    canonical = canonical.loc[:, OUTPUT_COLUMNS]
    canonical = canonical.sort_values(
        ["benchmark_tract_index", "period_month"],
        kind="stable",
    ).reset_index(drop=True)

    if len(canonical) != EXPECTED_CANONICAL_ROWS:
        raise PreparationError("Canonical table row count changed during preparation.")
    require_unique(canonical, KEY_COLUMNS, "canonical table")
    if not canonical[AVAILABILITY_COLUMN].eq(1).all():
        raise PreparationError("Canonical table contains unavailable rows.")
    if canonical.loc[:, OUTPUT_VALUE_COLUMNS].isna().any().any():
        raise PreparationError("Canonical table contains null feature values.")

    max_transform_error = 0.0
    for source_column, transformed_column in TRANSFORMED_BY_SOURCE.items():
        expected = np.log1p(canonical[source_column].to_numpy(dtype=np.float64))
        observed = canonical[transformed_column].to_numpy(dtype=np.float64)
        error = float(np.max(np.abs(expected - observed))) if len(observed) else 0.0
        max_transform_error = max(max_transform_error, error)
        if not np.array_equal(expected, observed):
            raise PreparationError(
                f"Deterministic log1p reconstruction failed for {source_column}."
            )

    for column in CONSTANT_SOURCE_COLUMNS:
        if not canonical[column].eq(0.0).all():
            raise PreparationError(f"Expected constant-zero source field changed: {column}")
        if not canonical[TRANSFORMED_BY_SOURCE[column]].eq(0.0).all():
            raise PreparationError(
                f"Expected constant-zero transformed field changed: {column}"
            )

    return canonical, {
        "status": "PASS",
        "row_count": int(len(canonical)),
        "tract_count": int(canonical["zone_id"].nunique()),
        "month_count": int(canonical["period_month"].nunique()),
        "first_month": str(canonical["period_month"].min()),
        "last_month": str(canonical["period_month"].max()),
        "raw_local_feature_count": len(LOCAL_MEASUREMENT_COLUMNS),
        "transformed_feature_count": len(TRANSFORMED_FEATURE_COLUMNS),
        "default_model_feature_count": len(DEFAULT_MODEL_FEATURE_COLUMNS),
        "maximum_log1p_reconstruction_error": max_transform_error,
        "all_observations_available": True,
        "duplicate_key_count": 0,
    }


def build_extended_table(
    canonical: pd.DataFrame,
    cohort: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    months = month_axis(SOURCE_START_MONTH, EXTENDED_END_MONTH)
    grid = pd.MultiIndex.from_product(
        [cohort["benchmark_tract_index"].tolist(), months],
        names=["benchmark_tract_index", "period_month"],
    ).to_frame(index=False)
    grid = grid.merge(
        cohort,
        on="benchmark_tract_index",
        how="left",
        validate="many_to_one",
    )
    grid = grid.loc[:, ["zone_id", "benchmark_tract_index", "period_month"]]

    # The source panel uses pandas' nullable StringDtype after canonical
    # normalization, while MultiIndex.from_product otherwise creates an
    # object-typed month column from Python strings. Align all identity dtypes
    # before the merge so the extended table reproduces the canonical source
    # rows exactly, including their declared schema.
    for column in OUTPUT_IDENTITY_COLUMNS:
        grid[column] = grid[column].astype(canonical[column].dtype)

    payload_columns = [
        *LOCAL_MEASUREMENT_COLUMNS,
        *TRANSFORMED_FEATURE_COLUMNS,
        *QUALITY_CONTROL_COLUMNS,
        AVAILABILITY_COLUMN,
    ]
    extended = grid.merge(
        canonical.loc[:, [*OUTPUT_IDENTITY_COLUMNS, *payload_columns]],
        on=[*OUTPUT_IDENTITY_COLUMNS],
        how="left",
        validate="one_to_one",
    )

    observed_mask = extended["period_month"].le(SOURCE_END_MONTH)
    extension_mask = ~observed_mask

    if extended.loc[observed_mask, payload_columns].isna().any().any():
        raise PreparationError("Observed source months became null during extension.")
    if not extended.loc[observed_mask, AVAILABILITY_COLUMN].eq(1).all():
        raise PreparationError("Observed source months lost availability during extension.")

    extended.loc[extension_mask, AVAILABILITY_COLUMN] = 0
    extended[AVAILABILITY_COLUMN] = extended[AVAILABILITY_COLUMN].astype("int8")

    if extended.loc[extension_mask, OUTPUT_VALUE_COLUMNS].notna().any().any():
        raise PreparationError(
            "Unavailable 2026 extension rows contain invented feature values."
        )
    if not extended.loc[extension_mask, AVAILABILITY_COLUMN].eq(0).all():
        raise PreparationError("Unavailable extension rows are not marked unavailable.")

    extended = extended.loc[:, OUTPUT_COLUMNS]
    extended = extended.sort_values(
        ["benchmark_tract_index", "period_month"],
        kind="stable",
    ).reset_index(drop=True)

    if len(extended) != EXPECTED_EXTENDED_ROWS:
        raise PreparationError(
            f"Extended table expected {EXPECTED_EXTENDED_ROWS:,} rows, "
            f"found {len(extended):,}."
        )
    require_unique(extended, KEY_COLUMNS, "extended table")
    if extended["zone_id"].nunique() != EXPECTED_FROZEN_TRACTS:
        raise PreparationError("Extended table does not contain 484 tracts.")
    if extended["period_month"].nunique() != EXPECTED_EXTENDED_MONTHS:
        raise PreparationError("Extended table does not contain 124 months.")

    unavailable_count = int(extended[AVAILABILITY_COLUMN].eq(0).sum())
    if unavailable_count != EXPECTED_UNAVAILABLE_EXTENSION_ROWS:
        raise PreparationError(
            "Extended table unavailable row count is incorrect: "
            f"expected {EXPECTED_UNAVAILABLE_EXTENSION_ROWS:,}, "
            f"found {unavailable_count:,}."
        )

    reconstructed_canonical = extended.loc[
        extended[AVAILABILITY_COLUMN].eq(1), canonical.columns
    ].reset_index(drop=True)
    canonical_sorted = canonical.sort_values(
        ["benchmark_tract_index", "period_month"], kind="stable"
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        reconstructed_canonical,
        canonical_sorted,
        check_dtype=True,
        check_exact=True,
    )

    extension_months = sorted(
        extended.loc[extended[AVAILABILITY_COLUMN].eq(0), "period_month"].unique().tolist()
    )
    expected_extension_months = month_axis("2026-01", EXTENDED_END_MONTH)
    if extension_months != expected_extension_months:
        raise PreparationError("Unexpected unavailable extension month axis.")

    return extended, {
        "status": "PASS",
        "row_count": int(len(extended)),
        "tract_count": int(extended["zone_id"].nunique()),
        "month_count": int(extended["period_month"].nunique()),
        "first_month": str(extended["period_month"].min()),
        "last_month": str(extended["period_month"].max()),
        "observed_row_count": int(extended[AVAILABILITY_COLUMN].eq(1).sum()),
        "unavailable_row_count": unavailable_count,
        "unavailable_months": extension_months,
        "unavailable_values_are_null": True,
        "fake_zero_fill_applied": False,
        "canonical_rows_reproduced_exactly": True,
        "duplicate_key_count": 0,
    }


def verify_raw_preservation(
    frozen_source: pd.DataFrame,
    canonical: pd.DataFrame,
) -> dict[str, Any]:
    source_columns = [
        *OUTPUT_IDENTITY_COLUMNS,
        *LOCAL_MEASUREMENT_COLUMNS,
        *QUALITY_CONTROL_COLUMNS,
        AVAILABILITY_COLUMN,
    ]
    left = frozen_source.loc[:, source_columns].sort_values(
        ["benchmark_tract_index", "period_month"], kind="stable"
    ).reset_index(drop=True)
    right = canonical.loc[:, source_columns].sort_values(
        ["benchmark_tract_index", "period_month"], kind="stable"
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        left,
        right,
        check_dtype=True,
        check_exact=True,
    )
    return {
        "status": "PASS",
        "source_rows_preserved_exactly": True,
        "raw_local_measurements_preserved_exactly": True,
        "quality_control_fields_preserved_exactly": True,
        "availability_preserved_exactly": True,
    }


def feature_entry(
    source_column: str,
    *,
    source_stats: pd.DataFrame,
) -> dict[str, Any]:
    row = source_stats.set_index("feature_name").loc[source_column]
    transformed = TRANSFORMED_BY_SOURCE[source_column]
    constant = source_column in CONSTANT_SOURCE_COLUMNS
    return {
        "source_column": source_column,
        "transformed_column": transformed,
        "source_unit": FEATURE_UNITS[source_column],
        "transformation": "log1p",
        "transformation_formula": f"{transformed} = log(1 + {source_column})",
        "transformation_is_deterministic": True,
        "source_is_nonnegative": True,
        "source_is_constant_in_sealed_release": constant,
        "default_model_feature": not constant,
        "source_production_min": float(row["production_min"]),
        "source_production_max": float(row["production_max"]),
        "source_production_zero_count": int(row["production_zero_count"]),
    }


def build_feature_schema(
    *,
    source_schema: Mapping[str, Any],
    source_stats: pd.DataFrame,
    source_validation_audit: Path,
    canonical_output: Path,
    extended_output: Path,
) -> dict[str, Any]:
    feature_entries = [
        feature_entry(column, source_stats=source_stats)
        for column in LOCAL_MEASUREMENT_COLUMNS
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "release_name": "montreal_wastewater_overflow_g22_prepared_v1",
        "prepared_for": "G2.2 information-enriched history overlay",
        "processor": {
            "file": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "source_validation_release": {
            "audit": file_record(source_validation_audit),
            "source_name": source_schema.get("source_name"),
            "source_schema_version": source_schema.get("schema_version"),
            "upstream_builder_version": UPSTREAM_BUILDER_VERSION,
            "upstream_validator_version": UPSTREAM_VALIDATOR_VERSION,
        },
        "primary_key": list(KEY_COLUMNS),
        "physical_row_order": ["benchmark_tract_index", "period_month"],
        "identity_columns": list(OUTPUT_IDENTITY_COLUMNS),
        "raw_local_measurement_columns": list(LOCAL_MEASUREMENT_COLUMNS),
        "transformed_feature_columns": list(TRANSFORMED_FEATURE_COLUMNS),
        "default_model_feature_columns": list(DEFAULT_MODEL_FEATURE_COLUMNS),
        "default_model_feature_count": len(DEFAULT_MODEL_FEATURE_COLUMNS),
        "constant_preserved_source_columns": list(CONSTANT_SOURCE_COLUMNS),
        "quality_control_columns": list(QUALITY_CONTROL_COLUMNS),
        "availability_column": AVAILABILITY_COLUMN,
        "output_columns_in_physical_order": list(OUTPUT_COLUMNS),
        "feature_entries": feature_entries,
        "feature_policy": {
            "all_19_raw_source_measurements_preserved": True,
            "all_19_log1p_candidates_materialized": True,
            "default_view_uses_nonconstant_log1p_features_only": True,
            "raw_and_transformed_versions_are_not_both_default_model_inputs": True,
            "quality_control_columns_are_not_local_physical_predictors": True,
            "availability_column_is_a_mask_not_a_value_feature": True,
            "rolling_features_created": False,
            "imputation_applied": False,
            "normalization_applied": False,
            "clipping_applied": False,
            "learned_preprocessing_applied": False,
        },
        "calendar_contract": {
            "canonical_start_month": SOURCE_START_MONTH,
            "canonical_end_month": SOURCE_END_MONTH,
            "canonical_month_count": EXPECTED_OBSERVED_MONTHS,
            "extended_start_month": SOURCE_START_MONTH,
            "extended_end_month": EXTENDED_END_MONTH,
            "extended_month_count": EXPECTED_EXTENDED_MONTHS,
            "unavailable_extension_months": month_axis("2026-01", EXTENDED_END_MONTH),
            "unavailable_extension_values_are_null": True,
            "unavailable_extension_is_not_zero_filled": True,
        },
        "temporal_leakage_contract": {
            "period_month_semantics": "source memory month",
            "memory_month_must_be_strictly_before_target_month": True,
            "same_target_month_values_are_forbidden": True,
            "future_values_are_forbidden": True,
            "lagging_is_deferred_to_unified_history_overlay": True,
        },
        "downstream_tensor_contract": {
            "default_history_feature_axis": list(DEFAULT_MODEL_FEATURE_COLUMNS),
            "feature_observed_mask": (
                "Repeat overflow_data_available across the selected overflow "
                "feature axis for each source month."
            ),
            "timestep_mask": (
                "A source month remains a real calendar timestep. A month with "
                "overflow_data_available == 0 has an all-false overflow feature "
                "mask and must not be converted to observed zeros."
            ),
            "history_window_selection": (
                "Select the configured trailing source months satisfying "
                "period_month < target_month."
            ),
        },
        "dimensions": {
            "tracts": EXPECTED_FROZEN_TRACTS,
            "canonical_months": EXPECTED_OBSERVED_MONTHS,
            "canonical_rows": EXPECTED_CANONICAL_ROWS,
            "extended_months": EXPECTED_EXTENDED_MONTHS,
            "extended_rows": EXPECTED_EXTENDED_ROWS,
            "raw_local_measurements": len(LOCAL_MEASUREMENT_COLUMNS),
            "transformed_candidates": len(TRANSFORMED_FEATURE_COLUMNS),
            "default_model_features": len(DEFAULT_MODEL_FEATURE_COLUMNS),
        },
        "outputs": {
            "canonical_tract_month": file_record(canonical_output),
            "extended_tract_month": file_record(extended_output),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the sealed v5.1.1 Montréal overflow source for the G2.2 "
            "484-tract history overlay."
        )
    )
    parser.add_argument("--source-panel", type=Path, default=DEFAULT_SOURCE_PANEL)
    parser.add_argument(
        "--validation-audit",
        type=Path,
        default=DEFAULT_VALIDATION_AUDIT,
    )
    parser.add_argument("--source-schema", type=Path, default=DEFAULT_SOURCE_SCHEMA)
    parser.add_argument("--variable-stats", type=Path, default=DEFAULT_VARIABLE_STATS)
    parser.add_argument(
        "--validator-script",
        type=Path,
        default=DEFAULT_VALIDATOR_SCRIPT,
    )
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    parser.add_argument(
        "--canonical-output",
        type=Path,
        default=DEFAULT_CANONICAL_OUTPUT,
    )
    parser.add_argument(
        "--extended-output",
        type=Path,
        default=DEFAULT_EXTENDED_OUTPUT,
    )
    parser.add_argument("--audit-output", type=Path, default=DEFAULT_AUDIT_OUTPUT)
    parser.add_argument("--schema-output", type=Path, default=DEFAULT_SCHEMA_OUTPUT)
    parser.add_argument(
        "--skip-fixed-seal-hash-check",
        action="store_true",
        help=(
            "Verify internal Stage 06 provenance but do not require the exact "
            "frozen July 2026 file hashes. Intended only for a deliberately "
            "resealed source release."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    source_panel = args.source_panel.expanduser().resolve()
    validation_audit_path = args.validation_audit.expanduser().resolve()
    source_schema_path = args.source_schema.expanduser().resolve()
    variable_stats_path = args.variable_stats.expanduser().resolve()
    validator_script = args.validator_script.expanduser().resolve()
    cohort_path = args.cohort.expanduser().resolve()
    canonical_output = args.canonical_output.expanduser().resolve()
    extended_output = args.extended_output.expanduser().resolve()
    audit_output = args.audit_output.expanduser().resolve()
    schema_output = args.schema_output.expanduser().resolve()

    output_paths = (canonical_output, extended_output, audit_output, schema_output)
    input_paths = {
        source_panel,
        validation_audit_path,
        source_schema_path,
        variable_stats_path,
        validator_script,
        cohort_path,
    }
    if any(path in input_paths for path in output_paths):
        raise PreparationError("An output path overlaps a sealed input path.")

    print("Verifying sealed Stage 06 release hashes")
    seal_validation = verify_fixed_seal_hashes(
        validator_script=validator_script,
        validation_audit=validation_audit_path,
        source_schema=source_schema_path,
        variable_stats=variable_stats_path,
        source_panel=source_panel,
        cohort=cohort_path,
        enabled=not args.skip_fixed_seal_hash_check,
    )

    print("Validating Stage 06 readiness and schema contracts")
    validation_audit = read_json(validation_audit_path, "Stage 06 validation audit")
    source_schema = read_json(source_schema_path, "Stage 06 source schema")
    variable_stats = read_csv(variable_stats_path, "Stage 06 variable statistics")
    stage06_validation = validate_stage06_release(
        validation_audit,
        source_schema,
        variable_stats,
        source_panel=source_panel,
        source_schema_path=source_schema_path,
        variable_stats_path=variable_stats_path,
        validator_script=validator_script,
    )

    print("Reading repaired 540-zone overflow panel")
    source = normalize_source_panel(
        read_parquet(source_panel, "repaired overflow tract-month panel"),
        source_schema,
    )

    print("Loading frozen 484-tract cohort")
    cohort = load_cohort(read_parquet(cohort_path, "frozen 484-tract cohort"))

    print("Extracting exact 2016-2025 frozen-cohort source rows")
    frozen_source, source_subset_validation = validate_source_production_panel(
        source,
        cohort,
    )

    print("Materializing deterministic raw and log1p feature views")
    canonical, canonical_validation = build_canonical_table(frozen_source)
    raw_preservation = verify_raw_preservation(frozen_source, canonical)

    print("Extending source-support calendar through 2026-04")
    extended, extended_validation = build_extended_table(canonical, cohort)

    print("Writing prepared canonical and extended Parquet tables")
    write_parquet_atomic(canonical, canonical_output)
    write_parquet_atomic(extended, extended_output)

    print("Writing G2.2 overflow feature schema")
    prepared_schema = build_feature_schema(
        source_schema=source_schema,
        source_stats=variable_stats,
        source_validation_audit=validation_audit_path,
        canonical_output=canonical_output,
        extended_output=extended_output,
    )
    write_json_atomic(schema_output, prepared_schema)

    output_rechecks = {
        "canonical": file_record(canonical_output),
        "extended": file_record(extended_output),
        "feature_schema": file_record(schema_output),
    }

    audit = {
        "report_schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "generated_at_utc": utc_now_iso(),
        "processor": {
            "file": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "operation": {
            "type": "additive read-only preparation overlay",
            "source_rows_modified": False,
            "source_artifacts_rebuilt": False,
            "historical_g2_g21_inputs_modified": False,
            "rolling_features_created": False,
            "model_tensor_built": False,
        },
        "inputs": {
            "source_panel": file_record(source_panel),
            "stage06_validation_audit": file_record(validation_audit_path),
            "stage06_source_schema": file_record(source_schema_path),
            "stage06_variable_stats": file_record(variable_stats_path),
            "stage06_validator": file_record(validator_script),
            "frozen_484_tract_cohort": file_record(cohort_path),
        },
        "fixed_seal_validation": seal_validation,
        "stage06_release_validation": stage06_validation,
        "source_subset_validation": source_subset_validation,
        "raw_preservation_validation": raw_preservation,
        "canonical_output_validation": canonical_validation,
        "extended_output_validation": extended_validation,
        "feature_contract": {
            "raw_local_measurement_count": len(LOCAL_MEASUREMENT_COLUMNS),
            "transformed_candidate_count": len(TRANSFORMED_FEATURE_COLUMNS),
            "default_model_feature_count": len(DEFAULT_MODEL_FEATURE_COLUMNS),
            "default_model_features": list(DEFAULT_MODEL_FEATURE_COLUMNS),
            "constant_preserved_source_columns": list(CONSTANT_SOURCE_COLUMNS),
            "quality_control_columns_are_model_features": False,
            "availability_column_is_mask": True,
        },
        "temporal_leakage_contract": {
            "period_month_semantics": "source memory month",
            "memory_month_must_be_strictly_before_target_month": True,
            "same_month_overflow_allowed": False,
            "future_overflow_allowed": False,
            "calendar_extension_contains_fake_zero_observations": False,
        },
        "outputs": output_rechecks,
        "readiness": {
            "ready_for_information_enriched_history_overlay": True,
            "ready_for_baseline_vs_overflow_ablation": True,
            "ready_for_12_month_history_window_materialization": True,
            "all_unavailable_2026_rows_explicitly_masked": True,
        },
    }
    write_json_atomic(audit_output, audit)

    print("Status: PASS")
    print(
        "Canonical overflow history: "
        f"{len(canonical):,} rows = {EXPECTED_FROZEN_TRACTS} tracts x "
        f"{EXPECTED_OBSERVED_MONTHS} observed months"
    )
    print(
        "Extended overflow history: "
        f"{len(extended):,} rows = {EXPECTED_FROZEN_TRACTS} tracts x "
        f"{EXPECTED_EXTENDED_MONTHS} source-support months"
    )
    print(
        "Unavailable extension: "
        f"{extended_validation['unavailable_row_count']:,} rows across "
        "2026-01 through 2026-04, preserved as null plus availability=0"
    )
    print(
        "Prepared feature views: "
        f"19 raw + 19 log1p candidates, "
        f"{len(DEFAULT_MODEL_FEATURE_COLUMNS)} nonconstant default model features"
    )
    print(f"Canonical output: {canonical_output}")
    print(f"Extended output: {extended_output}")
    print(f"Feature schema: {schema_output}")
    print(f"Preparation audit: {audit_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (PreparationError, FileNotFoundError, AssertionError, ValueError) as exc:
        print("Status: FAIL", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
