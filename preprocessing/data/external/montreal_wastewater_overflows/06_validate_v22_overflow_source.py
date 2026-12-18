#!/usr/bin/env python3
"""Certify the repaired Montréal wastewater-overflow source for G2.2.

This stage is deliberately read-only. It validates the v5.1.1 daily and
tract-month artifacts, independently rebuilds every one of the 19 monthly
measurements from the daily observations, verifies the 540-zone panel and the
frozen 484-tract VILLE_AI cohort, then emits a compact validation release for
Stage 07.

The validator does not trust the builder's monthly output merely because the
builder audit says PASS. The daily-to-monthly aggregation below is an
independent implementation of the frozen v5.1.1 contract.

Default inputs
--------------
* outputs/historical_memory_v5_1/wastewater_overflow_daily_2013_2025.parquet
* outputs/historical_memory_v5_1/tract_month_wastewater_memory_2013_2025.parquet
* outputs/historical_memory_v5_1/historical_wastewater_memory_build_audit.json
* outputs/historical_memory_v5_1/historical_site_to_tract_resolution.csv
* outputs/historical_memory_v5_1/unresolved_historical_sites.csv
* outputs/historical_memory_v5_1/rejected_historical_rows.csv
* 05_build_historical_wastewater_memory_v5_1.py
* data/ville_ai_unified_484_v0_ugnnv2/geography/
  claudia_city_montreal_484_geometries.parquet

Default outputs
---------------
* outputs/v22_validation/overflow_v22_source_validation_audit.json
* outputs/v22_validation/overflow_v22_variable_stats.csv
* outputs/v22_validation/overflow_v22_source_schema.json

Blocking production contract
----------------------------
* Upstream builder version is exactly 5.1.1.
* Full panel is 540 tracts x 156 months = 84,240 rows.
* Production panel is 540 tracts x 120 months = 64,800 rows.
* 2013-2015 rows remain unavailable placeholders with null measurements.
* 2016-2025 rows are fully available, finite, and nonnegative.
* Every resolved daily tract ID is canonical and belongs to the 540-zone panel.
* All 19 panel measurements exactly reproduce independent daily aggregation.
* All five repeated month-level quality-control fields reproduce daily totals.
* The frozen 484-tract cohort is complete and yields 58,080 production rows.
* Downstream loaders must expose only memory_month < target_month.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCRIPT_NAME = "06_validate_v22_overflow_source.py"
SCRIPT_VERSION = "2.0.0"
UPSTREAM_SCRIPT_VERSION = "5.1.1"
REPORT_SCHEMA_VERSION = "2.0"

FULL_START_MONTH = "2013-01"
FULL_END_MONTH = "2025-12"
PRODUCTION_START_MONTH = "2016-01"
PRODUCTION_END_MONTH = "2025-12"
ARCHIVAL_END_MONTH = "2015-12"

EXPECTED_SOURCE_ZONES = 540
EXPECTED_FROZEN_TRACTS = 484
EXPECTED_FULL_MONTHS = 156
EXPECTED_PRODUCTION_MONTHS = 120
EXPECTED_ARCHIVAL_MONTHS = 36
EXPECTED_FULL_ROWS = EXPECTED_SOURCE_ZONES * EXPECTED_FULL_MONTHS
EXPECTED_PRODUCTION_ROWS = EXPECTED_SOURCE_ZONES * EXPECTED_PRODUCTION_MONTHS
EXPECTED_ARCHIVAL_ROWS = EXPECTED_SOURCE_ZONES * EXPECTED_ARCHIVAL_MONTHS
EXPECTED_FROZEN_PRODUCTION_ROWS = (
    EXPECTED_FROZEN_TRACTS * EXPECTED_PRODUCTION_MONTHS
)
EXPECTED_PANEL_COLUMN_COUNT = 27
EXPECTED_DAILY_ROWS = 588_786
EXPECTED_REJECTED_ROWS = 17
EXPECTED_HISTORICAL_IDENTITIES = 348
EXPECTED_UNRESOLVED_IDENTITIES = 28
EXPECTED_RESOLVED_DAILY_ROWS = 567_434
EXPECTED_UNRESOLVED_DAILY_ROWS = 21_352
EXPECTED_RESOLVED_DAILY_ZONES = 76

DEFAULT_MINIMUM_OVERALL_SPATIAL_DURATION_COVERAGE = 0.95
FLOAT_TOLERANCE = 1.0e-6
FRACTION_TOLERANCE = 1.0e-12
INTEGER_TOLERANCE = 1.0e-9

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2] if len(BASE_DIR.parents) > 2 else BASE_DIR
DEFAULT_UPSTREAM_DIR = BASE_DIR / "outputs" / "historical_memory_v5_1"
DEFAULT_DAILY = (
    DEFAULT_UPSTREAM_DIR / "wastewater_overflow_daily_2013_2025.parquet"
)
DEFAULT_MEMORY = (
    DEFAULT_UPSTREAM_DIR / "tract_month_wastewater_memory_2013_2025.parquet"
)
DEFAULT_BUILD_AUDIT = (
    DEFAULT_UPSTREAM_DIR / "historical_wastewater_memory_build_audit.json"
)
DEFAULT_SITE_RESOLUTION = (
    DEFAULT_UPSTREAM_DIR / "historical_site_to_tract_resolution.csv"
)
DEFAULT_UNRESOLVED_SITES = (
    DEFAULT_UPSTREAM_DIR / "unresolved_historical_sites.csv"
)
DEFAULT_REJECTED_ROWS = DEFAULT_UPSTREAM_DIR / "rejected_historical_rows.csv"
DEFAULT_UPSTREAM_BUILDER = BASE_DIR / "05_build_historical_wastewater_memory_v5_1.py"
DEFAULT_FROZEN_TRACTS = (
    REPO_ROOT
    / "data"
    / "ville_ai_unified_484_v0_ugnnv2"
    / "geography"
    / "claudia_city_montreal_484_geometries.parquet"
)
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs" / "v22_validation"
DEFAULT_OUTPUT_AUDIT = (
    DEFAULT_OUTPUT_DIR / "overflow_v22_source_validation_audit.json"
)
DEFAULT_OUTPUT_STATS = DEFAULT_OUTPUT_DIR / "overflow_v22_variable_stats.csv"
DEFAULT_OUTPUT_SCHEMA = DEFAULT_OUTPUT_DIR / "overflow_v22_source_schema.json"

KEY_COLUMNS = ("zone_id", "period_month")

CONTEXT_DURATION_COLUMNS = (
    "overflow_rain_duration_minutes",
    "overflow_snowmelt_duration_minutes",
    "overflow_planned_work_duration_minutes",
    "overflow_dry_weather_duration_minutes",
    "overflow_emergency_duration_minutes",
    "overflow_north_discharge_duration_minutes",
    "overflow_south_discharge_duration_minutes",
    "overflow_other_context_duration_minutes",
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
    *CONTEXT_DURATION_COLUMNS,
)

COUNT_COLUMNS = (
    "overflow_event_day_count",
    "overflow_positive_site_count",
    "overflow_positive_site_day_count",
    "overflow_observed_site_count",
    "overflow_non_followed_site_day_count",
    "overflow_invalid_omaeu_site_day_count",
    "overflow_unknown_duration_event_day_count",
    "overflow_uncertain_event_day_count",
)

DURATION_COLUMNS = tuple(
    column
    for column in LOCAL_MEASUREMENT_COLUMNS
    if column not in COUNT_COLUMNS
)

QUALITY_CONTROL_COLUMNS = (
    "overflow_month_total_duration_minutes",
    "overflow_month_mapped_duration_minutes",
    "overflow_month_unresolved_duration_minutes",
    "overflow_month_spatial_duration_coverage_fraction",
    "overflow_month_positive_row_coverage_fraction",
)

COVERAGE_FRACTION_COLUMNS = (
    "overflow_month_spatial_duration_coverage_fraction",
    "overflow_month_positive_row_coverage_fraction",
)

AVAILABILITY_COLUMN = "overflow_data_available"
EXPECTED_PANEL_COLUMNS = (
    *KEY_COLUMNS,
    *LOCAL_MEASUREMENT_COLUMNS,
    *QUALITY_CONTROL_COLUMNS,
    AVAILABILITY_COLUMN,
)

REQUIRED_DAILY_COLUMNS = (
    "date",
    "period_month",
    "site_no_canonical",
    "site_name_normalized",
    "duration_minutes",
    "context_category",
    "non_followed",
    "omaeu_valid",
    "event_observed",
    "duration_unknown",
    "event_uncertain",
    "benchmark_zone_id",
    "spatially_resolved",
)

DAILY_BINARY_COLUMNS = (
    "non_followed",
    "event_observed",
    "duration_unknown",
    "event_uncertain",
    "spatially_resolved",
)

ALLOWED_CONTEXT_CATEGORIES = (
    "rain",
    "snowmelt",
    "planned_work",
    "dry_weather",
    "emergency",
    "north_discharge",
    "south_discharge",
    "other",
)

EXPECTED_PRODUCTION_FILES = (
    "debordements2016.csv",
    "debordements2017.csv",
    "debordements2018.csv",
    "debordement2019.csv",
    "debordement2020.csv",
    "debordement_2021.csv",
    "debordement_2022.csv",
    "debordement_2023.csv",
    "debordement_2024.csv",
    "debordement_2025.csv",
)
EXPECTED_ARCHIVAL_FAILURE_FILE = "debordements20132015.csv"

SEALED_INPUT_SHA256 = {
    "upstream_builder": "62f9f66154fd0133c63ce13fe0718ce8341257064093924cfa19c8284db895b4",
    "upstream_build_audit": "214fcbc0b1857ee398ee48fcda752190f3f85cb5040a487fba98638f3aa66ad2",
    "daily_parquet": "c246d02b6fa36f37c944b71c706337bf2f9dc2831ccbd547c8d579a538ef0cc5",
    "tract_month_parquet": "5ba023f760f45baa98c57c346cd74ccc3f9d1defa22cd659350f08e6221f6f23",
    "site_resolution_csv": "08f3809e99bd83a3630425397b78082138f50f1e97e635f18947d07906bef6f4",
    "unresolved_sites_csv": "87b390cea8b8b4f042c08c9a861171d336af669b831d890237905e2caa637986",
    "rejected_rows_csv": "23ef65a7b7b38b5cb184a2d60617644c27f656564081a63240385a294fec83b6",
    "frozen_484_tract_cohort": "85ac091d9560d9eeb330533a6f10c978d2eb5ae6ebc0f2073379c2d783fd4d61",
}

FEATURE_UNITS = {
    **{column: "count" for column in COUNT_COLUMNS},
    **{column: "minute" for column in DURATION_COLUMNS},
    "overflow_month_total_duration_minutes": "minute",
    "overflow_month_mapped_duration_minutes": "minute",
    "overflow_month_unresolved_duration_minutes": "minute",
    "overflow_month_spatial_duration_coverage_fraction": "fraction",
    "overflow_month_positive_row_coverage_fraction": "fraction",
    AVAILABILITY_COLUMN: "binary",
}


class ValidationError(RuntimeError):
    """Raised when a source artifact violates the G2.2 contract."""


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def canonical_zone_id(value: Any) -> str:
    value_text = clean_text(value).upper()
    if not value_text:
        return ""
    value_text = re.sub(r"^\d{4}S0507", "", value_text)
    match = re.fullmatch(r"(\d{7})(?:\.(\d+))?", value_text)
    if match is None:
        raise ValidationError(f"Invalid census-tract identifier: {value!r}")
    decimal = match.group(2) or "00"
    if len(decimal) > 2:
        if set(decimal[2:]) != {"0"}:
            raise ValidationError(
                "Census-tract identifier has more than two nonzero decimal "
                f"digits: {value!r}"
            )
        decimal = decimal[:2]
    return f"{match.group(1)}.{decimal.ljust(2, '0')}"


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise ValidationError(f"{label} is missing or is not a file: {path}")
    if path.stat().st_size == 0:
        raise ValidationError(f"{label} is empty: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }



def validate_sealed_hashes(
    input_paths: Mapping[str, Path],
    *,
    allow_unsealed_inputs: bool,
) -> dict[str, Any]:
    observed = {name: sha256_file(path) for name, path in input_paths.items()}
    mismatches = {
        name: {
            "expected": expected,
            "observed": observed.get(name),
        }
        for name, expected in SEALED_INPUT_SHA256.items()
        if observed.get(name) != expected
    }
    if mismatches and not allow_unsealed_inputs:
        raise ValidationError(
            "One or more inputs differ from the sealed v5.1.1 release. "
            f"Mismatches: {mismatches}. Pass --allow-unsealed-inputs only "
            "after an intentional source re-sealing review."
        )
    return {
        "status": "PASS" if not mismatches else "OVERRIDDEN",
        "strict_sealed_hash_check_enabled": not allow_unsealed_inputs,
        "all_hashes_match": not bool(mismatches),
        "mismatches": mismatches,
        "expected_sha256": dict(SEALED_INPUT_SHA256),
        "observed_sha256": observed,
    }

def read_json(path: Path, label: str) -> dict[str, Any]:
    require_file(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValidationError(f"Cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationError(f"{label} must contain a JSON object.")
    return value


def read_csv(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    except Exception as exc:
        raise ValidationError(f"Cannot read {label}: {exc}") from exc


def read_parquet(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    try:
        frame = pd.read_parquet(path, engine="pyarrow")
    except ImportError as exc:
        raise ValidationError(
            "Parquet validation requires pyarrow in the active environment."
        ) from exc
    except Exception as exc:
        raise ValidationError(f"Cannot read {label}: {exc}") from exc
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(f"{label} did not decode as a DataFrame.")
    return frame


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise TypeError("Non-finite values are not valid JSON.")
        return numeric
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, pd.Period, Path)):
        return str(value)
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    label: str,
) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValidationError(f"{label} is missing columns: {missing}")


def expected_months(start: str, end: str) -> list[str]:
    return pd.period_range(start, end, freq="M").astype(str).tolist()


def normalize_month(values: pd.Series, label: str) -> pd.Series:
    try:
        periods = pd.PeriodIndex(values.astype(str), freq="M")
    except Exception as exc:
        raise ValidationError(f"{label} has invalid months: {exc}") from exc
    return pd.Series(periods.astype(str), index=values.index, dtype="string")


def numeric_series(frame: pd.DataFrame, column: str, label: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    invalid = frame[column].notna() & values.isna()
    if bool(invalid.any()):
        examples = frame.loc[invalid, column].head(10).tolist()
        raise ValidationError(
            f"{label}.{column} contains nonnumeric values: {examples}"
        )
    return values


def validate_upstream_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    if audit.get("script_version") != UPSTREAM_SCRIPT_VERSION:
        raise ValidationError(
            f"Expected upstream version {UPSTREAM_SCRIPT_VERSION}, found "
            f"{audit.get('script_version')!r}."
        )

    period = audit.get("period")
    if not isinstance(period, Mapping):
        raise ValidationError("Upstream audit has no period object.")
    expected_available = expected_months(PRODUCTION_START_MONTH, PRODUCTION_END_MONTH)
    expected_unavailable = expected_months(FULL_START_MONTH, ARCHIVAL_END_MONTH)
    expected_period_values = {
        "start_month": FULL_START_MONTH,
        "end_month": FULL_END_MONTH,
        "expected_month_count": EXPECTED_FULL_MONTHS,
        "available_month_count": EXPECTED_PRODUCTION_MONTHS,
    }
    for name, expected in expected_period_values.items():
        if period.get(name) != expected:
            raise ValidationError(
                f"Upstream audit period.{name} expected {expected!r}, "
                f"found {period.get(name)!r}."
            )
    if period.get("available_months") != expected_available:
        raise ValidationError("Upstream available months are not exactly 2016-2025.")
    if period.get("unavailable_months") != expected_unavailable:
        raise ValidationError("Upstream unavailable months are not exactly 2013-2015.")

    zones = audit.get("zones")
    if not isinstance(zones, Mapping):
        raise ValidationError("Upstream audit has no zones object.")
    zone_expectations = {
        "zone_count": EXPECTED_SOURCE_ZONES,
        "expected_zone_count": EXPECTED_SOURCE_ZONES,
        "canonical_format": "NNNNNNN.NN",
        "resolved_daily_unique_zone_count": EXPECTED_RESOLVED_DAILY_ZONES,
        "resolved_daily_unknown_zone_ids": [],
    }
    for name, expected in zone_expectations.items():
        if zones.get(name) != expected:
            raise ValidationError(
                f"Upstream audit zones.{name} expected {expected!r}, "
                f"found {zones.get(name)!r}."
            )
    mapping_validation = zones.get("mapping_zone_validation")
    if not isinstance(mapping_validation, Mapping):
        raise ValidationError("Upstream mapping-zone validation is missing.")
    if mapping_validation.get("unknown_zone_ids") != []:
        raise ValidationError("Upstream mapping contains zones outside the panel.")
    if mapping_validation.get("canonicalized_unique_raw_zone_count") != 46:
        raise ValidationError(
            "Upstream audit does not record the expected 46 repaired raw IDs."
        )

    daily = audit.get("daily")
    if not isinstance(daily, Mapping):
        raise ValidationError("Upstream audit has no daily object.")
    daily_expectations = {
        "row_count": EXPECTED_DAILY_ROWS,
        "min_date": "2016-01-01",
        "max_date": "2025-12-31",
        "rejected_row_count": EXPECTED_REJECTED_ROWS,
        "resolved_row_count": EXPECTED_RESOLVED_DAILY_ROWS,
        "unresolved_row_count": EXPECTED_UNRESOLVED_DAILY_ROWS,
    }
    for name, expected in daily_expectations.items():
        if daily.get(name) != expected:
            raise ValidationError(
                f"Upstream audit daily.{name} expected {expected!r}, "
                f"found {daily.get(name)!r}."
            )

    panel = audit.get("memory_panel")
    if not isinstance(panel, Mapping):
        raise ValidationError("Upstream audit has no memory_panel object.")
    panel_expectations = {
        "row_count": EXPECTED_FULL_ROWS,
        "expected_row_count": EXPECTED_FULL_ROWS,
        "column_count": EXPECTED_PANEL_COLUMN_COUNT,
        "duplicate_zone_month_key_count": 0,
        "availability_column": AVAILABILITY_COLUMN,
    }
    for name, expected in panel_expectations.items():
        if panel.get(name) != expected:
            raise ValidationError(
                f"Upstream audit memory_panel.{name} expected {expected!r}, "
                f"found {panel.get(name)!r}."
            )
    if panel.get("measurement_columns") != list(LOCAL_MEASUREMENT_COLUMNS):
        raise ValidationError("Upstream 19-feature axis differs from the contract.")
    reconciliation = panel.get("mapped_duration_reconciliation")
    if not isinstance(reconciliation, Mapping):
        raise ValidationError("Upstream mapped-duration reconciliation is missing.")
    if reconciliation.get("mismatched_month_count") != 0:
        raise ValidationError("Upstream mapped-duration reconciliation did not pass.")
    if float(reconciliation.get("maximum_absolute_error_minutes", math.inf)) > FLOAT_TOLERANCE:
        raise ValidationError("Upstream mapped-duration error exceeds tolerance.")
    if "strictly before" not in str(panel.get("sequence_cutoff_requirement", "")):
        raise ValidationError("Upstream audit lacks the strict causal cutoff.")

    parse_classification = audit.get("parse_failure_classification")
    if not isinstance(parse_classification, Mapping):
        raise ValidationError("Upstream parse-failure classification is missing.")
    parse_expectations = {
        "expected_archival_failure_count": 1,
        "unexpected_failure_count": 0,
        "archival_2013_2015_placeholder_contract_valid": True,
        "production_2016_2025_is_blocked": False,
    }
    for name, expected in parse_expectations.items():
        if parse_classification.get(name) != expected:
            raise ValidationError(
                f"Upstream parse classification {name} expected {expected!r}, "
                f"found {parse_classification.get(name)!r}."
            )

    file_entries = audit.get("files")
    if not isinstance(file_entries, list):
        raise ValidationError("Upstream audit files must be a list.")
    by_name = {
        str(entry.get("source_file")): entry
        for entry in file_entries
        if isinstance(entry, Mapping)
    }
    missing = sorted(set(EXPECTED_PRODUCTION_FILES) - set(by_name))
    if missing:
        raise ValidationError(f"Upstream audit is missing source files: {missing}")
    failed = [
        name
        for name in EXPECTED_PRODUCTION_FILES
        if str(by_name[name].get("status", "")).casefold() != "pass"
    ]
    if failed:
        raise ValidationError(f"Production source files failed parsing: {failed}")
    archival = by_name.get(EXPECTED_ARCHIVAL_FAILURE_FILE)
    if not isinstance(archival, Mapping):
        raise ValidationError("Expected archival source entry is missing.")
    if str(archival.get("status", "")).casefold() != "error":
        raise ValidationError("2013-2015 archival input no longer has expected error status.")

    readiness = audit.get("readiness")
    if not isinstance(readiness, Mapping):
        raise ValidationError("Upstream readiness object is missing.")
    readiness_expectations = {
        "mechanical_ready": True,
        "coverage_ready": True,
        "production_2016_2025_ready": True,
        "archival_2013_2015_complete": False,
        "ready_for_historical_sequence_inputs": True,
    }
    for name, expected in readiness_expectations.items():
        if readiness.get(name) != expected:
            raise ValidationError(
                f"Upstream readiness.{name} expected {expected!r}, "
                f"found {readiness.get(name)!r}."
            )

    spatial = audit.get("spatial_resolution")
    if not isinstance(spatial, Mapping):
        raise ValidationError("Upstream spatial_resolution object is missing.")
    spatial_expectations = {
        "historical_identity_count": EXPECTED_HISTORICAL_IDENTITIES,
        "unresolved_identity_count": EXPECTED_UNRESOLVED_IDENTITIES,
    }
    for name, expected in spatial_expectations.items():
        if spatial.get(name) != expected:
            raise ValidationError(
                f"Upstream spatial_resolution.{name} expected {expected!r}, "
                f"found {spatial.get(name)!r}."
            )

    return {
        "status": "PASS",
        "script_version": audit.get("script_version"),
        "production_ready": True,
        "archival_2013_2015_complete": False,
        "known_archival_failure_is_expected": True,
        "canonicalized_raw_zone_id_count": int(
            mapping_validation.get("canonicalized_unique_raw_zone_count", 0)
        ),
    }


def normalize_panel(frame: pd.DataFrame) -> pd.DataFrame:
    if tuple(frame.columns) != EXPECTED_PANEL_COLUMNS:
        raise ValidationError(
            "Panel physical column order differs from the frozen 27-column contract. "
            f"Observed: {list(frame.columns)}"
        )
    working = frame.copy()
    try:
        working["zone_id"] = working["zone_id"].map(canonical_zone_id)
    except Exception as exc:
        raise ValidationError(f"Panel contains invalid zone IDs: {exc}") from exc
    working["period_month"] = normalize_month(
        working["period_month"], "tract-month panel"
    )
    for column in (*LOCAL_MEASUREMENT_COLUMNS, *QUALITY_CONTROL_COLUMNS, AVAILABILITY_COLUMN):
        working[column] = numeric_series(working, column, "tract-month panel")
    return working


def validate_panel(frame: pd.DataFrame) -> dict[str, Any]:
    if len(frame) != EXPECTED_FULL_ROWS:
        raise ValidationError(
            f"Panel expected {EXPECTED_FULL_ROWS:,} rows, found {len(frame):,}."
        )
    duplicate_count = int(frame.duplicated(list(KEY_COLUMNS)).sum())
    if duplicate_count:
        raise ValidationError(f"Panel has {duplicate_count} duplicate zone-month keys.")
    if frame["zone_id"].nunique() != EXPECTED_SOURCE_ZONES:
        raise ValidationError("Panel does not contain exactly 540 zones.")
    if frame["period_month"].nunique() != EXPECTED_FULL_MONTHS:
        raise ValidationError("Panel does not contain exactly 156 months.")
    if sorted(frame["period_month"].unique()) != expected_months(FULL_START_MONTH, FULL_END_MONTH):
        raise ValidationError("Panel month axis is not continuous from 2013-01 to 2025-12.")

    expected_key_frame = pd.MultiIndex.from_product(
        [
            sorted(frame["zone_id"].unique()),
            expected_months(FULL_START_MONTH, FULL_END_MONTH),
        ],
        names=list(KEY_COLUMNS),
    ).to_frame(index=False)
    observed_key_values = frame.loc[:, list(KEY_COLUMNS)].astype(str).to_numpy()
    expected_key_values = expected_key_frame.astype(str).to_numpy()
    if not np.array_equal(observed_key_values, expected_key_values):
        raise ValidationError(
            "Panel rows are not in deterministic zone_id then period_month order."
        )

    archival = frame.loc[frame["period_month"] <= ARCHIVAL_END_MONTH].copy()
    production = frame.loc[frame["period_month"] >= PRODUCTION_START_MONTH].copy()
    if len(archival) != EXPECTED_ARCHIVAL_ROWS:
        raise ValidationError("Archival placeholder row count is incorrect.")
    if len(production) != EXPECTED_PRODUCTION_ROWS:
        raise ValidationError("Production row count is incorrect.")
    if not archival[AVAILABILITY_COLUMN].eq(0).all():
        raise ValidationError("Some 2013-2015 placeholder rows are marked available.")
    if archival.loc[:, [*LOCAL_MEASUREMENT_COLUMNS, *QUALITY_CONTROL_COLUMNS]].notna().any().any():
        raise ValidationError("2013-2015 placeholders were zero-filled or otherwise populated.")
    if not production[AVAILABILITY_COLUMN].eq(1).all():
        raise ValidationError("Some 2016-2025 production rows are unavailable.")
    if production.loc[:, [*LOCAL_MEASUREMENT_COLUMNS, *QUALITY_CONTROL_COLUMNS]].isna().any().any():
        raise ValidationError("Production panel contains null measurements or QC values.")

    values = production.loc[:, [*LOCAL_MEASUREMENT_COLUMNS, *QUALITY_CONTROL_COLUMNS]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValidationError("Production panel contains non-finite numeric values.")
    for column in (*LOCAL_MEASUREMENT_COLUMNS, *QUALITY_CONTROL_COLUMNS[:3]):
        if bool((production[column] < -FLOAT_TOLERANCE).any()):
            raise ValidationError(f"Production panel contains negative {column} values.")
    for column in COVERAGE_FRACTION_COLUMNS:
        if bool(((production[column] < -FRACTION_TOLERANCE) | (production[column] > 1 + FRACTION_TOLERANCE)).any()):
            raise ValidationError(f"{column} leaves the [0, 1] interval.")
    for column in COUNT_COLUMNS:
        error = np.abs(production[column].to_numpy(dtype=np.float64) - np.rint(production[column].to_numpy(dtype=np.float64)))
        if (float(error.max()) if error.size else 0.0) > INTEGER_TOLERANCE:
            raise ValidationError(f"Count column {column} is not integer-valued.")

    context_sum = production.loc[:, CONTEXT_DURATION_COLUMNS].sum(axis=1)
    context_error = np.abs(
        context_sum.to_numpy(dtype=np.float64)
        - production["overflow_total_duration_minutes"].to_numpy(dtype=np.float64)
    )
    if (float(context_error.max()) if context_error.size else 0.0) > FLOAT_TOLERANCE:
        raise ValidationError("Context durations do not reconstruct tract total duration.")

    semantic_violations = {
        "event_days_gt_positive_site_days": int(
            (production["overflow_event_day_count"] > production["overflow_positive_site_day_count"]).sum()
        ),
        "positive_sites_gt_positive_site_days": int(
            (production["overflow_positive_site_count"] > production["overflow_positive_site_day_count"]).sum()
        ),
        "positive_sites_gt_observed_sites": int(
            (production["overflow_positive_site_count"] > production["overflow_observed_site_count"]).sum()
        ),
        "unknown_duration_gt_positive_site_days": int(
            (production["overflow_unknown_duration_event_day_count"] > production["overflow_positive_site_day_count"]).sum()
        ),
        "mean_positive_gt_max": int(
            (production["overflow_mean_positive_site_day_duration_minutes"] > production["overflow_max_site_day_duration_minutes"] + FLOAT_TOLERANCE).sum()
        ),
    }
    blocking = {name: count for name, count in semantic_violations.items() if count}
    if blocking:
        raise ValidationError(f"Panel semantic relationships failed: {blocking}")

    return {
        "status": "PASS",
        "full_rows": int(len(frame)),
        "zone_count": int(frame["zone_id"].nunique()),
        "month_count": int(frame["period_month"].nunique()),
        "production_rows": int(len(production)),
        "archival_placeholder_rows": int(len(archival)),
        "duplicate_key_count": duplicate_count,
        "deterministic_key_order": True,
        "archival_measurements_all_null": True,
        "production_measurements_complete": True,
        "context_sum_max_abs_error": (float(context_error.max()) if context_error.size else 0.0),
        "semantic_relationship_violations": semantic_violations,
        "nonblocking_uncertain_gt_positive_site_days_count": int(
            (production["overflow_uncertain_event_day_count"] > production["overflow_positive_site_day_count"]).sum()
        ),
    }


def normalize_daily(frame: pd.DataFrame) -> pd.DataFrame:
    require_columns(frame, REQUIRED_DAILY_COLUMNS, "daily artifact")
    working = frame.copy()
    try:
        working["date"] = pd.to_datetime(working["date"], errors="raise").dt.normalize()
    except Exception as exc:
        raise ValidationError(f"Daily artifact has invalid dates: {exc}") from exc
    working["period_month"] = normalize_month(working["period_month"], "daily artifact")
    for column in (
        "site_no_canonical",
        "site_name_normalized",
        "context_category",
        "benchmark_zone_id",
    ):
        working[column] = working[column].map(clean_text)
    for column in (
        "duration_minutes",
        "non_followed",
        "omaeu_valid",
        "event_observed",
        "duration_unknown",
        "event_uncertain",
        "spatially_resolved",
    ):
        working[column] = numeric_series(working, column, "daily artifact")
    return working


def validate_daily(frame: pd.DataFrame, panel_zones: set[str]) -> dict[str, Any]:
    if len(frame) != EXPECTED_DAILY_ROWS:
        raise ValidationError(
            f"Daily artifact expected {EXPECTED_DAILY_ROWS:,} rows, found {len(frame):,}."
        )
    if frame["date"].min() != pd.Timestamp("2016-01-01"):
        raise ValidationError("Daily artifact minimum date is not 2016-01-01.")
    if frame["date"].max() != pd.Timestamp("2025-12-31"):
        raise ValidationError("Daily artifact maximum date is not 2025-12-31.")
    derived_month = frame["date"].dt.to_period("M").astype(str)
    mismatch = int((derived_month != frame["period_month"].astype(str)).sum())
    if mismatch:
        raise ValidationError(f"Daily date/period mismatch count is {mismatch}.")

    for column in DAILY_BINARY_COLUMNS:
        values = frame[column].dropna().to_numpy(dtype=np.float64)
        invalid = values[(values != 0.0) & (values != 1.0)]
        if invalid.size:
            raise ValidationError(f"Daily binary column {column} contains nonbinary values.")
    if frame["spatially_resolved"].isna().any():
        raise ValidationError("Daily spatially_resolved contains nulls.")

    finite_duration = frame["duration_minutes"].dropna().to_numpy(dtype=np.float64)
    if not np.isfinite(finite_duration).all():
        raise ValidationError("Daily duration contains non-finite values.")
    if bool((finite_duration < -FLOAT_TOLERANCE).any()):
        raise ValidationError("Daily duration contains negative values.")

    invalid_context = sorted(
        set(frame["context_category"].unique()) - set(ALLOWED_CONTEXT_CATEGORIES)
    )
    if invalid_context:
        raise ValidationError(f"Daily artifact has unknown context categories: {invalid_context}")

    resolved_mask = frame["spatially_resolved"].eq(1)
    unresolved_mask = ~resolved_mask
    if int(resolved_mask.sum()) != EXPECTED_RESOLVED_DAILY_ROWS:
        raise ValidationError("Resolved daily row count differs from the frozen contract.")
    if int(unresolved_mask.sum()) != EXPECTED_UNRESOLVED_DAILY_ROWS:
        raise ValidationError("Unresolved daily row count differs from the frozen contract.")
    if frame.loc[resolved_mask, "benchmark_zone_id"].eq("").any():
        raise ValidationError("A resolved daily row has an empty benchmark_zone_id.")
    if frame.loc[unresolved_mask, "benchmark_zone_id"].ne("").any():
        raise ValidationError("An unresolved daily row has a benchmark_zone_id.")

    raw_resolved_ids = frame.loc[resolved_mask, "benchmark_zone_id"]
    canonical_ids = raw_resolved_ids.map(canonical_zone_id)
    noncanonical_count = int((canonical_ids != raw_resolved_ids).sum())
    if noncanonical_count:
        examples = raw_resolved_ids.loc[canonical_ids != raw_resolved_ids].head(20).tolist()
        raise ValidationError(
            "Resolved daily IDs are not canonical after the v5.1.1 repair. "
            f"Count={noncanonical_count}, examples={examples}"
        )
    unknown = sorted(set(canonical_ids) - panel_zones)
    if unknown:
        raise ValidationError(f"Resolved daily IDs fall outside the 540-zone panel: {unknown}")
    if canonical_ids.nunique() != EXPECTED_RESOLVED_DAILY_ZONES:
        raise ValidationError("Resolved daily unique-zone count is not 76.")

    return {
        "status": "PASS",
        "row_count": int(len(frame)),
        "first_date": frame["date"].min().strftime("%Y-%m-%d"),
        "last_date": frame["date"].max().strftime("%Y-%m-%d"),
        "date_period_mismatch_count": mismatch,
        "resolved_row_count": int(resolved_mask.sum()),
        "unresolved_row_count": int(unresolved_mask.sum()),
        "resolved_unique_zone_count": int(canonical_ids.nunique()),
        "noncanonical_resolved_zone_id_count": noncanonical_count,
        "resolved_zone_ids_outside_panel": unknown,
        "context_categories": sorted(frame["context_category"].unique()),
    }


def independent_daily_aggregation(
    daily: pd.DataFrame,
    available_months: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Independently implement the frozen v5.1.1 monthly contract."""

    working = daily.copy()
    working["positive_duration"] = (
        working["duration_minutes"].fillna(0.0).clip(lower=0.0)
    )
    working["is_positive"] = working["positive_duration"].gt(0.0)
    working["event_observed_bool"] = working["event_observed"].fillna(0).gt(0)
    working["duration_unknown_bool"] = working["duration_unknown"].fillna(0).gt(0)
    working["event_uncertain_bool"] = working["event_uncertain"].fillna(0).gt(0)
    working["resolved_bool"] = working["spatially_resolved"].fillna(0).eq(1)

    month_rows: list[dict[str, Any]] = []
    for month in available_months:
        group = working.loc[working["period_month"].eq(month)]
        total_duration = float(group["positive_duration"].sum())
        mapped_duration = float(
            group.loc[group["resolved_bool"], "positive_duration"].sum()
        )
        unresolved_duration = total_duration - mapped_duration
        total_positive_rows = int(group["is_positive"].sum())
        mapped_positive_rows = int(
            (group["is_positive"] & group["resolved_bool"]).sum()
        )
        month_rows.append(
            {
                "period_month": month,
                "overflow_month_total_duration_minutes": total_duration,
                "overflow_month_mapped_duration_minutes": mapped_duration,
                "overflow_month_unresolved_duration_minutes": unresolved_duration,
                "overflow_month_spatial_duration_coverage_fraction": (
                    mapped_duration / total_duration if total_duration > 0 else 1.0
                ),
                "overflow_month_positive_row_coverage_fraction": (
                    mapped_positive_rows / total_positive_rows
                    if total_positive_rows > 0
                    else 1.0
                ),
            }
        )
    month_quality = pd.DataFrame(month_rows)

    resolved = working.loc[working["resolved_bool"]].copy()
    context_map = {
        "rain": "overflow_rain_duration_minutes",
        "snowmelt": "overflow_snowmelt_duration_minutes",
        "planned_work": "overflow_planned_work_duration_minutes",
        "dry_weather": "overflow_dry_weather_duration_minutes",
        "emergency": "overflow_emergency_duration_minutes",
        "north_discharge": "overflow_north_discharge_duration_minutes",
        "south_discharge": "overflow_south_discharge_duration_minutes",
        "other": "overflow_other_context_duration_minutes",
    }
    for category, output_column in context_map.items():
        resolved[output_column] = np.where(
            resolved["context_category"].eq(category),
            resolved["positive_duration"],
            0.0,
        )

    records: list[dict[str, Any]] = []
    grouped = resolved.groupby(
        ["benchmark_zone_id", "period_month"],
        dropna=False,
        sort=True,
    )
    for (zone_id, month), group in grouped:
        event_group = group.loc[group["event_observed_bool"]]
        positive_group = group.loc[group["is_positive"]]
        duration_values = positive_group["positive_duration"]
        event_identity = event_group["site_no_canonical"].where(
            event_group["site_no_canonical"].ne(""),
            event_group["site_name_normalized"],
        )
        observed_identity = group["site_no_canonical"].where(
            group["site_no_canonical"].ne(""),
            group["site_name_normalized"],
        )
        records.append(
            {
                "zone_id": clean_text(zone_id),
                "period_month": clean_text(month),
                "overflow_total_duration_minutes": float(group["positive_duration"].sum()),
                "overflow_event_day_count": int(event_group["date"].dt.normalize().nunique()),
                "overflow_positive_site_count": int(event_identity.nunique()),
                "overflow_positive_site_day_count": int(len(event_group)),
                "overflow_observed_site_count": int(observed_identity.nunique()),
                "overflow_max_site_day_duration_minutes": (
                    float(duration_values.max()) if not duration_values.empty else 0.0
                ),
                "overflow_mean_positive_site_day_duration_minutes": (
                    float(duration_values.mean()) if not duration_values.empty else 0.0
                ),
                "overflow_non_followed_site_day_count": int(
                    group["non_followed"].fillna(0).gt(0).sum()
                ),
                "overflow_invalid_omaeu_site_day_count": int(
                    group["omaeu_valid"].fillna(1).eq(0).sum()
                ),
                "overflow_unknown_duration_event_day_count": int(
                    (group["event_observed_bool"] & group["duration_unknown_bool"]).sum()
                ),
                "overflow_uncertain_event_day_count": int(
                    group["event_uncertain_bool"].sum()
                ),
                **{
                    column: float(group[column].sum())
                    for column in CONTEXT_DURATION_COLUMNS
                },
            }
        )
    aggregate = pd.DataFrame.from_records(
        records,
        columns=[*KEY_COLUMNS, *LOCAL_MEASUREMENT_COLUMNS],
    )
    return aggregate, month_quality


def compare_reaggregation(
    production: pd.DataFrame,
    aggregate: pd.DataFrame,
    month_quality: pd.DataFrame,
) -> dict[str, Any]:
    reconstructed = production.loc[:, list(KEY_COLUMNS)].merge(
        aggregate,
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    reconstructed.loc[:, LOCAL_MEASUREMENT_COLUMNS] = reconstructed.loc[
        :, LOCAL_MEASUREMENT_COLUMNS
    ].fillna(0.0)

    feature_results: dict[str, Any] = {}
    total_mismatches = 0
    overall_max_error = 0.0
    for column in LOCAL_MEASUREMENT_COLUMNS:
        observed = production[column].to_numpy(dtype=np.float64)
        expected = reconstructed[column].to_numpy(dtype=np.float64)
        error = np.abs(observed - expected)
        tolerance = INTEGER_TOLERANCE if column in COUNT_COLUMNS else FLOAT_TOLERANCE
        mismatch_mask = error > tolerance
        mismatch_count = int(mismatch_mask.sum())
        max_error = (float(error.max()) if error.size else 0.0)
        total_mismatches += mismatch_count
        overall_max_error = max(overall_max_error, max_error)
        feature_results[column] = {
            "mismatch_count": mismatch_count,
            "maximum_absolute_error": max_error,
            "tolerance": tolerance,
        }
    if total_mismatches:
        failed = {
            name: result
            for name, result in feature_results.items()
            if result["mismatch_count"]
        }
        raise ValidationError(
            "Independent daily aggregation does not reproduce all 19 panel "
            f"features. Failed features: {failed}"
        )

    panel_month_quality = (
        production.groupby("period_month", sort=True)[list(QUALITY_CONTROL_COLUMNS)]
        .first()
        .reset_index()
    )
    qc_join = panel_month_quality.merge(
        month_quality,
        on="period_month",
        how="outer",
        suffixes=("_panel", "_daily"),
        validate="one_to_one",
    )
    if len(qc_join) != EXPECTED_PRODUCTION_MONTHS:
        raise ValidationError("Month-quality reconstruction does not have 120 rows.")

    quality_results: dict[str, Any] = {}
    for column in QUALITY_CONTROL_COLUMNS:
        observed = qc_join[f"{column}_panel"].to_numpy(dtype=np.float64)
        expected = qc_join[f"{column}_daily"].to_numpy(dtype=np.float64)
        error = np.abs(observed - expected)
        tolerance = (
            FRACTION_TOLERANCE
            if column in COVERAGE_FRACTION_COLUMNS
            else FLOAT_TOLERANCE
        )
        mismatch_count = int((error > tolerance).sum())
        max_error = (float(error.max()) if error.size else 0.0)
        quality_results[column] = {
            "mismatch_count": mismatch_count,
            "maximum_absolute_error": max_error,
            "tolerance": tolerance,
        }
        if mismatch_count:
            raise ValidationError(
                f"Independent daily reconstruction failed for {column}. "
                f"Mismatch count={mismatch_count}, max error={max_error}."
            )

    local_by_month = (
        production.groupby("period_month", sort=True)["overflow_total_duration_minutes"]
        .sum()
        .reset_index(name="panel_local_mapped_duration")
    )
    local_check = local_by_month.merge(
        month_quality.loc[:, ["period_month", "overflow_month_mapped_duration_minutes"]],
        on="period_month",
        validate="one_to_one",
    )
    local_error = np.abs(
        local_check["panel_local_mapped_duration"].to_numpy(dtype=np.float64)
        - local_check["overflow_month_mapped_duration_minutes"].to_numpy(dtype=np.float64)
    )
    local_mismatch_count = int((local_error > FLOAT_TOLERANCE).sum())
    if local_mismatch_count:
        raise ValidationError(
            "Panel-local duration does not reproduce daily mapped duration. "
            f"Mismatched months={local_mismatch_count}, "
            f"max error={(float(local_error.max()) if local_error.size else 0.0)}."
        )

    total_duration = float(
        month_quality["overflow_month_total_duration_minutes"].sum()
    )
    mapped_duration = float(
        month_quality["overflow_month_mapped_duration_minutes"].sum()
    )
    unresolved_duration = float(
        month_quality["overflow_month_unresolved_duration_minutes"].sum()
    )
    overall_fraction = mapped_duration / total_duration if total_duration > 0 else 1.0

    return {
        "status": "PASS",
        "all_19_measurements_reproduced": True,
        "total_feature_value_mismatch_count": total_mismatches,
        "overall_maximum_feature_absolute_error": overall_max_error,
        "feature_results": feature_results,
        "all_5_month_quality_fields_reproduced": True,
        "quality_control_results": quality_results,
        "panel_local_vs_daily_mapped_duration_mismatched_month_count": local_mismatch_count,
        "panel_local_vs_daily_mapped_duration_max_abs_error": float(
            (local_error.max() if local_error.size else 0.0)
        ),
        "total_positive_duration_minutes": total_duration,
        "mapped_positive_duration_minutes": mapped_duration,
        "unresolved_positive_duration_minutes": unresolved_duration,
        "overall_spatial_duration_coverage_fraction": overall_fraction,
    }


def validate_diagnostics(
    site_resolution: pd.DataFrame,
    unresolved: pd.DataFrame,
    rejected: pd.DataFrame,
    audit: Mapping[str, Any],
) -> dict[str, Any]:
    if len(site_resolution) != EXPECTED_HISTORICAL_IDENTITIES:
        raise ValidationError("Site-resolution identity count is not 348.")
    if len(unresolved) != EXPECTED_UNRESOLVED_IDENTITIES:
        raise ValidationError("Unresolved identity count is not 28.")
    if len(rejected) != EXPECTED_REJECTED_ROWS:
        raise ValidationError("Rejected-row count is not 17.")

    require_columns(
        site_resolution,
        (
            "site_no_canonical",
            "site_name",
            "site_id_canonical",
            "site_omaeu_canonical",
            "historical_mapping_method",
            "benchmark_zone_id",
            "total_overflow_duration_minutes",
        ),
        "site resolution",
    )
    require_columns(unresolved, site_resolution.columns, "unresolved identities")
    require_columns(rejected, ("source_file", "source_row", "reason"), "rejected rows")

    resolution_key_columns = [
        "site_no_canonical",
        "site_name",
        "site_id_canonical",
        "site_omaeu_canonical",
        "historical_mapping_method",
        "benchmark_zone_id",
    ]
    resolution_keys = {
        tuple(clean_text(row[column]) for column in resolution_key_columns)
        for _, row in site_resolution.iterrows()
    }
    unresolved_keys = {
        tuple(clean_text(row[column]) for column in resolution_key_columns)
        for _, row in unresolved.iterrows()
    }
    if not unresolved_keys.issubset(resolution_keys):
        raise ValidationError("Unresolved identities are not a subset of site resolution.")
    if unresolved["benchmark_zone_id"].map(clean_text).ne("").any():
        raise ValidationError("Unresolved identity file contains mapped tract IDs.")

    spatial = audit["spatial_resolution"]
    unresolved_duration = float(
        pd.to_numeric(
            unresolved["total_overflow_duration_minutes"], errors="raise"
        ).sum()
    )
    expected_unresolved_duration = float(
        spatial["unresolved_positive_duration_minutes"]
    )
    if not math.isclose(
        unresolved_duration,
        expected_unresolved_duration,
        rel_tol=0.0,
        abs_tol=FLOAT_TOLERANCE,
    ):
        raise ValidationError(
            "Unresolved diagnostic duration does not match the upstream audit."
        )

    return {
        "status": "PASS",
        "historical_identity_count": int(len(site_resolution)),
        "unresolved_identity_count": int(len(unresolved)),
        "rejected_row_count": int(len(rejected)),
        "unresolved_is_exact_subset_of_resolution": True,
        "unresolved_positive_duration_minutes": unresolved_duration,
    }


def load_frozen_cohort(path: Path) -> pd.DataFrame:
    frame = read_parquet(path, "frozen 484-tract geometry")
    require_columns(frame, ("zone_id", "benchmark_tract_index"), "frozen cohort")
    cohort = frame.loc[:, ["zone_id", "benchmark_tract_index"]].copy()
    cohort["zone_id"] = cohort["zone_id"].map(canonical_zone_id)
    cohort["benchmark_tract_index"] = pd.to_numeric(
        cohort["benchmark_tract_index"], errors="raise"
    )
    return cohort


def validate_frozen_cohort(
    cohort: pd.DataFrame,
    production: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if len(cohort) != EXPECTED_FROZEN_TRACTS:
        raise ValidationError("Frozen cohort does not contain exactly 484 rows.")
    if cohort["zone_id"].duplicated().any():
        raise ValidationError("Frozen cohort has duplicate zone IDs.")
    if cohort["benchmark_tract_index"].duplicated().any():
        raise ValidationError("Frozen cohort has duplicate benchmark indices.")
    observed_indices = sorted(cohort["benchmark_tract_index"].astype(int).tolist())
    if observed_indices != list(range(EXPECTED_FROZEN_TRACTS)):
        raise ValidationError("Frozen benchmark indices are not exactly 0..483.")

    source_zones = set(production["zone_id"])
    missing = sorted(set(cohort["zone_id"]) - source_zones)
    if missing:
        raise ValidationError(f"Frozen cohort zones missing from source panel: {missing}")

    frozen = production.merge(
        cohort,
        on="zone_id",
        how="inner",
        validate="many_to_one",
    )
    if len(frozen) != EXPECTED_FROZEN_PRODUCTION_ROWS:
        raise ValidationError(
            f"Frozen production subset expected {EXPECTED_FROZEN_PRODUCTION_ROWS:,} "
            f"rows, found {len(frozen):,}."
        )
    counts = frozen.groupby("period_month")["zone_id"].nunique()
    if not counts.eq(EXPECTED_FROZEN_TRACTS).all():
        raise ValidationError("At least one production month lacks all 484 frozen tracts.")
    frozen = frozen.sort_values(
        ["benchmark_tract_index", "period_month"], kind="stable"
    ).reset_index(drop=True)

    return frozen, {
        "status": "PASS",
        "frozen_tract_count": int(cohort["zone_id"].nunique()),
        "production_month_count": int(frozen["period_month"].nunique()),
        "frozen_production_row_count": int(len(frozen)),
        "expected_frozen_production_row_count": EXPECTED_FROZEN_PRODUCTION_ROWS,
        "missing_zone_ids": missing,
        "rows_per_month": EXPECTED_FROZEN_TRACTS,
        "benchmark_index_axis_is_0_through_483": True,
        "frozen_total_overflow_duration_minutes": float(
            frozen["overflow_total_duration_minutes"].sum()
        ),
    }


def percentile(values: pd.Series, q: float) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if not numeric.size:
        return None
    return float(np.quantile(numeric, q))


def build_variable_stats(
    full_panel: pd.DataFrame,
    production: pd.DataFrame,
    frozen: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in (*LOCAL_MEASUREMENT_COLUMNS, *QUALITY_CONTROL_COLUMNS, AVAILABILITY_COLUMN):
        full_values = pd.to_numeric(full_panel[column], errors="coerce")
        production_values = pd.to_numeric(production[column], errors="coerce")
        frozen_values = pd.to_numeric(frozen[column], errors="coerce")
        rows.append(
            {
                "feature_name": column,
                "feature_role": (
                    "local_measurement"
                    if column in LOCAL_MEASUREMENT_COLUMNS
                    else "month_quality_control"
                    if column in QUALITY_CONTROL_COLUMNS
                    else "availability"
                ),
                "unit": FEATURE_UNITS[column],
                "full_non_null_count": int(full_values.notna().sum()),
                "production_non_null_count": int(production_values.notna().sum()),
                "production_zero_count": int(production_values.eq(0).sum()),
                "production_min": float(production_values.min()),
                "production_mean": float(production_values.mean()),
                "production_p50": percentile(production_values, 0.50),
                "production_p95": percentile(production_values, 0.95),
                "production_p99": percentile(production_values, 0.99),
                "production_max": float(production_values.max()),
                "frozen_484_mean": float(frozen_values.mean()),
                "frozen_484_max": float(frozen_values.max()),
            }
        )
    return pd.DataFrame(rows)


def build_source_schema(
    panel: pd.DataFrame,
    daily: pd.DataFrame,
    input_paths: Mapping[str, Path],
) -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "source_name": "montreal_wastewater_overflow_v5_1_1",
        "validated_for": "G2.2 information-enriched history",
        "key_columns": list(KEY_COLUMNS),
        "local_measurement_columns": list(LOCAL_MEASUREMENT_COLUMNS),
        "quality_control_columns": list(QUALITY_CONTROL_COLUMNS),
        "availability_column": AVAILABILITY_COLUMN,
        "panel_columns_in_physical_order": list(panel.columns),
        "panel_dtypes": {name: str(dtype) for name, dtype in panel.dtypes.items()},
        "daily_columns": list(daily.columns),
        "daily_dtypes": {name: str(dtype) for name, dtype in daily.dtypes.items()},
        "dimensions": {
            "full_panel_rows": EXPECTED_FULL_ROWS,
            "source_zones": EXPECTED_SOURCE_ZONES,
            "full_months": EXPECTED_FULL_MONTHS,
            "production_months": EXPECTED_PRODUCTION_MONTHS,
            "frozen_tracts": EXPECTED_FROZEN_TRACTS,
            "local_measurements": len(LOCAL_MEASUREMENT_COLUMNS),
        },
        "period_contract": {
            "full_start": FULL_START_MONTH,
            "full_end": FULL_END_MONTH,
            "production_start": PRODUCTION_START_MONTH,
            "production_end": PRODUCTION_END_MONTH,
            "archival_2013_2015_is_unavailable": True,
        },
        "temporal_contract": {
            "memory_month_must_be_strictly_before_target_month": True,
            "same_target_month_values_are_forbidden": True,
        },
        "input_hashes": {name: file_record(path) for name, path in input_paths.items()},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only certification of the repaired v5.1.1 Montréal "
            "wastewater-overflow source for G2.2."
        )
    )
    parser.add_argument("--daily", type=Path, default=DEFAULT_DAILY)
    parser.add_argument("--memory", type=Path, default=DEFAULT_MEMORY)
    parser.add_argument("--build-audit", type=Path, default=DEFAULT_BUILD_AUDIT)
    parser.add_argument("--site-resolution", type=Path, default=DEFAULT_SITE_RESOLUTION)
    parser.add_argument("--unresolved-sites", type=Path, default=DEFAULT_UNRESOLVED_SITES)
    parser.add_argument("--rejected-rows", type=Path, default=DEFAULT_REJECTED_ROWS)
    parser.add_argument("--upstream-builder", type=Path, default=DEFAULT_UPSTREAM_BUILDER)
    parser.add_argument("--frozen-tracts", type=Path, default=DEFAULT_FROZEN_TRACTS)
    parser.add_argument(
        "--minimum-overall-spatial-duration-coverage",
        type=float,
        default=DEFAULT_MINIMUM_OVERALL_SPATIAL_DURATION_COVERAGE,
    )
    parser.add_argument(
        "--allow-unsealed-inputs",
        action="store_true",
        help=(
            "Allow validation to continue when an input hash differs from the "
            "sealed v5.1.1 release. Use only after intentional re-sealing."
        ),
    )
    parser.add_argument("--output-audit", type=Path, default=DEFAULT_OUTPUT_AUDIT)
    parser.add_argument("--output-stats", type=Path, default=DEFAULT_OUTPUT_STATS)
    parser.add_argument("--output-schema", type=Path, default=DEFAULT_OUTPUT_SCHEMA)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 0.0 <= args.minimum_overall_spatial_duration_coverage <= 1.0:
        raise ValidationError("Coverage threshold must be between 0 and 1.")

    input_paths = {
        "daily_parquet": args.daily.expanduser().resolve(),
        "tract_month_parquet": args.memory.expanduser().resolve(),
        "upstream_build_audit": args.build_audit.expanduser().resolve(),
        "site_resolution_csv": args.site_resolution.expanduser().resolve(),
        "unresolved_sites_csv": args.unresolved_sites.expanduser().resolve(),
        "rejected_rows_csv": args.rejected_rows.expanduser().resolve(),
        "upstream_builder": args.upstream_builder.expanduser().resolve(),
        "frozen_484_tract_cohort": args.frozen_tracts.expanduser().resolve(),
    }
    for label, path in input_paths.items():
        require_file(path, label)

    print("Verifying sealed v5.1.1 input hashes")
    sealed_hash_validation = validate_sealed_hashes(
        input_paths,
        allow_unsealed_inputs=bool(args.allow_unsealed_inputs),
    )

    output_audit = args.output_audit.expanduser().resolve()
    output_stats = args.output_stats.expanduser().resolve()
    output_schema = args.output_schema.expanduser().resolve()

    print(f"Validating upstream v{UPSTREAM_SCRIPT_VERSION} audit")
    upstream_audit = read_json(input_paths["upstream_build_audit"], "upstream build audit")
    upstream_validation = validate_upstream_audit(upstream_audit)

    print(f"Reading repaired tract-month panel: {input_paths['tract_month_parquet']}")
    panel_raw = read_parquet(input_paths["tract_month_parquet"], "tract-month panel")
    panel = normalize_panel(panel_raw)
    panel_validation = validate_panel(panel)
    production = panel.loc[panel["period_month"] >= PRODUCTION_START_MONTH].copy()

    print(f"Reading normalized daily source: {input_paths['daily_parquet']}")
    daily_raw = read_parquet(input_paths["daily_parquet"], "daily overflow artifact")
    daily = normalize_daily(daily_raw)
    daily_validation = validate_daily(daily, set(panel["zone_id"]))

    print("Independently reconstructing all 19 tract-month measurements")
    aggregate, month_quality = independent_daily_aggregation(
        daily,
        expected_months(PRODUCTION_START_MONTH, PRODUCTION_END_MONTH),
    )
    reaggregation_validation = compare_reaggregation(
        production,
        aggregate,
        month_quality,
    )
    overall_coverage = float(
        reaggregation_validation["overall_spatial_duration_coverage_fraction"]
    )
    if overall_coverage + FRACTION_TOLERANCE < args.minimum_overall_spatial_duration_coverage:
        raise ValidationError(
            "Overall spatial duration coverage is below threshold. "
            f"Observed={overall_coverage:.12f}, "
            f"required={args.minimum_overall_spatial_duration_coverage:.12f}."
        )

    print("Validating diagnostic CSVs")
    site_resolution = read_csv(input_paths["site_resolution_csv"], "site resolution")
    unresolved = read_csv(input_paths["unresolved_sites_csv"], "unresolved sites")
    rejected = read_csv(input_paths["rejected_rows_csv"], "rejected rows")
    diagnostic_validation = validate_diagnostics(
        site_resolution,
        unresolved,
        rejected,
        upstream_audit,
    )

    print("Validating frozen 484-tract cohort")
    cohort = load_frozen_cohort(input_paths["frozen_484_tract_cohort"])
    frozen, cohort_validation = validate_frozen_cohort(cohort, production)

    print("Writing G2.2 source schema and variable statistics")
    variable_stats = build_variable_stats(panel, production, frozen)
    source_schema = build_source_schema(panel_raw, daily_raw, input_paths)
    write_json_atomic(output_schema, source_schema)
    write_csv_atomic(output_stats, variable_stats)

    audit = {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "processor": {
            "file": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "scope": {
            "operation": "read-only source certification",
            "source_rebuilt": False,
            "source_rows_modified": False,
            "model_features_transformed": False,
            "calendar_extended": False,
            "model_tensor_built": False,
        },
        "inputs": {name: file_record(path) for name, path in input_paths.items()},
        "sealed_hash_validation": sealed_hash_validation,
        "upstream_audit_validation": upstream_validation,
        "panel_validation": panel_validation,
        "daily_validation": daily_validation,
        "independent_daily_to_monthly_reaggregation": reaggregation_validation,
        "diagnostic_artifact_validation": diagnostic_validation,
        "frozen_cohort_alignment": cohort_validation,
        "coverage_gate": {
            "minimum_required_fraction": args.minimum_overall_spatial_duration_coverage,
            "observed_fraction": overall_coverage,
            "passed": True,
        },
        "temporal_leakage_contract": {
            "memory_month_must_be_strictly_before_target_month": True,
            "same_month_overflow_allowed": False,
            "future_overflow_allowed": False,
        },
        "readiness": {
            "v22_2016_2025_source_ready": True,
            "v22_frozen_484_membership_ready": True,
            "all_19_measurements_reconstructed_from_daily": True,
            "ready_for_07_prepare_v22_overflow_history": True,
        },
        "outputs": {
            "source_schema": file_record(output_schema),
            "variable_stats": file_record(output_stats),
        },
    }
    write_json_atomic(output_audit, audit)

    print("Status: PASS")
    print(
        "Validated source panel: "
        f"{EXPECTED_FULL_ROWS:,} rows = {EXPECTED_SOURCE_ZONES} zones x "
        f"{EXPECTED_FULL_MONTHS} months"
    )
    print(
        "Validated production subset: "
        f"{EXPECTED_PRODUCTION_ROWS:,} rows = {EXPECTED_SOURCE_ZONES} zones x "
        f"{EXPECTED_PRODUCTION_MONTHS} months"
    )
    print(
        "Validated frozen cohort subset: "
        f"{EXPECTED_FROZEN_PRODUCTION_ROWS:,} rows = "
        f"{EXPECTED_FROZEN_TRACTS} tracts x {EXPECTED_PRODUCTION_MONTHS} months"
    )
    print("Independent daily reconstruction: 19/19 features PASS")
    print(f"Mapped duration: {reaggregation_validation['mapped_positive_duration_minutes']:.6f} minutes")
    print(f"Overall spatial-duration coverage: {overall_coverage:.6%}")
    print(f"Validation audit: {output_audit}")
    print(f"Variable statistics: {output_stats}")
    print(f"Source schema: {output_schema}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as exc:
        print(f"Status: FAIL\n{exc}", file=sys.stderr)
        raise SystemExit(2)
