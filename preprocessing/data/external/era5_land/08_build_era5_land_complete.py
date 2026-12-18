#!/usr/bin/env python3
"""Build the complete ERA5-Land feature tables from ARCO and CDS outputs.

This script is a strict merge-and-seal layer. It does not recompute weather
features, normalize values, attach grid cells to census tracts, or select model
features.

Inputs
------
ARCO:
* processed/era5_land_monthly_grid.parquet
* processed/era5_land_forecast_safe_monthly_grid.parquet
* output/era5_land_preparation_audit.json
* output/era5_land_feature_schema.json

CDS supplement:
* processed/era5_land_cds_supplement_monthly_grid.parquet
* processed/era5_land_cds_supplement_forecast_safe_monthly_grid.parquet
* output/era5_land_cds_supplement_preparation_audit.json
* output/era5_land_cds_supplement_feature_schema.json

Outputs
-------
* processed/era5_land_complete_monthly_grid.parquet
* processed/era5_land_complete_forecast_safe_monthly_grid.parquet
* output/era5_land_complete_build_audit.json
* output/era5_land_complete_feature_schema.json

Expected contracts
------------------
* Monthly: 8,250 rows, 55 source months, 150 cells, 50 features.
* Forecast-safe: 7,950 rows, 53 prediction months, 150 cells,
  100 features.
* ARCO and CDS key sets must be exactly identical.
* Every source artifact must match the SHA-256 stored in its preparation audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCRIPT_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PROCESSED_DIR = BASE_DIR / "processed"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"

DEFAULT_ARCO_MONTHLY = DEFAULT_PROCESSED_DIR / "era5_land_monthly_grid.parquet"
DEFAULT_ARCO_FORECAST = (
    DEFAULT_PROCESSED_DIR / "era5_land_forecast_safe_monthly_grid.parquet"
)
DEFAULT_ARCO_AUDIT = DEFAULT_OUTPUT_DIR / "era5_land_preparation_audit.json"
DEFAULT_ARCO_SCHEMA = DEFAULT_OUTPUT_DIR / "era5_land_feature_schema.json"

DEFAULT_CDS_MONTHLY = (
    DEFAULT_PROCESSED_DIR / "era5_land_cds_supplement_monthly_grid.parquet"
)
DEFAULT_CDS_FORECAST = (
    DEFAULT_PROCESSED_DIR
    / "era5_land_cds_supplement_forecast_safe_monthly_grid.parquet"
)
DEFAULT_CDS_AUDIT = (
    DEFAULT_OUTPUT_DIR / "era5_land_cds_supplement_preparation_audit.json"
)
DEFAULT_CDS_SCHEMA = (
    DEFAULT_OUTPUT_DIR / "era5_land_cds_supplement_feature_schema.json"
)

DEFAULT_COMPLETE_MONTHLY = (
    DEFAULT_PROCESSED_DIR / "era5_land_complete_monthly_grid.parquet"
)
DEFAULT_COMPLETE_FORECAST = (
    DEFAULT_PROCESSED_DIR / "era5_land_complete_forecast_safe_monthly_grid.parquet"
)
DEFAULT_COMPLETE_AUDIT = (
    DEFAULT_OUTPUT_DIR / "era5_land_complete_build_audit.json"
)
DEFAULT_COMPLETE_SCHEMA = (
    DEFAULT_OUTPUT_DIR / "era5_land_complete_feature_schema.json"
)

MONTHLY_KEYS = ("source_month", "latitude", "longitude")
FORECAST_KEYS = ("source_month", "period_month", "latitude", "longitude")

EXPECTED_GRID_CELL_COUNT = 150
EXPECTED_LATITUDE_COUNT = 10
EXPECTED_LONGITUDE_COUNT = 15
EXPECTED_SOURCE_MONTH_COUNT = 55
EXPECTED_FORECAST_MONTH_COUNT = 53
EXPECTED_MONTHLY_ROW_COUNT = 8_250
EXPECTED_FORECAST_ROW_COUNT = 7_950

EXPECTED_ARCO_MONTHLY_FEATURE_COUNT = 36
EXPECTED_CDS_MONTHLY_FEATURE_COUNT = 14
EXPECTED_COMPLETE_MONTHLY_FEATURE_COUNT = 50

EXPECTED_ARCO_FORECAST_FEATURE_COUNT = 72
EXPECTED_CDS_FORECAST_FEATURE_COUNT = 28
EXPECTED_COMPLETE_FORECAST_FEATURE_COUNT = 100

EXPECTED_SOURCE_PERIOD = ("2021-10", "2026-04")
EXPECTED_FORECAST_PERIOD = ("2022-01", "2026-05")


@dataclass(frozen=True)
class FamilyPaths:
    family: str
    monthly: Path
    forecast: Path
    audit: Path
    schema: Path


@dataclass(frozen=True)
class LoadedFamily:
    family: str
    monthly: pd.DataFrame
    forecast: pd.DataFrame
    audit: dict[str, Any]
    schema: dict[str, Any]
    monthly_features: tuple[str, ...]
    forecast_features: tuple[str, ...]
    paths: FamilyPaths
    hashes: dict[str, str]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not path.is_file():
        raise RuntimeError(f"{label} is not a regular file: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"{label} is empty: {path}")


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    require_file(path, label)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{label} root must be a JSON object: {path}")
    return payload


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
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
        raise RuntimeError(
            "Parquet output requires pyarrow. Install it with: "
            ".venv/bin/python -m pip install pyarrow"
        ) from exc
    temporary.replace(path)


def audit_output_entry(
    audit: Mapping[str, Any],
    key: str,
    family: str,
) -> Mapping[str, Any]:
    outputs = audit.get("outputs")
    if not isinstance(outputs, Mapping):
        raise RuntimeError(f"{family} audit has no outputs object.")
    entry = outputs.get(key)
    if not isinstance(entry, Mapping):
        raise RuntimeError(f"{family} audit has no outputs.{key} entry.")
    return entry


def verify_audited_artifact(
    path: Path,
    entry: Mapping[str, Any],
    label: str,
) -> str:
    require_file(path, label)
    actual_size = path.stat().st_size
    expected_size = entry.get("bytes")
    if not isinstance(expected_size, int):
        raise RuntimeError(f"{label} audit entry has no integer byte count.")
    if actual_size != expected_size:
        raise RuntimeError(
            f"{label} size differs from audit: expected {expected_size}, "
            f"found {actual_size}."
        )

    expected_hash = entry.get("sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise RuntimeError(f"{label} audit entry has no valid SHA-256.")
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"{label} SHA-256 differs from audit: expected {expected_hash}, "
            f"found {actual_hash}."
        )
    return actual_hash


def validate_audit(
    audit: Mapping[str, Any],
    family: str,
) -> None:
    if audit.get("status") != "PASS":
        raise RuntimeError(
            f"{family} preparation audit must have status PASS, "
            f"found {audit.get('status')!r}."
        )

    source = audit.get("source")
    if not isinstance(source, Mapping):
        raise RuntimeError(f"{family} preparation audit has no source object.")
    if source.get("inspection_status") != "PASS":
        raise RuntimeError(
            f"{family} source inspection status must be PASS, "
            f"found {source.get('inspection_status')!r}."
        )
    if source.get("inspection_checksums_verified") is not True:
        raise RuntimeError(
            f"{family} source inspection did not verify all checksums."
        )


def schema_feature_names(
    schema: Mapping[str, Any],
    field: str,
    family: str,
) -> tuple[str, ...]:
    entries = schema.get(field)
    if not isinstance(entries, list):
        raise RuntimeError(f"{family} schema field {field!r} must be a list.")

    names: list[str] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise RuntimeError(
                f"{family} schema {field}[{index}] must be an object."
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise RuntimeError(
                f"{family} schema {field}[{index}] has no valid name."
            )
        names.append(name)

    duplicates = sorted(
        name for name in set(names) if names.count(name) > 1
    )
    if duplicates:
        raise RuntimeError(
            f"{family} schema {field} contains duplicate names: {duplicates}"
        )
    return tuple(names)


def validate_month_column(
    series: pd.Series,
    name: str,
    label: str,
) -> None:
    if not pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise RuntimeError(
            f"{label}: {name} must be datetime64, found {series.dtype}."
        )
    if series.isna().any():
        raise RuntimeError(f"{label}: {name} contains missing values.")
    if not bool(
        (
            (series.dt.day == 1)
            & (series.dt.hour == 0)
            & (series.dt.minute == 0)
            & (series.dt.second == 0)
            & (series.dt.microsecond == 0)
        ).all()
    ):
        raise RuntimeError(
            f"{label}: {name} must contain first-of-month midnight timestamps."
        )


def validate_numeric_features(
    frame: pd.DataFrame,
    features: Sequence[str],
    label: str,
) -> None:
    nonnumeric = [
        column
        for column in features
        if not pd.api.types.is_numeric_dtype(frame[column].dtype)
    ]
    if nonnumeric:
        raise RuntimeError(
            f"{label} contains nonnumeric feature columns: {nonnumeric}"
        )

    values = frame.loc[:, list(features)].to_numpy(dtype=np.float64, copy=False)
    if np.isnan(values).any():
        raise RuntimeError(f"{label} contains NaN feature values.")
    if np.isinf(values).any():
        raise RuntimeError(f"{label} contains infinite feature values.")


def validate_grid(
    frame: pd.DataFrame,
    month_column: str,
    label: str,
) -> dict[str, Any]:
    latitude_count = int(frame["latitude"].nunique())
    longitude_count = int(frame["longitude"].nunique())
    grid_count = int(
        frame[["latitude", "longitude"]].drop_duplicates().shape[0]
    )
    if latitude_count != EXPECTED_LATITUDE_COUNT:
        raise RuntimeError(
            f"{label}: expected {EXPECTED_LATITUDE_COUNT} latitudes, "
            f"found {latitude_count}."
        )
    if longitude_count != EXPECTED_LONGITUDE_COUNT:
        raise RuntimeError(
            f"{label}: expected {EXPECTED_LONGITUDE_COUNT} longitudes, "
            f"found {longitude_count}."
        )
    if grid_count != EXPECTED_GRID_CELL_COUNT:
        raise RuntimeError(
            f"{label}: expected {EXPECTED_GRID_CELL_COUNT} grid cells, "
            f"found {grid_count}."
        )

    counts = frame.groupby(month_column, observed=True).size()
    bad = counts[counts != EXPECTED_GRID_CELL_COUNT]
    if not bad.empty:
        rendered = {
            pd.Timestamp(month).strftime("%Y-%m"): int(count)
            for month, count in bad.items()
        }
        raise RuntimeError(
            f"{label}: months with an invalid grid-cell count: {rendered}"
        )

    return {
        "latitude_count": latitude_count,
        "longitude_count": longitude_count,
        "grid_cell_count": grid_count,
        "latitude_range": [
            float(frame["latitude"].min()),
            float(frame["latitude"].max()),
        ],
        "longitude_range": [
            float(frame["longitude"].min()),
            float(frame["longitude"].max()),
        ],
    }


def validate_table(
    frame: pd.DataFrame,
    keys: Sequence[str],
    features: Sequence[str],
    label: str,
    expected_rows: int,
    expected_month_count: int,
    period_column: str,
    expected_period: tuple[str, str],
) -> dict[str, Any]:
    expected_columns = set(keys) | set(features)
    actual_columns = set(frame.columns)
    missing = sorted(expected_columns - actual_columns)
    extra = sorted(actual_columns - expected_columns)
    if missing or extra:
        raise RuntimeError(
            f"{label} column contract mismatch: missing={missing}, extra={extra}"
        )

    if len(frame) != expected_rows:
        raise RuntimeError(
            f"{label}: expected {expected_rows} rows, found {len(frame)}."
        )
    duplicate_count = int(frame.duplicated(list(keys)).sum())
    if duplicate_count:
        raise RuntimeError(
            f"{label}: found {duplicate_count} duplicate keys."
        )
    if frame.loc[:, list(keys)].isna().any().any():
        raise RuntimeError(f"{label}: key columns contain missing values.")

    for month_name in ("source_month", "period_month"):
        if month_name in frame.columns:
            validate_month_column(frame[month_name], month_name, label)

    if not pd.api.types.is_numeric_dtype(frame["latitude"].dtype):
        raise RuntimeError(f"{label}: latitude must be numeric.")
    if not pd.api.types.is_numeric_dtype(frame["longitude"].dtype):
        raise RuntimeError(f"{label}: longitude must be numeric.")

    validate_numeric_features(frame, features, label)

    month_count = int(frame[period_column].nunique())
    if month_count != expected_month_count:
        raise RuntimeError(
            f"{label}: expected {expected_month_count} distinct "
            f"{period_column} values, found {month_count}."
        )
    actual_period = (
        frame[period_column].min().strftime("%Y-%m"),
        frame[period_column].max().strftime("%Y-%m"),
    )
    if actual_period != expected_period:
        raise RuntimeError(
            f"{label}: expected period {expected_period}, found {actual_period}."
        )

    if "period_month" in frame.columns:
        expected_prediction = (
            frame["source_month"].dt.to_period("M") + 1
        ).dt.to_timestamp()
        mismatch_count = int(
            (frame["period_month"] != expected_prediction).sum()
        )
        if mismatch_count:
            raise RuntimeError(
                f"{label}: {mismatch_count} rows violate "
                "period_month = source_month + 1 month."
            )

    grid = validate_grid(frame, period_column, label)

    return {
        "row_count": int(len(frame)),
        "feature_count": int(len(features)),
        "duplicate_key_count": duplicate_count,
        "null_count": int(frame.isna().sum().sum()),
        "infinite_feature_count": int(
            np.isinf(
                frame.loc[:, list(features)].to_numpy(
                    dtype=np.float64,
                    copy=False,
                )
            ).sum()
        ),
        "period_column": period_column,
        "period": {
            "first": actual_period[0],
            "last": actual_period[1],
            "count": month_count,
        },
        **grid,
    }


def read_parquet(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    try:
        frame = pd.read_parquet(path, engine="pyarrow")
    except ImportError as exc:
        raise RuntimeError(
            "Parquet input requires pyarrow. Install it with: "
            ".venv/bin/python -m pip install pyarrow"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Cannot read {label} {path}: {exc}") from exc
    if not isinstance(frame, pd.DataFrame):
        raise RuntimeError(f"{label} did not decode as a DataFrame.")
    return frame


def expected_counts_for_family(family: str) -> tuple[int, int]:
    if family == "arco":
        return (
            EXPECTED_ARCO_MONTHLY_FEATURE_COUNT,
            EXPECTED_ARCO_FORECAST_FEATURE_COUNT,
        )
    if family == "cds_supplement":
        return (
            EXPECTED_CDS_MONTHLY_FEATURE_COUNT,
            EXPECTED_CDS_FORECAST_FEATURE_COUNT,
        )
    raise ValueError(f"Unsupported source family: {family}")


def load_family(paths: FamilyPaths) -> LoadedFamily:
    print(f"Validating {paths.family} audit: {paths.audit}")
    audit = read_json_object(paths.audit, f"{paths.family} audit")
    validate_audit(audit, paths.family)

    schema = read_json_object(paths.schema, f"{paths.family} schema")
    monthly_features = schema_feature_names(
        schema,
        "monthly_features",
        paths.family,
    )
    forecast_features = schema_feature_names(
        schema,
        "forecast_features",
        paths.family,
    )

    expected_monthly_count, expected_forecast_count = (
        expected_counts_for_family(paths.family)
    )
    if len(monthly_features) != expected_monthly_count:
        raise RuntimeError(
            f"{paths.family}: expected {expected_monthly_count} monthly "
            f"features, found {len(monthly_features)}."
        )
    if len(forecast_features) != expected_forecast_count:
        raise RuntimeError(
            f"{paths.family}: expected {expected_forecast_count} "
            f"forecast-safe features, found {len(forecast_features)}."
        )

    hashes = {
        "monthly": verify_audited_artifact(
            paths.monthly,
            audit_output_entry(audit, "monthly_grid", paths.family),
            f"{paths.family} monthly grid",
        ),
        "forecast": verify_audited_artifact(
            paths.forecast,
            audit_output_entry(
                audit,
                "forecast_safe_monthly_grid",
                paths.family,
            ),
            f"{paths.family} forecast-safe grid",
        ),
        "schema": verify_audited_artifact(
            paths.schema,
            audit_output_entry(audit, "feature_schema", paths.family),
            f"{paths.family} feature schema",
        ),
        "audit": sha256_file(paths.audit),
    }

    print(f"Reading {paths.family} monthly grid: {paths.monthly}")
    monthly = read_parquet(paths.monthly, f"{paths.family} monthly grid")
    print(f"Reading {paths.family} forecast-safe grid: {paths.forecast}")
    forecast = read_parquet(
        paths.forecast,
        f"{paths.family} forecast-safe grid",
    )

    validate_table(
        monthly,
        MONTHLY_KEYS,
        monthly_features,
        f"{paths.family} monthly grid",
        EXPECTED_MONTHLY_ROW_COUNT,
        EXPECTED_SOURCE_MONTH_COUNT,
        "source_month",
        EXPECTED_SOURCE_PERIOD,
    )
    validate_table(
        forecast,
        FORECAST_KEYS,
        forecast_features,
        f"{paths.family} forecast-safe grid",
        EXPECTED_FORECAST_ROW_COUNT,
        EXPECTED_FORECAST_MONTH_COUNT,
        "period_month",
        EXPECTED_FORECAST_PERIOD,
    )

    return LoadedFamily(
        family=paths.family,
        monthly=monthly,
        forecast=forecast,
        audit=audit,
        schema=schema,
        monthly_features=monthly_features,
        forecast_features=forecast_features,
        paths=paths,
        hashes=hashes,
    )


def sorted_table(
    frame: pd.DataFrame,
    keys: Sequence[str],
) -> pd.DataFrame:
    return frame.sort_values(list(keys), kind="stable").reset_index(drop=True)


def assert_identical_keys(
    left: pd.DataFrame,
    right: pd.DataFrame,
    keys: Sequence[str],
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    left_sorted = sorted_table(left, keys)
    right_sorted = sorted_table(right, keys)

    left_keys = left_sorted.loc[:, list(keys)]
    right_keys = right_sorted.loc[:, list(keys)]
    try:
        pd.testing.assert_frame_equal(
            left_keys,
            right_keys,
            check_dtype=True,
            check_exact=True,
            check_names=True,
        )
    except AssertionError as exc:
        outer = left_keys.merge(
            right_keys,
            on=list(keys),
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        left_only = int((outer["_merge"] == "left_only").sum())
        right_only = int((outer["_merge"] == "right_only").sum())
        raise RuntimeError(
            f"{label}: ARCO and CDS keys are not exactly identical. "
            f"ARCO-only={left_only}, CDS-only={right_only}. "
            f"Original comparison: {exc}"
        ) from exc
    return left_sorted, right_sorted


def assert_no_feature_collisions(
    arco_features: Iterable[str],
    cds_features: Iterable[str],
    label: str,
) -> None:
    collisions = sorted(set(arco_features) & set(cds_features))
    if collisions:
        raise RuntimeError(
            f"{label}: ARCO and CDS feature-name collisions: {collisions}"
        )


def combine_tables(
    arco: pd.DataFrame,
    cds: pd.DataFrame,
    keys: Sequence[str],
    arco_features: Sequence[str],
    cds_features: Sequence[str],
    label: str,
) -> pd.DataFrame:
    assert_no_feature_collisions(arco_features, cds_features, label)
    arco_sorted, cds_sorted = assert_identical_keys(
        arco,
        cds,
        keys,
        label,
    )

    complete = pd.concat(
        [
            arco_sorted.loc[:, list(keys)],
            arco_sorted.loc[:, list(arco_features)],
            cds_sorted.loc[:, list(cds_features)],
        ],
        axis=1,
    )
    expected_columns = [
        *keys,
        *arco_features,
        *cds_features,
    ]
    if list(complete.columns) != expected_columns:
        raise RuntimeError(f"{label}: unexpected output column order.")
    return complete


def family_schema_entries(
    schema: Mapping[str, Any],
    field: str,
    family: str,
    temporal_view: str,
) -> list[dict[str, Any]]:
    source_entries = schema.get(field)
    if not isinstance(source_entries, list):
        raise RuntimeError(f"{family} schema field {field!r} must be a list.")

    enriched: list[dict[str, Any]] = []
    for source in source_entries:
        if not isinstance(source, Mapping):
            raise RuntimeError(
                f"{family} schema field {field!r} contains a non-object."
            )
        entry = dict(source)
        entry["source_family"] = family
        if temporal_view == "canonical_monthly":
            entry["temporal_view"] = temporal_view
        else:
            name = str(entry.get("name", ""))
            if name.startswith("era5_lag1_"):
                entry["temporal_view"] = "lag1"
            elif name.startswith("era5_roll3_"):
                entry["temporal_view"] = "roll3"
            else:
                raise RuntimeError(
                    f"{family} forecast feature has no recognized temporal "
                    f"prefix: {name!r}"
                )
        enriched.append(entry)
    return enriched


def build_complete_schema(
    arco: LoadedFamily,
    cds: LoadedFamily,
) -> dict[str, Any]:
    arco_spatial = arco.schema.get("spatial_unit")
    cds_spatial = cds.schema.get("spatial_unit")
    arco_temporal = arco.schema.get("temporal_unit")
    cds_temporal = cds.schema.get("temporal_unit")
    if arco_spatial != cds_spatial:
        raise RuntimeError(
            "ARCO and CDS schemas disagree on spatial_unit: "
            f"{arco_spatial!r} versus {cds_spatial!r}."
        )
    if arco_temporal != cds_temporal:
        raise RuntimeError(
            "ARCO and CDS schemas disagree on temporal_unit: "
            f"{arco_temporal!r} versus {cds_temporal!r}."
        )

    monthly_features = [
        *family_schema_entries(
            arco.schema,
            "monthly_features",
            "arco",
            "canonical_monthly",
        ),
        *family_schema_entries(
            cds.schema,
            "monthly_features",
            "cds_supplement",
            "canonical_monthly",
        ),
    ]
    forecast_features = [
        *family_schema_entries(
            arco.schema,
            "forecast_features",
            "arco",
            "forecast_safe",
        ),
        *family_schema_entries(
            cds.schema,
            "forecast_features",
            "cds_supplement",
            "forecast_safe",
        ),
    ]

    return {
        "schema_version": "1.0",
        "artifact_family": "era5_land_complete",
        "description": (
            "Strict concatenation of validated ARCO and CDS supplement "
            "ERA5-Land features on identical monthly grid keys."
        ),
        "spatial_unit": arco_spatial,
        "temporal_unit": arco_temporal,
        "source_families": {
            "arco": {
                "monthly_feature_count": len(arco.monthly_features),
                "forecast_feature_count": len(arco.forecast_features),
                "schema_path": str(arco.paths.schema),
                "schema_sha256": arco.hashes["schema"],
                "preparation_audit_path": str(arco.paths.audit),
                "preparation_audit_sha256": arco.hashes["audit"],
            },
            "cds_supplement": {
                "monthly_feature_count": len(cds.monthly_features),
                "forecast_feature_count": len(cds.forecast_features),
                "schema_path": str(cds.paths.schema),
                "schema_sha256": cds.hashes["schema"],
                "preparation_audit_path": str(cds.paths.audit),
                "preparation_audit_sha256": cds.hashes["audit"],
            },
        },
        "key_contract": {
            "monthly": list(MONTHLY_KEYS),
            "forecast_safe": list(FORECAST_KEYS),
            "join_type": "exact one-to-one key identity",
            "missing_key_policy": "hard failure",
            "imputation": False,
        },
        "forecast_safety": {
            "prediction_month": "period_month",
            "lag1": (
                "features from the immediately preceding complete "
                "calendar month"
            ),
            "roll3": (
                "features from the three complete calendar months "
                "preceding prediction"
            ),
            "same_month_weather_included": False,
        },
        "column_contract": {
            "monthly_key_count": len(MONTHLY_KEYS),
            "monthly_feature_count": len(monthly_features),
            "monthly_arco_feature_count": len(arco.monthly_features),
            "monthly_cds_supplement_feature_count": len(
                cds.monthly_features
            ),
            "forecast_key_count": len(FORECAST_KEYS),
            "forecast_feature_count": len(forecast_features),
            "forecast_arco_feature_count": len(arco.forecast_features),
            "forecast_cds_supplement_feature_count": len(
                cds.forecast_features
            ),
        },
        "monthly_features": monthly_features,
        "forecast_features": forecast_features,
    }


def validate_complete_outputs(
    monthly: pd.DataFrame,
    forecast: pd.DataFrame,
    monthly_features: Sequence[str],
    forecast_features: Sequence[str],
) -> dict[str, Any]:
    if len(monthly_features) != EXPECTED_COMPLETE_MONTHLY_FEATURE_COUNT:
        raise RuntimeError(
            "Complete monthly feature count mismatch: expected "
            f"{EXPECTED_COMPLETE_MONTHLY_FEATURE_COUNT}, "
            f"found {len(monthly_features)}."
        )
    if len(forecast_features) != EXPECTED_COMPLETE_FORECAST_FEATURE_COUNT:
        raise RuntimeError(
            "Complete forecast feature count mismatch: expected "
            f"{EXPECTED_COMPLETE_FORECAST_FEATURE_COUNT}, "
            f"found {len(forecast_features)}."
        )

    monthly_validation = validate_table(
        monthly,
        MONTHLY_KEYS,
        monthly_features,
        "complete monthly grid",
        EXPECTED_MONTHLY_ROW_COUNT,
        EXPECTED_SOURCE_MONTH_COUNT,
        "source_month",
        EXPECTED_SOURCE_PERIOD,
    )
    forecast_validation = validate_table(
        forecast,
        FORECAST_KEYS,
        forecast_features,
        "complete forecast-safe grid",
        EXPECTED_FORECAST_ROW_COUNT,
        EXPECTED_FORECAST_MONTH_COUNT,
        "period_month",
        EXPECTED_FORECAST_PERIOD,
    )
    return {
        "monthly": monthly_validation,
        "forecast_safe": forecast_validation,
        "expected_contract": {
            "monthly_rows": EXPECTED_MONTHLY_ROW_COUNT,
            "monthly_features": EXPECTED_COMPLETE_MONTHLY_FEATURE_COUNT,
            "forecast_rows": EXPECTED_FORECAST_ROW_COUNT,
            "forecast_features": EXPECTED_COMPLETE_FORECAST_FEATURE_COUNT,
            "grid_cells": EXPECTED_GRID_CELL_COUNT,
            "source_months": EXPECTED_SOURCE_MONTH_COUNT,
            "prediction_months": EXPECTED_FORECAST_MONTH_COUNT,
        },
    }


def output_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Strictly merge validated ARCO and CDS ERA5-Land feature tables."
        )
    )
    parser.add_argument(
        "--arco-monthly",
        type=Path,
        default=DEFAULT_ARCO_MONTHLY,
    )
    parser.add_argument(
        "--arco-forecast",
        type=Path,
        default=DEFAULT_ARCO_FORECAST,
    )
    parser.add_argument(
        "--arco-audit",
        type=Path,
        default=DEFAULT_ARCO_AUDIT,
    )
    parser.add_argument(
        "--arco-schema",
        type=Path,
        default=DEFAULT_ARCO_SCHEMA,
    )
    parser.add_argument(
        "--cds-monthly",
        type=Path,
        default=DEFAULT_CDS_MONTHLY,
    )
    parser.add_argument(
        "--cds-forecast",
        type=Path,
        default=DEFAULT_CDS_FORECAST,
    )
    parser.add_argument(
        "--cds-audit",
        type=Path,
        default=DEFAULT_CDS_AUDIT,
    )
    parser.add_argument(
        "--cds-schema",
        type=Path,
        default=DEFAULT_CDS_SCHEMA,
    )
    parser.add_argument(
        "--output-monthly",
        type=Path,
        default=DEFAULT_COMPLETE_MONTHLY,
    )
    parser.add_argument(
        "--output-forecast",
        type=Path,
        default=DEFAULT_COMPLETE_FORECAST,
    )
    parser.add_argument(
        "--output-audit",
        type=Path,
        default=DEFAULT_COMPLETE_AUDIT,
    )
    parser.add_argument(
        "--output-schema",
        type=Path,
        default=DEFAULT_COMPLETE_SCHEMA,
    )
    return parser


def resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def main() -> int:
    args = build_parser().parse_args()

    arco_paths = FamilyPaths(
        family="arco",
        monthly=resolved(args.arco_monthly),
        forecast=resolved(args.arco_forecast),
        audit=resolved(args.arco_audit),
        schema=resolved(args.arco_schema),
    )
    cds_paths = FamilyPaths(
        family="cds_supplement",
        monthly=resolved(args.cds_monthly),
        forecast=resolved(args.cds_forecast),
        audit=resolved(args.cds_audit),
        schema=resolved(args.cds_schema),
    )

    output_monthly = resolved(args.output_monthly)
    output_forecast = resolved(args.output_forecast)
    output_audit = resolved(args.output_audit)
    output_schema = resolved(args.output_schema)

    arco = load_family(arco_paths)
    cds = load_family(cds_paths)

    print("Verifying monthly feature-name disjointness and exact key identity")
    complete_monthly = combine_tables(
        arco.monthly,
        cds.monthly,
        MONTHLY_KEYS,
        arco.monthly_features,
        cds.monthly_features,
        "monthly merge",
    )

    print(
        "Verifying forecast-safe feature-name disjointness and exact key identity"
    )
    complete_forecast = combine_tables(
        arco.forecast,
        cds.forecast,
        FORECAST_KEYS,
        arco.forecast_features,
        cds.forecast_features,
        "forecast-safe merge",
    )

    complete_monthly_features = (
        *arco.monthly_features,
        *cds.monthly_features,
    )
    complete_forecast_features = (
        *arco.forecast_features,
        *cds.forecast_features,
    )

    validation = validate_complete_outputs(
        complete_monthly,
        complete_forecast,
        complete_monthly_features,
        complete_forecast_features,
    )

    complete_schema = build_complete_schema(arco, cds)
    schema_monthly_names = tuple(
        entry["name"] for entry in complete_schema["monthly_features"]
    )
    schema_forecast_names = tuple(
        entry["name"] for entry in complete_schema["forecast_features"]
    )
    if schema_monthly_names != complete_monthly_features:
        raise RuntimeError(
            "Complete monthly schema order does not match output columns."
        )
    if schema_forecast_names != complete_forecast_features:
        raise RuntimeError(
            "Complete forecast schema order does not match output columns."
        )

    print(f"Writing complete feature schema: {output_schema}")
    write_json_atomic(output_schema, complete_schema)
    print(f"Writing complete monthly grid: {output_monthly}")
    write_parquet_atomic(complete_monthly, output_monthly)
    print(f"Writing complete forecast-safe grid: {output_forecast}")
    write_parquet_atomic(complete_forecast, output_forecast)

    audit = {
        "report_schema_version": "1.0",
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "processor": {
            "file": Path(__file__).name,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "merge_contract": {
            "operation": "strict horizontal concatenation",
            "monthly_keys": list(MONTHLY_KEYS),
            "forecast_keys": list(FORECAST_KEYS),
            "monthly_keys_exactly_identical": True,
            "forecast_keys_exactly_identical": True,
            "one_to_one": True,
            "feature_name_collisions": [],
            "imputation_performed": False,
            "normalization_performed": False,
            "feature_recomputation_performed": False,
        },
        "sources": {
            "arco": {
                "preparation_audit": {
                    "path": str(arco.paths.audit),
                    "sha256": arco.hashes["audit"],
                    "status": arco.audit.get("status"),
                },
                "feature_schema": {
                    "path": str(arco.paths.schema),
                    "sha256": arco.hashes["schema"],
                },
                "monthly_grid": {
                    "path": str(arco.paths.monthly),
                    "sha256": arco.hashes["monthly"],
                    "bytes": arco.paths.monthly.stat().st_size,
                    "feature_count": len(arco.monthly_features),
                },
                "forecast_safe_grid": {
                    "path": str(arco.paths.forecast),
                    "sha256": arco.hashes["forecast"],
                    "bytes": arco.paths.forecast.stat().st_size,
                    "feature_count": len(arco.forecast_features),
                },
            },
            "cds_supplement": {
                "preparation_audit": {
                    "path": str(cds.paths.audit),
                    "sha256": cds.hashes["audit"],
                    "status": cds.audit.get("status"),
                },
                "feature_schema": {
                    "path": str(cds.paths.schema),
                    "sha256": cds.hashes["schema"],
                },
                "monthly_grid": {
                    "path": str(cds.paths.monthly),
                    "sha256": cds.hashes["monthly"],
                    "bytes": cds.paths.monthly.stat().st_size,
                    "feature_count": len(cds.monthly_features),
                },
                "forecast_safe_grid": {
                    "path": str(cds.paths.forecast),
                    "sha256": cds.hashes["forecast"],
                    "bytes": cds.paths.forecast.stat().st_size,
                    "feature_count": len(cds.forecast_features),
                },
            },
        },
        "validation": validation,
        "outputs": {
            "monthly_grid": output_record(output_monthly),
            "forecast_safe_monthly_grid": output_record(output_forecast),
            "feature_schema": output_record(output_schema),
        },
    }
    write_json_atomic(output_audit, audit)

    print("Status: PASS")
    print(f"Complete monthly grid: {output_monthly}")
    print(f"Complete forecast-safe grid: {output_forecast}")
    print(f"Complete build audit: {output_audit}")
    print(f"Complete feature schema: {output_schema}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
