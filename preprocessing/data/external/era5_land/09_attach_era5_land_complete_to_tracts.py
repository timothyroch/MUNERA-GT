#!/usr/bin/env python3
"""Attach the complete forecast-safe ERA5-Land grid to the frozen 484 tracts.

The script extends the sealed ARCO tract attachment without changing the
spatial method. It reuses the historical interpolation-weight artifact,
recomputes candidate weights only as a drift check, and requires bit-for-bit
reproduction of the 72 historical ARCO tract features before accepting the
28 CDS supplement features.

Inputs
------
* processed/era5_land_complete_forecast_safe_monthly_grid.parquet
* output/era5_land_complete_build_audit.json
* output/era5_land_complete_feature_schema.json
* data/ville_ai_unified_484_v0_ugnnv2/geography/
  claudia_city_montreal_484_geometries.parquet
* processed/era5_land_tract_interpolation_weights.parquet
* processed/era5_land_forecast_safe_tract_month.parquet
* output/era5_land_tract_attachment_audit.json

Outputs
-------
* processed/era5_land_complete_forecast_safe_tract_month.parquet
* output/era5_land_complete_tract_attachment_audit.json
* output/era5_land_complete_tract_feature_schema.json

Expected output
---------------
* 484 tracts x 53 prediction months = 25,652 rows
* 100 forecast-safe ERA5 features
* 72 ARCO features reproduced exactly from the historical tract artifact
* 28 CDS supplement features attached with the same frozen spatial weights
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

import geopandas as gpd
import numpy as np
import pandas as pd


SCRIPT_VERSION = "1.0.0"
SCRIPT_NAME = "09_attach_era5_land_complete_to_tracts.py"

EXPECTED_TRACTS = 484
EXPECTED_MONTHS = 53
EXPECTED_GRID_ROWS = 7_950
EXPECTED_ATTACHED_ROWS = EXPECTED_TRACTS * EXPECTED_MONTHS
EXPECTED_FEATURES = 100
EXPECTED_ARCO_FEATURES = 72
EXPECTED_CDS_FEATURES = 28
EXPECTED_LATITUDES = 10
EXPECTED_LONGITUDES = 15

EXPECTED_SOURCE_PERIOD = {"first": "2021-12", "last": "2026-04"}
EXPECTED_PREDICTION_PERIOD = {"first": "2022-01", "last": "2026-05"}

TARGET_CRS = "EPSG:4326"
INTERPOLATION_METHOD = "bilinear_at_polygon_representative_point"
REPRESENTATIVE_POINT_METHOD = "polygon_representative_point"
WEIGHT_COMPARISON_ATOL = 1.0e-12
WEIGHT_SUM_ATOL = 1.0e-12

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = (
    BASE_DIR.parents[2]
    if len(BASE_DIR.parents) > 2
    else BASE_DIR
)
DEFAULT_PROCESSED_DIR = BASE_DIR / "processed"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"

DEFAULT_COMPLETE_FORECAST_GRID = (
    DEFAULT_PROCESSED_DIR
    / "era5_land_complete_forecast_safe_monthly_grid.parquet"
)
DEFAULT_COMPLETE_BUILD_AUDIT = (
    DEFAULT_OUTPUT_DIR / "era5_land_complete_build_audit.json"
)
DEFAULT_COMPLETE_FEATURE_SCHEMA = (
    DEFAULT_OUTPUT_DIR / "era5_land_complete_feature_schema.json"
)
DEFAULT_TRACT_GEOMETRIES = (
    REPO_ROOT
    / "data"
    / "ville_ai_unified_484_v0_ugnnv2"
    / "geography"
    / "claudia_city_montreal_484_geometries.parquet"
)
DEFAULT_FROZEN_WEIGHTS = (
    DEFAULT_PROCESSED_DIR / "era5_land_tract_interpolation_weights.parquet"
)
DEFAULT_HISTORICAL_ARCO_ATTACHED = (
    DEFAULT_PROCESSED_DIR / "era5_land_forecast_safe_tract_month.parquet"
)
DEFAULT_HISTORICAL_ATTACHMENT_AUDIT = (
    DEFAULT_OUTPUT_DIR / "era5_land_tract_attachment_audit.json"
)
DEFAULT_OUTPUT_ATTACHED = (
    DEFAULT_PROCESSED_DIR
    / "era5_land_complete_forecast_safe_tract_month.parquet"
)
DEFAULT_OUTPUT_AUDIT = (
    DEFAULT_OUTPUT_DIR / "era5_land_complete_tract_attachment_audit.json"
)
DEFAULT_OUTPUT_SCHEMA = (
    DEFAULT_OUTPUT_DIR / "era5_land_complete_tract_feature_schema.json"
)

IDENTITY_COLUMNS = (
    "zone_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
)
GRID_KEYS = ("source_month", "period_month", "latitude", "longitude")
OUTPUT_PRIMARY_KEY = ("zone_id", "period_month")

WEIGHT_COLUMNS = (
    "weight_lower_lat_lower_lon",
    "weight_lower_lat_upper_lon",
    "weight_upper_lat_lower_lon",
    "weight_upper_lat_upper_lon",
)
INDEX_COLUMNS = (
    "latitude_lower_index",
    "latitude_upper_index",
    "longitude_lower_index",
    "longitude_upper_index",
)
GRID_BOUND_COLUMNS = (
    "latitude_lower",
    "latitude_upper",
    "longitude_lower",
    "longitude_upper",
)
FRACTION_COLUMNS = (
    "latitude_fraction",
    "longitude_fraction",
)
REPRESENTATIVE_COLUMNS = (
    "representative_longitude",
    "representative_latitude",
)
WEIGHT_REQUIRED_COLUMNS = {
    "zone_id",
    "benchmark_tract_index",
    "representative_longitude",
    "representative_latitude",
    "representative_point_method",
    "interpolation_method",
    *GRID_BOUND_COLUMNS,
    *FRACTION_COLUMNS,
    *WEIGHT_COLUMNS,
    *INDEX_COLUMNS,
}


class AttachmentError(RuntimeError):
    """Raised when an attachment contract is violated."""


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
        raise AttachmentError(f"{label} is not a regular file: {path}")
    if path.stat().st_size == 0:
        raise AttachmentError(f"{label} is empty: {path}")


def read_json(path: Path, label: str) -> dict[str, Any]:
    require_file(path, label)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AttachmentError(f"Cannot read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AttachmentError(f"{label} root must be an object: {path}")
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
        raise AttachmentError(
            "Parquet output requires pyarrow. Install it with: "
            ".venv/bin/python -m pip install pyarrow"
        ) from exc
    temporary.replace(path)


def read_parquet(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    try:
        frame = pd.read_parquet(path, engine="pyarrow")
    except ImportError as exc:
        raise AttachmentError(
            "Parquet input requires pyarrow. Install it with: "
            ".venv/bin/python -m pip install pyarrow"
        ) from exc
    except Exception as exc:
        raise AttachmentError(f"Cannot read {label} {path}: {exc}") from exc
    if not isinstance(frame, pd.DataFrame):
        raise AttachmentError(f"{label} did not decode as a DataFrame.")
    return frame


def canonical_zone_id(value: Any) -> str:
    text = str(value).strip()
    if re.fullmatch(r"\d{7}\.\d{2}", text):
        return text
    if text.startswith("2021S0507"):
        suffix = text[len("2021S0507") :]
        if re.fullmatch(r"\d{7}\.\d{2}", suffix):
            return suffix
    raise AttachmentError(f"Invalid census-tract identifier: {value!r}")


def audited_output_entry(
    audit: Mapping[str, Any],
    key: str,
    label: str,
) -> Mapping[str, Any]:
    outputs = audit.get("outputs")
    if not isinstance(outputs, Mapping):
        raise AttachmentError(f"{label} has no outputs object.")
    entry = outputs.get(key)
    if not isinstance(entry, Mapping):
        raise AttachmentError(f"{label} has no outputs.{key} entry.")
    return entry


def verify_file_against_audit(
    path: Path,
    entry: Mapping[str, Any],
    label: str,
) -> str:
    require_file(path, label)
    expected_hash = entry.get("sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise AttachmentError(f"{label} audit entry has no valid SHA-256.")
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise AttachmentError(
            f"{label} SHA-256 differs from its audit. "
            f"Expected {expected_hash}, found {actual_hash}."
        )

    expected_bytes = entry.get("bytes")
    if expected_bytes is not None:
        if not isinstance(expected_bytes, int):
            raise AttachmentError(
                f"{label} audit byte count is not an integer."
            )
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise AttachmentError(
                f"{label} byte count differs from its audit. "
                f"Expected {expected_bytes}, found {actual_bytes}."
            )
    return actual_hash


def validate_complete_upstream(
    grid_path: Path,
    build_audit_path: Path,
    feature_schema_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[str], list[str], list[str]]:
    build_audit = read_json(build_audit_path, "Complete ERA5 build audit")
    if build_audit.get("status") != "PASS":
        raise AttachmentError(
            "Complete ERA5 build audit status must be PASS. "
            f"Found {build_audit.get('status')!r}."
        )

    validation = build_audit.get("validation")
    if not isinstance(validation, Mapping):
        raise AttachmentError(
            "Complete ERA5 build audit has no validation object."
        )
    forecast_validation = validation.get("forecast_safe")
    if not isinstance(forecast_validation, Mapping):
        raise AttachmentError(
            "Complete ERA5 build audit has no forecast_safe validation."
        )
    expected_validation = {
        "row_count": EXPECTED_GRID_ROWS,
        "feature_count": EXPECTED_FEATURES,
        "grid_cell_count": 150,
        "duplicate_key_count": 0,
        "null_count": 0,
        "infinite_feature_count": 0,
    }
    for key, expected in expected_validation.items():
        observed = forecast_validation.get(key)
        if observed != expected:
            raise AttachmentError(
                f"Complete build audit validation.{key} expected "
                f"{expected!r}, found {observed!r}."
            )
    if forecast_validation.get("period") != {
        "first": "2022-01",
        "last": "2026-05",
        "count": 53,
    }:
        raise AttachmentError(
            "Complete build audit has an unexpected forecast period."
        )

    merge_contract = build_audit.get("merge_contract")
    if not isinstance(merge_contract, Mapping):
        raise AttachmentError("Complete build audit has no merge_contract.")
    required_merge_flags = {
        "monthly_keys_exactly_identical": True,
        "forecast_keys_exactly_identical": True,
        "one_to_one": True,
        "imputation_performed": False,
        "normalization_performed": False,
        "feature_recomputation_performed": False,
    }
    for key, expected in required_merge_flags.items():
        if merge_contract.get(key) is not expected:
            raise AttachmentError(
                f"Complete merge contract {key!r} expected {expected!r}, "
                f"found {merge_contract.get(key)!r}."
            )

    verify_file_against_audit(
        grid_path,
        audited_output_entry(
            build_audit,
            "forecast_safe_monthly_grid",
            "Complete ERA5 build audit",
        ),
        "Complete forecast-safe ERA5 grid",
    )
    verify_file_against_audit(
        feature_schema_path,
        audited_output_entry(
            build_audit,
            "feature_schema",
            "Complete ERA5 build audit",
        ),
        "Complete ERA5 feature schema",
    )

    schema = read_json(feature_schema_path, "Complete ERA5 feature schema")
    if schema.get("artifact_family") != "era5_land_complete":
        raise AttachmentError(
            "Complete feature schema has an unexpected artifact_family."
        )
    forecast_safety = schema.get("forecast_safety")
    if not isinstance(forecast_safety, Mapping):
        raise AttachmentError(
            "Complete feature schema has no forecast_safety object."
        )
    if forecast_safety.get("same_month_weather_included") is not False:
        raise AttachmentError(
            "Complete feature schema does not exclude same-month weather."
        )

    entries = schema.get("forecast_features")
    if not isinstance(entries, list):
        raise AttachmentError(
            "Complete feature schema forecast_features must be a list."
        )
    if len(entries) != EXPECTED_FEATURES:
        raise AttachmentError(
            f"Expected {EXPECTED_FEATURES} forecast features in the schema, "
            f"found {len(entries)}."
        )

    feature_names: list[str] = []
    arco_features: list[str] = []
    cds_features: list[str] = []
    seen: set[str] = set()
    family_sequence: list[str] = []

    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise AttachmentError(
                f"forecast_features[{index}] must be an object."
            )
        name = entry.get("name")
        family = entry.get("source_family")
        temporal_view = entry.get("temporal_view")
        if not isinstance(name, str) or not name:
            raise AttachmentError(
                f"forecast_features[{index}] has no valid name."
            )
        if name in seen:
            raise AttachmentError(
                f"Complete feature schema contains duplicate feature {name!r}."
            )
        if family not in {"arco", "cds_supplement"}:
            raise AttachmentError(
                f"Feature {name!r} has invalid source_family {family!r}."
            )
        if temporal_view not in {"lag1", "roll3"}:
            raise AttachmentError(
                f"Feature {name!r} has invalid temporal_view "
                f"{temporal_view!r}."
            )
        seen.add(name)
        feature_names.append(name)
        family_sequence.append(str(family))
        if family == "arco":
            arco_features.append(name)
        else:
            cds_features.append(name)

    if len(arco_features) != EXPECTED_ARCO_FEATURES:
        raise AttachmentError(
            f"Expected {EXPECTED_ARCO_FEATURES} ARCO features, "
            f"found {len(arco_features)}."
        )
    if len(cds_features) != EXPECTED_CDS_FEATURES:
        raise AttachmentError(
            f"Expected {EXPECTED_CDS_FEATURES} CDS features, "
            f"found {len(cds_features)}."
        )
    expected_sequence = (
        ["arco"] * EXPECTED_ARCO_FEATURES
        + ["cds_supplement"] * EXPECTED_CDS_FEATURES
    )
    if family_sequence != expected_sequence:
        raise AttachmentError(
            "Complete schema must order all 72 ARCO features before "
            "the 28 CDS supplement features."
        )

    return build_audit, schema, feature_names, arco_features, cds_features


def load_complete_grid(
    path: Path,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    grid = read_parquet(path, "Complete forecast-safe ERA5 grid")
    expected_columns = [*GRID_KEYS, *feature_names]
    missing = sorted(set(expected_columns) - set(grid.columns))
    extra = sorted(set(grid.columns) - set(expected_columns))
    if missing or extra:
        raise AttachmentError(
            f"Complete grid column contract mismatch. "
            f"Missing={missing}, extra={extra}"
        )
    grid = grid.loc[:, expected_columns].copy()

    grid["source_month"] = pd.to_datetime(
        grid["source_month"],
        errors="raise",
    )
    grid["period_month"] = pd.to_datetime(
        grid["period_month"],
        errors="raise",
    )
    grid["latitude"] = pd.to_numeric(
        grid["latitude"],
        errors="raise",
    ).astype(np.float64)
    grid["longitude"] = pd.to_numeric(
        grid["longitude"],
        errors="raise",
    ).astype(np.float64)
    grid.loc[:, list(feature_names)] = grid.loc[
        :, list(feature_names)
    ].apply(pd.to_numeric, errors="raise")

    if len(grid) != EXPECTED_GRID_ROWS:
        raise AttachmentError(
            f"Expected {EXPECTED_GRID_ROWS} complete grid rows, "
            f"found {len(grid)}."
        )
    if grid.duplicated(list(GRID_KEYS)).any():
        raise AttachmentError("Complete grid contains duplicate keys.")
    if grid.isna().any().any():
        raise AttachmentError("Complete grid contains missing values.")
    feature_values = grid.loc[:, list(feature_names)].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    if np.isinf(feature_values).any():
        raise AttachmentError(
            "Complete grid contains infinite feature values."
        )

    source_period = grid["source_month"].dt.to_period("M")
    prediction_period = grid["period_month"].dt.to_period("M")
    if not bool((source_period + 1 == prediction_period).all()):
        raise AttachmentError(
            "Complete grid source_month is not exactly one month before "
            "period_month."
        )

    period_summary = {
        "first": grid["period_month"].min().strftime("%Y-%m"),
        "last": grid["period_month"].max().strftime("%Y-%m"),
    }
    source_summary = {
        "first": grid["source_month"].min().strftime("%Y-%m"),
        "last": grid["source_month"].max().strftime("%Y-%m"),
    }
    if period_summary != EXPECTED_PREDICTION_PERIOD:
        raise AttachmentError(
            f"Unexpected prediction period: {period_summary}"
        )
    if source_summary != EXPECTED_SOURCE_PERIOD:
        raise AttachmentError(f"Unexpected source period: {source_summary}")

    latitudes = np.sort(grid["latitude"].unique())
    longitudes = np.sort(grid["longitude"].unique())
    if len(latitudes) != EXPECTED_LATITUDES:
        raise AttachmentError(
            f"Expected {EXPECTED_LATITUDES} latitudes, "
            f"found {len(latitudes)}."
        )
    if len(longitudes) != EXPECTED_LONGITUDES:
        raise AttachmentError(
            f"Expected {EXPECTED_LONGITUDES} longitudes, "
            f"found {len(longitudes)}."
        )
    expected_cells = pd.MultiIndex.from_product(
        [latitudes, longitudes],
        names=["latitude", "longitude"],
    )
    for month, part in grid.groupby(
        "period_month",
        sort=True,
        observed=True,
    ):
        observed_cells = pd.MultiIndex.from_frame(
            part[["latitude", "longitude"]]
        )
        if len(part) != len(expected_cells):
            raise AttachmentError(
                f"{month:%Y-%m} has {len(part)} grid rows instead of "
                f"{len(expected_cells)}."
            )
        if not observed_cells.sort_values().equals(expected_cells):
            raise AttachmentError(
                f"{month:%Y-%m} does not contain the complete regular grid."
            )

    return grid.sort_values(
        ["period_month", "latitude", "longitude"],
        kind="stable",
    ).reset_index(drop=True)


def load_tract_points(
    path: Path,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, str]:
    require_file(path, "Frozen tract geometry")
    try:
        tracts = gpd.read_parquet(path)
    except Exception as exc:
        raise AttachmentError(
            f"Cannot read frozen tract geometries {path}: {exc}"
        ) from exc

    if tracts.crs is None:
        raise AttachmentError("Frozen tract geometries have no CRS.")
    source_crs = str(tracts.crs)

    required = {"zone_id", "benchmark_tract_index", "geometry"}
    missing = sorted(required - set(tracts.columns))
    if missing:
        raise AttachmentError(
            f"Frozen tract geometry is missing columns: {missing}"
        )

    tracts = tracts.copy()
    tracts["zone_id"] = tracts["zone_id"].map(canonical_zone_id)
    tracts["benchmark_tract_index"] = pd.to_numeric(
        tracts["benchmark_tract_index"],
        errors="raise",
    ).astype(int)
    tracts = tracts.sort_values(
        "benchmark_tract_index",
        kind="stable",
    ).reset_index(drop=True)

    if len(tracts) != EXPECTED_TRACTS:
        raise AttachmentError(
            f"Expected {EXPECTED_TRACTS} tract rows, found {len(tracts)}."
        )
    if tracts["zone_id"].nunique() != EXPECTED_TRACTS:
        raise AttachmentError(
            "Frozen geometry does not contain 484 unique zone IDs."
        )
    if tracts["benchmark_tract_index"].tolist() != list(
        range(EXPECTED_TRACTS)
    ):
        raise AttachmentError(
            "benchmark_tract_index must be contiguous from 0 through 483."
        )
    if tracts.geometry.isna().any() or tracts.geometry.is_empty.any():
        raise AttachmentError(
            "Frozen tract geometries contain missing or empty shapes."
        )
    if (~tracts.geometry.is_valid).any():
        bad = tracts.loc[
            ~tracts.geometry.is_valid,
            "zone_id",
        ].tolist()
        raise AttachmentError(
            f"Frozen tract geometries contain invalid shapes: {bad[:20]}"
        )

    projected_points = tracts.geometry.representative_point()
    point_geometries = gpd.GeoDataFrame(
        tracts[
            [
                column
                for column in IDENTITY_COLUMNS
                if column in tracts.columns
            ]
        ].copy(),
        geometry=projected_points,
        crs=tracts.crs,
    ).to_crs(TARGET_CRS)

    identities = point_geometries.drop(columns="geometry").copy()
    identities["representative_longitude"] = (
        point_geometries.geometry.x.to_numpy(dtype=np.float64)
    )
    identities["representative_latitude"] = (
        point_geometries.geometry.y.to_numpy(dtype=np.float64)
    )
    identities["representative_point_method"] = (
        REPRESENTATIVE_POINT_METHOD
    )

    if not np.isfinite(
        identities[
            ["representative_longitude", "representative_latitude"]
        ].to_numpy(dtype=np.float64)
    ).all():
        raise AttachmentError(
            "Computed tract representative points are non-finite."
        )

    return tracts, identities, source_crs


def bracket_indices(
    grid_values: np.ndarray,
    points: np.ndarray,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if grid_values.ndim != 1 or len(grid_values) < 2:
        raise AttachmentError(
            f"{label} grid must contain at least two coordinates."
        )
    if not np.all(np.diff(grid_values) > 0):
        raise AttachmentError(
            f"{label} grid must be strictly increasing."
        )

    tolerance = 1.0e-10
    outside = (
        (points < grid_values[0] - tolerance)
        | (points > grid_values[-1] + tolerance)
    )
    if outside.any():
        examples = points[outside][:10].tolist()
        raise AttachmentError(
            f"{int(outside.sum())} tract representative points fall "
            f"outside the {label} grid [{grid_values[0]}, "
            f"{grid_values[-1]}]. Examples: {examples}"
        )

    clipped = np.clip(points, grid_values[0], grid_values[-1])
    upper = np.searchsorted(grid_values, clipped, side="right")
    upper = np.clip(upper, 1, len(grid_values) - 1)
    lower = upper - 1
    denominator = grid_values[upper] - grid_values[lower]
    fraction = (clipped - grid_values[lower]) / denominator
    return (
        lower.astype(int),
        upper.astype(int),
        fraction.astype(np.float64),
    )


def build_candidate_weights(
    identities: pd.DataFrame,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> pd.DataFrame:
    lat0, lat1, lat_fraction = bracket_indices(
        latitudes,
        identities["representative_latitude"].to_numpy(
            dtype=np.float64
        ),
        "latitude",
    )
    lon0, lon1, lon_fraction = bracket_indices(
        longitudes,
        identities["representative_longitude"].to_numpy(
            dtype=np.float64
        ),
        "longitude",
    )

    weights = identities.copy()
    weights["interpolation_method"] = INTERPOLATION_METHOD
    weights["latitude_lower"] = latitudes[lat0]
    weights["latitude_upper"] = latitudes[lat1]
    weights["longitude_lower"] = longitudes[lon0]
    weights["longitude_upper"] = longitudes[lon1]
    weights["latitude_fraction"] = lat_fraction
    weights["longitude_fraction"] = lon_fraction
    weights["weight_lower_lat_lower_lon"] = (
        (1.0 - lat_fraction) * (1.0 - lon_fraction)
    )
    weights["weight_lower_lat_upper_lon"] = (
        (1.0 - lat_fraction) * lon_fraction
    )
    weights["weight_upper_lat_lower_lon"] = (
        lat_fraction * (1.0 - lon_fraction)
    )
    weights["weight_upper_lat_upper_lon"] = (
        lat_fraction * lon_fraction
    )
    weights["latitude_lower_index"] = lat0
    weights["latitude_upper_index"] = lat1
    weights["longitude_lower_index"] = lon0
    weights["longitude_upper_index"] = lon1

    sums = weights.loc[:, list(WEIGHT_COLUMNS)].sum(axis=1)
    if not np.allclose(
        sums.to_numpy(dtype=np.float64),
        1.0,
        atol=WEIGHT_SUM_ATOL,
        rtol=0.0,
    ):
        raise AttachmentError(
            "Candidate bilinear weights do not sum to one."
        )
    if (
        weights.loc[:, list(WEIGHT_COLUMNS)] < -WEIGHT_SUM_ATOL
    ).any().any():
        raise AttachmentError(
            "Candidate bilinear interpolation produced a negative weight."
        )
    return weights


def load_and_validate_frozen_weights(
    path: Path,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> pd.DataFrame:
    weights = read_parquet(path, "Frozen ERA5 tract interpolation weights")
    missing = sorted(WEIGHT_REQUIRED_COLUMNS - set(weights.columns))
    if missing:
        raise AttachmentError(
            f"Frozen weight table is missing columns: {missing}"
        )

    weights = weights.copy()
    weights["zone_id"] = weights["zone_id"].map(canonical_zone_id)
    weights["benchmark_tract_index"] = pd.to_numeric(
        weights["benchmark_tract_index"],
        errors="raise",
    ).astype(int)
    weights = weights.sort_values(
        "benchmark_tract_index",
        kind="stable",
    ).reset_index(drop=True)

    if len(weights) != EXPECTED_TRACTS:
        raise AttachmentError(
            f"Expected {EXPECTED_TRACTS} frozen weight rows, "
            f"found {len(weights)}."
        )
    if weights["zone_id"].nunique() != EXPECTED_TRACTS:
        raise AttachmentError(
            "Frozen weights do not contain 484 unique zone IDs."
        )
    if weights["benchmark_tract_index"].tolist() != list(
        range(EXPECTED_TRACTS)
    ):
        raise AttachmentError(
            "Frozen weight benchmark indices are not contiguous 0..483."
        )
    if weights["interpolation_method"].nunique() != 1:
        raise AttachmentError(
            "Frozen weights contain multiple interpolation methods."
        )
    if (
        weights["interpolation_method"].iloc[0]
        != INTERPOLATION_METHOD
    ):
        raise AttachmentError(
            "Frozen weights use an unexpected interpolation method."
        )
    if weights["representative_point_method"].nunique() != 1:
        raise AttachmentError(
            "Frozen weights contain multiple representative-point methods."
        )
    if (
        weights["representative_point_method"].iloc[0]
        != REPRESENTATIVE_POINT_METHOD
    ):
        raise AttachmentError(
            "Frozen weights use an unexpected representative-point method."
        )

    numeric_columns = [
        *REPRESENTATIVE_COLUMNS,
        *GRID_BOUND_COLUMNS,
        *FRACTION_COLUMNS,
        *WEIGHT_COLUMNS,
        *INDEX_COLUMNS,
    ]
    for column in numeric_columns:
        weights[column] = pd.to_numeric(
            weights[column],
            errors="raise",
        )
    numeric_values = weights.loc[
        :, numeric_columns
    ].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_values).all():
        raise AttachmentError(
            "Frozen weights contain non-finite numerical values."
        )

    for column in INDEX_COLUMNS:
        raw = weights[column].to_numpy(dtype=np.float64)
        rounded = np.rint(raw).astype(int)
        if not np.array_equal(raw, rounded.astype(np.float64)):
            raise AttachmentError(
                f"Frozen weight index {column} is not integral."
            )
        weights[column] = rounded

    lat0 = weights["latitude_lower_index"].to_numpy(dtype=int)
    lat1 = weights["latitude_upper_index"].to_numpy(dtype=int)
    lon0 = weights["longitude_lower_index"].to_numpy(dtype=int)
    lon1 = weights["longitude_upper_index"].to_numpy(dtype=int)

    if (
        (lat0 < 0).any()
        or (lat1 >= len(latitudes)).any()
        or (lon0 < 0).any()
        or (lon1 >= len(longitudes)).any()
    ):
        raise AttachmentError(
            "Frozen weight indices fall outside the complete ERA5 grid."
        )
    if not np.array_equal(lat1, lat0 + 1):
        raise AttachmentError(
            "Frozen latitude brackets are not adjacent grid indices."
        )
    if not np.array_equal(lon1, lon0 + 1):
        raise AttachmentError(
            "Frozen longitude brackets are not adjacent grid indices."
        )

    bound_expectations = {
        "latitude_lower": latitudes[lat0],
        "latitude_upper": latitudes[lat1],
        "longitude_lower": longitudes[lon0],
        "longitude_upper": longitudes[lon1],
    }
    for column, expected in bound_expectations.items():
        observed = weights[column].to_numpy(dtype=np.float64)
        if not np.array_equal(observed, expected):
            raise AttachmentError(
                f"Frozen weight column {column} does not match grid indices."
            )

    fractions = weights.loc[
        :, list(FRACTION_COLUMNS)
    ].to_numpy(dtype=np.float64)
    if (fractions < -WEIGHT_SUM_ATOL).any() or (
        fractions > 1.0 + WEIGHT_SUM_ATOL
    ).any():
        raise AttachmentError(
            "Frozen interpolation fractions fall outside [0, 1]."
        )

    weight_values = weights.loc[
        :, list(WEIGHT_COLUMNS)
    ].to_numpy(dtype=np.float64)
    if (weight_values < -WEIGHT_SUM_ATOL).any():
        raise AttachmentError(
            "Frozen interpolation weights contain negative values."
        )
    sums = weight_values.sum(axis=1)
    if not np.allclose(
        sums,
        1.0,
        atol=WEIGHT_SUM_ATOL,
        rtol=0.0,
    ):
        raise AttachmentError(
            "Frozen interpolation weights do not sum to one."
        )

    return weights


def compare_candidate_and_frozen_weights(
    candidate: pd.DataFrame,
    frozen: pd.DataFrame,
) -> dict[str, Any]:
    candidate = candidate.sort_values(
        "benchmark_tract_index",
        kind="stable",
    ).reset_index(drop=True)
    frozen = frozen.sort_values(
        "benchmark_tract_index",
        kind="stable",
    ).reset_index(drop=True)

    text_columns = [
        "zone_id",
        "representative_point_method",
        "interpolation_method",
    ]
    for optional in ("CTUID", "CTNAME", "DGUID"):
        if optional in candidate.columns and optional in frozen.columns:
            text_columns.append(optional)

    for column in text_columns:
        left = candidate[column].astype("string")
        right = frozen[column].astype("string")
        if not left.equals(right):
            raise AttachmentError(
                f"Candidate and frozen weights differ in {column!r}."
            )

    if not np.array_equal(
        candidate["benchmark_tract_index"].to_numpy(dtype=int),
        frozen["benchmark_tract_index"].to_numpy(dtype=int),
    ):
        raise AttachmentError(
            "Candidate and frozen weights differ in benchmark tract order."
        )

    index_max_difference = 0
    for column in INDEX_COLUMNS:
        left = candidate[column].to_numpy(dtype=int)
        right = frozen[column].to_numpy(dtype=int)
        difference = int(np.max(np.abs(left - right)))
        index_max_difference = max(index_max_difference, difference)
        if not np.array_equal(left, right):
            raise AttachmentError(
                f"Candidate and frozen weights differ in index {column!r}."
            )

    compared_numeric_columns = [
        *REPRESENTATIVE_COLUMNS,
        *GRID_BOUND_COLUMNS,
        *FRACTION_COLUMNS,
        *WEIGHT_COLUMNS,
    ]
    max_abs_by_column: dict[str, float] = {}
    for column in compared_numeric_columns:
        left = candidate[column].to_numpy(dtype=np.float64)
        right = frozen[column].to_numpy(dtype=np.float64)
        max_abs = float(np.max(np.abs(left - right)))
        max_abs_by_column[column] = max_abs
        if not np.allclose(
            left,
            right,
            atol=WEIGHT_COMPARISON_ATOL,
            rtol=0.0,
        ):
            raise AttachmentError(
                f"Candidate and frozen weights differ in {column!r}. "
                f"Maximum absolute difference: {max_abs}"
            )

    return {
        "status": "PASS",
        "row_count": len(frozen),
        "comparison_atol": WEIGHT_COMPARISON_ATOL,
        "index_max_abs_difference": index_max_difference,
        "numeric_max_abs_difference_by_column": max_abs_by_column,
        "overall_numeric_max_abs_difference": max(
            max_abs_by_column.values(),
            default=0.0,
        ),
    }


def matrix_for_feature(
    month_grid: pd.DataFrame,
    feature: str,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> np.ndarray:
    indexed = month_grid.set_index(
        ["latitude", "longitude"]
    )[feature]
    expected_index = pd.MultiIndex.from_product(
        [latitudes, longitudes],
        names=["latitude", "longitude"],
    )
    aligned = indexed.reindex(expected_index)
    if aligned.isna().any():
        raise AttachmentError(
            f"Feature {feature!r} does not contain a complete regular grid "
            "for one prediction month."
        )
    return aligned.to_numpy(dtype=np.float64).reshape(
        len(latitudes),
        len(longitudes),
    )


def interpolate_all_months(
    grid: pd.DataFrame,
    weights: pd.DataFrame,
    feature_names: Sequence[str],
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> pd.DataFrame:
    identity_columns = [
        column
        for column in IDENTITY_COLUMNS
        if column in weights.columns
    ]
    static_columns = [
        *identity_columns,
        "representative_longitude",
        "representative_latitude",
        "representative_point_method",
        "interpolation_method",
    ]

    lat0 = weights["latitude_lower_index"].to_numpy(dtype=int)
    lat1 = weights["latitude_upper_index"].to_numpy(dtype=int)
    lon0 = weights["longitude_lower_index"].to_numpy(dtype=int)
    lon1 = weights["longitude_upper_index"].to_numpy(dtype=int)
    w00 = weights["weight_lower_lat_lower_lon"].to_numpy(
        dtype=np.float64
    )
    w01 = weights["weight_lower_lat_upper_lon"].to_numpy(
        dtype=np.float64
    )
    w10 = weights["weight_upper_lat_lower_lon"].to_numpy(
        dtype=np.float64
    )
    w11 = weights["weight_upper_lat_upper_lon"].to_numpy(
        dtype=np.float64
    )

    grouped = list(
        grid.groupby("period_month", sort=True, observed=True)
    )
    if len(grouped) != EXPECTED_MONTHS:
        raise AttachmentError(
            f"Expected {EXPECTED_MONTHS} prediction months, "
            f"found {len(grouped)}."
        )

    frames: list[pd.DataFrame] = []
    for index, (period_month, month_grid) in enumerate(grouped, start=1):
        print(
            f"[{index}/{EXPECTED_MONTHS}] "
            f"Interpolating {period_month:%Y-%m}"
        )
        source_months = month_grid["source_month"].drop_duplicates()
        if len(source_months) != 1:
            raise AttachmentError(
                f"Prediction month {period_month:%Y-%m} has multiple "
                "source months."
            )

        base = weights.loc[:, static_columns].copy()
        base.insert(
            len(identity_columns),
            "source_month",
            source_months.iloc[0],
        )
        base.insert(
            len(identity_columns) + 1,
            "period_month",
            period_month,
        )

        feature_data: dict[str, np.ndarray] = {}
        for feature in feature_names:
            matrix = matrix_for_feature(
                month_grid,
                feature,
                latitudes,
                longitudes,
            )
            values = (
                w00 * matrix[lat0, lon0]
                + w01 * matrix[lat0, lon1]
                + w10 * matrix[lat1, lon0]
                + w11 * matrix[lat1, lon1]
            )
            feature_data[feature] = values.astype(np.float32)

        feature_frame = pd.DataFrame(
            feature_data,
            columns=list(feature_names),
        )
        output = pd.concat(
            [
                base.reset_index(drop=True),
                feature_frame.reset_index(drop=True),
            ],
            axis=1,
        )
        frames.append(output)

    attached = pd.concat(frames, ignore_index=True)
    attached = attached.sort_values(
        ["period_month", "benchmark_tract_index"],
        kind="stable",
    ).reset_index(drop=True)
    return attached


def validate_historical_arco_artifact(
    historical_path: Path,
    historical_audit_path: Path,
    arco_features: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    historical_audit = read_json(
        historical_audit_path,
        "Historical ARCO tract attachment audit",
    )
    if historical_audit.get("status") != "PASS":
        raise AttachmentError(
            "Historical ARCO tract attachment audit must have status PASS."
        )

    entry = audited_output_entry(
        historical_audit,
        "tract_month_features",
        "Historical ARCO tract attachment audit",
    )
    historical_hash = verify_file_against_audit(
        historical_path,
        entry,
        "Historical ARCO tract-month features",
    )

    historical = read_parquet(
        historical_path,
        "Historical ARCO tract-month features",
    )
    required = {
        "zone_id",
        "benchmark_tract_index",
        "source_month",
        "period_month",
        *arco_features,
    }
    missing = sorted(required - set(historical.columns))
    if missing:
        raise AttachmentError(
            f"Historical ARCO tract artifact is missing columns: {missing}"
        )

    historical = historical.copy()
    historical["zone_id"] = historical["zone_id"].map(
        canonical_zone_id
    )
    historical["benchmark_tract_index"] = pd.to_numeric(
        historical["benchmark_tract_index"],
        errors="raise",
    ).astype(int)
    historical["source_month"] = pd.to_datetime(
        historical["source_month"],
        errors="raise",
    )
    historical["period_month"] = pd.to_datetime(
        historical["period_month"],
        errors="raise",
    )
    historical.loc[:, list(arco_features)] = historical.loc[
        :, list(arco_features)
    ].apply(pd.to_numeric, errors="raise")

    if len(historical) != EXPECTED_ATTACHED_ROWS:
        raise AttachmentError(
            f"Historical ARCO tract artifact must contain "
            f"{EXPECTED_ATTACHED_ROWS} rows, found {len(historical)}."
        )
    if historical.duplicated(
        ["zone_id", "period_month"]
    ).any():
        raise AttachmentError(
            "Historical ARCO tract artifact contains duplicate keys."
        )
    if historical[
        [
            "zone_id",
            "benchmark_tract_index",
            "source_month",
            "period_month",
            *arco_features,
        ]
    ].isna().any().any():
        raise AttachmentError(
            "Historical ARCO tract artifact contains missing values."
        )
    historical_values = historical.loc[
        :, list(arco_features)
    ].to_numpy(dtype=np.float64)
    if np.isinf(historical_values).any():
        raise AttachmentError(
            "Historical ARCO tract artifact contains infinite values."
        )

    return historical, historical_audit, historical_hash


def regression_check_arco(
    complete_attached: pd.DataFrame,
    historical_arco: pd.DataFrame,
    arco_features: Sequence[str],
) -> dict[str, Any]:
    comparison_keys = [
        "period_month",
        "benchmark_tract_index",
        "zone_id",
        "source_month",
    ]
    complete_sorted = complete_attached.sort_values(
        comparison_keys,
        kind="stable",
    ).reset_index(drop=True)
    historical_sorted = historical_arco.sort_values(
        comparison_keys,
        kind="stable",
    ).reset_index(drop=True)

    for key in comparison_keys:
        left = complete_sorted[key]
        right = historical_sorted[key]
        if not left.equals(right):
            raise AttachmentError(
                f"Complete and historical ARCO outputs differ in key {key!r}."
            )

    complete_values = complete_sorted.loc[
        :, list(arco_features)
    ].to_numpy()
    historical_values = historical_sorted.loc[
        :, list(arco_features)
    ].to_numpy()

    exact = np.array_equal(
        complete_values,
        historical_values,
        equal_nan=False,
    )
    if exact:
        maximum_absolute_difference = 0.0
        differing_value_count = 0
    else:
        difference = np.abs(
            complete_values.astype(np.float64)
            - historical_values.astype(np.float64)
        )
        maximum_absolute_difference = float(np.max(difference))
        differing_value_count = int(np.count_nonzero(difference))
        raise AttachmentError(
            "The 72 ARCO features were not reproduced bit-for-bit. "
            f"Differing values: {differing_value_count}. "
            f"Maximum absolute difference: "
            f"{maximum_absolute_difference}."
        )

    return {
        "status": "PASS",
        "comparison": "bit-for-bit float-array equality",
        "row_count": len(complete_sorted),
        "feature_count": len(arco_features),
        "compared_value_count": int(complete_values.size),
        "differing_value_count": differing_value_count,
        "maximum_absolute_difference": maximum_absolute_difference,
        "exact_equality": exact,
    }


def validate_attached_output(
    attached: pd.DataFrame,
    weights: pd.DataFrame,
    feature_names: Sequence[str],
    arco_features: Sequence[str],
    cds_features: Sequence[str],
) -> dict[str, Any]:
    expected_feature_order = [*arco_features, *cds_features]
    if list(feature_names) != expected_feature_order:
        raise AttachmentError(
            "Feature order does not preserve ARCO followed by CDS."
        )

    required_identity = {
        "zone_id",
        "benchmark_tract_index",
        "source_month",
        "period_month",
    }
    missing = sorted(
        (required_identity | set(feature_names)) - set(attached.columns)
    )
    if missing:
        raise AttachmentError(
            f"Attached output is missing columns: {missing}"
        )

    feature_values = attached.loc[
        :, list(feature_names)
    ].to_numpy(dtype=np.float64)
    period_values = attached["period_month"].dt.to_period("M")
    source_values = attached["source_month"].dt.to_period("M")

    validation = {
        "tract_count": int(attached["zone_id"].nunique()),
        "month_count": int(attached["period_month"].nunique()),
        "row_count": int(len(attached)),
        "feature_count": len(feature_names),
        "arco_feature_count": len(arco_features),
        "cds_supplement_feature_count": len(cds_features),
        "duplicate_zone_month_count": int(
            attached.duplicated(
                ["zone_id", "period_month"]
            ).sum()
        ),
        "null_count": int(attached.isna().sum().sum()),
        "feature_infinite_count": int(
            np.isinf(feature_values).sum()
        ),
        "weight_row_count": int(len(weights)),
        "prediction_period": {
            "first": attached["period_month"].min().strftime("%Y-%m"),
            "last": attached["period_month"].max().strftime("%Y-%m"),
        },
        "source_period": {
            "first": attached["source_month"].min().strftime("%Y-%m"),
            "last": attached["source_month"].max().strftime("%Y-%m"),
        },
        "representative_longitude_range": [
            float(weights["representative_longitude"].min()),
            float(weights["representative_longitude"].max()),
        ],
        "representative_latitude_range": [
            float(weights["representative_latitude"].min()),
            float(weights["representative_latitude"].max()),
        ],
        "interpolation_weight_sum_max_abs_error": float(
            np.abs(
                weights.loc[:, list(WEIGHT_COLUMNS)].sum(axis=1)
                - 1.0
            ).max()
        ),
    }

    expected_values = {
        "tract_count": EXPECTED_TRACTS,
        "month_count": EXPECTED_MONTHS,
        "row_count": EXPECTED_ATTACHED_ROWS,
        "feature_count": EXPECTED_FEATURES,
        "arco_feature_count": EXPECTED_ARCO_FEATURES,
        "cds_supplement_feature_count": EXPECTED_CDS_FEATURES,
        "duplicate_zone_month_count": 0,
        "null_count": 0,
        "feature_infinite_count": 0,
        "weight_row_count": EXPECTED_TRACTS,
    }
    for key, expected in expected_values.items():
        if validation[key] != expected:
            raise AttachmentError(
                f"Attached output validation {key!r} expected "
                f"{expected!r}, found {validation[key]!r}."
            )

    if validation["prediction_period"] != EXPECTED_PREDICTION_PERIOD:
        raise AttachmentError(
            f"Unexpected attached prediction period: "
            f"{validation['prediction_period']}"
        )
    if validation["source_period"] != EXPECTED_SOURCE_PERIOD:
        raise AttachmentError(
            f"Unexpected attached source period: "
            f"{validation['source_period']}"
        )
    if not bool((source_values + 1 == period_values).all()):
        raise AttachmentError(
            "Attached source_month is not exactly one month before "
            "period_month."
        )
    if (
        validation["interpolation_weight_sum_max_abs_error"]
        > WEIGHT_SUM_ATOL
    ):
        raise AttachmentError(
            "Frozen interpolation weight sums exceed tolerance."
        )

    expected_indices = list(range(EXPECTED_TRACTS))
    expected_zone_order = weights.sort_values(
        "benchmark_tract_index",
        kind="stable",
    )["zone_id"].tolist()
    for month, part in attached.groupby(
        "period_month",
        sort=True,
        observed=True,
    ):
        if (
            part["benchmark_tract_index"].tolist()
            != expected_indices
        ):
            raise AttachmentError(
                f"{month:%Y-%m} does not preserve benchmark tract order."
            )
        if part["zone_id"].tolist() != expected_zone_order:
            raise AttachmentError(
                f"{month:%Y-%m} does not preserve frozen zone order."
            )

    return validation


def build_output_schema(
    upstream_schema: Mapping[str, Any],
    feature_names: Sequence[str],
    source_geometry_crs: str,
    geometry_path: Path,
    geometry_hash: str,
    frozen_weights_path: Path,
    frozen_weights_hash: str,
    complete_build_audit_path: Path,
    complete_build_audit_hash: str,
    complete_schema_path: Path,
    complete_schema_hash: str,
    historical_arco_path: Path,
    historical_arco_hash: str,
) -> dict[str, Any]:
    upstream_entries = upstream_schema.get("forecast_features")
    if not isinstance(upstream_entries, list):
        raise AttachmentError(
            "Upstream schema forecast_features must be a list."
        )
    upstream_by_name = {
        entry["name"]: entry
        for entry in upstream_entries
        if isinstance(entry, Mapping)
        and isinstance(entry.get("name"), str)
    }
    missing = [
        name for name in feature_names if name not in upstream_by_name
    ]
    if missing:
        raise AttachmentError(
            f"Output schema cannot resolve upstream features: {missing}"
        )

    return {
        "schema_version": "1.0",
        "artifact_family": "era5_land_complete_tract_month",
        "primary_key": list(OUTPUT_PRIMARY_KEY),
        "row_contract": (
            "Exactly 484 frozen-cohort census tracts for each of "
            "53 forecast-safe prediction months."
        ),
        "cohort": {
            "name": "claudia_city_montreal_19_boroughs_484",
            "tract_count": EXPECTED_TRACTS,
            "identity_column": "zone_id",
            "ordering_column": "benchmark_tract_index",
            "frozen_geometry_path": str(geometry_path),
            "frozen_geometry_sha256": geometry_hash,
        },
        "upstream": {
            "complete_build_audit_path": str(
                complete_build_audit_path
            ),
            "complete_build_audit_sha256": (
                complete_build_audit_hash
            ),
            "complete_feature_schema_path": str(
                complete_schema_path
            ),
            "complete_feature_schema_sha256": complete_schema_hash,
            "historical_arco_tract_artifact_path": str(
                historical_arco_path
            ),
            "historical_arco_tract_artifact_sha256": (
                historical_arco_hash
            ),
        },
        "spatial_attachment": {
            "method": INTERPOLATION_METHOD,
            "source_geometry_crs": source_geometry_crs,
            "interpolation_crs": TARGET_CRS,
            "representative_point_policy": (
                "Shapely polygon representative_point computed in the "
                "native projected tract CRS, then transformed to EPSG:4326."
            ),
            "grid_method": "four-neighbour bilinear interpolation",
            "frozen_weight_table": str(frozen_weights_path),
            "frozen_weight_table_sha256": frozen_weights_hash,
            "frozen_weights_reused": True,
            "weights_recomputed_for_attachment": False,
            "candidate_weights_recomputed_for_drift_check": True,
        },
        "forecast_safety": upstream_schema.get("forecast_safety"),
        "identity_columns": {
            "zone_id": (
                "Canonical seven-digit 2021 CTUID plus two decimals."
            ),
            "benchmark_tract_index": (
                "Frozen contiguous model order 0 through 483."
            ),
            "source_month": (
                "Latest complete weather source month represented by "
                "lag-1 features."
            ),
            "period_month": (
                "Prediction month, exactly one calendar month after "
                "source_month."
            ),
            "representative_longitude": (
                "Longitude of the frozen tract representative point."
            ),
            "representative_latitude": (
                "Latitude of the frozen tract representative point."
            ),
        },
        "feature_count": len(feature_names),
        "arco_feature_count": EXPECTED_ARCO_FEATURES,
        "cds_supplement_feature_count": EXPECTED_CDS_FEATURES,
        "features": [
            {
                **dict(upstream_by_name[name]),
                "spatial_transformation": (
                    "bilinear interpolation at the frozen tract "
                    "representative point"
                ),
            }
            for name in feature_names
        ],
    }


def output_record(path: Path, rows: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if rows is not None:
        record["rows"] = rows
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Attach the complete 100-feature forecast-safe ERA5-Land "
            "grid to the frozen 484-tract cohort."
        )
    )
    parser.add_argument(
        "--forecast-grid",
        type=Path,
        default=DEFAULT_COMPLETE_FORECAST_GRID,
    )
    parser.add_argument(
        "--complete-build-audit",
        type=Path,
        default=DEFAULT_COMPLETE_BUILD_AUDIT,
    )
    parser.add_argument(
        "--complete-feature-schema",
        type=Path,
        default=DEFAULT_COMPLETE_FEATURE_SCHEMA,
    )
    parser.add_argument(
        "--tract-geometries",
        type=Path,
        default=DEFAULT_TRACT_GEOMETRIES,
    )
    parser.add_argument(
        "--frozen-weights",
        type=Path,
        default=DEFAULT_FROZEN_WEIGHTS,
    )
    parser.add_argument(
        "--historical-arco-attached",
        type=Path,
        default=DEFAULT_HISTORICAL_ARCO_ATTACHED,
    )
    parser.add_argument(
        "--historical-attachment-audit",
        type=Path,
        default=DEFAULT_HISTORICAL_ATTACHMENT_AUDIT,
    )
    parser.add_argument(
        "--output-attached",
        type=Path,
        default=DEFAULT_OUTPUT_ATTACHED,
    )
    parser.add_argument(
        "--output-audit",
        type=Path,
        default=DEFAULT_OUTPUT_AUDIT,
    )
    parser.add_argument(
        "--output-schema",
        type=Path,
        default=DEFAULT_OUTPUT_SCHEMA,
    )
    return parser


def resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def main() -> int:
    args = build_parser().parse_args()

    forecast_grid_path = resolved(args.forecast_grid)
    complete_build_audit_path = resolved(
        args.complete_build_audit
    )
    complete_feature_schema_path = resolved(
        args.complete_feature_schema
    )
    tract_geometries_path = resolved(args.tract_geometries)
    frozen_weights_path = resolved(args.frozen_weights)
    historical_arco_path = resolved(
        args.historical_arco_attached
    )
    historical_attachment_audit_path = resolved(
        args.historical_attachment_audit
    )
    output_attached_path = resolved(args.output_attached)
    output_audit_path = resolved(args.output_audit)
    output_schema_path = resolved(args.output_schema)

    print("Validating complete ERA5 build contracts")
    (
        complete_build_audit,
        upstream_schema,
        feature_names,
        arco_features,
        cds_features,
    ) = validate_complete_upstream(
        forecast_grid_path,
        complete_build_audit_path,
        complete_feature_schema_path,
    )

    print(f"Reading complete forecast-safe grid: {forecast_grid_path}")
    grid = load_complete_grid(
        forecast_grid_path,
        feature_names,
    )
    latitudes = np.sort(
        grid["latitude"].unique().astype(np.float64)
    )
    longitudes = np.sort(
        grid["longitude"].unique().astype(np.float64)
    )

    print(f"Reading frozen tract geometries: {tract_geometries_path}")
    tracts, identities, source_geometry_crs = load_tract_points(
        tract_geometries_path
    )

    print(f"Validating frozen interpolation weights: {frozen_weights_path}")
    frozen_weights = load_and_validate_frozen_weights(
        frozen_weights_path,
        latitudes,
        longitudes,
    )

    print("Recomputing candidate weights for geometric drift detection")
    candidate_weights = build_candidate_weights(
        identities,
        latitudes,
        longitudes,
    )
    weight_regression = compare_candidate_and_frozen_weights(
        candidate_weights,
        frozen_weights,
    )

    print("Interpolating 100 complete ERA5 features")
    attached = interpolate_all_months(
        grid,
        frozen_weights,
        feature_names,
        latitudes,
        longitudes,
    )
    validation = validate_attached_output(
        attached,
        frozen_weights,
        feature_names,
        arco_features,
        cds_features,
    )

    print(
        "Validating historical 72-feature ARCO tract artifact: "
        f"{historical_arco_path}"
    )
    (
        historical_arco,
        historical_attachment_audit,
        historical_arco_hash,
    ) = validate_historical_arco_artifact(
        historical_arco_path,
        historical_attachment_audit_path,
        arco_features,
    )

    print("Checking bit-for-bit reproduction of all 72 ARCO features")
    arco_regression = regression_check_arco(
        attached,
        historical_arco,
        arco_features,
    )

    geometry_hash = sha256_file(tract_geometries_path)
    frozen_weights_hash = sha256_file(frozen_weights_path)
    complete_build_audit_hash = sha256_file(
        complete_build_audit_path
    )
    complete_schema_hash = sha256_file(
        complete_feature_schema_path
    )
    historical_attachment_audit_hash = sha256_file(
        historical_attachment_audit_path
    )

    output_schema = build_output_schema(
        upstream_schema=upstream_schema,
        feature_names=feature_names,
        source_geometry_crs=source_geometry_crs,
        geometry_path=tract_geometries_path,
        geometry_hash=geometry_hash,
        frozen_weights_path=frozen_weights_path,
        frozen_weights_hash=frozen_weights_hash,
        complete_build_audit_path=complete_build_audit_path,
        complete_build_audit_hash=complete_build_audit_hash,
        complete_schema_path=complete_feature_schema_path,
        complete_schema_hash=complete_schema_hash,
        historical_arco_path=historical_arco_path,
        historical_arco_hash=historical_arco_hash,
    )

    schema_feature_names = [
        entry["name"] for entry in output_schema["features"]
    ]
    if schema_feature_names != feature_names:
        raise AttachmentError(
            "Output schema feature order differs from the attached table."
        )

    print(f"Writing tract feature schema: {output_schema_path}")
    write_json_atomic(output_schema_path, output_schema)
    print(f"Writing complete tract-month features: {output_attached_path}")
    write_parquet_atomic(attached, output_attached_path)

    audit = {
        "report_schema_version": "1.0",
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "processor": {
            "file": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "geopandas_version": gpd.__version__,
        },
        "inputs": {
            "complete_forecast_safe_grid": {
                "path": str(forecast_grid_path),
                "sha256": sha256_file(forecast_grid_path),
                "bytes": forecast_grid_path.stat().st_size,
                "rows": len(grid),
                "features": len(feature_names),
            },
            "complete_build_audit": {
                "path": str(complete_build_audit_path),
                "sha256": complete_build_audit_hash,
                "status": complete_build_audit.get("status"),
            },
            "complete_feature_schema": {
                "path": str(complete_feature_schema_path),
                "sha256": complete_schema_hash,
            },
            "frozen_tract_geometries": {
                "path": str(tract_geometries_path),
                "sha256": geometry_hash,
                "rows": len(tracts),
                "crs": source_geometry_crs,
            },
            "frozen_interpolation_weights": {
                "path": str(frozen_weights_path),
                "sha256": frozen_weights_hash,
                "rows": len(frozen_weights),
            },
            "historical_arco_tract_features": {
                "path": str(historical_arco_path),
                "sha256": historical_arco_hash,
                "rows": len(historical_arco),
                "features": len(arco_features),
            },
            "historical_attachment_audit": {
                "path": str(historical_attachment_audit_path),
                "sha256": historical_attachment_audit_hash,
                "status": historical_attachment_audit.get("status"),
            },
        },
        "spatial_attachment": {
            "method": INTERPOLATION_METHOD,
            "representative_point_crs": TARGET_CRS,
            "grid_latitude_count": len(latitudes),
            "grid_longitude_count": len(longitudes),
            "grid_latitude_range": [
                float(latitudes.min()),
                float(latitudes.max()),
            ],
            "grid_longitude_range": [
                float(longitudes.min()),
                float(longitudes.max()),
            ],
            "frozen_weights_reused": True,
            "frozen_weights_overwritten": False,
            "candidate_weights_used_for_attachment": False,
        },
        "regression_checks": {
            "candidate_weights_against_frozen": weight_regression,
            "historical_arco_features": arco_regression,
        },
        "validation": validation,
        "outputs": {
            "complete_tract_month_features": output_record(
                output_attached_path,
                rows=len(attached),
            ),
            "complete_tract_feature_schema": output_record(
                output_schema_path
            ),
        },
    }
    write_json_atomic(output_audit_path, audit)

    print("Status: PASS")
    print(f"Complete tract-month features: {output_attached_path}")
    print(f"Complete attachment audit: {output_audit_path}")
    print(f"Complete tract feature schema: {output_schema_path}")
    print(
        "Frozen interpolation weights reused without modification: "
        f"{frozen_weights_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
