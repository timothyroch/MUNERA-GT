#!/usr/bin/env python3
"""Attach forecast-safe ERA5-Land grid features to the frozen 484-tract cohort.

Spatial method
--------------
One deterministic representative point is computed inside each tract polygon in
the geometry's native projected CRS, transformed to EPSG:4326, and assigned the
bilinear interpolation of the four surrounding ERA5-Land grid cells.

Inputs
------
* processed/era5_land_forecast_safe_monthly_grid.parquet
* output/era5_land_preparation_audit.json
* output/era5_land_feature_schema.json
* data/ville_ai_unified_484_v0_ugnnv2/geography/
  claudia_city_montreal_484_geometries.parquet

Outputs
-------
* processed/era5_land_forecast_safe_tract_month.parquet
* processed/era5_land_tract_interpolation_weights.parquet
* output/era5_land_tract_attachment_audit.json
* output/era5_land_tract_feature_schema.json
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
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd


SCRIPT_VERSION = "1.0.0"
SCRIPT_NAME = "04_attach_era5_land_to_tracts.py"
EXPECTED_TRACTS = 484
EXPECTED_MONTHS = 53
EXPECTED_FEATURES = 72
EXPECTED_ROWS = EXPECTED_TRACTS * EXPECTED_MONTHS
TARGET_CRS = "EPSG:4326"
INTERPOLATION_METHOD = "bilinear_at_polygon_representative_point"

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2]
DEFAULT_FORECAST_GRID = (
    BASE_DIR / "processed" / "era5_land_forecast_safe_monthly_grid.parquet"
)
DEFAULT_PREPARATION_AUDIT = BASE_DIR / "output" / "era5_land_preparation_audit.json"
DEFAULT_FEATURE_SCHEMA = BASE_DIR / "output" / "era5_land_feature_schema.json"
DEFAULT_TRACT_GEOMETRIES = (
    REPO_ROOT
    / "data"
    / "ville_ai_unified_484_v0_ugnnv2"
    / "geography"
    / "claudia_city_montreal_484_geometries.parquet"
)
DEFAULT_PROCESSED_DIR = BASE_DIR / "processed"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"

IDENTITY_COLUMNS = ("zone_id", "CTUID", "CTNAME", "DGUID", "benchmark_tract_index")


class AttachmentError(RuntimeError):
    """Raised when an input or output violates the spatial attachment contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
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
    frame.to_parquet(
        temporary,
        index=False,
        engine="pyarrow",
        compression="zstd",
    )
    temporary.replace(path)


def read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AttachmentError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise AttachmentError(f"{label} root must be an object: {path}")
    return payload


def canonical_zone_id(value: Any) -> str:
    text = str(value).strip()
    if re.fullmatch(r"\d{7}\.\d{2}", text):
        return text
    if text.startswith("2021S0507"):
        suffix = text[len("2021S0507") :]
        if re.fullmatch(r"\d{7}\.\d{2}", suffix):
            return suffix
    raise AttachmentError(f"Invalid census-tract identifier: {value!r}")


def validate_upstream_contracts(
    forecast_grid_path: Path,
    preparation_audit_path: Path,
    feature_schema_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    preparation_audit = read_json(preparation_audit_path, "Preparation audit")
    if preparation_audit.get("status") != "PASS":
        raise AttachmentError(
            f"Preparation audit status must be PASS; found {preparation_audit.get('status')!r}."
        )

    validation = preparation_audit.get("validation", {})
    expected_validation = {
        "forecast_row_count": 7950,
        "forecast_month_count": EXPECTED_MONTHS,
        "forecast_feature_count": EXPECTED_FEATURES,
        "forecast_null_count": 0,
        "forecast_infinite_count": 0,
        "forecast_duplicate_key_count": 0,
    }
    for key, expected in expected_validation.items():
        if validation.get(key) != expected:
            raise AttachmentError(
                f"Preparation audit {key!r} expected {expected!r}, "
                f"found {validation.get(key)!r}."
            )
    if validation.get("forecast_period") != {"first": "2022-01", "last": "2026-05"}:
        raise AttachmentError("Preparation audit has an unexpected forecast period.")

    recorded_grid = preparation_audit.get("outputs", {}).get(
        "forecast_safe_monthly_grid", {}
    )
    expected_hash = recorded_grid.get("sha256")
    actual_hash = sha256_file(forecast_grid_path)
    if expected_hash != actual_hash:
        raise AttachmentError(
            "Forecast-safe grid hash differs from era5_land_preparation_audit.json."
        )

    feature_schema = read_json(feature_schema_path, "ERA5-Land feature schema")
    forecast_features = feature_schema.get("forecast_features")
    if not isinstance(forecast_features, list):
        raise AttachmentError("Feature schema forecast_features must be a list.")
    feature_names = [entry.get("name") for entry in forecast_features]
    if len(feature_names) != EXPECTED_FEATURES or any(
        not isinstance(name, str) or not name for name in feature_names
    ):
        raise AttachmentError(
            f"Expected {EXPECTED_FEATURES} valid forecast feature names in the schema."
        )
    if len(set(feature_names)) != EXPECTED_FEATURES:
        raise AttachmentError("Feature schema contains duplicate forecast feature names.")
    if feature_schema.get("forecast_safety", {}).get("same_month_weather_included") is not False:
        raise AttachmentError("Feature schema does not guarantee exclusion of same-month weather.")

    return preparation_audit, feature_schema, feature_names


def load_grid(path: Path, feature_names: list[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Forecast-safe ERA5-Land grid not found: {path}")
    grid = pd.read_parquet(path)
    required = {"source_month", "period_month", "latitude", "longitude", *feature_names}
    missing = sorted(required - set(grid.columns))
    if missing:
        raise AttachmentError(f"Forecast-safe grid is missing columns: {missing}")
    unexpected_features = sorted(
        column
        for column in grid.columns
        if column.startswith("era5_") and column not in feature_names
    )
    if unexpected_features:
        raise AttachmentError(
            f"Forecast-safe grid contains undocumented ERA5 features: {unexpected_features}"
        )

    grid = grid[["source_month", "period_month", "latitude", "longitude", *feature_names]].copy()
    grid["source_month"] = pd.to_datetime(grid["source_month"], errors="raise")
    grid["period_month"] = pd.to_datetime(grid["period_month"], errors="raise")
    grid["latitude"] = pd.to_numeric(grid["latitude"], errors="raise").astype(float)
    grid["longitude"] = pd.to_numeric(grid["longitude"], errors="raise").astype(float)
    grid[feature_names] = grid[feature_names].apply(pd.to_numeric, errors="raise")

    if len(grid) != 7950:
        raise AttachmentError(f"Expected 7,950 grid rows; observed {len(grid)}.")
    if grid.duplicated(["period_month", "latitude", "longitude"]).any():
        raise AttachmentError("Forecast-safe grid has duplicate month/grid-cell keys.")
    if grid[feature_names].isna().any().any():
        raise AttachmentError("Forecast-safe grid contains missing feature values.")
    if np.isinf(grid[feature_names].to_numpy(dtype=float)).any():
        raise AttachmentError("Forecast-safe grid contains infinite feature values.")

    source_period = grid["source_month"].dt.to_period("M")
    prediction_period = grid["period_month"].dt.to_period("M")
    if not (source_period + 1 == prediction_period).all():
        raise AttachmentError("Grid source_month is not exactly one month before period_month.")
    return grid.sort_values(
        ["period_month", "latitude", "longitude"], kind="stable"
    ).reset_index(drop=True)


def load_tract_points(path: Path) -> tuple[gpd.GeoDataFrame, pd.DataFrame, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Frozen 484-tract geometry file not found: {path}")
    tracts = gpd.read_parquet(path)
    if tracts.crs is None:
        raise AttachmentError("Frozen tract geometries have no CRS.")
    source_crs = str(tracts.crs)

    required = {"zone_id", "benchmark_tract_index", "geometry"}
    missing = sorted(required - set(tracts.columns))
    if missing:
        raise AttachmentError(f"Frozen tract geometry is missing columns: {missing}")
    tracts = tracts.copy()
    tracts["zone_id"] = tracts["zone_id"].map(canonical_zone_id)
    tracts["benchmark_tract_index"] = pd.to_numeric(
        tracts["benchmark_tract_index"], errors="raise"
    ).astype(int)
    tracts = tracts.sort_values("benchmark_tract_index", kind="stable").reset_index(drop=True)

    if len(tracts) != EXPECTED_TRACTS or tracts["zone_id"].nunique() != EXPECTED_TRACTS:
        raise AttachmentError(
            f"Expected {EXPECTED_TRACTS} unique frozen tracts; observed {len(tracts)} rows "
            f"and {tracts['zone_id'].nunique()} unique IDs."
        )
    if tracts["benchmark_tract_index"].tolist() != list(range(EXPECTED_TRACTS)):
        raise AttachmentError("benchmark_tract_index must be contiguous 0..483.")
    if tracts.geometry.isna().any() or tracts.geometry.is_empty.any():
        raise AttachmentError("Frozen tract geometries contain missing or empty shapes.")
    if (~tracts.geometry.is_valid).any():
        bad = tracts.loc[~tracts.geometry.is_valid, "zone_id"].tolist()
        raise AttachmentError(f"Frozen tract geometries contain invalid shapes: {bad[:20]}")

    projected_points = tracts.geometry.representative_point()
    point_geometries = gpd.GeoDataFrame(
        tracts[[column for column in IDENTITY_COLUMNS if column in tracts.columns]].copy(),
        geometry=projected_points,
        crs=tracts.crs,
    ).to_crs(TARGET_CRS)

    identity = point_geometries.drop(columns="geometry").copy()
    identity["representative_longitude"] = point_geometries.geometry.x.to_numpy()
    identity["representative_latitude"] = point_geometries.geometry.y.to_numpy()
    identity["representative_point_method"] = "polygon_representative_point"

    return tracts, identity, source_crs


def bracket_indices(grid_values: np.ndarray, points: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if grid_values.ndim != 1 or len(grid_values) < 2:
        raise AttachmentError(f"{label} grid must have at least two coordinates.")
    if not np.all(np.diff(grid_values) > 0):
        raise AttachmentError(f"{label} grid must be strictly increasing.")
    tolerance = 1.0e-10
    outside = (points < grid_values[0] - tolerance) | (points > grid_values[-1] + tolerance)
    if outside.any():
        examples = points[outside][:10].tolist()
        raise AttachmentError(
            f"{int(outside.sum())} tract representative points fall outside the {label} "
            f"grid [{grid_values[0]}, {grid_values[-1]}]. Examples: {examples}"
        )

    clipped = np.clip(points, grid_values[0], grid_values[-1])
    upper = np.searchsorted(grid_values, clipped, side="right")
    upper = np.clip(upper, 1, len(grid_values) - 1)
    lower = upper - 1
    denominator = grid_values[upper] - grid_values[lower]
    fraction = (clipped - grid_values[lower]) / denominator
    return lower.astype(int), upper.astype(int), fraction.astype(float)


def build_interpolation_weights(
    identities: pd.DataFrame,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> pd.DataFrame:
    lat0_index, lat1_index, lat_fraction = bracket_indices(
        latitudes,
        identities["representative_latitude"].to_numpy(dtype=float),
        "latitude",
    )
    lon0_index, lon1_index, lon_fraction = bracket_indices(
        longitudes,
        identities["representative_longitude"].to_numpy(dtype=float),
        "longitude",
    )

    weights = identities.copy()
    weights["interpolation_method"] = INTERPOLATION_METHOD
    weights["latitude_lower"] = latitudes[lat0_index]
    weights["latitude_upper"] = latitudes[lat1_index]
    weights["longitude_lower"] = longitudes[lon0_index]
    weights["longitude_upper"] = longitudes[lon1_index]
    weights["latitude_fraction"] = lat_fraction
    weights["longitude_fraction"] = lon_fraction
    weights["weight_lower_lat_lower_lon"] = (1.0 - lat_fraction) * (1.0 - lon_fraction)
    weights["weight_lower_lat_upper_lon"] = (1.0 - lat_fraction) * lon_fraction
    weights["weight_upper_lat_lower_lon"] = lat_fraction * (1.0 - lon_fraction)
    weights["weight_upper_lat_upper_lon"] = lat_fraction * lon_fraction
    weights["latitude_lower_index"] = lat0_index
    weights["latitude_upper_index"] = lat1_index
    weights["longitude_lower_index"] = lon0_index
    weights["longitude_upper_index"] = lon1_index

    weight_columns = [
        "weight_lower_lat_lower_lon",
        "weight_lower_lat_upper_lon",
        "weight_upper_lat_lower_lon",
        "weight_upper_lat_upper_lon",
    ]
    sums = weights[weight_columns].sum(axis=1)
    if not np.allclose(sums.to_numpy(), 1.0, atol=1.0e-12, rtol=0.0):
        raise AttachmentError("Bilinear interpolation weights do not sum to one.")
    if (weights[weight_columns] < -1.0e-12).any().any():
        raise AttachmentError("Bilinear interpolation produced a negative weight.")
    return weights


def matrix_for_feature(
    month_grid: pd.DataFrame,
    feature: str,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> np.ndarray:
    indexed = month_grid.set_index(["latitude", "longitude"])[feature]
    expected_index = pd.MultiIndex.from_product(
        [latitudes, longitudes], names=["latitude", "longitude"]
    )
    aligned = indexed.reindex(expected_index)
    if aligned.isna().any():
        raise AttachmentError(
            f"Feature {feature} does not contain a complete regular grid for one month."
        )
    return aligned.to_numpy(dtype=float).reshape(len(latitudes), len(longitudes))


def interpolate_all_months(
    grid: pd.DataFrame,
    weights: pd.DataFrame,
    feature_names: list[str],
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> pd.DataFrame:
    identity_columns = [column for column in IDENTITY_COLUMNS if column in weights.columns]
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
    w00 = weights["weight_lower_lat_lower_lon"].to_numpy(dtype=float)
    w01 = weights["weight_lower_lat_upper_lon"].to_numpy(dtype=float)
    w10 = weights["weight_upper_lat_lower_lon"].to_numpy(dtype=float)
    w11 = weights["weight_upper_lat_upper_lon"].to_numpy(dtype=float)

    frames: list[pd.DataFrame] = []
    grouped = list(grid.groupby("period_month", sort=True, observed=True))
    if len(grouped) != EXPECTED_MONTHS:
        raise AttachmentError(
            f"Expected {EXPECTED_MONTHS} forecast months; observed {len(grouped)}."
        )

    for index, (period_month, month_grid) in enumerate(grouped, start=1):
        print(f"[{index}/{EXPECTED_MONTHS}] Interpolating {period_month:%Y-%m}")
        source_months = month_grid["source_month"].drop_duplicates()
        if len(source_months) != 1:
            raise AttachmentError(f"Prediction month {period_month:%Y-%m} has multiple source months.")

        output = weights[static_columns].copy()
        output.insert(len(identity_columns), "source_month", source_months.iloc[0])
        output.insert(len(identity_columns) + 1, "period_month", period_month)

        for feature in feature_names:
            matrix = matrix_for_feature(month_grid, feature, latitudes, longitudes)
            values = (
                w00 * matrix[lat0, lon0]
                + w01 * matrix[lat0, lon1]
                + w10 * matrix[lat1, lon0]
                + w11 * matrix[lat1, lon1]
            )
            output[feature] = values.astype(np.float32)
        frames.append(output)

    attached = pd.concat(frames, ignore_index=True)
    attached = attached.sort_values(
        ["period_month", "benchmark_tract_index"], kind="stable"
    ).reset_index(drop=True)
    return attached


def validate_attached_output(
    attached: pd.DataFrame,
    weights: pd.DataFrame,
    feature_names: list[str],
) -> dict[str, Any]:
    numeric_features = attached[feature_names].to_numpy(dtype=float)
    period_values = attached["period_month"].dt.to_period("M")
    source_values = attached["source_month"].dt.to_period("M")

    summary = {
        "tract_count": int(attached["zone_id"].nunique()),
        "month_count": int(attached["period_month"].nunique()),
        "row_count": int(len(attached)),
        "feature_count": len(feature_names),
        "duplicate_zone_month_count": int(
            attached.duplicated(["zone_id", "period_month"]).sum()
        ),
        "null_count": int(attached.isna().sum().sum()),
        "feature_infinite_count": int(np.isinf(numeric_features).sum()),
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
                weights[
                    [
                        "weight_lower_lat_lower_lon",
                        "weight_lower_lat_upper_lon",
                        "weight_upper_lat_lower_lon",
                        "weight_upper_lat_upper_lon",
                    ]
                ].sum(axis=1)
                - 1.0
            ).max()
        ),
    }

    if summary["tract_count"] != EXPECTED_TRACTS:
        raise AttachmentError(f"Expected {EXPECTED_TRACTS} tracts: {summary}")
    if summary["month_count"] != EXPECTED_MONTHS:
        raise AttachmentError(f"Expected {EXPECTED_MONTHS} months: {summary}")
    if summary["row_count"] != EXPECTED_ROWS:
        raise AttachmentError(f"Expected {EXPECTED_ROWS} rows: {summary}")
    if summary["feature_count"] != EXPECTED_FEATURES:
        raise AttachmentError(f"Expected {EXPECTED_FEATURES} features: {summary}")
    if summary["duplicate_zone_month_count"] != 0:
        raise AttachmentError(f"Duplicate tract-month keys: {summary}")
    if summary["null_count"] != 0 or summary["feature_infinite_count"] != 0:
        raise AttachmentError(f"Non-finite attached output: {summary}")
    if summary["weight_row_count"] != EXPECTED_TRACTS:
        raise AttachmentError(f"Unexpected interpolation-weight rows: {summary}")
    if summary["prediction_period"] != {"first": "2022-01", "last": "2026-05"}:
        raise AttachmentError(f"Unexpected prediction period: {summary}")
    if not (source_values + 1 == period_values).all():
        raise AttachmentError("Attached source_month is not exactly one month before period_month.")

    expected_indices = list(range(EXPECTED_TRACTS))
    for month, part in attached.groupby("period_month", sort=True, observed=True):
        if part["benchmark_tract_index"].tolist() != expected_indices:
            raise AttachmentError(
                f"Prediction month {month:%Y-%m} does not preserve frozen tract order."
            )
    return summary


def build_output_schema(
    upstream_schema: dict[str, Any],
    feature_names: list[str],
    source_geometry_crs: str,
) -> dict[str, Any]:
    upstream_by_name = {
        entry["name"]: entry
        for entry in upstream_schema.get("forecast_features", [])
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }
    return {
        "schema_version": "1.0",
        "primary_key": ["zone_id", "period_month"],
        "row_contract": "Exactly 484 frozen-cohort tracts for each of 53 prediction months.",
        "cohort": {
            "name": "claudia_city_montreal_19_boroughs_484",
            "tract_count": EXPECTED_TRACTS,
            "identity_column": "zone_id",
            "ordering_column": "benchmark_tract_index",
        },
        "spatial_attachment": {
            "method": INTERPOLATION_METHOD,
            "source_geometry_crs": source_geometry_crs,
            "interpolation_crs": TARGET_CRS,
            "representative_point_policy": (
                "Shapely polygon representative_point computed in the native projected "
                "tract CRS; guaranteed to be covered by its source tract."
            ),
            "grid_method": "four-neighbour bilinear interpolation",
            "weight_table": "processed/era5_land_tract_interpolation_weights.parquet",
        },
        "forecast_safety": upstream_schema.get("forecast_safety"),
        "identity_columns": {
            "zone_id": "Canonical seven-digit 2021 CTUID plus two decimals.",
            "benchmark_tract_index": "Frozen contiguous model order 0..483.",
            "source_month": "Latest weather source month represented by lag-1 features.",
            "period_month": "Prediction month; exactly one month after source_month.",
        },
        "feature_count": len(feature_names),
        "features": [
            {
                **upstream_by_name[name],
                "spatial_transformation": "bilinear interpolation at tract representative point",
            }
            for name in feature_names
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bilinearly attach forecast-safe ERA5-Land features to 484 tracts."
    )
    parser.add_argument("--forecast-grid", type=Path, default=DEFAULT_FORECAST_GRID)
    parser.add_argument("--preparation-audit", type=Path, default=DEFAULT_PREPARATION_AUDIT)
    parser.add_argument("--feature-schema", type=Path, default=DEFAULT_FEATURE_SCHEMA)
    parser.add_argument("--tract-geometries", type=Path, default=DEFAULT_TRACT_GEOMETRIES)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    forecast_grid_path = args.forecast_grid.expanduser().resolve()
    preparation_audit_path = args.preparation_audit.expanduser().resolve()
    feature_schema_path = args.feature_schema.expanduser().resolve()
    tract_geometries_path = args.tract_geometries.expanduser().resolve()
    processed_dir = args.processed_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    print("Validating ERA5-Land preparation contracts...")
    preparation_audit, upstream_schema, feature_names = validate_upstream_contracts(
        forecast_grid_path,
        preparation_audit_path,
        feature_schema_path,
    )
    grid = load_grid(forecast_grid_path, feature_names)
    tracts, identities, source_geometry_crs = load_tract_points(tract_geometries_path)

    latitudes = np.sort(grid["latitude"].unique().astype(float))
    longitudes = np.sort(grid["longitude"].unique().astype(float))
    if len(latitudes) != 10 or len(longitudes) != 15:
        raise AttachmentError(
            f"Expected a 10 x 15 ERA5 grid; found {len(latitudes)} x {len(longitudes)}."
        )
    weights = build_interpolation_weights(identities, latitudes, longitudes)
    attached = interpolate_all_months(
        grid,
        weights,
        feature_names,
        latitudes,
        longitudes,
    )
    validation = validate_attached_output(attached, weights, feature_names)

    attached_path = processed_dir / "era5_land_forecast_safe_tract_month.parquet"
    weights_path = processed_dir / "era5_land_tract_interpolation_weights.parquet"
    audit_path = output_dir / "era5_land_tract_attachment_audit.json"
    schema_path = output_dir / "era5_land_tract_feature_schema.json"

    output_schema = build_output_schema(
        upstream_schema,
        feature_names,
        source_geometry_crs,
    )
    write_json_atomic(schema_path, output_schema)
    write_parquet_atomic(weights, weights_path)
    write_parquet_atomic(attached, attached_path)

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
            "forecast_safe_grid": {
                "path": str(forecast_grid_path),
                "sha256": sha256_file(forecast_grid_path),
                "rows": len(grid),
            },
            "preparation_audit": {
                "path": str(preparation_audit_path),
                "sha256": sha256_file(preparation_audit_path),
                "status": preparation_audit.get("status"),
            },
            "upstream_feature_schema": {
                "path": str(feature_schema_path),
                "sha256": sha256_file(feature_schema_path),
            },
            "frozen_tract_geometries": {
                "path": str(tract_geometries_path),
                "sha256": sha256_file(tract_geometries_path),
                "rows": len(tracts),
                "crs": source_geometry_crs,
            },
        },
        "spatial_attachment": {
            "method": INTERPOLATION_METHOD,
            "representative_point_crs": TARGET_CRS,
            "grid_latitude_count": len(latitudes),
            "grid_longitude_count": len(longitudes),
            "grid_latitude_range": [float(latitudes.min()), float(latitudes.max())],
            "grid_longitude_range": [float(longitudes.min()), float(longitudes.max())],
        },
        "validation": validation,
        "outputs": {
            "tract_month_features": {
                "path": str(attached_path),
                "bytes": attached_path.stat().st_size,
                "sha256": sha256_file(attached_path),
                "rows": len(attached),
            },
            "interpolation_weights": {
                "path": str(weights_path),
                "bytes": weights_path.stat().st_size,
                "sha256": sha256_file(weights_path),
                "rows": len(weights),
            },
            "tract_feature_schema": {
                "path": str(schema_path),
                "bytes": schema_path.stat().st_size,
                "sha256": sha256_file(schema_path),
            },
        },
    }
    write_json_atomic(audit_path, audit)

    print("Status: PASS")
    print(f"Tract-month features: {attached_path}")
    print(f"Interpolation weights: {weights_path}")
    print(f"Attachment audit: {audit_path}")
    print(f"Tract feature schema: {schema_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
