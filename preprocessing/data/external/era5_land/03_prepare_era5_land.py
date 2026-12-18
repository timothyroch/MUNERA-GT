#!/usr/bin/env python3
"""Prepare forecast-safe monthly ERA5-Land features for VILLE_AI.

Inputs
------
* raw/arco/year=YYYY/month=MM/era5_land_arco_YYYY_MM.nc
* output/era5_land_arco_inspection.json (must have status PASS)

Outputs
-------
* processed/era5_land_monthly_grid.parquet
* processed/era5_land_forecast_safe_monthly_grid.parquet
* output/era5_land_preparation_audit.json
* output/era5_land_feature_schema.json

The forecast-safe table assigns weather observed in source month t to prediction
month t+1. It also includes trailing three-source-month features. With the
default October 2021--April 2026 source window, the complete forecast-safe
window is January 2022--May 2026.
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
from typing import Any, Callable

import numpy as np
import pandas as pd
import xarray as xr


SCRIPT_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_ROOT = BASE_DIR / "raw" / "arco"
DEFAULT_INSPECTION_REPORT = BASE_DIR / "output" / "era5_land_arco_inspection.json"
DEFAULT_PROCESSED_DIR = BASE_DIR / "processed"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
MONTH_PATTERN = re.compile(r"era5_land_arco_(\d{4})_(\d{2})\.nc$")

SOURCE_VARIABLES = (
    "2m_temperature",
    "2m_dewpoint_temperature",
    "soil_temperature_level_1",
    "soil_temperature_level_2",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "snow_cover",
    "snow_depth",
    "total_precipitation",
)

# Reducer used across the three source months preceding each prediction month.
# Counts and totals add; extremes retain their extreme; states are averaged.
ROLL3_REDUCERS: dict[str, str] = {
    "t2m_c_mean": "mean",
    "t2m_c_min": "min",
    "t2m_c_max": "max",
    "t2m_c_std": "mean",
    "d2m_c_mean": "mean",
    "d2m_c_min": "min",
    "d2m_c_max": "max",
    "dewpoint_depression_c_mean": "mean",
    "freezing_hours": "sum",
    "freeze_thaw_days": "sum",
    "soil_temp_l1_c_mean": "mean",
    "soil_temp_l1_c_min": "min",
    "soil_temp_l1_c_max": "max",
    "soil_temp_l2_c_mean": "mean",
    "soil_temp_l2_c_min": "min",
    "soil_temp_l2_c_max": "max",
    "soil_water_l1_mean": "mean",
    "soil_water_l1_min": "min",
    "soil_water_l1_max": "max",
    "soil_water_l1_end": "mean",
    "soil_water_l2_mean": "mean",
    "soil_water_l2_end": "mean",
    "soil_water_l3_mean": "mean",
    "soil_water_l3_end": "mean",
    "snow_cover_pct_mean": "mean",
    "snow_cover_pct_max": "max",
    "snow_cover_days_ge50": "sum",
    "snow_depth_cm_mean": "mean",
    "snow_depth_cm_max": "max",
    "snow_depth_cm_end": "mean",
    "precip_mm_total": "sum",
    "precip_mm_max_1h": "max",
    "precip_mm_max_24h": "max",
    "precip_wet_hours_ge0_1mm": "sum",
    "precip_heavy_hours_ge5mm": "sum",
    "precip_days_ge1mm": "sum",
}

FEATURE_METADATA: dict[str, dict[str, str]] = {
    "t2m_c_mean": {"unit": "degC", "description": "Monthly mean 2 m air temperature"},
    "t2m_c_min": {"unit": "degC", "description": "Monthly minimum 2 m air temperature"},
    "t2m_c_max": {"unit": "degC", "description": "Monthly maximum 2 m air temperature"},
    "t2m_c_std": {"unit": "degC", "description": "Hourly standard deviation of 2 m air temperature"},
    "d2m_c_mean": {"unit": "degC", "description": "Monthly mean 2 m dewpoint temperature"},
    "d2m_c_min": {"unit": "degC", "description": "Monthly minimum 2 m dewpoint temperature"},
    "d2m_c_max": {"unit": "degC", "description": "Monthly maximum 2 m dewpoint temperature"},
    "dewpoint_depression_c_mean": {"unit": "degC", "description": "Mean air-temperature minus dewpoint difference"},
    "freezing_hours": {"unit": "hour", "description": "Hours with 2 m air temperature below 0 degC"},
    "freeze_thaw_days": {"unit": "day", "description": "Days whose minimum is below 0 degC and maximum is above 0 degC"},
    "soil_temp_l1_c_mean": {"unit": "degC", "description": "Monthly mean soil temperature, level 1"},
    "soil_temp_l1_c_min": {"unit": "degC", "description": "Monthly minimum soil temperature, level 1"},
    "soil_temp_l1_c_max": {"unit": "degC", "description": "Monthly maximum soil temperature, level 1"},
    "soil_temp_l2_c_mean": {"unit": "degC", "description": "Monthly mean soil temperature, level 2"},
    "soil_temp_l2_c_min": {"unit": "degC", "description": "Monthly minimum soil temperature, level 2"},
    "soil_temp_l2_c_max": {"unit": "degC", "description": "Monthly maximum soil temperature, level 2"},
    "soil_water_l1_mean": {"unit": "m3 m-3", "description": "Monthly mean volumetric soil water, layer 1"},
    "soil_water_l1_min": {"unit": "m3 m-3", "description": "Monthly minimum volumetric soil water, layer 1"},
    "soil_water_l1_max": {"unit": "m3 m-3", "description": "Monthly maximum volumetric soil water, layer 1"},
    "soil_water_l1_end": {"unit": "m3 m-3", "description": "End-of-month volumetric soil water, layer 1"},
    "soil_water_l2_mean": {"unit": "m3 m-3", "description": "Monthly mean volumetric soil water, layer 2"},
    "soil_water_l2_end": {"unit": "m3 m-3", "description": "End-of-month volumetric soil water, layer 2"},
    "soil_water_l3_mean": {"unit": "m3 m-3", "description": "Monthly mean volumetric soil water, layer 3"},
    "soil_water_l3_end": {"unit": "m3 m-3", "description": "End-of-month volumetric soil water, layer 3"},
    "snow_cover_pct_mean": {"unit": "percent", "description": "Monthly mean snow cover"},
    "snow_cover_pct_max": {"unit": "percent", "description": "Monthly maximum snow cover"},
    "snow_cover_days_ge50": {"unit": "day", "description": "Days with daily-mean snow cover at least 50 percent"},
    "snow_depth_cm_mean": {"unit": "cm", "description": "Monthly mean physical snow depth"},
    "snow_depth_cm_max": {"unit": "cm", "description": "Monthly maximum physical snow depth"},
    "snow_depth_cm_end": {"unit": "cm", "description": "End-of-month physical snow depth"},
    "precip_mm_total": {"unit": "mm", "description": "Monthly total hourly-deaccumulated precipitation"},
    "precip_mm_max_1h": {"unit": "mm", "description": "Maximum one-hour precipitation"},
    "precip_mm_max_24h": {"unit": "mm", "description": "Maximum trailing 24-hour precipitation"},
    "precip_wet_hours_ge0_1mm": {"unit": "hour", "description": "Hours with precipitation at least 0.1 mm"},
    "precip_heavy_hours_ge5mm": {"unit": "hour", "description": "Hours with precipitation at least 5 mm"},
    "precip_days_ge1mm": {"unit": "day", "description": "Days with precipitation at least 1 mm"},
}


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


def validate_inspection_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Inspection report not found: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise RuntimeError(
            f"Inspection report must have status PASS; found {report.get('status')!r}."
        )
    summary = report.get("summary", {})
    if summary.get("error_count") != 0 or summary.get("warning_count") != 0:
        raise RuntimeError("Inspection report contains errors or warnings.")
    if summary.get("files_inspected") != 55:
        raise RuntimeError(
            f"Expected 55 inspected source files; found {summary.get('files_inspected')}."
        )
    return report


def discover_source_files(raw_root: Path) -> list[tuple[pd.Timestamp, Path]]:
    files: list[tuple[pd.Timestamp, Path]] = []
    for path in raw_root.glob("year=*/month=*/era5_land_arco_*.nc"):
        match = MONTH_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        month = pd.Timestamp(year=int(match.group(1)), month=int(match.group(2)), day=1)
        files.append((month, path))
    files.sort(key=lambda item: item[0])
    if len(files) != 55:
        raise RuntimeError(f"Expected 55 monthly NetCDF files; found {len(files)}.")
    months = pd.DatetimeIndex([month for month, _ in files])
    expected = pd.date_range(months.min(), months.max(), freq="MS")
    if not months.equals(expected):
        raise RuntimeError("Source files are not a continuous monthly sequence.")
    return files


def ensure_source_dataset(dataset: xr.Dataset, path: Path) -> None:
    missing = sorted(set(SOURCE_VARIABLES) - set(dataset.data_vars))
    if missing:
        raise RuntimeError(f"{path} is missing variables: {missing}")
    required_dimensions = {"time", "latitude", "longitude"}
    for variable in SOURCE_VARIABLES:
        if set(dataset[variable].dims) != required_dimensions:
            raise RuntimeError(
                f"{path}: {variable} has unexpected dimensions {dataset[variable].dims}."
            )


def grid_frame(dataset: xr.Dataset, source_month: pd.Timestamp) -> pd.DataFrame:
    latitudes = np.round(np.asarray(dataset.latitude.values, dtype=np.float64), 1)
    longitudes = np.round(np.asarray(dataset.longitude.values, dtype=np.float64), 1)
    latitude_grid, longitude_grid = np.meshgrid(latitudes, longitudes, indexing="ij")
    return pd.DataFrame(
        {
            "source_month": source_month,
            "latitude": latitude_grid.reshape(-1),
            "longitude": longitude_grid.reshape(-1),
        }
    )


def append_feature(frame: pd.DataFrame, name: str, array: xr.DataArray) -> None:
    ordered = array.transpose("latitude", "longitude")
    values = np.asarray(ordered.values, dtype=np.float64).reshape(-1)
    if values.size != len(frame):
        raise RuntimeError(
            f"Feature {name} produced {values.size} values for a {len(frame)}-row grid."
        )
    frame[name] = values.astype(np.float32)


def aggregate_month(
    dataset: xr.Dataset,
    source_month: pd.Timestamp,
    previous_precipitation_tail: xr.DataArray | None,
) -> tuple[pd.DataFrame, xr.DataArray, dict[str, int]]:
    ensure_source_dataset(dataset, Path(str(dataset.encoding.get("source", "dataset"))))
    frame = grid_frame(dataset, source_month)

    temperature = dataset["2m_temperature"].astype("float64") - 273.15
    dewpoint = dataset["2m_dewpoint_temperature"].astype("float64") - 273.15
    soil_temp_l1 = dataset["soil_temperature_level_1"].astype("float64") - 273.15
    soil_temp_l2 = dataset["soil_temperature_level_2"].astype("float64") - 273.15
    soil_water_l1 = dataset["volumetric_soil_water_layer_1"].astype("float64")
    soil_water_l2 = dataset["volumetric_soil_water_layer_2"].astype("float64")
    soil_water_l3 = dataset["volumetric_soil_water_layer_3"].astype("float64")
    snow_cover = dataset["snow_cover"].astype("float64").clip(min=0.0, max=100.0)

    raw_snow_depth = dataset["snow_depth"].astype("float64")
    raw_precipitation = dataset["total_precipitation"].astype("float64")
    clipped_counts = {
        "snow_depth_negative_values_clipped": int((raw_snow_depth < 0.0).sum().item()),
        "precipitation_negative_values_clipped": int((raw_precipitation < 0.0).sum().item()),
    }
    snow_depth_cm = raw_snow_depth.clip(min=0.0) * 100.0
    precipitation_mm = raw_precipitation.clip(min=0.0) * 1000.0

    append_feature(frame, "t2m_c_mean", temperature.mean("time"))
    append_feature(frame, "t2m_c_min", temperature.min("time"))
    append_feature(frame, "t2m_c_max", temperature.max("time"))
    append_feature(frame, "t2m_c_std", temperature.std("time"))
    append_feature(frame, "d2m_c_mean", dewpoint.mean("time"))
    append_feature(frame, "d2m_c_min", dewpoint.min("time"))
    append_feature(frame, "d2m_c_max", dewpoint.max("time"))
    append_feature(frame, "dewpoint_depression_c_mean", (temperature - dewpoint).mean("time"))
    append_feature(frame, "freezing_hours", (temperature < 0.0).sum("time"))

    daily_temperature_min = temperature.resample(time="1D").min()
    daily_temperature_max = temperature.resample(time="1D").max()
    append_feature(
        frame,
        "freeze_thaw_days",
        ((daily_temperature_min < 0.0) & (daily_temperature_max > 0.0)).sum("time"),
    )

    append_feature(frame, "soil_temp_l1_c_mean", soil_temp_l1.mean("time"))
    append_feature(frame, "soil_temp_l1_c_min", soil_temp_l1.min("time"))
    append_feature(frame, "soil_temp_l1_c_max", soil_temp_l1.max("time"))
    append_feature(frame, "soil_temp_l2_c_mean", soil_temp_l2.mean("time"))
    append_feature(frame, "soil_temp_l2_c_min", soil_temp_l2.min("time"))
    append_feature(frame, "soil_temp_l2_c_max", soil_temp_l2.max("time"))

    append_feature(frame, "soil_water_l1_mean", soil_water_l1.mean("time"))
    append_feature(frame, "soil_water_l1_min", soil_water_l1.min("time"))
    append_feature(frame, "soil_water_l1_max", soil_water_l1.max("time"))
    append_feature(frame, "soil_water_l1_end", soil_water_l1.isel(time=-1))
    append_feature(frame, "soil_water_l2_mean", soil_water_l2.mean("time"))
    append_feature(frame, "soil_water_l2_end", soil_water_l2.isel(time=-1))
    append_feature(frame, "soil_water_l3_mean", soil_water_l3.mean("time"))
    append_feature(frame, "soil_water_l3_end", soil_water_l3.isel(time=-1))

    append_feature(frame, "snow_cover_pct_mean", snow_cover.mean("time"))
    append_feature(frame, "snow_cover_pct_max", snow_cover.max("time"))
    daily_snow_cover = snow_cover.resample(time="1D").mean()
    append_feature(frame, "snow_cover_days_ge50", (daily_snow_cover >= 50.0).sum("time"))
    append_feature(frame, "snow_depth_cm_mean", snow_depth_cm.mean("time"))
    append_feature(frame, "snow_depth_cm_max", snow_depth_cm.max("time"))
    append_feature(frame, "snow_depth_cm_end", snow_depth_cm.isel(time=-1))

    append_feature(frame, "precip_mm_total", precipitation_mm.sum("time"))
    append_feature(frame, "precip_mm_max_1h", precipitation_mm.max("time"))
    if previous_precipitation_tail is not None:
        precipitation_for_rolling = xr.concat(
            [previous_precipitation_tail, precipitation_mm],
            dim="time",
        )
    else:
        precipitation_for_rolling = precipitation_mm
    rolling_24h = precipitation_for_rolling.rolling(time=24, min_periods=24).sum()
    rolling_current_month = rolling_24h.sel(time=precipitation_mm.time)
    append_feature(frame, "precip_mm_max_24h", rolling_current_month.max("time", skipna=True))
    append_feature(frame, "precip_wet_hours_ge0_1mm", (precipitation_mm >= 0.1).sum("time"))
    append_feature(frame, "precip_heavy_hours_ge5mm", (precipitation_mm >= 5.0).sum("time"))
    daily_precipitation = precipitation_mm.resample(time="1D").sum()
    append_feature(frame, "precip_days_ge1mm", (daily_precipitation >= 1.0).sum("time"))

    tail = precipitation_mm.isel(time=slice(-23, None)).load()
    expected_columns = {"source_month", "latitude", "longitude", *ROLL3_REDUCERS}
    if set(frame.columns) != expected_columns:
        missing = sorted(expected_columns - set(frame.columns))
        extra = sorted(set(frame.columns) - expected_columns)
        raise RuntimeError(f"Monthly feature contract mismatch; missing={missing}, extra={extra}")
    return frame, tail, clipped_counts


def prepare_monthly_grid(
    source_files: list[tuple[pd.Timestamp, Path]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    frames: list[pd.DataFrame] = []
    previous_tail: xr.DataArray | None = None
    clip_totals = {
        "snow_depth_negative_values_clipped": 0,
        "precipitation_negative_values_clipped": 0,
    }
    reference_latitudes: np.ndarray | None = None
    reference_longitudes: np.ndarray | None = None

    for index, (month, path) in enumerate(source_files, start=1):
        print(f"[{index}/{len(source_files)}] Preparing {month:%Y-%m}: {path.name}")
        with xr.open_dataset(path, engine="h5netcdf") as dataset:
            ensure_source_dataset(dataset, path)
            latitudes = np.asarray(dataset.latitude.values)
            longitudes = np.asarray(dataset.longitude.values)
            if reference_latitudes is None:
                reference_latitudes = latitudes.copy()
                reference_longitudes = longitudes.copy()
            elif not np.array_equal(latitudes, reference_latitudes) or not np.array_equal(
                longitudes, reference_longitudes
            ):
                raise RuntimeError(f"Spatial grid changed in {path}.")
            frame, previous_tail, clipped = aggregate_month(dataset, month, previous_tail)
            frames.append(frame)
            for key, value in clipped.items():
                clip_totals[key] += value

    monthly = pd.concat(frames, ignore_index=True)
    monthly = monthly.sort_values(
        ["source_month", "latitude", "longitude"],
        kind="stable",
    ).reset_index(drop=True)
    return monthly, clip_totals


def rolling_transform(series: pd.Series, reducer: str) -> pd.Series:
    rolling = series.rolling(window=3, min_periods=3)
    reducers: dict[str, Callable[[], pd.Series]] = {
        "mean": rolling.mean,
        "sum": rolling.sum,
        "min": rolling.min,
        "max": rolling.max,
    }
    return reducers[reducer]()


def build_forecast_safe_table(monthly: pd.DataFrame) -> pd.DataFrame:
    keys = ["latitude", "longitude"]
    monthly = monthly.sort_values(keys + ["source_month"], kind="stable").copy()
    output = monthly[["source_month", "latitude", "longitude"]].copy()
    output["period_month"] = output["source_month"] + pd.offsets.MonthBegin(1)

    grouped = monthly.groupby(keys, sort=False, observed=True)
    for feature, reducer in ROLL3_REDUCERS.items():
        output[f"era5_lag1_{feature}"] = monthly[feature].astype("float32")
        rolled = grouped[feature].transform(lambda values, reducer=reducer: rolling_transform(values, reducer))
        output[f"era5_roll3_{feature}"] = rolled.astype("float32")

    roll3_columns = [column for column in output if column.startswith("era5_roll3_")]
    output = output.dropna(subset=roll3_columns).copy()
    output = output.sort_values(
        ["period_month", "latitude", "longitude"],
        kind="stable",
    ).reset_index(drop=True)
    return output


def validate_outputs(monthly: pd.DataFrame, forecast: pd.DataFrame) -> dict[str, Any]:
    grid_size = monthly[["latitude", "longitude"]].drop_duplicates().shape[0]
    source_months = monthly["source_month"].nunique()
    forecast_months = forecast["period_month"].nunique()
    expected_monthly_rows = grid_size * source_months
    expected_forecast_rows = grid_size * forecast_months

    numeric_monthly = monthly.select_dtypes(include=[np.number])
    numeric_forecast = forecast.select_dtypes(include=[np.number])
    summary = {
        "grid_cell_count": int(grid_size),
        "source_month_count": int(source_months),
        "forecast_month_count": int(forecast_months),
        "monthly_row_count": int(len(monthly)),
        "forecast_row_count": int(len(forecast)),
        "expected_monthly_row_count": int(expected_monthly_rows),
        "expected_forecast_row_count": int(expected_forecast_rows),
        "monthly_feature_count": len(ROLL3_REDUCERS),
        "forecast_feature_count": 2 * len(ROLL3_REDUCERS),
        "monthly_duplicate_key_count": int(
            monthly.duplicated(["source_month", "latitude", "longitude"]).sum()
        ),
        "forecast_duplicate_key_count": int(
            forecast.duplicated(["period_month", "latitude", "longitude"]).sum()
        ),
        "monthly_null_count": int(monthly.isna().sum().sum()),
        "forecast_null_count": int(forecast.isna().sum().sum()),
        "monthly_infinite_count": int(np.isinf(numeric_monthly.to_numpy()).sum()),
        "forecast_infinite_count": int(np.isinf(numeric_forecast.to_numpy()).sum()),
        "source_period": {
            "first": monthly["source_month"].min().strftime("%Y-%m"),
            "last": monthly["source_month"].max().strftime("%Y-%m"),
        },
        "forecast_period": {
            "first": forecast["period_month"].min().strftime("%Y-%m"),
            "last": forecast["period_month"].max().strftime("%Y-%m"),
        },
        "latitude_range": [float(monthly.latitude.min()), float(monthly.latitude.max())],
        "longitude_range": [float(monthly.longitude.min()), float(monthly.longitude.max())],
    }
    failing = [
        summary["monthly_row_count"] != expected_monthly_rows,
        summary["forecast_row_count"] != expected_forecast_rows,
        summary["monthly_duplicate_key_count"] != 0,
        summary["forecast_duplicate_key_count"] != 0,
        summary["monthly_null_count"] != 0,
        summary["forecast_null_count"] != 0,
        summary["monthly_infinite_count"] != 0,
        summary["forecast_infinite_count"] != 0,
        summary["source_period"] != {"first": "2021-10", "last": "2026-04"},
        summary["forecast_period"] != {"first": "2022-01", "last": "2026-05"},
    ]
    if any(failing):
        raise RuntimeError(f"Prepared output validation failed: {summary}")
    return summary


def build_feature_schema() -> dict[str, Any]:
    monthly_features = []
    forecast_features = []
    for feature, reducer in ROLL3_REDUCERS.items():
        metadata = FEATURE_METADATA[feature]
        monthly_features.append(
            {
                "name": feature,
                "unit": metadata["unit"],
                "description": metadata["description"],
            }
        )
        forecast_features.extend(
            [
                {
                    "name": f"era5_lag1_{feature}",
                    "unit": metadata["unit"],
                    "description": f"Previous source month: {metadata['description']}",
                    "availability": "source month t-1 for prediction month t",
                },
                {
                    "name": f"era5_roll3_{feature}",
                    "unit": metadata["unit"],
                    "description": (
                        f"Trailing three source months ({reducer}): "
                        f"{metadata['description']}"
                    ),
                    "availability": "source months t-3 through t-1 for prediction month t",
                    "three_month_reducer": reducer,
                },
            ]
        )
    return {
        "schema_version": "1.0",
        "spatial_unit": "ERA5-Land 0.1-degree grid cell",
        "temporal_unit": "calendar month",
        "source_variables": list(SOURCE_VARIABLES),
        "cleaning_rules": {
            "temperature": "Kelvin converted to degrees Celsius",
            "precipitation": "metres converted to millimetres; tiny negative artifacts clipped to zero",
            "snow_depth": "metres converted to centimetres; tiny negative artifacts clipped to zero",
            "snow_cover": "clipped to the documented 0--100 percent range",
            "coordinates": "rounded to one decimal degree after validated extraction",
        },
        "forecast_safety": {
            "prediction_month": "period_month",
            "lag1": "weather from the immediately preceding complete calendar month",
            "roll3": "weather from the three complete calendar months preceding prediction",
            "same_month_weather_included": False,
        },
        "monthly_features": monthly_features,
        "forecast_features": forecast_features,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare monthly and forecast-safe ERA5-Land grid features."
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument(
        "--inspection-report",
        type=Path,
        default=DEFAULT_INSPECTION_REPORT,
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    raw_root = args.raw_root.expanduser().resolve()
    inspection_path = args.inspection_report.expanduser().resolve()
    processed_dir = args.processed_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    print(f"Validating inspection report: {inspection_path}")
    inspection = validate_inspection_report(inspection_path)
    source_files = discover_source_files(raw_root)
    monthly, clip_counts = prepare_monthly_grid(source_files)
    forecast = build_forecast_safe_table(monthly)
    validation = validate_outputs(monthly, forecast)

    monthly_path = processed_dir / "era5_land_monthly_grid.parquet"
    forecast_path = processed_dir / "era5_land_forecast_safe_monthly_grid.parquet"
    schema_path = output_dir / "era5_land_feature_schema.json"
    audit_path = output_dir / "era5_land_preparation_audit.json"

    schema = build_feature_schema()
    write_json_atomic(schema_path, schema)
    write_parquet_atomic(monthly, monthly_path)
    write_parquet_atomic(forecast, forecast_path)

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
            "xarray_version": xr.__version__,
        },
        "source": {
            "raw_root": str(raw_root),
            "monthly_file_count": len(source_files),
            "inspection_report": str(inspection_path),
            "inspection_report_sha256": sha256_file(inspection_path),
            "inspection_status": inspection.get("status"),
            "inspection_checksums_verified": inspection.get("summary", {}).get(
                "checksums_verified"
            ),
        },
        "transformations": {
            **clip_counts,
            "kelvin_to_celsius": True,
            "precipitation_metres_to_millimetres": True,
            "snow_depth_metres_to_centimetres": True,
            "forecast_lag_months": 1,
            "antecedent_window_months": 3,
        },
        "validation": validation,
        "outputs": {
            "monthly_grid": {
                "path": str(monthly_path),
                "bytes": monthly_path.stat().st_size,
                "sha256": sha256_file(monthly_path),
            },
            "forecast_safe_monthly_grid": {
                "path": str(forecast_path),
                "bytes": forecast_path.stat().st_size,
                "sha256": sha256_file(forecast_path),
            },
            "feature_schema": {
                "path": str(schema_path),
                "bytes": schema_path.stat().st_size,
                "sha256": sha256_file(schema_path),
            },
        },
    }
    write_json_atomic(audit_path, audit)

    print("Status: PASS")
    print(f"Monthly grid: {monthly_path}")
    print(f"Forecast-safe grid: {forecast_path}")
    print(f"Preparation audit: {audit_path}")
    print(f"Feature schema: {schema_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
