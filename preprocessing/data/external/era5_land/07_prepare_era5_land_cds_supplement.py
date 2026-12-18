#!/usr/bin/env python3
"""Prepare monthly and forecast-safe ERA5-Land CDS supplement features.

Inputs
------
* raw/cds_supplement/year=YYYY/month=MM/
    era5_land_cds_supplement_YYYY_MM_part{1,2,3}.nc
* raw/cds_supplement/extension_2026_05/year=2026/month=05/
    era5_land_cds_supplement_2026_05_part{1,2,3}.nc
* output/era5_land_cds_supplement_inspection.json, with status PASS

Outputs
-------
* processed/era5_land_cds_supplement_monthly_grid.parquet
* processed/era5_land_cds_supplement_forecast_safe_monthly_grid.parquet
* output/era5_land_cds_supplement_preparation_audit.json
* output/era5_land_cds_supplement_feature_schema.json

ERA5-Land accumulated fields are converted to one increment for every calendar
hour. The current month's first 00:00 value is excluded because it closes the
previous day. Values at 01:00 are the first accumulation after the daily reset.
Every other hourly increment is the current accumulation minus the preceding
accumulation. The next month's 00:00 value closes the final hour of the current
month. For April 2026, only the consolidated May 1, 2026 00:00 boundary value is
used. No later May data enter the prepared release.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd
import xarray as xr


SCRIPT_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_ROOT = BASE_DIR / "raw" / "cds_supplement"
DEFAULT_BOUNDARY_ROOT = DEFAULT_RAW_ROOT / "extension_2026_05"
DEFAULT_INSPECTION_REPORT = (
    BASE_DIR / "output" / "era5_land_cds_supplement_inspection.json"
)
DEFAULT_PROCESSED_DIR = BASE_DIR / "processed"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"

START_MONTH = pd.Timestamp("2021-10-01")
END_MONTH = pd.Timestamp("2026-04-01")
BOUNDARY_TIMESTAMP = np.datetime64("2026-05-01T00:00:00", "ns")
EXPECTED_MONTH_COUNT = 55
EXPECTED_GRID_CELL_COUNT = 150
EXPECTED_LATITUDE_COUNT = 10
EXPECTED_LONGITUDE_COUNT = 15
EXPECTED_BOUNDARY_EXPVER = "0001"

PART_VARIABLES: dict[int, tuple[str, ...]] = {
    1: ("snowfall", "snowmelt", "runoff"),
    2: ("surface_runoff", "sub_surface_runoff", "total_evaporation"),
    3: ("snow_evaporation", "potential_evaporation"),
}

VARIABLE_ALIASES: dict[str, tuple[str, ...]] = {
    "snowfall": ("snowfall", "sf"),
    "snowmelt": ("snowmelt", "smlt"),
    "runoff": ("runoff", "ro"),
    "surface_runoff": ("surface_runoff", "sro"),
    "sub_surface_runoff": ("sub_surface_runoff", "ssro"),
    "total_evaporation": ("total_evaporation", "e"),
    "snow_evaporation": ("snow_evaporation", "es"),
    "potential_evaporation": ("potential_evaporation", "pev"),
}

SOURCE_VARIABLES = tuple(
    variable
    for part in sorted(PART_VARIABLES)
    for variable in PART_VARIABLES[part]
)

NONNEGATIVE_VARIABLES = {
    "snowfall",
    "snowmelt",
    "runoff",
    "surface_runoff",
    "sub_surface_runoff",
}
SIGNED_FLUX_VARIABLES = {
    "total_evaporation",
    "snow_evaporation",
    "potential_evaporation",
}

# The inspection observed no nonnegative increment below -2.9802322387695312e-08 m.
# The production threshold remains more than three times larger while being ten
# times stricter than the broad inspection rejection threshold of -1e-6 m.
NONNEGATIVE_CLIP_TOLERANCE_M = 1.0e-7
ACTIVE_HOUR_THRESHOLD_MM = 0.01
RUNOFF_IDENTITY_ABS_TOLERANCE_M = 1.0e-6
RUNOFF_IDENTITY_MONTHLY_ABS_TOLERANCE_MM = 0.1
RUNOFF_FRACTION_DENOMINATOR_MM = 1.0e-6

# Reducer used across the three complete source months before prediction.
# surface_runoff_fraction is handled separately as a ratio of rolling sums.
ROLL3_REDUCERS: dict[str, str] = {
    "snowfall_mm_total": "sum",
    "snowfall_mm_max_24h": "max",
    "snowfall_active_hours": "sum",
    "snowmelt_mm_total": "sum",
    "snowmelt_mm_max_24h": "max",
    "snowmelt_active_hours": "sum",
    "runoff_mm_total": "sum",
    "runoff_mm_max_24h": "max",
    "surface_runoff_mm_total": "sum",
    "subsurface_runoff_mm_total": "sum",
    "surface_runoff_fraction": "ratio_of_sums",
    "evaporation_loss_mm_signed_total": "sum",
    "snow_evaporation_loss_mm_signed_total": "sum",
    "potential_evaporation_mm_signed_total": "sum",
}

FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "snowfall_mm_total": {
        "unit": "mm water equivalent",
        "description": "Monthly total hourly-deaccumulated snowfall",
        "source_variables": ["snowfall"],
    },
    "snowfall_mm_max_24h": {
        "unit": "mm water equivalent",
        "description": "Maximum trailing 24-hour snowfall whose endpoint is in the source month",
        "source_variables": ["snowfall"],
    },
    "snowfall_active_hours": {
        "unit": "hour",
        "description": "Hours with snowfall of at least 0.01 mm water equivalent",
        "source_variables": ["snowfall"],
    },
    "snowmelt_mm_total": {
        "unit": "mm water equivalent",
        "description": "Monthly total hourly-deaccumulated snowmelt",
        "source_variables": ["snowmelt"],
    },
    "snowmelt_mm_max_24h": {
        "unit": "mm water equivalent",
        "description": "Maximum trailing 24-hour snowmelt whose endpoint is in the source month",
        "source_variables": ["snowmelt"],
    },
    "snowmelt_active_hours": {
        "unit": "hour",
        "description": "Hours with snowmelt of at least 0.01 mm water equivalent",
        "source_variables": ["snowmelt"],
    },
    "runoff_mm_total": {
        "unit": "mm",
        "description": "Monthly total hourly-deaccumulated runoff",
        "source_variables": ["runoff"],
    },
    "runoff_mm_max_24h": {
        "unit": "mm",
        "description": "Maximum trailing 24-hour runoff whose endpoint is in the source month",
        "source_variables": ["runoff"],
    },
    "surface_runoff_mm_total": {
        "unit": "mm",
        "description": "Monthly total hourly-deaccumulated surface runoff",
        "source_variables": ["surface_runoff"],
    },
    "subsurface_runoff_mm_total": {
        "unit": "mm",
        "description": "Monthly total hourly-deaccumulated sub-surface runoff",
        "source_variables": ["sub_surface_runoff"],
    },
    "surface_runoff_fraction": {
        "unit": "fraction",
        "description": "Monthly surface-runoff total divided by total-runoff total",
        "source_variables": ["surface_runoff", "runoff"],
    },
    "evaporation_loss_mm_signed_total": {
        "unit": "mm",
        "description": "Negative of the signed monthly total evaporation flux",
        "source_variables": ["total_evaporation"],
    },
    "snow_evaporation_loss_mm_signed_total": {
        "unit": "mm water equivalent",
        "description": "Negative of the signed monthly snow-evaporation flux",
        "source_variables": ["snow_evaporation"],
    },
    "potential_evaporation_mm_signed_total": {
        "unit": "mm",
        "description": "Negative of the signed monthly potential-evaporation flux",
        "source_variables": ["potential_evaporation"],
    },
}

MONTHLY_FEATURES = tuple(ROLL3_REDUCERS)
ROLLING_24H_VARIABLES = ("snowfall", "snowmelt", "runoff")


@dataclass(frozen=True)
class LoadedPart:
    path: Path
    month: pd.Timestamp
    part: int
    times: np.ndarray
    expver: np.ndarray
    latitudes: np.ndarray
    longitudes: np.ndarray
    variables: dict[str, np.ndarray]


@dataclass(frozen=True)
class MonthIncrements:
    month: pd.Timestamp
    times: np.ndarray
    latitudes: np.ndarray
    longitudes: np.ndarray
    values_m: dict[str, np.ndarray]
    clip_counts: dict[str, int]
    observed_minimum_m: dict[str, float]
    maximum_runoff_identity_error_m: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def iter_months(start: pd.Timestamp, end: pd.Timestamp) -> Iterable[pd.Timestamp]:
    current = start
    while current <= end:
        yield current
        current = current + pd.offsets.MonthBegin(1)


def expected_hours(month: pd.Timestamp) -> int:
    return calendar.monthrange(month.year, month.month)[1] * 24


def historical_path(raw_root: Path, month: pd.Timestamp, part: int) -> Path:
    return (
        raw_root
        / f"year={month.year:04d}"
        / f"month={month.month:02d}"
        / (
            f"era5_land_cds_supplement_{month.year:04d}_"
            f"{month.month:02d}_part{part}.nc"
        )
    )


def boundary_path(boundary_root: Path, part: int) -> Path:
    return (
        boundary_root
        / "year=2026"
        / "month=05"
        / f"era5_land_cds_supplement_2026_05_part{part}.nc"
    )


def validate_inspection_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Inspection report not found: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise RuntimeError(
            f"Inspection report must have status PASS, found {report.get('status')!r}."
        )

    summary = report.get("summary", {})
    expected_summary = {
        "historical_months_expected": EXPECTED_MONTH_COUNT,
        "historical_files_expected": EXPECTED_MONTH_COUNT * 3,
        "historical_files_inspected": EXPECTED_MONTH_COUNT * 3,
        "boundary_files_expected": 3,
        "boundary_files_inspected": 3,
        "boundary_timestamp_verified": True,
        "later_may_data_used": False,
        "checksums_verified": True,
        "error_count": 0,
        "warning_count": 0,
    }
    mismatches = {
        key: {"expected": expected, "observed": summary.get(key)}
        for key, expected in expected_summary.items()
        if summary.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(f"Inspection summary contract mismatch: {mismatches}")

    coverage = report.get("coverage", {})
    if coverage.get("missing_files") or coverage.get("extra_files"):
        raise RuntimeError("Inspection report contains missing or extra historical files.")

    contract = report.get("contract", {})
    if contract.get("boundary_expver") != EXPECTED_BOUNDARY_EXPVER:
        raise RuntimeError("Inspection report did not verify the consolidated boundary.")
    if contract.get("later_may_data_used") is not False:
        raise RuntimeError("Inspection report indicates that later May data were used.")

    deaccumulation = report.get("deaccumulation_summary", {})
    if deaccumulation.get("material_negative_increment_count") != 0:
        raise RuntimeError("Inspection detected materially negative nonnegative increments.")
    if len(report.get("months", [])) != EXPECTED_MONTH_COUNT:
        raise RuntimeError("Inspection report does not contain exactly 55 month records.")
    return report


def expected_clip_counts_from_inspection(report: Mapping[str, Any]) -> dict[str, int]:
    statistics = (
        report.get("deaccumulation_summary", {})
        .get("aggregate_hourly_increment_statistics", {})
    )
    result: dict[str, int] = {}
    for variable in sorted(NONNEGATIVE_VARIABLES):
        record = statistics.get(variable)
        if not isinstance(record, dict):
            raise RuntimeError(
                f"Inspection report lacks aggregate increment statistics for {variable}."
            )
        result[variable] = int(record.get("negative_count", -1))
        if result[variable] < 0:
            raise RuntimeError(
                f"Inspection report has invalid negative_count for {variable}."
            )
    return result


def coordinate_name(dataset: xr.Dataset, candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in dataset.coords or candidate in dataset.dims:
            return candidate
    raise RuntimeError(f"Missing coordinate among {candidates}.")


def resolve_variables(dataset: xr.Dataset, part: int, path: Path) -> dict[str, str]:
    data_variables = set(dataset.data_vars)
    resolved: dict[str, str] = {}
    for canonical in PART_VARIABLES[part]:
        matches = [
            alias
            for alias in VARIABLE_ALIASES[canonical]
            if alias in data_variables
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"{path}: expected exactly one stored variable for {canonical}, "
                f"found {matches} among {sorted(data_variables)}."
            )
        resolved[canonical] = matches[0]
    expected_stored = set(resolved.values())
    unexpected = sorted(data_variables - expected_stored)
    if unexpected:
        raise RuntimeError(f"{path}: unexpected data variables {unexpected}.")
    return resolved


def load_part(path: Path, month: pd.Timestamp, part: int) -> LoadedPart:
    if not path.exists():
        raise FileNotFoundError(f"Missing NetCDF file: {path}")
    with xr.open_dataset(path, engine="h5netcdf") as dataset:
        time_name = coordinate_name(dataset, ("valid_time", "time"))
        latitude_name = coordinate_name(dataset, ("latitude", "lat"))
        longitude_name = coordinate_name(dataset, ("longitude", "lon"))

        times = np.asarray(dataset[time_name].values).astype("datetime64[ns]")
        expected_count = expected_hours(month)
        expected_first = np.datetime64(month.strftime("%Y-%m-01T00:00:00"), "ns")
        next_month = month + pd.offsets.MonthBegin(1)
        expected_last = (
            np.datetime64(next_month.strftime("%Y-%m-01T00:00:00"), "ns")
            - np.timedelta64(1, "h")
        )
        if times.size != expected_count:
            raise RuntimeError(
                f"{path}: found {times.size} timestamps, expected {expected_count}."
            )
        if times[0] != expected_first or times[-1] != expected_last:
            raise RuntimeError(
                f"{path}: unexpected time bounds {times[0]} to {times[-1]}."
            )
        if np.any(np.diff(times) != np.timedelta64(1, "h")):
            raise RuntimeError(f"{path}: time axis is not strictly hourly.")

        latitudes = np.asarray(dataset[latitude_name].values, dtype=np.float64)
        longitudes = np.asarray(dataset[longitude_name].values, dtype=np.float64)
        if latitudes.size != EXPECTED_LATITUDE_COUNT:
            raise RuntimeError(f"{path}: expected 10 latitudes, found {latitudes.size}.")
        if longitudes.size != EXPECTED_LONGITUDE_COUNT:
            raise RuntimeError(f"{path}: expected 15 longitudes, found {longitudes.size}.")

        if "expver" not in dataset.coords:
            raise RuntimeError(f"{path}: missing expver coordinate.")
        expver = np.asarray(dataset["expver"].values).astype(str).reshape(-1)
        if expver.size != times.size:
            raise RuntimeError(f"{path}: expver length differs from time length.")

        resolved = resolve_variables(dataset, part, path)
        values: dict[str, np.ndarray] = {}
        for canonical, stored in resolved.items():
            array = dataset[stored]
            if str(array.attrs.get("GRIB_stepType", "")) != "accum":
                raise RuntimeError(f"{path}: {stored} is not an accumulated field.")
            required_dims = {time_name, latitude_name, longitude_name}
            if set(array.dims) != required_dims:
                raise RuntimeError(
                    f"{path}: {stored} has dimensions {array.dims}, expected "
                    f"{sorted(required_dims)}."
                )
            ordered = array.transpose(time_name, latitude_name, longitude_name)
            numeric = np.asarray(ordered.values, dtype=np.float64)
            if not np.isfinite(numeric).all():
                raise RuntimeError(f"{path}: {stored} contains non-finite values.")
            values[canonical] = numeric

    return LoadedPart(
        path=path,
        month=month,
        part=part,
        times=times,
        expver=expver,
        latitudes=latitudes,
        longitudes=longitudes,
        variables=values,
    )


def boundary_values(
    path: Path,
    month: pd.Timestamp,
    part: int,
    expected_boundary_time: np.datetime64,
) -> tuple[np.datetime64, str, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    loaded = load_part(path, month, part)
    matches = np.flatnonzero(loaded.times == expected_boundary_time)
    if matches.size != 1:
        raise RuntimeError(
            f"{path}: expected one {expected_boundary_time} boundary, found {matches.size}."
        )
    index = int(matches[0])
    boundary_expver = str(loaded.expver[index])
    if boundary_expver != EXPECTED_BOUNDARY_EXPVER:
        raise RuntimeError(
            f"{path}: boundary expver is {boundary_expver!r}, expected '0001'."
        )
    selected = {name: values[index].copy() for name, values in loaded.variables.items()}
    return (
        loaded.times[index],
        boundary_expver,
        loaded.latitudes,
        loaded.longitudes,
        selected,
    )


def deaccumulate_calendar_month(
    current_times: np.ndarray,
    current_values: np.ndarray,
    boundary_time: np.datetime64,
    boundary_values_array: np.ndarray,
    month: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray]:
    if current_values.shape[0] != current_times.size:
        raise ValueError("Current values and timestamps have different lengths.")
    if boundary_values_array.shape != current_values.shape[1:]:
        raise ValueError("Boundary spatial shape differs from current month.")

    sequence = np.concatenate(
        [current_values, boundary_values_array[np.newaxis, ...]],
        axis=0,
    )
    target_times = np.concatenate(
        [current_times[1:], np.asarray([boundary_time], dtype="datetime64[ns]")]
    )
    current_at_target = sequence[1:]
    previous_at_target = sequence[:-1]
    increments = current_at_target - previous_at_target

    restart = pd.DatetimeIndex(target_times).hour.to_numpy() == 1
    increments[restart] = current_at_target[restart]

    wanted_count = expected_hours(month)
    expected_first = np.datetime64(month.strftime("%Y-%m-01T01:00:00"), "ns")
    expected_last = np.datetime64(
        (month + pd.offsets.MonthBegin(1)).strftime("%Y-%m-01T00:00:00"),
        "ns",
    )
    if increments.shape[0] != wanted_count:
        raise ValueError(
            f"Produced {increments.shape[0]} increments, expected {wanted_count}."
        )
    if target_times[0] != expected_first or target_times[-1] != expected_last:
        raise ValueError(
            f"Unexpected increment span {target_times[0]} to {target_times[-1]}."
        )
    if np.any(np.diff(target_times) != np.timedelta64(1, "h")):
        raise ValueError("Increment timestamps are not strictly hourly.")
    return target_times, increments


def clip_nonnegative_increment(
    values: np.ndarray,
    variable: str,
    month: pd.Timestamp,
) -> tuple[np.ndarray, int, float]:
    numeric = np.asarray(values, dtype=np.float64)
    minimum = float(np.min(numeric))
    material_count = int(
        np.count_nonzero(numeric < -NONNEGATIVE_CLIP_TOLERANCE_M)
    )
    if material_count:
        raise RuntimeError(
            f"{month:%Y-%m} {variable}: {material_count} increments are below "
            f"-{NONNEGATIVE_CLIP_TOLERANCE_M:g} m, minimum={minimum:.12g} m."
        )
    negative_mask = numeric < 0.0
    clipped_count = int(np.count_nonzero(negative_mask))
    if clipped_count:
        numeric = numeric.copy()
        numeric[negative_mask] = 0.0
    return numeric, clipped_count, minimum


def prepare_month_increments(
    month: pd.Timestamp,
    raw_root: Path,
    boundary_root: Path,
    reference_grid: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[MonthIncrements, tuple[np.ndarray, np.ndarray]]:
    values_m: dict[str, np.ndarray] = {}
    clip_counts = {variable: 0 for variable in sorted(NONNEGATIVE_VARIABLES)}
    observed_minimum_m: dict[str, float] = {}
    reference_times: np.ndarray | None = None
    month_latitudes: np.ndarray | None = None
    month_longitudes: np.ndarray | None = None

    next_month = month + pd.offsets.MonthBegin(1)
    use_extension = month == END_MONTH

    for part in sorted(PART_VARIABLES):
        current = load_part(historical_path(raw_root, month, part), month, part)
        if set(current.expver) != {"0001"}:
            raise RuntimeError(
                f"{current.path}: historical expver values are {sorted(set(current.expver))}."
            )

        if use_extension:
            next_file = boundary_path(boundary_root, part)
        else:
            next_file = historical_path(raw_root, next_month, part)

        (
            boundary_time,
            boundary_expver,
            next_latitudes,
            next_longitudes,
            next_values,
        ) = boundary_values(
            next_file,
            next_month,
            part,
            np.datetime64(next_month.strftime("%Y-%m-01T00:00:00"), "ns"),
        )
        if boundary_expver != EXPECTED_BOUNDARY_EXPVER:
            raise RuntimeError(f"{next_file}: unexpected boundary expver.")

        if not np.array_equal(current.latitudes, next_latitudes):
            raise RuntimeError(f"{next_file}: latitude grid differs at the month boundary.")
        if not np.array_equal(current.longitudes, next_longitudes):
            raise RuntimeError(f"{next_file}: longitude grid differs at the month boundary.")

        if month_latitudes is None:
            month_latitudes = current.latitudes.copy()
            month_longitudes = current.longitudes.copy()
        elif not np.array_equal(month_latitudes, current.latitudes) or not np.array_equal(
            month_longitudes,
            current.longitudes,
        ):
            raise RuntimeError(f"{month:%Y-%m}: part grids are not identical.")

        for variable in PART_VARIABLES[part]:
            increment_times, increments = deaccumulate_calendar_month(
                current.times,
                current.variables[variable],
                boundary_time,
                next_values[variable],
                month,
            )
            if reference_times is None:
                reference_times = increment_times
            elif not np.array_equal(reference_times, increment_times):
                raise RuntimeError(
                    f"{month:%Y-%m}: reconstructed time axes differ across variables."
                )

            if not np.isfinite(increments).all():
                raise RuntimeError(
                    f"{month:%Y-%m} {variable}: non-finite reconstructed increments."
                )
            if variable in NONNEGATIVE_VARIABLES:
                increments, count, observed_minimum = clip_nonnegative_increment(
                    increments,
                    variable,
                    month,
                )
                clip_counts[variable] += count
                observed_minimum_m[variable] = observed_minimum
            values_m[variable] = increments

    assert reference_times is not None
    assert month_latitudes is not None
    assert month_longitudes is not None

    if reference_grid is not None:
        if not np.array_equal(month_latitudes, reference_grid[0]):
            raise RuntimeError(f"{month:%Y-%m}: latitude grid changed across months.")
        if not np.array_equal(month_longitudes, reference_grid[1]):
            raise RuntimeError(f"{month:%Y-%m}: longitude grid changed across months.")

    residual = (
        values_m["runoff"]
        - values_m["surface_runoff"]
        - values_m["sub_surface_runoff"]
    )
    maximum_identity_error = float(np.max(np.abs(residual)))
    if maximum_identity_error > RUNOFF_IDENTITY_ABS_TOLERANCE_M:
        raise RuntimeError(
            f"{month:%Y-%m}: clipped hourly runoff identity error "
            f"{maximum_identity_error:.12g} m exceeds tolerance."
        )

    result = MonthIncrements(
        month=month,
        times=reference_times,
        latitudes=month_latitudes,
        longitudes=month_longitudes,
        values_m=values_m,
        clip_counts=clip_counts,
        observed_minimum_m=observed_minimum_m,
        maximum_runoff_identity_error_m=maximum_identity_error,
    )
    return result, (month_latitudes.copy(), month_longitudes.copy())


def grid_frame(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    source_month: pd.Timestamp,
) -> pd.DataFrame:
    rounded_latitudes = np.round(np.asarray(latitudes, dtype=np.float64), 1)
    rounded_longitudes = np.round(np.asarray(longitudes, dtype=np.float64), 1)
    latitude_grid, longitude_grid = np.meshgrid(
        rounded_latitudes,
        rounded_longitudes,
        indexing="ij",
    )
    return pd.DataFrame(
        {
            "source_month": source_month,
            "latitude": latitude_grid.reshape(-1),
            "longitude": longitude_grid.reshape(-1),
        }
    )


def append_feature(frame: pd.DataFrame, name: str, values: np.ndarray) -> None:
    numeric = np.asarray(values, dtype=np.float64).reshape(-1)
    if numeric.size != len(frame):
        raise RuntimeError(
            f"Feature {name} produced {numeric.size} values for a {len(frame)}-row grid."
        )
    if not np.isfinite(numeric).all():
        raise RuntimeError(f"Feature {name} contains non-finite values.")
    frame[name] = numeric.astype(np.float32)


def maximum_trailing_24h(
    current_mm: np.ndarray,
    previous_tail_mm: np.ndarray | None,
) -> np.ndarray:
    current = np.asarray(current_mm, dtype=np.float64)
    if current.ndim != 3:
        raise ValueError("Hourly array must have dimensions time, latitude, longitude.")

    if previous_tail_mm is None:
        sequence = current
    else:
        tail = np.asarray(previous_tail_mm, dtype=np.float64)
        if tail.shape[0] != 23 or tail.shape[1:] != current.shape[1:]:
            raise ValueError("Previous rolling tail must contain exactly 23 matching hours.")
        sequence = np.concatenate([tail, current], axis=0)

    if sequence.shape[0] < 24:
        raise ValueError("At least 24 hours are required for a trailing-window maximum.")
    cumulative = np.concatenate(
        [
            np.zeros((1, *sequence.shape[1:]), dtype=np.float64),
            np.cumsum(sequence, axis=0, dtype=np.float64),
        ],
        axis=0,
    )
    rolling = cumulative[24:] - cumulative[:-24]
    expected_windows = current.shape[0] if previous_tail_mm is not None else current.shape[0] - 23
    if rolling.shape[0] != expected_windows:
        raise RuntimeError(
            f"Produced {rolling.shape[0]} rolling windows, expected {expected_windows}."
        )
    return np.max(rolling, axis=0)


def safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    numerator_values = np.asarray(numerator, dtype=np.float64)
    denominator_values = np.asarray(denominator, dtype=np.float64)
    result = np.zeros_like(numerator_values, dtype=np.float64)
    np.divide(
        numerator_values,
        denominator_values,
        out=result,
        where=denominator_values > RUNOFF_FRACTION_DENOMINATOR_MM,
    )
    return result


def aggregate_month(
    increments: MonthIncrements,
    previous_tails_mm: Mapping[str, np.ndarray | None],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    frame = grid_frame(
        increments.latitudes,
        increments.longitudes,
        increments.month,
    )
    mm = {
        variable: values * 1000.0
        for variable, values in increments.values_m.items()
    }

    snowfall_total = mm["snowfall"].sum(axis=0, dtype=np.float64)
    snowmelt_total = mm["snowmelt"].sum(axis=0, dtype=np.float64)
    runoff_total = mm["runoff"].sum(axis=0, dtype=np.float64)
    surface_runoff_total = mm["surface_runoff"].sum(axis=0, dtype=np.float64)
    subsurface_runoff_total = mm["sub_surface_runoff"].sum(axis=0, dtype=np.float64)

    append_feature(frame, "snowfall_mm_total", snowfall_total)
    append_feature(
        frame,
        "snowfall_mm_max_24h",
        maximum_trailing_24h(mm["snowfall"], previous_tails_mm.get("snowfall")),
    )
    append_feature(
        frame,
        "snowfall_active_hours",
        np.count_nonzero(mm["snowfall"] >= ACTIVE_HOUR_THRESHOLD_MM, axis=0),
    )

    append_feature(frame, "snowmelt_mm_total", snowmelt_total)
    append_feature(
        frame,
        "snowmelt_mm_max_24h",
        maximum_trailing_24h(mm["snowmelt"], previous_tails_mm.get("snowmelt")),
    )
    append_feature(
        frame,
        "snowmelt_active_hours",
        np.count_nonzero(mm["snowmelt"] >= ACTIVE_HOUR_THRESHOLD_MM, axis=0),
    )

    append_feature(frame, "runoff_mm_total", runoff_total)
    append_feature(
        frame,
        "runoff_mm_max_24h",
        maximum_trailing_24h(mm["runoff"], previous_tails_mm.get("runoff")),
    )
    append_feature(frame, "surface_runoff_mm_total", surface_runoff_total)
    append_feature(frame, "subsurface_runoff_mm_total", subsurface_runoff_total)
    append_feature(
        frame,
        "surface_runoff_fraction",
        safe_ratio(surface_runoff_total, runoff_total),
    )

    # ERA5-Land evaporation variables follow the signed flux convention. Taking
    # the negative produces an intuitive positive atmospheric-loss direction
    # while preserving physically valid inverse-sign values.
    append_feature(
        frame,
        "evaporation_loss_mm_signed_total",
        -mm["total_evaporation"].sum(axis=0, dtype=np.float64),
    )
    append_feature(
        frame,
        "snow_evaporation_loss_mm_signed_total",
        -mm["snow_evaporation"].sum(axis=0, dtype=np.float64),
    )
    append_feature(
        frame,
        "potential_evaporation_mm_signed_total",
        -mm["potential_evaporation"].sum(axis=0, dtype=np.float64),
    )

    expected_columns = {"source_month", "latitude", "longitude", *MONTHLY_FEATURES}
    if set(frame.columns) != expected_columns:
        missing = sorted(expected_columns - set(frame.columns))
        extra = sorted(set(frame.columns) - expected_columns)
        raise RuntimeError(
            f"Monthly feature contract mismatch, missing={missing}, extra={extra}."
        )

    next_tails = {
        variable: np.asarray(mm[variable][-23:], dtype=np.float64).copy()
        for variable in ROLLING_24H_VARIABLES
    }
    return frame, next_tails


def prepare_monthly_grid(
    raw_root: Path,
    boundary_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frames: list[pd.DataFrame] = []
    previous_tails_mm: dict[str, np.ndarray | None] = {
        variable: None for variable in ROLLING_24H_VARIABLES
    }
    global_clip_counts = {
        variable: 0 for variable in sorted(NONNEGATIVE_VARIABLES)
    }
    minimums: dict[str, float | None] = {
        variable: None for variable in sorted(NONNEGATIVE_VARIABLES)
    }
    month_audits: list[dict[str, Any]] = []
    maximum_hourly_identity_error_m = 0.0
    reference_grid: tuple[np.ndarray, np.ndarray] | None = None

    months = list(iter_months(START_MONTH, END_MONTH))
    if len(months) != EXPECTED_MONTH_COUNT:
        raise RuntimeError(f"Expected 55 source months, constructed {len(months)}.")

    for index, month in enumerate(months, start=1):
        print(f"[{index}/{len(months)}] Preparing {month:%Y-%m}")
        increments, observed_grid = prepare_month_increments(
            month,
            raw_root,
            boundary_root,
            reference_grid,
        )
        if reference_grid is None:
            reference_grid = observed_grid

        frame, previous_tails_mm = aggregate_month(increments, previous_tails_mm)
        frames.append(frame)

        for variable, count in increments.clip_counts.items():
            global_clip_counts[variable] += count
        for variable, value in increments.observed_minimum_m.items():
            current = minimums[variable]
            minimums[variable] = value if current is None else min(current, value)
        maximum_hourly_identity_error_m = max(
            maximum_hourly_identity_error_m,
            increments.maximum_runoff_identity_error_m,
        )

        month_audits.append(
            {
                "source_month": month.strftime("%Y-%m"),
                "hourly_increment_count": int(increments.times.size),
                "first_increment_end": str(increments.times[0]),
                "last_increment_end": str(increments.times[-1]),
                "tiny_negative_clipped_count_by_variable": increments.clip_counts,
                "observed_nonnegative_minimum_m_by_variable": (
                    increments.observed_minimum_m
                ),
                "maximum_clipped_hourly_runoff_identity_error_m": (
                    increments.maximum_runoff_identity_error_m
                ),
                "uses_external_boundary_provider": month == END_MONTH,
            }
        )

    monthly = pd.concat(frames, ignore_index=True)
    monthly = monthly.sort_values(
        ["source_month", "latitude", "longitude"],
        kind="stable",
    ).reset_index(drop=True)

    transformation_audit = {
        "nonnegative_clip_tolerance_m": NONNEGATIVE_CLIP_TOLERANCE_M,
        "tiny_negative_clipped_count_by_variable": global_clip_counts,
        "tiny_negative_clipped_count_total": int(sum(global_clip_counts.values())),
        "material_negative_rejected_count": 0,
        "observed_nonnegative_minimum_m_by_variable": minimums,
        "active_hour_threshold_mm": ACTIVE_HOUR_THRESHOLD_MM,
        "maximum_clipped_hourly_runoff_identity_error_m": (
            maximum_hourly_identity_error_m
        ),
        "runoff_identity_tolerance_m": RUNOFF_IDENTITY_ABS_TOLERANCE_M,
        "first_month_rolling_24h_antecedent_available": False,
        "later_month_rolling_24h_antecedent_hours": 23,
        "months": month_audits,
    }
    return monthly, transformation_audit


def rolling_transform(series: pd.Series, reducer: str) -> pd.Series:
    rolling = series.rolling(window=3, min_periods=3)
    reducers: dict[str, Callable[[], pd.Series]] = {
        "mean": rolling.mean,
        "sum": rolling.sum,
        "min": rolling.min,
        "max": rolling.max,
    }
    if reducer not in reducers:
        raise ValueError(f"Unsupported standard rolling reducer: {reducer}")
    return reducers[reducer]()


def build_forecast_safe_table(monthly: pd.DataFrame) -> pd.DataFrame:
    keys = ["latitude", "longitude"]
    ordered = monthly.sort_values(keys + ["source_month"], kind="stable").copy()
    output = ordered[["source_month", "latitude", "longitude"]].copy()
    output["period_month"] = output["source_month"] + pd.offsets.MonthBegin(1)

    grouped = ordered.groupby(keys, sort=False, observed=True)
    for feature, reducer in ROLL3_REDUCERS.items():
        output[f"era5_lag1_{feature}"] = ordered[feature].astype("float32")
        if reducer == "ratio_of_sums":
            numerator = grouped["surface_runoff_mm_total"].transform(
                lambda values: values.rolling(window=3, min_periods=3).sum()
            )
            denominator = grouped["runoff_mm_total"].transform(
                lambda values: values.rolling(window=3, min_periods=3).sum()
            )
            rolled_values = safe_ratio(
                numerator.to_numpy(dtype=np.float64),
                denominator.to_numpy(dtype=np.float64),
            )
            rolled = pd.Series(rolled_values, index=ordered.index)
        else:
            rolled = grouped[feature].transform(
                lambda values, selected=reducer: rolling_transform(values, selected)
            )
        output[f"era5_roll3_{feature}"] = rolled.astype("float32")

    roll3_columns = [
        column for column in output if column.startswith("era5_roll3_")
    ]
    output = output.dropna(subset=roll3_columns).copy()
    output = output.sort_values(
        ["period_month", "latitude", "longitude"],
        kind="stable",
    ).reset_index(drop=True)
    return output


def validate_outputs(
    monthly: pd.DataFrame,
    forecast: pd.DataFrame,
) -> dict[str, Any]:
    monthly_keys = ["source_month", "latitude", "longitude"]
    forecast_keys = ["period_month", "latitude", "longitude"]
    grid_size = monthly[["latitude", "longitude"]].drop_duplicates().shape[0]
    source_month_count = monthly["source_month"].nunique()
    forecast_month_count = forecast["period_month"].nunique()

    expected_monthly_rows = EXPECTED_GRID_CELL_COUNT * EXPECTED_MONTH_COUNT
    expected_forecast_months = EXPECTED_MONTH_COUNT - 2
    expected_forecast_rows = EXPECTED_GRID_CELL_COUNT * expected_forecast_months
    numeric_monthly = monthly.select_dtypes(include=[np.number])
    numeric_forecast = forecast.select_dtypes(include=[np.number])

    fraction_monthly = monthly["surface_runoff_fraction"].to_numpy(dtype=np.float64)
    fraction_forecast = forecast[
        [
            "era5_lag1_surface_runoff_fraction",
            "era5_roll3_surface_runoff_fraction",
        ]
    ].to_numpy(dtype=np.float64)

    monthly_runoff_residual_mm = (
        monthly["runoff_mm_total"].to_numpy(dtype=np.float64)
        - monthly["surface_runoff_mm_total"].to_numpy(dtype=np.float64)
        - monthly["subsurface_runoff_mm_total"].to_numpy(dtype=np.float64)
    )

    summary = {
        "grid_cell_count": int(grid_size),
        "source_month_count": int(source_month_count),
        "forecast_month_count": int(forecast_month_count),
        "monthly_row_count": int(len(monthly)),
        "forecast_row_count": int(len(forecast)),
        "expected_monthly_row_count": expected_monthly_rows,
        "expected_forecast_row_count": expected_forecast_rows,
        "monthly_feature_count": len(MONTHLY_FEATURES),
        "forecast_feature_count": 2 * len(MONTHLY_FEATURES),
        "monthly_duplicate_key_count": int(monthly.duplicated(monthly_keys).sum()),
        "forecast_duplicate_key_count": int(forecast.duplicated(forecast_keys).sum()),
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
        "latitude_range": [
            float(monthly["latitude"].min()),
            float(monthly["latitude"].max()),
        ],
        "longitude_range": [
            float(monthly["longitude"].min()),
            float(monthly["longitude"].max()),
        ],
        "minimum_surface_runoff_fraction": float(
            min(np.min(fraction_monthly), np.min(fraction_forecast))
        ),
        "maximum_surface_runoff_fraction": float(
            max(np.max(fraction_monthly), np.max(fraction_forecast))
        ),
        "maximum_monthly_runoff_identity_error_mm": float(
            np.max(np.abs(monthly_runoff_residual_mm))
        ),
        "same_month_weather_included": False,
    }

    expected_monthly_columns = {"source_month", "latitude", "longitude", *MONTHLY_FEATURES}
    expected_forecast_columns = {
        "source_month",
        "period_month",
        "latitude",
        "longitude",
        *{f"era5_lag1_{feature}" for feature in MONTHLY_FEATURES},
        *{f"era5_roll3_{feature}" for feature in MONTHLY_FEATURES},
    }

    failures = {
        "monthly_columns": set(monthly.columns) != expected_monthly_columns,
        "forecast_columns": set(forecast.columns) != expected_forecast_columns,
        "grid_cell_count": grid_size != EXPECTED_GRID_CELL_COUNT,
        "source_month_count": source_month_count != EXPECTED_MONTH_COUNT,
        "forecast_month_count": forecast_month_count != expected_forecast_months,
        "monthly_row_count": len(monthly) != expected_monthly_rows,
        "forecast_row_count": len(forecast) != expected_forecast_rows,
        "monthly_duplicate_keys": summary["monthly_duplicate_key_count"] != 0,
        "forecast_duplicate_keys": summary["forecast_duplicate_key_count"] != 0,
        "monthly_nulls": summary["monthly_null_count"] != 0,
        "forecast_nulls": summary["forecast_null_count"] != 0,
        "monthly_infinite": summary["monthly_infinite_count"] != 0,
        "forecast_infinite": summary["forecast_infinite_count"] != 0,
        "source_period": summary["source_period"]
        != {"first": "2021-10", "last": "2026-04"},
        "forecast_period": summary["forecast_period"]
        != {"first": "2022-01", "last": "2026-05"},
        "fraction_below_zero": summary["minimum_surface_runoff_fraction"] < -1.0e-6,
        "fraction_above_one": summary["maximum_surface_runoff_fraction"] > 1.0 + 1.0e-6,
        "monthly_runoff_identity": summary["maximum_monthly_runoff_identity_error_mm"]
        > RUNOFF_IDENTITY_MONTHLY_ABS_TOLERANCE_MM,
    }
    failing = sorted(name for name, failed in failures.items() if failed)
    if failing:
        raise RuntimeError(
            f"Prepared output validation failed checks {failing}: {summary}"
        )
    return summary


def build_feature_schema() -> dict[str, Any]:
    monthly_features: list[dict[str, Any]] = []
    forecast_features: list[dict[str, Any]] = []
    for feature, reducer in ROLL3_REDUCERS.items():
        metadata = FEATURE_METADATA[feature]
        monthly_features.append(
            {
                "name": feature,
                "unit": metadata["unit"],
                "description": metadata["description"],
                "source_variables": metadata["source_variables"],
            }
        )
        forecast_features.extend(
            [
                {
                    "name": f"era5_lag1_{feature}",
                    "unit": metadata["unit"],
                    "description": f"Previous complete source month: {metadata['description']}",
                    "availability": "source month t-1 for prediction month t",
                },
                {
                    "name": f"era5_roll3_{feature}",
                    "unit": metadata["unit"],
                    "description": (
                        f"Trailing three complete source months ({reducer}): "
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
        "source_parts": {str(part): list(variables) for part, variables in PART_VARIABLES.items()},
        "deaccumulation_contract": {
            "current_month_first_00_excluded": True,
            "hour_01_uses_current_accumulation": True,
            "other_hours_use_current_minus_previous": True,
            "next_month_00_closes_current_month": True,
            "april_2026_boundary_timestamp": str(BOUNDARY_TIMESTAMP),
            "april_2026_boundary_expver": EXPECTED_BOUNDARY_EXPVER,
            "later_may_data_used": False,
        },
        "cleaning_rules": {
            "nonnegative_variables": sorted(NONNEGATIVE_VARIABLES),
            "nonnegative_clip_tolerance_m": NONNEGATIVE_CLIP_TOLERANCE_M,
            "nonnegative_values_below_tolerance": "hard failure",
            "tiny_negative_nonnegative_values": "clipped to zero and counted",
            "signed_flux_variables": sorted(SIGNED_FLUX_VARIABLES),
            "signed_flux_conversion": "multiply deaccumulated metres by -1000 and preserve sign",
            "active_hour_threshold_mm": ACTIVE_HOUR_THRESHOLD_MM,
            "runoff_identity_hourly_tolerance_m": RUNOFF_IDENTITY_ABS_TOLERANCE_M,
            "runoff_identity_monthly_tolerance_mm": RUNOFF_IDENTITY_MONTHLY_ABS_TOLERANCE_MM,
            "coordinates": "rounded to one decimal degree after exact-grid validation",
        },
        "rolling_24h": {
            "window_hours": 24,
            "window_endpoint_rule": "endpoint must lie in the source month",
            "antecedent_hours_from_previous_month": 23,
            "first_source_month": "uses only complete 24-hour windows available within October 2021",
        },
        "forecast_safety": {
            "prediction_month": "period_month",
            "lag1": "features from the immediately preceding complete calendar month",
            "roll3": "features from the three complete calendar months preceding prediction",
            "surface_runoff_fraction_roll3": "ratio of three-month surface-runoff sum to three-month total-runoff sum",
            "same_month_weather_included": False,
        },
        "monthly_features": monthly_features,
        "forecast_features": forecast_features,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare monthly and forecast-safe ERA5-Land CDS supplement features."
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--boundary-root", type=Path, default=DEFAULT_BOUNDARY_ROOT)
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
    boundary_root = args.boundary_root.expanduser().resolve()
    inspection_path = args.inspection_report.expanduser().resolve()
    processed_dir = args.processed_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    print(f"Validating inspection report: {inspection_path}")
    inspection = validate_inspection_report(inspection_path)
    expected_clip_counts = expected_clip_counts_from_inspection(inspection)

    monthly, transformations = prepare_monthly_grid(raw_root, boundary_root)
    observed_clip_counts = transformations["tiny_negative_clipped_count_by_variable"]
    if observed_clip_counts != expected_clip_counts:
        raise RuntimeError(
            "Prepared clipping counts differ from the frozen inspection counts, "
            f"expected={expected_clip_counts}, observed={observed_clip_counts}."
        )

    forecast = build_forecast_safe_table(monthly)
    validation = validate_outputs(monthly, forecast)

    monthly_path = (
        processed_dir / "era5_land_cds_supplement_monthly_grid.parquet"
    )
    forecast_path = (
        processed_dir
        / "era5_land_cds_supplement_forecast_safe_monthly_grid.parquet"
    )
    schema_path = output_dir / "era5_land_cds_supplement_feature_schema.json"
    audit_path = output_dir / "era5_land_cds_supplement_preparation_audit.json"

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
            "historical_raw_root": str(raw_root),
            "boundary_root": str(boundary_root),
            "source_month_count": EXPECTED_MONTH_COUNT,
            "historical_file_count": EXPECTED_MONTH_COUNT * 3,
            "boundary_file_count": 3,
            "inspection_report": str(inspection_path),
            "inspection_report_sha256": sha256_file(inspection_path),
            "inspection_status": inspection.get("status"),
            "inspection_checksums_verified": inspection.get("summary", {}).get(
                "checksums_verified"
            ),
        },
        "transformations": {
            **transformations,
            "expected_tiny_negative_clipped_count_by_variable": expected_clip_counts,
            "metres_to_millimetres": True,
            "signed_evaporation_direction_reversed": True,
            "forecast_lag_months": 1,
            "antecedent_window_months": 3,
            "april_boundary_timestamp": str(BOUNDARY_TIMESTAMP),
            "april_boundary_expver": EXPECTED_BOUNDARY_EXPVER,
            "later_may_data_used": False,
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
