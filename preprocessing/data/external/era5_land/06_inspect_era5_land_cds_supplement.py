#!/usr/bin/env python3
"""Audit the ERA5-Land CDS supplement and its April-closing boundary.

The inspector is read-only. It validates the 55 historical source months
(October 2021 through April 2026), the three-part variable contract, manifests
and checksums, hourly time axes, spatial-grid stability, expver provenance,
finite values, accumulation metadata, calendar-aware deaccumulation, and the
runoff identity

    runoff ~= surface_runoff + sub_surface_runoff.

The May 2026 extension is treated only as a boundary provider. For the current
release, exactly one timestamp is admissible: 2026-05-01 00:00 with expver
0001. Later May timestamps are inspected but never used to construct April
2026 hourly increments.

Outputs
-------
output/era5_land_cds_supplement_inspection.json
output/era5_land_cds_supplement_variable_stats.csv
"""

from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import xarray as xr


SCRIPT_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_ROOT = BASE_DIR / "raw" / "cds_supplement"
DEFAULT_BOUNDARY_ROOT = DEFAULT_RAW_ROOT / "extension_2026_05"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_START_MONTH = "2021-10"
DEFAULT_END_MONTH = "2026-04"
BOUNDARY_MONTH = "2026-05"
BOUNDARY_TIMESTAMP = np.datetime64("2026-05-01T00:00:00", "ns")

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

EXPECTED_MANIFEST_VARIABLES = [
    variable
    for part in sorted(PART_VARIABLES)
    for variable in PART_VARIABLES[part]
]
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

EXPECTED_HISTORICAL_EXPVER = {"0001"}
ALLOWED_BOUNDARY_FILE_EXPVER = {"0001", "0005"}
EXPECTED_BOUNDARY_EXPVER = "0001"
EXPECTED_LATITUDE_COUNT = 10
EXPECTED_LONGITUDE_COUNT = 15

# Inspection failure threshold only. Script 07 must freeze and document the
# actual clipping policy independently.
MATERIAL_NEGATIVE_THRESHOLD_M = -1.0e-6
RUNOFF_IDENTITY_ABS_TOLERANCE_M = 1.0e-6


@dataclass(frozen=True)
class LoadedPart:
    path: Path
    month_label: str
    part: int
    times: np.ndarray
    expver: np.ndarray
    latitudes: np.ndarray
    longitudes: np.ndarray
    variables: dict[str, np.ndarray]
    metadata: dict[str, dict[str, Any]]


@dataclass
class AggregateStats:
    count: int = 0
    finite_count: int = 0
    nan_count: int = 0
    infinite_count: int = 0
    negative_count: int = 0
    material_negative_count: int = 0
    zero_count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    total: float = 0.0
    total_squares: float = 0.0

    def update(self, values: np.ndarray, *, nonnegative: bool) -> None:
        numeric = np.asarray(values, dtype=np.float64)
        self.count += int(numeric.size)
        self.nan_count += int(np.count_nonzero(np.isnan(numeric)))
        self.infinite_count += int(np.count_nonzero(np.isinf(numeric)))
        finite = numeric[np.isfinite(numeric)]
        self.finite_count += int(finite.size)
        if finite.size == 0:
            return
        local_min = float(np.min(finite))
        local_max = float(np.max(finite))
        self.minimum = local_min if self.minimum is None else min(self.minimum, local_min)
        self.maximum = local_max if self.maximum is None else max(self.maximum, local_max)
        self.total += float(np.sum(finite, dtype=np.float64))
        self.total_squares += float(np.sum(np.square(finite), dtype=np.float64))
        self.zero_count += int(np.count_nonzero(finite == 0.0))
        if nonnegative:
            self.negative_count += int(np.count_nonzero(finite < 0.0))
            self.material_negative_count += int(
                np.count_nonzero(finite < MATERIAL_NEGATIVE_THRESHOLD_M)
            )

    def as_dict(self) -> dict[str, Any]:
        mean: float | None = None
        std: float | None = None
        if self.finite_count:
            mean = self.total / self.finite_count
            variance = max(self.total_squares / self.finite_count - mean * mean, 0.0)
            std = variance**0.5
        return {
            "count": self.count,
            "finite_count": self.finite_count,
            "nan_count": self.nan_count,
            "infinite_count": self.infinite_count,
            "negative_count": self.negative_count,
            "material_negative_count": self.material_negative_count,
            "zero_count": self.zero_count,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "mean": mean,
            "standard_deviation": std,
        }


def parse_month(value: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y-%m")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid month {value!r}; expected YYYY-MM."
        ) from exc


def next_month(month: datetime) -> datetime:
    if month.month == 12:
        return datetime(month.year + 1, 1, 1)
    return datetime(month.year, month.month + 1, 1)


def iter_months(start: datetime, end: datetime) -> Iterable[datetime]:
    current = start
    while current <= end:
        yield current
        current = next_month(current)


def expected_hours(month: datetime) -> int:
    return calendar.monthrange(month.year, month.month)[1] * 24


def expected_time_bounds(month: datetime) -> tuple[np.datetime64, np.datetime64]:
    first = np.datetime64(month.strftime("%Y-%m-01T00:00:00"), "ns")
    following = np.datetime64(
        next_month(month).strftime("%Y-%m-01T00:00:00"), "ns"
    )
    return first, following - np.timedelta64(1, "h")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_issue(
    report: dict[str, Any],
    severity: str,
    code: str,
    message: str,
    file: str | None = None,
) -> None:
    issue: dict[str, Any] = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if file is not None:
        issue["file"] = file
    report["issues"].append(issue)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def historical_path(raw_root: Path, month: datetime, part: int) -> Path:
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


def manifest_path(root: Path) -> Path:
    return root / "manifests" / "era5_land_cds_supplement_download_manifest.json"


def relative_label(path: Path, roots: tuple[Path, ...]) -> str:
    for root in roots:
        try:
            return str(path.relative_to(root))
        except ValueError:
            pass
    return str(path)


def read_manifest(path: Path, report: dict[str, Any], label: str) -> dict[str, Any]:
    if not path.exists():
        add_issue(report, "ERROR", "MANIFEST_MISSING", f"Missing {label} manifest: {path}")
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        add_issue(
            report,
            "ERROR",
            "MANIFEST_INVALID",
            f"Cannot read {label} manifest: {exc}",
            str(path),
        )
        return {}
    if not isinstance(value, dict):
        add_issue(
            report,
            "ERROR",
            "MANIFEST_INVALID",
            f"{label} manifest root is not an object.",
            str(path),
        )
        return {}
    return value


def verify_manifest_contract(
    manifest: dict[str, Any],
    *,
    label: str,
    start: str,
    end: str,
    month_count: int,
    report: dict[str, Any],
) -> None:
    if not manifest:
        return
    if manifest.get("status") != "PASS":
        add_issue(
            report,
            "ERROR",
            "MANIFEST_STATUS",
            f"{label} manifest status is {manifest.get('status')!r}, expected 'PASS'.",
        )
    if manifest.get("variables") != EXPECTED_MANIFEST_VARIABLES:
        add_issue(
            report,
            "ERROR",
            "MANIFEST_VARIABLES",
            f"{label} manifest variables do not match the frozen contract.",
        )
    expected = {
        "start_month": start,
        "end_month": end,
        "month_count": month_count,
    }
    coverage = manifest.get("coverage")
    observed = (
        {key: coverage.get(key) for key in expected}
        if isinstance(coverage, dict)
        else None
    )
    if observed != expected:
        add_issue(
            report,
            "ERROR",
            "MANIFEST_COVERAGE",
            f"{label} manifest coverage {observed} != {expected}.",
        )


def verify_manifest_file(
    *,
    path: Path,
    month_label: str,
    part: int,
    manifest: dict[str, Any],
    skip_checksums: bool,
    report: dict[str, Any],
    file_label: str,
) -> dict[str, Any]:
    result = {
        "entry_found": False,
        "size_verified": False,
        "checksum_verified": False,
    }
    if not manifest:
        return result
    entries = manifest.get("files")
    if not isinstance(entries, dict):
        add_issue(report, "ERROR", "MANIFEST_FILES", "Manifest files field is invalid.")
        return result
    key = f"{month_label}/part{part}"
    entry = entries.get(key)
    if not isinstance(entry, dict):
        add_issue(
            report,
            "ERROR",
            "MANIFEST_FILE_MISSING",
            f"Manifest entry {key!r} is missing.",
            file_label,
        )
        return result
    result["entry_found"] = True
    if entry.get("bytes") == path.stat().st_size:
        result["size_verified"] = True
    else:
        add_issue(report, "ERROR", "SIZE_MISMATCH", "File size differs from manifest.", file_label)
    if skip_checksums:
        return result
    actual = sha256_file(path)
    result["sha256"] = actual
    if actual == entry.get("sha256"):
        result["checksum_verified"] = True
    else:
        add_issue(report, "ERROR", "CHECKSUM_MISMATCH", "SHA-256 differs from manifest.", file_label)
    return result


def coordinate_name(dataset: xr.Dataset, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in dataset.coords or candidate in dataset.dims:
            return candidate
    return None


def resolve_variables(
    dataset: xr.Dataset,
    part: int,
    report: dict[str, Any],
    file_label: str,
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for canonical in PART_VARIABLES[part]:
        matches = [
            alias
            for alias in VARIABLE_ALIASES[canonical]
            if alias in dataset.data_vars
        ]
        if len(matches) != 1:
            add_issue(
                report,
                "ERROR",
                "VARIABLE_RESOLUTION",
                f"{canonical!r} resolved to {matches}; expected exactly one alias.",
                file_label,
            )
        else:
            resolved[canonical] = matches[0]
    recognized = {
        alias
        for canonical in PART_VARIABLES[part]
        for alias in VARIABLE_ALIASES[canonical]
    }
    unexpected = sorted(set(dataset.data_vars) - recognized)
    if unexpected:
        add_issue(
            report,
            "WARNING",
            "VARIABLES_UNEXPECTED",
            f"Unexpected data variables: {unexpected}.",
            file_label,
        )
    return resolved


def expand_expver(
    dataset: xr.Dataset,
    time_count: int,
    report: dict[str, Any],
    file_label: str,
) -> np.ndarray:
    if "expver" not in dataset.coords and "expver" not in dataset.variables:
        add_issue(report, "ERROR", "EXPVER_MISSING", "Missing expver coordinate.", file_label)
        return np.full(time_count, "", dtype="U4")
    raw = np.asarray(dataset["expver"].values).astype(str).reshape(-1)
    if raw.size == 1:
        return np.repeat(raw, time_count)
    if raw.size != time_count:
        add_issue(
            report,
            "ERROR",
            "EXPVER_SHAPE",
            f"expver has {raw.size} values for {time_count} timestamps.",
            file_label,
        )
        return np.resize(raw, time_count)
    return raw


def numeric_stats(values: np.ndarray, *, nonnegative: bool) -> dict[str, Any]:
    numeric = np.asarray(values, dtype=np.float64)
    finite = numeric[np.isfinite(numeric)]
    result: dict[str, Any] = {
        "count": int(numeric.size),
        "finite_count": int(finite.size),
        "nan_count": int(np.count_nonzero(np.isnan(numeric))),
        "infinite_count": int(np.count_nonzero(np.isinf(numeric))),
        "negative_count": 0,
        "material_negative_count": 0,
        "zero_count": 0,
        "minimum": None,
        "p001": None,
        "p01": None,
        "median": None,
        "p99": None,
        "p999": None,
        "maximum": None,
        "mean": None,
        "standard_deviation": None,
    }
    if finite.size == 0:
        return result
    result.update(
        {
            "zero_count": int(np.count_nonzero(finite == 0.0)),
            "minimum": float(np.min(finite)),
            "p001": float(np.quantile(finite, 0.001)),
            "p01": float(np.quantile(finite, 0.01)),
            "median": float(np.median(finite)),
            "p99": float(np.quantile(finite, 0.99)),
            "p999": float(np.quantile(finite, 0.999)),
            "maximum": float(np.max(finite)),
            "mean": float(np.mean(finite)),
            "standard_deviation": float(np.std(finite)),
        }
    )
    if nonnegative:
        result["negative_count"] = int(np.count_nonzero(finite < 0.0))
        result["material_negative_count"] = int(
            np.count_nonzero(finite < MATERIAL_NEGATIVE_THRESHOLD_M)
        )
    return result


def csv_row(
    *,
    scope: str,
    month: str,
    part: int,
    file: str,
    canonical_variable: str,
    stored_variable: str,
    domain: str,
    units: str,
    stats: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "scope": scope,
        "month": month,
        "part": part,
        "file": file,
        "canonical_variable": canonical_variable,
        "stored_variable": stored_variable,
        "domain": domain,
        "units": units,
        **stats,
    }


def validate_grid(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    reference: dict[str, np.ndarray],
    report: dict[str, Any],
    file_label: str,
) -> None:
    if latitudes.size != EXPECTED_LATITUDE_COUNT:
        add_issue(
            report,
            "ERROR",
            "LATITUDE_COUNT",
            f"Found {latitudes.size} latitudes; expected {EXPECTED_LATITUDE_COUNT}.",
            file_label,
        )
    if longitudes.size != EXPECTED_LONGITUDE_COUNT:
        add_issue(
            report,
            "ERROR",
            "LONGITUDE_COUNT",
            f"Found {longitudes.size} longitudes; expected {EXPECTED_LONGITUDE_COUNT}.",
            file_label,
        )
    for name, values in (("latitude", latitudes), ("longitude", longitudes)):
        if values.size > 1:
            differences = np.diff(values)
            if not (np.all(differences > 0.0) or np.all(differences < 0.0)):
                add_issue(
                    report,
                    "ERROR",
                    "COORDINATE_NOT_MONOTONIC",
                    f"{name} is not strictly monotonic.",
                    file_label,
                )
        if name not in reference:
            reference[name] = values.copy()
        elif not np.array_equal(values, reference[name]):
            add_issue(
                report,
                "ERROR",
                "COORDINATE_CHANGED",
                f"{name} differs from the reference grid.",
                file_label,
            )


def load_part(
    *,
    path: Path,
    month: datetime,
    part: int,
    scope: str,
    roots: tuple[Path, ...],
    manifest: dict[str, Any],
    skip_checksums: bool,
    expected_expver: set[str] | None,
    allowed_expver: set[str] | None,
    report: dict[str, Any],
    reference_grid: dict[str, np.ndarray],
) -> tuple[LoadedPart | None, dict[str, Any], list[dict[str, Any]]]:
    month_label = month.strftime("%Y-%m")
    file_label = relative_label(path, roots)
    file_report: dict[str, Any] = {
        "scope": scope,
        "month": month_label,
        "part": part,
        "path": file_label,
        "exists": path.exists(),
        "variables": {},
    }
    rows: list[dict[str, Any]] = []
    if not path.exists():
        add_issue(report, "ERROR", "FILE_MISSING", f"Missing file: {path}", file_label)
        return None, file_report, rows

    file_report["bytes"] = path.stat().st_size
    file_report["manifest"] = verify_manifest_file(
        path=path,
        month_label=month_label,
        part=part,
        manifest=manifest,
        skip_checksums=skip_checksums,
        report=report,
        file_label=file_label,
    )

    try:
        with xr.open_dataset(path, engine="h5netcdf") as dataset:
            time_name = coordinate_name(dataset, ("valid_time", "time"))
            lat_name = coordinate_name(dataset, ("latitude", "lat"))
            lon_name = coordinate_name(dataset, ("longitude", "lon"))
            if time_name is None or lat_name is None or lon_name is None:
                add_issue(
                    report,
                    "ERROR",
                    "COORDINATES_MISSING",
                    "Missing time, latitude, or longitude coordinate.",
                    file_label,
                )
                return None, file_report, rows

            times = np.asarray(dataset[time_name].values).astype("datetime64[ns]")
            latitudes = np.asarray(dataset[lat_name].values, dtype=np.float64)
            longitudes = np.asarray(dataset[lon_name].values, dtype=np.float64)
            expver = expand_expver(dataset, int(times.size), report, file_label)
            wanted_count = expected_hours(month)
            wanted_first, wanted_last = expected_time_bounds(month)
            non_hourly = int(
                np.count_nonzero(np.diff(times) != np.timedelta64(1, "h"))
            ) if times.size > 1 else 0
            file_report["time"] = {
                "count": int(times.size),
                "first": str(times[0]) if times.size else None,
                "last": str(times[-1]) if times.size else None,
                "expected_count": wanted_count,
                "expected_first": str(wanted_first),
                "expected_last": str(wanted_last),
                "non_hourly_steps": non_hourly,
            }
            if times.size != wanted_count:
                add_issue(report, "ERROR", "TIME_COUNT", f"Found {times.size}; expected {wanted_count} hours.", file_label)
            if times.size and (times[0] != wanted_first or times[-1] != wanted_last):
                add_issue(report, "ERROR", "TIME_BOUNDS", f"Unexpected time bounds {times[0]} to {times[-1]}.", file_label)
            if np.any(np.isnat(times)):
                add_issue(report, "ERROR", "TIME_NAT", "Time axis contains NaT.", file_label)
            if non_hourly:
                add_issue(report, "ERROR", "TIME_NOT_HOURLY", f"Found {non_hourly} invalid steps.", file_label)

            unique_expver = sorted(set(expver.tolist()))
            file_report["expver"] = {
                "unique": unique_expver,
                "counts": {
                    value: int(np.count_nonzero(expver == value))
                    for value in unique_expver
                },
                "first": str(expver[0]) if expver.size else None,
                "last": str(expver[-1]) if expver.size else None,
            }
            observed = set(unique_expver)
            if expected_expver is not None and observed != expected_expver:
                add_issue(report, "ERROR", "EXPVER_CONTRACT", f"Found {sorted(observed)}; expected {sorted(expected_expver)}.", file_label)
            if allowed_expver is not None and not observed.issubset(allowed_expver):
                add_issue(report, "ERROR", "EXPVER_UNEXPECTED", f"Found {sorted(observed)} outside {sorted(allowed_expver)}.", file_label)

            validate_grid(latitudes, longitudes, reference_grid, report, file_label)
            resolved = resolve_variables(dataset, part, report, file_label)
            loaded_variables: dict[str, np.ndarray] = {}
            metadata: dict[str, dict[str, Any]] = {}
            for canonical in PART_VARIABLES[part]:
                stored = resolved.get(canonical)
                if stored is None:
                    continue
                array = dataset[stored]
                required_dims = {time_name, lat_name, lon_name}
                if set(array.dims) != required_dims:
                    add_issue(report, "ERROR", "VARIABLE_DIMENSIONS", f"{stored} has dimensions {array.dims}.", file_label)
                ordered = array.transpose(time_name, lat_name, lon_name)
                values = np.asarray(ordered.values, dtype=np.float64)
                loaded_variables[canonical] = values
                units = str(array.attrs.get("units", ""))
                step_type = str(array.attrs.get("GRIB_stepType", ""))
                meta = {
                    "stored_name": stored,
                    "dtype": str(array.dtype),
                    "dimensions": list(array.dims),
                    "units": units,
                    "long_name": str(array.attrs.get("long_name", "")),
                    "standard_name": str(array.attrs.get("standard_name", "")),
                    "grib_short_name": str(array.attrs.get("GRIB_shortName", "")),
                    "grib_step_type": step_type,
                }
                metadata[canonical] = meta
                stats = numeric_stats(values, nonnegative=canonical in NONNEGATIVE_VARIABLES)
                file_report["variables"][canonical] = {
                    **meta,
                    "raw_accumulation_statistics": stats,
                }
                rows.append(
                    csv_row(
                        scope=scope,
                        month=month_label,
                        part=part,
                        file=file_label,
                        canonical_variable=canonical,
                        stored_variable=stored,
                        domain="raw_accumulation",
                        units=units,
                        stats=stats,
                    )
                )
                if stats["finite_count"] != stats["count"]:
                    add_issue(report, "ERROR", "VARIABLE_NONFINITE", f"{canonical} contains non-finite values.", file_label)
                if not units:
                    add_issue(report, "WARNING", "UNITS_MISSING", f"{canonical} has no units.", file_label)
                if step_type != "accum":
                    add_issue(report, "ERROR", "STEP_TYPE", f"{canonical} step type is {step_type!r}, expected 'accum'.", file_label)

            if set(loaded_variables) != set(PART_VARIABLES[part]):
                add_issue(report, "ERROR", "VARIABLE_CONTRACT", f"Loaded {sorted(loaded_variables)}; expected {sorted(PART_VARIABLES[part])}.", file_label)
                return None, file_report, rows

            return (
                LoadedPart(
                    path=path,
                    month_label=month_label,
                    part=part,
                    times=times,
                    expver=expver,
                    latitudes=latitudes,
                    longitudes=longitudes,
                    variables=loaded_variables,
                    metadata=metadata,
                ),
                file_report,
                rows,
            )
    except Exception as exc:
        add_issue(report, "ERROR", "FILE_OPEN_FAILED", f"{type(exc).__name__}: {exc}", file_label)
        return None, file_report, rows


def check_parts_aligned(parts: Mapping[int, LoadedPart], report: dict[str, Any], month_label: str) -> None:
    if not parts:
        return
    reference = parts[min(parts)]
    for number, observed in sorted(parts.items()):
        checks = {
            "PART_TIME_MISMATCH": np.array_equal(observed.times, reference.times),
            "PART_EXPVER_MISMATCH": np.array_equal(observed.expver, reference.expver),
            "PART_LATITUDE_MISMATCH": np.array_equal(observed.latitudes, reference.latitudes),
            "PART_LONGITUDE_MISMATCH": np.array_equal(observed.longitudes, reference.longitudes),
        }
        for code, passed in checks.items():
            if not passed:
                add_issue(report, "ERROR", code, f"{month_label} part{number} differs from part{reference.part}.", str(observed.path))


def deaccumulate_calendar_month(
    *,
    current_times: np.ndarray,
    current_values: np.ndarray,
    boundary_time: np.datetime64,
    boundary_values: np.ndarray,
    month: datetime,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct one increment for every calendar hour in ``month``."""

    if current_values.shape[0] != current_times.size:
        raise ValueError("Current values and timestamps have different lengths.")
    if boundary_values.shape != current_values.shape[1:]:
        raise ValueError("Boundary spatial shape differs from current month.")

    sequence = np.concatenate([current_values, boundary_values[np.newaxis, ...]], axis=0)
    target_times = np.concatenate(
        [current_times[1:], np.asarray([boundary_time], dtype="datetime64[ns]")]
    )
    current_at_target = sequence[1:]
    previous_at_target = sequence[:-1]
    increments = current_at_target - previous_at_target

    # ERA5-Land daily accumulations restart at 01:00. At that timestamp the
    # accumulated value already equals the 00:00-01:00 hourly increment.
    restart = pd.DatetimeIndex(target_times).hour.to_numpy() == 1
    increments[restart] = current_at_target[restart]

    wanted_count = expected_hours(month)
    expected_first = np.datetime64(month.strftime("%Y-%m-01T01:00:00"), "ns")
    expected_last = np.datetime64(next_month(month).strftime("%Y-%m-01T00:00:00"), "ns")
    if increments.shape[0] != wanted_count:
        raise ValueError(f"Produced {increments.shape[0]} increments; expected {wanted_count}.")
    if target_times[0] != expected_first or target_times[-1] != expected_last:
        raise ValueError(f"Unexpected increment span {target_times[0]} to {target_times[-1]}.")
    if np.any(np.diff(target_times) != np.timedelta64(1, "h")):
        raise ValueError("Increment timestamps are not exactly hourly.")
    return target_times, increments


def boundary_slice(
    loaded: LoadedPart,
    report: dict[str, Any],
) -> tuple[np.datetime64, str, dict[str, np.ndarray]] | None:
    matches = np.flatnonzero(loaded.times == BOUNDARY_TIMESTAMP)
    if matches.size != 1:
        add_issue(report, "ERROR", "BOUNDARY_TIMESTAMP", f"{loaded.path} contains {matches.size} matching boundary timestamps.", str(loaded.path))
        return None
    index = int(matches[0])
    expver = str(loaded.expver[index])
    if expver != EXPECTED_BOUNDARY_EXPVER:
        add_issue(report, "ERROR", "BOUNDARY_EXPVER", f"Boundary expver is {expver!r}; expected '0001'.", str(loaded.path))
    values = {name: array[index].copy() for name, array in loaded.variables.items()}
    return loaded.times[index], expver, values


def runoff_identity(
    arrays: Mapping[str, np.ndarray],
    *,
    domain: str,
    month_label: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    required = {"runoff", "surface_runoff", "sub_surface_runoff"}
    if not required.issubset(arrays):
        add_issue(report, "ERROR", "RUNOFF_IDENTITY_INPUTS", f"Missing runoff inputs for {month_label} {domain}.")
        return {}
    residual = arrays["runoff"] - arrays["surface_runoff"] - arrays["sub_surface_runoff"]
    finite = residual[np.isfinite(residual)]
    if finite.size == 0:
        add_issue(report, "ERROR", "RUNOFF_IDENTITY_NONFINITE", f"No finite runoff residual for {month_label} {domain}.")
        return {}
    maximum = float(np.max(np.abs(finite)))
    result = {
        "count": int(residual.size),
        "finite_count": int(finite.size),
        "maximum_absolute_error_m": maximum,
        "mean_absolute_error_m": float(np.mean(np.abs(finite))),
        "tolerance_m": RUNOFF_IDENTITY_ABS_TOLERANCE_M,
        "within_tolerance": maximum <= RUNOFF_IDENTITY_ABS_TOLERANCE_M,
    }
    if not result["within_tolerance"]:
        add_issue(report, "ERROR", "RUNOFF_IDENTITY", f"{month_label} {domain} max residual {maximum:.12g} m exceeds tolerance.")
    return result


def write_outputs(
    output_dir: Path,
    report: dict[str, Any],
    rows: list[dict[str, Any]],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "era5_land_cds_supplement_inspection.json"
    csv_path = output_dir / "era5_land_cds_supplement_variable_stats.csv"
    write_json_atomic(json_path, report)
    fields = [
        "scope",
        "month",
        "part",
        "file",
        "canonical_variable",
        "stored_variable",
        "domain",
        "units",
        "count",
        "finite_count",
        "nan_count",
        "infinite_count",
        "negative_count",
        "material_negative_count",
        "zero_count",
        "minimum",
        "p001",
        "p01",
        "median",
        "p99",
        "p999",
        "maximum",
        "mean",
        "standard_deviation",
    ]
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    return json_path, csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--boundary-root", type=Path, default=DEFAULT_BOUNDARY_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start-month", type=parse_month, default=parse_month(DEFAULT_START_MONTH))
    parser.add_argument("--end-month", type=parse_month, default=parse_month(DEFAULT_END_MONTH))
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Skip SHA-256 recomputation for a faster development audit.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    raw_root = args.raw_root.expanduser().resolve()
    boundary_root = args.boundary_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    start: datetime = args.start_month
    end: datetime = args.end_month

    if start.strftime("%Y-%m") != DEFAULT_START_MONTH:
        raise SystemExit(f"This release requires --start-month {DEFAULT_START_MONTH}.")
    if end.strftime("%Y-%m") != DEFAULT_END_MONTH:
        raise SystemExit(f"This release requires --end-month {DEFAULT_END_MONTH}.")

    months = list(iter_months(start, end))
    expected_historical_files = len(months) * len(PART_VARIABLES)
    report: dict[str, Any] = {
        "report_schema_version": "1.0",
        "script": {
            "name": Path(__file__).name,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__)),
            "python": sys.version,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "RUNNING",
        "historical_raw_root": str(raw_root),
        "boundary_root": str(boundary_root),
        "requested_period": {
            "start_month": DEFAULT_START_MONTH,
            "end_month": DEFAULT_END_MONTH,
            "month_count": len(months),
        },
        "contract": {
            "parts": {str(key): list(value) for key, value in PART_VARIABLES.items()},
            "historical_expver": sorted(EXPECTED_HISTORICAL_EXPVER),
            "allowed_boundary_file_expver": sorted(ALLOWED_BOUNDARY_FILE_EXPVER),
            "boundary_timestamp": str(BOUNDARY_TIMESTAMP),
            "boundary_expver": EXPECTED_BOUNDARY_EXPVER,
            "later_may_data_used": False,
            "material_negative_threshold_m": MATERIAL_NEGATIVE_THRESHOLD_M,
            "runoff_identity_tolerance_m": RUNOFF_IDENTITY_ABS_TOLERANCE_M,
            "deaccumulation": {
                "current_month_first_00_excluded": True,
                "hour_01_uses_current_accumulation": True,
                "other_hours_use_current_minus_previous": True,
                "next_month_00_closes_current_month": True,
            },
        },
        "coverage": {},
        "boundary_provider": {},
        "months": [],
        "issues": [],
    }

    historical_manifest_path = manifest_path(raw_root)
    boundary_manifest_path = manifest_path(boundary_root)
    historical_manifest = read_manifest(historical_manifest_path, report, "historical")
    boundary_manifest = read_manifest(boundary_manifest_path, report, "boundary")
    report["manifests"] = {
        "historical": str(historical_manifest_path),
        "boundary": str(boundary_manifest_path),
    }
    verify_manifest_contract(
        historical_manifest,
        label="historical",
        start=DEFAULT_START_MONTH,
        end=DEFAULT_END_MONTH,
        month_count=len(months),
        report=report,
    )
    verify_manifest_contract(
        boundary_manifest,
        label="boundary",
        start=BOUNDARY_MONTH,
        end=BOUNDARY_MONTH,
        month_count=1,
        report=report,
    )

    expected_paths = {
        historical_path(raw_root, month, part)
        for month in months
        for part in PART_VARIABLES
    }
    discovered_paths = set(
        raw_root.glob("year=*/month=*/era5_land_cds_supplement_*_part[123].nc")
    )
    missing = sorted(str(path) for path in expected_paths - discovered_paths)
    extra = sorted(str(path) for path in discovered_paths - expected_paths)
    report["coverage"] = {
        "expected_historical_file_count": expected_historical_files,
        "discovered_historical_file_count": len(discovered_paths),
        "missing_files": missing,
        "extra_files": extra,
    }
    if missing:
        add_issue(report, "ERROR", "FILES_MISSING", f"Missing {len(missing)} historical files.")
    if extra:
        add_issue(report, "WARNING", "FILES_EXTRA", f"Found {len(extra)} extra historical files.")

    reference_grid: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    historical: dict[str, dict[int, LoadedPart]] = {}
    report_by_month: dict[str, dict[str, Any]] = {}

    for index, month in enumerate(months, start=1):
        label = month.strftime("%Y-%m")
        print(f"[{index}/{len(months)}] Inspecting {label}", flush=True)
        month_parts: dict[int, LoadedPart] = {}
        month_report: dict[str, Any] = {
            "month": label,
            "files": [],
            "deaccumulation": {},
            "runoff_identity": {},
        }
        for part in sorted(PART_VARIABLES):
            loaded, file_report, file_rows = load_part(
                path=historical_path(raw_root, month, part),
                month=month,
                part=part,
                scope="historical",
                roots=(raw_root, boundary_root),
                manifest=historical_manifest,
                skip_checksums=args.skip_checksums,
                expected_expver=EXPECTED_HISTORICAL_EXPVER,
                allowed_expver=None,
                report=report,
                reference_grid=reference_grid,
            )
            month_report["files"].append(file_report)
            rows.extend(file_rows)
            if loaded is not None:
                month_parts[part] = loaded
        check_parts_aligned(month_parts, report, label)
        historical[label] = month_parts
        report["months"].append(month_report)
        report_by_month[label] = month_report

    print("Inspecting May 2026 boundary provider", flush=True)
    boundary_month = parse_month(BOUNDARY_MONTH)
    boundary_parts: dict[int, LoadedPart] = {}
    boundary_file_reports: list[dict[str, Any]] = []
    for part in sorted(PART_VARIABLES):
        loaded, file_report, file_rows = load_part(
            path=boundary_path(boundary_root, part),
            month=boundary_month,
            part=part,
            scope="boundary_provider",
            roots=(boundary_root, raw_root),
            manifest=boundary_manifest,
            skip_checksums=args.skip_checksums,
            expected_expver=None,
            allowed_expver=ALLOWED_BOUNDARY_FILE_EXPVER,
            report=report,
            reference_grid=reference_grid,
        )
        boundary_file_reports.append(file_report)
        rows.extend(file_rows)
        if loaded is not None:
            boundary_parts[part] = loaded
    check_parts_aligned(boundary_parts, report, BOUNDARY_MONTH)

    boundary_slices: dict[int, tuple[np.datetime64, str, dict[str, np.ndarray]]] = {}
    for part, loaded in sorted(boundary_parts.items()):
        value = boundary_slice(loaded, report)
        if value is not None:
            boundary_slices[part] = value
    later_expver = sorted(
        {
            str(value)
            for loaded in boundary_parts.values()
            for value in loaded.expver[1:]
        }
    )
    report["boundary_provider"] = {
        "files": boundary_file_reports,
        "timestamp": str(BOUNDARY_TIMESTAMP),
        "expver_by_part": {
            str(part): expver
            for part, (_, expver, _) in boundary_slices.items()
        },
        "later_may_expver_values": later_expver,
        "later_may_timestamps_used": False,
        "usage": "Only May 1 at 00:00 closes April 2026.",
    }

    aggregate = {name: AggregateStats() for name in VARIABLE_ALIASES}
    max_raw_identity = 0.0
    max_increment_identity = 0.0

    for month in months:
        label = month.strftime("%Y-%m")
        current_parts = historical.get(label, {})
        month_report = report_by_month[label]
        if len(current_parts) != len(PART_VARIABLES):
            add_issue(report, "ERROR", "MONTH_INCOMPLETE", f"Cannot deaccumulate {label}; parts={sorted(current_parts)}.")
            continue

        following = next_month(month)
        following_label = following.strftime("%Y-%m")
        if following <= end:
            next_parts = historical.get(following_label, {})
            boundaries = {
                part: (
                    loaded.times[0],
                    str(loaded.expver[0]),
                    {name: values[0].copy() for name, values in loaded.variables.items()},
                )
                for part, loaded in next_parts.items()
                if loaded.times.size
            }
        else:
            boundaries = boundary_slices
        if len(boundaries) != len(PART_VARIABLES):
            add_issue(report, "ERROR", "BOUNDARY_INCOMPLETE", f"Cannot deaccumulate {label}; boundary parts={sorted(boundaries)}.")
            continue

        raw_arrays: dict[str, np.ndarray] = {}
        increment_arrays: dict[str, np.ndarray] = {}
        time_reference: np.ndarray | None = None
        for part, current in sorted(current_parts.items()):
            boundary_time, boundary_expver, boundary_values = boundaries[part]
            expected_boundary_time = np.datetime64(
                following.strftime("%Y-%m-01T00:00:00"), "ns"
            )
            if boundary_time != expected_boundary_time:
                add_issue(report, "ERROR", "BOUNDARY_TIME", f"{label} part{part} boundary is {boundary_time}; expected {expected_boundary_time}.")
            if boundary_expver != "0001":
                add_issue(report, "ERROR", "BOUNDARY_EXPVER", f"{label} part{part} boundary expver is {boundary_expver!r}.")

            for variable, current_values in current.variables.items():
                raw_arrays[variable] = current_values
                try:
                    increment_times, increments = deaccumulate_calendar_month(
                        current_times=current.times,
                        current_values=current_values,
                        boundary_time=boundary_time,
                        boundary_values=boundary_values[variable],
                        month=month,
                    )
                except Exception as exc:
                    add_issue(report, "ERROR", "DEACCUMULATION_FAILED", f"{label} {variable}: {type(exc).__name__}: {exc}", str(current.path))
                    continue
                if time_reference is None:
                    time_reference = increment_times
                elif not np.array_equal(increment_times, time_reference):
                    add_issue(report, "ERROR", "INCREMENT_TIME_MISMATCH", f"{label} {variable} increment times differ.")
                increment_arrays[variable] = increments
                nonnegative = variable in NONNEGATIVE_VARIABLES
                stats = numeric_stats(increments, nonnegative=nonnegative)
                aggregate[variable].update(increments, nonnegative=nonnegative)
                meta = current.metadata[variable]
                rows.append(
                    csv_row(
                        scope="historical",
                        month=label,
                        part=part,
                        file=relative_label(current.path, (raw_root, boundary_root)),
                        canonical_variable=variable,
                        stored_variable=str(meta["stored_name"]),
                        domain="hourly_increment",
                        units=str(meta["units"]),
                        stats=stats,
                    )
                )
                month_report["deaccumulation"][variable] = {
                    "part": part,
                    "increment_count": int(increment_times.size),
                    "first_increment_end": str(increment_times[0]),
                    "last_increment_end": str(increment_times[-1]),
                    "boundary_timestamp": str(boundary_time),
                    "boundary_expver": boundary_expver,
                    "statistics": stats,
                }
                if stats["finite_count"] != stats["count"]:
                    add_issue(report, "ERROR", "INCREMENT_NONFINITE", f"{label} {variable} contains non-finite increments.")
                if nonnegative and stats["material_negative_count"]:
                    add_issue(report, "ERROR", "MATERIAL_NEGATIVE_INCREMENT", f"{label} {variable} has {stats['material_negative_count']} increments below {MATERIAL_NEGATIVE_THRESHOLD_M} m.")

        raw_result = runoff_identity(raw_arrays, domain="raw_accumulation", month_label=label, report=report)
        increment_result = runoff_identity(increment_arrays, domain="hourly_increment", month_label=label, report=report)
        month_report["runoff_identity"] = {
            "raw_accumulation": raw_result,
            "hourly_increment": increment_result,
        }
        if raw_result:
            max_raw_identity = max(max_raw_identity, float(raw_result["maximum_absolute_error_m"]))
        if increment_result:
            max_increment_identity = max(max_increment_identity, float(increment_result["maximum_absolute_error_m"]))
        if time_reference is not None:
            month_report["deaccumulation_contract"] = {
                "expected_increment_count": expected_hours(month),
                "observed_increment_count": int(time_reference.size),
                "first_increment_end": str(time_reference[0]),
                "last_increment_end": str(time_reference[-1]),
                "complete_calendar_month": time_reference.size == expected_hours(month),
            }

    aggregate_dict = {name: stats.as_dict() for name, stats in aggregate.items()}
    observed_nonnegative_minimum = min(
        (
            stats["minimum"]
            for name, stats in aggregate_dict.items()
            if name in NONNEGATIVE_VARIABLES and stats["minimum"] is not None
        ),
        default=None,
    )
    tiny_negative_count = sum(
        stats["negative_count"] - stats["material_negative_count"]
        for name, stats in aggregate_dict.items()
        if name in NONNEGATIVE_VARIABLES
    )
    material_negative_count = sum(
        stats["material_negative_count"]
        for name, stats in aggregate_dict.items()
        if name in NONNEGATIVE_VARIABLES
    )

    errors = sum(issue["severity"] == "ERROR" for issue in report["issues"])
    warnings = sum(issue["severity"] == "WARNING" for issue in report["issues"])
    report["deaccumulation_summary"] = {
        "aggregate_hourly_increment_statistics": aggregate_dict,
        "nonnegative_variables": sorted(NONNEGATIVE_VARIABLES),
        "signed_flux_variables": sorted(SIGNED_FLUX_VARIABLES),
        "observed_nonnegative_minimum_m": observed_nonnegative_minimum,
        "tiny_negative_increment_count": tiny_negative_count,
        "material_negative_increment_count": material_negative_count,
        "inspection_material_negative_threshold_m": MATERIAL_NEGATIVE_THRESHOLD_M,
        "maximum_raw_runoff_identity_error_m": max_raw_identity,
        "maximum_hourly_increment_runoff_identity_error_m": max_increment_identity,
        "preparation_policy_note": (
            "Script 07 must freeze its clipping tolerance explicitly and record "
            "every clipped nonnegative increment."
        ),
    }
    report["summary"] = {
        "historical_months_expected": len(months),
        "historical_files_expected": expected_historical_files,
        "historical_files_inspected": sum(len(item["files"]) for item in report["months"]),
        "boundary_files_expected": len(PART_VARIABLES),
        "boundary_files_inspected": len(boundary_file_reports),
        "variable_stat_rows": len(rows),
        "checksums_verified": not args.skip_checksums,
        "boundary_timestamp_verified": (
            len(boundary_slices) == len(PART_VARIABLES)
            and all(
                timestamp == BOUNDARY_TIMESTAMP and expver == EXPECTED_BOUNDARY_EXPVER
                for timestamp, expver, _ in boundary_slices.values()
            )
        ),
        "later_may_data_used": False,
        "error_count": errors,
        "warning_count": warnings,
    }
    report["status"] = "FAIL" if errors else ("PASS_WITH_WARNINGS" if warnings else "PASS")

    json_path, csv_path = write_outputs(output_dir, report, rows)
    print(f"Status: {report['status']} ({errors} errors, {warnings} warnings)", flush=True)
    print(f"JSON report: {json_path}", flush=True)
    print(f"CSV statistics: {csv_path}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
