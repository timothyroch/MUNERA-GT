#!/usr/bin/env python3
"""Audit the downloaded ERA5-Land ARCO monthly NetCDF archive.

The inspector is read-only. It validates coverage, hourly time axes, variables,
coordinates, finite values, broad physical ranges, and manifest checksums. It
writes a JSON audit plus a flat CSV of per-file/per-variable statistics.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import xarray as xr


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_ROOT = BASE_DIR / "raw" / "arco"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_START_MONTH = "2021-10"
DEFAULT_END_MONTH = "2026-04"
FILE_PATTERN = re.compile(r"era5_land_arco_(\d{4})_(\d{2})\.nc$")

EXPECTED_VARIABLES = (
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

# Deliberately broad sanity bounds. They detect corruption or unit mistakes,
# not rare-but-valid meteorological extremes.
PHYSICAL_BOUNDS = {
    "2m_temperature": (180.0, 340.0),
    "2m_dewpoint_temperature": (170.0, 340.0),
    "soil_temperature_level_1": (180.0, 340.0),
    "soil_temperature_level_2": (180.0, 340.0),
    "volumetric_soil_water_layer_1": (-0.01, 1.01),
    "volumetric_soil_water_layer_2": (-0.01, 1.01),
    "volumetric_soil_water_layer_3": (-0.01, 1.01),
    "snow_cover": (-0.01, 100.01),
    "snow_depth": (-1.0e-6, 20.0),
    "total_precipitation": (-1.0e-7, 1.0),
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
    start = np.datetime64(month.strftime("%Y-%m-01T00:00:00"), "ns")
    end = np.datetime64(next_month(month).strftime("%Y-%m-01T00:00:00"), "ns")
    return start, end - np.timedelta64(1, "h")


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
    issue = {"severity": severity, "code": code, "message": message}
    if file is not None:
        issue["file"] = file
    report["issues"].append(issue)


def read_manifest(raw_root: Path, report: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    path = raw_root / "manifests" / "era5_land_arco_download_manifest.json"
    if not path.exists():
        add_issue(report, "WARNING", "MANIFEST_MISSING", f"Manifest not found: {path}")
        return path, {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        add_issue(report, "ERROR", "MANIFEST_INVALID", f"Cannot read manifest: {exc}")
        return path, {}
    if not isinstance(manifest, dict):
        add_issue(report, "ERROR", "MANIFEST_INVALID", "Manifest root is not an object.")
        return path, {}
    return path, manifest


def discover_files(raw_root: Path, report: dict[str, Any]) -> dict[str, Path]:
    discovered: dict[str, Path] = {}
    for path in sorted(raw_root.glob("year=*/month=*/era5_land_arco_*.nc")):
        match = FILE_PATTERN.fullmatch(path.name)
        if match is None:
            add_issue(
                report,
                "WARNING",
                "UNEXPECTED_FILENAME",
                "NetCDF filename does not follow the expected convention.",
                str(path),
            )
            continue
        month = f"{match.group(1)}-{match.group(2)}"
        if month in discovered:
            add_issue(
                report,
                "ERROR",
                "DUPLICATE_MONTH",
                f"Multiple files found for {month}.",
                str(path),
            )
        discovered[month] = path
    return discovered


def inspect_coordinates(
    dataset: xr.Dataset,
    file_label: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("latitude", "longitude"):
        if name not in dataset.coords:
            add_issue(report, "ERROR", "COORDINATE_MISSING", f"Missing {name} coordinate.", file_label)
            continue
        values = np.asarray(dataset[name].values, dtype=np.float64)
        result[name] = {
            "count": int(values.size),
            "minimum": float(np.min(values)) if values.size else None,
            "maximum": float(np.max(values)) if values.size else None,
            "values": values.tolist(),
        }
        if values.size == 0:
            add_issue(report, "ERROR", "COORDINATE_EMPTY", f"Empty {name} coordinate.", file_label)
        elif values.size > 1:
            differences = np.diff(values)
            if not (np.all(differences > 0) or np.all(differences < 0)):
                add_issue(
                    report,
                    "ERROR",
                    "COORDINATE_NOT_MONOTONIC",
                    f"{name} is not strictly monotonic.",
                    file_label,
                )
            result[name]["spacing"] = float(np.median(np.abs(differences)))
    return result


def inspect_time_axis(
    dataset: xr.Dataset,
    month: datetime,
    file_label: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    if "time" not in dataset.coords:
        add_issue(report, "ERROR", "TIME_MISSING", "Missing time coordinate.", file_label)
        return {}

    times = np.asarray(dataset.time.values).astype("datetime64[ns]")
    result = {
        "count": int(times.size),
        "first": str(times[0]) if times.size else None,
        "last": str(times[-1]) if times.size else None,
    }
    wanted_count = expected_hours(month)
    if times.size != wanted_count:
        add_issue(
            report,
            "ERROR",
            "TIME_COUNT",
            f"Expected {wanted_count} hours, found {times.size}.",
            file_label,
        )
    if times.size == 0:
        return result
    if np.any(np.isnat(times)):
        add_issue(report, "ERROR", "TIME_NAT", "Time axis contains NaT.", file_label)
        return result

    wanted_first, wanted_last = expected_time_bounds(month)
    if times[0] != wanted_first or times[-1] != wanted_last:
        add_issue(
            report,
            "ERROR",
            "TIME_BOUNDS",
            f"Expected {wanted_first} to {wanted_last}, found {times[0]} to {times[-1]}.",
            file_label,
        )
    if times.size > 1:
        differences = np.diff(times)
        bad_steps = int(np.count_nonzero(differences != np.timedelta64(1, "h")))
        result["non_hourly_steps"] = bad_steps
        if bad_steps:
            add_issue(
                report,
                "ERROR",
                "TIME_NOT_HOURLY",
                f"Found {bad_steps} non-hourly or duplicate time steps.",
                file_label,
            )
    return result


def inspect_variable(
    dataset: xr.Dataset,
    variable: str,
    month_label: str,
    file_label: str,
    report: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    array = dataset[variable]
    values = np.asarray(array.values)
    numeric = values.astype(np.float64, copy=False)
    finite_mask = np.isfinite(numeric)
    finite = numeric[finite_mask]
    nan_count = int(np.count_nonzero(np.isnan(numeric)))
    inf_count = int(np.count_nonzero(np.isinf(numeric)))
    total = int(numeric.size)
    minimum = float(np.min(finite)) if finite.size else None
    maximum = float(np.max(finite)) if finite.size else None
    mean = float(np.mean(finite)) if finite.size else None

    stats = {
        "dtype": str(values.dtype),
        "dimensions": list(array.dims),
        "units": str(array.attrs.get("units", "")),
        "count": total,
        "finite_count": int(finite.size),
        "nan_count": nan_count,
        "infinite_count": inf_count,
        "minimum": minimum,
        "maximum": maximum,
        "mean": mean,
    }
    csv_row = {"month": month_label, "file": file_label, "variable": variable, **stats}
    csv_row["dimensions"] = ",".join(stats["dimensions"])

    if set(array.dims) != {"time", "latitude", "longitude"}:
        add_issue(
            report,
            "ERROR",
            "VARIABLE_DIMENSIONS",
            f"{variable} has dimensions {array.dims}.",
            file_label,
        )
    if total == 0 or finite.size == 0:
        add_issue(report, "ERROR", "VARIABLE_EMPTY", f"{variable} has no finite values.", file_label)
    elif nan_count:
        add_issue(
            report,
            "WARNING",
            "VARIABLE_NAN",
            f"{variable} contains {nan_count} NaN values ({nan_count / total:.3%}).",
            file_label,
        )
    if inf_count:
        add_issue(report, "ERROR", "VARIABLE_INFINITE", f"{variable} contains infinity.", file_label)
    if not stats["units"]:
        add_issue(report, "WARNING", "UNITS_MISSING", f"{variable} has no units attribute.", file_label)

    lower, upper = PHYSICAL_BOUNDS[variable]
    if finite.size:
        below = int(np.count_nonzero(finite < lower))
        above = int(np.count_nonzero(finite > upper))
        if below or above:
            add_issue(
                report,
                "ERROR",
                "PHYSICAL_RANGE",
                f"{variable}: {below} values below {lower}, {above} above {upper}.",
                file_label,
            )
    return stats, csv_row, numeric


def inspect_file(
    path: Path,
    month: datetime,
    raw_root: Path,
    report: dict[str, Any],
    reference_coordinates: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    file_label = str(path.relative_to(raw_root))
    file_report: dict[str, Any] = {
        "path": file_label,
        "bytes": path.stat().st_size,
        "time": {},
        "coordinates": {},
        "variables": {},
    }
    csv_rows: list[dict[str, Any]] = []

    try:
        with xr.open_dataset(path, engine="h5netcdf") as dataset:
            file_report["time"] = inspect_time_axis(dataset, month, file_label, report)
            file_report["coordinates"] = inspect_coordinates(dataset, file_label, report)

            for coordinate in ("latitude", "longitude"):
                if coordinate not in dataset.coords:
                    continue
                values = np.asarray(dataset[coordinate].values)
                if coordinate not in reference_coordinates:
                    reference_coordinates[coordinate] = values.copy()
                elif not np.array_equal(values, reference_coordinates[coordinate]):
                    add_issue(
                        report,
                        "ERROR",
                        "COORDINATE_CHANGED",
                        f"{coordinate} grid differs from earlier monthly files.",
                        file_label,
                    )

            missing = sorted(set(EXPECTED_VARIABLES) - set(dataset.data_vars))
            unexpected = sorted(set(dataset.data_vars) - set(EXPECTED_VARIABLES))
            if missing:
                add_issue(report, "ERROR", "VARIABLES_MISSING", f"Missing variables: {missing}", file_label)
            if unexpected:
                add_issue(
                    report,
                    "WARNING",
                    "VARIABLES_UNEXPECTED",
                    f"Unexpected variables: {unexpected}",
                    file_label,
                )

            loaded: dict[str, np.ndarray] = {}
            for variable in EXPECTED_VARIABLES:
                if variable not in dataset.data_vars:
                    continue
                stats, row, values = inspect_variable(
                    dataset, variable, month.strftime("%Y-%m"), file_label, report
                )
                file_report["variables"][variable] = stats
                csv_rows.append(row)
                loaded[variable] = values

            if "2m_temperature" in loaded and "2m_dewpoint_temperature" in loaded:
                valid = np.isfinite(loaded["2m_temperature"]) & np.isfinite(
                    loaded["2m_dewpoint_temperature"]
                )
                violations = int(
                    np.count_nonzero(
                        loaded["2m_dewpoint_temperature"][valid]
                        > loaded["2m_temperature"][valid] + 0.5
                    )
                )
                file_report["dewpoint_above_temperature_count"] = violations
                if violations:
                    add_issue(
                        report,
                        "WARNING",
                        "DEWPOINT_ABOVE_TEMPERATURE",
                        f"Dewpoint exceeds temperature by >0.5 K at {violations} cells.",
                        file_label,
                    )
    except Exception as exc:
        add_issue(
            report,
            "ERROR",
            "FILE_OPEN_FAILED",
            f"{type(exc).__name__}: {exc}",
            file_label,
        )
    return file_report, csv_rows


def verify_manifest(
    files: dict[str, Path],
    raw_root: Path,
    manifest: dict[str, Any],
    skip_checksums: bool,
    report: dict[str, Any],
) -> None:
    if not manifest:
        return
    if manifest.get("variables") != list(EXPECTED_VARIABLES):
        add_issue(report, "ERROR", "MANIFEST_VARIABLES", "Manifest variable list does not match.")
    entries = manifest.get("files", {})
    if not isinstance(entries, dict):
        add_issue(report, "ERROR", "MANIFEST_FILES", "Manifest files field is not an object.")
        return

    for month, path in files.items():
        relative = str(path.relative_to(raw_root))
        entry = entries.get(relative)
        if not isinstance(entry, dict):
            add_issue(
                report,
                "WARNING",
                "MANIFEST_FILE_MISSING",
                f"{month} is not recorded in the manifest.",
                relative,
            )
            continue
        if entry.get("bytes") != path.stat().st_size:
            add_issue(report, "ERROR", "SIZE_MISMATCH", "File size differs from manifest.", relative)
        if not skip_checksums:
            expected_hash = entry.get("sha256")
            actual_hash = sha256_file(path)
            if expected_hash != actual_hash:
                add_issue(report, "ERROR", "CHECKSUM_MISMATCH", "SHA-256 differs from manifest.", relative)


def write_outputs(
    output_dir: Path,
    report: dict[str, Any],
    csv_rows: list[dict[str, Any]],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "era5_land_arco_inspection.json"
    csv_path = output_dir / "era5_land_arco_variable_stats.csv"

    temporary = json_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(json_path)

    fieldnames = [
        "month",
        "file",
        "variable",
        "dtype",
        "dimensions",
        "units",
        "count",
        "finite_count",
        "nan_count",
        "infinite_count",
        "minimum",
        "maximum",
        "mean",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    return json_path, csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect the ERA5-Land ARCO monthly archive.")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start-month", type=parse_month, default=parse_month(DEFAULT_START_MONTH))
    parser.add_argument("--end-month", type=parse_month, default=parse_month(DEFAULT_END_MONTH))
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Skip SHA-256 recomputation for a faster audit.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    raw_root = args.raw_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    start: datetime = args.start_month
    end: datetime = args.end_month
    if start > end:
        raise SystemExit("--start-month must not be after --end-month.")

    report: dict[str, Any] = {
        "report_schema_version": "1.0",
        "status": "RUNNING",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(raw_root),
        "requested_period": {
            "start_month": start.strftime("%Y-%m"),
            "end_month": end.strftime("%Y-%m"),
        },
        "expected_variables": list(EXPECTED_VARIABLES),
        "issues": [],
        "files": [],
    }

    manifest_path, manifest = read_manifest(raw_root, report)
    report["manifest_path"] = str(manifest_path)
    discovered = discover_files(raw_root, report)
    expected_months = [month.strftime("%Y-%m") for month in iter_months(start, end)]
    missing_months = sorted(set(expected_months) - set(discovered))
    extra_months = sorted(set(discovered) - set(expected_months))
    report["coverage"] = {
        "expected_month_count": len(expected_months),
        "discovered_month_count": len(discovered),
        "missing_months": missing_months,
        "extra_months": extra_months,
    }
    if missing_months:
        add_issue(report, "ERROR", "MONTHS_MISSING", f"Missing months: {missing_months}")
    if extra_months:
        add_issue(report, "WARNING", "MONTHS_EXTRA", f"Extra months: {extra_months}")

    selected_files = {month: discovered[month] for month in expected_months if month in discovered}
    verify_manifest(selected_files, raw_root, manifest, args.skip_checksums, report)

    csv_rows: list[dict[str, Any]] = []
    reference_coordinates: dict[str, np.ndarray] = {}
    for index, month_label in enumerate(expected_months, start=1):
        path = discovered.get(month_label)
        if path is None:
            continue
        print(f"[{index}/{len(expected_months)}] Inspecting {month_label}: {path.name}")
        file_report, rows = inspect_file(
            path,
            parse_month(month_label),
            raw_root,
            report,
            reference_coordinates,
        )
        report["files"].append(file_report)
        csv_rows.extend(rows)

    errors = sum(issue["severity"] == "ERROR" for issue in report["issues"])
    warnings = sum(issue["severity"] == "WARNING" for issue in report["issues"])
    report["summary"] = {
        "files_inspected": len(report["files"]),
        "variable_stat_rows": len(csv_rows),
        "error_count": errors,
        "warning_count": warnings,
        "checksums_verified": not args.skip_checksums,
    }
    report["status"] = "FAIL" if errors else ("PASS_WITH_WARNINGS" if warnings else "PASS")

    json_path, csv_path = write_outputs(output_dir, report, csv_rows)
    print(f"Status: {report['status']} ({errors} errors, {warnings} warnings)")
    print(f"JSON report: {json_path}")
    print(f"CSV statistics: {csv_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
