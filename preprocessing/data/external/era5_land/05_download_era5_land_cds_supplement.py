#!/usr/bin/env python3
"""Download the eight ERA5-Land variables absent from the ARCO subset.

The CDS request-size ceiling prevents requesting all eight variables for a
31-day month at once. This downloader therefore creates three requests per
month (3 + 3 + 2 variables), runs a small number concurrently, validates every
NetCDF file, and maintains an incremental manifest so interrupted runs resume.

Default coverage is October 2021 through April 2026. October--December 2021
are needed to construct three-month antecedent features for January 2022.

Outputs
-------
raw/cds_supplement/year=YYYY/month=MM/
    era5_land_cds_supplement_YYYY_MM_part1.nc
    era5_land_cds_supplement_YYYY_MM_part2.nc
    era5_land_cds_supplement_YYYY_MM_part3.nc
raw/cds_supplement/manifests/
    era5_land_cds_supplement_download_manifest.json
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import xarray as xr

try:
    import cdsapi
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'cdsapi'. Install it with: "
        ".venv/bin/python -m pip install cdsapi"
    ) from exc


SCRIPT_VERSION = "1.0.0"
DATASET = "reanalysis-era5-land"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_ROOT = BASE_DIR / "raw" / "cds_supplement"
DEFAULT_START_MONTH = "2021-10"
DEFAULT_END_MONTH = "2026-04"

# Exact ERA5-Land grid already present in the ARCO files.
# CDS area order is [north, west, south, east].
AREA = [45.9, -74.4, 45.0, -73.0]

TIMES = [f"{hour:02d}:00" for hour in range(24)]

# Three variables is the largest safe batch for a 31-day month under the
# observed CDS request cost ceiling of 12,000.
VARIABLE_BATCHES: tuple[tuple[str, ...], ...] = (
    (
        "snowfall",
        "snowmelt",
        "runoff",
    ),
    (
        "surface_runoff",
        "sub_surface_runoff",
        "total_evaporation",
    ),
    (
        "snow_evaporation",
        "potential_evaporation",
    ),
)

# CDS NetCDF output commonly uses these CF/GRIB short names. Newer converters
# may retain the long request names, so validation accepts either form.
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


@dataclass(frozen=True)
class DownloadTask:
    month: datetime
    batch_number: int
    variables: tuple[str, ...]
    destination: Path

    @property
    def month_label(self) -> str:
        return self.month.strftime("%Y-%m")

    @property
    def key(self) -> str:
        return f"{self.month_label}/part{self.batch_number}"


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


def build_request(task: DownloadTask) -> dict[str, Any]:
    day_count = calendar.monthrange(task.month.year, task.month.month)[1]
    return {
        "variable": list(task.variables),
        "year": task.month.strftime("%Y"),
        "month": task.month.strftime("%m"),
        "day": [f"{day:02d}" for day in range(1, day_count + 1)],
        "time": TIMES,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": AREA,
    }


def coordinate_name(dataset: xr.Dataset, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in dataset.coords or candidate in dataset.dims:
            return candidate
    return None


def validate_netcdf(path: Path, task: DownloadTask) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Downloaded file is missing or empty: {path}")

    try:
        with xr.open_dataset(path) as dataset:
            data_variables = set(dataset.data_vars)
            resolved: dict[str, str] = {}
            for requested_name in task.variables:
                matches = [
                    alias
                    for alias in VARIABLE_ALIASES[requested_name]
                    if alias in data_variables
                ]
                if len(matches) != 1:
                    raise RuntimeError(
                        f"{path} does not contain exactly one recognized variable for "
                        f"{requested_name!r}; data variables are {sorted(data_variables)}"
                    )
                resolved[requested_name] = matches[0]

            time_name = coordinate_name(dataset, ("valid_time", "time"))
            latitude_name = coordinate_name(dataset, ("latitude", "lat"))
            longitude_name = coordinate_name(dataset, ("longitude", "lon"))
            if time_name is None or latitude_name is None or longitude_name is None:
                raise RuntimeError(
                    f"{path} is missing a time, latitude, or longitude coordinate."
                )

            expected_hours = (
                calendar.monthrange(task.month.year, task.month.month)[1] * 24
            )
            actual_hours = int(dataset.sizes[time_name])
            if actual_hours != expected_hours:
                raise RuntimeError(
                    f"{path} has {actual_hours} time steps; expected {expected_hours}."
                )

            latitude_values = dataset[latitude_name].values
            longitude_values = dataset[longitude_name].values
            if latitude_values.size != 10 or longitude_values.size != 15:
                raise RuntimeError(
                    f"{path} has grid {latitude_values.size} x {longitude_values.size}; "
                    "expected 10 x 15 to match the ARCO archive."
                )

            for requested_name, stored_name in resolved.items():
                array = dataset[stored_name]
                required_dimensions = {time_name, latitude_name, longitude_name}
                if not required_dimensions.issubset(array.dims):
                    raise RuntimeError(
                        f"{path}: {stored_name} for {requested_name} has unexpected "
                        f"dimensions {array.dims}."
                    )

            return {
                "stored_variables": resolved,
                "time_coordinate": time_name,
                "time_steps": actual_hours,
                "latitude_coordinate": latitude_name,
                "latitude_count": int(latitude_values.size),
                "latitude_min": float(latitude_values.min()),
                "latitude_max": float(latitude_values.max()),
                "longitude_coordinate": longitude_name,
                "longitude_count": int(longitude_values.size),
                "longitude_min": float(longitude_values.min()),
                "longitude_max": float(longitude_values.max()),
            }
    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"Cannot validate NetCDF file {path}: {exc}") from exc


def download_task(task: DownloadTask, max_attempts: int) -> dict[str, Any]:
    task.destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = task.destination.with_suffix(task.destination.suffix + ".part")
    request = build_request(task)

    for attempt in range(1, max_attempts + 1):
        try:
            if temporary.exists():
                temporary.unlink()
            client = cdsapi.Client()
            client.retrieve(DATASET, request).download(str(temporary))
            validation = validate_netcdf(temporary, task)
            temporary.replace(task.destination)
            return {
                "status": "downloaded",
                "attempts": attempt,
                "validation": validation,
            }
        except Exception as exc:
            if temporary.exists():
                temporary.unlink()
            if attempt >= max_attempts:
                raise RuntimeError(
                    f"{task.key} failed after {max_attempts} attempts: {exc}"
                ) from exc
            delay = min(60 * (2 ** (attempt - 1)), 300)
            print(
                f"{task.key}: attempt {attempt}/{max_attempts} failed: {exc}\n"
                f"Retrying in {delay} seconds...",
                flush=True,
            )
            time.sleep(delay)

    raise AssertionError("Unreachable retry state")


def make_tasks(start: datetime, end: datetime, raw_root: Path) -> list[DownloadTask]:
    tasks: list[DownloadTask] = []
    for month in iter_months(start, end):
        month_directory = (
            raw_root
            / f"year={month.year:04d}"
            / f"month={month.month:02d}"
        )
        for batch_number, variables in enumerate(VARIABLE_BATCHES, start=1):
            destination = month_directory / (
                f"era5_land_cds_supplement_{month.year:04d}_{month.month:02d}_"
                f"part{batch_number}.nc"
            )
            tasks.append(
                DownloadTask(
                    month=month,
                    batch_number=batch_number,
                    variables=variables,
                    destination=destination,
                )
            )
    return tasks


def file_record(task: DownloadTask, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "month": task.month_label,
        "batch_number": task.batch_number,
        "requested_variables": list(task.variables),
        "relative_path": str(task.destination.relative_to(DEFAULT_RAW_ROOT))
        if task.destination.is_relative_to(DEFAULT_RAW_ROOT)
        else str(task.destination),
        "bytes": task.destination.stat().st_size,
        "sha256": sha256_file(task.destination),
        "status": result["status"],
        "attempts": result.get("attempts", 0),
        "validation": result["validation"],
    }


def build_manifest(
    start: datetime,
    end: datetime,
    raw_root: Path,
    workers: int,
) -> dict[str, Any]:
    return {
        "manifest_schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "IN_PROGRESS",
        "dataset": DATASET,
        "script": {
            "name": Path(__file__).name,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__)),
            "python": sys.version,
        },
        "coverage": {
            "start_month": start.strftime("%Y-%m"),
            "end_month": end.strftime("%Y-%m"),
            "month_count": sum(1 for _ in iter_months(start, end)),
        },
        "request_contract": {
            "area_north_west_south_east": AREA,
            "times": TIMES,
            "data_format": "netcdf",
            "download_format": "unarchived",
            "batches": [list(batch) for batch in VARIABLE_BATCHES],
            "workers": workers,
        },
        "variables": [variable for batch in VARIABLE_BATCHES for variable in batch],
        "raw_root": str(raw_root),
        "files": {},
        "failures": [],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start-month",
        type=parse_month,
        default=parse_month(DEFAULT_START_MONTH),
        help=f"First source month, YYYY-MM (default: {DEFAULT_START_MONTH}).",
    )
    parser.add_argument(
        "--end-month",
        type=parse_month,
        default=parse_month(DEFAULT_END_MONTH),
        help=f"Last source month, YYYY-MM (default: {DEFAULT_END_MONTH}).",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help=f"Output root (default: {DEFAULT_RAW_ROOT}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Concurrent CDS requests (default: 3; use 1 if CDS throttles).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=5,
        help="Maximum attempts per request (default: 5).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files even when an existing file validates.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the request plan without contacting CDS.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.start_month > args.end_month:
        raise SystemExit("--start-month must not be after --end-month.")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1.")
    if args.max_attempts < 1:
        raise SystemExit("--max-attempts must be at least 1.")

    raw_root = args.raw_root.resolve()
    tasks = make_tasks(args.start_month, args.end_month, raw_root)
    manifest_path = (
        raw_root
        / "manifests"
        / "era5_land_cds_supplement_download_manifest.json"
    )

    print(
        "ERA5-Land CDS supplement plan: "
        f"{args.start_month:%Y-%m} through {args.end_month:%Y-%m}\n"
        f"Variables (8): {', '.join(variable for batch in VARIABLE_BATCHES for variable in batch)}\n"
        f"Requests: {len(tasks)} ({len(tasks) // 3} months x 3 batches)\n"
        f"Concurrent workers: {args.workers}\n"
        f"Area [N, W, S, E]: {AREA}\n"
        f"Output root: {raw_root}",
        flush=True,
    )

    if args.dry_run:
        for index, task in enumerate(tasks, start=1):
            print(
                f"[{index}/{len(tasks)}] {task.key}: "
                f"{', '.join(task.variables)} -> {task.destination}"
            )
        return 0

    manifest = build_manifest(
        args.start_month,
        args.end_month,
        raw_root,
        args.workers,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    pending: list[DownloadTask] = []
    completed_count = 0
    for task in tasks:
        if task.destination.exists() and not args.force:
            try:
                validation = validate_netcdf(task.destination, task)
                result = {
                    "status": "skipped_existing_valid",
                    "attempts": 0,
                    "validation": validation,
                }
                manifest["files"][task.key] = file_record(task, result)
                completed_count += 1
                print(
                    f"[{completed_count}/{len(tasks)}] Skipping validated file: "
                    f"{task.destination}",
                    flush=True,
                )
                continue
            except Exception as exc:
                raise SystemExit(
                    f"Existing file failed validation: {task.destination}\n{exc}\n"
                    "Rerun with --force to replace it."
                ) from exc
        pending.append(task)

    write_json_atomic(manifest_path, manifest)

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_task: dict[Future[dict[str, Any]], DownloadTask] = {}
        for task in pending:
            print(
                f"Submitting {task.key}: {', '.join(task.variables)}",
                flush=True,
            )
            future = executor.submit(download_task, task, args.max_attempts)
            future_to_task[future] = task

        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                result = future.result()
                manifest["files"][task.key] = file_record(task, result)
                completed_count += 1
                print(
                    f"[{completed_count}/{len(tasks)}] Completed {task.key}: "
                    f"{task.destination.name}",
                    flush=True,
                )
            except Exception as exc:
                message = str(exc)
                failures.append(message)
                manifest["failures"].append(
                    {
                        "key": task.key,
                        "variables": list(task.variables),
                        "message": message,
                    }
                )
                print(f"FAILED {task.key}: {message}", file=sys.stderr, flush=True)

            manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
            manifest["completed_request_count"] = completed_count
            manifest["expected_request_count"] = len(tasks)
            write_json_atomic(manifest_path, manifest)

    manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["completed_request_count"] = completed_count
    manifest["expected_request_count"] = len(tasks)
    manifest["status"] = (
        "PASS" if not failures and completed_count == len(tasks) else "FAIL"
    )
    write_json_atomic(manifest_path, manifest)

    print(f"Manifest: {manifest_path}", flush=True)
    if failures:
        print(
            f"Download finished with {len(failures)} failed request(s). "
            "Rerun the same command to resume.",
            file=sys.stderr,
        )
        return 1

    print(
        f"Done: {completed_count}/{len(tasks)} validated request files; status PASS.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
