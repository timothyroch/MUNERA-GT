#!/usr/bin/env python3
"""Download the ERA5-Land ARCO subset used by VILLE_AI.

The script reads ECMWF's geo-chunked Zarr stores, extracts a small Montreal
bounding box, and writes one NetCDF file per month. It is resumable: validated
monthly files are skipped and each new file is written atomically.

Default coverage: 2021-10 through 2026-04 (inclusive).
Default area: north=46.0, west=-74.5, south=45.0, east=-73.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_START_MONTH = "2021-10"
DEFAULT_END_MONTH = "2026-04"
DEFAULT_BBOX = (46.0, -74.5, 45.0, -73.0)  # north, west, south, east
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "raw" / "arco"


@dataclass(frozen=True)
class VariableSpec:
    output_name: str
    source_aliases: tuple[str, ...]


@dataclass(frozen=True)
class GroupSpec:
    name: str
    url: str
    variables: tuple[VariableSpec, ...]


GROUPS = (
    GroupSpec(
        name="2m_temperature",
        url=(
            "https://arco.datastores.ecmwf.int/cadl-arco-geo-007/arco/"
            "reanalysis_era5_land/sfc-2m-temperature/geoChunked.zarr"
        ),
        variables=(
            VariableSpec("2m_temperature", ("t2m", "2m_temperature")),
            VariableSpec("2m_dewpoint_temperature", ("d2m", "2m_dewpoint_temperature")),
        ),
    ),
    GroupSpec(
        name="soil_temperature",
        url=(
            "https://arco.datastores.ecmwf.int/cadl-arco-geo-006/arco/"
            "reanalysis_era5_land/sfc-soil-temperature/geoChunked.zarr"
        ),
        variables=(
            VariableSpec("soil_temperature_level_1", ("stl1", "soil_temperature_level_1")),
            VariableSpec("soil_temperature_level_2", ("stl2", "soil_temperature_level_2")),
        ),
    ),
    GroupSpec(
        name="soil_water",
        url=(
            "https://arco.datastores.ecmwf.int/cadl-arco-geo-005/arco/"
            "reanalysis_era5_land/sfc-soil-water/geoChunked.zarr"
        ),
        variables=(
            VariableSpec(
                "volumetric_soil_water_layer_1",
                ("swvl1", "volumetric_soil_water_layer_1"),
            ),
            VariableSpec(
                "volumetric_soil_water_layer_2",
                ("swvl2", "volumetric_soil_water_layer_2"),
            ),
            VariableSpec(
                "volumetric_soil_water_layer_3",
                ("swvl3", "volumetric_soil_water_layer_3"),
            ),
        ),
    ),
    GroupSpec(
        name="snow",
        url=(
            "https://arco.datastores.ecmwf.int/cadl-arco-geo-030/arco/"
            "reanalysis_era5_land/sfc-snow/geoChunked.zarr"
        ),
        variables=(
            VariableSpec("snow_cover", ("snowc", "snow_cover")),
            # Deliberately do not accept ERA's `sd` alias: it normally denotes
            # snow-depth water equivalent, which is not the physical snow-depth
            # variable selected here.
            VariableSpec("snow_depth", ("sde", "snow_depth")),
        ),
    ),
    GroupSpec(
        name="pressure_and_precipitation",
        url=(
            "https://arco.datastores.ecmwf.int/cadl-arco-geo-009/arco/"
            "reanalysis_era5_land/sfc-pressure-precipitation/geoChunked.zarr"
        ),
        variables=(
            VariableSpec("total_precipitation", ("tp", "total_precipitation")),
        ),
    ),
)

EXPECTED_VARIABLES = tuple(
    variable.output_name for group in GROUPS for variable in group.variables
)


def parse_month(value: str) -> datetime:
    try:
        parsed = datetime.strptime(value, "%Y-%m")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid month {value!r}; expected YYYY-MM."
        ) from exc
    return parsed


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
    return int((next_month(month) - month).total_seconds() // 3600)


def target_path(output_root: Path, month: datetime) -> Path:
    return (
        output_root
        / f"year={month.year:04d}"
        / f"month={month.month:02d}"
        / f"era5_land_arco_{month:%Y_%m}.nc"
    )


def load_cds_token() -> str:
    token = os.getenv("CDSAPI_KEY", "").strip()
    if token:
        return token

    config_path = Path.home() / ".cdsapirc"
    if config_path.exists():
        for raw_line in config_path.read_text(encoding="utf-8").splitlines():
            key, separator, value = raw_line.partition(":")
            if separator and key.strip() == "key" and value.strip():
                return value.strip()

    raise RuntimeError(
        "CDS API token not found. Set CDSAPI_KEY or add `key: ...` to ~/.cdsapirc. "
        "The token is available from your CDS profile page."
    )


def import_xarray() -> Any:
    try:
        import xarray as xr
    except ImportError as exc:
        raise RuntimeError(
            "Missing download dependencies. Install data/era5_land/requirements-arco.txt."
        ) from exc
    return xr


def retry(operation: Any, description: str, max_attempts: int) -> Any:
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            if attempt == max_attempts:
                raise RuntimeError(
                    f"{description} failed after {max_attempts} attempts."
                ) from exc
            delay = min(60, 5 * (2 ** (attempt - 1)))
            print(
                f"  Attempt {attempt}/{max_attempts} failed: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            print(f"  Retrying in {delay} seconds...", file=sys.stderr)
            time.sleep(delay)
    raise AssertionError("unreachable")


def resolve_group_variables(dataset: Any, spec: GroupSpec) -> Any:
    rename_map: dict[str, str] = {}
    available = set(dataset.data_vars)

    for variable in spec.variables:
        source_name = next(
            (alias for alias in variable.source_aliases if alias in available),
            None,
        )
        if source_name is None:
            raise KeyError(
                f"ARCO group {spec.name!r} does not contain {variable.output_name!r}. "
                f"Tried aliases {variable.source_aliases}; available variables are "
                f"{sorted(available)}. The upstream schema may have changed."
            )
        rename_map[source_name] = variable.output_name

    return dataset[list(rename_map)].rename(rename_map)


def coordinate_slice(coordinate: Any, lower: float, upper: float) -> slice:
    first = float(coordinate.values[0])
    last = float(coordinate.values[-1])
    return slice(lower, upper) if first <= last else slice(upper, lower)


def subset_group(
    dataset: Any,
    spec: GroupSpec,
    start: datetime,
    end: datetime,
    bbox: tuple[float, float, float, float],
) -> Any:
    north, west, south, east = bbox
    selected = resolve_group_variables(dataset, spec)
    selected = selected.sel(
        time=slice(start, next_month(end) - timedelta(hours=1)),
        latitude=coordinate_slice(selected.latitude, south, north),
        longitude=coordinate_slice(selected.longitude, west, east),
    )
    return selected.transpose("time", "latitude", "longitude")


def validate_loaded_dataset(
    dataset: Any,
    start: datetime,
    end: datetime,
) -> None:
    missing = sorted(set(EXPECTED_VARIABLES) - set(dataset.data_vars))
    if missing:
        raise RuntimeError(f"Loaded dataset is missing variables: {missing}")

    expected = sum(expected_hours(month) for month in iter_months(start, end))
    actual = int(dataset.sizes.get("time", 0))
    if actual != expected:
        first = str(dataset.time.values[0]) if actual else "n/a"
        last = str(dataset.time.values[-1]) if actual else "n/a"
        raise RuntimeError(
            f"Expected {expected} hourly samples from {start:%Y-%m} through "
            f"{end:%Y-%m}, received {actual} ({first} to {last}). "
            "The requested end month may not yet be complete upstream."
        )

    if int(dataset.sizes.get("latitude", 0)) == 0 or int(
        dataset.sizes.get("longitude", 0)
    ) == 0:
        raise RuntimeError("The bounding-box selection returned no grid cells.")


def validate_existing_file(path: Path, month: datetime, xr: Any) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    try:
        with xr.open_dataset(path, engine="h5netcdf") as dataset:
            missing = sorted(set(EXPECTED_VARIABLES) - set(dataset.data_vars))
            if missing:
                return False, f"missing variables {missing}"
            actual_hours = int(dataset.sizes.get("time", 0))
            if actual_hours != expected_hours(month):
                return False, f"has {actual_hours} hourly samples"
            if int(dataset.sizes.get("latitude", 0)) == 0:
                return False, "has no latitude cells"
            if int(dataset.sizes.get("longitude", 0)) == 0:
                return False, "has no longitude cells"
    except Exception as exc:
        return False, f"cannot be opened ({type(exc).__name__}: {exc})"
    return True, "complete"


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


def initial_manifest(
    output_root: Path,
    start: datetime,
    end: datetime,
    bbox: tuple[float, float, float, float],
) -> dict[str, Any]:
    manifest_path = output_root / "manifests" / "era5_land_arco_download_manifest.json"
    existing_files: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(previous, dict) and isinstance(previous.get("files"), dict):
                existing_files = previous["files"]
        except (OSError, json.JSONDecodeError):
            pass

    north, west, south, east = bbox
    return {
        "schema_version": 1,
        "dataset": "reanalysis-era5-land ARCO",
        "requested_period": {"start_month": start.strftime("%Y-%m"), "end_month": end.strftime("%Y-%m")},
        "bounding_box": {"north": north, "west": west, "south": south, "east": east},
        "variables": list(EXPECTED_VARIABLES),
        "sources": {group.name: group.url for group in GROUPS},
        "files": existing_files,
    }


def record_file(
    manifest: dict[str, Any],
    manifest_path: Path,
    output_root: Path,
    path: Path,
    month: datetime,
) -> None:
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["files"][str(path.relative_to(output_root))] = {
        "month": month.strftime("%Y-%m"),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    write_json_atomic(manifest_path, manifest)


def open_remote_groups(token: str, max_attempts: int, xr: Any) -> dict[str, Any]:
    storage_options = {"headers": {"Authorization": f"Bearer {token}"}}
    datasets: dict[str, Any] = {}
    for spec in GROUPS:
        print(f"Opening ARCO group: {spec.name}")
        datasets[spec.name] = retry(
            lambda spec=spec: xr.open_zarr(
                spec.url,
                consolidated=True,
                storage_options=storage_options,
                chunks={},
            ),
            f"Opening {spec.name}",
            max_attempts,
        )
    return datasets


def load_requested_period(
    remote: dict[str, Any],
    start: datetime,
    end: datetime,
    bbox: tuple[float, float, float, float],
    max_attempts: int,
    xr: Any,
) -> Any:
    pieces = []
    for spec in GROUPS:
        print(f"Selecting {spec.name}: {start:%Y-%m} through {end:%Y-%m}")
        pieces.append(subset_group(remote[spec.name], spec, start, end, bbox))

    combined = xr.merge(pieces, compat="equals", join="exact")
    validate_loaded_dataset(combined, start, end)
    print(
        "Loading the selected Zarr chunks once "
        f"({combined.sizes['time']} hours, {combined.sizes['latitude']} x "
        f"{combined.sizes['longitude']} grid cells, {len(combined.data_vars)} variables)..."
    )
    retry(combined.load, "Loading selected ARCO data", max_attempts)
    return combined


def write_month(
    loaded: Any,
    month: datetime,
    path: Path,
    bbox: tuple[float, float, float, float],
) -> None:
    month_end = next_month(month) - timedelta(hours=1)
    monthly = loaded.sel(time=slice(month, month_end))
    if int(monthly.sizes.get("time", 0)) != expected_hours(month):
        raise RuntimeError(
            f"Refusing to write {month:%Y-%m}: incomplete monthly time axis."
        )

    north, west, south, east = bbox
    monthly = monthly.copy()
    monthly.attrs.update(
        {
            "title": "ERA5-Land ARCO hourly Montreal subset for VILLE_AI",
            "source": "ECMWF ERA5-Land ARCO geo-chunked Zarr archive",
            "history": f"Downloaded {datetime.now(timezone.utc).isoformat()} by 01_download_era5_land_arco.py",
            "spatial_subset": f"north={north}, west={west}, south={south}, east={east}",
            "note": "Total precipitation is already de-accumulated to hourly increments by ECMWF.",
        }
    )

    encoding = {
        variable: {
            "zlib": True,
            "complevel": 4,
            "shuffle": True,
            "dtype": "float32",
        }
        for variable in EXPECTED_VARIABLES
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    if temporary.exists():
        temporary.unlink()
    monthly.to_netcdf(temporary, engine="h5netcdf", encoding=encoding)
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download the 10 ERA5-Land ARCO variables used by VILLE_AI into "
            "monthly NetCDF files."
        )
    )
    parser.add_argument(
        "--start-month",
        type=parse_month,
        default=parse_month(DEFAULT_START_MONTH),
        metavar="YYYY-MM",
    )
    parser.add_argument(
        "--end-month",
        type=parse_month,
        default=parse_month(DEFAULT_END_MONTH),
        metavar="YYYY-MM",
    )
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        default=DEFAULT_BBOX,
        metavar=("NORTH", "WEST", "SOUTH", "EAST"),
        help="Geographic subset (default: 46 -74.5 45 -73).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root (default: data/era5_land/raw/arco next to this script).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=4,
        help="Maximum attempts for remote open/load operations (default: 4).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing monthly files instead of validating and skipping them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the download plan without requiring credentials or dependencies.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    start: datetime = args.start_month
    end: datetime = args.end_month
    bbox = tuple(args.bbox)
    output_root = args.output_root.expanduser().resolve()

    if start > end:
        raise SystemExit("--start-month must be earlier than or equal to --end-month.")
    north, west, south, east = bbox
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise SystemExit("Invalid --bbox; expected NORTH WEST SOUTH EAST.")
    if args.max_attempts < 1:
        raise SystemExit("--max-attempts must be at least 1.")

    months = list(iter_months(start, end))
    print(f"ERA5-Land ARCO plan: {start:%Y-%m} through {end:%Y-%m} ({len(months)} months)")
    print(f"Bounding box: north={north}, west={west}, south={south}, east={east}")
    print(f"Output root: {output_root}")
    print(f"Variables ({len(EXPECTED_VARIABLES)}): {', '.join(EXPECTED_VARIABLES)}")

    if args.dry_run:
        for month in months:
            print(target_path(output_root, month))
        return 0

    xr = import_xarray()
    pending: list[datetime] = []
    for month in months:
        path = target_path(output_root, month)
        if args.overwrite:
            pending.append(month)
            continue
        valid, reason = validate_existing_file(path, month, xr)
        if valid:
            print(f"Skipping validated file: {path}")
        elif path.exists():
            raise RuntimeError(
                f"Existing file is incomplete or invalid: {path} ({reason}). "
                "Inspect it, then rerun with --overwrite to replace it."
            )
        else:
            pending.append(month)

    if not pending:
        print("All requested monthly files are already complete.")
        return 0

    token = load_cds_token()
    remote: dict[str, Any] = {}
    loaded = None
    try:
        remote = open_remote_groups(token, args.max_attempts, xr)
        loaded = load_requested_period(
            remote,
            pending[0],
            pending[-1],
            bbox,
            args.max_attempts,
            xr,
        )

        manifest_path = output_root / "manifests" / "era5_land_arco_download_manifest.json"
        manifest = initial_manifest(output_root, start, end, bbox)
        for index, month in enumerate(pending, start=1):
            path = target_path(output_root, month)
            print(f"[{index}/{len(pending)}] Writing {path}")
            write_month(loaded, month, path, bbox)
            record_file(manifest, manifest_path, output_root, path, month)
    finally:
        if loaded is not None:
            loaded.close()
        for dataset in remote.values():
            dataset.close()

    print(f"Done. Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
