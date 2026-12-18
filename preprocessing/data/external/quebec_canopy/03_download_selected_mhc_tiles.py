#!/usr/bin/env python3
"""Download and validate the MRNF MHC GeoTIFFs selected in Stage 2.

The script reads the deterministic tile manifest produced by
``02_select_mhc_tiles.py``. Downloads are serial, resumable, and written to
``.part`` files. A temporary file is promoted atomically to its final path only
after it passes GeoTIFF schema/readability validation.

Default input
-------------
data/external/quebec_canopy/selection/selected_mhc_tiles.csv

Default raster destinations
---------------------------
The ``expected_local_path`` column of the selection manifest, normally:

data/external/quebec_canopy/raw/lidar/mhc_tiles/MHC_<Feuillet20K>.tif

Outputs
-------
data/external/quebec_canopy/download/
    mhc_tile_download_manifest.csv
    mhc_raster_inventory.csv
    mhc_tile_download_audit.json

Important behavior
------------------
* Existing valid rasters are skipped unless ``--force`` is supplied.
* Interrupted downloads remain as ``<filename>.part`` and are resumed using an
  HTTP Range request on the next run.
* Existing invalid final rasters are never overwritten unless ``--force`` is
  supplied.
* Source catalogue files and INSPQ files are never modified.
* The script exits non-zero if one or more selected tiles fail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse

try:
    import numpy as np
    import pandas as pd
    import rasterio
    import requests
    from rasterio.errors import RasterioIOError
    from rasterio.windows import Window
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install pandas, numpy, requests, rasterio and "
        "urllib3 before running this script."
    ) from error


SCRIPT_NAME = "03_download_selected_mhc_tiles.py"
SCRIPT_VERSION = "1.0.0"

DATASET_ROOT = Path("data/external/quebec_canopy")
DEFAULT_MANIFEST = DATASET_ROOT / "selection" / "selected_mhc_tiles.csv"
DEFAULT_REPORT_DIR = DATASET_ROOT / "download"

DOWNLOAD_MANIFEST_FILENAME = "mhc_tile_download_manifest.csv"
RASTER_INVENTORY_FILENAME = "mhc_raster_inventory.csv"
AUDIT_FILENAME = "mhc_tile_download_audit.json"

REQUIRED_MANIFEST_COLUMNS = {
    "selection_order",
    "feuillet20k",
    "mhc_url",
    "mhc_filename",
    "expected_local_path",
}

MHC_FILENAME_PATTERN = re.compile(
    r"^MHC_(?P<sheet>[0-9A-Za-z]+)\.tif$",
    flags=re.IGNORECASE,
)
DIRECT_TIFF_SUFFIXES = {".tif", ".tiff"}
DEFAULT_USER_AGENT = (
    "VILLE-IA-quebec-canopy-downloader/1.0 "
    "(research data acquisition; contact via repository metadata)"
)
HTTP_RETRY_STATUS_CODES = (429, 500, 502, 503, 504)
SUCCESS_STATUSES = {"downloaded", "redownloaded", "existing_valid"}
FAILURE_STATUSES = {
    "download_failed",
    "downloaded_invalid",
    "existing_invalid",
    "manifest_invalid",
}

RASTER_INVENTORY_COLUMNS = [
    "feuillet20k",
    "mhc_filename",
    "raster_path",
    "source_download_status",
    "validation_status",
    "file_size_bytes",
    "sha256",
    "driver",
    "width",
    "height",
    "band_count",
    "dtypes_json",
    "nodata",
    "crs",
    "epsg",
    "is_projected",
    "linear_units",
    "resolution_x",
    "resolution_y",
    "bounds_json",
    "compression",
    "interleave",
    "is_tiled",
    "block_shapes_json",
    "overview_levels_band_1_json",
    "sample_window_count",
    "sample_pixel_count",
    "sample_valid_pixel_count",
    "sample_min",
    "sample_max",
    "warnings_json",
    "errors_json",
]


class DownloadError(RuntimeError):
    """Raised when a tile cannot be downloaded or validated safely."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download the selected MRNF MHC rasters with resume support, "
            "atomic finalization, checksums, and raster-schema validation."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Stage-2 selection manifest. Default: {DEFAULT_MANIFEST}",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help=f"Directory for download reports. Default: {DEFAULT_REPORT_DIR}",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help=(
            "Optional destination override. When omitted, each manifest row's "
            "expected_local_path is used."
        ),
    )
    parser.add_argument(
        "--start-order",
        type=int,
        default=1,
        help="First selection_order to process. Default: 1.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of manifest rows to process.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Redownload tiles even when the final file already exists. The "
            "existing final file remains in place until the replacement passes "
            "validation."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Discard an existing .part file and restart that download.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the manifest and write planned records without HTTP calls.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first failed tile. Reports are still written.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="HTTP retry count for transient failures. Default: 5.",
    )
    parser.add_argument(
        "--backoff-factor",
        type=float,
        default=1.0,
        help="Exponential HTTP retry backoff factor. Default: 1.0.",
    )
    parser.add_argument(
        "--connect-timeout-seconds",
        type=float,
        default=30.0,
        help="HTTP connection timeout. Default: 30 seconds.",
    )
    parser.add_argument(
        "--read-timeout-seconds",
        type=float,
        default=120.0,
        help="HTTP socket-read timeout. Default: 120 seconds.",
    )
    parser.add_argument(
        "--chunk-size-mib",
        type=float,
        default=8.0,
        help="Streaming write chunk size in MiB. Default: 8.",
    )
    parser.add_argument(
        "--expected-resolution-m",
        type=float,
        default=1.0,
        help="Expected MHC pixel size in metres. Default: 1.0.",
    )
    parser.add_argument(
        "--resolution-tolerance-m",
        type=float,
        default=0.01,
        help="Absolute pixel-size tolerance in metres. Default: 0.01.",
    )
    parser.add_argument(
        "--minimum-file-bytes",
        type=int,
        default=1024,
        help="Reject completed files smaller than this size. Default: 1024.",
    )
    parser.add_argument(
        "--user-agent",
        default=DEFAULT_USER_AGENT,
        help="HTTP User-Agent header.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-tile progress messages.",
    )
    args = parser.parse_args()

    if args.start_order < 1:
        parser.error("--start-order must be at least 1.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.max_retries < 0:
        parser.error("--max-retries cannot be negative.")
    if args.backoff_factor < 0:
        parser.error("--backoff-factor cannot be negative.")
    if args.connect_timeout_seconds <= 0 or args.read_timeout_seconds <= 0:
        parser.error("HTTP timeouts must be positive.")
    if args.chunk_size_mib <= 0:
        parser.error("--chunk-size-mib must be positive.")
    if args.expected_resolution_m <= 0:
        parser.error("--expected-resolution-m must be positive.")
    if args.resolution_tolerance_m < 0:
        parser.error("--resolution-tolerance-m cannot be negative.")
    if args.minimum_file_bytes < 1:
        parser.error("--minimum-file-bytes must be positive.")
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def python_scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def json_safe(value: Any) -> Any:
    converted = python_scalar(value)
    if converted is not value:
        return json_safe(converted)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    return value


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def parse_content_range_total(value: str | None) -> int | None:
    if not value:
        return None
    match = re.fullmatch(r"bytes\s+(?:\d+-\d+|\*)/(\d+|\*)", value.strip())
    if match is None or match.group(1) == "*":
        return None
    return int(match.group(1))


def safe_header_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def human_bytes(size: int | None) -> str:
    if size is None:
        return "unknown size"
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{size} B"


def build_http_session(
    *,
    max_retries: int,
    backoff_factor: float,
    user_agent: str,
) -> requests.Session:
    retry = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        status=max_retries,
        allowed_methods=frozenset({"GET", "HEAD"}),
        status_forcelist=HTTP_RETRY_STATUS_CODES,
        backoff_factor=backoff_factor,
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=2)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "image/tiff,application/octet-stream,*/*",
            "Accept-Encoding": "identity",
        }
    )
    return session


def validate_manifest(
    path: Path,
    download_dir: Path | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    manifest = pd.read_csv(path, dtype="string", keep_default_na=False)
    missing = sorted(REQUIRED_MANIFEST_COLUMNS.difference(manifest.columns))
    if missing:
        raise DownloadError(f"Selection manifest is missing columns: {missing}")
    if manifest.empty:
        raise DownloadError("Selection manifest is empty.")

    manifest = manifest.copy()
    manifest["selection_order"] = pd.to_numeric(
        manifest["selection_order"], errors="raise"
    ).astype("int64")
    for column in (
        "feuillet20k",
        "mhc_url",
        "mhc_filename",
        "expected_local_path",
    ):
        manifest[column] = manifest[column].map(normalize_text)

    if (manifest["selection_order"] < 1).any():
        raise DownloadError("selection_order values must be positive.")
    if manifest["selection_order"].duplicated().any():
        duplicates = manifest.loc[
            manifest["selection_order"].duplicated(keep=False), "selection_order"
        ].head(20).tolist()
        raise DownloadError(f"Duplicate selection_order values: {duplicates}")
    if manifest["feuillet20k"].duplicated().any():
        duplicates = manifest.loc[
            manifest["feuillet20k"].duplicated(keep=False), "feuillet20k"
        ].head(20).tolist()
        raise DownloadError(f"Duplicate feuillet20k values: {duplicates}")
    if manifest["mhc_url"].duplicated().any():
        duplicates = manifest.loc[
            manifest["mhc_url"].duplicated(keep=False), "mhc_url"
        ].head(20).tolist()
        raise DownloadError(f"Duplicate MHC URLs: {duplicates}")
    if manifest["mhc_filename"].duplicated().any():
        duplicates = manifest.loc[
            manifest["mhc_filename"].duplicated(keep=False), "mhc_filename"
        ].head(20).tolist()
        raise DownloadError(f"Duplicate MHC filenames: {duplicates}")

    resolved_paths: list[str] = []
    for row in manifest.itertuples(index=False):
        sheet = normalize_text(row.feuillet20k)
        url = normalize_text(row.mhc_url)
        filename = normalize_text(row.mhc_filename)
        expected_path = normalize_text(row.expected_local_path)

        if not sheet:
            raise DownloadError("Manifest contains an empty feuillet20k value.")
        if not validate_http_url(url):
            raise DownloadError(f"Invalid HTTP URL for {sheet}: {url!r}")

        match = MHC_FILENAME_PATTERN.fullmatch(filename)
        if match is None:
            raise DownloadError(f"Unexpected MHC filename for {sheet}: {filename!r}")
        if match.group("sheet").casefold() != sheet.casefold():
            raise DownloadError(
                f"Filename/sheet mismatch for {sheet}: {filename!r}."
            )

        url_filename = Path(urlparse(url).path).name
        if url_filename.casefold() != filename.casefold():
            raise DownloadError(
                f"URL filename mismatch for {sheet}: {url_filename!r} != {filename!r}."
            )
        if Path(filename).suffix.casefold() not in DIRECT_TIFF_SUFFIXES:
            raise DownloadError(f"Non-TIFF MHC filename for {sheet}: {filename!r}")

        if download_dir is not None:
            destination = download_dir / filename
        else:
            if not expected_path:
                raise DownloadError(
                    f"Manifest contains an empty expected_local_path for {sheet}."
                )
            destination = Path(expected_path)
            if destination.name.casefold() != filename.casefold():
                raise DownloadError(
                    f"Destination filename mismatch for {sheet}: "
                    f"{destination.name!r} != {filename!r}."
                )

        if destination.name in {"", ".", ".."}:
            raise DownloadError(f"Unsafe destination for {sheet}: {destination}")
        resolved_paths.append(str(destination))

    manifest["resolved_local_path"] = resolved_paths
    if manifest["resolved_local_path"].duplicated().any():
        duplicates = manifest.loc[
            manifest["resolved_local_path"].duplicated(keep=False),
            "resolved_local_path",
        ].head(20).tolist()
        raise DownloadError(f"Duplicate resolved destinations: {duplicates}")

    manifest = manifest.sort_values("selection_order", kind="stable").reset_index(
        drop=True
    )
    expected_orders = list(range(1, len(manifest) + 1))
    actual_orders = manifest["selection_order"].astype(int).tolist()
    contiguous = actual_orders == expected_orders

    return manifest, {
        "path": str(path),
        "sha256": sha256_file(path),
        "row_count": len(manifest),
        "columns": list(manifest.columns),
        "selection_order_min": int(manifest["selection_order"].min()),
        "selection_order_max": int(manifest["selection_order"].max()),
        "selection_order_contiguous_from_one": contiguous,
        "unique_sheet_count": int(manifest["feuillet20k"].nunique()),
        "unique_url_count": int(manifest["mhc_url"].nunique()),
        "unique_filename_count": int(manifest["mhc_filename"].nunique()),
        "unique_destination_count": int(manifest["resolved_local_path"].nunique()),
        "download_dir_override": str(download_dir) if download_dir else None,
    }


def small_validation_windows(width: int, height: int) -> list[Window]:
    sample_size = min(32, width, height)
    if sample_size <= 0:
        return []

    positions = {
        (0, 0),
        (max(0, width - sample_size), 0),
        (0, max(0, height - sample_size)),
        (max(0, width - sample_size), max(0, height - sample_size)),
        (
            max(0, (width - sample_size) // 2),
            max(0, (height - sample_size) // 2),
        ),
    }
    return [
        Window(col_off, row_off, sample_size, sample_size)
        for col_off, row_off in sorted(positions)
    ]


def inspect_raster(
    path: Path,
    *,
    expected_resolution_m: float,
    resolution_tolerance_m: float,
    minimum_file_bytes: int,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    result: dict[str, Any] = {
        "raster_path": str(path),
        "exists": path.is_file(),
        "validation_status": "FAIL",
        "errors": errors,
        "warnings": warnings,
    }
    if not path.is_file():
        errors.append("Raster file does not exist.")
        return result

    file_size = path.stat().st_size
    result["file_size_bytes"] = file_size
    if file_size < minimum_file_bytes:
        errors.append(
            f"File is smaller than minimum_file_bytes: {file_size} < "
            f"{minimum_file_bytes}."
        )
        return result

    try:
        with rasterio.open(path) as source:
            result.update(
                {
                    "driver": source.driver,
                    "width": int(source.width),
                    "height": int(source.height),
                    "band_count": int(source.count),
                    "dtypes": list(source.dtypes),
                    "nodata": python_scalar(source.nodata),
                    "nodatavals": [python_scalar(value) for value in source.nodatavals],
                    "crs": str(source.crs) if source.crs is not None else None,
                    "epsg": source.crs.to_epsg() if source.crs is not None else None,
                    "is_projected": (
                        bool(source.crs.is_projected)
                        if source.crs is not None
                        else None
                    ),
                    "linear_units": (
                        source.crs.linear_units if source.crs is not None else None
                    ),
                    "resolution_x": float(abs(source.transform.a)),
                    "resolution_y": float(abs(source.transform.e)),
                    "transform": [float(value) for value in source.transform[:6]],
                    "bounds": [float(value) for value in source.bounds],
                    "compression": (
                        source.compression.value
                        if source.compression is not None
                        else None
                    ),
                    "interleave": (
                        source.interleaving.value
                        if source.interleaving is not None
                        else None
                    ),
                    "is_tiled": bool(source.is_tiled),
                    "block_shapes": [list(shape) for shape in source.block_shapes],
                    "color_interpretations": [
                        item.name for item in source.colorinterp
                    ],
                    "descriptions": list(source.descriptions),
                    "overview_levels_band_1": (
                        source.overviews(1) if source.count >= 1 else []
                    ),
                    "dataset_tag_keys": sorted(source.tags().keys()),
                }
            )

            if source.driver != "GTiff":
                errors.append(f"Expected GTiff driver, observed {source.driver!r}.")
            if source.width <= 0 or source.height <= 0:
                errors.append("Raster dimensions must be positive.")
            if source.count != 1:
                errors.append(f"Expected exactly one band, observed {source.count}.")
            if source.crs is None:
                errors.append("Raster CRS is missing.")
            elif not source.crs.is_projected:
                errors.append("Raster CRS is not projected.")
            else:
                units = normalize_text(source.crs.linear_units).casefold()
                if units not in {"metre", "meter", "metres", "meters", "m"}:
                    errors.append(
                        f"Expected metre-based projected CRS, observed units {units!r}."
                    )

            resolution_x = float(abs(source.transform.a))
            resolution_y = float(abs(source.transform.e))
            for axis, resolution in (("x", resolution_x), ("y", resolution_y)):
                if not math.isfinite(resolution) or resolution <= 0:
                    errors.append(f"Invalid {axis}-resolution: {resolution!r}.")
                elif abs(resolution - expected_resolution_m) > resolution_tolerance_m:
                    errors.append(
                        f"Unexpected {axis}-resolution: {resolution:.12g} m; "
                        f"expected {expected_resolution_m} ± "
                        f"{resolution_tolerance_m} m."
                    )

            bounds = [float(value) for value in source.bounds]
            if not all(math.isfinite(value) for value in bounds):
                errors.append("Raster bounds contain non-finite values.")
            elif bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                errors.append(f"Raster bounds are not ordered: {bounds}.")

            sample_windows = small_validation_windows(source.width, source.height)
            sample_pixel_count = 0
            sample_valid_pixel_count = 0
            sample_min: float | None = None
            sample_max: float | None = None
            for window in sample_windows:
                sampled = source.read(1, window=window, masked=True)
                sample_pixel_count += int(sampled.size)
                sample_valid_pixel_count += int(sampled.count())
                if sampled.count() > 0:
                    compressed = sampled.compressed()
                    local_min = float(np.min(compressed))
                    local_max = float(np.max(compressed))
                    sample_min = (
                        local_min if sample_min is None else min(sample_min, local_min)
                    )
                    sample_max = (
                        local_max if sample_max is None else max(sample_max, local_max)
                    )

            result.update(
                {
                    "sample_window_count": len(sample_windows),
                    "sample_pixel_count": sample_pixel_count,
                    "sample_valid_pixel_count": sample_valid_pixel_count,
                    "sample_min": sample_min,
                    "sample_max": sample_max,
                }
            )
            if sample_pixel_count == 0:
                errors.append("No raster sample window could be read.")
            elif sample_valid_pixel_count == 0:
                warnings.append(
                    "All pixels in the small validation windows were nodata; "
                    "full valid-pixel coverage remains to be measured later."
                )

    except (RasterioIOError, OSError, ValueError) as error:
        errors.append(f"Rasterio could not read the file: {error}")

    result["validation_status"] = "PASS" if not errors else "FAIL"
    return result


def stream_download(
    session: requests.Session,
    *,
    url: str,
    part_path: Path,
    resume: bool,
    timeout: tuple[float, float],
    chunk_size_bytes: int,
) -> dict[str, Any]:
    part_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and part_path.exists():
        part_path.unlink()

    bytes_before = part_path.stat().st_size if part_path.exists() else 0
    headers: dict[str, str] = {}
    if resume and bytes_before > 0:
        headers["Range"] = f"bytes={bytes_before}-"

    request_started = time.monotonic()
    with session.get(url, headers=headers, stream=True, timeout=timeout) as response:
        status_code = int(response.status_code)
        content_range = response.headers.get("Content-Range")
        content_length = safe_header_int(response.headers.get("Content-Length"))
        remote_total = parse_content_range_total(content_range)
        resumed = False
        restarted = False
        mode = "wb"

        if status_code == 206 and bytes_before > 0:
            mode = "ab"
            resumed = True
            if remote_total is None and content_length is not None:
                remote_total = bytes_before + content_length
        elif status_code == 200:
            mode = "wb"
            restarted = bytes_before > 0
            bytes_before = 0
            remote_total = content_length
        elif status_code == 416 and bytes_before > 0:
            remote_total = parse_content_range_total(content_range)
            if remote_total is not None and remote_total == bytes_before:
                return {
                    "http_status": status_code,
                    "bytes_before": bytes_before,
                    "bytes_written_this_request": 0,
                    "part_size_bytes": bytes_before,
                    "remote_total_bytes": remote_total,
                    "resumed": True,
                    "restarted": False,
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                    "content_type": response.headers.get("Content-Type"),
                    "elapsed_seconds": time.monotonic() - request_started,
                    "range_already_complete": True,
                }
            raise DownloadError(
                f"Server rejected the Range request with HTTP 416; "
                f"local part size={bytes_before}, remote total={remote_total}."
            )
        else:
            body_preview = ""
            try:
                body_preview = response.text[:500].replace("\n", " ")
            except Exception:
                body_preview = ""
            raise DownloadError(
                f"Unexpected HTTP {status_code} for {url}. "
                f"Response preview: {body_preview!r}"
            )

        bytes_written = 0
        with part_path.open(mode) as output:
            for chunk in response.iter_content(chunk_size=chunk_size_bytes):
                if not chunk:
                    continue
                output.write(chunk)
                bytes_written += len(chunk)
            output.flush()
            os.fsync(output.fileno())

        part_size = part_path.stat().st_size
        if remote_total is not None and part_size != remote_total:
            raise DownloadError(
                f"Incomplete response for {url}: local part size={part_size}, "
                f"remote total={remote_total}. The .part file was retained."
            )

        return {
            "http_status": status_code,
            "bytes_before": bytes_before,
            "bytes_written_this_request": bytes_written,
            "part_size_bytes": part_size,
            "remote_total_bytes": remote_total,
            "resumed": resumed,
            "restarted": restarted,
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
            "content_type": response.headers.get("Content-Type"),
            "elapsed_seconds": time.monotonic() - request_started,
            "range_already_complete": False,
        }


def base_result_record(row: Mapping[str, Any]) -> dict[str, Any]:
    record = {str(key): python_scalar(value) for key, value in row.items()}
    record.update(
        {
            "download_status": "pending",
            "actual_local_path": normalize_text(row.get("resolved_local_path")),
            "part_path": "",
            "started_at_utc": None,
            "completed_at_utc": None,
            "http_status": None,
            "resumed": False,
            "restarted": False,
            "bytes_before": 0,
            "bytes_written_this_request": 0,
            "remote_total_bytes": None,
            "file_size_bytes": None,
            "sha256": None,
            "etag": None,
            "last_modified": None,
            "content_type": None,
            "elapsed_seconds": None,
            "stale_part_removed": False,
            "error": "",
        }
    )
    return record


def flatten_raster_inventory(
    *,
    sheet: str,
    filename: str,
    path: Path,
    source_status: str,
    inspection: Mapping[str, Any],
    sha256: str | None,
) -> dict[str, Any]:
    return {
        "feuillet20k": sheet,
        "mhc_filename": filename,
        "raster_path": str(path),
        "source_download_status": source_status,
        "validation_status": inspection.get("validation_status"),
        "file_size_bytes": inspection.get("file_size_bytes"),
        "sha256": sha256,
        "driver": inspection.get("driver"),
        "width": inspection.get("width"),
        "height": inspection.get("height"),
        "band_count": inspection.get("band_count"),
        "dtypes_json": json.dumps(inspection.get("dtypes", []), ensure_ascii=False),
        "nodata": inspection.get("nodata"),
        "crs": inspection.get("crs"),
        "epsg": inspection.get("epsg"),
        "is_projected": inspection.get("is_projected"),
        "linear_units": inspection.get("linear_units"),
        "resolution_x": inspection.get("resolution_x"),
        "resolution_y": inspection.get("resolution_y"),
        "bounds_json": json.dumps(inspection.get("bounds", [])),
        "compression": inspection.get("compression"),
        "interleave": inspection.get("interleave"),
        "is_tiled": inspection.get("is_tiled"),
        "block_shapes_json": json.dumps(inspection.get("block_shapes", [])),
        "overview_levels_band_1_json": json.dumps(
            inspection.get("overview_levels_band_1", [])
        ),
        "sample_window_count": inspection.get("sample_window_count"),
        "sample_pixel_count": inspection.get("sample_pixel_count"),
        "sample_valid_pixel_count": inspection.get("sample_valid_pixel_count"),
        "sample_min": inspection.get("sample_min"),
        "sample_max": inspection.get("sample_max"),
        "warnings_json": json.dumps(
            inspection.get("warnings", []), ensure_ascii=False
        ),
        "errors_json": json.dumps(inspection.get("errors", []), ensure_ascii=False),
    }


def write_csv_atomic(
    rows: Iterable[Mapping[str, Any]],
    path: Path,
    *,
    columns: list[str] | None = None,
) -> None:
    materialized = list(rows)
    frame = pd.DataFrame(materialized)
    if columns is not None:
        for column in columns:
            if column not in frame.columns:
                frame[column] = pd.Series(dtype="object")
        extra_columns = [
            column for column in frame.columns if column not in columns
        ]
        frame = frame[[*columns, *extra_columns]]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def write_json_atomic(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def output_metadata(path: Path, row_count: int | None = None) -> dict[str, Any]:
    result = {
        "path": str(path),
        "exists": path.is_file(),
    }
    if path.is_file():
        result.update(
            {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if row_count is not None:
        result["row_count"] = row_count
    return result


def build_audit(
    *,
    args: argparse.Namespace,
    manifest_report: Mapping[str, Any],
    download_records: list[Mapping[str, Any]],
    inventory_records: list[Mapping[str, Any]],
    report_dir: Path,
    started_at_utc: str,
    completed_at_utc: str,
    interrupted: bool,
) -> dict[str, Any]:
    status_counts = Counter(
        normalize_text(row.get("download_status")) for row in download_records
    )
    attempted = sum(
        count
        for status, count in status_counts.items()
        if status not in {"not_processed", "planned"}
    )
    failures = sum(status_counts.get(status, 0) for status in FAILURE_STATUSES)
    successes = sum(status_counts.get(status, 0) for status in SUCCESS_STATUSES)
    planned = status_counts.get("planned", 0)

    inventory_status_counts = Counter(
        normalize_text(row.get("validation_status")) for row in inventory_records
    )
    downloaded_bytes = sum(
        int(row.get("bytes_written_this_request") or 0) for row in download_records
    )
    final_file_bytes = sum(
        int(row.get("file_size_bytes") or 0)
        for row in download_records
        if normalize_text(row.get("download_status")) in SUCCESS_STATUSES
    )

    if interrupted:
        overall_status = "INTERRUPTED"
    elif failures:
        overall_status = "FAIL"
    elif args.dry_run:
        overall_status = "DRY_RUN_PASS"
    else:
        overall_status = "PASS"

    download_manifest_path = report_dir / DOWNLOAD_MANIFEST_FILENAME
    raster_inventory_path = report_dir / RASTER_INVENTORY_FILENAME

    return {
        "status": overall_status,
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "started_at_utc": started_at_utc,
            "completed_at_utc": completed_at_utc,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "requests_version": requests.__version__,
            "rasterio_version": rasterio.__version__,
        },
        "parameters": {
            "manifest": str(args.manifest),
            "report_dir": str(args.report_dir),
            "download_dir_override": (
                str(args.download_dir) if args.download_dir is not None else None
            ),
            "start_order": args.start_order,
            "limit": args.limit,
            "force": args.force,
            "resume": not args.no_resume,
            "dry_run": args.dry_run,
            "fail_fast": args.fail_fast,
            "max_retries": args.max_retries,
            "backoff_factor": args.backoff_factor,
            "connect_timeout_seconds": args.connect_timeout_seconds,
            "read_timeout_seconds": args.read_timeout_seconds,
            "chunk_size_mib": args.chunk_size_mib,
            "expected_resolution_m": args.expected_resolution_m,
            "resolution_tolerance_m": args.resolution_tolerance_m,
            "minimum_file_bytes": args.minimum_file_bytes,
        },
        "input_manifest": dict(manifest_report),
        "download_summary": {
            "manifest_row_count": len(download_records),
            "attempted_row_count": attempted,
            "successful_row_count": successes,
            "failed_row_count": failures,
            "planned_row_count": planned,
            "not_processed_row_count": status_counts.get("not_processed", 0),
            "status_counts": dict(sorted(status_counts.items())),
            "resumed_request_count": sum(
                bool(row.get("resumed")) for row in download_records
            ),
            "restarted_request_count": sum(
                bool(row.get("restarted")) for row in download_records
            ),
            "bytes_written_this_run": downloaded_bytes,
            "successful_final_file_bytes": final_file_bytes,
            "successful_final_file_size_human": human_bytes(final_file_bytes),
        },
        "raster_validation_summary": {
            "inventory_row_count": len(inventory_records),
            "status_counts": dict(sorted(inventory_status_counts.items())),
            "epsg_counts": dict(
                sorted(
                    Counter(
                        str(row.get("epsg"))
                        for row in inventory_records
                        if row.get("epsg") is not None
                    ).items()
                )
            ),
            "dtype_profiles": dict(
                sorted(
                    Counter(
                        normalize_text(row.get("dtypes_json"))
                        for row in inventory_records
                        if normalize_text(row.get("dtypes_json"))
                    ).items()
                )
            ),
            "resolution_profiles": dict(
                sorted(
                    Counter(
                        f"{row.get('resolution_x')} x {row.get('resolution_y')}"
                        for row in inventory_records
                        if row.get("resolution_x") is not None
                        and row.get("resolution_y") is not None
                    ).items()
                )
            ),
        },
        "outputs": {
            "download_manifest": output_metadata(
                download_manifest_path, len(download_records)
            ),
            "raster_inventory": output_metadata(
                raster_inventory_path, len(inventory_records)
            ),
        },
        "next_step": (
            "Inspect failures and rerun the downloader; valid completed files will "
            "be skipped and retained .part files will resume."
            if failures or interrupted
            else (
                "Dry run complete; rerun without --dry-run to acquire the rasters."
                if args.dry_run
                else (
                    "Use the validated MHC rasters and the tract/tile crosswalk to "
                    "compute tract-level valid-pixel coverage and canopy-height "
                    "features in a separate processing script."
                )
            )
        ),
    }


def main() -> int:
    args = parse_arguments()
    started_at_utc = utc_now()
    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    download_manifest_path = report_dir / DOWNLOAD_MANIFEST_FILENAME
    raster_inventory_path = report_dir / RASTER_INVENTORY_FILENAME
    audit_path = report_dir / AUDIT_FILENAME

    manifest, manifest_report = validate_manifest(args.manifest, args.download_dir)
    scope = manifest.loc[manifest["selection_order"] >= args.start_order].copy()
    if args.limit is not None:
        scope = scope.head(args.limit)
    scoped_orders = set(scope["selection_order"].astype(int).tolist())

    session = build_http_session(
        max_retries=args.max_retries,
        backoff_factor=args.backoff_factor,
        user_agent=args.user_agent,
    )
    timeout = (args.connect_timeout_seconds, args.read_timeout_seconds)
    chunk_size_bytes = max(1, int(args.chunk_size_mib * 1024 * 1024))

    download_records: list[dict[str, Any]] = []
    inventory_records: list[dict[str, Any]] = []
    interrupted = False
    stop_requested = False

    manifest_rows = [row._asdict() for row in manifest.itertuples(index=False)]
    scope_total = len(scope)
    scope_position = 0

    try:
        for row in manifest_rows:
            record = base_result_record(row)
            order = int(row["selection_order"])
            sheet = normalize_text(row["feuillet20k"])
            filename = normalize_text(row["mhc_filename"])
            url = normalize_text(row["mhc_url"])
            destination = Path(normalize_text(row["resolved_local_path"]))
            part_path = destination.with_name(destination.name + ".part")
            record["part_path"] = str(part_path)

            if order not in scoped_orders or stop_requested:
                record["download_status"] = "not_processed"
                download_records.append(record)
                continue

            scope_position += 1
            prefix = f"[{scope_position}/{scope_total}] {filename}"
            record["started_at_utc"] = utc_now()

            if args.dry_run:
                record["download_status"] = "planned"
                record["completed_at_utc"] = utc_now()
                download_records.append(record)
                if not args.quiet:
                    print(f"{prefix}: planned -> {destination}", flush=True)
                write_csv_atomic(download_records, download_manifest_path)
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)

            try:
                if destination.exists() and not args.force:
                    inspection = inspect_raster(
                        destination,
                        expected_resolution_m=args.expected_resolution_m,
                        resolution_tolerance_m=args.resolution_tolerance_m,
                        minimum_file_bytes=args.minimum_file_bytes,
                    )
                    if inspection["validation_status"] == "PASS":
                        checksum = sha256_file(destination)
                        record.update(
                            {
                                "download_status": "existing_valid",
                                "file_size_bytes": destination.stat().st_size,
                                "sha256": checksum,
                            }
                        )
                        if part_path.exists():
                            part_path.unlink()
                            record["stale_part_removed"] = True
                        inventory_records.append(
                            flatten_raster_inventory(
                                sheet=sheet,
                                filename=filename,
                                path=destination,
                                source_status="existing_valid",
                                inspection=inspection,
                                sha256=checksum,
                            )
                        )
                        if not args.quiet:
                            print(
                                f"{prefix}: existing valid "
                                f"({human_bytes(destination.stat().st_size)})",
                                flush=True,
                            )
                    else:
                        record["download_status"] = "existing_invalid"
                        record["file_size_bytes"] = destination.stat().st_size
                        record["error"] = "; ".join(inspection["errors"])
                        inventory_records.append(
                            flatten_raster_inventory(
                                sheet=sheet,
                                filename=filename,
                                path=destination,
                                source_status="existing_invalid",
                                inspection=inspection,
                                sha256=None,
                            )
                        )
                        if not args.quiet:
                            print(
                                f"{prefix}: existing INVALID; rerun with --force. "
                                f"{record['error']}",
                                file=sys.stderr,
                                flush=True,
                            )
                else:
                    if args.force and part_path.exists():
                        part_path.unlink()

                    transfer = stream_download(
                        session,
                        url=url,
                        part_path=part_path,
                        resume=not args.no_resume and not args.force,
                        timeout=timeout,
                        chunk_size_bytes=chunk_size_bytes,
                    )
                    record.update(transfer)

                    inspection = inspect_raster(
                        part_path,
                        expected_resolution_m=args.expected_resolution_m,
                        resolution_tolerance_m=args.resolution_tolerance_m,
                        minimum_file_bytes=args.minimum_file_bytes,
                    )
                    if inspection["validation_status"] != "PASS":
                        record["download_status"] = "downloaded_invalid"
                        record["file_size_bytes"] = (
                            part_path.stat().st_size if part_path.exists() else None
                        )
                        record["error"] = "; ".join(inspection["errors"])
                        inventory_records.append(
                            flatten_raster_inventory(
                                sheet=sheet,
                                filename=filename,
                                path=part_path,
                                source_status="downloaded_invalid",
                                inspection=inspection,
                                sha256=None,
                            )
                        )
                        if not args.quiet:
                            print(
                                f"{prefix}: downloaded file INVALID; .part retained. "
                                f"{record['error']}",
                                file=sys.stderr,
                                flush=True,
                            )
                    else:
                        checksum = sha256_file(part_path)
                        file_size = part_path.stat().st_size
                        os.replace(part_path, destination)
                        final_status = "redownloaded" if args.force else "downloaded"
                        record.update(
                            {
                                "download_status": final_status,
                                "file_size_bytes": file_size,
                                "sha256": checksum,
                            }
                        )
                        inventory_records.append(
                            flatten_raster_inventory(
                                sheet=sheet,
                                filename=filename,
                                path=destination,
                                source_status=final_status,
                                inspection={
                                    **inspection,
                                    "raster_path": str(destination),
                                },
                                sha256=checksum,
                            )
                        )
                        if not args.quiet:
                            mode_note = " resumed" if record.get("resumed") else ""
                            print(
                                f"{prefix}: {final_status}{mode_note} "
                                f"({human_bytes(file_size)})",
                                flush=True,
                            )

            except (requests.RequestException, DownloadError, OSError) as error:
                record["download_status"] = "download_failed"
                record["error"] = str(error)
                record["file_size_bytes"] = (
                    part_path.stat().st_size if part_path.exists() else None
                )
                if not args.quiet:
                    print(
                        f"{prefix}: FAILED: {error}",
                        file=sys.stderr,
                        flush=True,
                    )

            record["completed_at_utc"] = utc_now()
            download_records.append(record)
            write_csv_atomic(download_records, download_manifest_path)
            write_csv_atomic(
                inventory_records,
                raster_inventory_path,
                columns=RASTER_INVENTORY_COLUMNS,
            )

            if (
                args.fail_fast
                and normalize_text(record["download_status"]) in FAILURE_STATUSES
            ):
                stop_requested = True

    except KeyboardInterrupt:
        interrupted = True
        print(
            "\nInterrupted. Completed records and resumable .part files are being "
            "preserved.",
            file=sys.stderr,
            flush=True,
        )
    finally:
        session.close()

    # Ensure every manifest row appears in the operational manifest even after an
    # interruption or fail-fast stop.
    recorded_orders = {
        int(record["selection_order"])
        for record in download_records
        if record.get("selection_order") is not None
    }
    for row in manifest_rows:
        order = int(row["selection_order"])
        if order in recorded_orders:
            continue
        record = base_result_record(row)
        destination = Path(normalize_text(row["resolved_local_path"]))
        record["part_path"] = str(destination.with_name(destination.name + ".part"))
        record["download_status"] = "not_processed"
        download_records.append(record)

    download_records.sort(key=lambda item: int(item["selection_order"]))
    inventory_records.sort(
        key=lambda item: (
            normalize_text(item.get("feuillet20k")),
            normalize_text(item.get("raster_path")),
        )
    )
    write_csv_atomic(download_records, download_manifest_path)
    write_csv_atomic(
                inventory_records,
                raster_inventory_path,
                columns=RASTER_INVENTORY_COLUMNS,
            )

    completed_at_utc = utc_now()
    audit = build_audit(
        args=args,
        manifest_report=manifest_report,
        download_records=download_records,
        inventory_records=inventory_records,
        report_dir=report_dir,
        started_at_utc=started_at_utc,
        completed_at_utc=completed_at_utc,
        interrupted=interrupted,
    )
    write_json_atomic(audit, audit_path)

    if not args.quiet:
        print("\nSaved:")
        print(download_manifest_path)
        print(raster_inventory_path)
        print(audit_path)
        print(f"Status: {audit['status']}")
        print(
            "Successful: "
            f"{audit['download_summary']['successful_row_count']} / "
            f"{audit['download_summary']['attempted_row_count']} attempted"
        )

    if interrupted:
        return 130
    return 0 if audit["status"] in {"PASS", "DRY_RUN_PASS"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
