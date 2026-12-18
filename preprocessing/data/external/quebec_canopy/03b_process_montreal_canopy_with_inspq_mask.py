#!/usr/bin/env python3
"""Build corrected Montréal tract canopy features using an INSPQ canopy mask.

This stage fixes the semantic limitation of the preceding unmasked MHC
processor. The MRNF model-height-canopy (MHC) raster can contain elevated
non-vegetation surfaces, so MHC values are used here only where the pixel
centre falls inside the official INSPQ Montréal canopy polygons.

Per selected MHC tile, the script:

1. downloads or resumes one temporary GeoTIFF;
2. validates and hashes the raster;
3. reads only the INSPQ polygons intersecting that raster's bounding box;
4. intersects those polygons with the assigned Montréal benchmark tracts;
5. accumulates vector canopy area plus masked MHC height statistics;
6. writes immutable per-tile tract contributions and a durable checkpoint;
7. deletes the temporary GeoTIFF; and
8. rebuilds the final 540-tract feature table deterministically.

Feature contract
----------------
* The INSPQ vector mask defines the >=2 m canopy footprint.
* ``canopy_area_ge_2m_m2`` is the exact polygonal INSPQ-mask area accumulated
  across the selected raster extents.
* >=3 m and >=7 m areas are 1 m raster pixel counts inside the INSPQ mask.
* Height moments use finite, source-valid masked MHC pixels with MHC >=2 m.
* Raster inclusion uses the pixel-centre rule (``all_touched=False``).
* Raw MHC GeoTIFFs are deleted only after durable contribution/checkpoint writes.

The earlier unmasked outputs are not modified. Corrected outputs are written to
``output/montreal_ugnn_inspq_masked`` until they are reviewed and promoted.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import pyogrio
    import rasterio
    import requests
    from pyproj import CRS
    from rasterio.errors import RasterioIOError
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds
    from requests.adapters import HTTPAdapter
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, mapping
    from shapely.ops import unary_union
    from shapely.validation import explain_validity
    from urllib3.util.retry import Retry
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install geopandas, pandas, numpy, pyarrow, "
        "pyogrio, pyproj, requests, rasterio, shapely and urllib3 before "
        "running this script."
    ) from error

try:
    from shapely import make_valid
except ImportError:

    def make_valid(geometry):
        return geometry if geometry.is_valid else geometry.buffer(0)


SCRIPT_NAME = "03b_process_montreal_canopy_with_inspq_mask.py"
SCRIPT_VERSION = "1.0.0"

DATASET_ROOT = Path("data/external/quebec_canopy")
SELECTION_ROOT = DATASET_ROOT / "selection" / "montreal_ugnn"
DEFAULT_MANIFEST = SELECTION_ROOT / "selected_mhc_tiles_montreal_ugnn.csv"
DEFAULT_CROSSWALK = SELECTION_ROOT / "tract_mhc_tile_crosswalk_montreal_ugnn.parquet"
DEFAULT_COVERAGE = SELECTION_ROOT / "tract_mhc_coverage_montreal_ugnn.csv"
DEFAULT_BENCHMARK = (
    Path("urban_graph_benchmark")
    / "outputs"
    / "mtl_311_water_v0"
    / "datasets"
    / "tract_static_features.parquet"
)
DEFAULT_TRACT_FRAME = (
    Path("data/spatial_frame_population_2021")
    / "output"
    / "clean_quebec_census_tract_spatial_frame_with_population_2021.parquet"
)
DEFAULT_INSPQ_GDB = DATASET_ROOT / "raw" / "inspq" / "Canop_Montreal.gdb"
DEFAULT_INSPQ_LAYER = "Canop_RMR_"
DEFAULT_TEMPORARY_RASTER_DIR = DATASET_ROOT / "work" / "mhc_tiles"
DEFAULT_PROCESSING_DIR = DATASET_ROOT / "processing" / "montreal_ugnn_inspq_masked"
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "output" / "montreal_ugnn_inspq_masked"

PROCESSING_MANIFEST_FILENAME = "inspq_masked_tile_processing_manifest.csv"
RASTER_INVENTORY_FILENAME = "inspq_masked_mhc_raster_inventory.csv"
AUDIT_FILENAME = "inspq_masked_streaming_processing_audit.json"
FEATURE_PARQUET_FILENAME = "montreal_tract_canopy_features_inspq_masked.parquet"
FEATURE_CSV_FILENAME = "montreal_tract_canopy_features_inspq_masked.csv"
FEATURE_DICTIONARY_FILENAME = "canopy_feature_dictionary_inspq_masked.json"

EXPECTED_BENCHMARK_TRACTS = 540
EXPECTED_STORAGE_POLICY = "temporary_delete_after_checkpoint"
DEFAULT_USER_AGENT = (
    "VILLE-IA-INSPQ-masked-MHC-streaming-processor/1.0 "
    "(research data processing; contact via repository metadata)"
)
HTTP_RETRY_STATUS_CODES = (429, 500, 502, 503, 504)
MHC_FILENAME_PATTERN = re.compile(r"^MHC_(?P<sheet>[^/]+)\.tif$", re.IGNORECASE)
SAFE_FIELD_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

REQUIRED_MANIFEST_COLUMNS = {
    "selection_order",
    "feuillet20k",
    "mhc_url",
    "mhc_filename",
    "temporary_local_path",
    "storage_policy",
    "retain_raster_after_processing",
}
REQUIRED_CROSSWALK_COLUMNS = {
    "benchmark_order",
    "zone_id",
    "unit_id",
    "feuillet20k",
    "mhc_url",
    "mhc_filename",
    "intersection_area_m2",
    "fraction_of_tract_area",
}
REQUIRED_COVERAGE_COLUMNS = {
    "benchmark_order",
    "zone_id",
    "unit_id",
    "tract_area_m2",
    "mhc_catalog_coverage_area_m2",
    "mhc_catalog_coverage_fraction",
    "mhc_catalog_coverage_status",
    "intersecting_tile_count",
}

CONTRIBUTION_COLUMNS = [
    "benchmark_order",
    "zone_id",
    "unit_id",
    "selection_order",
    "feuillet20k",
    "expected_intersection_area_m2",
    "tract_rasterized_intersection_pixel_count",
    "tract_rasterized_intersection_area_m2",
    "inspq_candidate_feature_count",
    "inspq_vector_canopy_area_m2",
    "inspq_rasterized_canopy_pixel_count",
    "inspq_rasterized_canopy_area_m2",
    "masked_source_valid_pixel_count",
    "masked_nodata_or_nonfinite_pixel_count",
    "masked_negative_value_pixel_count",
    "masked_mhc_valid_pixel_count",
    "masked_mhc_valid_area_m2",
    "masked_mhc_below_2m_pixel_count",
    "masked_mhc_below_2m_area_m2",
    "masked_mhc_pixel_count_ge_2m",
    "masked_mhc_area_ge_2m_m2",
    "canopy_height_ge_2m_sum_m",
    "canopy_height_ge_2m_sum_squares_m2",
    "canopy_height_ge_2m_min_m",
    "canopy_height_ge_2m_max_m",
    "canopy_pixel_count_ge_3m",
    "canopy_area_ge_3m_m2",
    "canopy_pixel_count_ge_7m",
    "canopy_area_ge_7m_m2",
    "height_warning_pixel_count",
    "pixel_area_m2",
]


class ProcessingError(RuntimeError):
    """Raised when an input or tile violates the corrected canopy contract."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream the seven Montréal MHC tiles through the official INSPQ "
            "canopy mask and build corrected 540-tract features."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--crosswalk", type=Path, default=DEFAULT_CROSSWALK)
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--benchmark-table", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--tract-frame", type=Path, default=DEFAULT_TRACT_FRAME)
    parser.add_argument("--inspq-gdb", type=Path, default=DEFAULT_INSPQ_GDB)
    parser.add_argument("--inspq-layer", default=DEFAULT_INSPQ_LAYER)
    parser.add_argument("--gridcode-field", default="gridcode")
    parser.add_argument("--gridcode-value", type=int, default=1)
    parser.add_argument("--processing-dir", type=Path, default=DEFAULT_PROCESSING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--temporary-raster-dir",
        type=Path,
        default=None,
        help=(
            "Override manifest temporary_local_path values. By default, the "
            "Montréal manifest paths are used."
        ),
    )
    parser.add_argument(
        "--expected-tract-count", type=int, default=EXPECTED_BENCHMARK_TRACTS
    )
    parser.add_argument("--start-order", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess selected tiles even when corrected checkpoints exist.",
    )
    parser.add_argument(
        "--keep-rasters",
        action="store_true",
        help="Debug-only override retaining processed MHC GeoTIFFs.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Discard a partial download and restart the current tile.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all non-raster inputs and write a plan without downloading.",
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--backoff-factor", type=float, default=1.0)
    parser.add_argument("--connect-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--read-timeout-seconds", type=float, default=180.0)
    parser.add_argument("--chunk-size-mib", type=float, default=8.0)
    parser.add_argument("--expected-resolution-m", type=float, default=1.0)
    parser.add_argument("--resolution-tolerance-m", type=float, default=0.01)
    parser.add_argument("--minimum-file-bytes", type=int, default=1024)
    parser.add_argument(
        "--negative-tolerance-m",
        type=float,
        default=-1e-6,
        help="Masked finite MHC values below this tolerance are invalid.",
    )
    parser.add_argument(
        "--height-warning-threshold-m",
        type=float,
        default=80.0,
        help=(
            "Masked canopy heights above this value are counted for audit but "
            "not removed. Default: 80 m."
        ),
    )
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.expected_tract_count < 1:
        parser.error("--expected-tract-count must be positive.")
    if args.start_order < 1:
        parser.error("--start-order must be at least 1.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.max_retries < 0 or args.backoff_factor < 0:
        parser.error("Retry values cannot be negative.")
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
    if args.negative_tolerance_m > 0:
        parser.error("--negative-tolerance-m must be zero or negative.")
    if args.height_warning_threshold_m <= 2.0:
        parser.error("--height-warning-threshold-m must exceed 2 m.")
    if not SAFE_FIELD_PATTERN.fullmatch(args.gridcode_field):
        parser.error("--gridcode-field must be a simple safe field name.")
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


def canonicalize_tract_id(value: Any) -> str:
    text = normalize_text(value)
    if not text:
        return ""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    if not math.isfinite(number):
        return ""
    return f"{number:.2f}"


def parse_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = normalize_text(value).casefold()
    if text in {"true", "1", "yes", "y", "oui", "vrai"}:
        return True
    if text in {"false", "0", "no", "n", "non", "faux", ""}:
        return False
    raise ProcessingError(f"Cannot parse boolean value {value!r}.")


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


def directory_manifest(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        raise FileNotFoundError(path)
    records: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    total_size = 0
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = file_path.relative_to(path).as_posix()
        size = file_path.stat().st_size
        checksum = sha256_file(file_path)
        total_size += size
        record = {"relative_path": relative, "size_bytes": size, "sha256": checksum}
        records.append(record)
        digest.update(json.dumps(record, sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
    return {
        "path": str(path),
        "exists": True,
        "file_count": len(records),
        "size_bytes": total_size,
        "manifest_sha256": digest.hexdigest(),
        "files": records,
    }


def path_record(path: Path, row_count: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if path.is_file():
        record["size_bytes"] = path.stat().st_size
        record["sha256"] = sha256_file(path)
    elif path.is_dir():
        directory = directory_manifest(path)
        record.update({key: value for key, value in directory.items() if key != "files"})
    if row_count is not None:
        record["row_count"] = int(row_count)
    return record


def fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_csv(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    table.to_csv(temporary, index=False)
    fsync_file(temporary)
    os.replace(temporary, path)


def atomic_write_parquet(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    table.to_parquet(temporary, index=False)
    fsync_file(temporary)
    os.replace(temporary, path)


def validate_required_columns(
    table: pd.DataFrame, required: set[str], label: str
) -> None:
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ProcessingError(f"{label} is missing required columns: {missing}")


def polygonal_only(geometry):
    if geometry is None or geometry.is_empty:
        return GeometryCollection()
    repaired = make_valid(geometry)
    if isinstance(repaired, (Polygon, MultiPolygon)):
        return repaired
    if isinstance(repaired, GeometryCollection):
        parts = [
            part
            for part in repaired.geoms
            if isinstance(part, (Polygon, MultiPolygon)) and not part.is_empty
        ]
        return unary_union(parts) if parts else GeometryCollection()
    return GeometryCollection()


def load_inspq_source_info(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    if not args.inspq_gdb.exists():
        raise FileNotFoundError(args.inspq_gdb)
    info = pyogrio.read_info(args.inspq_gdb, layer=args.inspq_layer)
    fields = [str(value) for value in info.get("fields", [])]
    if args.gridcode_field not in fields:
        raise ProcessingError(
            f"INSPQ layer {args.inspq_layer!r} is missing field "
            f"{args.gridcode_field!r}; fields={fields}."
        )
    crs_value = info.get("crs")
    if not crs_value:
        raise ProcessingError("INSPQ canopy layer has no CRS.")
    crs = CRS.from_user_input(crs_value)
    if not crs.is_projected:
        raise ProcessingError("INSPQ canopy CRS must be projected for area calculations.")
    geometry_type = normalize_text(info.get("geometry_type"))
    if "polygon" not in geometry_type.casefold():
        raise ProcessingError(
            f"INSPQ layer must be polygonal; observed {geometry_type!r}."
        )
    source_manifest = directory_manifest(args.inspq_gdb) if args.inspq_gdb.is_dir() else path_record(args.inspq_gdb)
    source_audit = {
        **{key: value for key, value in source_manifest.items() if key != "files"},
        "layer": args.inspq_layer,
        "layer_crs": str(crs),
        "layer_epsg": crs.to_epsg(),
        "geometry_type": geometry_type,
        "feature_count": python_scalar(info.get("features")),
        "fields": fields,
        "gridcode_field": args.gridcode_field,
        "gridcode_value": args.gridcode_value,
        "total_bounds": json_safe(info.get("total_bounds")),
    }
    return info, source_audit


def load_inputs(args: argparse.Namespace):
    for path in (
        args.manifest,
        args.crosswalk,
        args.coverage,
        args.benchmark_table,
        args.tract_frame,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = pd.read_csv(args.manifest, dtype="string", keep_default_na=False)
    crosswalk = pd.read_parquet(args.crosswalk)
    coverage = pd.read_csv(args.coverage, dtype="string", keep_default_na=False)
    benchmark = pd.read_parquet(args.benchmark_table, columns=["zone_id"])
    tracts = gpd.read_parquet(args.tract_frame)

    validate_required_columns(manifest, REQUIRED_MANIFEST_COLUMNS, "Manifest")
    validate_required_columns(crosswalk, REQUIRED_CROSSWALK_COLUMNS, "Crosswalk")
    validate_required_columns(coverage, REQUIRED_COVERAGE_COLUMNS, "Coverage")
    validate_required_columns(benchmark, {"zone_id"}, "Benchmark")
    validate_required_columns(tracts, {"unit_id", "geometry"}, "Tract frame")

    manifest = manifest.copy()
    manifest["selection_order"] = pd.to_numeric(
        manifest["selection_order"], errors="raise"
    ).astype("int64")
    for column in (
        "feuillet20k",
        "mhc_url",
        "mhc_filename",
        "temporary_local_path",
        "storage_policy",
    ):
        manifest[column] = manifest[column].map(normalize_text)
    manifest["retain_raster_after_processing"] = manifest[
        "retain_raster_after_processing"
    ].map(parse_bool)

    if manifest.empty:
        raise ProcessingError("The Montréal MHC manifest is empty.")
    if manifest["selection_order"].duplicated().any():
        raise ProcessingError("Manifest selection_order values are not unique.")
    if manifest["feuillet20k"].duplicated().any():
        raise ProcessingError("Manifest feuillet20k values are not unique.")
    if manifest["mhc_url"].duplicated().any():
        raise ProcessingError("Manifest MHC URLs are not unique.")
    if manifest["mhc_filename"].duplicated().any():
        raise ProcessingError("Manifest MHC filenames are not unique.")
    if (manifest["storage_policy"] != EXPECTED_STORAGE_POLICY).any():
        raise ProcessingError(
            f"Expected storage_policy={EXPECTED_STORAGE_POLICY!r} for every tile."
        )
    if manifest["retain_raster_after_processing"].any():
        raise ProcessingError("Manifest must not request permanent raster retention.")

    for row in manifest.itertuples(index=False):
        match = MHC_FILENAME_PATTERN.fullmatch(row.mhc_filename)
        if match is None or match.group("sheet").casefold() != row.feuillet20k.casefold():
            raise ProcessingError(
                f"MHC filename/sheet mismatch: {row.mhc_filename!r}, "
                f"{row.feuillet20k!r}."
            )
        parsed = urlparse(row.mhc_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ProcessingError(f"Invalid MHC URL for {row.feuillet20k}: {row.mhc_url}")
        if Path(parsed.path).name.casefold() != row.mhc_filename.casefold():
            raise ProcessingError(f"URL filename mismatch for {row.feuillet20k}.")

    manifest = manifest.sort_values("selection_order", kind="stable").reset_index(drop=True)
    if manifest["selection_order"].tolist() != list(range(1, len(manifest) + 1)):
        raise ProcessingError("Manifest selection_order must be contiguous from one.")

    resolved_paths: list[str] = []
    for row in manifest.itertuples(index=False):
        destination = (
            Path(row.temporary_local_path)
            if args.temporary_raster_dir is None
            else args.temporary_raster_dir / row.mhc_filename
        )
        if destination.name.casefold() != row.mhc_filename.casefold():
            raise ProcessingError(
                f"Temporary path/filename mismatch for {row.feuillet20k}: {destination}."
            )
        resolved_paths.append(str(destination))
    manifest["resolved_temporary_path"] = resolved_paths
    if manifest["resolved_temporary_path"].duplicated().any():
        raise ProcessingError("Resolved temporary raster paths are not unique.")

    benchmark = benchmark.copy()
    benchmark["zone_id"] = benchmark["zone_id"].map(canonicalize_tract_id)
    if len(benchmark) != args.expected_tract_count:
        raise ProcessingError(
            f"Expected {args.expected_tract_count} benchmark rows, observed {len(benchmark)}."
        )
    if (benchmark["zone_id"] == "").any() or benchmark["zone_id"].duplicated().any():
        raise ProcessingError("Benchmark zone_id values must be non-empty and unique.")
    benchmark.insert(0, "benchmark_order", np.arange(1, len(benchmark) + 1))

    coverage = coverage.copy()
    coverage["benchmark_order"] = pd.to_numeric(
        coverage["benchmark_order"], errors="raise"
    ).astype("int64")
    coverage["zone_id"] = coverage["zone_id"].map(canonicalize_tract_id)
    coverage["unit_id"] = coverage["unit_id"].map(canonicalize_tract_id)
    for column in (
        "tract_area_m2",
        "mhc_catalog_coverage_area_m2",
        "mhc_catalog_coverage_fraction",
        "intersecting_tile_count",
    ):
        coverage[column] = pd.to_numeric(coverage[column], errors="raise")
    if len(coverage) != args.expected_tract_count:
        raise ProcessingError(
            f"Expected {args.expected_tract_count} coverage rows, observed {len(coverage)}."
        )
    if coverage["unit_id"].duplicated().any():
        raise ProcessingError("Coverage unit_id values are not unique.")
    if coverage["zone_id"].tolist() != benchmark["zone_id"].tolist():
        raise ProcessingError("Coverage order does not match benchmark zone_id order.")
    if (coverage["mhc_catalog_coverage_status"] != "full").any():
        raise ProcessingError("The exact Montréal scope is not fully covered by MHC tiles.")

    crosswalk = crosswalk.copy()
    crosswalk["benchmark_order"] = pd.to_numeric(
        crosswalk["benchmark_order"], errors="raise"
    ).astype("int64")
    crosswalk["zone_id"] = crosswalk["zone_id"].map(canonicalize_tract_id)
    crosswalk["unit_id"] = crosswalk["unit_id"].map(canonicalize_tract_id)
    crosswalk["feuillet20k"] = crosswalk["feuillet20k"].map(normalize_text)
    for column in ("intersection_area_m2", "fraction_of_tract_area"):
        crosswalk[column] = pd.to_numeric(crosswalk[column], errors="raise")
    if crosswalk.duplicated(["unit_id", "feuillet20k"]).any():
        raise ProcessingError("Crosswalk unit_id/feuillet20k rows are not unique.")
    if set(crosswalk["unit_id"]) != set(coverage["unit_id"]):
        raise ProcessingError("Crosswalk tract IDs do not match coverage tract IDs.")
    if set(crosswalk["feuillet20k"]) != set(manifest["feuillet20k"]):
        raise ProcessingError("Crosswalk tile IDs do not match manifest tile IDs.")

    tracts = tracts[["unit_id", "geometry"]].copy()
    if tracts.crs is None:
        raise ProcessingError("Tract frame CRS is missing.")
    tracts["unit_id"] = tracts["unit_id"].map(canonicalize_tract_id)
    if (tracts["unit_id"] == "").any() or tracts["unit_id"].duplicated().any():
        raise ProcessingError("Tract frame unit_id values must be non-empty and unique.")
    lookup = tracts.set_index("unit_id")
    missing = [value for value in coverage["unit_id"] if value not in lookup.index]
    if missing:
        raise ProcessingError(f"Missing benchmark tract geometries: {missing[:20]}")
    tracts = lookup.loc[coverage["unit_id"].tolist()].reset_index()
    tracts = gpd.GeoDataFrame(tracts, geometry="geometry", crs=tracts.crs)
    invalid_before = int((~tracts.geometry.is_valid).sum())
    invalid_details = [
        {"unit_id": row.unit_id, "reason": explain_validity(row.geometry)}
        for row in tracts.loc[~tracts.geometry.is_valid].itertuples()
    ]
    if invalid_before:
        tracts["geometry"] = tracts.geometry.apply(polygonal_only)
    if tracts.geometry.isna().any() or tracts.geometry.is_empty.any():
        raise ProcessingError("Null or empty tract geometry after controlled repair.")
    invalid_after = int((~tracts.geometry.is_valid).sum())
    if invalid_after:
        raise ProcessingError(f"{invalid_after} tract geometries remain invalid.")

    inspq_info, inspq_audit = load_inspq_source_info(args)
    input_audit = {
        "manifest": path_record(args.manifest, len(manifest)),
        "crosswalk": path_record(args.crosswalk, len(crosswalk)),
        "coverage": path_record(args.coverage, len(coverage)),
        "benchmark_table": path_record(args.benchmark_table, len(benchmark)),
        "tract_frame": {
            **path_record(args.tract_frame, len(tracts)),
            "crs": str(tracts.crs),
            "epsg": tracts.crs.to_epsg(),
            "invalid_before_repair": invalid_before,
            "invalid_after_repair": invalid_after,
            "invalid_details": invalid_details,
        },
        "inspq_canopy": inspq_audit,
    }
    return manifest, crosswalk, coverage, tracts, inspq_info, input_audit


def processing_contract_hash(
    args: argparse.Namespace, input_audit: Mapping[str, Any]
) -> str:
    payload = {
        "script": {"name": SCRIPT_NAME, "version": SCRIPT_VERSION},
        "manifest_sha256": input_audit["manifest"].get("sha256"),
        "crosswalk_sha256": input_audit["crosswalk"].get("sha256"),
        "coverage_sha256": input_audit["coverage"].get("sha256"),
        "benchmark_sha256": input_audit["benchmark_table"].get("sha256"),
        "tract_frame_sha256": input_audit["tract_frame"].get("sha256"),
        "inspq_manifest_sha256": input_audit["inspq_canopy"].get("manifest_sha256")
        or input_audit["inspq_canopy"].get("sha256"),
        "inspq_layer": args.inspq_layer,
        "gridcode_field": args.gridcode_field,
        "gridcode_value": args.gridcode_value,
        "negative_tolerance_m": args.negative_tolerance_m,
        "height_warning_threshold_m": args.height_warning_threshold_m,
        "pixel_rule": "pixel_center_all_touched_false",
        "thresholds_m": [2.0, 3.0, 7.0],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_http_session(args: argparse.Namespace) -> requests.Session:
    retry = Retry(
        total=args.max_retries,
        connect=args.max_retries,
        read=args.max_retries,
        status=args.max_retries,
        allowed_methods=frozenset({"GET", "HEAD"}),
        status_forcelist=HTTP_RETRY_STATUS_CODES,
        backoff_factor=args.backoff_factor,
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=2)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": args.user_agent,
            "Accept": "image/tiff,application/octet-stream,*/*",
            "Accept-Encoding": "identity",
        }
    )
    return session


def safe_header_int(value: str | None) -> int | None:
    try:
        parsed = int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    return parsed if parsed is not None and parsed >= 0 else None


def parse_content_range_total(value: str | None) -> int | None:
    if not value:
        return None
    match = re.fullmatch(r"bytes\s+(?:\d+-\d+|\*)/(\d+|\*)", value.strip())
    if match is None or match.group(1) == "*":
        return None
    return int(match.group(1))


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

    started = time.monotonic()
    with session.get(url, headers=headers, stream=True, timeout=timeout) as response:
        status_code = int(response.status_code)
        content_range = response.headers.get("Content-Range")
        content_length = safe_header_int(response.headers.get("Content-Length"))
        remote_total = parse_content_range_total(content_range)
        mode = "wb"
        resumed = False
        restarted = False
        if status_code == 206 and bytes_before > 0:
            mode = "ab"
            resumed = True
            if remote_total is None and content_length is not None:
                remote_total = bytes_before + content_length
        elif status_code == 200:
            restarted = bytes_before > 0
            bytes_before = 0
            remote_total = content_length
        elif status_code == 416 and bytes_before > 0:
            if remote_total is not None and remote_total == bytes_before:
                return {
                    "http_status": status_code,
                    "bytes_before": bytes_before,
                    "bytes_written_this_request": 0,
                    "part_size_bytes": bytes_before,
                    "remote_total_bytes": remote_total,
                    "resumed": True,
                    "restarted": False,
                    "elapsed_seconds": time.monotonic() - started,
                }
            raise ProcessingError(
                f"HTTP 416 for partial file of {bytes_before} bytes; "
                f"remote total={remote_total}."
            )
        else:
            response.raise_for_status()

        written = 0
        with part_path.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=chunk_size_bytes):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())

    final_size = part_path.stat().st_size
    if remote_total is not None and final_size != remote_total:
        raise ProcessingError(
            f"Incomplete download: local={final_size}, remote={remote_total}."
        )
    return {
        "http_status": status_code,
        "bytes_before": bytes_before,
        "bytes_written_this_request": written,
        "part_size_bytes": final_size,
        "remote_total_bytes": remote_total,
        "resumed": resumed,
        "restarted": restarted,
        "elapsed_seconds": time.monotonic() - started,
    }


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
    result["file_size_bytes"] = path.stat().st_size
    if path.stat().st_size < minimum_file_bytes:
        errors.append("Raster file is smaller than the configured minimum.")
        return result
    try:
        with rasterio.open(path) as source:
            resolution_x = float(abs(source.transform.a))
            resolution_y = float(abs(source.transform.e))
            pixel_area = float(
                abs(
                    source.transform.a * source.transform.e
                    - source.transform.b * source.transform.d
                )
            )
            result.update(
                {
                    "driver": source.driver,
                    "width": int(source.width),
                    "height": int(source.height),
                    "band_count": int(source.count),
                    "dtype": source.dtypes[0] if source.count else None,
                    "nodata": python_scalar(source.nodata),
                    "crs": str(source.crs) if source.crs is not None else None,
                    "epsg": source.crs.to_epsg() if source.crs is not None else None,
                    "is_projected": bool(source.crs.is_projected) if source.crs else None,
                    "linear_units": source.crs.linear_units if source.crs else None,
                    "resolution_x": resolution_x,
                    "resolution_y": resolution_y,
                    "pixel_area_m2": pixel_area,
                    "transform": [float(value) for value in source.transform[:6]],
                    "bounds": [float(value) for value in source.bounds],
                    "compression": source.compression.value if source.compression else None,
                    "is_tiled": bool(source.is_tiled),
                    "block_shapes": [list(shape) for shape in source.block_shapes],
                    "overview_levels_band_1": source.overviews(1) if source.count else [],
                }
            )
            if source.driver != "GTiff":
                errors.append(f"Expected GTiff, observed {source.driver!r}.")
            if source.count != 1:
                errors.append(f"Expected one band, observed {source.count}.")
            if source.width <= 0 or source.height <= 0:
                errors.append("Raster dimensions are not positive.")
            if source.crs is None:
                errors.append("Raster CRS is missing.")
            elif not source.crs.is_projected:
                errors.append("Raster CRS is not projected.")
            else:
                units = normalize_text(source.crs.linear_units).casefold()
                if units not in {"metre", "meter", "metres", "meters", "m"}:
                    errors.append(f"Raster linear units are not metres: {units!r}.")
            if abs(source.transform.b) > 1e-12 or abs(source.transform.d) > 1e-12:
                errors.append("Rotated/sheared rasters are not supported.")
            for label, resolution in (("x", resolution_x), ("y", resolution_y)):
                if abs(resolution - expected_resolution_m) > resolution_tolerance_m:
                    errors.append(
                        f"Unexpected {label}-resolution {resolution}; expected "
                        f"{expected_resolution_m} ± {resolution_tolerance_m}."
                    )
            if not math.isfinite(pixel_area) or pixel_area <= 0:
                errors.append(f"Invalid pixel area {pixel_area}.")
            sample_size = min(128, source.width, source.height)
            if sample_size:
                sample = source.read(
                    1,
                    window=Window(
                        max(0, (source.width - sample_size) // 2),
                        max(0, (source.height - sample_size) // 2),
                        sample_size,
                        sample_size,
                    ),
                    masked=True,
                )
                result["sample_valid_pixel_count"] = int(sample.count())
                if sample.count():
                    values = sample.compressed().astype("float64", copy=False)
                    result["sample_min"] = float(np.min(values))
                    result["sample_max"] = float(np.max(values))
                else:
                    warnings.append("Centre sample contains no source-valid pixels.")
    except (RasterioIOError, OSError, ValueError) as error:
        errors.append(f"Rasterio could not read the raster: {error}")
    result["validation_status"] = "PASS" if not errors else "FAIL"
    return result


def bounded_window(dataset, geometry) -> Window | None:
    raw = from_bounds(*geometry.bounds, transform=dataset.transform)
    col_start = max(0, int(math.floor(raw.col_off)))
    row_start = max(0, int(math.floor(raw.row_off)))
    col_stop = min(dataset.width, int(math.ceil(raw.col_off + raw.width)))
    row_stop = min(dataset.height, int(math.ceil(raw.row_off + raw.height)))
    if col_stop <= col_start or row_stop <= row_start:
        return None
    return Window(col_start, row_start, col_stop - col_start, row_stop - row_start)


def load_tile_inspq_canopy(
    args: argparse.Namespace,
    source,
    inspq_info: Mapping[str, Any],
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    source_crs = CRS.from_user_input(source.crs)
    mask_crs = CRS.from_user_input(inspq_info["crs"])
    mask_bbox = transform_bounds(
        source_crs,
        mask_crs,
        *source.bounds,
        densify_pts=21,
    )
    where = f"{args.gridcode_field} = {int(args.gridcode_value)}"
    started = time.monotonic()
    canopy = pyogrio.read_dataframe(
        args.inspq_gdb,
        layer=args.inspq_layer,
        columns=[args.gridcode_field],
        bbox=mask_bbox,
        where=where,
        on_invalid="warn",
    )
    if canopy.crs is None:
        raise ProcessingError("BBox-filtered INSPQ canopy subset has no CRS.")
    source_feature_count = len(canopy)
    if args.gridcode_field not in canopy.columns:
        raise ProcessingError("INSPQ subset lost the configured gridcode field.")
    codes = pd.to_numeric(canopy[args.gridcode_field], errors="coerce")
    canopy = canopy.loc[codes == args.gridcode_value].copy()
    invalid_before = int((~canopy.geometry.is_valid).sum()) if len(canopy) else 0
    if invalid_before:
        canopy["geometry"] = canopy.geometry.apply(polygonal_only)
    canopy = canopy.loc[
        canopy.geometry.notna() & (~canopy.geometry.is_empty)
    ].copy()
    invalid_after_repair = int((~canopy.geometry.is_valid).sum()) if len(canopy) else 0
    if invalid_after_repair:
        raise ProcessingError(
            f"{invalid_after_repair} INSPQ geometries remain invalid after repair."
        )

    if len(canopy):
        canopy = canopy.to_crs(source.crs)
        raster_polygon = box(*source.bounds)
        canopy["geometry"] = canopy.geometry.apply(
            lambda geometry: polygonal_only(geometry.intersection(raster_polygon))
        )
        canopy = canopy.loc[
            canopy.geometry.notna() & (~canopy.geometry.is_empty)
        ].copy()
        canopy = gpd.GeoDataFrame(canopy, geometry="geometry", crs=source.crs)
    else:
        canopy = gpd.GeoDataFrame(
            {args.gridcode_field: pd.Series(dtype="int64")},
            geometry=gpd.GeoSeries([], crs=source.crs),
            crs=source.crs,
        )

    summary = {
        "source_bbox_in_inspq_crs": [float(value) for value in mask_bbox],
        "where_clause": where,
        "bbox_query_feature_count": source_feature_count,
        "selected_feature_count": len(canopy),
        "invalid_before_repair": invalid_before,
        "invalid_after_repair": invalid_after_repair,
        "elapsed_seconds": time.monotonic() - started,
    }
    return canopy, summary


def process_tile_windows(
    raster_path: Path,
    tile_row: pd.Series,
    tile_crosswalk: pd.DataFrame,
    tracts: gpd.GeoDataFrame,
    inspq_info: Mapping[str, Any],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    tract_lookup = tracts.set_index("unit_id")
    contribution_rows: list[dict[str, Any]] = []
    tile_warnings: list[str] = []
    started = time.monotonic()

    with rasterio.open(raster_path) as source:
        if source.crs is None:
            raise ProcessingError("Raster CRS is missing during processing.")
        selected_ids = tile_crosswalk["unit_id"].tolist()
        selected = tract_lookup.loc[selected_ids].reset_index()
        selected = gpd.GeoDataFrame(selected, geometry="geometry", crs=tracts.crs)
        selected = selected.to_crs(source.crs)
        selected_lookup = selected.set_index("unit_id")
        raster_polygon = box(*source.bounds)
        pixel_area = float(
            abs(
                source.transform.a * source.transform.e
                - source.transform.b * source.transform.d
            )
        )
        if not math.isfinite(pixel_area) or pixel_area <= 0:
            raise ProcessingError(f"Invalid raster pixel area: {pixel_area}")

        canopy, canopy_load_summary = load_tile_inspq_canopy(args, source, inspq_info)
        canopy_sindex = canopy.sindex if len(canopy) else None

        for bridge in tile_crosswalk.sort_values("benchmark_order").itertuples(index=False):
            tract_geometry = selected_lookup.loc[bridge.unit_id, "geometry"]
            tract_clipped = polygonal_only(tract_geometry.intersection(raster_polygon))
            if tract_clipped.is_empty:
                raise ProcessingError(
                    f"Crosswalk assigns {bridge.unit_id} to {bridge.feuillet20k}, "
                    "but the tract does not intersect raster bounds."
                )

            candidate_feature_count = 0
            canopy_geometry = GeometryCollection()
            if canopy_sindex is not None:
                candidate_indices = canopy_sindex.query(
                    tract_clipped, predicate="intersects"
                )
                candidate_feature_count = int(len(candidate_indices))
                if candidate_feature_count:
                    candidate_geometries = canopy.geometry.iloc[
                        np.asarray(candidate_indices, dtype="int64")
                    ].tolist()
                    canopy_geometry = polygonal_only(
                        unary_union(candidate_geometries).intersection(tract_clipped)
                    )

            base_row: dict[str, Any] = {
                "benchmark_order": int(bridge.benchmark_order),
                "zone_id": canonicalize_tract_id(bridge.zone_id),
                "unit_id": canonicalize_tract_id(bridge.unit_id),
                "selection_order": int(tile_row["selection_order"]),
                "feuillet20k": normalize_text(tile_row["feuillet20k"]),
                "expected_intersection_area_m2": float(bridge.intersection_area_m2),
                "tract_rasterized_intersection_pixel_count": 0,
                "tract_rasterized_intersection_area_m2": 0.0,
                "inspq_candidate_feature_count": candidate_feature_count,
                "inspq_vector_canopy_area_m2": 0.0,
                "inspq_rasterized_canopy_pixel_count": 0,
                "inspq_rasterized_canopy_area_m2": 0.0,
                "masked_source_valid_pixel_count": 0,
                "masked_nodata_or_nonfinite_pixel_count": 0,
                "masked_negative_value_pixel_count": 0,
                "masked_mhc_valid_pixel_count": 0,
                "masked_mhc_valid_area_m2": 0.0,
                "masked_mhc_below_2m_pixel_count": 0,
                "masked_mhc_below_2m_area_m2": 0.0,
                "masked_mhc_pixel_count_ge_2m": 0,
                "masked_mhc_area_ge_2m_m2": 0.0,
                "canopy_height_ge_2m_sum_m": 0.0,
                "canopy_height_ge_2m_sum_squares_m2": 0.0,
                "canopy_height_ge_2m_min_m": np.nan,
                "canopy_height_ge_2m_max_m": np.nan,
                "canopy_pixel_count_ge_3m": 0,
                "canopy_area_ge_3m_m2": 0.0,
                "canopy_pixel_count_ge_7m": 0,
                "canopy_area_ge_7m_m2": 0.0,
                "height_warning_pixel_count": 0,
                "pixel_area_m2": pixel_area,
            }

            tract_window = bounded_window(source, tract_clipped)
            if tract_window is None:
                raise ProcessingError(
                    f"No readable tract window for {bridge.unit_id}/{bridge.feuillet20k}."
                )
            tract_shape = (
                int(tract_window.height),
                int(tract_window.width),
            )
            tract_inside = geometry_mask(
                [mapping(tract_clipped)],
                out_shape=tract_shape,
                transform=source.window_transform(tract_window),
                invert=True,
                all_touched=False,
            )
            base_row["tract_rasterized_intersection_pixel_count"] = int(
                tract_inside.sum()
            )
            base_row["tract_rasterized_intersection_area_m2"] = float(
                tract_inside.sum() * pixel_area
            )

            if canopy_geometry.is_empty:
                contribution_rows.append(base_row)
                continue

            vector_area = float(canopy_geometry.area)
            if not math.isfinite(vector_area) or vector_area < 0:
                raise ProcessingError(
                    f"Invalid INSPQ canopy area for {bridge.unit_id}: {vector_area}."
                )
            window = bounded_window(source, canopy_geometry)
            if window is None:
                raise ProcessingError(
                    f"No readable canopy window for {bridge.unit_id}/{bridge.feuillet20k}."
                )
            data = source.read(1, window=window, masked=True)
            values = np.asarray(data.data, dtype="float64")
            source_mask = np.ma.getmaskarray(data)
            inside_canopy = geometry_mask(
                [mapping(canopy_geometry)],
                out_shape=data.shape,
                transform=source.window_transform(window),
                invert=True,
                all_touched=False,
            )
            finite = np.isfinite(values)
            source_valid = inside_canopy & (~source_mask) & finite
            nodata_or_nonfinite = inside_canopy & (~source_valid)
            negative = source_valid & (values < args.negative_tolerance_m)
            valid = source_valid & (~negative)
            below_2 = valid & (values < 2.0)
            ge_2 = valid & (values >= 2.0)
            ge_3 = valid & (values >= 3.0)
            ge_7 = valid & (values >= 7.0)
            warning_mask = ge_2 & (values > args.height_warning_threshold_m)
            height_values = values[ge_2]
            height_count = int(height_values.size)

            base_row.update(
                {
                    "inspq_vector_canopy_area_m2": vector_area,
                    "inspq_rasterized_canopy_pixel_count": int(inside_canopy.sum()),
                    "inspq_rasterized_canopy_area_m2": float(
                        inside_canopy.sum() * pixel_area
                    ),
                    "masked_source_valid_pixel_count": int(source_valid.sum()),
                    "masked_nodata_or_nonfinite_pixel_count": int(
                        nodata_or_nonfinite.sum()
                    ),
                    "masked_negative_value_pixel_count": int(negative.sum()),
                    "masked_mhc_valid_pixel_count": int(valid.sum()),
                    "masked_mhc_valid_area_m2": float(valid.sum() * pixel_area),
                    "masked_mhc_below_2m_pixel_count": int(below_2.sum()),
                    "masked_mhc_below_2m_area_m2": float(below_2.sum() * pixel_area),
                    "masked_mhc_pixel_count_ge_2m": height_count,
                    "masked_mhc_area_ge_2m_m2": float(height_count * pixel_area),
                    "canopy_height_ge_2m_sum_m": float(
                        height_values.sum(dtype="float64")
                    )
                    if height_count
                    else 0.0,
                    "canopy_height_ge_2m_sum_squares_m2": float(
                        np.square(height_values).sum(dtype="float64")
                    )
                    if height_count
                    else 0.0,
                    "canopy_height_ge_2m_min_m": float(np.min(height_values))
                    if height_count
                    else np.nan,
                    "canopy_height_ge_2m_max_m": float(np.max(height_values))
                    if height_count
                    else np.nan,
                    "canopy_pixel_count_ge_3m": int(ge_3.sum()),
                    "canopy_area_ge_3m_m2": float(ge_3.sum() * pixel_area),
                    "canopy_pixel_count_ge_7m": int(ge_7.sum()),
                    "canopy_area_ge_7m_m2": float(ge_7.sum() * pixel_area),
                    "height_warning_pixel_count": int(warning_mask.sum()),
                }
            )
            contribution_rows.append(base_row)

    contributions = pd.DataFrame(contribution_rows, columns=CONTRIBUTION_COLUMNS)
    if len(contributions) != len(tile_crosswalk):
        raise ProcessingError(
            f"Expected {len(tile_crosswalk)} contribution rows, observed "
            f"{len(contributions)}."
        )
    if contributions.duplicated(["unit_id", "feuillet20k"]).any():
        raise ProcessingError("Tile contributions contain duplicate tract/tile rows.")
    if not (
        contributions["masked_mhc_pixel_count_ge_2m"]
        >= contributions["canopy_pixel_count_ge_3m"]
    ).all() or not (
        contributions["canopy_pixel_count_ge_3m"]
        >= contributions["canopy_pixel_count_ge_7m"]
    ).all():
        raise ProcessingError("Masked MHC threshold counts are not nested.")

    height_warning_total = int(contributions["height_warning_pixel_count"].sum())
    if height_warning_total:
        tile_warnings.append(
            f"Observed {height_warning_total} INSPQ-masked pixels above "
            f"{args.height_warning_threshold_m} m; retained for audit."
        )
    below_2_total = int(contributions["masked_mhc_below_2m_pixel_count"].sum())
    if below_2_total:
        tile_warnings.append(
            f"Observed {below_2_total} valid MHC pixels below 2 m inside the "
            "INSPQ canopy mask; these do not enter height moments."
        )
    summary = {
        "tract_contribution_count": len(contributions),
        "inspq_subset": canopy_load_summary,
        "inspq_vector_canopy_area_m2": float(
            contributions["inspq_vector_canopy_area_m2"].sum()
        ),
        "inspq_rasterized_canopy_pixel_count": int(
            contributions["inspq_rasterized_canopy_pixel_count"].sum()
        ),
        "masked_mhc_valid_pixel_count": int(
            contributions["masked_mhc_valid_pixel_count"].sum()
        ),
        "masked_mhc_below_2m_pixel_count": below_2_total,
        "masked_mhc_pixel_count_ge_2m": int(
            contributions["masked_mhc_pixel_count_ge_2m"].sum()
        ),
        "canopy_pixel_count_ge_3m": int(
            contributions["canopy_pixel_count_ge_3m"].sum()
        ),
        "canopy_pixel_count_ge_7m": int(
            contributions["canopy_pixel_count_ge_7m"].sum()
        ),
        "height_warning_pixel_count": height_warning_total,
        "elapsed_seconds": time.monotonic() - started,
        "warnings": tile_warnings,
    }
    return contributions, summary


def checkpoint_path(checkpoint_dir: Path, order: int, sheet: str) -> Path:
    return checkpoint_dir / f"{order:03d}_{sheet}.json"


def contribution_path(contribution_dir: Path, order: int, sheet: str) -> Path:
    return contribution_dir / f"{order:03d}_{sheet}_tract_contributions.parquet"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def remove_if_exists(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def part_path_for(final_path: Path) -> Path:
    return final_path.with_name(final_path.stem + ".part" + final_path.suffix)


def process_one_tile(
    row: pd.Series,
    *,
    args: argparse.Namespace,
    session: requests.Session,
    crosswalk: pd.DataFrame,
    tracts: gpd.GeoDataFrame,
    inspq_info: Mapping[str, Any],
    contract_hash: str,
    checkpoint_dir: Path,
    contribution_dir: Path,
) -> dict[str, Any]:
    order = int(row["selection_order"])
    sheet = normalize_text(row["feuillet20k"])
    raster_path = Path(row["resolved_temporary_path"])
    part_path = part_path_for(raster_path)
    state_path = checkpoint_path(checkpoint_dir, order, sheet)
    output_contribution = contribution_path(contribution_dir, order, sheet)

    if args.force:
        remove_if_exists(state_path)
        remove_if_exists(output_contribution)

    if state_path.exists():
        state = load_json(state_path)
        if state.get("processing_contract_sha256") != contract_hash:
            raise ProcessingError(
                f"Checkpoint contract mismatch for {sheet}. Use --force only "
                "after intentionally replacing corrected contributions."
            )
        if state.get("status") in {"completed", "completed_pending_delete"}:
            if not output_contribution.exists():
                raise ProcessingError(
                    f"Checkpoint exists but contribution is missing for {sheet}."
                )
            if not args.keep_rasters:
                remove_if_exists(raster_path)
                remove_if_exists(part_path)
            if state.get("status") == "completed_pending_delete":
                state["status"] = "completed"
                state["local_raster_deleted"] = not raster_path.exists()
                state["completed_at_utc"] = utc_now()
                atomic_write_json(state_path, state)
            return state

    if output_contribution.exists() and not state_path.exists():
        remove_if_exists(output_contribution)

    state: dict[str, Any] = {
        "selection_order": order,
        "feuillet20k": sheet,
        "mhc_url": normalize_text(row["mhc_url"]),
        "mhc_filename": normalize_text(row["mhc_filename"]),
        "temporary_raster_path": str(raster_path),
        "part_path": str(part_path),
        "contribution_path": str(output_contribution),
        "status": "started",
        "started_at_utc": utc_now(),
        "storage_policy": EXPECTED_STORAGE_POLICY,
        "processing_contract_sha256": contract_hash,
        "inspq_layer": args.inspq_layer,
        "gridcode_field": args.gridcode_field,
        "gridcode_value": args.gridcode_value,
    }
    atomic_write_json(state_path, state)

    try:
        raster_path.parent.mkdir(parents=True, exist_ok=True)
        if raster_path.exists():
            download_info: dict[str, Any] = {"status": "existing_temporary_raster"}
        else:
            download_info = stream_download(
                session,
                url=state["mhc_url"],
                part_path=part_path,
                resume=not args.no_resume,
                timeout=(args.connect_timeout_seconds, args.read_timeout_seconds),
                chunk_size_bytes=max(1, int(args.chunk_size_mib * 1024 * 1024)),
            )
            part_inspection = inspect_raster(
                part_path,
                expected_resolution_m=args.expected_resolution_m,
                resolution_tolerance_m=args.resolution_tolerance_m,
                minimum_file_bytes=args.minimum_file_bytes,
            )
            if part_inspection["validation_status"] != "PASS":
                raise ProcessingError(
                    f"Downloaded raster failed validation: {part_inspection['errors']}"
                )
            os.replace(part_path, raster_path)
            download_info["status"] = "downloaded"

        raster_inspection = inspect_raster(
            raster_path,
            expected_resolution_m=args.expected_resolution_m,
            resolution_tolerance_m=args.resolution_tolerance_m,
            minimum_file_bytes=args.minimum_file_bytes,
        )
        if raster_inspection["validation_status"] != "PASS":
            raise ProcessingError(
                f"Raster validation failed for {sheet}: "
                f"{raster_inspection['errors']}"
            )
        raster_inspection["sha256"] = sha256_file(raster_path)

        tile_crosswalk = crosswalk.loc[crosswalk["feuillet20k"] == sheet].copy()
        if tile_crosswalk.empty:
            raise ProcessingError(f"No crosswalk rows found for tile {sheet}.")
        contributions, processing_summary = process_tile_windows(
            raster_path,
            row,
            tile_crosswalk,
            tracts,
            inspq_info,
            args,
        )
        atomic_write_parquet(output_contribution, contributions)

        state.update(
            {
                "status": "completed_pending_delete",
                "download": download_info,
                "raster": raster_inspection,
                "processing": processing_summary,
                "contribution": path_record(output_contribution, len(contributions)),
                "checkpointed_at_utc": utc_now(),
                "local_raster_deleted": False,
            }
        )
        atomic_write_json(state_path, state)

        if not args.keep_rasters:
            remove_if_exists(raster_path)
            remove_if_exists(part_path)
        state["status"] = "completed"
        state["local_raster_deleted"] = not raster_path.exists()
        state["completed_at_utc"] = utc_now()
        atomic_write_json(state_path, state)
        return state
    except Exception as error:
        state["status"] = "failed"
        state["failed_at_utc"] = utc_now()
        state["error_type"] = type(error).__name__
        state["error"] = str(error)
        state["local_raster_retained_for_resume_or_diagnosis"] = raster_path.exists()
        state["partial_download_retained_for_resume"] = part_path.exists()
        atomic_write_json(state_path, state)
        raise


def collect_states(
    manifest: pd.DataFrame, checkpoint_dir: Path, contract_hash: str
) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        path = checkpoint_path(
            checkpoint_dir, int(row.selection_order), normalize_text(row.feuillet20k)
        )
        if path.exists():
            state = load_json(path)
            if state.get("processing_contract_sha256") != contract_hash:
                state = {
                    "selection_order": int(row.selection_order),
                    "feuillet20k": normalize_text(row.feuillet20k),
                    "mhc_url": normalize_text(row.mhc_url),
                    "mhc_filename": normalize_text(row.mhc_filename),
                    "temporary_raster_path": normalize_text(row.resolved_temporary_path),
                    "status": "stale_contract",
                    "error": "Existing checkpoint contract differs from current inputs.",
                }
        else:
            state = {
                "selection_order": int(row.selection_order),
                "feuillet20k": normalize_text(row.feuillet20k),
                "mhc_url": normalize_text(row.mhc_url),
                "mhc_filename": normalize_text(row.mhc_filename),
                "temporary_raster_path": normalize_text(row.resolved_temporary_path),
                "status": "not_started",
            }
        states.append(state)
    return states


def write_processing_summaries(
    states: list[dict[str, Any]], processing_dir: Path
) -> tuple[Path, Path]:
    manifest_rows: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []
    for state in states:
        raster = state.get("raster", {}) or {}
        processing = state.get("processing", {}) or {}
        contribution = state.get("contribution", {}) or {}
        inspq_subset = processing.get("inspq_subset", {}) or {}
        manifest_rows.append(
            {
                "selection_order": state.get("selection_order"),
                "feuillet20k": state.get("feuillet20k"),
                "status": state.get("status"),
                "mhc_url": state.get("mhc_url"),
                "temporary_raster_path": state.get("temporary_raster_path"),
                "raster_sha256": raster.get("sha256"),
                "raster_size_bytes": raster.get("file_size_bytes"),
                "contribution_path": contribution.get("path")
                or state.get("contribution_path"),
                "contribution_sha256": contribution.get("sha256"),
                "tract_contribution_count": processing.get("tract_contribution_count"),
                "inspq_bbox_feature_count": inspq_subset.get(
                    "bbox_query_feature_count"
                ),
                "inspq_selected_feature_count": inspq_subset.get(
                    "selected_feature_count"
                ),
                "inspq_vector_canopy_area_m2": processing.get(
                    "inspq_vector_canopy_area_m2"
                ),
                "masked_mhc_valid_pixel_count": processing.get(
                    "masked_mhc_valid_pixel_count"
                ),
                "masked_mhc_pixel_count_ge_2m": processing.get(
                    "masked_mhc_pixel_count_ge_2m"
                ),
                "height_warning_pixel_count": processing.get(
                    "height_warning_pixel_count"
                ),
                "local_raster_deleted": state.get("local_raster_deleted"),
                "error": state.get("error"),
            }
        )
        if raster:
            inventory_rows.append(
                {
                    "selection_order": state.get("selection_order"),
                    "feuillet20k": state.get("feuillet20k"),
                    "validation_status": raster.get("validation_status"),
                    "file_size_bytes": raster.get("file_size_bytes"),
                    "sha256": raster.get("sha256"),
                    "driver": raster.get("driver"),
                    "width": raster.get("width"),
                    "height": raster.get("height"),
                    "band_count": raster.get("band_count"),
                    "dtype": raster.get("dtype"),
                    "nodata": raster.get("nodata"),
                    "crs": raster.get("crs"),
                    "epsg": raster.get("epsg"),
                    "resolution_x": raster.get("resolution_x"),
                    "resolution_y": raster.get("resolution_y"),
                    "pixel_area_m2": raster.get("pixel_area_m2"),
                    "compression": raster.get("compression"),
                    "is_tiled": raster.get("is_tiled"),
                    "block_shapes_json": json.dumps(raster.get("block_shapes", [])),
                    "bounds_json": json.dumps(raster.get("bounds", [])),
                    "sample_min": raster.get("sample_min"),
                    "sample_max": raster.get("sample_max"),
                    "warnings_json": json.dumps(
                        raster.get("warnings", []), ensure_ascii=False
                    ),
                    "errors_json": json.dumps(
                        raster.get("errors", []), ensure_ascii=False
                    ),
                }
            )

    processing_manifest_path = processing_dir / PROCESSING_MANIFEST_FILENAME
    raster_inventory_path = processing_dir / RASTER_INVENTORY_FILENAME
    manifest_table = pd.DataFrame(manifest_rows)
    if not manifest_table.empty:
        manifest_table = manifest_table.sort_values("selection_order", kind="stable")
    inventory_table = pd.DataFrame(inventory_rows)
    if not inventory_table.empty:
        inventory_table = inventory_table.sort_values("selection_order", kind="stable")
    atomic_write_csv(processing_manifest_path, manifest_table)
    atomic_write_csv(raster_inventory_path, inventory_table)
    return processing_manifest_path, raster_inventory_path


def safe_fraction(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    valid = denominator > 0
    result.loc[valid] = numerator.loc[valid] / denominator.loc[valid]
    return result


def finalize_features(
    manifest: pd.DataFrame,
    coverage: pd.DataFrame,
    checkpoint_dir: Path,
    contribution_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    contribution_tables: list[pd.DataFrame] = []
    for row in manifest.itertuples(index=False):
        state_path = checkpoint_path(
            checkpoint_dir, int(row.selection_order), normalize_text(row.feuillet20k)
        )
        state = load_json(state_path)
        if state.get("status") != "completed":
            raise ProcessingError(
                f"Cannot finalize: tile {row.feuillet20k} status is "
                f"{state.get('status')!r}."
            )
        path = contribution_path(
            contribution_dir, int(row.selection_order), normalize_text(row.feuillet20k)
        )
        if not path.exists():
            raise ProcessingError(f"Missing contribution file: {path}")
        table = pd.read_parquet(path)
        validate_required_columns(table, set(CONTRIBUTION_COLUMNS), str(path))
        contribution_tables.append(table[CONTRIBUTION_COLUMNS])

    contributions = pd.concat(contribution_tables, ignore_index=True)
    if contributions.duplicated(["unit_id", "feuillet20k"]).any():
        raise ProcessingError("Combined contributions contain duplicate tract/tile rows.")

    sum_columns = [
        "tract_rasterized_intersection_pixel_count",
        "tract_rasterized_intersection_area_m2",
        "inspq_candidate_feature_count",
        "inspq_vector_canopy_area_m2",
        "inspq_rasterized_canopy_pixel_count",
        "inspq_rasterized_canopy_area_m2",
        "masked_source_valid_pixel_count",
        "masked_nodata_or_nonfinite_pixel_count",
        "masked_negative_value_pixel_count",
        "masked_mhc_valid_pixel_count",
        "masked_mhc_valid_area_m2",
        "masked_mhc_below_2m_pixel_count",
        "masked_mhc_below_2m_area_m2",
        "masked_mhc_pixel_count_ge_2m",
        "masked_mhc_area_ge_2m_m2",
        "canopy_height_ge_2m_sum_m",
        "canopy_height_ge_2m_sum_squares_m2",
        "canopy_pixel_count_ge_3m",
        "canopy_area_ge_3m_m2",
        "canopy_pixel_count_ge_7m",
        "canopy_area_ge_7m_m2",
        "height_warning_pixel_count",
    ]
    grouped_sums = contributions.groupby("unit_id", sort=False)[sum_columns].sum()
    grouped_min = contributions.groupby("unit_id", sort=False)[
        "canopy_height_ge_2m_min_m"
    ].min()
    grouped_max = contributions.groupby("unit_id", sort=False)[
        "canopy_height_ge_2m_max_m"
    ].max()
    tile_count = contributions.groupby("unit_id", sort=False)["feuillet20k"].nunique()

    base = coverage.copy()
    base["unit_id"] = base["unit_id"].map(canonicalize_tract_id)
    base["zone_id"] = base["zone_id"].map(canonicalize_tract_id)
    features = base.set_index("unit_id").join(grouped_sums, how="left")
    features = features.join(
        grouped_min.rename("canopy_height_ge_2m_min_m"), how="left"
    )
    features = features.join(
        grouped_max.rename("canopy_height_ge_2m_max_m"), how="left"
    )
    features = features.join(tile_count.rename("source_tile_count"), how="left")
    features = features.reset_index()

    if features[sum_columns].isna().any().any():
        missing = features.loc[
            features[sum_columns].isna().any(axis=1), "unit_id"
        ].tolist()[:20]
        raise ProcessingError(f"Missing corrected contributions for tracts: {missing}")

    count_2 = features["masked_mhc_pixel_count_ge_2m"].astype("float64")
    sum_2 = features["canopy_height_ge_2m_sum_m"].astype("float64")
    sumsq_2 = features["canopy_height_ge_2m_sum_squares_m2"].astype("float64")
    positive = count_2 > 0
    mean = pd.Series(np.nan, index=features.index, dtype="float64")
    variance = pd.Series(np.nan, index=features.index, dtype="float64")
    mean.loc[positive] = sum_2.loc[positive] / count_2.loc[positive]
    variance.loc[positive] = (
        sumsq_2.loc[positive] / count_2.loc[positive]
        - np.square(mean.loc[positive])
    ).clip(lower=0.0)
    features["canopy_height_mean_m"] = mean
    features["canopy_height_std_m"] = np.sqrt(variance)
    features["canopy_height_min_m"] = features["canopy_height_ge_2m_min_m"]
    features["canopy_height_max_m"] = features["canopy_height_ge_2m_max_m"]

    # The official INSPQ mask is the primary >=2 m footprint.
    features["canopy_area_ge_2m_m2"] = features["inspq_vector_canopy_area_m2"]
    features["canopy_fraction_ge_2m_raw"] = safe_fraction(
        features["canopy_area_ge_2m_m2"], features["tract_area_m2"]
    )
    features["canopy_fraction_ge_2m"] = features[
        "canopy_fraction_ge_2m_raw"
    ].clip(lower=0.0, upper=1.0)
    for threshold in (3, 7):
        area_column = f"canopy_area_ge_{threshold}m_m2"
        features[f"canopy_fraction_ge_{threshold}m"] = safe_fraction(
            features[area_column], features["tract_area_m2"]
        ).clip(lower=0.0, upper=1.0)
        features[f"canopy_fraction_ge_{threshold}m_of_inspq_canopy"] = safe_fraction(
            features[area_column], features["canopy_area_ge_2m_m2"]
        )

    features["inspq_mask_rasterization_area_difference_m2"] = (
        features["inspq_rasterized_canopy_area_m2"]
        - features["inspq_vector_canopy_area_m2"]
    )
    features["inspq_mask_rasterization_ratio"] = safe_fraction(
        features["inspq_rasterized_canopy_area_m2"],
        features["inspq_vector_canopy_area_m2"],
    )
    features["masked_mhc_valid_fraction_of_rasterized_inspq_canopy"] = safe_fraction(
        features["masked_mhc_valid_area_m2"],
        features["inspq_rasterized_canopy_area_m2"],
    )
    features["masked_mhc_below_2m_fraction_of_valid_mask"] = safe_fraction(
        features["masked_mhc_below_2m_area_m2"],
        features["masked_mhc_valid_area_m2"],
    )

    if not (
        features["masked_mhc_pixel_count_ge_2m"]
        >= features["canopy_pixel_count_ge_3m"]
    ).all() or not (
        features["canopy_pixel_count_ge_3m"]
        >= features["canopy_pixel_count_ge_7m"]
    ).all():
        raise ProcessingError("Final masked MHC threshold counts are not nested.")
    if (features["canopy_area_ge_2m_m2"] < -1e-9).any():
        raise ProcessingError("Negative INSPQ vector canopy area detected.")
    area_excess = features["canopy_area_ge_2m_m2"] - features["tract_area_m2"]
    if (area_excess > 5.0).any():
        bad = features.loc[
            area_excess > 5.0, ["unit_id", "canopy_area_ge_2m_m2", "tract_area_m2"]
        ].head(20)
        raise ProcessingError(
            "INSPQ canopy area materially exceeds tract area:\n"
            + bad.to_string(index=False)
        )
    nonnull_min = features["canopy_height_min_m"].dropna()
    if (nonnull_min < 2.0 - 1e-9).any():
        raise ProcessingError("Height moments include values below 2 m.")

    # Rasterized threshold areas can differ slightly from exact vector area at
    # polygon boundaries. Record material excess rather than silently clipping.
    threshold_excess_tolerance = np.maximum(
        100.0,
        0.02 * features["canopy_area_ge_2m_m2"].to_numpy(dtype="float64"),
    )
    excess_3 = (
        features["canopy_area_ge_3m_m2"].to_numpy(dtype="float64")
        - features["canopy_area_ge_2m_m2"].to_numpy(dtype="float64")
    )
    features["canopy_ge_3m_materially_exceeds_vector_mask"] = (
        excess_3 > threshold_excess_tolerance
    )

    features["source_dataset"] = "INSPQ Montréal canopy mask + MRNF LiDAR derived MHC"
    features["source_resolution_m"] = 1.0
    features["canopy_ge_2m_definition"] = "exact INSPQ canopy polygon area"
    features["canopy_height_statistic_population"] = (
        "source-valid MRNF MHC pixels >=2 m inside INSPQ canopy mask"
    )
    features["pixel_inclusion_rule"] = "pixel_center_all_touched_false"

    output_columns = [
        "benchmark_order",
        "zone_id",
        "unit_id",
        "tract_area_m2",
        "mhc_catalog_coverage_fraction",
        "mhc_catalog_coverage_status",
        "source_tile_count",
        "inspq_candidate_feature_count",
        "inspq_vector_canopy_area_m2",
        "inspq_rasterized_canopy_pixel_count",
        "inspq_rasterized_canopy_area_m2",
        "inspq_mask_rasterization_area_difference_m2",
        "inspq_mask_rasterization_ratio",
        "masked_source_valid_pixel_count",
        "masked_nodata_or_nonfinite_pixel_count",
        "masked_negative_value_pixel_count",
        "masked_mhc_valid_pixel_count",
        "masked_mhc_valid_area_m2",
        "masked_mhc_valid_fraction_of_rasterized_inspq_canopy",
        "masked_mhc_below_2m_pixel_count",
        "masked_mhc_below_2m_area_m2",
        "masked_mhc_below_2m_fraction_of_valid_mask",
        "masked_mhc_pixel_count_ge_2m",
        "masked_mhc_area_ge_2m_m2",
        "canopy_area_ge_2m_m2",
        "canopy_fraction_ge_2m_raw",
        "canopy_fraction_ge_2m",
        "canopy_pixel_count_ge_3m",
        "canopy_area_ge_3m_m2",
        "canopy_fraction_ge_3m",
        "canopy_fraction_ge_3m_of_inspq_canopy",
        "canopy_pixel_count_ge_7m",
        "canopy_area_ge_7m_m2",
        "canopy_fraction_ge_7m",
        "canopy_fraction_ge_7m_of_inspq_canopy",
        "canopy_height_mean_m",
        "canopy_height_std_m",
        "canopy_height_min_m",
        "canopy_height_max_m",
        "height_warning_pixel_count",
        "canopy_ge_3m_materially_exceeds_vector_mask",
        "source_dataset",
        "source_resolution_m",
        "canopy_ge_2m_definition",
        "canopy_height_statistic_population",
        "pixel_inclusion_rule",
    ]
    features = features[output_columns].sort_values("benchmark_order", kind="stable")
    if len(features) != len(coverage):
        raise ProcessingError("Final corrected feature row count is not 540.")
    if features["unit_id"].duplicated().any():
        raise ProcessingError("Final corrected unit_id values are not unique.")

    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / FEATURE_PARQUET_FILENAME
    csv_path = output_dir / FEATURE_CSV_FILENAME
    dictionary_path = output_dir / FEATURE_DICTIONARY_FILENAME
    atomic_write_parquet(parquet_path, features)
    atomic_write_csv(csv_path, features)

    feature_dictionary = {
        "dataset": "Montréal UGNN tract-level INSPQ-masked canopy features",
        "script": {"name": SCRIPT_NAME, "version": SCRIPT_VERSION},
        "row_key": "zone_id",
        "rows": len(features),
        "important_semantics": {
            "canopy_ge_2m": (
                "Exact vector area of INSPQ Montréal canopy polygons, which "
                "represent vegetation taller than 2 m."
            ),
            "canopy_ge_3m_and_ge_7m": (
                "Areas of source-valid 1 m MRNF MHC pixels meeting each height "
                "threshold and whose centres lie inside the INSPQ canopy mask."
            ),
            "canopy_height_moments_population": (
                "Source-valid MRNF MHC pixels >=2 m inside the INSPQ mask."
            ),
            "pixel_rule": "pixel centre; all_touched=False",
            "raw_raster_retention": "none after durable tile checkpoint",
            "earlier_unmasked_output": (
                "Retained separately as a diagnostic and not overwritten."
            ),
        },
        "training_features_recommended": [
            "canopy_fraction_ge_2m",
            "canopy_fraction_ge_3m",
            "canopy_fraction_ge_7m",
            "canopy_height_mean_m",
            "canopy_height_std_m",
        ],
        "quality_fields_recommended": [
            "masked_mhc_valid_fraction_of_rasterized_inspq_canopy",
            "masked_mhc_below_2m_fraction_of_valid_mask",
            "height_warning_pixel_count",
            "canopy_ge_3m_materially_exceeds_vector_mask",
        ],
        "features": {
            "canopy_fraction_ge_2m": (
                "Exact INSPQ canopy polygon area divided by tract area."
            ),
            "canopy_fraction_ge_3m": (
                "INSPQ-masked valid MHC area >=3 m divided by tract area."
            ),
            "canopy_fraction_ge_7m": (
                "INSPQ-masked valid MHC area >=7 m divided by tract area."
            ),
            "canopy_height_mean_m": (
                "Mean masked MHC height among source-valid pixels >=2 m."
            ),
            "canopy_height_std_m": (
                "Population standard deviation of masked MHC heights >=2 m."
            ),
        },
    }
    atomic_write_json(dictionary_path, feature_dictionary)

    summary = {
        "feature_row_count": len(features),
        "unique_zone_id_count": int(features["zone_id"].nunique()),
        "tracts_without_inspq_canopy": int(
            (features["canopy_area_ge_2m_m2"] == 0).sum()
        ),
        "tracts_without_masked_mhc_ge_2m": int(
            (features["masked_mhc_pixel_count_ge_2m"] == 0).sum()
        ),
        "height_warning_pixel_count_total": int(
            features["height_warning_pixel_count"].sum()
        ),
        "tracts_with_height_warning_pixels": int(
            (features["height_warning_pixel_count"] > 0).sum()
        ),
        "tracts_with_material_ge3_vector_excess": int(
            features["canopy_ge_3m_materially_exceeds_vector_mask"].sum()
        ),
        "canopy_fraction_ge_2m_summary": json_safe(
            features["canopy_fraction_ge_2m"].describe().to_dict()
        ),
        "canopy_fraction_ge_3m_summary": json_safe(
            features["canopy_fraction_ge_3m"].describe().to_dict()
        ),
        "canopy_fraction_ge_7m_summary": json_safe(
            features["canopy_fraction_ge_7m"].describe().to_dict()
        ),
        "canopy_height_max_m_summary": json_safe(
            features["canopy_height_max_m"].describe().to_dict()
        ),
        "masked_mhc_valid_fraction_summary": json_safe(
            features[
                "masked_mhc_valid_fraction_of_rasterized_inspq_canopy"
            ].describe().to_dict()
        ),
        "outputs": {
            "parquet": path_record(parquet_path, len(features)),
            "csv": path_record(csv_path, len(features)),
            "feature_dictionary": path_record(dictionary_path),
        },
    }
    return features, summary


def build_audit(
    *,
    args: argparse.Namespace,
    input_audit: Mapping[str, Any],
    contract_hash: str,
    manifest: pd.DataFrame,
    selected_rows: pd.DataFrame,
    states: list[dict[str, Any]],
    processing_manifest_path: Path,
    raster_inventory_path: Path,
    final_summary: Mapping[str, Any] | None,
    failures: list[dict[str, Any]],
) -> dict[str, Any]:
    status_counts = pd.Series(
        [state.get("status", "unknown") for state in states], dtype="string"
    ).value_counts(dropna=False).to_dict()
    all_completed = all(state.get("status") == "completed" for state in states)
    if failures:
        status = "FAIL"
    elif args.dry_run:
        status = "PLAN"
    elif all_completed and final_summary is not None:
        status = "PASS"
    else:
        status = "PARTIAL"
    return {
        "status": status,
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "generated_at_utc": utc_now(),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "geopandas_version": gpd.__version__,
            "numpy_version": np.__version__,
            "pyogrio_version": pyogrio.__version__,
            "rasterio_version": rasterio.__version__,
            "requests_version": requests.__version__,
        },
        "processing_contract_sha256": contract_hash,
        "parameters": {
            "expected_tract_count": args.expected_tract_count,
            "start_order": args.start_order,
            "limit": args.limit,
            "force": args.force,
            "keep_rasters": args.keep_rasters,
            "dry_run": args.dry_run,
            "expected_resolution_m": args.expected_resolution_m,
            "negative_tolerance_m": args.negative_tolerance_m,
            "height_warning_threshold_m": args.height_warning_threshold_m,
            "inspq_layer": args.inspq_layer,
            "gridcode_field": args.gridcode_field,
            "gridcode_value": args.gridcode_value,
            "storage_policy": EXPECTED_STORAGE_POLICY,
            "maximum_concurrent_full_tiles": 1,
        },
        "inputs": input_audit,
        "selection": {
            "manifest_tile_count": len(manifest),
            "selected_this_invocation_count": len(selected_rows),
            "selected_this_invocation": selected_rows[
                ["selection_order", "feuillet20k"]
            ].to_dict("records"),
        },
        "processing": {
            "state_counts": {
                str(key): int(value) for key, value in status_counts.items()
            },
            "all_tiles_completed": all_completed,
            "failures": failures,
            "processing_manifest": path_record(processing_manifest_path, len(states)),
            "raster_inventory": path_record(raster_inventory_path),
            "temporary_rasters_retained": [
                state.get("temporary_raster_path")
                for state in states
                if state.get("temporary_raster_path")
                and Path(state["temporary_raster_path"]).exists()
            ],
        },
        "finalization": final_summary,
        "next_step": (
            "Review the corrected INSPQ-masked distributions and compare them "
            "against the earlier unmasked diagnostic before promoting the "
            "recommended features into the UGNN static feature contract."
            if status == "PASS"
            else (
                "Run without --dry-run to begin corrected streaming processing."
                if status == "PLAN"
                else "Resume this script until every selected tile is completed."
            )
        ),
    }


def main() -> int:
    args = parse_arguments()
    args.processing_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.processing_dir / "checkpoints"
    contribution_dir = args.processing_dir / "tile_contributions"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    contribution_dir.mkdir(parents=True, exist_ok=True)

    try:
        manifest, crosswalk, coverage, tracts, inspq_info, input_audit = load_inputs(args)
        contract_hash = processing_contract_hash(args, input_audit)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    selected_rows = manifest.loc[
        manifest["selection_order"] >= args.start_order
    ].copy()
    if args.limit is not None:
        selected_rows = selected_rows.head(args.limit)

    failures: list[dict[str, Any]] = []
    if not args.dry_run:
        session = build_http_session(args)
        try:
            for row in selected_rows.to_dict("records"):
                sheet = normalize_text(row["feuillet20k"])
                if not args.quiet:
                    print(
                        f"[{int(row['selection_order'])}/{len(manifest)}] "
                        f"Processing {sheet} with INSPQ mask...",
                        flush=True,
                    )
                try:
                    process_one_tile(
                        pd.Series(row),
                        args=args,
                        session=session,
                        crosswalk=crosswalk,
                        tracts=tracts,
                        inspq_info=inspq_info,
                        contract_hash=contract_hash,
                        checkpoint_dir=checkpoint_dir,
                        contribution_dir=contribution_dir,
                    )
                except Exception as error:
                    failure = {
                        "selection_order": int(row["selection_order"]),
                        "feuillet20k": sheet,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                    failures.append(failure)
                    print(f"ERROR {sheet}: {error}", file=sys.stderr, flush=True)
                    if args.fail_fast:
                        break

                states_now = collect_states(manifest, checkpoint_dir, contract_hash)
                write_processing_summaries(states_now, args.processing_dir)
        finally:
            session.close()

    states = collect_states(manifest, checkpoint_dir, contract_hash)
    processing_manifest_path, raster_inventory_path = write_processing_summaries(
        states, args.processing_dir
    )

    final_summary: Mapping[str, Any] | None = None
    if (
        not args.dry_run
        and not failures
        and all(state.get("status") == "completed" for state in states)
    ):
        try:
            _, final_summary = finalize_features(
                manifest,
                coverage,
                checkpoint_dir,
                contribution_dir,
                args.output_dir,
                args,
            )
        except Exception as error:
            failures.append(
                {
                    "stage": "finalization",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            print(f"ERROR finalization: {error}", file=sys.stderr)

    audit = build_audit(
        args=args,
        input_audit=input_audit,
        contract_hash=contract_hash,
        manifest=manifest,
        selected_rows=selected_rows,
        states=states,
        processing_manifest_path=processing_manifest_path,
        raster_inventory_path=raster_inventory_path,
        final_summary=final_summary,
        failures=failures,
    )
    audit_path = args.processing_dir / AUDIT_FILENAME
    atomic_write_json(audit_path, audit)

    if not args.quiet:
        print(f"Status: {audit['status']}")
        print(f"Audit: {audit_path}")
        if final_summary:
            print(
                "Corrected features: "
                f"{final_summary['outputs']['parquet']['path']}"
            )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
