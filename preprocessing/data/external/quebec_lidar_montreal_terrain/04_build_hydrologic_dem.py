#!/usr/bin/env python3
"""Build the Montréal hydrological DEM with classification-guided conditioning.

This Stage 4 implementation supports two explicit modes.

``global``
    Reproduce the original Stage 4 behavior: build the aligned 5 m raw DEM from
    the verified Québec LiDAR MNT tiles and fill every enclosed depression to
    its spill level by grayscale morphological reconstruction.

``selective``
    Consume the accepted Stage 04c sink-classification contract produced from
    the original global-fill DEM. Reuse the exact classified baseline rasters,
    preserve complete parent basins containing mapped cuvettes, official water
    bodies, or geometry-only major sinks, and retain normal global filling
    everywhere else.

``auto`` (default)
    Use ``selective`` when the accepted classification audit and component table
    exist; otherwise use ``global``.

The selective policy operates on complete positive-fill parent basins rather
than individual deep components. Therefore, a small unclassified component
inside a basin that also contains a mapped cuvette or waterbody cannot cause a
partial fill of the same physical basin.

Important interpretation
------------------------
The conditioned raster remains a terrain-based surface-routing preparation
layer. It does not represent underground sewer topology, pumping, observed
flooding, or hydraulic connectivity. Preserving a mapped sink means only that
Stage 4 does not erase its observed terrain depression. Stage 5 remains blocked
until Stage 04b and Stage 04c are rerun against the revised rasters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import rasterio
    from affine import Affine
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, bounds as window_bounds
    from scipy.ndimage import binary_erosion, find_objects, label
    from shapely.geometry import GeometryCollection
    from shapely.ops import unary_union
    from skimage.morphology import reconstruction
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install geopandas, pandas, numpy, shapely, "
        "rasterio, affine, scipy, scikit-image, pyproj, and pyarrow before "
        "running this script."
    ) from error


SCRIPT_NAME = "04_build_hydrologic_dem.py"
SCRIPT_VERSION = "2.0.1"

DATASET_ROOT = Path("data/external/quebec_lidar_montreal_terrain")
DEFAULT_BENCHMARK_TABLE = (
    Path("urban_graph_benchmark")
    / "outputs"
    / "mtl_311_water_v0"
    / "datasets"
    / "tract_static_features.parquet"
)
DEFAULT_TRACT_GEOMETRIES = (
    Path("data/spatial_frame_population_2021")
    / "output"
    / "clean_quebec_census_tract_spatial_frame_with_population_2021.parquet"
)
DEFAULT_MNT_DIRECTORY = (
    DATASET_ROOT / "outputs" / "lidar_acquisition" / "mnt_tiles"
)
DEFAULT_ACQUISITION_AUDIT = (
    DATASET_ROOT
    / "outputs"
    / "lidar_acquisition"
    / "lidar_acquisition_audit.csv"
)
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "outputs" / "lidar_hydrology"
DEFAULT_CLASSIFICATION_DIR = DEFAULT_OUTPUT_DIR / "sink_classification"
DEFAULT_CLASSIFICATION_AUDIT = (
    DEFAULT_CLASSIFICATION_DIR
    / "major_hydrologic_sink_classification_audit.json"
)
DEFAULT_CLASSIFICATION_COMPONENTS = (
    DEFAULT_CLASSIFICATION_DIR
    / "major_hydrologic_sink_components.csv"
)
DEFAULT_BASELINE_DIR = (
    DEFAULT_OUTPUT_DIR / "selective_conditioning_baseline"
)

DEFAULT_ROUTING_RESOLUTION_M = 5.0
DEFAULT_BUFFER_M = 500.0
DEFAULT_BLOCK_SIZE = 512
DEFAULT_OUTPUT_NODATA = -9999.0
DEFAULT_EXPECTED_ZONE_COUNT = 540
DEFAULT_EXPECTED_RASTER_COUNT = 9
DEFAULT_MINIMUM_TRACT_GRID_COVERAGE = 0.999
DEFAULT_MAX_CONDITIONING_CELLS = 100_000_000
DEFAULT_ESTIMATED_BYTES_PER_CELL_GLOBAL = 36
DEFAULT_ESTIMATED_BYTES_PER_CELL_SELECTIVE = 52
DEFAULT_CONDITIONING_MODE = "auto"
DEFAULT_PRESERVE_CLASSES = (
    "water_body",
    "mapped_cuvette",
    "major_enclosed_sink",
)
DEFAULT_FILL_ELIGIBLE_CLASS = "unclassified"
DEFAULT_MINIMUM_CLASSIFICATION_VERSION = (1, 1, 1)

RASTER_SUFFIXES = {".tif", ".tiff"}
FLOAT_TOLERANCE = 1e-6
ALIGNMENT_TOLERANCE_PIXELS = 1e-6
FILL_DEPTH_TOLERANCE_M = 1e-6
BASELINE_CONSISTENCY_TOLERANCE_M = 1e-4

MANIFEST_FILENAME = "hydrologic_dem_tile_manifest.csv"
AUDIT_FILENAME = "hydrologic_dem_build_audit.json"
REPORT_FILENAME = "hydrologic_dem_build_report.md"
BASIN_POLICY_FILENAME = "hydrologic_dem_parent_basin_policy.csv"
BASELINE_MANIFEST_FILENAME = "selective_conditioning_baseline_manifest.json"

CLASSIFICATION_PRIORITY = {
    "water_body": 0,
    "mapped_cuvette": 1,
    "major_enclosed_sink": 2,
    "unclassified": 3,
}
POLICY_CODE_BY_CLASS = {
    "mapped_cuvette": 1,
    "water_body": 2,
    "major_enclosed_sink": 3,
}
POLICY_CODE_MEANING = {
    0: "fill_eligible_or_not_classified",
    1: "preserve_mapped_cuvette_basin",
    2: "preserve_water_body_basin",
    3: "preserve_geometry_only_major_basin",
    255: "outside_valid_domain",
}


class HydrologicDemError(RuntimeError):
    """Raised when the hydrological DEM contract cannot be satisfied."""


@dataclass(frozen=True)
class RasterContract:
    path: Path
    sha256: str
    size_bytes: int
    crs: CRS
    transform: Affine
    width: int
    height: int
    dtype: str
    nodata: float | None
    bounds: tuple[float, float, float, float]
    resolution_x: float
    resolution_y: float


@dataclass(frozen=True)
class TargetGrid:
    crs: CRS
    transform: Affine
    width: int
    height: int
    bounds: tuple[float, float, float, float]
    resolution_m: float


@dataclass
class TileContribution:
    path: Path
    valid_resampled_cell_count: int = 0
    contributed_cell_count: int = 0
    overlap_cell_count: int = 0
    intersecting_output_block_count: int = 0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the Montréal hydrological DEM using either global or "
            "classification-guided selective depression filling."
        )
    )
    parser.add_argument(
        "--benchmark-table",
        type=Path,
        default=DEFAULT_BENCHMARK_TABLE,
    )
    parser.add_argument(
        "--tract-geometries",
        type=Path,
        default=DEFAULT_TRACT_GEOMETRIES,
    )
    parser.add_argument(
        "--mnt-directory",
        type=Path,
        default=DEFAULT_MNT_DIRECTORY,
    )
    parser.add_argument(
        "--acquisition-audit",
        type=Path,
        default=DEFAULT_ACQUISITION_AUDIT,
    )
    parser.add_argument("--benchmark-id-column", default="zone_id")
    parser.add_argument("--geometry-id-column", default="unit_id")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--routing-resolution-m",
        type=float,
        default=DEFAULT_ROUTING_RESOLUTION_M,
    )
    parser.add_argument(
        "--buffer-m",
        type=float,
        default=DEFAULT_BUFFER_M,
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_BLOCK_SIZE,
    )
    parser.add_argument(
        "--output-nodata",
        type=float,
        default=DEFAULT_OUTPUT_NODATA,
    )
    parser.add_argument(
        "--expected-zone-count",
        type=int,
        default=DEFAULT_EXPECTED_ZONE_COUNT,
    )
    parser.add_argument(
        "--expected-raster-count",
        type=int,
        default=DEFAULT_EXPECTED_RASTER_COUNT,
        help="Set to 0 to disable the source-raster count check.",
    )
    parser.add_argument(
        "--minimum-tract-grid-coverage",
        type=float,
        default=DEFAULT_MINIMUM_TRACT_GRID_COVERAGE,
    )
    parser.add_argument(
        "--max-conditioning-cells",
        type=int,
        default=DEFAULT_MAX_CONDITIONING_CELLS,
    )
    parser.add_argument(
        "--conditioning-mode",
        choices=("auto", "global", "selective"),
        default=DEFAULT_CONDITIONING_MODE,
        help=(
            "auto uses selective mode when accepted Stage 04c artifacts exist, "
            "otherwise global mode."
        ),
    )
    parser.add_argument(
        "--classification-audit",
        type=Path,
        default=DEFAULT_CLASSIFICATION_AUDIT,
    )
    parser.add_argument(
        "--classification-components",
        type=Path,
        default=DEFAULT_CLASSIFICATION_COMPONENTS,
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=DEFAULT_BASELINE_DIR,
        help=(
            "Immutable snapshot of the globally filled rasters and accepted "
            "classification contract used by selective mode."
        ),
    )
    parser.add_argument(
        "--preserve-classes",
        default=",".join(DEFAULT_PRESERVE_CLASSES),
        help=(
            "Comma-separated Stage 04c classes whose complete parent basins "
            "must be restored to the raw DEM."
        ),
    )
    parser.add_argument(
        "--skip-source-hashes",
        action="store_true",
        help="Skip re-hashing the large source MNT files.",
    )
    parser.add_argument(
        "--skip-classification-hashes",
        action="store_true",
        help=(
            "Skip Stage 04c input/output hash verification. This weakens the "
            "provenance contract and is not recommended."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace current Stage 4 outputs intentionally.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the planned mode without writing outputs.",
    )
    return parser.parse_args()


def sha256_file(
    path: Path,
    chunk_size: int = 8 * 1024 * 1024,
) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonicalize_identifier(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    value_text = str(value).strip()
    if not value_text:
        return ""
    try:
        numeric = float(value_text)
    except (TypeError, ValueError):
        return value_text
    if not math.isfinite(numeric):
        return ""
    return f"{numeric:.2f}"


def python_scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, CRS):
        return value.to_wkt()
    if isinstance(value, Affine):
        return list(value)[:6]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def json_safe(value: Any) -> Any:
    converted = python_scalar(value)
    if converted is not value:
        return json_safe(converted)
    if isinstance(value, Mapping):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    return value


def load_json(path: Path, label_name: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label_name} does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise HydrologicDemError(
            f"{label_name} must contain a JSON object."
        )
    return value


def nested(mapping_value: Mapping[str, Any], *keys: str) -> Any:
    current: Any = mapping_value
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            raise HydrologicDemError(
                "Missing required key: " + ".".join(keys)
            )
        current = current[key]
    return current


def parse_version(value: str) -> tuple[int, int, int]:
    pieces = value.strip().split(".")
    if len(pieces) < 3:
        raise HydrologicDemError(
            f"Invalid semantic version: {value!r}"
        )
    try:
        return tuple(int(piece) for piece in pieces[:3])
    except ValueError as error:
        raise HydrologicDemError(
            f"Invalid semantic version: {value!r}"
        ) from error


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise HydrologicDemError(f"Unsupported table format: {path}")


def read_geometries(path: Path) -> gpd.GeoDataFrame:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        return gpd.read_parquet(path)
    return gpd.read_file(path)


def validate_inputs_exist(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required inputs:\n- " + "\n- ".join(missing)
        )


def resolution_token(value: float) -> str:
    if math.isclose(value, round(value), abs_tol=1e-9):
        return str(int(round(value)))
    return (
        f"{value:.6f}"
        .rstrip("0")
        .rstrip(".")
        .replace(".", "p")
    )


def output_paths(
    output_dir: Path,
    routing_resolution_m: float,
) -> dict[str, Path]:
    token = resolution_token(routing_resolution_m)
    raster_dir = output_dir / "rasters"
    return {
        "raw_dem": (
            raster_dir
            / f"montreal_hydrology_dem_raw_{token}m.tif"
        ),
        "conditioned_dem": (
            raster_dir
            / f"montreal_hydrology_dem_conditioned_{token}m.tif"
        ),
        "fill_depth": (
            raster_dir
            / f"montreal_depression_fill_depth_{token}m.tif"
        ),
        "preserved_basin_mask": (
            raster_dir
            / f"montreal_preserved_sink_basin_mask_{token}m.tif"
        ),
        "tile_manifest": output_dir / MANIFEST_FILENAME,
        "basin_policy": output_dir / BASIN_POLICY_FILENAME,
        "audit": output_dir / AUDIT_FILENAME,
        "report": output_dir / REPORT_FILENAME,
    }


def prepare_outputs(
    paths: Mapping[str, Path],
    overwrite: bool,
    *,
    mode: str,
) -> None:
    required = [
        paths["conditioned_dem"],
        paths["fill_depth"],
        paths["preserved_basin_mask"],
        paths["tile_manifest"],
        paths["basin_policy"],
        paths["audit"],
        paths["report"],
    ]
    if mode == "global":
        required.append(paths["raw_dem"])

    existing = [path for path in required if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Stage 4 outputs already exist. Re-run with --overwrite:\n- "
            + "\n- ".join(str(path) for path in existing)
        )
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)


def load_benchmark_and_tracts(
    benchmark_path: Path,
    geometry_path: Path,
    benchmark_id_column: str,
    geometry_id_column: str,
    expected_zone_count: int,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, dict[str, Any]]:
    benchmark = read_table(benchmark_path)
    if benchmark_id_column not in benchmark.columns:
        raise HydrologicDemError(
            f"Benchmark table is missing {benchmark_id_column!r}."
        )

    benchmark = benchmark.copy()
    benchmark["_canonical_zone_id"] = benchmark[
        benchmark_id_column
    ].map(canonicalize_identifier)
    if benchmark["_canonical_zone_id"].eq("").any():
        raise HydrologicDemError(
            "Benchmark table contains missing or invalid zone IDs."
        )
    if benchmark["_canonical_zone_id"].duplicated().any():
        raise HydrologicDemError(
            "Benchmark zone IDs are not unique."
        )
    if (
        expected_zone_count > 0
        and len(benchmark) != expected_zone_count
    ):
        raise HydrologicDemError(
            f"Expected {expected_zone_count} benchmark zones, "
            f"found {len(benchmark)}."
        )

    tracts = read_geometries(geometry_path)
    if geometry_id_column not in tracts.columns:
        raise HydrologicDemError(
            f"Geometry table is missing {geometry_id_column!r}."
        )
    if tracts.crs is None:
        raise HydrologicDemError(
            "Tract geometry table has no CRS."
        )

    tracts = tracts[
        [geometry_id_column, tracts.geometry.name]
    ].copy()
    if tracts.geometry.name != "geometry":
        tracts = tracts.rename_geometry("geometry")
    tracts["_canonical_zone_id"] = tracts[
        geometry_id_column
    ].map(canonicalize_identifier)

    needed = set(benchmark["_canonical_zone_id"])
    matched = tracts.loc[
        tracts["_canonical_zone_id"].isin(needed)
    ].copy()
    if matched["_canonical_zone_id"].duplicated().any():
        raise HydrologicDemError(
            "Matched tract geometries are not unique."
        )
    missing = sorted(
        needed - set(matched["_canonical_zone_id"])
    )
    if missing:
        raise HydrologicDemError(
            f"Missing geometries for {len(missing)} zones: {missing[:10]}"
        )
    if matched.geometry.isna().any() or matched.geometry.is_empty.any():
        raise HydrologicDemError(
            "Matched tract geometries contain null or empty values."
        )
    invalid = ~matched.geometry.is_valid
    if invalid.any():
        identifiers = matched.loc[
            invalid,
            "_canonical_zone_id",
        ].tolist()
        raise HydrologicDemError(
            "Matched tract geometries are invalid; silent repair is "
            f"prohibited: {identifiers[:10]}"
        )

    order = {
        identifier: index
        for index, identifier in enumerate(
            benchmark["_canonical_zone_id"]
        )
    }
    matched["_benchmark_order"] = matched[
        "_canonical_zone_id"
    ].map(order)
    matched = matched.sort_values(
        "_benchmark_order"
    ).reset_index(drop=True)

    audit = {
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": sha256_file(benchmark_path),
        "benchmark_row_count": len(benchmark),
        "benchmark_unique_zone_count": int(
            benchmark["_canonical_zone_id"].nunique()
        ),
        "geometry_path": str(geometry_path),
        "geometry_sha256": sha256_file(geometry_path),
        "geometry_source_crs": tracts.crs.to_wkt(),
        "matched_geometry_count": len(matched),
        "invalid_matched_geometry_count": 0,
        "missing_geometry_count": 0,
        "benchmark_id_column": benchmark_id_column,
        "geometry_id_column": geometry_id_column,
    }
    return benchmark, matched, audit


def discover_mnt_rasters(
    directory: Path,
    expected_count: int,
    acquisition_audit_path: Path,
) -> tuple[list[Path], dict[str, Any]]:
    if not directory.is_dir():
        raise HydrologicDemError(
            f"MNT directory does not exist: {directory}"
        )
    rasters = sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.casefold() in RASTER_SUFFIXES
    )
    if not rasters:
        raise HydrologicDemError(
            f"No GeoTIFF rasters found in {directory}"
        )
    if expected_count > 0 and len(rasters) != expected_count:
        raise HydrologicDemError(
            f"Expected {expected_count} MNT rasters, "
            f"found {len(rasters)}."
        )

    audit_text = acquisition_audit_path.read_text(
        encoding="utf-8",
        errors="replace",
    )
    absent = [
        path.name
        for path in rasters
        if path.name not in audit_text
        and path.stem not in audit_text
    ]
    if absent:
        raise HydrologicDemError(
            "Source rasters are not referenced by the acquisition audit: "
            f"{absent}"
        )

    return rasters, {
        "mnt_directory": str(directory),
        "discovered_raster_count": len(rasters),
        "raster_filenames": [path.name for path in rasters],
        "acquisition_audit_path": str(acquisition_audit_path),
        "acquisition_audit_sha256": sha256_file(
            acquisition_audit_path
        ),
        "all_rasters_referenced_by_acquisition_audit": True,
    }


def inspect_rasters(
    raster_paths: Sequence[Path],
    skip_hashes: bool,
) -> tuple[list[RasterContract], dict[str, Any]]:
    contracts: list[RasterContract] = []
    reference_crs: CRS | None = None
    reference_transform: Affine | None = None
    reference_resolution: tuple[float, float] | None = None

    for path in raster_paths:
        with rasterio.open(path) as source:
            if source.count != 1:
                raise HydrologicDemError(
                    f"Expected one band: {path}"
                )
            if source.crs is None or not source.crs.is_projected:
                raise HydrologicDemError(
                    f"Raster CRS must be projected: {path}"
                )
            linear_unit_factor = source.crs.linear_units_factor[1]
            if not math.isclose(
                float(linear_unit_factor),
                1.0,
                abs_tol=1e-12,
            ):
                raise HydrologicDemError(
                    f"Raster horizontal units must be metres: {path}"
                )
            transform = source.transform
            if (
                abs(transform.b) > FLOAT_TOLERANCE
                or abs(transform.d) > FLOAT_TOLERANCE
            ):
                raise HydrologicDemError(
                    f"Rotated/sheared raster unsupported: {path}"
                )
            resolution_x = abs(float(transform.a))
            resolution_y = abs(float(transform.e))
            if (
                resolution_x <= 0
                or resolution_y <= 0
            ):
                raise HydrologicDemError(
                    f"Invalid raster resolution: {path}"
                )
            if not np.issubdtype(
                np.dtype(source.dtypes[0]),
                np.floating,
            ):
                raise HydrologicDemError(
                    f"Expected floating-point MNT: {path}"
                )
            if source.nodata is None:
                raise HydrologicDemError(
                    f"Raster has no NoData value: {path}"
                )

            if reference_crs is None:
                reference_crs = source.crs
                reference_transform = transform
                reference_resolution = (
                    resolution_x,
                    resolution_y,
                )
            else:
                assert reference_transform is not None
                assert reference_resolution is not None
                if source.crs != reference_crs:
                    raise HydrologicDemError(
                        f"Raster CRS mismatch: {path.name}"
                    )
                if not (
                    math.isclose(
                        resolution_x,
                        reference_resolution[0],
                        abs_tol=FLOAT_TOLERANCE,
                    )
                    and math.isclose(
                        resolution_y,
                        reference_resolution[1],
                        abs_tol=FLOAT_TOLERANCE,
                    )
                ):
                    raise HydrologicDemError(
                        f"Raster resolution mismatch: {path.name}"
                    )
                x_offset = (
                    transform.c - reference_transform.c
                ) / resolution_x
                y_offset = (
                    reference_transform.f - transform.f
                ) / resolution_y
                if (
                    abs(x_offset - round(x_offset))
                    > ALIGNMENT_TOLERANCE_PIXELS
                    or abs(y_offset - round(y_offset))
                    > ALIGNMENT_TOLERANCE_PIXELS
                ):
                    raise HydrologicDemError(
                        f"Raster grid alignment mismatch: {path.name}"
                    )

            contracts.append(
                RasterContract(
                    path=path,
                    sha256=(
                        ""
                        if skip_hashes
                        else sha256_file(path)
                    ),
                    size_bytes=path.stat().st_size,
                    crs=source.crs,
                    transform=transform,
                    width=source.width,
                    height=source.height,
                    dtype=source.dtypes[0],
                    nodata=float(source.nodata),
                    bounds=(
                        float(source.bounds.left),
                        float(source.bounds.bottom),
                        float(source.bounds.right),
                        float(source.bounds.top),
                    ),
                    resolution_x=resolution_x,
                    resolution_y=resolution_y,
                )
            )

    assert reference_crs is not None
    assert reference_resolution is not None
    if not math.isclose(
        reference_resolution[0],
        reference_resolution[1],
        abs_tol=FLOAT_TOLERANCE,
    ):
        raise HydrologicDemError(
            "Source MNT pixels must be square."
        )

    return contracts, {
        "raster_count": len(contracts),
        "common_crs": reference_crs.to_wkt(),
        "common_resolution_x": reference_resolution[0],
        "common_resolution_y": reference_resolution[1],
        "all_single_band": True,
        "all_float": True,
        "all_have_nodata": True,
        "all_grids_aligned": True,
        "source_hashes_recomputed": not skip_hashes,
    }


def polygonal_union(geometries: Iterable[Any]) -> Any:
    nonempty = [
        geometry
        for geometry in geometries
        if geometry is not None and not geometry.is_empty
    ]
    if not nonempty:
        return GeometryCollection()
    union = unary_union(nonempty)
    return union if not union.is_empty else GeometryCollection()


def snap_target_grid(
    bounds: tuple[float, float, float, float],
    reference_transform: Affine,
    resolution_m: float,
    crs: CRS,
) -> TargetGrid:
    min_x, min_y, max_x, max_y = bounds
    origin_x = float(reference_transform.c)
    origin_y = float(reference_transform.f)

    left = (
        origin_x
        + math.floor(
            (min_x - origin_x) / resolution_m
        )
        * resolution_m
    )
    right = (
        origin_x
        + math.ceil(
            (max_x - origin_x) / resolution_m
        )
        * resolution_m
    )
    top = (
        origin_y
        + math.ceil(
            (max_y - origin_y) / resolution_m
        )
        * resolution_m
    )
    bottom = (
        origin_y
        + math.floor(
            (min_y - origin_y) / resolution_m
        )
        * resolution_m
    )

    width = int(round((right - left) / resolution_m))
    height = int(round((top - bottom) / resolution_m))
    if width <= 0 or height <= 0:
        raise HydrologicDemError(
            f"Invalid target grid dimensions: {width}x{height}"
        )

    transform = Affine(
        resolution_m,
        0.0,
        left,
        0.0,
        -resolution_m,
        top,
    )
    return TargetGrid(
        crs=crs,
        transform=transform,
        width=width,
        height=height,
        bounds=(left, bottom, right, top),
        resolution_m=resolution_m,
    )


def build_grid_and_masks(
    tracts: gpd.GeoDataFrame,
    contracts: Sequence[RasterContract],
    routing_resolution_m: float,
    buffer_m: float,
) -> tuple[TargetGrid, np.ndarray, np.ndarray, dict[str, Any]]:
    if not contracts:
        raise HydrologicDemError("No raster contracts supplied.")
    source_resolution = contracts[0].resolution_x
    ratio = routing_resolution_m / source_resolution
    if (
        routing_resolution_m <= 0
        or abs(ratio - round(ratio)) > FLOAT_TOLERANCE
    ):
        raise HydrologicDemError(
            "--routing-resolution-m must be a positive integer multiple "
            "of the source pixel size."
        )
    if buffer_m < 0 or not math.isfinite(buffer_m):
        raise HydrologicDemError(
            "--buffer-m must be finite and nonnegative."
        )

    target_crs = contracts[0].crs
    projected = tracts.to_crs(target_crs)
    tract_union = polygonal_union(projected.geometry)
    if tract_union.is_empty:
        raise HydrologicDemError("Tract union is empty.")
    domain_geometry = tract_union.buffer(buffer_m)
    if domain_geometry.is_empty:
        raise HydrologicDemError("Buffered domain is empty.")

    grid = snap_target_grid(
        tuple(float(value) for value in domain_geometry.bounds),
        contracts[0].transform,
        routing_resolution_m,
        target_crs,
    )

    shape = (grid.height, grid.width)
    tract_mask = rasterize(
        [(tract_union, 1)],
        out_shape=shape,
        transform=grid.transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)
    domain_mask = rasterize(
        [(domain_geometry, 1)],
        out_shape=shape,
        transform=grid.transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)

    if not tract_mask.any() or not domain_mask.any():
        raise HydrologicDemError(
            "Rasterized tract/domain mask is empty."
        )
    if np.any(tract_mask & ~domain_mask):
        raise HydrologicDemError(
            "Tract mask extends outside buffered domain mask."
        )

    cell_area = routing_resolution_m**2
    return grid, tract_mask, domain_mask, {
        "crs_wkt": grid.crs.to_wkt(),
        "transform": list(grid.transform)[:6],
        "bounds": list(grid.bounds),
        "width": grid.width,
        "height": grid.height,
        "cell_count": grid.width * grid.height,
        "resolution_m": routing_resolution_m,
        "tract_cell_count": int(tract_mask.sum()),
        "domain_cell_count": int(domain_mask.sum()),
        "tract_rasterized_area_m2": float(
            tract_mask.sum() * cell_area
        ),
        "domain_rasterized_area_m2": float(
            domain_mask.sum() * cell_area
        ),
        "all_touched": False,
    }


def window_slices(window: Window) -> tuple[slice, slice]:
    row_start = int(window.row_off)
    row_stop = row_start + int(window.height)
    column_start = int(window.col_off)
    column_stop = column_start + int(window.width)
    return (
        slice(row_start, row_stop),
        slice(column_start, column_stop),
    )


def intersect_bounds(
    first: Sequence[float],
    second: Sequence[float],
) -> bool:
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )


def geotiff_profile(
    grid: TargetGrid,
    *,
    dtype: str,
    nodata: float | int,
    block_size: int,
) -> dict[str, Any]:
    if block_size <= 0 or block_size % 16 != 0:
        raise HydrologicDemError(
            "--block-size must be a positive multiple of 16."
        )
    return {
        "driver": "GTiff",
        "width": grid.width,
        "height": grid.height,
        "count": 1,
        "dtype": dtype,
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": nodata,
        "tiled": True,
        "blockxsize": block_size,
        "blockysize": block_size,
        "compress": "DEFLATE",
        "predictor": 3 if dtype.startswith("float") else 2,
        "BIGTIFF": "IF_SAFER",
    }


def build_raw_mosaic(
    contracts: Sequence[RasterContract],
    grid: TargetGrid,
    tract_mask: np.ndarray,
    domain_mask: np.ndarray,
    output_path: Path,
    nodata: float,
    block_size: int,
) -> tuple[list[TileContribution], dict[str, Any]]:
    temp_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )
    if temp_path.exists():
        temp_path.unlink()

    contributions = {
        contract.path: TileContribution(contract.path)
        for contract in contracts
    }
    source_bounds = [
        transform_bounds(
            contract.crs,
            grid.crs,
            *contract.bounds,
            densify_pts=21,
        )
        for contract in contracts
    ]

    profile = geotiff_profile(
        grid,
        dtype="float32",
        nodata=nodata,
        block_size=block_size,
    )

    valid_domain_cells = 0
    valid_tract_cells = 0
    finite_min = math.inf
    finite_max = -math.inf
    finite_sum = 0.0
    finite_count = 0
    written_blocks = 0

    try:
        with ExitStack() as stack:
            sources = [
                stack.enter_context(
                    rasterio.open(contract.path)
                )
                for contract in contracts
            ]
            virtual_datasets = [
                stack.enter_context(
                    WarpedVRT(
                        source,
                        crs=grid.crs,
                        transform=grid.transform,
                        width=grid.width,
                        height=grid.height,
                        resampling=Resampling.average,
                        src_nodata=source.nodata,
                        nodata=nodata,
                        dtype="float32",
                    )
                )
                for source in sources
            ]
            with rasterio.open(
                temp_path,
                "w",
                **profile,
            ) as destination:
                destination.update_tags(
                    stage=SCRIPT_NAME,
                    product="raw_routing_dem",
                    resampling="average",
                    mosaic_rule=(
                        "first_valid_value_in_sorted_filename_order"
                    ),
                    domain="benchmark_tract_union_plus_buffer",
                )
                for _, window in destination.block_windows(1):
                    row_slice, column_slice = window_slices(window)
                    local_domain = domain_mask[
                        row_slice,
                        column_slice,
                    ]
                    local_tract = tract_mask[
                        row_slice,
                        column_slice,
                    ]
                    block = np.full(
                        (
                            int(window.height),
                            int(window.width),
                        ),
                        nodata,
                        dtype=np.float32,
                    )

                    if local_domain.any():
                        block_bounds = tuple(
                            float(value)
                            for value in window_bounds(
                                window,
                                grid.transform,
                            )
                        )
                        for (
                            contract,
                            dataset_bounds,
                            virtual,
                        ) in zip(
                            contracts,
                            source_bounds,
                            virtual_datasets,
                        ):
                            if not intersect_bounds(
                                block_bounds,
                                dataset_bounds,
                            ):
                                continue
                            contribution = contributions[contract.path]
                            contribution.intersecting_output_block_count += 1
                            values = virtual.read(
                                1,
                                window=window,
                                masked=True,
                                out_dtype="float32",
                            )
                            data = np.asarray(
                                values.data,
                                dtype=np.float32,
                            )
                            source_valid = (
                                ~np.ma.getmaskarray(values)
                                & np.isfinite(data)
                                & local_domain
                            )
                            valid_count = int(source_valid.sum())
                            if valid_count == 0:
                                continue
                            existing_valid = block != nodata
                            overlap = source_valid & existing_valid
                            fill = source_valid & ~existing_valid
                            contribution.valid_resampled_cell_count += (
                                valid_count
                            )
                            contribution.overlap_cell_count += int(
                                overlap.sum()
                            )
                            contribution.contributed_cell_count += int(
                                fill.sum()
                            )
                            block[fill] = data[fill]

                    destination.write(block, 1, window=window)
                    written_blocks += 1
                    valid = (
                        (block != nodata)
                        & np.isfinite(block)
                    )
                    valid_domain_cells += int(
                        (valid & local_domain).sum()
                    )
                    valid_tract_cells += int(
                        (valid & local_tract).sum()
                    )
                    if valid.any():
                        finite_values = block[valid].astype(
                            np.float64,
                            copy=False,
                        )
                        finite_min = min(
                            finite_min,
                            float(finite_values.min()),
                        )
                        finite_max = max(
                            finite_max,
                            float(finite_values.max()),
                        )
                        finite_sum += float(finite_values.sum())
                        finite_count += int(finite_values.size)

        os.replace(temp_path, output_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    domain_count = int(domain_mask.sum())
    tract_count = int(tract_mask.sum())
    return list(contributions.values()), {
        "output_block_count": written_blocks,
        "valid_domain_cell_count": valid_domain_cells,
        "valid_tract_cell_count": valid_tract_cells,
        "domain_cell_count": domain_count,
        "tract_cell_count": tract_count,
        "domain_coverage_fraction": (
            valid_domain_cells / domain_count
            if domain_count
            else 0.0
        ),
        "tract_coverage_fraction": (
            valid_tract_cells / tract_count
            if tract_count
            else 0.0
        ),
        "valid_value_count": finite_count,
        "minimum_elevation_m": (
            None if finite_count == 0 else finite_min
        ),
        "maximum_elevation_m": (
            None if finite_count == 0 else finite_max
        ),
        "mean_elevation_m": (
            None
            if finite_count == 0
            else finite_sum / finite_count
        ),
        "resampling": "average",
        "mosaic_rule": (
            "first_valid_value_in_sorted_filename_order"
        ),
        "raw_dem_strategy": "rebuilt_from_verified_mnt_tiles",
    }


def estimate_memory_bytes(
    cell_count: int,
    mode: str,
) -> int:
    bytes_per_cell = (
        DEFAULT_ESTIMATED_BYTES_PER_CELL_SELECTIVE
        if mode == "selective"
        else DEFAULT_ESTIMATED_BYTES_PER_CELL_GLOBAL
    )
    return cell_count * bytes_per_cell


def compute_global_fill(
    raw: np.ndarray,
    valid: np.ndarray,
    nodata: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    structure = np.ones((3, 3), dtype=bool)
    boundary = valid & ~binary_erosion(
        valid,
        structure=structure,
        border_value=0,
    )
    boundary_count = int(boundary.sum())
    if boundary_count == 0:
        raise HydrologicDemError(
            "Could not identify an outlet boundary."
        )

    component_labels, component_count = label(
        valid,
        structure=structure.astype(np.uint8),
    )
    boundary_components = {
        int(value)
        for value in np.unique(component_labels[boundary])
        if int(value) > 0
    }
    if len(boundary_components) != int(component_count):
        missing = sorted(
            set(range(1, int(component_count) + 1))
            - boundary_components
        )
        raise HydrologicDemError(
            "Some valid raster components have no outlet boundary: "
            f"{missing[:10]}"
        )

    valid_max = float(raw[valid].max())
    mask = raw.copy()
    mask[~valid] = valid_max
    seed = np.full(
        raw.shape,
        valid_max,
        dtype=np.float32,
    )
    seed[boundary] = raw[boundary]

    filled = reconstruction(
        seed,
        mask,
        method="erosion",
        footprint=np.ones((3, 3), dtype=np.uint8),
    ).astype(np.float32, copy=False)
    filled[~valid] = nodata

    depth = np.full(
        raw.shape,
        nodata,
        dtype=np.float32,
    )
    differences = (
        filled[valid].astype(np.float64)
        - raw[valid].astype(np.float64)
    )
    minimum_difference = float(differences.min())
    if minimum_difference < -FILL_DEPTH_TOLERANCE_M:
        raise HydrologicDemError(
            "Conditioning lowered elevations unexpectedly: "
            f"{minimum_difference} m"
        )
    differences = np.maximum(differences, 0.0)
    depth[valid] = differences.astype(np.float32)

    del mask, seed, component_labels
    return filled, depth, {
        "method": (
            "grayscale_morphological_reconstruction_by_erosion"
        ),
        "connectivity": 8,
        "outlet_boundary_cell_count": boundary_count,
        "valid_component_count": int(component_count),
        "minimum_conditioned_minus_raw_m": minimum_difference,
    }


def load_raster_arrays(
    raw_path: Path,
    conditioned_path: Path,
    fill_depth_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    paths = [raw_path, conditioned_path, fill_depth_path]
    validate_inputs_exist(paths)

    datasets = [rasterio.open(path) for path in paths]
    try:
        reference = datasets[0]
        for dataset, path in zip(datasets[1:], paths[1:]):
            if (
                dataset.width != reference.width
                or dataset.height != reference.height
                or dataset.transform != reference.transform
                or dataset.crs != reference.crs
            ):
                raise HydrologicDemError(
                    f"Baseline raster grid mismatch: {path}"
                )
            if dataset.nodata != reference.nodata:
                raise HydrologicDemError(
                    f"Baseline NoData mismatch: {path}"
                )

        raw = datasets[0].read(1, out_dtype="float32")
        conditioned = datasets[1].read(
            1,
            out_dtype="float32",
        )
        fill = datasets[2].read(1, out_dtype="float32")
        nodata = float(reference.nodata)
        valid = (
            (raw != nodata)
            & np.isfinite(raw)
        )
        conditioned_valid = (
            (conditioned != nodata)
            & np.isfinite(conditioned)
        )
        fill_valid = (
            (fill != nodata)
            & np.isfinite(fill)
        )
        if not np.array_equal(valid, conditioned_valid):
            raise HydrologicDemError(
                "Raw and conditioned valid masks differ."
            )
        if not np.array_equal(valid, fill_valid):
            raise HydrologicDemError(
                "Raw and fill-depth valid masks differ."
            )

        observed_difference = (
            conditioned[valid].astype(np.float64)
            - raw[valid].astype(np.float64)
        )
        minimum_difference = float(observed_difference.min())
        if minimum_difference < -BASELINE_CONSISTENCY_TOLERANCE_M:
            raise HydrologicDemError(
                "Baseline conditioned DEM lowers the raw DEM."
            )
        maximum_fill_error = float(
            np.max(
                np.abs(
                    observed_difference
                    - fill[valid].astype(np.float64)
                )
            )
        )
        if (
            maximum_fill_error
            > BASELINE_CONSISTENCY_TOLERANCE_M
        ):
            raise HydrologicDemError(
                "Baseline fill raster is inconsistent with "
                f"conditioned minus raw; maximum error={maximum_fill_error}."
            )

        metadata = {
            "width": reference.width,
            "height": reference.height,
            "cell_count": reference.width * reference.height,
            "transform": reference.transform,
            "crs": reference.crs,
            "crs_wkt": (
                reference.crs.to_wkt()
                if reference.crs is not None
                else None
            ),
            "nodata": nodata,
            "cell_area_m2": abs(
                reference.transform.a
                * reference.transform.e
            ),
            "valid_cell_count": int(valid.sum()),
            "maximum_fill_consistency_error_m": (
                maximum_fill_error
            ),
            "minimum_conditioned_minus_raw_m": (
                minimum_difference
            ),
            "profile": reference.profile.copy(),
        }
    finally:
        for dataset in datasets:
            dataset.close()

    return raw, conditioned, fill, valid, metadata


def parse_preserve_classes(value: str) -> tuple[str, ...]:
    classes = tuple(
        item.strip()
        for item in value.split(",")
        if item.strip()
    )
    if not classes:
        raise HydrologicDemError(
            "--preserve-classes cannot be empty."
        )
    unknown = sorted(
        set(classes) - set(CLASSIFICATION_PRIORITY)
    )
    if unknown:
        raise HydrologicDemError(
            f"Unknown preserve classes: {unknown}"
        )
    if DEFAULT_FILL_ELIGIBLE_CLASS in classes:
        raise HydrologicDemError(
            "The unclassified class cannot be in --preserve-classes."
        )
    return classes


def choose_mode(
    requested: str,
    classification_audit: Path,
    classification_components: Path,
    baseline_manifest: Path,
) -> str:
    if requested != "auto":
        return requested
    if baseline_manifest.is_file():
        return "selective"
    if (
        classification_audit.is_file()
        and classification_components.is_file()
    ):
        return "selective"
    return "global"


def baseline_file_paths(
    baseline_dir: Path,
    routing_resolution_m: float,
) -> dict[str, Path]:
    token = resolution_token(routing_resolution_m)
    return {
        "raw_dem": (
            baseline_dir
            / f"montreal_hydrology_dem_raw_classification_baseline_{token}m.tif"
        ),
        "conditioned_dem": (
            baseline_dir
            / f"montreal_hydrology_dem_conditioned_global_fill_baseline_{token}m.tif"
        ),
        "fill_depth": (
            baseline_dir
            / f"montreal_depression_fill_depth_global_fill_baseline_{token}m.tif"
        ),
        "classification_audit": (
            baseline_dir
            / "major_hydrologic_sink_classification_audit_baseline.json"
        ),
        "classification_components": (
            baseline_dir
            / "major_hydrologic_sink_components_baseline.csv"
        ),
        "stage4_audit": (
            baseline_dir
            / "hydrologic_dem_build_audit_global_fill_baseline.json"
        ),
        "tile_manifest": (
            baseline_dir
            / "hydrologic_dem_tile_manifest_global_fill_baseline.csv"
        ),
        "manifest": baseline_dir / BASELINE_MANIFEST_FILENAME,
    }


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )
    if temporary.exists():
        temporary.unlink()
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def expected_classification_raster(
    audit: Mapping[str, Any],
    key: str,
) -> tuple[Path, str]:
    record = nested(audit, "inputs", key)
    return Path(str(nested(record, "path"))), str(
        nested(record, "sha256")
    )


def verify_hash(
    path: Path,
    expected: str,
    label_name: str,
    skip: bool,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{label_name} does not exist: {path}"
        )
    observed = "" if skip else sha256_file(path)
    verified = skip or observed == expected
    if not verified:
        raise HydrologicDemError(
            f"{label_name} hash mismatch: expected={expected}, "
            f"observed={observed}"
        )
    return {
        "path": str(path),
        "expected_sha256": expected,
        "observed_sha256": observed,
        "verified": verified,
        "verification_skipped": skip,
    }


def establish_or_load_baseline(
    *,
    classification_audit_path: Path,
    classification_components_path: Path,
    current_outputs: Mapping[str, Path],
    baseline_dir: Path,
    routing_resolution_m: float,
    skip_hashes: bool,
) -> tuple[dict[str, Path], dict[str, Any]]:
    baseline = baseline_file_paths(
        baseline_dir,
        routing_resolution_m,
    )

    if baseline["manifest"].is_file():
        manifest = load_json(
            baseline["manifest"],
            "Selective-conditioning baseline manifest",
        )
        if manifest.get("status") != "PASS":
            raise HydrologicDemError(
                "Baseline manifest status is not PASS."
            )
        for key in (
            "raw_dem",
            "conditioned_dem",
            "fill_depth",
            "classification_audit",
            "classification_components",
        ):
            path = baseline[key]
            expected = str(
                nested(manifest, "files", key, "sha256")
            )
            verify_hash(
                path,
                expected,
                f"Baseline {key}",
                skip_hashes,
            )
        return baseline, {
            "action": "reused_existing_baseline",
            "manifest_path": str(baseline["manifest"]),
            "manifest_sha256": sha256_file(
                baseline["manifest"]
            ),
            "files": manifest["files"],
        }

    classification_audit = load_json(
        classification_audit_path,
        "Stage 04c classification audit",
    )
    if classification_audit.get("status") != "PASS":
        raise HydrologicDemError(
            "Stage 04c classification audit status is not PASS."
        )
    version = str(
        nested(classification_audit, "script", "version")
    )
    if parse_version(version) < DEFAULT_MINIMUM_CLASSIFICATION_VERSION:
        raise HydrologicDemError(
            "Selective conditioning requires Stage 04c version "
            f"{'.'.join(map(str, DEFAULT_MINIMUM_CLASSIFICATION_VERSION))} "
            f"or newer; found {version}."
        )

    expected_components_hash = str(
        nested(
            classification_audit,
            "outputs",
            "components_csv",
            "sha256",
        )
    )
    verify_hash(
        classification_components_path,
        expected_components_hash,
        "Stage 04c component table",
        skip_hashes,
    )

    raster_sources: dict[str, Path] = {}
    raster_hashes: dict[str, str] = {}
    for key in ("raw_dem", "conditioned_dem", "fill_depth"):
        source_path, expected_hash = (
            expected_classification_raster(
                classification_audit,
                key,
            )
        )
        # The current output path should normally equal the audit path.
        # Prefer the audited path, but accept the explicit current path only
        # when it is the same file contract.
        candidate = source_path
        if not candidate.is_file():
            candidate = current_outputs[key]
        verify_hash(
            candidate,
            expected_hash,
            f"Classification baseline {key}",
            skip_hashes,
        )
        raster_sources[key] = candidate
        raster_hashes[key] = expected_hash

    baseline_dir.mkdir(parents=True, exist_ok=True)
    for key in ("raw_dem", "conditioned_dem", "fill_depth"):
        atomic_copy(raster_sources[key], baseline[key])
    atomic_copy(
        classification_audit_path,
        baseline["classification_audit"],
    )
    atomic_copy(
        classification_components_path,
        baseline["classification_components"],
    )

    current_stage4_audit = current_outputs["audit"]
    if current_stage4_audit.is_file():
        atomic_copy(
            current_stage4_audit,
            baseline["stage4_audit"],
        )
    current_tile_manifest = current_outputs["tile_manifest"]
    if current_tile_manifest.is_file():
        atomic_copy(
            current_tile_manifest,
            baseline["tile_manifest"],
        )

    file_records: dict[str, Any] = {}
    for key in (
        "raw_dem",
        "conditioned_dem",
        "fill_depth",
        "classification_audit",
        "classification_components",
    ):
        path = baseline[key]
        file_records[key] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

    if baseline["stage4_audit"].is_file():
        file_records["stage4_audit"] = {
            "path": str(baseline["stage4_audit"]),
            "sha256": sha256_file(baseline["stage4_audit"]),
            "size_bytes": baseline["stage4_audit"].stat().st_size,
        }
    if baseline["tile_manifest"].is_file():
        file_records["tile_manifest"] = {
            "path": str(baseline["tile_manifest"]),
            "sha256": sha256_file(baseline["tile_manifest"]),
            "size_bytes": baseline["tile_manifest"].stat().st_size,
        }

    manifest = {
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Immutable global-fill and Stage 04c baseline used to derive "
            "classification-guided selective conditioning."
        ),
        "classification_script_version": version,
        "files": file_records,
        "expected_classification_raster_hashes": raster_hashes,
    }
    temporary = baseline["manifest"].with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            json_safe(manifest),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, baseline["manifest"])

    return baseline, {
        "action": "created_baseline_snapshot",
        "manifest_path": str(baseline["manifest"]),
        "manifest_sha256": sha256_file(baseline["manifest"]),
        "files": file_records,
    }


def validate_classification_contract(
    audit_path: Path,
    components_path: Path,
    preserve_classes: Sequence[str],
    skip_hashes: bool,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    audit = load_json(
        audit_path,
        "Baseline Stage 04c classification audit",
    )
    if audit.get("status") != "PASS":
        raise HydrologicDemError(
            "Baseline Stage 04c audit status is not PASS."
        )
    version = str(nested(audit, "script", "version"))
    if parse_version(version) < DEFAULT_MINIMUM_CLASSIFICATION_VERSION:
        raise HydrologicDemError(
            f"Stage 04c version {version} is too old."
        )
    if not bool(
        nested(
            audit,
            "readiness",
            "classification_execution_complete",
        )
    ):
        raise HydrologicDemError(
            "Stage 04c classification execution is incomplete."
        )

    expected_hash = str(
        nested(audit, "outputs", "components_csv", "sha256")
    )
    hash_record = verify_hash(
        components_path,
        expected_hash,
        "Baseline Stage 04c component table",
        skip_hashes,
    )

    components = pd.read_csv(components_path)
    required = {
        "component_id",
        "cell_count",
        "parent_basin_id",
        "parent_basin_deep_component_count",
        "parent_basin_area_m2",
        "parent_basin_fill_volume_m3",
        "estimated_spill_elevation_m",
        "primary_classification",
        "classification_match_mode",
        "classification_confidence",
        "manual_review_required",
    }
    missing = sorted(required - set(components.columns))
    if missing:
        raise HydrologicDemError(
            f"Stage 04c component table is missing columns: {missing}"
        )
    if components.empty:
        raise HydrologicDemError(
            "Stage 04c component table is empty."
        )

    components = components.copy()
    for column in (
        "component_id",
        "cell_count",
        "parent_basin_id",
    ):
        components[column] = pd.to_numeric(
            components[column],
            errors="raise",
        ).astype(np.int64)
    if components["component_id"].duplicated().any():
        raise HydrologicDemError(
            "Stage 04c component IDs are not unique."
        )
    if (components["component_id"] <= 0).any():
        raise HydrologicDemError(
            "Stage 04c component IDs must be positive."
        )
    if (components["parent_basin_id"] <= 0).any():
        raise HydrologicDemError(
            "Stage 04c parent basin IDs must be positive."
        )

    observed_classes = set(
        components["primary_classification"].astype(str)
    )
    unknown = sorted(
        observed_classes - set(CLASSIFICATION_PRIORITY)
    )
    if unknown:
        raise HydrologicDemError(
            f"Unknown Stage 04c classifications: {unknown}"
        )

    expected_summary = {
        str(key): int(value)
        for key, value in nested(
            audit,
            "summary",
            "classification_counts",
        ).items()
    }
    observed_summary = {
        str(key): int(value)
        for key, value in components[
            "primary_classification"
        ].value_counts().sort_index().items()
    }
    if expected_summary != observed_summary:
        raise HydrologicDemError(
            "Stage 04c audit classification counts do not match the "
            "component table."
        )

    preserve_set = set(preserve_classes)
    records: list[dict[str, Any]] = []
    for parent_basin_id, group in components.groupby(
        "parent_basin_id",
        sort=True,
    ):
        classes = sorted(
            set(group["primary_classification"].astype(str)),
            key=lambda value: CLASSIFICATION_PRIORITY[value],
        )
        dominant_class = classes[0]
        preserve = any(
            value in preserve_set for value in classes
        )
        if not preserve and set(classes) != {
            DEFAULT_FILL_ELIGIBLE_CLASS
        }:
            raise HydrologicDemError(
                f"Parent basin {parent_basin_id} has unsupported class "
                f"combination: {classes}"
            )

        unique_parent_counts = group[
            "parent_basin_deep_component_count"
        ].dropna().unique()
        if len(unique_parent_counts) != 1:
            raise HydrologicDemError(
                f"Parent basin {parent_basin_id} has inconsistent "
                "deep-component counts."
            )
        unique_areas = group[
            "parent_basin_area_m2"
        ].dropna().unique()
        unique_volumes = group[
            "parent_basin_fill_volume_m3"
        ].dropna().unique()
        unique_spills = group[
            "estimated_spill_elevation_m"
        ].dropna().unique()
        if len(unique_areas) != 1 or len(unique_volumes) != 1:
            raise HydrologicDemError(
                f"Parent basin {parent_basin_id} has inconsistent "
                "area/volume values."
            )

        records.append(
            {
                "parent_basin_id": int(parent_basin_id),
                "policy": (
                    "preserve_raw"
                    if preserve
                    else "fill_to_spill"
                ),
                "dominant_classification": dominant_class,
                "component_classifications": "|".join(classes),
                "deep_component_count": len(group),
                "component_ids": "|".join(
                    str(int(value))
                    for value in sorted(group["component_id"])
                ),
                "parent_basin_area_m2": float(unique_areas[0]),
                "parent_basin_fill_volume_m3": float(
                    unique_volumes[0]
                ),
                "estimated_spill_elevation_m": (
                    float(unique_spills[0])
                    if len(unique_spills) == 1
                    else None
                ),
                "manual_review_required": bool(
                    group["manual_review_required"]
                    .map(
                        lambda value: (
                            bool(value)
                            if isinstance(value, (bool, np.bool_))
                            else str(value).strip().casefold()
                            in {"true", "1", "yes"}
                        )
                    )
                    .any()
                ),
                "classification_match_modes": "|".join(
                    sorted(
                        set(
                            group[
                                "classification_match_mode"
                            ].astype(str)
                        )
                    )
                ),
                "classification_confidences": "|".join(
                    sorted(
                        set(
                            group[
                                "classification_confidence"
                            ].astype(str)
                        )
                    )
                ),
            }
        )

    policy = pd.DataFrame.from_records(records).sort_values(
        "parent_basin_id"
    ).reset_index(drop=True)
    policy_counts = {
        str(key): int(value)
        for key, value in policy[
            "dominant_classification"
        ].value_counts().sort_index().items()
    }
    preservation_counts = {
        str(key): int(value)
        for key, value in policy[
            "policy"
        ].value_counts().sort_index().items()
    }

    return audit, components, policy, {
        "classification_audit_path": str(audit_path),
        "classification_audit_sha256": sha256_file(audit_path),
        "classification_script_version": version,
        "components": hash_record,
        "component_count": len(components),
        "parent_basin_count": len(policy),
        "classification_counts": observed_summary,
        "dominant_parent_basin_classification_counts": policy_counts,
        "parent_basin_policy_counts": preservation_counts,
        "preserve_classes": list(preserve_classes),
    }


def recreate_and_verify_labels(
    fill: np.ndarray,
    valid: np.ndarray,
    components: pd.DataFrame,
    *,
    component_threshold_m: float,
    basin_fill_tolerance_m: float,
    connectivity: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if connectivity not in (4, 8):
        raise HydrologicDemError(
            "Only 4- or 8-cell connectivity is supported."
        )
    structure = (
        np.array(
            [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
            dtype=np.uint8,
        )
        if connectivity == 4
        else np.ones((3, 3), dtype=np.uint8)
    )

    deep_mask = valid & (fill > component_threshold_m)
    deep_labels, deep_count = label(
        deep_mask,
        structure=structure,
    )
    basin_mask = valid & (fill > basin_fill_tolerance_m)
    basin_labels, basin_count = label(
        basin_mask,
        structure=structure,
    )

    expected_component_ids = set(
        int(value) for value in components["component_id"]
    )
    observed_component_ids = set(
        int(value)
        for value in np.unique(deep_labels)
        if int(value) > 0
    )
    if expected_component_ids != observed_component_ids:
        raise HydrologicDemError(
            "Recreated deep-component IDs differ from Stage 04c."
        )

    counts = np.bincount(deep_labels.ravel())
    expected_counts = {
        int(row.component_id): int(row.cell_count)
        for row in components.itertuples(index=False)
    }
    mismatches = [
        component_id
        for component_id, expected in expected_counts.items()
        if component_id >= len(counts)
        or int(counts[component_id]) != expected
    ]
    if mismatches:
        raise HydrologicDemError(
            "Recreated deep-component cell counts differ from Stage 04c: "
            f"{mismatches[:10]}"
        )

    deep_values = deep_labels[deep_mask].astype(np.int64)
    basin_values = basin_labels[deep_mask].astype(np.int64)
    pairs = np.unique(
        np.column_stack((deep_values, basin_values)),
        axis=0,
    )
    pair_frame = pd.DataFrame(
        pairs,
        columns=["component_id", "parent_basin_id"],
    )
    if pair_frame["component_id"].duplicated().any():
        duplicates = pair_frame.loc[
            pair_frame["component_id"].duplicated(keep=False),
            "component_id",
        ].tolist()
        raise HydrologicDemError(
            "A deep component maps to multiple parent basins: "
            f"{duplicates[:10]}"
        )
    observed_mapping = {
        int(row.component_id): int(row.parent_basin_id)
        for row in pair_frame.itertuples(index=False)
    }
    expected_mapping = {
        int(row.component_id): int(row.parent_basin_id)
        for row in components.itertuples(index=False)
    }
    if observed_mapping != expected_mapping:
        differing = [
            component_id
            for component_id in expected_mapping
            if observed_mapping.get(component_id)
            != expected_mapping[component_id]
        ]
        raise HydrologicDemError(
            "Recreated parent-basin mapping differs from Stage 04c: "
            f"{differing[:10]}"
        )

    del deep_labels, deep_mask, deep_values, basin_values, pairs
    return basin_labels.astype(np.int32, copy=False), {
        "component_threshold_m": component_threshold_m,
        "basin_fill_tolerance_m": basin_fill_tolerance_m,
        "connectivity": connectivity,
        "deep_component_count": int(deep_count),
        "all_positive_fill_basin_count": int(basin_count),
        "component_ids_match": True,
        "component_cell_counts_match": True,
        "parent_basin_mapping_matches": True,
    }


def apply_selective_policy(
    raw: np.ndarray,
    global_conditioned: np.ndarray,
    global_fill: np.ndarray,
    valid: np.ndarray,
    basin_labels: np.ndarray,
    policy: pd.DataFrame,
    nodata: float,
    cell_area_m2: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    dict[str, Any],
]:
    maximum_label = int(basin_labels.max())
    lookup = np.zeros(maximum_label + 1, dtype=np.uint8)

    policy = policy.copy()
    preserved_ids: list[int] = []
    missing_ids: list[int] = []
    present_basin_ids = {
        int(value)
        for value in np.unique(basin_labels)
        if int(value) > 0
    }
    for row in policy.itertuples(index=False):
        basin_id = int(row.parent_basin_id)
        if (
            basin_id > maximum_label
            or basin_id not in present_basin_ids
        ):
            missing_ids.append(basin_id)
            continue
        if row.policy == "preserve_raw":
            code = POLICY_CODE_BY_CLASS.get(
                str(row.dominant_classification)
            )
            if code is None:
                raise HydrologicDemError(
                    "No preservation raster code for dominant class "
                    f"{row.dominant_classification!r}."
                )
            lookup[basin_id] = code
            preserved_ids.append(basin_id)
        elif row.policy != "fill_to_spill":
            raise HydrologicDemError(
                f"Unknown basin policy: {row.policy!r}"
            )

    if missing_ids:
        raise HydrologicDemError(
            "Classified parent basin IDs are absent from the baseline "
            f"fill raster: {missing_ids[:10]}"
        )

    policy_raster = lookup[basin_labels]
    policy_raster = policy_raster.astype(np.uint8, copy=False)
    policy_raster[~valid] = np.uint8(255)
    protected = valid & (policy_raster > 0) & (policy_raster < 255)

    selective_conditioned = global_conditioned.copy()
    selective_conditioned[protected] = raw[protected]
    selective_conditioned[~valid] = nodata

    selective_fill = np.full(
        raw.shape,
        nodata,
        dtype=np.float32,
    )
    differences = (
        selective_conditioned[valid].astype(np.float64)
        - raw[valid].astype(np.float64)
    )
    minimum_difference = float(differences.min())
    if minimum_difference < -FILL_DEPTH_TOLERANCE_M:
        raise HydrologicDemError(
            "Selective conditioning lowered the DEM."
        )
    differences = np.maximum(differences, 0.0)
    selective_fill[valid] = differences.astype(np.float32)

    protected_change = (
        selective_conditioned[protected].astype(np.float64)
        - raw[protected].astype(np.float64)
    )
    maximum_protected_change = (
        float(np.max(np.abs(protected_change)))
        if protected_change.size
        else 0.0
    )
    unprotected = valid & ~protected
    unprotected_difference = (
        selective_conditioned[unprotected].astype(np.float64)
        - global_conditioned[unprotected].astype(np.float64)
    )
    maximum_unprotected_difference = (
        float(np.max(np.abs(unprotected_difference)))
        if unprotected_difference.size
        else 0.0
    )

    global_fill_values = global_fill[valid].astype(
        np.float64,
        copy=False,
    )
    final_fill_values = selective_fill[valid].astype(
        np.float64,
        copy=False,
    )
    avoided_values = global_fill[protected].astype(
        np.float64,
        copy=False,
    )

    cell_counts = np.bincount(
        basin_labels.ravel(),
        minlength=maximum_label + 1,
    )
    global_volume_by_basin = np.bincount(
        basin_labels[valid].ravel(),
        weights=np.maximum(
            global_fill[valid].astype(np.float64),
            0.0,
        ),
        minlength=maximum_label + 1,
    ) * cell_area_m2
    policy["recreated_parent_basin_cell_count"] = policy[
        "parent_basin_id"
    ].map(
        lambda basin_id: int(cell_counts[int(basin_id)])
    )
    policy["recreated_parent_basin_area_m2"] = (
        policy["recreated_parent_basin_cell_count"]
        * cell_area_m2
    )
    policy["recreated_global_fill_volume_m3"] = policy[
        "parent_basin_id"
    ].map(
        lambda basin_id: float(
            global_volume_by_basin[int(basin_id)]
        )
    )
    policy["preserved_policy_code"] = policy.apply(
        lambda row: (
            POLICY_CODE_BY_CLASS[
                row["dominant_classification"]
            ]
            if row["policy"] == "preserve_raw"
            else 0
        ),
        axis=1,
    )
    policy["final_fill_volume_m3"] = policy.apply(
        lambda row: (
            0.0
            if row["policy"] == "preserve_raw"
            else row["recreated_global_fill_volume_m3"]
        ),
        axis=1,
    )

    final_modified = valid & (
        selective_fill > FILL_DEPTH_TOLERANCE_M
    )
    global_modified = valid & (
        global_fill > FILL_DEPTH_TOLERANCE_M
    )
    positive_final = selective_fill[final_modified].astype(
        np.float64,
        copy=False,
    )

    return (
        selective_conditioned,
        selective_fill,
        policy_raster,
        policy,
        {
            "method": (
                "global_fill_with_classified_parent_basins_restored_to_raw"
            ),
            "connectivity": 8,
            "flat_gradient_applied": False,
            "flat_resolution_deferred_to_stage": (
                "05_compute_surface_flow_routing.py"
            ),
            "valid_cell_count": int(valid.sum()),
            "global_modified_cell_count": int(global_modified.sum()),
            "final_modified_cell_count": int(final_modified.sum()),
            "global_modified_fraction_of_valid_cells": (
                float(global_modified.sum()) / float(valid.sum())
            ),
            "final_modified_fraction_of_valid_cells": (
                float(final_modified.sum()) / float(valid.sum())
            ),
            "protected_parent_basin_count": len(preserved_ids),
            "fill_eligible_classified_parent_basin_count": int(
                (policy["policy"] == "fill_to_spill").sum()
            ),
            "protected_cell_count": int(protected.sum()),
            "protected_area_m2": float(
                protected.sum() * cell_area_m2
            ),
            "minimum_conditioned_minus_raw_m": minimum_difference,
            "maximum_protected_conditioned_minus_raw_abs_m": (
                maximum_protected_change
            ),
            "maximum_unprotected_difference_from_global_fill_m": (
                maximum_unprotected_difference
            ),
            "global_maximum_fill_depth_m": float(
                global_fill_values.max()
            ),
            "final_maximum_fill_depth_m": float(
                final_fill_values.max()
            ),
            "global_total_fill_volume_m3": float(
                global_fill_values.sum() * cell_area_m2
            ),
            "final_total_fill_volume_m3": float(
                final_fill_values.sum() * cell_area_m2
            ),
            "avoided_fill_volume_in_preserved_basins_m3": float(
                avoided_values.sum() * cell_area_m2
            ),
            "avoided_fill_fraction": (
                float(avoided_values.sum())
                / float(global_fill_values.sum())
                if float(global_fill_values.sum()) > 0
                else 0.0
            ),
            "maximum_fill_depth_avoided_m": (
                float(avoided_values.max())
                if avoided_values.size
                else 0.0
            ),
            "mean_final_fill_depth_modified_cells_m": (
                float(positive_final.mean())
                if positive_final.size
                else 0.0
            ),
            "median_final_fill_depth_modified_cells_m": (
                float(np.median(positive_final))
                if positive_final.size
                else 0.0
            ),
            "p90_final_fill_depth_modified_cells_m": (
                float(np.quantile(positive_final, 0.90))
                if positive_final.size
                else 0.0
            ),
            "policy_code_meaning": POLICY_CODE_MEANING,
        },
    )


def atomic_write_raster(
    path: Path,
    array: np.ndarray,
    profile: Mapping[str, Any],
    tags: Mapping[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    write_profile = dict(profile)
    write_profile.update(
        driver="GTiff",
        count=1,
        BIGTIFF="IF_SAFER",
    )
    try:
        with rasterio.open(
            temporary,
            "w",
            **write_profile,
        ) as destination:
            destination.write(array, 1)
            destination.update_tags(
                **{
                    str(key): str(value)
                    for key, value in tags.items()
                }
            )
        os.replace(temporary, path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def write_conditioning_outputs(
    *,
    raw_path: Path,
    conditioned_path: Path,
    fill_depth_path: Path,
    preserved_mask_path: Path,
    conditioned: np.ndarray,
    fill_depth: np.ndarray,
    preserved_mask: np.ndarray,
    source_profile: Mapping[str, Any],
    nodata: float,
    mode: str,
) -> None:
    float_profile = dict(source_profile)
    float_profile.update(
        dtype="float32",
        nodata=nodata,
        compress="DEFLATE",
        predictor=3,
        tiled=True,
        BIGTIFF="IF_SAFER",
    )
    atomic_write_raster(
        conditioned_path,
        conditioned.astype(np.float32, copy=False),
        float_profile,
        {
            "stage": SCRIPT_NAME,
            "script_version": SCRIPT_VERSION,
            "product": "conditioned_routing_dem",
            "conditioning_mode": mode,
            "conditioning_policy": (
                "classification_guided_parent_basin_preservation"
                if mode == "selective"
                else "global_depression_fill"
            ),
            "flat_gradient_applied": "false",
            "flat_resolution": "deferred_to_stage_05",
            "raw_dem_path": raw_path,
        },
    )
    atomic_write_raster(
        fill_depth_path,
        fill_depth.astype(np.float32, copy=False),
        float_profile,
        {
            "stage": SCRIPT_NAME,
            "script_version": SCRIPT_VERSION,
            "product": "depression_fill_depth",
            "unit": "metre",
            "definition": "conditioned_dem_minus_raw_dem",
            "conditioning_mode": mode,
        },
    )

    mask_profile = dict(source_profile)
    mask_profile.update(
        dtype="uint8",
        nodata=255,
        compress="DEFLATE",
        predictor=2,
        tiled=True,
        BIGTIFF="IF_SAFER",
    )
    atomic_write_raster(
        preserved_mask_path,
        preserved_mask.astype(np.uint8, copy=False),
        mask_profile,
        {
            "stage": SCRIPT_NAME,
            "script_version": SCRIPT_VERSION,
            "product": "preserved_parent_basin_policy_mask",
            "code_0": POLICY_CODE_MEANING[0],
            "code_1": POLICY_CODE_MEANING[1],
            "code_2": POLICY_CODE_MEANING[2],
            "code_3": POLICY_CODE_MEANING[3],
            "nodata_255": POLICY_CODE_MEANING[255],
        },
    )


def raster_output_record(path: Path) -> dict[str, Any]:
    with rasterio.open(path) as source:
        valid_count = 0
        finite_min = math.inf
        finite_max = -math.inf
        for _, window in source.block_windows(1):
            values = source.read(1, window=window, masked=True)
            compressed = values.compressed()
            if compressed.size:
                compressed = compressed[
                    np.isfinite(compressed)
                ]
            if compressed.size:
                valid_count += int(compressed.size)
                finite_min = min(
                    finite_min,
                    float(compressed.min()),
                )
                finite_max = max(
                    finite_max,
                    float(compressed.max()),
                )
        return {
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "width": source.width,
            "height": source.height,
            "band_count": source.count,
            "dtype": source.dtypes[0],
            "nodata": source.nodata,
            "crs": source.crs.to_wkt() if source.crs else None,
            "transform": list(source.transform)[:6],
            "bounds": [
                source.bounds.left,
                source.bounds.bottom,
                source.bounds.right,
                source.bounds.top,
            ],
            "valid_cell_count": valid_count,
            "minimum_valid_value": (
                None if valid_count == 0 else finite_min
            ),
            "maximum_valid_value": (
                None if valid_count == 0 else finite_max
            ),
        }


def write_manifest(
    contracts: Sequence[RasterContract],
    contributions: Sequence[TileContribution] | None,
    path: Path,
    *,
    raw_strategy: str,
) -> pd.DataFrame:
    contribution_by_path = {
        item.path: item
        for item in (contributions or [])
    }
    records: list[dict[str, Any]] = []
    for contract in contracts:
        contribution = contribution_by_path.get(contract.path)
        records.append(
            {
                "path": str(contract.path),
                "filename": contract.path.name,
                "sha256": contract.sha256,
                "size_bytes": contract.size_bytes,
                "crs_wkt": contract.crs.to_wkt(),
                "width": contract.width,
                "height": contract.height,
                "dtype": contract.dtype,
                "nodata": contract.nodata,
                "bounds_left": contract.bounds[0],
                "bounds_bottom": contract.bounds[1],
                "bounds_right": contract.bounds[2],
                "bounds_top": contract.bounds[3],
                "resolution_x": contract.resolution_x,
                "resolution_y": contract.resolution_y,
                "valid_resampled_cell_count": (
                    contribution.valid_resampled_cell_count
                    if contribution is not None
                    else pd.NA
                ),
                "contributed_cell_count": (
                    contribution.contributed_cell_count
                    if contribution is not None
                    else pd.NA
                ),
                "overlap_cell_count": (
                    contribution.overlap_cell_count
                    if contribution is not None
                    else pd.NA
                ),
                "intersecting_output_block_count": (
                    contribution.intersecting_output_block_count
                    if contribution is not None
                    else pd.NA
                ),
                "raw_dem_strategy": raw_strategy,
            }
        )
    frame = pd.DataFrame.from_records(records)
    frame.to_csv(path, index=False)
    return frame



def verify_source_contract_against_baseline(
    contracts: Sequence[RasterContract],
    baseline_manifest_path: Path,
    *,
    skip_hashes: bool,
) -> dict[str, Any]:
    """Verify current MNT sources against either Stage 4 manifest schema.

    Stage 4 v1.0.0 used ``source_filename`` and ``source_sha256``. Stage 4
    v2.x writes ``filename`` and ``sha256``. Both represent the same source
    contract and are normalized here before comparison.
    """
    if not baseline_manifest_path.is_file():
        return {
            "available": False,
            "verified": False,
            "reason": "baseline_tile_manifest_not_available",
        }

    baseline = pd.read_csv(
        baseline_manifest_path,
        dtype=str,
        keep_default_na=False,
    )

    filename_column = next(
        (
            candidate
            for candidate in (
                "filename",
                "source_filename",
            )
            if candidate in baseline.columns
        ),
        None,
    )
    path_column = next(
        (
            candidate
            for candidate in (
                "path",
                "source_path",
            )
            if candidate in baseline.columns
        ),
        None,
    )
    sha256_column = next(
        (
            candidate
            for candidate in (
                "sha256",
                "source_sha256",
            )
            if candidate in baseline.columns
        ),
        None,
    )

    if filename_column is None and path_column is None:
        raise HydrologicDemError(
            "Baseline tile manifest has no supported filename/path column. "
            "Expected one of: filename, source_filename, path, source_path. "
            f"Observed columns: {list(baseline.columns)}"
        )

    if filename_column is not None:
        baseline_filenames = baseline[filename_column].map(
            lambda value: Path(str(value).strip()).name
        )
    else:
        assert path_column is not None
        baseline_filenames = baseline[path_column].map(
            lambda value: Path(str(value).strip()).name
        )

    if baseline_filenames.eq("").any():
        raise HydrologicDemError(
            "Baseline tile manifest contains an empty source filename."
        )
    if baseline_filenames.duplicated().any():
        duplicates = sorted(
            set(
                baseline_filenames[
                    baseline_filenames.duplicated(keep=False)
                ]
            )
        )
        raise HydrologicDemError(
            "Baseline tile manifest contains duplicate source filenames: "
            f"{duplicates}"
        )

    current_by_name = {
        contract.path.name: contract
        for contract in contracts
    }
    baseline_names = set(baseline_filenames)
    current_names = set(current_by_name)
    if baseline_names != current_names:
        raise HydrologicDemError(
            "Current MNT filenames differ from the global-fill baseline. "
            f"Missing={sorted(baseline_names - current_names)}, "
            f"unexpected={sorted(current_names - baseline_names)}"
        )

    hashes_available = False
    hash_mismatches: list[str] = []
    empty_hash_filenames: list[str] = []

    if sha256_column is not None:
        normalized_hashes = baseline[sha256_column].map(
            lambda value: str(value).strip().casefold()
        )
        nonempty_hashes = normalized_hashes.ne("")
        hashes_available = bool(nonempty_hashes.all())

        if not hashes_available:
            empty_hash_filenames = baseline_filenames.loc[
                ~nonempty_hashes
            ].tolist()

        if not skip_hashes and hashes_available:
            for filename, expected in zip(
                baseline_filenames,
                normalized_hashes,
                strict=True,
            ):
                observed = current_by_name[
                    filename
                ].sha256.casefold()
                if observed != expected:
                    hash_mismatches.append(filename)

    if hash_mismatches:
        raise HydrologicDemError(
            "Current MNT hashes differ from the global-fill baseline: "
            f"{hash_mismatches}"
        )

    return {
        "available": True,
        "verified": True,
        "path": str(baseline_manifest_path),
        "sha256": sha256_file(baseline_manifest_path),
        "tile_count": len(current_names),
        "manifest_schema": {
            "filename_column": filename_column,
            "path_column": path_column,
            "sha256_column": sha256_column,
        },
        "filenames_match": True,
        "hashes_available_in_baseline": hashes_available,
        "hashes_verified": bool(
            not skip_hashes and hashes_available
        ),
        "hash_verification_skipped_by_argument": bool(
            skip_hashes
        ),
        "empty_hash_filenames": empty_hash_filenames,
        "hash_mismatch_count": 0,
    }

def write_report(
    audit: Mapping[str, Any],
    policy: pd.DataFrame,
    path: Path,
) -> None:
    conditioning = audit["conditioning"]
    mode = audit["parameters"]["conditioning_mode_resolved"]
    policy_counts = (
        policy["policy"].value_counts().sort_index().to_dict()
        if not policy.empty
        else {}
    )
    class_counts = (
        policy["dominant_classification"]
        .value_counts()
        .sort_index()
        .to_dict()
        if not policy.empty
        else {}
    )

    report = f"""# Montréal hydrological DEM build

## Status

```text
build: {audit['status']}
conditioning mode: {mode}
Stage 5 authorized: false
```

## Conditioning policy

The raw routing DEM uses the same 540-tract, buffered, aligned grid contract as
the original Stage 4 implementation.

In selective mode, complete positive-fill parent basins are restored to the raw
DEM whenever any Stage 04c deep component in the basin is classified as:

```text
water_body
mapped_cuvette
major_enclosed_sink
```

Only basins whose classified deep components are entirely `unclassified`
remain fill-eligible. Shallow basins with no component above the Stage 04b
classification threshold remain eligible for normal filling.

Parent-basin policies:

```text
{json.dumps(policy_counts, sort_keys=True)}
```

Dominant basin classifications:

```text
{json.dumps(class_counts, sort_keys=True)}
```

## Fill comparison

```text
global fill volume: {conditioning.get('global_total_fill_volume_m3', conditioning.get('total_fill_volume_m3', 0.0)):.6f} m³
final fill volume: {conditioning.get('final_total_fill_volume_m3', conditioning.get('total_fill_volume_m3', 0.0)):.6f} m³
avoided fill volume: {conditioning.get('avoided_fill_volume_in_preserved_basins_m3', 0.0):.6f} m³
global maximum fill depth: {conditioning.get('global_maximum_fill_depth_m', conditioning.get('maximum_fill_depth_m', 0.0)):.6f} m
final maximum fill depth: {conditioning.get('final_maximum_fill_depth_m', conditioning.get('maximum_fill_depth_m', 0.0)):.6f} m
protected parent basins: {conditioning.get('protected_parent_basin_count', 0)}
```

## Outputs

- Raw DEM: `{audit['outputs']['raw_dem']['path']}`
- Conditioned DEM: `{audit['outputs']['conditioned_dem']['path']}`
- Fill depth: `{audit['outputs']['fill_depth']['path']}`
- Preserved-basin mask:
  `{audit['outputs']['preserved_basin_mask']['path']}`
- Parent-basin policy:
  `{audit['outputs']['basin_policy']['path']}`
- Tile manifest: `{audit['outputs']['tile_manifest']['path']}`
- Audit: `{audit['outputs']['audit_path']}`

## Required next step

Rerun Stage 04b against these revised Stage 4 outputs. Then rerun Stage 04c
using the same official cuvette and NHN water evidence. Do not proceed to
Stage 5 until the revised diagnostics explicitly authorize it.
"""
    path.write_text(report, encoding="utf-8")


def file_record(
    path: Path,
    *,
    row_count: int | None = None,
) -> dict[str, Any]:
    record = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else "",
    }
    if row_count is not None:
        record["row_count"] = row_count
    return record


def validate_arguments(args: argparse.Namespace) -> None:
    if (
        args.routing_resolution_m <= 0
        or not math.isfinite(args.routing_resolution_m)
    ):
        raise HydrologicDemError(
            "--routing-resolution-m must be finite and positive."
        )
    if args.block_size <= 0 or args.block_size % 16 != 0:
        raise HydrologicDemError(
            "--block-size must be a positive multiple of 16."
        )
    if not math.isfinite(args.output_nodata):
        raise HydrologicDemError(
            "--output-nodata must be finite."
        )
    if args.expected_zone_count < 0:
        raise HydrologicDemError(
            "--expected-zone-count must be nonnegative."
        )
    if args.expected_raster_count < 0:
        raise HydrologicDemError(
            "--expected-raster-count must be nonnegative."
        )
    if not (
        0.0 <= args.minimum_tract_grid_coverage <= 1.0
    ):
        raise HydrologicDemError(
            "--minimum-tract-grid-coverage must be between 0 and 1."
        )
    if args.max_conditioning_cells <= 0:
        raise HydrologicDemError(
            "--max-conditioning-cells must be positive."
        )


def main() -> int:
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    args = parse_arguments()
    validate_arguments(args)
    preserve_classes = parse_preserve_classes(
        args.preserve_classes
    )

    paths = output_paths(
        args.output_dir,
        args.routing_resolution_m,
    )
    baseline_paths = baseline_file_paths(
        args.baseline_dir,
        args.routing_resolution_m,
    )
    mode = choose_mode(
        args.conditioning_mode,
        args.classification_audit,
        args.classification_components,
        baseline_paths["manifest"],
    )

    print(f"Resolved conditioning mode: {mode}")
    if args.dry_run:
        print("Status: PLAN")
        print(f"Raw DEM: {paths['raw_dem']}")
        print(f"Conditioned DEM: {paths['conditioned_dem']}")
        print(f"Fill depth: {paths['fill_depth']}")
        print(f"Audit: {paths['audit']}")
        return 0

    validate_inputs_exist(
        [
            args.benchmark_table,
            args.tract_geometries,
            args.mnt_directory,
            args.acquisition_audit,
        ]
    )
    prepare_outputs(paths, args.overwrite, mode=mode)

    print("Validating benchmark and source-raster contracts...")
    _, tracts, benchmark_audit = load_benchmark_and_tracts(
        args.benchmark_table,
        args.tract_geometries,
        args.benchmark_id_column,
        args.geometry_id_column,
        args.expected_zone_count,
    )
    raster_paths, raster_source_audit = discover_mnt_rasters(
        args.mnt_directory,
        args.expected_raster_count,
        args.acquisition_audit,
    )
    contracts, raster_contract_audit = inspect_rasters(
        raster_paths,
        args.skip_source_hashes,
    )

    contributions: list[TileContribution] | None = None
    classification_input: dict[str, Any] | None = None
    classification_audit: dict[str, Any] | None = None
    label_recreation: dict[str, Any] | None = None
    baseline_audit: dict[str, Any] | None = None
    source_baseline_verification: dict[str, Any] | None = None

    if mode == "global":
        print("Building raw routing DEM from verified MNT tiles...")
        grid, tract_mask, domain_mask, grid_audit = (
            build_grid_and_masks(
                tracts,
                contracts,
                args.routing_resolution_m,
                args.buffer_m,
            )
        )
        if grid.width * grid.height > args.max_conditioning_cells:
            raise HydrologicDemError(
                f"Grid has {grid.width * grid.height:,} cells, exceeding "
                f"--max-conditioning-cells={args.max_conditioning_cells:,}."
            )
        contributions, mosaic_audit = build_raw_mosaic(
            contracts,
            grid,
            tract_mask,
            domain_mask,
            paths["raw_dem"],
            args.output_nodata,
            args.block_size,
        )
        if (
            mosaic_audit["tract_coverage_fraction"]
            < args.minimum_tract_grid_coverage
        ):
            raise HydrologicDemError(
                "Raw DEM tract coverage is below the configured threshold."
            )
        del tract_mask, domain_mask

        print("Applying global depression filling...")
        with rasterio.open(paths["raw_dem"]) as source:
            raw = source.read(1, out_dtype="float32")
            source_profile = source.profile.copy()
            nodata = float(source.nodata)
        valid = (raw != nodata) & np.isfinite(raw)
        if raw.size > args.max_conditioning_cells:
            raise HydrologicDemError(
                "Raw DEM exceeds the conditioning cell limit."
            )
        conditioned, fill_depth, fill_core = compute_global_fill(
            raw,
            valid,
            nodata,
        )
        preserved_mask = np.zeros(raw.shape, dtype=np.uint8)
        preserved_mask[~valid] = np.uint8(255)
        cell_area_m2 = abs(
            source_profile["transform"].a
            * source_profile["transform"].e
        )
        modified = valid & (
            fill_depth > FILL_DEPTH_TOLERANCE_M
        )
        positive = fill_depth[modified].astype(
            np.float64,
            copy=False,
        )
        conditioning_audit = {
            **fill_core,
            "conditioning_mode": "global",
            "flat_gradient_applied": False,
            "flat_resolution_deferred_to_stage": (
                "05_compute_surface_flow_routing.py"
            ),
            "valid_cell_count": int(valid.sum()),
            "modified_cell_count": int(modified.sum()),
            "modified_fraction_of_valid_cells": (
                float(modified.sum()) / float(valid.sum())
            ),
            "maximum_fill_depth_m": (
                float(positive.max()) if positive.size else 0.0
            ),
            "mean_fill_depth_modified_cells_m": (
                float(positive.mean()) if positive.size else 0.0
            ),
            "median_fill_depth_modified_cells_m": (
                float(np.median(positive))
                if positive.size
                else 0.0
            ),
            "p90_fill_depth_modified_cells_m": (
                float(np.quantile(positive, 0.90))
                if positive.size
                else 0.0
            ),
            "total_fill_volume_m3": float(
                np.maximum(
                    fill_depth[valid].astype(np.float64),
                    0.0,
                ).sum()
                * cell_area_m2
            ),
            "estimated_peak_memory_bytes": estimate_memory_bytes(
                raw.size,
                mode,
            ),
            "protected_parent_basin_count": 0,
        }
        policy = pd.DataFrame(
            columns=[
                "parent_basin_id",
                "policy",
                "dominant_classification",
            ]
        )
        write_conditioning_outputs(
            raw_path=paths["raw_dem"],
            conditioned_path=paths["conditioned_dem"],
            fill_depth_path=paths["fill_depth"],
            preserved_mask_path=paths["preserved_basin_mask"],
            conditioned=conditioned,
            fill_depth=fill_depth,
            preserved_mask=preserved_mask,
            source_profile=source_profile,
            nodata=nodata,
            mode=mode,
        )
        raw_strategy = "rebuilt_from_verified_mnt_tiles"
    else:
        print("Snapshotting or validating the accepted global-fill baseline...")
        baseline_paths, baseline_audit = (
            establish_or_load_baseline(
                classification_audit_path=(
                    args.classification_audit
                ),
                classification_components_path=(
                    args.classification_components
                ),
                current_outputs=paths,
                baseline_dir=args.baseline_dir,
                routing_resolution_m=args.routing_resolution_m,
                skip_hashes=args.skip_classification_hashes,
            )
        )

        source_baseline_verification = (
            verify_source_contract_against_baseline(
                contracts,
                baseline_paths["tile_manifest"],
                skip_hashes=args.skip_source_hashes,
            )
        )

        print("Validating the accepted Stage 04c classification contract...")
        (
            classification_audit,
            components,
            policy,
            classification_input,
        ) = validate_classification_contract(
            baseline_paths["classification_audit"],
            baseline_paths["classification_components"],
            preserve_classes,
            args.skip_classification_hashes,
        )

        # Validate that current benchmark and grid parameters remain identical
        # to the globally filled Stage 4 baseline when the old audit is
        # available.
        baseline_stage4: dict[str, Any] | None = None
        if baseline_paths["stage4_audit"].is_file():
            baseline_stage4 = load_json(
                baseline_paths["stage4_audit"],
                "Global-fill Stage 4 baseline audit",
            )
            expected_benchmark_hash = str(
                nested(
                    baseline_stage4,
                    "inputs",
                    "benchmark_and_geometries",
                    "benchmark_sha256",
                )
            )
            expected_geometry_hash = str(
                nested(
                    baseline_stage4,
                    "inputs",
                    "benchmark_and_geometries",
                    "geometry_sha256",
                )
            )
            if benchmark_audit["benchmark_sha256"] != expected_benchmark_hash:
                raise HydrologicDemError(
                    "Benchmark table differs from the classification baseline."
                )
            if benchmark_audit["geometry_sha256"] != expected_geometry_hash:
                raise HydrologicDemError(
                    "Tract geometries differ from the classification baseline."
                )
            baseline_resolution = float(
                nested(
                    baseline_stage4,
                    "parameters",
                    "routing_resolution_m",
                )
            )
            baseline_buffer = float(
                nested(
                    baseline_stage4,
                    "parameters",
                    "buffer_m",
                )
            )
            if not math.isclose(
                args.routing_resolution_m,
                baseline_resolution,
                abs_tol=FLOAT_TOLERANCE,
            ):
                raise HydrologicDemError(
                    "Selective mode must use the baseline routing resolution."
                )
            if not math.isclose(
                args.buffer_m,
                baseline_buffer,
                abs_tol=FLOAT_TOLERANCE,
            ):
                raise HydrologicDemError(
                    "Selective mode must use the baseline domain buffer."
                )
            grid_audit = dict(nested(baseline_stage4, "grid"))
            mosaic_audit = dict(nested(baseline_stage4, "mosaic"))
            mosaic_audit["raw_dem_strategy"] = (
                "reused_verified_classification_baseline"
            )
        else:
            grid_audit = {}
            mosaic_audit = {
                "raw_dem_strategy": (
                    "reused_verified_classification_baseline"
                )
            }

        print("Loading and verifying baseline rasters...")
        (
            raw,
            global_conditioned,
            global_fill,
            valid,
            baseline_raster_metadata,
        ) = load_raster_arrays(
            baseline_paths["raw_dem"],
            baseline_paths["conditioned_dem"],
            baseline_paths["fill_depth"],
        )
        if (
            baseline_raster_metadata["cell_count"]
            > args.max_conditioning_cells
        ):
            raise HydrologicDemError(
                "Baseline raster exceeds the conditioning cell limit."
            )

        component_threshold_m = float(
            nested(
                classification_audit,
                "parameters",
                "component_threshold_m",
            )
        )
        basin_fill_tolerance_m = float(
            nested(
                classification_audit,
                "parameters",
                "basin_fill_tolerance_m",
            )
        )
        connectivity = int(
            nested(
                classification_audit,
                "parameters",
                "connectivity",
            )
        )

        print("Recreating classified parent basins...")
        basin_labels, label_recreation = (
            recreate_and_verify_labels(
                global_fill,
                valid,
                components,
                component_threshold_m=component_threshold_m,
                basin_fill_tolerance_m=basin_fill_tolerance_m,
                connectivity=connectivity,
            )
        )

        print("Applying parent-basin preservation policy...")
        (
            conditioned,
            fill_depth,
            preserved_mask,
            policy,
            conditioning_audit,
        ) = apply_selective_policy(
            raw,
            global_conditioned,
            global_fill,
            valid,
            basin_labels,
            policy,
            float(baseline_raster_metadata["nodata"]),
            float(baseline_raster_metadata["cell_area_m2"]),
        )
        conditioning_audit["conditioning_mode"] = "selective"
        conditioning_audit["estimated_peak_memory_bytes"] = (
            estimate_memory_bytes(raw.size, mode)
        )
        del basin_labels

        # Keep the raw output byte-identical to the accepted classification
        # baseline. Copy it before writing the conditioned products.
        atomic_copy(
            baseline_paths["raw_dem"],
            paths["raw_dem"],
        )
        write_conditioning_outputs(
            raw_path=paths["raw_dem"],
            conditioned_path=paths["conditioned_dem"],
            fill_depth_path=paths["fill_depth"],
            preserved_mask_path=paths["preserved_basin_mask"],
            conditioned=conditioned,
            fill_depth=fill_depth,
            preserved_mask=preserved_mask,
            source_profile=baseline_raster_metadata["profile"],
            nodata=float(baseline_raster_metadata["nodata"]),
            mode=mode,
        )
        raw_strategy = "reused_verified_classification_baseline"

        # Populate grid metadata directly from the verified baseline if an old
        # Stage 4 audit was unavailable.
        if not grid_audit:
            transform = baseline_raster_metadata["transform"]
            width = baseline_raster_metadata["width"]
            height = baseline_raster_metadata["height"]
            bounds = rasterio.transform.array_bounds(
                height,
                width,
                transform,
            )
            grid_audit = {
                "crs_wkt": baseline_raster_metadata["crs_wkt"],
                "transform": list(transform)[:6],
                "bounds": list(bounds),
                "width": width,
                "height": height,
                "cell_count": width * height,
                "resolution_m": abs(float(transform.a)),
                "domain_cell_count": int(valid.sum()),
                "estimated_conditioning_peak_memory_bytes": (
                    estimate_memory_bytes(raw.size, mode)
                ),
                "all_touched": False,
            }

    print("Writing provenance tables...")
    manifest = write_manifest(
        contracts,
        contributions,
        paths["tile_manifest"],
        raw_strategy=raw_strategy,
    )
    policy.to_csv(paths["basin_policy"], index=False)

    raw_record = raster_output_record(paths["raw_dem"])
    conditioned_record = raster_output_record(
        paths["conditioned_dem"]
    )
    fill_record = raster_output_record(paths["fill_depth"])
    mask_record = raster_output_record(
        paths["preserved_basin_mask"]
    )

    validations = {
        "benchmark_zone_count_matches_expected": (
            args.expected_zone_count == 0
            or benchmark_audit["benchmark_row_count"]
            == args.expected_zone_count
        ),
        "source_raster_count_matches_expected": (
            args.expected_raster_count == 0
            or len(contracts) == args.expected_raster_count
        ),
        "source_grids_aligned": bool(
            raster_contract_audit["all_grids_aligned"]
        ),
        "output_grid_dimensions_consistent": (
            raw_record["width"]
            == conditioned_record["width"]
            == fill_record["width"]
            == mask_record["width"]
            and raw_record["height"]
            == conditioned_record["height"]
            == fill_record["height"]
            == mask_record["height"]
        ),
        "raw_and_conditioned_valid_counts_match": (
            raw_record["valid_cell_count"]
            == conditioned_record["valid_cell_count"]
        ),
        "raw_and_fill_depth_valid_counts_match": (
            raw_record["valid_cell_count"]
            == fill_record["valid_cell_count"]
        ),
        "conditioning_never_lowers_dem_beyond_tolerance": (
            conditioning_audit[
                "minimum_conditioned_minus_raw_m"
            ]
            >= -FILL_DEPTH_TOLERANCE_M
        ),
        "stage5_should_proceed": False,
    }
    if mode == "global":
        validations["tract_grid_coverage_meets_threshold"] = (
            mosaic_audit["tract_coverage_fraction"]
            >= args.minimum_tract_grid_coverage
        )
        validations["all_source_tiles_contributed"] = all(
            item.contributed_cell_count > 0
            for item in (contributions or [])
        )
    else:
        validations.update(
            {
                "classification_component_ids_recreated": bool(
                    label_recreation["component_ids_match"]
                ),
                "classification_component_counts_recreated": bool(
                    label_recreation[
                        "component_cell_counts_match"
                    ]
                ),
                "classification_parent_basin_mapping_recreated": bool(
                    label_recreation[
                        "parent_basin_mapping_matches"
                    ]
                ),
                "protected_basins_equal_raw_dem": (
                    conditioning_audit[
                        "maximum_protected_conditioned_minus_raw_abs_m"
                    ]
                    <= FILL_DEPTH_TOLERANCE_M
                ),
                "unprotected_cells_equal_global_fill": (
                    conditioning_audit[
                        "maximum_unprotected_difference_from_global_fill_m"
                    ]
                    <= FILL_DEPTH_TOLERANCE_M
                ),
                "selective_fill_volume_not_above_global_fill": (
                    conditioning_audit[
                        "final_total_fill_volume_m3"
                    ]
                    <= conditioning_audit[
                        "global_total_fill_volume_m3"
                    ]
                    + 1e-3
                ),
            }
        )

    failed = [
        key
        for key, value in validations.items()
        if key != "stage5_should_proceed" and not value
    ]
    if failed:
        raise HydrologicDemError(
            "Stage 4 output validation failed: "
            + ", ".join(failed)
        )

    finished_at = datetime.now(timezone.utc)
    audit: dict[str, Any] = {
        "status": "PASS",
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "python": sys.version,
            "platform": platform.platform(),
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": finished_at.isoformat(),
            "elapsed_seconds": (
                time.monotonic() - started_monotonic
            ),
        },
        "inputs": {
            "benchmark_and_geometries": benchmark_audit,
            "raster_sources": raster_source_audit,
            "classification_contract": classification_input,
            "selective_conditioning_baseline": baseline_audit,
            "source_contract_against_global_fill_baseline": (
                source_baseline_verification
            ),
        },
        "raster_contract": raster_contract_audit,
        "grid": {
            **grid_audit,
            "estimated_conditioning_peak_memory_bytes": (
                estimate_memory_bytes(
                    raw_record["width"] * raw_record["height"],
                    mode,
                )
            ),
        },
        "mosaic": mosaic_audit,
        "conditioning": conditioning_audit,
        "basin_policy": {
            "path": str(paths["basin_policy"]),
            "row_count": len(policy),
            "sha256": sha256_file(paths["basin_policy"]),
            "policy_counts": {
                str(key): int(value)
                for key, value in policy[
                    "policy"
                ].value_counts().sort_index().items()
            }
            if not policy.empty
            else {},
            "dominant_classification_counts": {
                str(key): int(value)
                for key, value in policy[
                    "dominant_classification"
                ].value_counts().sort_index().items()
            }
            if not policy.empty
            else {},
        },
        "parameters": {
            "conditioning_mode_requested": args.conditioning_mode,
            "conditioning_mode_resolved": mode,
            "routing_resolution_m": args.routing_resolution_m,
            "buffer_m": args.buffer_m,
            "block_size": args.block_size,
            "output_nodata": args.output_nodata,
            "expected_zone_count": args.expected_zone_count,
            "expected_raster_count": args.expected_raster_count,
            "minimum_tract_grid_coverage": (
                args.minimum_tract_grid_coverage
            ),
            "max_conditioning_cells": args.max_conditioning_cells,
            "source_hashes_recomputed": (
                not args.skip_source_hashes
            ),
            "classification_hashes_verified": (
                not args.skip_classification_hashes
            ),
            "preserve_classes": list(preserve_classes),
            "fill_eligible_class": DEFAULT_FILL_ELIGIBLE_CLASS,
            "mosaic_rule": (
                "first_valid_value_in_sorted_filename_order"
            ),
            "resampling": "average",
            "rasterization_all_touched": False,
        },
        "interpretation": {
            "represents": (
                "terrain-based surface-routing preparation with explicit "
                "preservation of accepted real sink basins"
            ),
            "does_not_represent": [
                "underground sewer topology",
                "sewer catchments",
                "pumping operations",
                "observed flooding",
                "hydraulic simulation",
            ],
            "classification_labels_are_evidence_based": True,
        },
        "validation": validations,
        "readiness": {
            "stage4_execution_complete": True,
            "stage4_outputs_modified": True,
            "stage5_should_proceed": False,
            "required_next_steps": [
                "rerun_04b_diagnose_hydrologic_dem_conditioning",
                "rerun_04c_classify_major_hydrologic_sinks",
                "review_revised_diagnostics_before_stage5",
            ],
        },
        "next_step": (
            "Rerun Stage 04b and then Stage 04c against the revised "
            "conditioned DEM. Stage 5 remains blocked."
        ),
        "outputs": {
            "raw_dem": raw_record,
            "conditioned_dem": conditioned_record,
            "fill_depth": fill_record,
            "preserved_basin_mask": mask_record,
            "tile_manifest": file_record(
                paths["tile_manifest"],
                row_count=len(manifest),
            ),
            "basin_policy": file_record(
                paths["basin_policy"],
                row_count=len(policy),
            ),
            "audit_path": str(paths["audit"]),
            "report_path": str(paths["report"]),
        },
    }

    paths["audit"].write_text(
        json.dumps(
            json_safe(audit),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_report(audit, policy, paths["report"])

    print()
    print("===== HYDROLOGICAL DEM BUILD =====")
    print("status: PASS")
    print(f"conditioning mode: {mode}")
    print(
        "global fill volume: "
        f"{conditioning_audit.get('global_total_fill_volume_m3', conditioning_audit.get('total_fill_volume_m3', 0.0)):,.3f} m³"
    )
    print(
        "final fill volume: "
        f"{conditioning_audit.get('final_total_fill_volume_m3', conditioning_audit.get('total_fill_volume_m3', 0.0)):,.3f} m³"
    )
    print(
        "final maximum fill depth: "
        f"{conditioning_audit.get('final_maximum_fill_depth_m', conditioning_audit.get('maximum_fill_depth_m', 0.0)):,.3f} m"
    )
    print(
        "protected parent basins: "
        f"{conditioning_audit.get('protected_parent_basin_count', 0):,}"
    )
    print("stage5_should_proceed: false")
    print(f"raw DEM: {paths['raw_dem']}")
    print(f"conditioned DEM: {paths['conditioned_dem']}")
    print(f"fill depth: {paths['fill_depth']}")
    print(f"preserved mask: {paths['preserved_basin_mask']}")
    print(f"basin policy: {paths['basin_policy']}")
    print(f"audit: {paths['audit']}")
    print(f"report: {paths['report']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        HydrologicDemError,
        FileNotFoundError,
        FileExistsError,
        OSError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
