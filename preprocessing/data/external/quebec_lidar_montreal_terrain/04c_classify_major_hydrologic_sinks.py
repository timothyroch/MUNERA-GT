#!/usr/bin/env python3
"""Classify major enclosed sinks detected in the Montréal hydrological DEM.

This stage consumes the outputs of:

    04_build_hydrologic_dem.py
    04b_diagnose_hydrologic_dem_conditioning.py

It recreates the exact deep-fill components diagnosed by Stage 04b, builds
their full raster-derived geometries, links each deep component to its complete
parent filled basin, estimates a spill elevation, and intersects the resulting
geometries with:

1. the completed Montréal runoff-retention cuvette layer; and
2. an optional official water-polygon layer.

The stage is deliberately conservative. Polygon overlap is recorded as
evidence. Geometry-only classifications remain review categories. No existing
DEM is modified, no component is automatically removed, and the script never
authorizes Stage 5 flow routing.

Primary classifications
-----------------------
water_body
    The component or its parent basin has a meaningful overlap with a supplied
    water-polygon layer.

mapped_cuvette
    The component or its parent basin has a meaningful overlap with the
    completed official cuvette layer.

major_enclosed_sink
    No qualifying polygon match was found, but the component exceeds at least
    one configured area, maximum-depth, or volume threshold.

unclassified
    The component does not satisfy the preceding rules.

Classification priority is:

    water_body > mapped_cuvette > major_enclosed_sink > unclassified

Every classification is accompanied by overlap fractions, source feature
counts, confidence, review status, and a recommended *review action*. These are
not hydraulic truth labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import rasterio
    from affine import Affine
    from rasterio.features import shapes
    from rasterio.windows import Window, bounds as window_bounds
    from rasterio.windows import transform as window_transform
    from scipy import ndimage
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install geopandas, numpy, pandas, rasterio, "
        "scipy, shapely, and pyarrow before running this script."
    ) from error

try:
    from shapely import make_valid as shapely_make_valid
except ImportError:  # Shapely < 2 fallback
    shapely_make_valid = None


SCRIPT_NAME = "04c_classify_major_hydrologic_sinks.py"
SCRIPT_VERSION = "1.1.1"

DATASET_ROOT = Path("data/external/quebec_lidar_montreal_terrain")
DEFAULT_HYDROLOGY_DIR = DATASET_ROOT / "outputs" / "lidar_hydrology"
DEFAULT_DIAGNOSTIC_AUDIT = (
    DEFAULT_HYDROLOGY_DIR
    / "conditioning_diagnostics"
    / "hydrologic_dem_conditioning_diagnostic.json"
)
DEFAULT_CUVETTE_POLYGONS = Path(
    "data/external/montreal_cuvettes_retention_eau_ruissellement/"
    "output/physical_cuvettes_2021.parquet"
)
DEFAULT_OUTPUT_DIR = DEFAULT_HYDROLOGY_DIR / "sink_classification"

DEFAULT_BASIN_FILL_TOLERANCE_M = 1e-4
DEFAULT_MIN_SOURCE_OVERLAP_AREA_M2 = 2_500.0
DEFAULT_COMPACT_SOURCE_OVERLAP_AREA_M2 = 100.0
DEFAULT_COMPACT_SOURCE_OVERLAP_FRACTION = 0.50
DEFAULT_WATER_OVERLAP_FRACTION = 0.25
DEFAULT_CUVETTE_OVERLAP_FRACTION = 0.10

DEFAULT_MAJOR_AREA_M2 = 100_000.0
DEFAULT_MAJOR_MAX_FILL_DEPTH_M = 20.0
DEFAULT_MAJOR_FILL_VOLUME_M3 = 1_000_000.0

DEFAULT_HIGH_CONFIDENCE_OVERLAP_FRACTION = 0.50
DEFAULT_SPILL_TOLERANCE_M = 1e-4
DEFAULT_TOP_N_REPORT = 25
DEFAULT_MAX_ANALYSIS_CELLS = 100_000_000

COMPONENTS_PARQUET = "major_hydrologic_sink_components.parquet"
COMPONENTS_GEOJSON = "major_hydrologic_sink_components_wgs84.geojson"
COMPONENTS_CSV = "major_hydrologic_sink_components.csv"
BASINS_PARQUET = "major_hydrologic_sink_parent_basins.parquet"
BASINS_GEOJSON = "major_hydrologic_sink_parent_basins_wgs84.geojson"
INTERSECTIONS_CSV = "major_hydrologic_sink_source_intersections.csv"
AUDIT_JSON = "major_hydrologic_sink_classification_audit.json"
REPORT_MD = "major_hydrologic_sink_classification_report.md"


class SinkClassificationError(RuntimeError):
    """Raised when the sink-classification contract cannot be satisfied."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classify deep hydrological DEM fill components using exact raster "
            "geometry, parent basins, official cuvettes, and optional water "
            "polygons."
        )
    )
    parser.add_argument(
        "--diagnostic-audit",
        type=Path,
        default=DEFAULT_DIAGNOSTIC_AUDIT,
        help=f"Stage 04b diagnostic JSON. Default: {DEFAULT_DIAGNOSTIC_AUDIT}",
    )
    parser.add_argument(
        "--components-csv",
        type=Path,
        default=None,
        help=(
            "Stage 04b component CSV. By default, read the path from the "
            "diagnostic audit."
        ),
    )
    parser.add_argument(
        "--raw-dem",
        type=Path,
        default=None,
        help="Raw Stage 4 DEM. By default, read it from the diagnostic audit.",
    )
    parser.add_argument(
        "--conditioned-dem",
        type=Path,
        default=None,
        help=(
            "Conditioned Stage 4 DEM. By default, read it from the diagnostic "
            "audit."
        ),
    )
    parser.add_argument(
        "--fill-depth",
        type=Path,
        default=None,
        help=(
            "Stage 4 fill-depth raster. By default, read it from the "
            "diagnostic audit."
        ),
    )
    parser.add_argument(
        "--cuvette-polygons",
        type=Path,
        default=DEFAULT_CUVETTE_POLYGONS,
        help=(
            "Completed physical-cuvette polygon layer. Default: "
            f"{DEFAULT_CUVETTE_POLYGONS}"
        ),
    )
    parser.add_argument(
        "--cuvette-layer",
        default=None,
        help="Optional layer name for a multi-layer cuvette source.",
    )
    parser.add_argument(
        "--skip-cuvette-overlap",
        action="store_true",
        help=(
            "Run without the cuvette layer. This is recorded as missing "
            "classification evidence."
        ),
    )
    parser.add_argument(
        "--water-polygons",
        type=Path,
        default=None,
        help=(
            "Optional official water-polygon layer. Supported formats include "
            "GeoParquet, GeoJSON, Shapefile, and GeoPackage."
        ),
    )
    parser.add_argument(
        "--water-layer",
        default=None,
        help="Optional layer name for a multi-layer water source.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--basin-fill-tolerance-m",
        type=float,
        default=DEFAULT_BASIN_FILL_TOLERANCE_M,
        help=(
            "Positive fill-depth tolerance defining complete parent basins. "
            f"Default: {DEFAULT_BASIN_FILL_TOLERANCE_M}"
        ),
    )
    parser.add_argument(
        "--minimum-source-overlap-area-m2",
        type=float,
        default=DEFAULT_MIN_SOURCE_OVERLAP_AREA_M2,
        help=(
            "Minimum intersection area required before a water or cuvette "
            f"match can classify a component. Default: "
            f"{DEFAULT_MIN_SOURCE_OVERLAP_AREA_M2}"
        ),
    )
    parser.add_argument(
        "--compact-source-overlap-area-m2",
        type=float,
        default=DEFAULT_COMPACT_SOURCE_OVERLAP_AREA_M2,
        help=(
            "Minimum intersection area for the compact-feature exception. "
            "This exception also requires the strong compact overlap "
            f"fraction. Default: {DEFAULT_COMPACT_SOURCE_OVERLAP_AREA_M2}"
        ),
    )
    parser.add_argument(
        "--compact-source-overlap-fraction",
        type=float,
        default=DEFAULT_COMPACT_SOURCE_OVERLAP_FRACTION,
        help=(
            "Minimum deep-component or parent-basin overlap fraction for the "
            "compact-feature exception. Default: "
            f"{DEFAULT_COMPACT_SOURCE_OVERLAP_FRACTION}"
        ),
    )
    parser.add_argument(
        "--water-overlap-fraction",
        type=float,
        default=DEFAULT_WATER_OVERLAP_FRACTION,
        help=(
            "Minimum deep-component or parent-basin overlap fraction for a "
            f"water-body classification. Default: "
            f"{DEFAULT_WATER_OVERLAP_FRACTION}"
        ),
    )
    parser.add_argument(
        "--cuvette-overlap-fraction",
        type=float,
        default=DEFAULT_CUVETTE_OVERLAP_FRACTION,
        help=(
            "Minimum deep-component or parent-basin overlap fraction for a "
            f"mapped-cuvette classification. Default: "
            f"{DEFAULT_CUVETTE_OVERLAP_FRACTION}"
        ),
    )
    parser.add_argument(
        "--major-area-m2",
        type=float,
        default=DEFAULT_MAJOR_AREA_M2,
        help=(
            "Deep-component area threshold for a geometry-only major sink. "
            f"Default: {DEFAULT_MAJOR_AREA_M2}"
        ),
    )
    parser.add_argument(
        "--major-max-fill-depth-m",
        type=float,
        default=DEFAULT_MAJOR_MAX_FILL_DEPTH_M,
        help=(
            "Maximum fill-depth threshold for a geometry-only major sink. "
            f"Default: {DEFAULT_MAJOR_MAX_FILL_DEPTH_M}"
        ),
    )
    parser.add_argument(
        "--major-fill-volume-m3",
        type=float,
        default=DEFAULT_MAJOR_FILL_VOLUME_M3,
        help=(
            "Deep-component fill-volume threshold for a geometry-only major "
            f"sink. Default: {DEFAULT_MAJOR_FILL_VOLUME_M3}"
        ),
    )
    parser.add_argument(
        "--high-confidence-overlap-fraction",
        type=float,
        default=DEFAULT_HIGH_CONFIDENCE_OVERLAP_FRACTION,
        help=(
            "Overlap fraction at which a polygon-supported classification is "
            f"marked high confidence. Default: "
            f"{DEFAULT_HIGH_CONFIDENCE_OVERLAP_FRACTION}"
        ),
    )
    parser.add_argument(
        "--spill-tolerance-m",
        type=float,
        default=DEFAULT_SPILL_TOLERANCE_M,
        help=(
            "Tolerance around the minimum exterior-ring elevation used to "
            f"count estimated spill cells. Default: {DEFAULT_SPILL_TOLERANCE_M}"
        ),
    )
    parser.add_argument(
        "--top-n-report",
        type=int,
        default=DEFAULT_TOP_N_REPORT,
        help=(
            "Number of largest components shown in the Markdown report. "
            f"Default: {DEFAULT_TOP_N_REPORT}"
        ),
    )
    parser.add_argument(
        "--max-analysis-cells",
        type=int,
        default=DEFAULT_MAX_ANALYSIS_CELLS,
        help=(
            "Safety limit before full raster arrays are allocated. Default: "
            f"{DEFAULT_MAX_ANALYSIS_CELLS:,}"
        ),
    )
    parser.add_argument(
        "--skip-input-hash-verification",
        action="store_true",
        help="Skip recomputing Stage 04b raster and component-table hashes.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing Stage 04c outputs.",
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def ensure_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")


def load_json(path: Path) -> dict[str, Any]:
    ensure_file(path, "JSON input")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise SinkClassificationError(f"Expected a JSON object: {path}")
    return value


def get_nested(mapping_value: Mapping[str, Any], *keys: str) -> Any:
    current: Any = mapping_value
    for key_value in keys:
        if not isinstance(current, Mapping) or key_value not in current:
            raise SinkClassificationError(
                "Missing diagnostic-audit key: " + ".".join(keys)
            )
        current = current[key_value]
    return current


def resolve_path(
    explicit: Path | None,
    diagnostic: Mapping[str, Any],
    *audit_keys: str,
) -> Path:
    if explicit is not None:
        return explicit
    return Path(str(get_nested(diagnostic, *audit_keys)))


def prepare_outputs(output_dir: Path, overwrite: bool) -> dict[str, Path]:
    outputs = {
        "components_parquet": output_dir / COMPONENTS_PARQUET,
        "components_geojson": output_dir / COMPONENTS_GEOJSON,
        "components_csv": output_dir / COMPONENTS_CSV,
        "basins_parquet": output_dir / BASINS_PARQUET,
        "basins_geojson": output_dir / BASINS_GEOJSON,
        "intersections_csv": output_dir / INTERSECTIONS_CSV,
        "audit": output_dir / AUDIT_JSON,
        "report": output_dir / REPORT_MD,
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Stage 04c outputs already exist. Re-run with --overwrite to "
            "replace them:\n- " + "\n- ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return outputs


def validate_fraction(value: float, argument_name: str) -> None:
    if not 0 <= value <= 1:
        raise SinkClassificationError(
            f"{argument_name} must be between 0 and 1."
        )


def valid_mask(array: np.ndarray, nodata: float | None) -> np.ndarray:
    mask = np.isfinite(array)
    if nodata is not None:
        if math.isnan(float(nodata)):
            mask &= ~np.isnan(array)
        else:
            mask &= array != nodata
    return mask


def connectivity_structure(connectivity: int) -> np.ndarray:
    if connectivity == 4:
        return ndimage.generate_binary_structure(2, 1)
    if connectivity == 8:
        return ndimage.generate_binary_structure(2, 2)
    raise SinkClassificationError(
        f"Unsupported diagnostic connectivity: {connectivity}"
    )


def validate_raster_grid(paths: Sequence[Path]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with rasterio.open(path) as source:
            if source.count != 1:
                raise SinkClassificationError(
                    f"Expected one raster band: {path}"
                )
            records.append(
                {
                    "path": str(path),
                    "width": source.width,
                    "height": source.height,
                    "crs_wkt": source.crs.to_wkt() if source.crs else "",
                    "transform": tuple(source.transform)[:6],
                    "bounds": tuple(source.bounds),
                    "resolution": tuple(source.res),
                    "nodata": source.nodata,
                    "dtype": source.dtypes[0],
                }
            )

    reference = records[0]
    for record in records[1:]:
        if record["width"] != reference["width"] or record["height"] != reference["height"]:
            raise SinkClassificationError("Raster dimensions differ.")
        if record["crs_wkt"] != reference["crs_wkt"]:
            raise SinkClassificationError("Raster CRSs differ.")
        if not np.allclose(
            np.asarray(record["transform"], dtype=float),
            np.asarray(reference["transform"], dtype=float),
            rtol=0.0,
            atol=1e-9,
        ):
            raise SinkClassificationError("Raster transforms differ.")
        if not np.allclose(
            np.asarray(record["bounds"], dtype=float),
            np.asarray(reference["bounds"], dtype=float),
            rtol=0.0,
            atol=1e-6,
        ):
            raise SinkClassificationError("Raster bounds differ.")

    return {
        "width": reference["width"],
        "height": reference["height"],
        "cell_count": int(reference["width"] * reference["height"]),
        "crs_wkt": reference["crs_wkt"],
        "transform": reference["transform"],
        "bounds": reference["bounds"],
        "resolution": reference["resolution"],
        "rasters": records,
    }


def verify_diagnostic_hashes(
    diagnostic: Mapping[str, Any],
    paths: Mapping[str, Path],
    components_path: Path,
    skip: bool,
) -> dict[str, Any]:
    expected = {
        "raw_dem": str(
            get_nested(diagnostic, "inputs", "raw_dem", "sha256")
        ),
        "conditioned_dem": str(
            get_nested(diagnostic, "inputs", "conditioned_dem", "sha256")
        ),
        "fill_depth": str(
            get_nested(diagnostic, "inputs", "fill_depth", "sha256")
        ),
        "components_csv": str(
            get_nested(diagnostic, "outputs", "components_csv_sha256")
        ),
    }

    records: dict[str, Any] = {}
    all_paths = {**paths, "components_csv": components_path}
    for key_value, path in all_paths.items():
        observed = None if skip else sha256_file(path)
        matches = None if skip else observed == expected[key_value]
        if matches is False:
            raise SinkClassificationError(
                f"Hash mismatch for {key_value}: expected "
                f"{expected[key_value]}, observed {observed}"
            )
        records[key_value] = {
            "path": str(path),
            "expected_sha256": expected[key_value],
            "observed_sha256": observed,
            "verified": matches,
        }

    return {
        "skipped": skip,
        "all_verified": (
            None
            if skip
            else all(record["verified"] is True for record in records.values())
        ),
        "inputs": records,
    }


def load_rasters(
    raw_path: Path,
    conditioned_path: Path,
    fill_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    with rasterio.open(raw_path) as source:
        raw = source.read(1)
        raw_valid = valid_mask(raw, source.nodata)
        transform = source.transform
        crs_wkt = source.crs.to_wkt() if source.crs else ""
        cell_area_m2 = abs(float(transform.a * transform.e))

    with rasterio.open(conditioned_path) as source:
        conditioned = source.read(1)
        conditioned_valid = valid_mask(conditioned, source.nodata)

    with rasterio.open(fill_path) as source:
        fill = source.read(1)
        fill_valid = valid_mask(fill, source.nodata)

    if not np.array_equal(raw_valid, conditioned_valid):
        raise SinkClassificationError(
            "Raw and conditioned DEM validity masks differ."
        )
    if not np.array_equal(raw_valid, fill_valid):
        raise SinkClassificationError(
            "Raw DEM and fill-depth validity masks differ."
        )

    valid = raw_valid
    maximum_consistency_error = float(
        np.max(
            np.abs(
                (
                    conditioned[valid].astype(np.float64)
                    - raw[valid].astype(np.float64)
                )
                - fill[valid].astype(np.float64)
            )
        )
    )
    if maximum_consistency_error > 1e-4:
        raise SinkClassificationError(
            "conditioned - raw is inconsistent with fill depth; maximum "
            f"error={maximum_consistency_error:.8f} m."
        )

    metadata = {
        "transform": transform,
        "crs_wkt": crs_wkt,
        "cell_area_m2": cell_area_m2,
        "valid_cell_count": int(np.count_nonzero(valid)),
        "maximum_fill_consistency_error_m": maximum_consistency_error,
    }
    return raw, conditioned, fill, valid, metadata


def read_components_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "component_id",
        "cell_count",
        "area_m2",
        "fill_depth_mean_m",
        "fill_depth_max_m",
        "fill_volume_m3",
        "raw_elevation_min_m",
        "raw_elevation_max_m",
        "row_min",
        "row_max_exclusive",
        "column_min",
        "column_max_exclusive",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SinkClassificationError(
            f"Stage 04b component table is missing columns: {missing}"
        )
    frame["component_id"] = frame["component_id"].astype(int)
    if frame["component_id"].duplicated().any():
        raise SinkClassificationError(
            "Stage 04b component IDs are not unique."
        )
    return frame.sort_values("component_id").reset_index(drop=True)


def recreate_labels(
    fill: np.ndarray,
    valid: np.ndarray,
    *,
    component_threshold_m: float,
    basin_fill_tolerance_m: float,
    connectivity: int,
) -> tuple[np.ndarray, int, np.ndarray, int, np.ndarray]:
    structure = connectivity_structure(connectivity)

    deep_mask = valid & (fill > component_threshold_m)
    deep_labels, deep_count = ndimage.label(deep_mask, structure=structure)

    basin_mask = valid & (fill > basin_fill_tolerance_m)
    basin_labels, basin_count = ndimage.label(basin_mask, structure=structure)

    return deep_labels, int(deep_count), basin_labels, int(basin_count), structure


def verify_component_recreation(
    diagnostic_components: pd.DataFrame,
    deep_labels: np.ndarray,
    deep_count: int,
    cell_area_m2: float,
) -> dict[str, Any]:
    if deep_count != len(diagnostic_components):
        raise SinkClassificationError(
            "Recreated deep component count differs from Stage 04b: "
            f"{deep_count} versus {len(diagnostic_components)}."
        )

    counts = np.bincount(
        deep_labels.ravel(),
        minlength=deep_count + 1,
    )[1:]
    expected_by_id = diagnostic_components.set_index("component_id")

    mismatches: list[dict[str, Any]] = []
    for component_id in range(1, deep_count + 1):
        if component_id not in expected_by_id.index:
            mismatches.append(
                {
                    "component_id": component_id,
                    "reason": "missing_from_diagnostic_table",
                }
            )
            continue

        expected_count = int(expected_by_id.at[component_id, "cell_count"])
        observed_count = int(counts[component_id - 1])
        expected_area = float(expected_by_id.at[component_id, "area_m2"])
        observed_area = observed_count * cell_area_m2

        if observed_count != expected_count or not math.isclose(
            observed_area,
            expected_area,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            mismatches.append(
                {
                    "component_id": component_id,
                    "expected_cell_count": expected_count,
                    "observed_cell_count": observed_count,
                    "expected_area_m2": expected_area,
                    "observed_area_m2": observed_area,
                }
            )

    if mismatches:
        raise SinkClassificationError(
            "Recreated deep component IDs or cell counts differ from Stage "
            f"04b. First mismatch: {mismatches[0]}"
        )

    return {
        "component_count_matches": True,
        "component_ids_match": True,
        "component_cell_counts_match": True,
        "component_areas_match": True,
    }


def make_valid_geometry(geometry: Any) -> Any:
    if geometry is None or geometry.is_empty:
        return geometry
    if geometry.is_valid:
        return geometry
    if shapely_make_valid is not None:
        geometry = shapely_make_valid(geometry)
    else:
        geometry = geometry.buffer(0)
    return geometry


def polygonize_label(
    labels: np.ndarray,
    label_value: int,
    label_slice: tuple[slice, slice],
    transform: Affine,
    connectivity: int,
) -> Any:
    row_slice, column_slice = label_slice
    local_labels = labels[row_slice, column_slice]
    mask = local_labels == label_value
    if not mask.any():
        raise SinkClassificationError(
            f"No cells found while polygonizing label {label_value}."
        )

    local_transform = window_transform(
        Window(
            col_off=column_slice.start,
            row_off=row_slice.start,
            width=column_slice.stop - column_slice.start,
            height=row_slice.stop - row_slice.start,
        ),
        transform,
    )

    geometries = [
        shape(geometry_mapping)
        for geometry_mapping, raster_value in shapes(
            mask.astype(np.uint8),
            mask=mask,
            transform=local_transform,
            connectivity=connectivity,
        )
        if int(raster_value) == 1
    ]
    if not geometries:
        raise SinkClassificationError(
            f"Polygonization produced no geometry for label {label_value}."
        )

    geometry = make_valid_geometry(unary_union(geometries))
    if geometry is None or geometry.is_empty:
        raise SinkClassificationError(
            f"Polygonization produced an empty geometry for label {label_value}."
        )
    return geometry


def expanded_slice(
    label_slice: tuple[slice, slice],
    shape_value: tuple[int, int],
    padding: int = 1,
) -> tuple[slice, slice]:
    row_slice, column_slice = label_slice
    return (
        slice(
            max(0, row_slice.start - padding),
            min(shape_value[0], row_slice.stop + padding),
        ),
        slice(
            max(0, column_slice.start - padding),
            min(shape_value[1], column_slice.stop + padding),
        ),
    )


def build_parent_basin_records(
    *,
    deep_labels: np.ndarray,
    basin_labels: np.ndarray,
    diagnostic_components: pd.DataFrame,
    raw: np.ndarray,
    conditioned: np.ndarray,
    fill: np.ndarray,
    valid: np.ndarray,
    transform: Affine,
    cell_area_m2: float,
    structure: np.ndarray,
    connectivity: int,
    spill_tolerance_m: float,
) -> tuple[
    pd.DataFrame,
    dict[int, Any],
    dict[int, Any],
    dict[int, int],
]:
    deep_objects = ndimage.find_objects(deep_labels)
    basin_objects = ndimage.find_objects(basin_labels)

    deep_to_basin: dict[int, int] = {}
    deep_geometries: dict[int, Any] = {}
    basin_geometries: dict[int, Any] = {}

    for row in diagnostic_components.itertuples(index=False):
        component_id = int(row.component_id)
        component_slice = deep_objects[component_id - 1]
        if component_slice is None:
            raise SinkClassificationError(
                f"Missing recreated slice for component {component_id}."
            )

        deep_geometries[component_id] = polygonize_label(
            deep_labels,
            component_id,
            component_slice,
            transform,
            connectivity,
        )

        basin_values = basin_labels[component_slice][
            deep_labels[component_slice] == component_id
        ]
        basin_values = basin_values[basin_values > 0]
        if basin_values.size == 0:
            raise SinkClassificationError(
                f"Deep component {component_id} has no parent filled basin."
            )
        unique_ids, counts = np.unique(basin_values, return_counts=True)
        dominant_index = int(np.argmax(counts))
        basin_id = int(unique_ids[dominant_index])
        if int(counts[dominant_index]) != int(basin_values.size):
            raise SinkClassificationError(
                f"Deep component {component_id} spans multiple parent basins."
            )
        deep_to_basin[component_id] = basin_id

    deep_components_per_basin = Counter(deep_to_basin.values())
    basin_records: list[dict[str, Any]] = []

    for basin_id in sorted(deep_components_per_basin):
        basin_slice = basin_objects[basin_id - 1]
        if basin_slice is None:
            raise SinkClassificationError(
                f"Missing recreated slice for parent basin {basin_id}."
            )

        geometry = polygonize_label(
            basin_labels,
            basin_id,
            basin_slice,
            transform,
            connectivity,
        )
        basin_geometries[basin_id] = geometry

        local_slice = expanded_slice(basin_slice, basin_labels.shape, padding=1)
        local_basin = basin_labels[local_slice] == basin_id
        local_valid = valid[local_slice]
        local_raw = raw[local_slice]
        local_conditioned = conditioned[local_slice]
        local_fill = fill[local_slice]

        ring = (
            ndimage.binary_dilation(local_basin, structure=structure)
            & ~local_basin
            & local_valid
        )
        ring_values = local_conditioned[ring].astype(np.float64, copy=False)

        if ring_values.size:
            estimated_spill = float(ring_values.min())
            spill_cell_count = int(
                np.count_nonzero(
                    ring_values <= estimated_spill + spill_tolerance_m
                )
            )
            ring_min = estimated_spill
            ring_median = float(np.median(ring_values))
            ring_max = float(ring_values.max())
        else:
            estimated_spill = math.nan
            spill_cell_count = 0
            ring_min = math.nan
            ring_median = math.nan
            ring_max = math.nan

        basin_values_mask = local_basin
        basin_raw = local_raw[basin_values_mask].astype(np.float64, copy=False)
        basin_conditioned = local_conditioned[basin_values_mask].astype(
            np.float64,
            copy=False,
        )
        basin_fill = local_fill[basin_values_mask].astype(
            np.float64,
            copy=False,
        )

        row_slice, column_slice = basin_slice
        left, bottom, right, top = window_bounds(
            Window(
                col_off=column_slice.start,
                row_off=row_slice.start,
                width=column_slice.stop - column_slice.start,
                height=row_slice.stop - row_slice.start,
            ),
            transform,
        )

        cell_count = int(np.count_nonzero(basin_values_mask))
        basin_records.append(
            {
                "parent_basin_id": basin_id,
                "deep_component_count": int(
                    deep_components_per_basin[basin_id]
                ),
                "cell_count": cell_count,
                "area_m2": float(cell_count * cell_area_m2),
                "area_km2": float(
                    cell_count * cell_area_m2 / 1_000_000.0
                ),
                "raw_elevation_min_m": float(basin_raw.min()),
                "raw_elevation_max_m": float(basin_raw.max()),
                "raw_elevation_mean_m": float(basin_raw.mean()),
                "conditioned_elevation_min_m": float(
                    basin_conditioned.min()
                ),
                "conditioned_elevation_max_m": float(
                    basin_conditioned.max()
                ),
                "conditioned_elevation_mean_m": float(
                    basin_conditioned.mean()
                ),
                "fill_depth_mean_m": float(basin_fill.mean()),
                "fill_depth_max_m": float(basin_fill.max()),
                "fill_volume_m3": float(
                    basin_fill.sum() * cell_area_m2
                ),
                "estimated_spill_elevation_m": estimated_spill,
                "exterior_ring_cell_count": int(ring_values.size),
                "estimated_spill_cell_count": spill_cell_count,
                "exterior_ring_min_elevation_m": ring_min,
                "exterior_ring_median_elevation_m": ring_median,
                "exterior_ring_max_elevation_m": ring_max,
                "spill_estimate_available": bool(ring_values.size),
                "bbox_left": float(left),
                "bbox_bottom": float(bottom),
                "bbox_right": float(right),
                "bbox_top": float(top),
                "row_min": int(row_slice.start),
                "row_max_exclusive": int(row_slice.stop),
                "column_min": int(column_slice.start),
                "column_max_exclusive": int(column_slice.stop),
            }
        )

    return (
        pd.DataFrame.from_records(basin_records),
        deep_geometries,
        basin_geometries,
        deep_to_basin,
    )


def read_vector_layer(
    path: Path,
    *,
    layer: str | None,
    target_crs_wkt: str,
    source_name: str,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    ensure_file(path, f"{source_name} polygon layer")

    suffix = path.suffix.casefold()
    if suffix in {".parquet", ".geoparquet"}:
        frame = gpd.read_parquet(path)
    else:
        kwargs: dict[str, Any] = {}
        if layer:
            kwargs["layer"] = layer
        frame = gpd.read_file(path, **kwargs)

    if frame.empty:
        raise SinkClassificationError(
            f"{source_name} polygon layer is empty: {path}"
        )
    if frame.crs is None:
        raise SinkClassificationError(
            f"{source_name} polygon layer has no CRS: {path}"
        )

    original_count = len(frame)
    valid_geometry_mask = frame.geometry.notna() & ~frame.geometry.is_empty
    frame = frame.loc[valid_geometry_mask].copy()
    if frame.empty:
        raise SinkClassificationError(
            f"{source_name} polygon layer has no nonempty geometries."
        )

    frame.geometry = frame.geometry.map(make_valid_geometry)
    frame = frame.loc[
        frame.geometry.notna() & ~frame.geometry.is_empty
    ].copy()
    frame = frame.to_crs(target_crs_wkt)

    identifier_candidates = (
        "physical_cuvette_id",
        "cuvette_id",
        "source_polygon_id",
        "waterbody_id",
        "water_body_id",
        "id",
        "ID",
        "fid",
        "FID",
        "OBJECTID",
    )
    identifier_column = next(
        (
            column
            for column in identifier_candidates
            if column in frame.columns and column != frame.geometry.name
        ),
        None,
    )
    if identifier_column is None:
        frame["_source_feature_id"] = frame.index.map(str)
        identifier_column = "_source_feature_id"
    else:
        frame["_source_feature_id"] = (
            frame[identifier_column].astype(str)
        )

    geometry_column = frame.geometry.name
    frame = frame[
        ["_source_feature_id", geometry_column]
    ].copy()
    if geometry_column != "geometry":
        frame = frame.rename_geometry("geometry")
    frame = frame.reset_index(drop=True)

    return frame, {
        "provided": True,
        "source_name": source_name,
        "path": str(path),
        "sha256": sha256_file(path),
        "layer": layer,
        "original_feature_count": original_count,
        "usable_feature_count": len(frame),
        "identifier_column": identifier_column,
        "target_crs_wkt": target_crs_wkt,
    }


def empty_source_audit(
    source_name: str,
    *,
    reason: str,
) -> dict[str, Any]:
    return {
        "provided": False,
        "source_name": source_name,
        "reason": reason,
    }


def geometry_overlap_summary(
    *,
    component_id: int,
    parent_basin_id: int,
    deep_geometry: Any,
    basin_geometry: Any,
    source: gpd.GeoDataFrame | None,
    source_kind: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    empty_summary = {
        f"{source_kind}_feature_count": 0,
        f"{source_kind}_deep_overlap_area_m2": 0.0,
        f"{source_kind}_deep_overlap_fraction": 0.0,
        f"{source_kind}_basin_overlap_area_m2": 0.0,
        f"{source_kind}_basin_overlap_fraction": 0.0,
        f"{source_kind}_maximum_source_feature_overlap_area_m2": 0.0,
        f"{source_kind}_source_feature_ids": "",
    }
    if source is None or source.empty:
        return empty_summary, []

    candidate_indices = sorted(
        set(source.sindex.query(deep_geometry, predicate="intersects"))
        | set(source.sindex.query(basin_geometry, predicate="intersects"))
    )
    if not candidate_indices:
        return empty_summary, []

    candidate = source.iloc[candidate_indices].copy()
    detailed: list[dict[str, Any]] = []
    intersecting_geometries: list[Any] = []
    source_ids: list[str] = []
    maximum_feature_overlap = 0.0

    for _, source_row in candidate.iterrows():
        source_id = str(source_row["_source_feature_id"])
        source_geometry = source_row.geometry
        deep_area = float(
            deep_geometry.intersection(source_geometry).area
        )
        basin_area = float(
            basin_geometry.intersection(source_geometry).area
        )
        if deep_area <= 0 and basin_area <= 0:
            continue

        source_ids.append(source_id)
        intersecting_geometries.append(source_geometry)
        maximum_feature_overlap = max(
            maximum_feature_overlap,
            deep_area,
            basin_area,
        )
        detailed.append(
            {
                "component_id": component_id,
                "parent_basin_id": parent_basin_id,
                "source_kind": source_kind,
                "source_feature_id": source_id,
                "deep_component_intersection_area_m2": deep_area,
                "parent_basin_intersection_area_m2": basin_area,
                "source_feature_area_m2": float(source_geometry.area),
            }
        )

    if not intersecting_geometries:
        return empty_summary, []

    union_geometry = unary_union(intersecting_geometries)
    deep_overlap_area = float(deep_geometry.intersection(union_geometry).area)
    basin_overlap_area = float(
        basin_geometry.intersection(union_geometry).area
    )
    deep_area_total = float(deep_geometry.area)
    basin_area_total = float(basin_geometry.area)

    summary = {
        f"{source_kind}_feature_count": len(set(source_ids)),
        f"{source_kind}_deep_overlap_area_m2": deep_overlap_area,
        f"{source_kind}_deep_overlap_fraction": (
            deep_overlap_area / deep_area_total
            if deep_area_total > 0
            else 0.0
        ),
        f"{source_kind}_basin_overlap_area_m2": basin_overlap_area,
        f"{source_kind}_basin_overlap_fraction": (
            basin_overlap_area / basin_area_total
            if basin_area_total > 0
            else 0.0
        ),
        f"{source_kind}_maximum_source_feature_overlap_area_m2": (
            maximum_feature_overlap
        ),
        f"{source_kind}_source_feature_ids": "|".join(
            sorted(set(source_ids))
        ),
    }
    return summary, detailed


def polygon_match_mode(
    record: Mapping[str, Any],
    source_kind: str,
    *,
    standard_minimum_area_m2: float,
    standard_minimum_fraction: float,
    compact_minimum_area_m2: float,
    compact_minimum_fraction: float,
) -> str:
    """Return the evidence path that qualifies a polygon-supported match.

    The standard path preserves the original Stage 04c rule. The compact path
    prevents small, strongly covered components from failing solely because
    their complete geometry is smaller than the standard absolute-area floor.
    """

    deep_area = float(
        record[f"{source_kind}_deep_overlap_area_m2"]
    )
    basin_area = float(
        record[f"{source_kind}_basin_overlap_area_m2"]
    )
    deep_fraction = float(
        record[f"{source_kind}_deep_overlap_fraction"]
    )
    basin_fraction = float(
        record[f"{source_kind}_basin_overlap_fraction"]
    )

    maximum_area = max(deep_area, basin_area)
    maximum_fraction = max(deep_fraction, basin_fraction)

    if (
        maximum_area >= standard_minimum_area_m2
        and maximum_fraction >= standard_minimum_fraction
    ):
        return "standard"

    if (
        maximum_area >= compact_minimum_area_m2
        and maximum_fraction >= compact_minimum_fraction
    ):
        return "compact_strong"

    return "none"


def classify_component(
    record: Mapping[str, Any],
    *,
    water_evidence_available: bool,
    cuvette_evidence_available: bool,
    minimum_overlap_area_m2: float,
    compact_overlap_area_m2: float,
    compact_overlap_fraction: float,
    water_overlap_fraction: float,
    cuvette_overlap_fraction: float,
    major_area_m2: float,
    major_max_fill_depth_m: float,
    major_fill_volume_m3: float,
    high_confidence_overlap_fraction: float,
) -> dict[str, Any]:
    water_match_mode = (
        polygon_match_mode(
            record,
            "water",
            standard_minimum_area_m2=minimum_overlap_area_m2,
            standard_minimum_fraction=water_overlap_fraction,
            compact_minimum_area_m2=compact_overlap_area_m2,
            compact_minimum_fraction=compact_overlap_fraction,
        )
        if water_evidence_available
        else "unavailable"
    )
    cuvette_match_mode = (
        polygon_match_mode(
            record,
            "cuvette",
            standard_minimum_area_m2=minimum_overlap_area_m2,
            standard_minimum_fraction=cuvette_overlap_fraction,
            compact_minimum_area_m2=compact_overlap_area_m2,
            compact_minimum_fraction=compact_overlap_fraction,
        )
        if cuvette_evidence_available
        else "unavailable"
    )

    water_match = water_match_mode in {
        "standard",
        "compact_strong",
    }
    cuvette_match = cuvette_match_mode in {
        "standard",
        "compact_strong",
    }

    major_reasons: list[str] = []
    if float(record["area_m2"]) >= major_area_m2:
        major_reasons.append("deep_component_area")
    if (
        float(record["fill_depth_max_m"])
        >= major_max_fill_depth_m
    ):
        major_reasons.append("maximum_fill_depth")
    if float(record["fill_volume_m3"]) >= major_fill_volume_m3:
        major_reasons.append("deep_component_fill_volume")
    is_major_geometry = bool(major_reasons)

    evidence_tags: list[str] = []
    if water_match:
        evidence_tags.append(
            f"official_water_overlap:{water_match_mode}"
        )
    if cuvette_match:
        evidence_tags.append(
            f"official_cuvette_overlap:{cuvette_match_mode}"
        )
    if is_major_geometry:
        evidence_tags.extend(
            f"major:{reason}" for reason in major_reasons
        )

    if water_match:
        classification = "water_body"
        classification_match_mode = water_match_mode
        source_fraction = max(
            float(record["water_deep_overlap_fraction"]),
            float(record["water_basin_overlap_fraction"]),
        )
        confidence = (
            "high"
            if source_fraction >= high_confidence_overlap_fraction
            else "moderate"
        )
        recommended_action = (
            "preserve_or_breach_using_explicit_water_outlet_rule"
        )
    elif cuvette_match:
        classification = "mapped_cuvette"
        classification_match_mode = cuvette_match_mode
        source_fraction = max(
            float(record["cuvette_deep_overlap_fraction"]),
            float(record["cuvette_basin_overlap_fraction"]),
        )
        confidence = (
            "high"
            if source_fraction >= high_confidence_overlap_fraction
            else "moderate"
        )
        recommended_action = "preserve_as_storage_sink_candidate"
    elif is_major_geometry:
        classification = "major_enclosed_sink"
        classification_match_mode = "geometry_only"
        confidence = "review"
        recommended_action = "preserve_pending_manual_review"
    else:
        classification = "unclassified"
        classification_match_mode = "none"
        confidence = "low"
        recommended_action = "manual_review_before_fill"

    manual_review_required = not (
        classification in {"water_body", "mapped_cuvette"}
        and confidence == "high"
    )

    return {
        "primary_classification": classification,
        "classification_match_mode": classification_match_mode,
        "classification_confidence": confidence,
        "water_match": bool(water_match),
        "water_match_mode": water_match_mode,
        "cuvette_match": bool(cuvette_match),
        "cuvette_match_mode": cuvette_match_mode,
        "is_major_by_geometry": is_major_geometry,
        "major_geometry_reasons": "|".join(major_reasons),
        "classification_evidence": "|".join(evidence_tags),
        "manual_review_required": manual_review_required,
        "recommended_conditioning_action": recommended_action,
    }


def build_component_outputs(
    *,
    diagnostic_components: pd.DataFrame,
    basin_records: pd.DataFrame,
    deep_geometries: Mapping[int, Any],
    basin_geometries: Mapping[int, Any],
    deep_to_basin: Mapping[int, int],
    cuvettes: gpd.GeoDataFrame | None,
    water: gpd.GeoDataFrame | None,
    crs_wkt: str,
    parameters: Mapping[str, float],
) -> tuple[
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    pd.DataFrame,
]:
    basin_by_id = basin_records.set_index("parent_basin_id")
    component_records: list[dict[str, Any]] = []
    intersection_records: list[dict[str, Any]] = []

    for component in diagnostic_components.itertuples(index=False):
        component_id = int(component.component_id)
        parent_basin_id = int(deep_to_basin[component_id])
        deep_geometry = deep_geometries[component_id]
        basin_geometry = basin_geometries[parent_basin_id]
        basin = basin_by_id.loc[parent_basin_id]

        record = component._asdict()
        record.update(
            {
                "parent_basin_id": parent_basin_id,
                "parent_basin_deep_component_count": int(
                    basin["deep_component_count"]
                ),
                "parent_basin_area_m2": float(basin["area_m2"]),
                "parent_basin_area_km2": float(basin["area_km2"]),
                "parent_basin_fill_depth_max_m": float(
                    basin["fill_depth_max_m"]
                ),
                "parent_basin_fill_volume_m3": float(
                    basin["fill_volume_m3"]
                ),
                "estimated_spill_elevation_m": float(
                    basin["estimated_spill_elevation_m"]
                ),
                "spill_estimate_available": bool(
                    basin["spill_estimate_available"]
                ),
                "estimated_spill_cell_count": int(
                    basin["estimated_spill_cell_count"]
                ),
                "deep_geometry_area_m2": float(deep_geometry.area),
                "parent_basin_geometry_area_m2": float(
                    basin_geometry.area
                ),
            }
        )

        cuvette_summary, cuvette_details = geometry_overlap_summary(
            component_id=component_id,
            parent_basin_id=parent_basin_id,
            deep_geometry=deep_geometry,
            basin_geometry=basin_geometry,
            source=cuvettes,
            source_kind="cuvette",
        )
        water_summary, water_details = geometry_overlap_summary(
            component_id=component_id,
            parent_basin_id=parent_basin_id,
            deep_geometry=deep_geometry,
            basin_geometry=basin_geometry,
            source=water,
            source_kind="water",
        )
        record.update(cuvette_summary)
        record.update(water_summary)
        intersection_records.extend(cuvette_details)
        intersection_records.extend(water_details)

        record.update(
            classify_component(
                record,
                water_evidence_available=water is not None,
                cuvette_evidence_available=cuvettes is not None,
                minimum_overlap_area_m2=parameters[
                    "minimum_source_overlap_area_m2"
                ],
                compact_overlap_area_m2=parameters[
                    "compact_source_overlap_area_m2"
                ],
                compact_overlap_fraction=parameters[
                    "compact_source_overlap_fraction"
                ],
                water_overlap_fraction=parameters[
                    "water_overlap_fraction"
                ],
                cuvette_overlap_fraction=parameters[
                    "cuvette_overlap_fraction"
                ],
                major_area_m2=parameters["major_area_m2"],
                major_max_fill_depth_m=parameters[
                    "major_max_fill_depth_m"
                ],
                major_fill_volume_m3=parameters[
                    "major_fill_volume_m3"
                ],
                high_confidence_overlap_fraction=parameters[
                    "high_confidence_overlap_fraction"
                ],
            )
        )
        record["geometry"] = deep_geometry
        component_records.append(record)

    components_gdf = gpd.GeoDataFrame(
        component_records,
        geometry="geometry",
        crs=crs_wkt,
    )
    components_gdf = components_gdf.sort_values(
        ["rank_by_area", "component_id"],
        kind="stable",
    ).reset_index(drop=True)

    basin_gdf = gpd.GeoDataFrame(
        basin_records.copy(),
        geometry=[
            basin_geometries[int(basin_id)]
            for basin_id in basin_records["parent_basin_id"]
        ],
        crs=crs_wkt,
    )
    basin_gdf = basin_gdf.sort_values(
        "parent_basin_id",
        kind="stable",
    ).reset_index(drop=True)

    intersections = pd.DataFrame.from_records(
        intersection_records,
        columns=[
            "component_id",
            "parent_basin_id",
            "source_kind",
            "source_feature_id",
            "deep_component_intersection_area_m2",
            "parent_basin_intersection_area_m2",
            "source_feature_area_m2",
        ],
    )
    if not intersections.empty:
        intersections = intersections.sort_values(
            [
                "component_id",
                "source_kind",
                "source_feature_id",
            ],
            kind="stable",
        ).reset_index(drop=True)

    return components_gdf, basin_gdf, intersections


def write_geospatial_outputs(
    components: gpd.GeoDataFrame,
    basins: gpd.GeoDataFrame,
    intersections: pd.DataFrame,
    outputs: Mapping[str, Path],
) -> None:
    try:
        components.to_parquet(
            outputs["components_parquet"],
            index=False,
        )
        basins.to_parquet(
            outputs["basins_parquet"],
            index=False,
        )
    except ImportError as error:
        raise SinkClassificationError(
            "Writing GeoParquet requires pyarrow in the active environment."
        ) from error

    components_wgs84 = components.to_crs("EPSG:4326")
    basins_wgs84 = basins.to_crs("EPSG:4326")
    components_wgs84.to_file(
        outputs["components_geojson"],
        driver="GeoJSON",
        index=False,
    )
    basins_wgs84.to_file(
        outputs["basins_geojson"],
        driver="GeoJSON",
        index=False,
    )

    component_csv = pd.DataFrame(
        components.drop(columns=components.geometry.name)
    )
    component_csv.to_csv(outputs["components_csv"], index=False)
    intersections.to_csv(outputs["intersections_csv"], index=False)


def markdown_table(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> str:
    if frame.empty:
        return "_No records._"
    subset = frame.loc[:, list(columns)]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in subset.itertuples(index=False, name=None):
        values: list[str] = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(
                    "" if not math.isfinite(float(value)) else f"{float(value):.6g}"
                )
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    *,
    audit: Mapping[str, Any],
    components: gpd.GeoDataFrame,
    output_path: Path,
    top_n: int,
) -> None:
    class_counts = pd.DataFrame(
        [
            {
                "classification": key_value,
                "component_count": count,
            }
            for key_value, count in sorted(
                Counter(
                    components["primary_classification"]
                ).items()
            )
        ]
    )

    largest = pd.DataFrame(
        components.drop(columns=components.geometry.name)
    ).head(top_n)

    class_table = markdown_table(
        class_counts,
        ["classification", "component_count"],
    )
    largest_table = markdown_table(
        largest,
        [
            "rank_by_area",
            "component_id",
            "area_km2",
            "fill_depth_max_m",
            "fill_volume_m3",
            "estimated_spill_elevation_m",
            "cuvette_deep_overlap_fraction",
            "cuvette_basin_overlap_fraction",
            "water_deep_overlap_fraction",
            "water_basin_overlap_fraction",
            "primary_classification",
            "classification_match_mode",
            "classification_confidence",
            "manual_review_required",
        ],
    )

    readiness = audit["readiness"]
    report = f"""# Montréal major hydrological sink classification

## Status

```text
classification execution: {audit['status']}
component count: {audit['summary']['component_count']}
parent basin count: {audit['summary']['parent_basin_count']}
manual review count: {audit['summary']['manual_review_component_count']}
proceed to Stage 5: {str(readiness['stage5_should_proceed']).lower()}
```

This stage does not modify the Stage 4 DEM and does not authorize Stage 5
routing.

## Classification counts

{class_table}

## Evidence sources

- Cuvette polygons available: {str(audit['inputs']['cuvette_polygons']['provided']).lower()}
- Water polygons available: {str(audit['inputs']['water_polygons']['provided']).lower()}
- Deep component threshold: {audit['parameters']['component_threshold_m']} m
- Parent basin fill tolerance: {audit['parameters']['basin_fill_tolerance_m']} m

Polygon overlap is evidence, not proof of hydraulic function. Geometry-only
major-sink classifications require manual review.

## Largest {top_n} deep components

{largest_table}

## Classification rules

Priority:

```text
water_body
mapped_cuvette
major_enclosed_sink
unclassified
```

A polygon-supported class qualifies through either path:

```text
standard:
    overlap area >= {audit['parameters']['minimum_source_overlap_area_m2']} m²
    AND configured source-specific overlap fraction

compact strong evidence:
    overlap area >= {audit['parameters']['compact_source_overlap_area_m2']} m²
    AND overlap fraction >= {audit['parameters']['compact_source_overlap_fraction']}
```

The compact path prevents a small component from failing only because its
complete geometry is smaller than the standard absolute-area floor.

Geometry-only major sinks meet at least one of:

```text
area >= {audit['parameters']['major_area_m2']} m²
maximum fill depth >= {audit['parameters']['major_max_fill_depth_m']} m
fill volume >= {audit['parameters']['major_fill_volume_m3']} m³
```

## Spill elevation

`estimated_spill_elevation_m` is the minimum conditioned elevation on the
one-cell valid exterior ring around the complete parent filled basin. It is an
estimate for review, not a surveyed outlet elevation.

## Required next decision

Review polygon-supported and geometry-only sink classes, then define an
explicit Stage 4 reconditioning policy. Major real storage features must not be
blindly filled. Stage 5 remains blocked until the revised conditioned DEM
passes a new audit.

## Outputs

- Components GeoParquet: `{audit['outputs']['components_parquet']['path']}`
- Components WGS84 GeoJSON: `{audit['outputs']['components_geojson']['path']}`
- Components CSV: `{audit['outputs']['components_csv']['path']}`
- Parent basins GeoParquet: `{audit['outputs']['basins_parquet']['path']}`
- Parent basins WGS84 GeoJSON: `{audit['outputs']['basins_geojson']['path']}`
- Source intersections: `{audit['outputs']['intersections_csv']['path']}`
- Audit: `{audit['outputs']['audit_json']['path']}`
- Report: `{audit['outputs']['report_md']['path']}`
"""
    output_path.write_text(report, encoding="utf-8")


def output_metadata(path: Path, *, row_count: int | None = None) -> dict[str, Any]:
    record = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else "",
    }
    if row_count is not None:
        record["row_count"] = row_count
    return record


def main() -> int:
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    args = parse_arguments()

    numeric_nonnegative = {
        "--basin-fill-tolerance-m": args.basin_fill_tolerance_m,
        "--minimum-source-overlap-area-m2": (
            args.minimum_source_overlap_area_m2
        ),
        "--compact-source-overlap-area-m2": (
            args.compact_source_overlap_area_m2
        ),
        "--major-area-m2": args.major_area_m2,
        "--major-max-fill-depth-m": args.major_max_fill_depth_m,
        "--major-fill-volume-m3": args.major_fill_volume_m3,
        "--spill-tolerance-m": args.spill_tolerance_m,
    }
    for name, value in numeric_nonnegative.items():
        if value < 0 or not math.isfinite(value):
            raise SinkClassificationError(
                f"{name} must be finite and nonnegative."
            )

    validate_fraction(
        args.compact_source_overlap_fraction,
        "--compact-source-overlap-fraction",
    )
    validate_fraction(
        args.water_overlap_fraction,
        "--water-overlap-fraction",
    )
    validate_fraction(
        args.cuvette_overlap_fraction,
        "--cuvette-overlap-fraction",
    )
    validate_fraction(
        args.high_confidence_overlap_fraction,
        "--high-confidence-overlap-fraction",
    )
    if args.compact_source_overlap_area_m2 <= 0:
        raise SinkClassificationError(
            "--compact-source-overlap-area-m2 must be positive."
        )
    if (
        args.compact_source_overlap_area_m2
        > args.minimum_source_overlap_area_m2
    ):
        raise SinkClassificationError(
            "--compact-source-overlap-area-m2 must not exceed "
            "--minimum-source-overlap-area-m2."
        )
    if args.compact_source_overlap_fraction < max(
        args.water_overlap_fraction,
        args.cuvette_overlap_fraction,
    ):
        raise SinkClassificationError(
            "--compact-source-overlap-fraction must be at least as strict as "
            "both source-specific overlap fractions."
        )
    if args.top_n_report <= 0:
        raise SinkClassificationError(
            "--top-n-report must be positive."
        )

    diagnostic = load_json(args.diagnostic_audit)
    if diagnostic.get("status") != "PASS":
        raise SinkClassificationError(
            "Stage 04b diagnostic status is not PASS."
        )

    component_threshold_m = float(
        get_nested(
            diagnostic,
            "parameters",
            "component_threshold_m",
        )
    )
    connectivity = int(
        get_nested(diagnostic, "parameters", "connectivity")
    )

    components_path = resolve_path(
        args.components_csv,
        diagnostic,
        "outputs",
        "components_csv",
    )
    raw_path = resolve_path(
        args.raw_dem,
        diagnostic,
        "inputs",
        "raw_dem",
        "path",
    )
    conditioned_path = resolve_path(
        args.conditioned_dem,
        diagnostic,
        "inputs",
        "conditioned_dem",
        "path",
    )
    fill_path = resolve_path(
        args.fill_depth,
        diagnostic,
        "inputs",
        "fill_depth",
        "path",
    )

    for path, label in (
        (components_path, "Stage 04b component table"),
        (raw_path, "Raw DEM"),
        (conditioned_path, "Conditioned DEM"),
        (fill_path, "Fill-depth raster"),
    ):
        ensure_file(path, label)

    outputs = prepare_outputs(args.output_dir, args.overwrite)
    grid = validate_raster_grid(
        [raw_path, conditioned_path, fill_path]
    )
    if grid["cell_count"] > args.max_analysis_cells:
        raise SinkClassificationError(
            f"Raster contains {grid['cell_count']:,} cells, exceeding "
            f"--max-analysis-cells={args.max_analysis_cells:,}."
        )

    print("Verifying Stage 04b inputs...")
    hash_validation = verify_diagnostic_hashes(
        diagnostic,
        {
            "raw_dem": raw_path,
            "conditioned_dem": conditioned_path,
            "fill_depth": fill_path,
        },
        components_path,
        args.skip_input_hash_verification,
    )

    diagnostic_components = read_components_table(components_path)

    print("Loading Stage 4 rasters...")
    raw, conditioned, fill, valid, raster_metadata = load_rasters(
        raw_path,
        conditioned_path,
        fill_path,
    )

    print("Recreating deep components and complete parent basins...")
    (
        deep_labels,
        deep_count,
        basin_labels,
        basin_count,
        structure,
    ) = recreate_labels(
        fill,
        valid,
        component_threshold_m=component_threshold_m,
        basin_fill_tolerance_m=args.basin_fill_tolerance_m,
        connectivity=connectivity,
    )
    recreation_validation = verify_component_recreation(
        diagnostic_components,
        deep_labels,
        deep_count,
        raster_metadata["cell_area_m2"],
    )

    (
        basin_records,
        deep_geometries,
        basin_geometries,
        deep_to_basin,
    ) = build_parent_basin_records(
        deep_labels=deep_labels,
        basin_labels=basin_labels,
        diagnostic_components=diagnostic_components,
        raw=raw,
        conditioned=conditioned,
        fill=fill,
        valid=valid,
        transform=raster_metadata["transform"],
        cell_area_m2=raster_metadata["cell_area_m2"],
        structure=structure,
        connectivity=connectivity,
        spill_tolerance_m=args.spill_tolerance_m,
    )

    cuvettes: gpd.GeoDataFrame | None
    if args.skip_cuvette_overlap:
        cuvettes = None
        cuvette_audit = empty_source_audit(
            "cuvette",
            reason="explicitly_skipped",
        )
    else:
        print("Loading official cuvette polygons...")
        cuvettes, cuvette_audit = read_vector_layer(
            args.cuvette_polygons,
            layer=args.cuvette_layer,
            target_crs_wkt=raster_metadata["crs_wkt"],
            source_name="cuvette",
        )

    water: gpd.GeoDataFrame | None
    if args.water_polygons is None:
        water = None
        water_audit = empty_source_audit(
            "water",
            reason="not_provided",
        )
    else:
        print("Loading official water polygons...")
        water, water_audit = read_vector_layer(
            args.water_polygons,
            layer=args.water_layer,
            target_crs_wkt=raster_metadata["crs_wkt"],
            source_name="water",
        )

    parameters = {
        "minimum_source_overlap_area_m2": (
            args.minimum_source_overlap_area_m2
        ),
        "compact_source_overlap_area_m2": (
            args.compact_source_overlap_area_m2
        ),
        "compact_source_overlap_fraction": (
            args.compact_source_overlap_fraction
        ),
        "water_overlap_fraction": args.water_overlap_fraction,
        "cuvette_overlap_fraction": args.cuvette_overlap_fraction,
        "major_area_m2": args.major_area_m2,
        "major_max_fill_depth_m": args.major_max_fill_depth_m,
        "major_fill_volume_m3": args.major_fill_volume_m3,
        "high_confidence_overlap_fraction": (
            args.high_confidence_overlap_fraction
        ),
    }

    print("Intersecting sink geometries with evidence layers...")
    components_gdf, basins_gdf, intersections = build_component_outputs(
        diagnostic_components=diagnostic_components,
        basin_records=basin_records,
        deep_geometries=deep_geometries,
        basin_geometries=basin_geometries,
        deep_to_basin=deep_to_basin,
        cuvettes=cuvettes,
        water=water,
        crs_wkt=raster_metadata["crs_wkt"],
        parameters=parameters,
    )

    print("Writing classification artifacts...")
    write_geospatial_outputs(
        components_gdf,
        basins_gdf,
        intersections,
        outputs,
    )

    class_counts = Counter(
        components_gdf["primary_classification"]
    )
    confidence_counts = Counter(
        components_gdf["classification_confidence"]
    )
    manual_review_count = int(
        components_gdf["manual_review_required"].sum()
    )
    matched_cuvette_count = int(
        components_gdf["cuvette_match"].sum()
    )
    matched_water_count = int(
        components_gdf["water_match"].sum()
    )
    match_mode_counts = Counter(
        components_gdf["classification_match_mode"]
    )
    compact_water_match_count = int(
        (components_gdf["water_match_mode"] == "compact_strong").sum()
    )
    compact_cuvette_match_count = int(
        (
            components_gdf["cuvette_match_mode"]
            == "compact_strong"
        ).sum()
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
            "elapsed_seconds": time.monotonic() - started_monotonic,
        },
        "inputs": {
            "diagnostic_audit": {
                "path": str(args.diagnostic_audit),
                "sha256": sha256_file(args.diagnostic_audit),
                "status": diagnostic.get("status"),
                "script_version": get_nested(
                    diagnostic,
                    "script",
                    "version",
                ),
            },
            "components_csv": {
                "path": str(components_path),
                "sha256": sha256_file(components_path),
                "row_count": len(diagnostic_components),
            },
            "raw_dem": {
                "path": str(raw_path),
                "sha256": sha256_file(raw_path),
            },
            "conditioned_dem": {
                "path": str(conditioned_path),
                "sha256": sha256_file(conditioned_path),
            },
            "fill_depth": {
                "path": str(fill_path),
                "sha256": sha256_file(fill_path),
            },
            "cuvette_polygons": cuvette_audit,
            "water_polygons": water_audit,
        },
        "parameters": {
            "component_threshold_m": component_threshold_m,
            "connectivity": connectivity,
            "basin_fill_tolerance_m": args.basin_fill_tolerance_m,
            "minimum_source_overlap_area_m2": (
                args.minimum_source_overlap_area_m2
            ),
            "compact_source_overlap_area_m2": (
                args.compact_source_overlap_area_m2
            ),
            "compact_source_overlap_fraction": (
                args.compact_source_overlap_fraction
            ),
            "water_overlap_fraction": args.water_overlap_fraction,
            "cuvette_overlap_fraction": args.cuvette_overlap_fraction,
            "major_area_m2": args.major_area_m2,
            "major_max_fill_depth_m": args.major_max_fill_depth_m,
            "major_fill_volume_m3": args.major_fill_volume_m3,
            "high_confidence_overlap_fraction": (
                args.high_confidence_overlap_fraction
            ),
            "spill_tolerance_m": args.spill_tolerance_m,
            "max_analysis_cells": args.max_analysis_cells,
            "input_hash_verification_skipped": (
                args.skip_input_hash_verification
            ),
            "classification_priority": [
                "water_body",
                "mapped_cuvette",
                "major_enclosed_sink",
                "unclassified",
            ],
        },
        "grid": {
            **grid,
            "valid_cell_count": raster_metadata[
                "valid_cell_count"
            ],
            "cell_area_m2": raster_metadata["cell_area_m2"],
            "maximum_fill_consistency_error_m": raster_metadata[
                "maximum_fill_consistency_error_m"
            ],
            "estimated_peak_memory_bytes": int(
                grid["cell_count"] * 34
            ),
        },
        "recreation_validation": recreation_validation,
        "basin_reconstruction": {
            "all_positive_fill_basin_count": basin_count,
            "parent_basin_count_for_deep_components": len(
                basin_records
            ),
            "deep_component_count": deep_count,
            "all_deep_components_have_one_parent_basin": (
                len(deep_to_basin) == deep_count
            ),
            "parent_basins_with_multiple_deep_components": int(
                (basin_records["deep_component_count"] > 1).sum()
            ),
            "spill_estimate_available_count": int(
                basin_records["spill_estimate_available"].sum()
            ),
        },
        "summary": {
            "component_count": len(components_gdf),
            "parent_basin_count": len(basins_gdf),
            "classification_counts": dict(
                sorted(class_counts.items())
            ),
            "confidence_counts": dict(
                sorted(confidence_counts.items())
            ),
            "matched_cuvette_component_count": matched_cuvette_count,
            "matched_water_component_count": matched_water_count,
            "classification_match_mode_counts": dict(
                sorted(match_mode_counts.items())
            ),
            "compact_water_match_component_count": (
                compact_water_match_count
            ),
            "compact_cuvette_match_component_count": (
                compact_cuvette_match_count
            ),
            "manual_review_component_count": manual_review_count,
            "manual_review_fraction": (
                manual_review_count / len(components_gdf)
                if len(components_gdf)
                else 0.0
            ),
            "intersection_record_count": len(intersections),
        },
        "readiness": {
            "classification_execution_complete": True,
            "cuvette_evidence_available": cuvettes is not None,
            "water_evidence_available": water is not None,
            "stage4_outputs_modified": False,
            "stage5_should_proceed": False,
            "next_step": (
                "Review sink classes and generate a revised Stage 4 "
                "conditioning policy that preserves or explicitly breaches "
                "accepted real sinks before rerunning the DEM audit."
            ),
        },
        "interpretation": {
            "primary_classifications_are_evidence_based_review_labels": True,
            "compact_feature_exception_definition": (
                "A polygon-supported match with at least the compact overlap "
                "area and the stronger compact overlap fraction; this prevents "
                "small, strongly covered components from failing only because "
                "they are smaller than the standard absolute-area floor."
            ),
            "estimated_spill_elevation_definition": (
                "Minimum conditioned elevation on the one-cell valid exterior "
                "ring surrounding the complete parent filled basin."
            ),
            "does_not_prove": [
                "hydraulic connectivity",
                "underground sewer routing",
                "that every cuvette overlap is a true terminal sink",
                "that every water overlap is an outlet",
                "that unclassified components are artefacts",
            ],
        },
        "hash_validation": hash_validation,
        "outputs": {
            "components_parquet": output_metadata(
                outputs["components_parquet"],
                row_count=len(components_gdf),
            ),
            "components_geojson": output_metadata(
                outputs["components_geojson"],
                row_count=len(components_gdf),
            ),
            "components_csv": output_metadata(
                outputs["components_csv"],
                row_count=len(components_gdf),
            ),
            "basins_parquet": output_metadata(
                outputs["basins_parquet"],
                row_count=len(basins_gdf),
            ),
            "basins_geojson": output_metadata(
                outputs["basins_geojson"],
                row_count=len(basins_gdf),
            ),
            "intersections_csv": output_metadata(
                outputs["intersections_csv"],
                row_count=len(intersections),
            ),
            "audit_json": {
                "path": str(outputs["audit"]),
            },
            "report_md": {
                "path": str(outputs["report"]),
            },
        },
    }

    with outputs["audit"].open("w", encoding="utf-8") as handle:
        json.dump(
            json_safe(audit),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    write_report(
        audit=audit,
        components=components_gdf,
        output_path=outputs["report"],
        top_n=args.top_n_report,
    )

    audit["outputs"]["audit_json"].update(
        output_metadata(outputs["audit"])
    )
    audit["outputs"]["report_md"].update(
        output_metadata(outputs["report"])
    )
    with outputs["audit"].open("w", encoding="utf-8") as handle:
        json.dump(
            json_safe(audit),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    print()
    print("===== MAJOR HYDROLOGICAL SINK CLASSIFICATION =====")
    print("status: PASS")
    print(f"deep components: {len(components_gdf):,}")
    print(f"parent basins: {len(basins_gdf):,}")
    print(
        "classifications: "
        + ", ".join(
            f"{key_value}={count}"
            for key_value, count in sorted(class_counts.items())
        )
    )
    print(f"manual review components: {manual_review_count:,}")
    print("stage5_should_proceed: false")
    print(f"audit: {outputs['audit']}")
    print(f"report: {outputs['report']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        SinkClassificationError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
