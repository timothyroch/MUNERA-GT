#!/usr/bin/env python3
"""Diagnose excessive depression conditioning in the Montréal hydrological DEM.

This stage is diagnostic only. It does not modify the raw, conditioned, or
fill-depth rasters produced by ``04_build_hydrologic_dem.py``.

The script:

1. verifies the Stage 4 audit, raster hashes, and three-raster grid contract;
2. summarizes fill depth above configurable thresholds;
3. labels 8-connected components above a configurable fill-depth threshold;
4. reports component area, bounding box, raw-elevation range, maximum fill,
   fill volume, and contact with routing-domain or internal NoData boundaries;
5. identifies low-elevation water-like components through an explicit heuristic;
6. optionally intersects components with a supplied water-polygon layer;
7. writes machine-readable diagnostics, a complete component table, a
   top-component bounding-box GeoJSON, and a concise Markdown report.

Interpretation
--------------
A large fill-depth component may indicate a genuine topographic depression, an
open-water surface, a shoreline, an artificial raster edge, or an outlet-mask
error. This script identifies the geometry and boundary contacts needed to
distinguish those cases. It does not itself repair the DEM or authorize Stage 5
flow routing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import numpy as np
    import pandas as pd
    import rasterio
    from affine import Affine
    from rasterio.features import rasterize
    from rasterio.windows import Window, bounds as window_bounds
    from scipy import ndimage
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install numpy, pandas, rasterio, affine, and "
        "scipy before running this script."
    ) from error


SCRIPT_NAME = "04b_diagnose_hydrologic_dem_conditioning.py"
SCRIPT_VERSION = "1.0.0"

DATASET_ROOT = Path("data/external/quebec_lidar_montreal_terrain")
DEFAULT_HYDROLOGY_DIR = DATASET_ROOT / "outputs" / "lidar_hydrology"
DEFAULT_STAGE4_AUDIT = DEFAULT_HYDROLOGY_DIR / "hydrologic_dem_build_audit.json"
DEFAULT_OUTPUT_DIR = DEFAULT_HYDROLOGY_DIR / "conditioning_diagnostics"

DEFAULT_THRESHOLDS_M = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0)
DEFAULT_COMPONENT_THRESHOLD_M = 5.0
DEFAULT_TOP_N = 25
DEFAULT_CONNECTIVITY = 8
DEFAULT_LOW_ELEVATION_THRESHOLD_M = 2.0
DEFAULT_LOW_ELEVATION_FRACTION_THRESHOLD = 0.50
DEFAULT_EXTREME_FILL_REVIEW_THRESHOLD_M = 10.0
DEFAULT_CRITICAL_FILL_REVIEW_THRESHOLD_M = 50.0
DEFAULT_MAX_ANALYSIS_CELLS = 100_000_000
DEFAULT_FILL_CONSISTENCY_TOLERANCE_M = 1e-4

AUDIT_FILENAME = "hydrologic_dem_conditioning_diagnostic.json"
COMPONENTS_FILENAME = "hydrologic_dem_conditioning_components_gt5m.csv"
TOP_COMPONENTS_GEOJSON_FILENAME = (
    "hydrologic_dem_conditioning_top_components_bbox.geojson"
)
REPORT_FILENAME = "hydrologic_dem_conditioning_diagnostic_report.md"


class ConditioningDiagnosticError(RuntimeError):
    """Raised when the conditioning diagnostic contract cannot be satisfied."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose extreme depression filling in the Stage 4 Montréal "
            "hydrological DEM without modifying any raster."
        )
    )
    parser.add_argument(
        "--stage4-audit",
        type=Path,
        default=DEFAULT_STAGE4_AUDIT,
        help=f"Stage 4 audit JSON. Default: {DEFAULT_STAGE4_AUDIT}",
    )
    parser.add_argument(
        "--raw-dem",
        type=Path,
        default=None,
        help=(
            "Raw hydrological DEM. By default, read the path from the Stage 4 "
            "audit."
        ),
    )
    parser.add_argument(
        "--conditioned-dem",
        type=Path,
        default=None,
        help=(
            "Conditioned hydrological DEM. By default, read the path from the "
            "Stage 4 audit."
        ),
    )
    parser.add_argument(
        "--fill-depth",
        type=Path,
        default=None,
        help=(
            "Depression fill-depth raster. By default, read the path from the "
            "Stage 4 audit."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diagnostic output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--thresholds-m",
        default=",".join(str(value) for value in DEFAULT_THRESHOLDS_M),
        help=(
            "Comma-separated fill-depth thresholds in metres. Default: "
            + ",".join(str(value) for value in DEFAULT_THRESHOLDS_M)
        ),
    )
    parser.add_argument(
        "--component-threshold-m",
        type=float,
        default=DEFAULT_COMPONENT_THRESHOLD_M,
        help=(
            "Minimum fill depth used to form connected diagnostic components. "
            f"Default: {DEFAULT_COMPONENT_THRESHOLD_M}"
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help=f"Number of largest components included in the report. Default: {DEFAULT_TOP_N}",
    )
    parser.add_argument(
        "--connectivity",
        type=int,
        choices=(4, 8),
        default=DEFAULT_CONNECTIVITY,
        help=f"Connected-component neighbourhood. Default: {DEFAULT_CONNECTIVITY}",
    )
    parser.add_argument(
        "--low-elevation-threshold-m",
        type=float,
        default=DEFAULT_LOW_ELEVATION_THRESHOLD_M,
        help=(
            "Raw-elevation threshold used by the explicit water-like terrain "
            f"heuristic. Default: {DEFAULT_LOW_ELEVATION_THRESHOLD_M}"
        ),
    )
    parser.add_argument(
        "--low-elevation-fraction-threshold",
        type=float,
        default=DEFAULT_LOW_ELEVATION_FRACTION_THRESHOLD,
        help=(
            "Minimum component fraction at or below the low-elevation threshold "
            "required for the water-like terrain heuristic. Default: "
            f"{DEFAULT_LOW_ELEVATION_FRACTION_THRESHOLD}"
        ),
    )
    parser.add_argument(
        "--water-polygons",
        type=Path,
        default=None,
        help=(
            "Optional vector layer of water polygons. Supported through "
            "GeoPandas when supplied. The diagnostic remains fully functional "
            "without this input."
        ),
    )
    parser.add_argument(
        "--water-layer",
        default=None,
        help="Optional layer name when --water-polygons points to a multi-layer file.",
    )
    parser.add_argument(
        "--extreme-fill-review-threshold-m",
        type=float,
        default=DEFAULT_EXTREME_FILL_REVIEW_THRESHOLD_M,
        help=(
            "Threshold used only to flag that outlet review is required. "
            f"Default: {DEFAULT_EXTREME_FILL_REVIEW_THRESHOLD_M}"
        ),
    )
    parser.add_argument(
        "--critical-fill-review-threshold-m",
        type=float,
        default=DEFAULT_CRITICAL_FILL_REVIEW_THRESHOLD_M,
        help=(
            "Threshold used only to flag critical outlet review. "
            f"Default: {DEFAULT_CRITICAL_FILL_REVIEW_THRESHOLD_M}"
        ),
    )
    parser.add_argument(
        "--fill-consistency-tolerance-m",
        type=float,
        default=DEFAULT_FILL_CONSISTENCY_TOLERANCE_M,
        help=(
            "Maximum allowed absolute difference between conditioned - raw and "
            f"the fill-depth raster. Default: {DEFAULT_FILL_CONSISTENCY_TOLERANCE_M}"
        ),
    )
    parser.add_argument(
        "--max-analysis-cells",
        type=int,
        default=DEFAULT_MAX_ANALYSIS_CELLS,
        help=(
            "Safety limit on raster cell count before allocating full diagnostic "
            f"arrays. Default: {DEFAULT_MAX_ANALYSIS_CELLS:,}"
        ),
    )
    parser.add_argument(
        "--skip-input-hash-verification",
        action="store_true",
        help=(
            "Skip recomputing the three large raster hashes. Grid and content "
            "consistency checks are still performed."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing diagnostic outputs.",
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
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parse_thresholds(value: str) -> tuple[float, ...]:
    thresholds: list[float] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            threshold = float(token)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"Invalid fill-depth threshold: {token!r}"
            ) from error
        if threshold < 0 or not math.isfinite(threshold):
            raise argparse.ArgumentTypeError(
                f"Thresholds must be finite and nonnegative: {threshold}"
            )
        thresholds.append(threshold)

    unique = tuple(sorted(set(thresholds)))
    if not unique:
        raise argparse.ArgumentTypeError("At least one threshold is required.")
    return unique


def ensure_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")


def load_json(path: Path) -> dict[str, Any]:
    ensure_file(path, "JSON input")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ConditioningDiagnosticError(f"Expected a JSON object: {path}")
    return value


def resolve_input_path(
    explicit: Path | None,
    audit: Mapping[str, Any],
    audit_key: str,
) -> Path:
    if explicit is not None:
        return explicit
    try:
        raw_path = audit["outputs"][audit_key]["path"]
    except (KeyError, TypeError) as error:
        raise ConditioningDiagnosticError(
            f"Stage 4 audit does not contain outputs.{audit_key}.path"
        ) from error
    return Path(str(raw_path))


def expected_hash(
    audit: Mapping[str, Any],
    audit_key: str,
) -> str:
    try:
        value = audit["outputs"][audit_key]["sha256"]
    except (KeyError, TypeError) as error:
        raise ConditioningDiagnosticError(
            f"Stage 4 audit does not contain outputs.{audit_key}.sha256"
        ) from error
    return str(value)


def prepare_outputs(output_dir: Path, overwrite: bool) -> dict[str, Path]:
    outputs = {
        "audit": output_dir / AUDIT_FILENAME,
        "components": output_dir / COMPONENTS_FILENAME,
        "top_components_geojson": output_dir / TOP_COMPONENTS_GEOJSON_FILENAME,
        "report": output_dir / REPORT_FILENAME,
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Diagnostic outputs already exist. Re-run with --overwrite to "
            "replace them:\n- " + "\n- ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return outputs


def raster_metadata(path: Path) -> dict[str, Any]:
    with rasterio.open(path) as source:
        return {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "crs_wkt": source.crs.to_wkt() if source.crs else "",
            "transform": tuple(source.transform)[:6],
            "width": source.width,
            "height": source.height,
            "count": source.count,
            "dtype": source.dtypes[0] if source.count else "",
            "nodata": source.nodata,
            "bounds": tuple(source.bounds),
            "resolution": tuple(source.res),
        }


def valid_mask(array: np.ndarray, nodata: float | None) -> np.ndarray:
    mask = np.isfinite(array)
    if nodata is not None:
        if math.isnan(float(nodata)):
            mask &= ~np.isnan(array)
        else:
            mask &= array != nodata
    return mask


def validate_grid_contract(paths: Sequence[Path]) -> dict[str, Any]:
    metadata = [raster_metadata(path) for path in paths]
    reference = metadata[0]
    failures: list[str] = []

    for item in metadata:
        if item["count"] != 1:
            failures.append(f"{item['path']}: expected one band")
        if item["width"] != reference["width"] or item["height"] != reference["height"]:
            failures.append(f"{item['path']}: grid dimensions differ")
        if item["crs_wkt"] != reference["crs_wkt"]:
            failures.append(f"{item['path']}: CRS differs")
        if not np.allclose(
            np.asarray(item["transform"], dtype=float),
            np.asarray(reference["transform"], dtype=float),
            rtol=0.0,
            atol=1e-9,
        ):
            failures.append(f"{item['path']}: transform differs")
        if not np.allclose(
            np.asarray(item["bounds"], dtype=float),
            np.asarray(reference["bounds"], dtype=float),
            rtol=0.0,
            atol=1e-6,
        ):
            failures.append(f"{item['path']}: bounds differ")

    if failures:
        raise ConditioningDiagnosticError(
            "The Stage 4 raster grid contract failed:\n- "
            + "\n- ".join(failures)
        )

    cell_count = int(reference["width"] * reference["height"])
    return {
        "raster_count": len(paths),
        "width": reference["width"],
        "height": reference["height"],
        "cell_count": cell_count,
        "crs_wkt": reference["crs_wkt"],
        "transform": reference["transform"],
        "bounds": reference["bounds"],
        "resolution": reference["resolution"],
        "all_single_band": True,
        "all_dimensions_equal": True,
        "all_crs_equal": True,
        "all_transforms_equal": True,
    }


def verify_hashes(
    paths_by_key: Mapping[str, Path],
    audit: Mapping[str, Any],
    skip: bool,
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for key, path in paths_by_key.items():
        expected = expected_hash(audit, key)
        observed = None if skip else sha256_file(path)
        matches = None if skip else observed == expected
        if matches is False:
            raise ConditioningDiagnosticError(
                f"Input hash mismatch for {key}: expected {expected}, "
                f"observed {observed}"
            )
        records[key] = {
            "path": str(path),
            "expected_sha256": expected,
            "observed_sha256": observed,
            "verified": matches,
        }
    return {
        "skipped": skip,
        "inputs": records,
        "all_verified": None if skip else all(
            record["verified"] is True for record in records.values()
        ),
    }


def validate_three_raster_content(
    raw_path: Path,
    conditioned_path: Path,
    fill_path: Path,
    tolerance_m: float,
) -> dict[str, Any]:
    mismatch_valid_count = 0
    negative_fill_count = 0
    conditioned_below_raw_count = 0
    consistency_failure_count = 0
    max_consistency_error = 0.0
    valid_cell_count = 0

    with (
        rasterio.open(raw_path) as raw_source,
        rasterio.open(conditioned_path) as conditioned_source,
        rasterio.open(fill_path) as fill_source,
    ):
        for _, window in raw_source.block_windows(1):
            raw = raw_source.read(1, window=window)
            conditioned = conditioned_source.read(1, window=window)
            fill = fill_source.read(1, window=window)

            raw_valid = valid_mask(raw, raw_source.nodata)
            conditioned_valid = valid_mask(conditioned, conditioned_source.nodata)
            fill_valid = valid_mask(fill, fill_source.nodata)

            mismatch_valid_count += int(
                np.count_nonzero(
                    (raw_valid != conditioned_valid)
                    | (raw_valid != fill_valid)
                )
            )

            common = raw_valid & conditioned_valid & fill_valid
            valid_cell_count += int(np.count_nonzero(common))
            if not common.any():
                continue

            raw_values = raw[common].astype(np.float64, copy=False)
            conditioned_values = conditioned[common].astype(np.float64, copy=False)
            fill_values = fill[common].astype(np.float64, copy=False)

            negative_fill_count += int(np.count_nonzero(fill_values < -tolerance_m))
            conditioned_below_raw_count += int(
                np.count_nonzero(conditioned_values < raw_values - tolerance_m)
            )
            errors = np.abs((conditioned_values - raw_values) - fill_values)
            consistency_failure_count += int(np.count_nonzero(errors > tolerance_m))
            max_consistency_error = max(
                max_consistency_error,
                float(errors.max(initial=0.0)),
            )

    if mismatch_valid_count:
        raise ConditioningDiagnosticError(
            f"The raw, conditioned, and fill rasters disagree on validity for "
            f"{mismatch_valid_count:,} cells."
        )
    if negative_fill_count:
        raise ConditioningDiagnosticError(
            f"The fill-depth raster contains {negative_fill_count:,} values "
            "below the permitted tolerance."
        )
    if conditioned_below_raw_count:
        raise ConditioningDiagnosticError(
            f"The conditioned DEM lowers {conditioned_below_raw_count:,} cells."
        )
    if consistency_failure_count:
        raise ConditioningDiagnosticError(
            f"conditioned - raw differs from fill depth for "
            f"{consistency_failure_count:,} cells; maximum error "
            f"{max_consistency_error:.8f} m."
        )

    return {
        "valid_cell_count": valid_cell_count,
        "valid_masks_identical": True,
        "negative_fill_count": negative_fill_count,
        "conditioned_below_raw_count": conditioned_below_raw_count,
        "fill_consistency_failure_count": consistency_failure_count,
        "maximum_fill_consistency_error_m": max_consistency_error,
        "tolerance_m": tolerance_m,
    }


def load_analysis_arrays(
    raw_path: Path,
    fill_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    with rasterio.open(raw_path) as raw_source:
        raw = raw_source.read(1)
        transform = raw_source.transform
        crs_wkt = raw_source.crs.to_wkt() if raw_source.crs else ""
        nodata_raw = raw_source.nodata
        bounds = tuple(raw_source.bounds)
        resolution = tuple(raw_source.res)

    with rasterio.open(fill_path) as fill_source:
        fill = fill_source.read(1)
        nodata_fill = fill_source.nodata

    raw_valid = valid_mask(raw, nodata_raw)
    fill_valid = valid_mask(fill, nodata_fill)
    valid = raw_valid & fill_valid

    if not np.array_equal(raw_valid, fill_valid):
        mismatch = int(np.count_nonzero(raw_valid != fill_valid))
        raise ConditioningDiagnosticError(
            f"Raw and fill-depth validity masks differ for {mismatch:,} cells."
        )

    if not valid.any():
        raise ConditioningDiagnosticError("No valid cells were found.")

    metadata = {
        "transform": tuple(transform)[:6],
        "affine": transform,
        "crs_wkt": crs_wkt,
        "bounds": bounds,
        "resolution": resolution,
        "cell_area_m2": abs(float(transform.a * transform.e)),
        "valid_cell_count": int(np.count_nonzero(valid)),
    }
    return raw, fill, valid, metadata


def threshold_summary(
    fill: np.ndarray,
    valid: np.ndarray,
    thresholds: Sequence[float],
    cell_area_m2: float,
) -> list[dict[str, Any]]:
    valid_count = int(np.count_nonzero(valid))
    records: list[dict[str, Any]] = []

    for threshold in thresholds:
        mask = valid & (fill > threshold)
        count = int(np.count_nonzero(mask))
        values = fill[mask].astype(np.float64, copy=False)
        records.append(
            {
                "threshold_m": float(threshold),
                "cell_count_strictly_above": count,
                "fraction_of_valid_cells": (
                    count / valid_count if valid_count else 0.0
                ),
                "area_m2": float(count * cell_area_m2),
                "area_km2": float(count * cell_area_m2 / 1_000_000.0),
                "fill_volume_above_threshold_m3": (
                    float(values.sum() * cell_area_m2) if count else 0.0
                ),
                "mean_fill_depth_above_threshold_m": (
                    float(values.mean()) if count else 0.0
                ),
                "maximum_fill_depth_above_threshold_m": (
                    float(values.max()) if count else 0.0
                ),
            }
        )
    return records


def connectivity_structure(connectivity: int) -> np.ndarray:
    if connectivity == 4:
        return ndimage.generate_binary_structure(2, 1)
    return ndimage.generate_binary_structure(2, 2)


def exterior_and_internal_nodata(
    valid: np.ndarray,
    structure: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    invalid = ~valid
    seed = np.zeros_like(invalid, dtype=bool)
    seed[0, :] = invalid[0, :]
    seed[-1, :] = invalid[-1, :]
    seed[:, 0] = invalid[:, 0]
    seed[:, -1] = invalid[:, -1]

    exterior = ndimage.binary_propagation(
        seed,
        structure=structure,
        mask=invalid,
    )
    internal = invalid & ~exterior
    return exterior, internal


def labels_adjacent_to_mask(
    labels: np.ndarray,
    target_mask: np.ndarray,
    connectivity: int,
) -> set[int]:
    if connectivity == 4:
        offsets = ((-1, 0), (0, -1), (0, 1), (1, 0))
    else:
        offsets = (
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        )

    result: set[int] = set()
    rows, columns = labels.shape

    for row_offset, column_offset in offsets:
        source_row_start = max(0, -row_offset)
        source_row_end = min(rows, rows - row_offset)
        source_column_start = max(0, -column_offset)
        source_column_end = min(columns, columns - column_offset)

        target_row_start = source_row_start + row_offset
        target_row_end = source_row_end + row_offset
        target_column_start = source_column_start + column_offset
        target_column_end = source_column_end + column_offset

        source_labels = labels[
            source_row_start:source_row_end,
            source_column_start:source_column_end,
        ]
        neighbour_target = target_mask[
            target_row_start:target_row_end,
            target_column_start:target_column_end,
        ]

        ids = np.unique(source_labels[(source_labels > 0) & neighbour_target])
        result.update(int(value) for value in ids)

    return result


def read_optional_water_mask(
    path: Path | None,
    layer: str | None,
    *,
    out_shape: tuple[int, int],
    transform: Affine,
    crs_wkt: str,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if path is None:
        return None, {
            "provided": False,
            "method": "not_provided",
        }

    ensure_file(path, "Water polygon layer")
    try:
        import geopandas as gpd
    except ImportError as error:
        raise ConditioningDiagnosticError(
            "--water-polygons requires GeoPandas."
        ) from error

    suffix = path.suffix.casefold()
    if suffix in {".parquet", ".geoparquet"}:
        frame = gpd.read_parquet(path)
    else:
        read_kwargs: dict[str, Any] = {}
        if layer:
            read_kwargs["layer"] = layer
        frame = gpd.read_file(path, **read_kwargs)

    if frame.empty:
        raise ConditioningDiagnosticError(f"Water polygon layer is empty: {path}")
    if frame.crs is None:
        raise ConditioningDiagnosticError(
            f"Water polygon layer has no CRS: {path}"
        )

    valid_geometries = frame.geometry.notna() & ~frame.geometry.is_empty
    frame = frame.loc[valid_geometries].copy()
    if frame.empty:
        raise ConditioningDiagnosticError(
            f"Water polygon layer has no valid geometries: {path}"
        )

    frame = frame.to_crs(crs_wkt)
    shapes = [
        (geometry, 1)
        for geometry in frame.geometry
        if geometry is not None and not geometry.is_empty
    ]
    mask = rasterize(
        shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        default_value=1,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)

    return mask, {
        "provided": True,
        "path": str(path),
        "sha256": sha256_file(path),
        "feature_count": len(frame),
        "rasterized_cell_count": int(np.count_nonzero(mask)),
        "method": "polygon_rasterization_cell_center",
        "layer": layer,
    }


def component_statistics(
    *,
    raw: np.ndarray,
    fill: np.ndarray,
    valid: np.ndarray,
    transform: Affine,
    cell_area_m2: float,
    component_threshold_m: float,
    connectivity: int,
    low_elevation_threshold_m: float,
    low_elevation_fraction_threshold: float,
    water_mask: np.ndarray | None,
) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray]:
    structure = connectivity_structure(connectivity)
    component_mask = valid & (fill > component_threshold_m)
    labels, component_count = ndimage.label(component_mask, structure=structure)

    if component_count == 0:
        empty = pd.DataFrame(
            columns=[
                "component_id",
                "rank_by_area",
                "cell_count",
                "area_m2",
                "area_km2",
                "fill_depth_mean_m",
                "fill_depth_max_m",
                "fill_volume_m3",
                "raw_elevation_min_m",
                "raw_elevation_max_m",
                "raw_elevation_mean_m",
                "low_elevation_cell_count",
                "low_elevation_fraction",
                "likely_water_like_terrain",
                "touches_array_edge",
                "touches_exterior_domain_nodata",
                "touches_internal_nodata",
                "touches_water_polygon",
                "bbox_left",
                "bbox_bottom",
                "bbox_right",
                "bbox_top",
                "row_min",
                "row_max_exclusive",
                "column_min",
                "column_max_exclusive",
            ]
        )
        return empty, {
            "component_threshold_m": component_threshold_m,
            "component_count": 0,
            "component_cell_count": 0,
            "component_fraction_of_valid_cells": 0.0,
            "largest_component_cell_count": 0,
            "largest_component_fraction_of_valid_cells": 0.0,
        }, labels

    component_ids = np.arange(1, component_count + 1, dtype=np.int32)
    counts = np.bincount(labels.ravel(), minlength=component_count + 1)[1:]
    fill_sum = ndimage.sum(fill, labels=labels, index=component_ids)
    fill_mean = ndimage.mean(fill, labels=labels, index=component_ids)
    fill_max = ndimage.maximum(fill, labels=labels, index=component_ids)
    raw_min = ndimage.minimum(raw, labels=labels, index=component_ids)
    raw_max = ndimage.maximum(raw, labels=labels, index=component_ids)
    raw_mean = ndimage.mean(raw, labels=labels, index=component_ids)

    low_elevation = valid & (raw <= low_elevation_threshold_m)
    low_counts = ndimage.sum(
        low_elevation.astype(np.uint8),
        labels=labels,
        index=component_ids,
    )

    exterior_nodata, internal_nodata = exterior_and_internal_nodata(valid, structure)
    touches_exterior = labels_adjacent_to_mask(
        labels,
        exterior_nodata,
        connectivity,
    )
    touches_internal = labels_adjacent_to_mask(
        labels,
        internal_nodata,
        connectivity,
    )

    touches_water: set[int] = set()
    water_overlap_counts = np.zeros(component_count, dtype=np.int64)
    if water_mask is not None:
        water_overlap_counts = np.asarray(
            ndimage.sum(
                water_mask.astype(np.uint8),
                labels=labels,
                index=component_ids,
            ),
            dtype=np.int64,
        )
        touches_water = labels_adjacent_to_mask(labels, water_mask, connectivity)
        touches_water.update(
            int(component_id)
            for component_id, overlap_count in zip(
                component_ids,
                water_overlap_counts,
            )
            if overlap_count > 0
        )

    objects = ndimage.find_objects(labels)
    rows: list[dict[str, Any]] = []
    raster_height, raster_width = labels.shape

    for offset, component_id in enumerate(component_ids):
        component_slice = objects[offset]
        if component_slice is None:
            continue

        row_slice, column_slice = component_slice
        row_min = int(row_slice.start)
        row_max = int(row_slice.stop)
        column_min = int(column_slice.start)
        column_max = int(column_slice.stop)

        left, bottom, right, top = window_bounds(
            Window(
                col_off=column_min,
                row_off=row_min,
                width=column_max - column_min,
                height=row_max - row_min,
            ),
            transform,
        )

        count = int(counts[offset])
        low_count = int(low_counts[offset])
        low_fraction = low_count / count if count else 0.0
        touches_array_edge = (
            row_min == 0
            or column_min == 0
            or row_max == raster_height
            or column_max == raster_width
        )

        rows.append(
            {
                "component_id": int(component_id),
                "cell_count": count,
                "area_m2": float(count * cell_area_m2),
                "area_km2": float(count * cell_area_m2 / 1_000_000.0),
                "fill_depth_mean_m": float(fill_mean[offset]),
                "fill_depth_max_m": float(fill_max[offset]),
                "fill_volume_m3": float(fill_sum[offset] * cell_area_m2),
                "raw_elevation_min_m": float(raw_min[offset]),
                "raw_elevation_max_m": float(raw_max[offset]),
                "raw_elevation_mean_m": float(raw_mean[offset]),
                "low_elevation_threshold_m": float(low_elevation_threshold_m),
                "low_elevation_cell_count": low_count,
                "low_elevation_fraction": float(low_fraction),
                "likely_water_like_terrain": bool(
                    low_fraction >= low_elevation_fraction_threshold
                ),
                "touches_array_edge": bool(touches_array_edge),
                "touches_exterior_domain_nodata": bool(
                    int(component_id) in touches_exterior
                ),
                "touches_internal_nodata": bool(
                    int(component_id) in touches_internal
                ),
                "water_polygon_overlap_cell_count": int(
                    water_overlap_counts[offset]
                ),
                "touches_water_polygon": bool(
                    int(component_id) in touches_water
                ),
                "bbox_left": float(left),
                "bbox_bottom": float(bottom),
                "bbox_right": float(right),
                "bbox_top": float(top),
                "row_min": row_min,
                "row_max_exclusive": row_max,
                "column_min": column_min,
                "column_max_exclusive": column_max,
            }
        )

    frame = pd.DataFrame.from_records(rows)
    frame = frame.sort_values(
        ["cell_count", "fill_depth_max_m", "component_id"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    frame.insert(1, "rank_by_area", np.arange(1, len(frame) + 1))

    total_component_cells = int(counts.sum())
    valid_count = int(np.count_nonzero(valid))
    summary = {
        "component_threshold_m": component_threshold_m,
        "connectivity": connectivity,
        "component_count": int(component_count),
        "component_cell_count": total_component_cells,
        "component_fraction_of_valid_cells": (
            total_component_cells / valid_count if valid_count else 0.0
        ),
        "largest_component_cell_count": int(counts.max(initial=0)),
        "largest_component_fraction_of_valid_cells": (
            int(counts.max(initial=0)) / valid_count if valid_count else 0.0
        ),
        "components_touching_array_edge": int(
            frame["touches_array_edge"].sum()
        ),
        "components_touching_exterior_domain_nodata": int(
            frame["touches_exterior_domain_nodata"].sum()
        ),
        "components_touching_internal_nodata": int(
            frame["touches_internal_nodata"].sum()
        ),
        "components_identified_as_water_like_by_elevation": int(
            frame["likely_water_like_terrain"].sum()
        ),
        "components_touching_supplied_water_polygons": int(
            frame["touches_water_polygon"].sum()
        ),
        "low_elevation_threshold_m": low_elevation_threshold_m,
        "low_elevation_fraction_threshold": low_elevation_fraction_threshold,
        "water_like_terrain_flag_is_heuristic": True,
    }
    return frame, summary, labels


def component_geojson(
    frame: pd.DataFrame,
    *,
    top_n: int,
    crs_wkt: str,
) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    for row in frame.head(top_n).itertuples(index=False):
        left = float(row.bbox_left)
        bottom = float(row.bbox_bottom)
        right = float(row.bbox_right)
        top = float(row.bbox_top)
        geometry = {
            "type": "Polygon",
            "coordinates": [[
                [left, bottom],
                [right, bottom],
                [right, top],
                [left, top],
                [left, bottom],
            ]],
        }
        properties = {
            "component_id": int(row.component_id),
            "rank_by_area": int(row.rank_by_area),
            "cell_count": int(row.cell_count),
            "area_km2": float(row.area_km2),
            "fill_depth_max_m": float(row.fill_depth_max_m),
            "fill_depth_mean_m": float(row.fill_depth_mean_m),
            "fill_volume_m3": float(row.fill_volume_m3),
            "raw_elevation_min_m": float(row.raw_elevation_min_m),
            "raw_elevation_max_m": float(row.raw_elevation_max_m),
            "low_elevation_fraction": float(row.low_elevation_fraction),
            "likely_water_like_terrain": bool(row.likely_water_like_terrain),
            "touches_array_edge": bool(row.touches_array_edge),
            "touches_exterior_domain_nodata": bool(
                row.touches_exterior_domain_nodata
            ),
            "touches_internal_nodata": bool(row.touches_internal_nodata),
            "touches_water_polygon": bool(row.touches_water_polygon),
            "crs_wkt": crs_wkt,
        }
        features.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": properties,
        })
    return {
        "type": "FeatureCollection",
        "name": "hydrologic_dem_conditioning_top_components_bbox",
        "features": features,
    }


def build_recommendation(
    maximum_fill_depth_m: float,
    extreme_threshold_m: float,
    critical_threshold_m: float,
    components: pd.DataFrame,
) -> dict[str, Any]:
    critical_cells_present = maximum_fill_depth_m > critical_threshold_m
    extreme_cells_present = maximum_fill_depth_m > extreme_threshold_m
    boundary_or_water_contact = False
    if not components.empty:
        boundary_or_water_contact = bool(
            (
                components["touches_exterior_domain_nodata"]
                | components["touches_internal_nodata"]
                | components["likely_water_like_terrain"]
                | components["touches_water_polygon"]
            ).any()
        )

    if critical_cells_present:
        recommendation = "BLOCK_STAGE_5_AND_REVIEW_OUTLET_MASK"
    elif extreme_cells_present and boundary_or_water_contact:
        recommendation = "BLOCK_STAGE_5_AND_REVIEW_OUTLET_MASK"
    elif extreme_cells_present:
        recommendation = "REVIEW_EXTREME_COMPONENTS_BEFORE_STAGE_5"
    else:
        recommendation = "NO_EXTREME_FILL_FLAG_FROM_CONFIGURED_THRESHOLDS"

    return {
        "recommendation": recommendation,
        "stage5_should_proceed": recommendation
        == "NO_EXTREME_FILL_FLAG_FROM_CONFIGURED_THRESHOLDS",
        "maximum_fill_depth_m": maximum_fill_depth_m,
        "extreme_fill_review_threshold_m": extreme_threshold_m,
        "critical_fill_review_threshold_m": critical_threshold_m,
        "extreme_threshold_exceeded": extreme_cells_present,
        "critical_threshold_exceeded": critical_cells_present,
        "component_boundary_or_water_contact_detected": boundary_or_water_contact,
        "note": (
            "The thresholds are diagnostic review gates, not universal "
            "hydrological validity limits."
        ),
    }


def markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    if frame.empty:
        return "_No components exceeded the configured component threshold._"

    subset = frame.loc[:, list(columns)].copy()
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [header, separator]
    for record in subset.itertuples(index=False, name=None):
        values: list[str] = []
        for value in record:
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.6g}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_report(
    audit: Mapping[str, Any],
    components: pd.DataFrame,
    path: Path,
    top_n: int,
) -> None:
    recommendation = audit["recommendation"]
    threshold_rows = audit["fill_depth_thresholds"]
    threshold_frame = pd.DataFrame(threshold_rows)
    component_summary = audit["components"]

    threshold_table = markdown_table(
        threshold_frame,
        [
            "threshold_m",
            "cell_count_strictly_above",
            "fraction_of_valid_cells",
            "area_km2",
            "fill_volume_above_threshold_m3",
        ],
    )
    component_table = markdown_table(
        components.head(top_n),
        [
            "rank_by_area",
            "component_id",
            "area_km2",
            "fill_depth_max_m",
            "fill_depth_mean_m",
            "raw_elevation_min_m",
            "raw_elevation_max_m",
            "low_elevation_fraction",
            "likely_water_like_terrain",
            "touches_exterior_domain_nodata",
            "touches_internal_nodata",
            "touches_water_polygon",
        ],
    )

    report = f"""# Montréal hydrological DEM conditioning diagnostic

## Status

```text
diagnostic execution: {audit['status']}
recommendation: {recommendation['recommendation']}
proceed to Stage 5: {str(recommendation['stage5_should_proceed']).lower()}
```

This diagnostic does not modify any Stage 4 raster.

## Inputs

- Raw DEM: `{audit['inputs']['raw_dem']['path']}`
- Conditioned DEM: `{audit['inputs']['conditioned_dem']['path']}`
- Fill-depth raster: `{audit['inputs']['fill_depth']['path']}`
- Stage 4 audit: `{audit['inputs']['stage4_audit']['path']}`
- Valid cells: {audit['grid']['valid_cell_count']:,}
- Cell area: {audit['grid']['cell_area_m2']:.3f} m²

## Fill-depth distribution

{threshold_table}

## Components above {component_summary['component_threshold_m']:.3f} m

- Component count: {component_summary['component_count']:,}
- Cells in components: {component_summary['component_cell_count']:,}
- Fraction of valid cells: {component_summary['component_fraction_of_valid_cells']:.8f}
- Largest component cells: {component_summary['largest_component_cell_count']:,}
- Largest component fraction: {component_summary['largest_component_fraction_of_valid_cells']:.8f}
- Touching exterior routing-domain NoData: {component_summary['components_touching_exterior_domain_nodata']:,}
- Touching enclosed internal NoData: {component_summary['components_touching_internal_nodata']:,}
- Water-like by low-elevation heuristic: {component_summary['components_identified_as_water_like_by_elevation']:,}
- Touching supplied water polygons: {component_summary['components_touching_supplied_water_polygons']:,}

The low-elevation water-like flag is a heuristic based on the configured raw
elevation and component-fraction thresholds. It is not a land-cover
classification.

## Largest {top_n} components

{component_table}

## Interpretation

A large component that touches exterior-domain NoData, internal NoData, a
supplied water polygon, or predominantly low-elevation terrain is a strong
candidate for an outlet-mask or water-surface treatment problem. A component
that touches none of those conditions may instead be a genuine enclosed
depression or another terrain artefact requiring visual inspection.

The review thresholds are diagnostic gates, not universal hydrological limits.

## Outputs

- Full component table: `{audit['outputs']['components_csv']}`
- Top-component bounding boxes: `{audit['outputs']['top_components_geojson']}`
- Machine-readable diagnostic: `{audit['outputs']['audit_json']}`
- This report: `{audit['outputs']['report_md']}`
"""
    path.write_text(report, encoding="utf-8")


def main() -> int:
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    args = parse_arguments()

    thresholds = parse_thresholds(args.thresholds_m)
    if args.component_threshold_m < 0:
        raise ConditioningDiagnosticError(
            "--component-threshold-m must be nonnegative."
        )
    if args.top_n <= 0:
        raise ConditioningDiagnosticError("--top-n must be positive.")
    if not 0 <= args.low_elevation_fraction_threshold <= 1:
        raise ConditioningDiagnosticError(
            "--low-elevation-fraction-threshold must be between 0 and 1."
        )
    if args.extreme_fill_review_threshold_m < 0:
        raise ConditioningDiagnosticError(
            "--extreme-fill-review-threshold-m must be nonnegative."
        )
    if (
        args.critical_fill_review_threshold_m
        < args.extreme_fill_review_threshold_m
    ):
        raise ConditioningDiagnosticError(
            "--critical-fill-review-threshold-m must be greater than or equal "
            "to --extreme-fill-review-threshold-m."
        )
    if args.fill_consistency_tolerance_m < 0:
        raise ConditioningDiagnosticError(
            "--fill-consistency-tolerance-m must be nonnegative."
        )

    stage4_audit = load_json(args.stage4_audit)
    raw_path = resolve_input_path(args.raw_dem, stage4_audit, "raw_dem")
    conditioned_path = resolve_input_path(
        args.conditioned_dem,
        stage4_audit,
        "conditioned_dem",
    )
    fill_path = resolve_input_path(args.fill_depth, stage4_audit, "fill_depth")

    for path, label in (
        (raw_path, "Raw DEM"),
        (conditioned_path, "Conditioned DEM"),
        (fill_path, "Fill-depth raster"),
    ):
        ensure_file(path, label)

    outputs = prepare_outputs(args.output_dir, args.overwrite)

    paths_by_key = {
        "raw_dem": raw_path,
        "conditioned_dem": conditioned_path,
        "fill_depth": fill_path,
    }
    grid_contract = validate_grid_contract(list(paths_by_key.values()))
    if grid_contract["cell_count"] > args.max_analysis_cells:
        raise ConditioningDiagnosticError(
            f"Raster contains {grid_contract['cell_count']:,} cells, exceeding "
            f"--max-analysis-cells={args.max_analysis_cells:,}."
        )

    print("Verifying Stage 4 raster hashes...")
    hash_audit = verify_hashes(
        paths_by_key,
        stage4_audit,
        args.skip_input_hash_verification,
    )

    print("Checking raw/conditioned/fill consistency...")
    content_validation = validate_three_raster_content(
        raw_path,
        conditioned_path,
        fill_path,
        args.fill_consistency_tolerance_m,
    )

    print("Loading raw and fill-depth rasters...")
    raw, fill, valid, grid_metadata = load_analysis_arrays(raw_path, fill_path)

    fill_values = fill[valid].astype(np.float64, copy=False)
    raw_values = raw[valid].astype(np.float64, copy=False)
    maximum_fill_depth_m = float(fill_values.max())
    minimum_fill_depth_m = float(fill_values.min())
    modified_mask = valid & (fill > args.fill_consistency_tolerance_m)
    modified_count = int(np.count_nonzero(modified_mask))
    valid_count = int(np.count_nonzero(valid))

    print("Summarizing fill-depth thresholds...")
    thresholds_audit = threshold_summary(
        fill,
        valid,
        thresholds,
        grid_metadata["cell_area_m2"],
    )

    print(
        f"Labelling components above {args.component_threshold_m:g} m "
        f"with {args.connectivity}-connectivity..."
    )
    water_mask, water_audit = read_optional_water_mask(
        args.water_polygons,
        args.water_layer,
        out_shape=valid.shape,
        transform=grid_metadata["affine"],
        crs_wkt=grid_metadata["crs_wkt"],
    )

    components, component_audit, _ = component_statistics(
        raw=raw,
        fill=fill,
        valid=valid,
        transform=grid_metadata["affine"],
        cell_area_m2=grid_metadata["cell_area_m2"],
        component_threshold_m=args.component_threshold_m,
        connectivity=args.connectivity,
        low_elevation_threshold_m=args.low_elevation_threshold_m,
        low_elevation_fraction_threshold=args.low_elevation_fraction_threshold,
        water_mask=water_mask,
    )

    recommendation = build_recommendation(
        maximum_fill_depth_m,
        args.extreme_fill_review_threshold_m,
        args.critical_fill_review_threshold_m,
        components,
    )

    components.to_csv(outputs["components"], index=False)
    geojson = component_geojson(
        components,
        top_n=args.top_n,
        crs_wkt=grid_metadata["crs_wkt"],
    )
    outputs["top_components_geojson"].write_text(
        json.dumps(json_safe(geojson), ensure_ascii=False, indent=2),
        encoding="utf-8",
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
            "stage4_audit": {
                "path": str(args.stage4_audit),
                "sha256": sha256_file(args.stage4_audit),
                "stage4_status": stage4_audit.get("status"),
                "stage4_script_version": (
                    stage4_audit.get("script", {}).get("version")
                ),
            },
            "raw_dem": {
                **raster_metadata(raw_path),
                "sha256": hash_audit["inputs"]["raw_dem"][
                    "observed_sha256"
                ]
                or hash_audit["inputs"]["raw_dem"]["expected_sha256"],
            },
            "conditioned_dem": {
                **raster_metadata(conditioned_path),
                "sha256": hash_audit["inputs"]["conditioned_dem"][
                    "observed_sha256"
                ]
                or hash_audit["inputs"]["conditioned_dem"]["expected_sha256"],
            },
            "fill_depth": {
                **raster_metadata(fill_path),
                "sha256": hash_audit["inputs"]["fill_depth"][
                    "observed_sha256"
                ]
                or hash_audit["inputs"]["fill_depth"]["expected_sha256"],
            },
            "water_polygons": water_audit,
        },
        "parameters": {
            "thresholds_m": list(thresholds),
            "component_threshold_m": args.component_threshold_m,
            "top_n": args.top_n,
            "connectivity": args.connectivity,
            "low_elevation_threshold_m": args.low_elevation_threshold_m,
            "low_elevation_fraction_threshold": (
                args.low_elevation_fraction_threshold
            ),
            "extreme_fill_review_threshold_m": (
                args.extreme_fill_review_threshold_m
            ),
            "critical_fill_review_threshold_m": (
                args.critical_fill_review_threshold_m
            ),
            "fill_consistency_tolerance_m": (
                args.fill_consistency_tolerance_m
            ),
            "max_analysis_cells": args.max_analysis_cells,
            "input_hash_verification_skipped": (
                args.skip_input_hash_verification
            ),
        },
        "grid": {
            **grid_contract,
            "valid_cell_count": valid_count,
            "valid_fraction_of_grid": (
                valid_count / grid_contract["cell_count"]
            ),
            "cell_area_m2": grid_metadata["cell_area_m2"],
            "estimated_peak_memory_bytes": int(
                grid_contract["cell_count"] * 26
            ),
        },
        "content_validation": content_validation,
        "fill_depth_global": {
            "minimum_fill_depth_m": minimum_fill_depth_m,
            "maximum_fill_depth_m": maximum_fill_depth_m,
            "mean_fill_depth_all_valid_cells_m": float(fill_values.mean()),
            "median_fill_depth_all_valid_cells_m": float(
                np.median(fill_values)
            ),
            "modified_cell_count": modified_count,
            "modified_fraction_of_valid_cells": (
                modified_count / valid_count if valid_count else 0.0
            ),
            "raw_minimum_elevation_m": float(raw_values.min()),
            "raw_maximum_elevation_m": float(raw_values.max()),
            "conditioned_minimum_elevation_m": float(
                (raw_values + fill_values).min()
            ),
            "conditioned_maximum_elevation_m": float(
                (raw_values + fill_values).max()
            ),
            "minimum_elevation_shift_m": float(
                (raw_values + fill_values).min() - raw_values.min()
            ),
            "total_fill_volume_m3": float(
                fill_values.sum() * grid_metadata["cell_area_m2"]
            ),
        },
        "fill_depth_thresholds": thresholds_audit,
        "components": component_audit,
        "recommendation": recommendation,
        "hash_verification": hash_audit,
        "outputs": {
            "components_csv": str(outputs["components"]),
            "components_csv_sha256": sha256_file(outputs["components"]),
            "components_csv_row_count": len(components),
            "top_components_geojson": str(
                outputs["top_components_geojson"]
            ),
            "top_components_geojson_sha256": sha256_file(
                outputs["top_components_geojson"]
            ),
            "top_components_geojson_feature_count": min(
                args.top_n,
                len(components),
            ),
            "audit_json": str(outputs["audit"]),
            "report_md": str(outputs["report"]),
        },
        "interpretation": {
            "diagnostic_only": True,
            "does_not_modify_stage4_outputs": True,
            "likely_water_like_terrain_is_heuristic": True,
            "does_not_prove": [
                "that a component is open water",
                "that a component is a genuine closed depression",
                "that the Stage 4 outlet mask is correct",
                "that Stage 5 routing is safe",
            ],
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

    write_report(audit, components, outputs["report"], args.top_n)

    # Add hashes that can only be calculated after the audit/report exist.
    audit["outputs"]["audit_json_sha256_before_self_hash"] = sha256_file(
        outputs["audit"]
    )
    audit["outputs"]["report_md_sha256"] = sha256_file(outputs["report"])
    with outputs["audit"].open("w", encoding="utf-8") as handle:
        json.dump(
            json_safe(audit),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    print()
    print("===== HYDROLOGIC DEM CONDITIONING DIAGNOSTIC =====")
    print("status: PASS")
    print(f"valid cells: {valid_count:,}")
    print(f"maximum fill depth: {maximum_fill_depth_m:.6f} m")
    print(
        f"components above {args.component_threshold_m:g} m: "
        f"{component_audit['component_count']:,}"
    )
    print(f"recommendation: {recommendation['recommendation']}")
    print(f"component table: {outputs['components']}")
    print(f"audit: {outputs['audit']}")
    print(f"report: {outputs['report']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ConditioningDiagnosticError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
