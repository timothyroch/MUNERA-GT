#!/usr/bin/env python3
"""Compute deterministic D8 surface-flow routing for the Montréal LiDAR DEM.

Stage 5 consumes the accepted selective Stage 4 hydrological DEM and the
reviewed Stage 04b/04c diagnostics. It does not modify terrain elevations.

Routing model
-------------
1. Strictly descending cells use the steepest D8 slope.
2. Equal-elevation open flats are routed by an 8-neighbour breadth-first search
   toward cells that already drain to lower terrain or leave the valid domain.
3. Equal-elevation closed flats are collapsed deterministically to one terminal
   root per connected flat component.
4. Interior local minima remain sinks.
5. Contributing-cell accumulation is computed on the resulting acyclic
   one-receiver graph and includes the cell itself.

This preserves accepted real depressions while still resolving artificial
filled flats. The flow-direction raster uses the ESRI D8 convention:

    1 E, 2 SE, 4 S, 8 SW, 16 W, 32 NW, 64 N, 128 NE

Code 0 means a terminal cell (exterior outlet or interior sink), and 255 is
NoData. A separate terminal-type raster distinguishes those cases.

Scope
----------------
The outputs represent terrain-based overland routing only. They do not model
sewers, culverts, pumping, infiltration, rainfall, hydraulic backwater, or
observed inundation.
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
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import numpy as np
    import pandas as pd
    import rasterio
    from affine import Affine
    from rasterio.crs import CRS
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install numpy, pandas, rasterio, and affine "
        "before running this script."
    ) from error


SCRIPT_NAME = "05_compute_surface_flow_routing.py"
SCRIPT_VERSION = "1.0.0"

DATASET_ROOT = Path("data/external/quebec_lidar_montreal_terrain")
DEFAULT_HYDROLOGY_DIR = DATASET_ROOT / "outputs" / "lidar_hydrology"
DEFAULT_STAGE4_AUDIT = DEFAULT_HYDROLOGY_DIR / "hydrologic_dem_build_audit.json"
DEFAULT_STAGE04B_AUDIT = (
    DEFAULT_HYDROLOGY_DIR
    / "conditioning_diagnostics"
    / "hydrologic_dem_conditioning_diagnostic.json"
)
DEFAULT_STAGE04C_AUDIT = (
    DEFAULT_HYDROLOGY_DIR
    / "sink_classification"
    / "major_hydrologic_sink_classification_audit.json"
)
DEFAULT_OUTPUT_DIR = DEFAULT_HYDROLOGY_DIR / "surface_routing"

DEFAULT_MAX_ROUTING_CELLS = 100_000_000
DEFAULT_BLOCK_SIZE = 512
DEFAULT_TOP_TERMINAL_COUNT = 1000
DEFAULT_EQUAL_ELEVATION_TOLERANCE_M = 0.0
DEFAULT_DESCENT_TOLERANCE_M = 1e-7
DEFAULT_MINIMUM_STAGE4_VERSION = (2, 0, 1)
DEFAULT_MINIMUM_STAGE04C_VERSION = (1, 1, 1)

AUDIT_FILENAME = "surface_flow_routing_audit.json"
REPORT_FILENAME = "surface_flow_routing_report.md"
TERMINALS_FILENAME = "surface_flow_routing_top_terminals.csv"

FLOW_DIRECTION_CODES = np.array(
    [1, 2, 4, 8, 16, 32, 64, 128],
    dtype=np.uint8,
)
ROW_OFFSETS = np.array(
    [0, 1, 1, 1, 0, -1, -1, -1],
    dtype=np.int8,
)
COLUMN_OFFSETS = np.array(
    [1, 1, 0, -1, -1, -1, 0, 1],
    dtype=np.int8,
)
OPPOSITE_DIRECTION_CODES = np.array(
    [16, 32, 64, 128, 1, 2, 4, 8],
    dtype=np.uint8,
)

DIRECTION_MEANING = {
    0: "terminal",
    1: "east",
    2: "southeast",
    4: "south",
    8: "southwest",
    16: "west",
    32: "northwest",
    64: "north",
    128: "northeast",
    255: "outside_valid_domain",
}

TERMINAL_TYPE_MEANING = {
    0: "routed_cell",
    1: "exterior_domain_outlet",
    2: "interior_sink_unclassified",
    3: "interior_sink_preserved_mapped_cuvette",
    4: "interior_sink_preserved_water_body",
    5: "interior_sink_preserved_major_enclosed_sink",
    255: "outside_valid_domain",
}

PRESERVED_MASK_TO_TERMINAL_TYPE = {
    0: 2,
    1: 3,
    2: 4,
    3: 5,
}

UINT32_NODATA = np.uint32(4_294_967_295)
INT32_INVALID = np.int32(-2)
INT32_TERMINAL = np.int32(-1)


class SurfaceRoutingError(RuntimeError):
    """Raised when the Stage 5 routing contract cannot be satisfied."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute deterministic D8 direction, slope, accumulation, and "
            "terminal rasters from the accepted selective hydrological DEM."
        )
    )
    parser.add_argument(
        "--stage4-audit",
        type=Path,
        default=DEFAULT_STAGE4_AUDIT,
    )
    parser.add_argument(
        "--stage04b-audit",
        type=Path,
        default=DEFAULT_STAGE04B_AUDIT,
    )
    parser.add_argument(
        "--stage04c-audit",
        type=Path,
        default=DEFAULT_STAGE04C_AUDIT,
    )
    parser.add_argument(
        "--conditioned-dem",
        type=Path,
        default=None,
        help="Override the conditioned DEM path recorded by Stage 4.",
    )
    parser.add_argument(
        "--preserved-basin-mask",
        type=Path,
        default=None,
        help="Override the preserved-basin mask path recorded by Stage 4.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--equal-elevation-tolerance-m",
        type=float,
        default=DEFAULT_EQUAL_ELEVATION_TOLERANCE_M,
        help=(
            "Tolerance for treating neighbours as equal during flat routing. "
            "The default 0 uses exact float32 equality."
        ),
    )
    parser.add_argument(
        "--descent-tolerance-m",
        type=float,
        default=DEFAULT_DESCENT_TOLERANCE_M,
        help="Minimum elevation drop required for strict D8 descent.",
    )
    parser.add_argument(
        "--max-routing-cells",
        type=int,
        default=DEFAULT_MAX_ROUTING_CELLS,
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_BLOCK_SIZE,
    )
    parser.add_argument(
        "--top-terminal-count",
        type=int,
        default=DEFAULT_TOP_TERMINAL_COUNT,
    )
    parser.add_argument(
        "--accept-reviewed-residual-sinks",
        action="store_true",
        help=(
            "Explicitly record the completed manual acceptance of the residual "
            "Stage 04b/04c sinks. Required while upstream automated readiness "
            "flags remain conservative."
        ),
    )
    parser.add_argument(
        "--skip-input-hashes",
        action="store_true",
        help="Skip input SHA-256 verification. Not recommended.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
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


def load_json(path: Path, label_name: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label_name} does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise SurfaceRoutingError(
            f"{label_name} must contain a JSON object."
        )
    return value


def nested(mapping_value: Mapping[str, Any], *keys: str) -> Any:
    current: Any = mapping_value
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            raise SurfaceRoutingError(
                "Missing required key: " + ".".join(keys)
            )
        current = current[key]
    return current


def parse_version(value: str) -> tuple[int, int, int]:
    pieces = value.strip().split(".")
    if len(pieces) < 3:
        raise SurfaceRoutingError(
            f"Invalid semantic version: {value!r}"
        )
    try:
        return tuple(int(piece) for piece in pieces[:3])
    except ValueError as error:
        raise SurfaceRoutingError(
            f"Invalid semantic version: {value!r}"
        ) from error


def python_scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (datetime, date, pd.Timestamp)):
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


def verify_hash(
    path: Path,
    expected: str,
    label_name: str,
    skip: bool,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label_name} does not exist: {path}")
    observed = "" if skip else sha256_file(path)
    verified = skip or observed == expected
    if not verified:
        raise SurfaceRoutingError(
            f"{label_name} hash mismatch: expected={expected}, "
            f"observed={observed}"
        )
    return {
        "path": str(path),
        "expected_sha256": expected,
        "observed_sha256": observed,
        "verification_skipped": skip,
        "verified": verified,
    }


def validate_arguments(args: argparse.Namespace) -> None:
    if args.max_routing_cells <= 0:
        raise SurfaceRoutingError(
            "--max-routing-cells must be positive."
        )
    if args.block_size <= 0 or args.block_size % 16 != 0:
        raise SurfaceRoutingError(
            "--block-size must be a positive multiple of 16."
        )
    if args.top_terminal_count < 0:
        raise SurfaceRoutingError(
            "--top-terminal-count must be nonnegative."
        )
    if (
        not math.isfinite(args.equal_elevation_tolerance_m)
        or args.equal_elevation_tolerance_m < 0
    ):
        raise SurfaceRoutingError(
            "--equal-elevation-tolerance-m must be finite and nonnegative."
        )
    if (
        not math.isfinite(args.descent_tolerance_m)
        or args.descent_tolerance_m < 0
    ):
        raise SurfaceRoutingError(
            "--descent-tolerance-m must be finite and nonnegative."
        )


def output_paths(
    output_dir: Path,
    resolution_m: float,
) -> dict[str, Path]:
    token = (
        str(int(round(resolution_m)))
        if math.isclose(
            resolution_m,
            round(resolution_m),
            abs_tol=1e-9,
        )
        else (
            f"{resolution_m:.6f}"
            .rstrip("0")
            .rstrip(".")
            .replace(".", "p")
        )
    )
    return {
        "flow_direction": (
            output_dir / f"montreal_d8_flow_direction_{token}m.tif"
        ),
        "slope_to_receiver": (
            output_dir
            / f"montreal_d8_slope_to_receiver_{token}m.tif"
        ),
        "accumulation_cells": (
            output_dir
            / f"montreal_d8_flow_accumulation_cells_{token}m.tif"
        ),
        "contributing_area": (
            output_dir
            / f"montreal_d8_contributing_area_m2_{token}m.tif"
        ),
        "terminal_type": (
            output_dir / f"montreal_d8_terminal_type_{token}m.tif"
        ),
        "top_terminals": output_dir / TERMINALS_FILENAME,
        "audit": output_dir / AUDIT_FILENAME,
        "report": output_dir / REPORT_FILENAME,
    }


def prepare_outputs(
    paths: Mapping[str, Path],
    overwrite: bool,
) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Stage 5 outputs already exist. Re-run with --overwrite:\n- "
            + "\n- ".join(str(path) for path in existing)
        )
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)


def validate_upstream_contract(
    *,
    stage4_path: Path,
    stage04b_path: Path,
    stage04c_path: Path,
    conditioned_override: Path | None,
    preserved_override: Path | None,
    accept_reviewed_residual_sinks: bool,
    skip_hashes: bool,
) -> tuple[
    Path,
    Path,
    dict[str, Any],
]:
    stage4 = load_json(stage4_path, "Stage 4 audit")
    stage04b = load_json(stage04b_path, "Stage 04b audit")
    stage04c = load_json(stage04c_path, "Stage 04c audit")

    if stage4.get("status") != "PASS":
        raise SurfaceRoutingError("Stage 4 audit status is not PASS.")
    if stage04b.get("status") != "PASS":
        raise SurfaceRoutingError("Stage 04b audit status is not PASS.")
    if stage04c.get("status") != "PASS":
        raise SurfaceRoutingError("Stage 04c audit status is not PASS.")

    stage4_version = str(nested(stage4, "script", "version"))
    stage04c_version = str(nested(stage04c, "script", "version"))
    if parse_version(stage4_version) < DEFAULT_MINIMUM_STAGE4_VERSION:
        raise SurfaceRoutingError(
            "Stage 5 requires Stage 4 version "
            f"{'.'.join(map(str, DEFAULT_MINIMUM_STAGE4_VERSION))} or newer; "
            f"found {stage4_version}."
        )
    if parse_version(stage04c_version) < DEFAULT_MINIMUM_STAGE04C_VERSION:
        raise SurfaceRoutingError(
            "Stage 5 requires Stage 04c version "
            f"{'.'.join(map(str, DEFAULT_MINIMUM_STAGE04C_VERSION))} or newer; "
            f"found {stage04c_version}."
        )

    if (
        str(
            nested(
                stage4,
                "parameters",
                "conditioning_mode_resolved",
            )
        )
        != "selective"
    ):
        raise SurfaceRoutingError(
            "Stage 5 requires the accepted selective Stage 4 DEM."
        )

    stage4_conditioned_record = nested(
        stage4,
        "outputs",
        "conditioned_dem",
    )
    stage4_preserved_record = nested(
        stage4,
        "outputs",
        "preserved_basin_mask",
    )
    conditioned_path = (
        conditioned_override
        if conditioned_override is not None
        else Path(str(nested(stage4_conditioned_record, "path")))
    )
    preserved_path = (
        preserved_override
        if preserved_override is not None
        else Path(str(nested(stage4_preserved_record, "path")))
    )

    conditioned_hash_record = verify_hash(
        conditioned_path,
        str(nested(stage4_conditioned_record, "sha256")),
        "Stage 4 conditioned DEM",
        skip_hashes,
    )
    preserved_hash_record = verify_hash(
        preserved_path,
        str(nested(stage4_preserved_record, "sha256")),
        "Stage 4 preserved-basin mask",
        skip_hashes,
    )

    stage04b_conditioned_hash = str(
        nested(
            stage04b,
            "inputs",
            "conditioned_dem",
            "sha256",
        )
    )
    if (
        stage04b_conditioned_hash
        != str(nested(stage4_conditioned_record, "sha256"))
    ):
        raise SurfaceRoutingError(
            "Stage 04b was not run against the current Stage 4 conditioned DEM."
        )

    stage04c_conditioned_hash = str(
        nested(
            stage04c,
            "inputs",
            "conditioned_dem",
            "sha256",
        )
    )
    if (
        stage04c_conditioned_hash
        != str(nested(stage4_conditioned_record, "sha256"))
    ):
        raise SurfaceRoutingError(
            "Stage 04c was not run against the current Stage 4 conditioned DEM."
        )

    classification_counts = {
        str(key): int(value)
        for key, value in nested(
            stage04c,
            "summary",
            "classification_counts",
        ).items()
    }
    component_count = int(
        nested(stage04c, "summary", "component_count")
    )
    if classification_counts != {"unclassified": component_count}:
        raise SurfaceRoutingError(
            "Residual Stage 04c components are not exclusively unclassified: "
            f"{classification_counts}"
        )
    for key in (
        "matched_cuvette_component_count",
        "matched_water_component_count",
        "compact_cuvette_match_component_count",
        "compact_water_match_component_count",
    ):
        if int(nested(stage04c, "summary", key)) != 0:
            raise SurfaceRoutingError(
                f"Residual review contract failed: {key} is not zero."
            )

    maximum_fill_depth_m = float(
        nested(
            stage04b,
            "fill_depth_global",
            "maximum_fill_depth_m",
        )
    )
    major_depth_threshold_m = float(
        nested(
            stage04c,
            "parameters",
            "major_max_fill_depth_m",
        )
    )
    if maximum_fill_depth_m >= major_depth_threshold_m:
        raise SurfaceRoutingError(
            "Residual maximum fill depth still reaches the Stage 04c "
            "geometry-only major-sink threshold."
        )

    upstream_stage5_flags = {
        "stage4": bool(
            nested(
                stage4,
                "readiness",
                "stage5_should_proceed",
            )
        ),
        "stage04b": bool(
            nested(
                stage04b,
                "recommendation",
                "stage5_should_proceed",
            )
        ),
        "stage04c": bool(
            nested(
                stage04c,
                "readiness",
                "stage5_should_proceed",
            )
        ),
    }
    requires_manual_override = not all(
        upstream_stage5_flags.values()
    )
    if requires_manual_override and not accept_reviewed_residual_sinks:
        raise SurfaceRoutingError(
            "The upstream automated Stage 5 readiness flags remain "
            "conservative. Re-run with --accept-reviewed-residual-sinks "
            "to record the completed manual review."
        )

    all_stage04b_hashes_verified = bool(
        nested(stage04b, "hash_verification", "all_verified")
    )
    all_stage04c_hashes_verified = bool(
        nested(stage04c, "hash_validation", "all_verified")
    )
    if (
        not skip_hashes
        and (
            not all_stage04b_hashes_verified
            or not all_stage04c_hashes_verified
        )
    ):
        raise SurfaceRoutingError(
            "Stage 04b/04c did not verify all input hashes."
        )

    return conditioned_path, preserved_path, {
        "stage4": {
            "path": str(stage4_path),
            "sha256": sha256_file(stage4_path),
            "script_version": stage4_version,
            "status": stage4["status"],
            "conditioned_dem": conditioned_hash_record,
            "preserved_basin_mask": preserved_hash_record,
        },
        "stage04b": {
            "path": str(stage04b_path),
            "sha256": sha256_file(stage04b_path),
            "script_version": str(
                nested(stage04b, "script", "version")
            ),
            "status": stage04b["status"],
            "component_count_gt5m": int(
                nested(stage04b, "components", "component_count")
            ),
            "maximum_fill_depth_m": maximum_fill_depth_m,
            "all_hashes_verified": all_stage04b_hashes_verified,
        },
        "stage04c": {
            "path": str(stage04c_path),
            "sha256": sha256_file(stage04c_path),
            "script_version": stage04c_version,
            "status": stage04c["status"],
            "component_count": component_count,
            "classification_counts": classification_counts,
            "parent_basin_count": int(
                nested(
                    stage04c,
                    "summary",
                    "parent_basin_count",
                )
            ),
            "all_hashes_verified": all_stage04c_hashes_verified,
        },
        "manual_review_acceptance": {
            "required": requires_manual_override,
            "accepted_by_flag": accept_reviewed_residual_sinks,
            "upstream_stage5_flags": upstream_stage5_flags,
            "criteria": {
                "all_residual_components_unclassified": True,
                "zero_water_matches": True,
                "zero_cuvette_matches": True,
                "zero_geometry_only_major_sinks": True,
                "maximum_fill_depth_below_major_threshold": True,
            },
        },
    }


def load_routing_inputs(
    conditioned_path: Path,
    preserved_path: Path,
    max_cells: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    with rasterio.open(conditioned_path) as dem_source:
        if dem_source.count != 1:
            raise SurfaceRoutingError(
                "Conditioned DEM must contain exactly one band."
            )
        if dem_source.crs is None or not dem_source.crs.is_projected:
            raise SurfaceRoutingError(
                "Conditioned DEM must have a projected CRS."
            )
        if dem_source.nodata is None:
            raise SurfaceRoutingError(
                "Conditioned DEM must define NoData."
            )
        cell_count = dem_source.width * dem_source.height
        if cell_count > max_cells:
            raise SurfaceRoutingError(
                f"Routing grid has {cell_count:,} cells, exceeding "
                f"--max-routing-cells={max_cells:,}."
            )
        transform = dem_source.transform
        if (
            abs(transform.b) > 1e-12
            or abs(transform.d) > 1e-12
        ):
            raise SurfaceRoutingError(
                "Rotated/sheared grids are unsupported."
            )
        resolution_x = abs(float(transform.a))
        resolution_y = abs(float(transform.e))
        if not math.isclose(
            resolution_x,
            resolution_y,
            abs_tol=1e-9,
        ):
            raise SurfaceRoutingError(
                "D8 routing requires square pixels."
            )
        dem = dem_source.read(1, out_dtype="float32")
        nodata = float(dem_source.nodata)
        valid = (dem != nodata) & np.isfinite(dem)
        profile = dem_source.profile.copy()
        metadata = {
            "width": dem_source.width,
            "height": dem_source.height,
            "cell_count": cell_count,
            "valid_cell_count": int(valid.sum()),
            "nodata": nodata,
            "crs": dem_source.crs,
            "crs_wkt": dem_source.crs.to_wkt(),
            "transform": transform,
            "bounds": [
                dem_source.bounds.left,
                dem_source.bounds.bottom,
                dem_source.bounds.right,
                dem_source.bounds.top,
            ],
            "resolution_m": resolution_x,
            "cell_area_m2": resolution_x * resolution_y,
            "estimated_peak_memory_bytes": cell_count * 45,
            "estimated_peak_memory_gib": (
                cell_count * 45 / (1024**3)
            ),
            "profile": profile,
            "minimum_valid_elevation_m": float(dem[valid].min()),
            "maximum_valid_elevation_m": float(dem[valid].max()),
        }

    with rasterio.open(preserved_path) as mask_source:
        if (
            mask_source.width != metadata["width"]
            or mask_source.height != metadata["height"]
            or mask_source.transform != metadata["transform"]
            or mask_source.crs != metadata["crs"]
        ):
            raise SurfaceRoutingError(
                "Preserved-basin mask grid differs from the conditioned DEM."
            )
        preserved = mask_source.read(1, out_dtype="uint8")
        mask_nodata = mask_source.nodata
        if mask_nodata is None:
            raise SurfaceRoutingError(
                "Preserved-basin mask must define NoData."
            )
        if not np.array_equal(
            valid,
            preserved != np.uint8(mask_nodata),
        ):
            raise SurfaceRoutingError(
                "Conditioned DEM and preserved-basin mask valid masks differ."
            )
        valid_codes = set(
            int(value)
            for value in np.unique(preserved[valid])
        )
        unknown_codes = sorted(valid_codes - {0, 1, 2, 3})
        if unknown_codes:
            raise SurfaceRoutingError(
                "Unknown preserved-basin mask codes: "
                f"{unknown_codes}"
            )

    return dem, valid, preserved, metadata


def source_neighbor_slices(
    height: int,
    width: int,
    dr: int,
    dc: int,
) -> tuple[
    tuple[slice, slice],
    tuple[slice, slice],
]:
    source_rows = slice(
        max(0, -dr),
        min(height, height - dr),
    )
    source_columns = slice(
        max(0, -dc),
        min(width, width - dc),
    )
    neighbor_rows = slice(
        max(0, dr),
        min(height, height + dr),
    )
    neighbor_columns = slice(
        max(0, dc),
        min(width, width + dc),
    )
    return (
        (source_rows, source_columns),
        (neighbor_rows, neighbor_columns),
    )


def compute_strict_d8(
    dem: np.ndarray,
    valid: np.ndarray,
    *,
    resolution_m: float,
    descent_tolerance_m: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    height, width = dem.shape
    direction = np.full(
        dem.shape,
        np.uint8(255),
        dtype=np.uint8,
    )
    direction[valid] = np.uint8(0)
    best_slope = np.full(
        dem.shape,
        -np.inf,
        dtype=np.float32,
    )

    diagonal_distance = resolution_m * math.sqrt(2.0)
    distances = np.array(
        [
            resolution_m,
            diagonal_distance,
            resolution_m,
            diagonal_distance,
            resolution_m,
            diagonal_distance,
            resolution_m,
            diagonal_distance,
        ],
        dtype=np.float32,
    )

    for code, dr, dc, distance in zip(
        FLOW_DIRECTION_CODES,
        ROW_OFFSETS,
        COLUMN_OFFSETS,
        distances,
        strict=True,
    ):
        source_slice, neighbor_slice = source_neighbor_slices(
            height,
            width,
            int(dr),
            int(dc),
        )
        source_valid = valid[source_slice]
        neighbor_valid = valid[neighbor_slice]
        source_values = dem[source_slice]
        neighbor_values = dem[neighbor_slice]
        drop = source_values - neighbor_values
        candidate = (
            source_valid
            & neighbor_valid
            & (drop > descent_tolerance_m)
        )
        candidate_slope = np.zeros(
            drop.shape,
            dtype=np.float32,
        )
        np.divide(
            drop,
            distance,
            out=candidate_slope,
            where=candidate,
        )
        current_best = best_slope[source_slice]
        update = candidate & (candidate_slope > current_best)
        current_best[update] = candidate_slope[update]
        direction_view = direction[source_slice]
        direction_view[update] = code

    slope_to_receiver = np.full(
        dem.shape,
        np.nan,
        dtype=np.float32,
    )
    routed = valid & (direction > 0) & (direction < 255)
    slope_to_receiver[routed] = best_slope[routed]
    slope_to_receiver[valid & ~routed] = 0.0

    total_cells = dem.size
    receiver = np.full(
        total_cells,
        INT32_INVALID,
        dtype=np.int32,
    )
    valid_flat = valid.ravel()
    receiver[valid_flat] = INT32_TERMINAL
    direction_flat = direction.ravel()
    for code, dr, dc in zip(
        FLOW_DIRECTION_CODES,
        ROW_OFFSETS,
        COLUMN_OFFSETS,
        strict=True,
    ):
        source_indices = np.flatnonzero(
            direction_flat == code
        ).astype(np.int64, copy=False)
        if source_indices.size:
            receiver[source_indices] = (
                source_indices
                + int(dr) * width
                + int(dc)
            ).astype(np.int32)

    del best_slope
    return direction, slope_to_receiver, receiver, {
        "strict_descent_cell_count": int(routed.sum()),
        "no_strict_descent_cell_count": int(
            (valid & ~routed).sum()
        ),
        "descent_tolerance_m": descent_tolerance_m,
        "direction_tie_break_order": [
            int(value) for value in FLOW_DIRECTION_CODES
        ],
    }


def compute_exterior_adjacency(
    valid: np.ndarray,
) -> np.ndarray:
    height, width = valid.shape
    exterior = np.zeros(valid.shape, dtype=bool)
    exterior[0, :] |= valid[0, :]
    exterior[-1, :] |= valid[-1, :]
    exterior[:, 0] |= valid[:, 0]
    exterior[:, -1] |= valid[:, -1]

    for dr, dc in zip(
        ROW_OFFSETS,
        COLUMN_OFFSETS,
        strict=True,
    ):
        source_slice, neighbor_slice = source_neighbor_slices(
            height,
            width,
            int(dr),
            int(dc),
        )
        exterior[source_slice] |= (
            valid[source_slice]
            & ~valid[neighbor_slice]
        )
    return exterior


def elevations_equal(
    first: float,
    second: float,
    tolerance_m: float,
) -> bool:
    if tolerance_m == 0.0:
        return first == second
    return abs(first - second) <= tolerance_m


def build_open_flat_seed_mask(
    dem: np.ndarray,
    valid: np.ndarray,
    state: np.ndarray,
    *,
    equal_tolerance_m: float,
) -> np.ndarray:
    height, width = dem.shape
    state_2d = state.reshape(dem.shape)
    seed = np.zeros(dem.shape, dtype=bool)
    assigned = valid & (state_2d == 1)
    unresolved = valid & (state_2d == 0)

    for dr, dc in zip(
        ROW_OFFSETS,
        COLUMN_OFFSETS,
        strict=True,
    ):
        source_slice, neighbor_slice = source_neighbor_slices(
            height,
            width,
            int(dr),
            int(dc),
        )
        if equal_tolerance_m == 0.0:
            equal = (
                dem[source_slice]
                == dem[neighbor_slice]
            )
        else:
            equal = (
                np.abs(
                    dem[source_slice]
                    - dem[neighbor_slice]
                )
                <= equal_tolerance_m
            )
        seed[source_slice] |= (
            assigned[source_slice]
            & unresolved[neighbor_slice]
            & equal
        )
    return seed


def resolve_flats(
    dem: np.ndarray,
    valid: np.ndarray,
    direction: np.ndarray,
    slope_to_receiver: np.ndarray,
    receiver: np.ndarray,
    exterior_adjacency: np.ndarray,
    *,
    equal_tolerance_m: float,
) -> dict[str, Any]:
    height, width = dem.shape
    total_cells = dem.size
    valid_flat = valid.ravel()
    direction_flat = direction.ravel()
    slope_flat = slope_to_receiver.ravel()
    dem_flat = dem.ravel()
    exterior_flat = exterior_adjacency.ravel()

    state = np.zeros(total_cells, dtype=np.uint8)
    state[~valid_flat] = np.uint8(1)
    strict_routed = (
        valid_flat
        & (direction_flat > 0)
        & (direction_flat < 255)
    )
    state[strict_routed] = np.uint8(1)

    exterior_terminal = (
        valid_flat
        & ~strict_routed
        & exterior_flat
    )
    state[exterior_terminal] = np.uint8(1)

    seed_mask = build_open_flat_seed_mask(
        dem,
        valid,
        state,
        equal_tolerance_m=equal_tolerance_m,
    ).ravel()
    seed_indices = np.flatnonzero(seed_mask).astype(
        np.int32,
        copy=False,
    )

    queue = np.empty(
        int(valid_flat.sum()),
        dtype=np.int32,
    )
    seed_count = int(seed_indices.size)
    queue[:seed_count] = seed_indices
    head = 0
    tail = seed_count
    open_flat_routed_count = 0

    while head < tail:
        current = int(queue[head])
        head += 1
        row, column = divmod(current, width)
        current_elevation = float(dem_flat[current])

        for neighbor_index in range(8):
            nr = row + int(ROW_OFFSETS[neighbor_index])
            nc = column + int(COLUMN_OFFSETS[neighbor_index])
            if nr < 0 or nr >= height or nc < 0 or nc >= width:
                continue
            neighbor = nr * width + nc
            if state[neighbor] != 0:
                continue
            if not valid_flat[neighbor]:
                continue
            if not elevations_equal(
                float(dem_flat[neighbor]),
                current_elevation,
                equal_tolerance_m,
            ):
                continue

            state[neighbor] = np.uint8(1)
            receiver[neighbor] = np.int32(current)
            direction_flat[neighbor] = (
                OPPOSITE_DIRECTION_CODES[neighbor_index]
            )
            slope_flat[neighbor] = np.float32(0.0)
            queue[tail] = np.int32(neighbor)
            tail += 1
            open_flat_routed_count += 1

    unresolved_indices = np.flatnonzero(
        valid_flat & (state == 0)
    )
    closed_flat_component_count = 0
    closed_flat_routed_count = 0
    isolated_sink_count = 0

    for root_value in unresolved_indices:
        root = int(root_value)
        if state[root] != 0:
            continue

        closed_flat_component_count += 1
        state[root] = np.uint8(1)
        receiver[root] = INT32_TERMINAL
        direction_flat[root] = np.uint8(0)
        slope_flat[root] = np.float32(0.0)

        head = 0
        tail = 1
        queue[0] = np.int32(root)
        component_cell_count = 1

        while head < tail:
            current = int(queue[head])
            head += 1
            row, column = divmod(current, width)
            current_elevation = float(dem_flat[current])

            for neighbor_index in range(8):
                nr = row + int(ROW_OFFSETS[neighbor_index])
                nc = column + int(COLUMN_OFFSETS[neighbor_index])
                if nr < 0 or nr >= height or nc < 0 or nc >= width:
                    continue
                neighbor = nr * width + nc
                if state[neighbor] != 0:
                    continue
                if not valid_flat[neighbor]:
                    continue
                if not elevations_equal(
                    float(dem_flat[neighbor]),
                    current_elevation,
                    equal_tolerance_m,
                ):
                    continue

                state[neighbor] = np.uint8(1)
                receiver[neighbor] = np.int32(current)
                direction_flat[neighbor] = (
                    OPPOSITE_DIRECTION_CODES[neighbor_index]
                )
                slope_flat[neighbor] = np.float32(0.0)
                queue[tail] = np.int32(neighbor)
                tail += 1
                component_cell_count += 1
                closed_flat_routed_count += 1

        if component_cell_count == 1:
            isolated_sink_count += 1

    unresolved_after = int(
        (valid_flat & (state == 0)).sum()
    )
    if unresolved_after != 0:
        raise SurfaceRoutingError(
            f"Flat resolution left {unresolved_after} valid cells unresolved."
        )

    terminal = valid_flat & (receiver == INT32_TERMINAL)
    interior_terminal = terminal & ~exterior_flat
    return {
        "open_flat_seed_count": seed_count,
        "open_flat_routed_cell_count": open_flat_routed_count,
        "closed_flat_component_count": (
            closed_flat_component_count
        ),
        "closed_flat_routed_cell_count": (
            closed_flat_routed_count
        ),
        "isolated_sink_count": isolated_sink_count,
        "terminal_cell_count_before_type_classification": int(
            terminal.sum()
        ),
        "exterior_terminal_cell_count": int(
            (terminal & exterior_flat).sum()
        ),
        "interior_terminal_cell_count": int(
            interior_terminal.sum()
        ),
        "equal_elevation_tolerance_m": equal_tolerance_m,
        "flat_resolution_method": (
            "multi_source_bfs_to_open_flat_exits_then_"
            "deterministic_closed_flat_root"
        ),
    }


def classify_terminals(
    valid: np.ndarray,
    preserved_mask: np.ndarray,
    receiver: np.ndarray,
    exterior_adjacency: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    valid_flat = valid.ravel()
    preserved_flat = preserved_mask.ravel()
    exterior_flat = exterior_adjacency.ravel()

    terminal_type = np.full(
        valid.size,
        np.uint8(255),
        dtype=np.uint8,
    )
    terminal_type[valid_flat] = np.uint8(0)

    terminal = valid_flat & (receiver == INT32_TERMINAL)
    exterior_terminal = terminal & exterior_flat
    terminal_type[exterior_terminal] = np.uint8(1)

    interior_terminal = terminal & ~exterior_flat
    for preserved_code, terminal_code in (
        PRESERVED_MASK_TO_TERMINAL_TYPE.items()
    ):
        mask = (
            interior_terminal
            & (preserved_flat == preserved_code)
        )
        terminal_type[mask] = np.uint8(terminal_code)

    counts = Counter(
        int(value)
        for value in terminal_type[
            (terminal_type > 0) & (terminal_type < 255)
        ]
    )
    return terminal_type.reshape(valid.shape), {
        "terminal_count": int(terminal.sum()),
        "exterior_outlet_count": int(
            (terminal_type == 1).sum()
        ),
        "interior_sink_count": int(
            (
                (terminal_type >= 2)
                & (terminal_type <= 5)
            ).sum()
        ),
        "terminal_type_counts": {
            TERMINAL_TYPE_MEANING[key]: int(value)
            for key, value in sorted(counts.items())
        },
        "terminal_type_meaning": TERMINAL_TYPE_MEANING,
    }


def compute_accumulation(
    receiver: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    valid_flat = valid.ravel()
    valid_count = int(valid_flat.sum())
    routed_mask = valid_flat & (receiver >= 0)

    indegree = np.zeros(receiver.size, dtype=np.uint8)
    routed_receivers = receiver[routed_mask]
    np.add.at(indegree, routed_receivers, np.uint8(1))

    accumulation = np.zeros(
        receiver.size,
        dtype=np.uint32,
    )
    accumulation[valid_flat] = np.uint32(1)

    source_indices = np.flatnonzero(
        valid_flat & (indegree == 0)
    ).astype(np.int32, copy=False)
    queue = np.empty(valid_count, dtype=np.int32)
    source_count = int(source_indices.size)
    queue[:source_count] = source_indices

    head = 0
    tail = source_count
    while head < tail:
        current = int(queue[head])
        head += 1
        downstream = int(receiver[current])
        if downstream < 0:
            continue

        accumulation[downstream] = np.uint32(
            int(accumulation[downstream])
            + int(accumulation[current])
        )
        new_indegree = int(indegree[downstream]) - 1
        if new_indegree < 0:
            raise SurfaceRoutingError(
                "Negative indegree encountered during accumulation."
            )
        indegree[downstream] = np.uint8(new_indegree)
        if new_indegree == 0:
            queue[tail] = np.int32(downstream)
            tail += 1

    processed_count = tail
    remaining_cycle_cells = int(
        (valid_flat & (indegree > 0)).sum()
    )
    if processed_count != valid_count or remaining_cycle_cells != 0:
        raise SurfaceRoutingError(
            "Routing graph contains a cycle or disconnected indegree state: "
            f"processed={processed_count}, valid={valid_count}, "
            f"remaining={remaining_cycle_cells}."
        )

    terminal = valid_flat & (receiver == INT32_TERMINAL)
    terminal_accumulation_sum = int(
        accumulation[terminal].astype(np.uint64).sum()
    )
    if terminal_accumulation_sum != valid_count:
        raise SurfaceRoutingError(
            "Terminal accumulation does not conserve valid cells: "
            f"terminal_sum={terminal_accumulation_sum}, "
            f"valid_count={valid_count}."
        )

    output = np.full(
        receiver.size,
        UINT32_NODATA,
        dtype=np.uint32,
    )
    output[valid_flat] = accumulation[valid_flat]
    return output.reshape(valid.shape), {
        "algorithm": "kahn_topological_accumulation",
        "accumulation_includes_self": True,
        "source_cell_count": source_count,
        "processed_cell_count": processed_count,
        "cycle_cell_count": remaining_cycle_cells,
        "terminal_accumulation_sum_cells": (
            terminal_accumulation_sum
        ),
        "valid_cell_count": valid_count,
        "cell_conservation_passed": True,
        "maximum_accumulation_cells": int(
            accumulation[valid_flat].max()
        ),
    }


def compute_routing(
    dem: np.ndarray,
    valid: np.ndarray,
    preserved_mask: np.ndarray,
    *,
    resolution_m: float,
    descent_tolerance_m: float,
    equal_tolerance_m: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    direction, slope, receiver, strict_stats = compute_strict_d8(
        dem,
        valid,
        resolution_m=resolution_m,
        descent_tolerance_m=descent_tolerance_m,
    )
    exterior = compute_exterior_adjacency(valid)
    flat_stats = resolve_flats(
        dem,
        valid,
        direction,
        slope,
        receiver,
        exterior,
        equal_tolerance_m=equal_tolerance_m,
    )
    terminal_type, terminal_stats = classify_terminals(
        valid,
        preserved_mask,
        receiver,
        exterior,
    )

    routed = valid.ravel() & (receiver >= 0)
    receiver_indices = receiver[routed].astype(
        np.int64,
        copy=False,
    )
    source_indices = np.flatnonzero(routed).astype(
        np.int64,
        copy=False,
    )
    receiver_elevations = dem.ravel()[receiver_indices]
    source_elevations = dem.ravel()[source_indices]
    uphill_count = int(
        (
            receiver_elevations
            > source_elevations + equal_tolerance_m
        ).sum()
    )
    if uphill_count:
        raise SurfaceRoutingError(
            f"Routing produced {uphill_count} uphill receiver links."
        )
    del (
        routed,
        receiver_indices,
        source_indices,
        receiver_elevations,
        source_elevations,
    )

    accumulation, accumulation_stats = compute_accumulation(
        receiver,
        valid,
    )
    contributing_area = np.full(
        dem.shape,
        np.nan,
        dtype=np.float64,
    )
    contributing_area[valid] = (
        accumulation[valid].astype(np.float64)
        * (resolution_m**2)
    )

    direction_counts = Counter(
        int(value) for value in direction[valid]
    )
    stats = {
        **strict_stats,
        **flat_stats,
        **terminal_stats,
        **accumulation_stats,
        "uphill_receiver_link_count": uphill_count,
        "direction_counts": {
            str(code): int(direction_counts.get(code, 0))
            for code in (
                0,
                1,
                2,
                4,
                8,
                16,
                32,
                64,
                128,
            )
        },
        "direction_meaning": DIRECTION_MEANING,
        "maximum_contributing_area_m2": float(
            contributing_area[valid].max()
        ),
        "receiver_graph_is_acyclic": True,
    }

    return (
        direction,
        slope,
        accumulation,
        contributing_area,
        terminal_type,
        stats,
    )


def geotiff_profile(
    base_profile: Mapping[str, Any],
    *,
    dtype: str,
    nodata: float | int,
    block_size: int,
) -> dict[str, Any]:
    profile = dict(base_profile)
    profile.update(
        driver="GTiff",
        count=1,
        dtype=dtype,
        nodata=nodata,
        tiled=True,
        blockxsize=block_size,
        blockysize=block_size,
        compress="DEFLATE",
        predictor=3 if dtype.startswith("float") else 2,
        BIGTIFF="IF_SAFER",
    )
    return profile


def atomic_write_raster(
    path: Path,
    array: np.ndarray,
    profile: Mapping[str, Any],
    tags: Mapping[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        with rasterio.open(
            temporary,
            "w",
            **profile,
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


def raster_record(path: Path) -> dict[str, Any]:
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
            "crs_wkt": (
                source.crs.to_wkt()
                if source.crs is not None
                else None
            ),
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


def write_routing_rasters(
    *,
    paths: Mapping[str, Path],
    base_profile: Mapping[str, Any],
    block_size: int,
    direction: np.ndarray,
    slope: np.ndarray,
    accumulation: np.ndarray,
    contributing_area: np.ndarray,
    terminal_type: np.ndarray,
    conditioned_path: Path,
) -> None:
    uint8_profile = geotiff_profile(
        base_profile,
        dtype="uint8",
        nodata=255,
        block_size=block_size,
    )
    float32_profile = geotiff_profile(
        base_profile,
        dtype="float32",
        nodata=-9999.0,
        block_size=block_size,
    )
    uint32_profile = geotiff_profile(
        base_profile,
        dtype="uint32",
        nodata=int(UINT32_NODATA),
        block_size=block_size,
    )
    float64_profile = geotiff_profile(
        base_profile,
        dtype="float64",
        nodata=-9999.0,
        block_size=block_size,
    )

    slope[~np.isfinite(slope)] = np.float32(-9999.0)
    contributing_area[
        ~np.isfinite(contributing_area)
    ] = np.float64(-9999.0)

    atomic_write_raster(
        paths["flow_direction"],
        direction,
        uint8_profile,
        {
            "stage": SCRIPT_NAME,
            "script_version": SCRIPT_VERSION,
            "product": "d8_flow_direction",
            "code_convention": "ESRI_D8",
            "code_0": "terminal",
            "nodata_255": "outside_valid_domain",
            "conditioned_dem": conditioned_path,
        },
    )
    atomic_write_raster(
        paths["slope_to_receiver"],
        slope,
        float32_profile,
        {
            "stage": SCRIPT_NAME,
            "script_version": SCRIPT_VERSION,
            "product": "d8_slope_to_receiver",
            "unit": "rise_over_run",
            "flat_link_value": "0",
        },
    )
    atomic_write_raster(
        paths["accumulation_cells"],
        accumulation,
        uint32_profile,
        {
            "stage": SCRIPT_NAME,
            "script_version": SCRIPT_VERSION,
            "product": "d8_flow_accumulation_cells",
            "includes_self": "true",
            "unit": "cell",
        },
    )
    atomic_write_raster(
        paths["contributing_area"],
        contributing_area,
        float64_profile,
        {
            "stage": SCRIPT_NAME,
            "script_version": SCRIPT_VERSION,
            "product": "d8_contributing_area",
            "includes_self": "true",
            "unit": "square_metre",
        },
    )
    atomic_write_raster(
        paths["terminal_type"],
        terminal_type,
        uint8_profile,
        {
            "stage": SCRIPT_NAME,
            "script_version": SCRIPT_VERSION,
            "product": "d8_terminal_type",
            **{
                f"code_{key}": value
                for key, value in TERMINAL_TYPE_MEANING.items()
                if key != 255
            },
            "nodata_255": TERMINAL_TYPE_MEANING[255],
        },
    )


def write_top_terminals(
    path: Path,
    *,
    dem: np.ndarray,
    terminal_type: np.ndarray,
    accumulation: np.ndarray,
    transform: Affine,
    cell_area_m2: float,
    top_n: int,
) -> pd.DataFrame:
    terminal_mask = (
        (terminal_type > 0)
        & (terminal_type < 255)
    )
    indices = np.flatnonzero(terminal_mask.ravel())
    if top_n == 0 or indices.size == 0:
        frame = pd.DataFrame(
            columns=[
                "rank",
                "row",
                "column",
                "x",
                "y",
                "terminal_type_code",
                "terminal_type",
                "elevation_m",
                "accumulation_cells",
                "contributing_area_m2",
            ]
        )
        frame.to_csv(path, index=False)
        return frame

    values = accumulation.ravel()[indices].astype(
        np.uint64,
        copy=False,
    )
    selected_count = min(top_n, indices.size)
    if selected_count < indices.size:
        selected_local = np.argpartition(
            values,
            -selected_count,
        )[-selected_count:]
        indices = indices[selected_local]
        values = values[selected_local]

    order = np.lexsort((indices, -values.astype(np.int64)))
    indices = indices[order]
    values = values[order]

    rows, columns = np.divmod(indices, dem.shape[1])
    x_coordinates = (
        transform.c
        + (columns.astype(np.float64) + 0.5) * transform.a
        + (rows.astype(np.float64) + 0.5) * transform.b
    )
    y_coordinates = (
        transform.f
        + (columns.astype(np.float64) + 0.5) * transform.d
        + (rows.astype(np.float64) + 0.5) * transform.e
    )
    type_codes = terminal_type.ravel()[indices].astype(np.uint8)

    frame = pd.DataFrame(
        {
            "rank": np.arange(1, len(indices) + 1),
            "row": rows,
            "column": columns,
            "x": x_coordinates,
            "y": y_coordinates,
            "terminal_type_code": type_codes,
            "terminal_type": [
                TERMINAL_TYPE_MEANING[int(value)]
                for value in type_codes
            ],
            "elevation_m": dem.ravel()[indices],
            "accumulation_cells": values,
            "contributing_area_m2": (
                values.astype(np.float64) * cell_area_m2
            ),
        }
    )
    frame.to_csv(path, index=False)
    return frame


def file_record(
    path: Path,
    *,
    row_count: int | None = None,
) -> dict[str, Any]:
    record = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if row_count is not None:
        record["row_count"] = row_count
    return record


def write_report(
    audit: Mapping[str, Any],
    path: Path,
) -> None:
    routing = audit["routing"]
    terminal_counts = routing["terminal_type_counts"]
    report = f"""# Montréal D8 surface-flow routing

## Status

```text
routing execution: {audit['status']}
valid cells: {routing['valid_cell_count']}
receiver graph acyclic: {str(routing['receiver_graph_is_acyclic']).lower()}
cell conservation passed: {str(routing['cell_conservation_passed']).lower()}
next stage authorized: {str(audit['readiness']['next_stage_should_proceed']).lower()}
```

## Method

Strictly descending cells use the steepest D8 slope. Equal-elevation open flats
are routed toward existing lower exits or domain outlets by a multi-source
8-neighbour breadth-first search. Closed flat components are routed to one
deterministic terminal root. No terrain elevation is changed.

The direction raster uses the ESRI D8 codes:

```text
1 E, 2 SE, 4 S, 8 SW, 16 W, 32 NW, 64 N, 128 NE
0 terminal, 255 NoData
```

## Routing summary

```text
strict descent cells: {routing['strict_descent_cell_count']}
open-flat routed cells: {routing['open_flat_routed_cell_count']}
closed-flat routed cells: {routing['closed_flat_routed_cell_count']}
terminals: {routing['terminal_count']}
maximum accumulation: {routing['maximum_accumulation_cells']} cells
maximum contributing area: {routing['maximum_contributing_area_m2']:.3f} m²
```

Terminal types:

```text
{json.dumps(terminal_counts, indent=2, sort_keys=True)}
```

## Scientific scope

These rasters represent terrain-based overland routing. They do not represent
sewer topology, culverts, pumping, infiltration, rainfall, hydraulic backwater,
or observed inundation.

## Outputs

- D8 direction: `{audit['outputs']['flow_direction']['path']}`
- Slope to receiver: `{audit['outputs']['slope_to_receiver']['path']}`
- Accumulation cells: `{audit['outputs']['accumulation_cells']['path']}`
- Contributing area: `{audit['outputs']['contributing_area']['path']}`
- Terminal type: `{audit['outputs']['terminal_type']['path']}`
- Top terminals: `{audit['outputs']['top_terminals']['path']}`
- Audit: `{audit['outputs']['audit_path']}`
"""
    path.write_text(report, encoding="utf-8")


def main() -> int:
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    args = parse_arguments()
    validate_arguments(args)

    (
        conditioned_path,
        preserved_path,
        upstream_contract,
    ) = validate_upstream_contract(
        stage4_path=args.stage4_audit,
        stage04b_path=args.stage04b_audit,
        stage04c_path=args.stage04c_audit,
        conditioned_override=args.conditioned_dem,
        preserved_override=args.preserved_basin_mask,
        accept_reviewed_residual_sinks=(
            args.accept_reviewed_residual_sinks
        ),
        skip_hashes=args.skip_input_hashes,
    )

    with rasterio.open(conditioned_path) as source:
        resolution_m = abs(float(source.transform.a))
    paths = output_paths(args.output_dir, resolution_m)

    print("Stage 4/04b/04c contract: PASS")
    print(f"Conditioned DEM: {conditioned_path}")
    print(f"Preserved-basin mask: {preserved_path}")
    if args.dry_run:
        print("Status: PLAN")
        print(
            "Manual residual-sink acceptance: "
            f"{args.accept_reviewed_residual_sinks}"
        )
        print(f"Output directory: {args.output_dir}")
        return 0

    prepare_outputs(paths, args.overwrite)

    print("Loading routing rasters...")
    dem, valid, preserved, grid = load_routing_inputs(
        conditioned_path,
        preserved_path,
        args.max_routing_cells,
    )

    print("Computing strict D8 descent and resolving flats...")
    (
        direction,
        slope,
        accumulation,
        contributing_area,
        terminal_type,
        routing_stats,
    ) = compute_routing(
        dem,
        valid,
        preserved,
        resolution_m=grid["resolution_m"],
        descent_tolerance_m=args.descent_tolerance_m,
        equal_tolerance_m=(
            args.equal_elevation_tolerance_m
        ),
    )

    del valid, preserved

    print("Writing routing rasters...")
    write_routing_rasters(
        paths=paths,
        base_profile=grid["profile"],
        block_size=args.block_size,
        direction=direction,
        slope=slope,
        accumulation=accumulation,
        contributing_area=contributing_area,
        terminal_type=terminal_type,
        conditioned_path=conditioned_path,
    )

    print("Writing terminal summary...")
    top_terminals = write_top_terminals(
        paths["top_terminals"],
        dem=dem,
        terminal_type=terminal_type,
        accumulation=accumulation,
        transform=grid["transform"],
        cell_area_m2=grid["cell_area_m2"],
        top_n=args.top_terminal_count,
    )

    output_records = {
        "flow_direction": raster_record(
            paths["flow_direction"]
        ),
        "slope_to_receiver": raster_record(
            paths["slope_to_receiver"]
        ),
        "accumulation_cells": raster_record(
            paths["accumulation_cells"]
        ),
        "contributing_area": raster_record(
            paths["contributing_area"]
        ),
        "terminal_type": raster_record(
            paths["terminal_type"]
        ),
        "top_terminals": file_record(
            paths["top_terminals"],
            row_count=len(top_terminals),
        ),
        "audit_path": str(paths["audit"]),
        "report_path": str(paths["report"]),
    }

    validation = {
        "input_hashes_verified": bool(
            args.skip_input_hashes
            or (
                upstream_contract["stage4"][
                    "conditioned_dem"
                ]["verified"]
                and upstream_contract["stage4"][
                    "preserved_basin_mask"
                ]["verified"]
            )
        ),
        "all_output_grids_match_input": all(
            record["width"] == grid["width"]
            and record["height"] == grid["height"]
            and record["transform"]
            == list(grid["transform"])[:6]
            for key, record in output_records.items()
            if key
            in {
                "flow_direction",
                "slope_to_receiver",
                "accumulation_cells",
                "contributing_area",
                "terminal_type",
            }
        ),
        "all_output_valid_counts_match_input": all(
            record["valid_cell_count"]
            == grid["valid_cell_count"]
            for key, record in output_records.items()
            if key
            in {
                "flow_direction",
                "slope_to_receiver",
                "accumulation_cells",
                "contributing_area",
                "terminal_type",
            }
        ),
        "receiver_graph_acyclic": bool(
            routing_stats["receiver_graph_is_acyclic"]
        ),
        "cell_conservation_passed": bool(
            routing_stats["cell_conservation_passed"]
        ),
        "no_uphill_receiver_links": (
            routing_stats["uphill_receiver_link_count"] == 0
        ),
        "all_valid_cells_processed": (
            routing_stats["processed_cell_count"]
            == grid["valid_cell_count"]
        ),
    }
    failed = [
        key for key, value in validation.items() if not value
    ]
    if failed:
        raise SurfaceRoutingError(
            "Stage 5 output validation failed: "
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
        "inputs": upstream_contract,
        "grid": {
            key: value
            for key, value in grid.items()
            if key != "profile"
        },
        "parameters": {
            "routing_method": (
                "D8_steepest_descent_with_graph_flat_resolution"
            ),
            "flow_direction_code_convention": "ESRI_D8",
            "descent_tolerance_m": args.descent_tolerance_m,
            "equal_elevation_tolerance_m": (
                args.equal_elevation_tolerance_m
            ),
            "connectivity": 8,
            "accumulation_includes_self": True,
            "block_size": args.block_size,
            "max_routing_cells": args.max_routing_cells,
            "top_terminal_count": args.top_terminal_count,
            "input_hash_verification_skipped": (
                args.skip_input_hashes
            ),
        },
        "routing": routing_stats,
        "validation": validation,
        "interpretation": {
            "represents": (
                "terrain-based deterministic D8 overland routing"
            ),
            "does_not_represent": [
                "underground sewer topology",
                "culvert connectivity",
                "pumping operations",
                "infiltration",
                "rainfall forcing",
                "hydraulic backwater",
                "observed inundation",
            ],
            "terminal_code_zero_requires_terminal_type_raster": True,
            "preserved_real_depressions_remain_terminal_basins": True,
        },
        "readiness": {
            "stage5_execution_complete": True,
            "routing_graph_validated": True,
            "next_stage_should_proceed": True,
        },
        "next_step": (
            "Use the validated D8 direction, accumulation, contributing-area, "
            "and terminal-type rasters for tract aggregation and graph-feature "
            "construction."
        ),
        "outputs": output_records,
    }

    paths["audit"].write_text(
        json.dumps(
            json_safe(audit),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_report(audit, paths["report"])

    print()
    print("===== SURFACE FLOW ROUTING =====")
    print("status: PASS")
    print(f"valid cells: {grid['valid_cell_count']:,}")
    print(
        "strict descent cells: "
        f"{routing_stats['strict_descent_cell_count']:,}"
    )
    print(
        "open-flat routed cells: "
        f"{routing_stats['open_flat_routed_cell_count']:,}"
    )
    print(
        "closed-flat routed cells: "
        f"{routing_stats['closed_flat_routed_cell_count']:,}"
    )
    print(
        f"terminals: {routing_stats['terminal_count']:,}"
    )
    print(
        "maximum accumulation: "
        f"{routing_stats['maximum_accumulation_cells']:,} cells"
    )
    print("receiver graph acyclic: true")
    print("cell conservation passed: true")
    print("next_stage_should_proceed: true")
    print(f"direction: {paths['flow_direction']}")
    print(f"accumulation: {paths['accumulation_cells']}")
    print(f"contributing area: {paths['contributing_area']}")
    print(f"terminal type: {paths['terminal_type']}")
    print(f"audit: {paths['audit']}")
    print(f"report: {paths['report']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        SurfaceRoutingError,
        FileNotFoundError,
        FileExistsError,
        OSError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
