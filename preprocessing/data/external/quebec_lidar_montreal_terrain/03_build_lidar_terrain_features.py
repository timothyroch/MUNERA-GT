#!/usr/bin/env python3
"""Build tract-level elevation and slope features from Québec MNT rasters.

This script is Stage 3 of the local LiDAR workflow. It aligns the exact benchmark
tract identifiers to local census-tract geometries, validates the Stage 2
acquisition audit, reads the downloaded MNT rasters through bounded windows,
derives Horn 3x3 slope in percent rise, and writes one feature row per benchmark
tract.

The script never loads the complete Montréal raster coverage into memory. It
processes an aligned global grid in chunks and skips chunks that do not intersect
any benchmark tract. Raster values used for exact medians and percentiles are
spooled per tract and released after statistics are computed.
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
import tempfile
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from shapely.geometry import box, mapping
from shapely.geometry.base import BaseGeometry

SCRIPT_NAME = "03_build_lidar_terrain_features.py"
SCRIPT_VERSION = "3.0.0"
RASTER_EXTENSIONS = {".tif", ".tiff"}
FLAT_THRESHOLDS_PERCENT = (1.0, 2.0)
FEATURE_COLUMNS = [
    "elevation_mean_m",
    "elevation_median_m",
    "elevation_min_m",
    "elevation_p10_m",
    "elevation_p90_m",
    "elevation_std_m",
    "elevation_relief_p90_p10_m",
    "slope_mean",
    "slope_median",
    "slope_p10",
    "slope_p90",
    "slope_max",
    "flat_fraction_below_1pct",
    "flat_fraction_below_2pct",
]


class TerrainProcessingError(RuntimeError):
    """Raised when a required processing invariant is not satisfied."""


@dataclass
class RasterSource:
    """Opened raster plus processing counters used in the tile manifest."""

    path: Path
    dataset: rasterio.io.DatasetReader
    bounds_geometry: BaseGeometry
    window_read_count: int = 0
    pixels_read: int = 0
    valid_pixels_read: int = 0
    chunks_contributed: int = 0


@dataclass
class ValueSpool:
    """Accumulate float32 values with bounded RAM and optional disk spill."""

    name: str
    temp_dir: Path
    memory_limit_values: int
    chunks: list[np.ndarray] = field(default_factory=list)
    count: int = 0
    temp_path: Path | None = None

    def add(self, values: np.ndarray) -> None:
        array = np.asarray(values, dtype=np.float32).reshape(-1)
        if array.size == 0:
            return
        array = array[np.isfinite(array)]
        if array.size == 0:
            return

        if self.temp_path is None and self.count + array.size > self.memory_limit_values:
            self._start_spill()

        if self.temp_path is None:
            self.chunks.append(array.copy())
        else:
            with self.temp_path.open("ab") as handle:
                array.tofile(handle)
        self.count += int(array.size)

    def _start_spill(self) -> None:
        safe_name = "".join(character if character.isalnum() else "_" for character in self.name)
        fd, raw_path = tempfile.mkstemp(
            prefix=f"{safe_name}_",
            suffix=".float32.bin",
            dir=self.temp_dir,
        )
        os.close(fd)
        self.temp_path = Path(raw_path)
        with self.temp_path.open("wb") as handle:
            for chunk in self.chunks:
                chunk.tofile(handle)
        self.chunks.clear()

    def as_array(self) -> np.ndarray:
        if self.count == 0:
            return np.empty(0, dtype=np.float32)
        if self.temp_path is not None:
            return np.memmap(
                self.temp_path,
                dtype=np.float32,
                mode="r",
                shape=(self.count,),
            )
        if len(self.chunks) == 1:
            return self.chunks[0]
        return np.concatenate(self.chunks)

    def cleanup(self) -> None:
        self.chunks.clear()
        if self.temp_path is not None:
            try:
                self.temp_path.unlink(missing_ok=True)
            finally:
                self.temp_path = None


@dataclass
class TractAccumulator:
    """Pixel counters and exact-value spools for one benchmark tract."""

    tract_id: str
    elevation: ValueSpool
    slope: ValueSpool
    expected_pixel_count: int = 0
    flat_below_1_count: int = 0
    flat_below_2_count: int = 0
    raster_names: set[str] = field(default_factory=set)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build one tract-level terrain feature table from the downloaded "
            "Québec MNT GeoTIFFs and the exact local benchmark tract set."
        )
    )
    parser.add_argument("--benchmark-table", required=True, type=Path)
    parser.add_argument("--tract-geometries", required=True, type=Path)
    parser.add_argument("--mnt-directory", required=True, type=Path)
    parser.add_argument("--acquisition-audit", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--benchmark-id-column", default="zone_id")
    parser.add_argument("--geometry-id-column", default="unit_id")
    parser.add_argument("--tract-layer", default=None)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2048,
        help="Core processing-window size in pixels. Default: 2048.",
    )
    parser.add_argument(
        "--spool-memory-limit-values",
        type=int,
        default=250_000,
        help=(
            "Maximum values retained in RAM per tract/variable before spilling "
            "to a temporary float32 file. Default: 250000."
        ),
    )
    parser.add_argument(
        "--minimum-elevation-coverage",
        type=float,
        default=0.99,
    )
    parser.add_argument(
        "--minimum-slope-coverage",
        type=float,
        default=0.98,
    )
    parser.add_argument("--extreme-count", type=int, default=10)
    parser.add_argument(
        "--all-touched",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Rasterize tract pixels using all_touched. The default is False, "
            "so a pixel is assigned by its centre."
        ),
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Search the MNT directory recursively. Default: true.",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Replace existing final outputs. Default: false.",
    )
    return parser.parse_args()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def require_existing_nonempty_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise TerrainProcessingError(f"Missing {label}: {resolved}")
    if not resolved.is_file():
        raise TerrainProcessingError(f"Expected {label} to be a file: {resolved}")
    if resolved.stat().st_size == 0:
        raise TerrainProcessingError(f"The {label} is empty: {resolved}")
    return resolved


def require_directory(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise TerrainProcessingError(f"Missing {label}: {resolved}")
    if not resolved.is_dir():
        raise TerrainProcessingError(f"Expected {label} to be a directory: {resolved}")
    return resolved


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise TerrainProcessingError(
        f"Unsupported benchmark-table format {suffix!r}. Use Parquet or CSV: {path}"
    )


def read_geometries(path: Path, layer: str | None) -> gpd.GeoDataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        frame = gpd.read_parquet(path)
    else:
        try:
            frame = gpd.read_file(path, layer=layer)
        except Exception as error:  # pragma: no cover - depends on local driver
            raise TerrainProcessingError(
                f"Unable to read tract geometry file {path}: {error}"
            ) from error
    if not isinstance(frame, gpd.GeoDataFrame):
        raise TerrainProcessingError(f"Geometry input did not produce a GeoDataFrame: {path}")
    return frame


def normalize_identifier(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if any(character.isalpha() for character in text):
        return text
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError):
        return text
    normalized = format(number, "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def normalized_identifier_series(series: pd.Series, label: str) -> pd.Series:
    result = series.map(normalize_identifier)
    null_count = int(result.isna().sum())
    if null_count:
        raise TerrainProcessingError(
            f"{label} contains {null_count} null or blank identifiers. "
            "Rows are not dropped automatically."
        )
    return result.astype("string")


def validate_unique_identifiers(series: pd.Series, label: str) -> None:
    duplicated = series[series.duplicated(keep=False)]
    if not duplicated.empty:
        examples = sorted(set(duplicated.astype(str)))[:10]
        raise TerrainProcessingError(
            f"{label} contains duplicate identifiers. Examples: {examples}"
        )


def choose_series(
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    primary_candidates: Sequence[str],
    secondary_candidates: Sequence[str],
) -> pd.Series:
    result = pd.Series(pd.NA, index=primary.index, dtype="string")
    for column in primary_candidates:
        if column in primary.columns:
            candidate = primary[column].astype("string")
            result = result.fillna(candidate)
    for column in secondary_candidates:
        if column in secondary.columns:
            candidate = secondary[column].astype("string")
            result = result.fillna(candidate)
    return result


def align_benchmark_and_geometries(
    benchmark: pd.DataFrame,
    geometries: gpd.GeoDataFrame,
    benchmark_id_column: str,
    geometry_id_column: str,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    if benchmark_id_column not in benchmark.columns:
        raise TerrainProcessingError(
            f"Benchmark identifier column {benchmark_id_column!r} is absent. "
            f"Available columns: {list(benchmark.columns)}"
        )
    if geometry_id_column not in geometries.columns:
        raise TerrainProcessingError(
            f"Geometry identifier column {geometry_id_column!r} is absent. "
            f"Available columns: {list(geometries.columns)}"
        )

    benchmark_norm = normalized_identifier_series(
        benchmark[benchmark_id_column],
        f"benchmark column {benchmark_id_column!r}",
    )
    geometry_norm = normalized_identifier_series(
        geometries[geometry_id_column],
        f"geometry column {geometry_id_column!r}",
    )
    validate_unique_identifiers(benchmark_norm, "Benchmark identifiers")
    validate_unique_identifiers(geometry_norm, "Geometry identifiers")

    geometry_lookup = geometries.copy()
    geometry_lookup["__normalized_id"] = geometry_norm.to_numpy()
    geometry_lookup = geometry_lookup.set_index("__normalized_id", drop=False)

    missing = sorted(set(benchmark_norm.astype(str)) - set(geometry_norm.astype(str)))
    if missing:
        raise TerrainProcessingError(
            f"Identifier mismatch: {len(missing)} benchmark identifiers have no geometry. "
            f"Examples: {missing[:10]}"
        )

    benchmark_aligned = benchmark.copy().reset_index(drop=True)
    benchmark_aligned["__normalized_id"] = benchmark_norm.reset_index(drop=True)
    selected_geometry = geometry_lookup.loc[
        benchmark_aligned["__normalized_id"].astype(str).tolist()
    ].copy()
    selected_geometry = selected_geometry.reset_index(drop=True)

    if selected_geometry.crs is None:
        raise TerrainProcessingError("The tract geometry file has no CRS.")
    if selected_geometry.geometry.isna().any():
        count = int(selected_geometry.geometry.isna().sum())
        raise TerrainProcessingError(f"The selected tract set contains {count} null geometries.")
    if selected_geometry.geometry.is_empty.any():
        count = int(selected_geometry.geometry.is_empty.sum())
        raise TerrainProcessingError(f"The selected tract set contains {count} empty geometries.")
    if (~selected_geometry.geometry.is_valid).any():
        invalid_ids = benchmark_aligned.loc[
            ~selected_geometry.geometry.is_valid.to_numpy(), benchmark_id_column
        ].astype(str).tolist()
        raise TerrainProcessingError(
            "The selected tract set contains invalid geometries. Stage 3 does not "
            f"repair them silently. Identifiers: {invalid_ids[:20]}"
        )

    benchmark_id_values = benchmark_aligned[benchmark_id_column].astype("string")
    metadata = pd.DataFrame(index=benchmark_aligned.index)
    metadata[benchmark_id_column] = benchmark_id_values
    metadata["benchmark_tract_id"] = benchmark_id_values
    metadata["DGUID"] = choose_series(
        selected_geometry,
        benchmark_aligned,
        ["statcan_dguid", "DGUID", "dguid", "census_tract_dguid"],
        ["census_tract_dguid", "statcan_dguid", "DGUID", "dguid"],
    )
    metadata["CTUID"] = choose_series(
        selected_geometry,
        benchmark_aligned,
        ["CTUID", "ctuid", geometry_id_column, "unit_id"],
        ["CTUID", "ctuid", "census_tract_unit_id", "unit_id", benchmark_id_column],
    )
    metadata["tract_name"] = choose_series(
        selected_geometry,
        benchmark_aligned,
        ["unit_name", "CTNAME", "ctname", "tract_name", "name"],
        ["unit_name", "CTNAME", "ctname", "tract_name", "name"],
    )
    return benchmark_aligned, selected_geometry, metadata


def find_positive_area_overlaps(geometries: gpd.GeoDataFrame, limit: int = 20) -> list[dict[str, Any]]:
    """Report positive-area overlaps that would make pixel assignment ambiguous."""
    findings: list[dict[str, Any]] = []
    spatial_index = geometries.sindex
    for left_index, left_geometry in enumerate(geometries.geometry):
        candidates = spatial_index.query(left_geometry, predicate="intersects")
        for right_index in candidates:
            right_index = int(right_index)
            if right_index <= left_index:
                continue
            intersection = left_geometry.intersection(geometries.geometry.iloc[right_index])
            if not intersection.is_empty and float(intersection.area) > 1e-6:
                findings.append(
                    {
                        "left_index": left_index,
                        "right_index": right_index,
                        "overlap_area_crs_units2": float(intersection.area),
                    }
                )
                if len(findings) >= limit:
                    return findings
    return findings


def parse_json_object(value: Any, context: str) -> dict[str, Any]:
    if value is None or pd.isna(value):
        return {}
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as error:
        raise TerrainProcessingError(f"Invalid JSON in {context}: {error}") from error
    if not isinstance(parsed, dict):
        raise TerrainProcessingError(f"Expected a JSON object in {context}.")
    return parsed


def summary_value(audit: pd.DataFrame, record_type: str, field_name: str) -> Any:
    rows = audit.loc[
        (audit["section"] == "summary")
        & (audit["record_type"] == record_type)
        & (audit["field"] == field_name),
        "value",
    ]
    if len(rows) != 1:
        raise TerrainProcessingError(
            f"Acquisition audit must contain one summary value for "
            f"{record_type}.{field_name}; found {len(rows)}."
        )
    return rows.iloc[0]


def validate_acquisition_audit(
    path: Path,
    expected_tract_count: int,
) -> dict[str, Any]:
    audit = pd.read_csv(path)
    required_columns = {"section", "record_type", "item", "field", "value", "status", "details_json"}
    missing_columns = sorted(required_columns - set(audit.columns))
    if missing_columns:
        raise TerrainProcessingError(
            f"Acquisition audit is missing columns: {missing_columns}"
        )

    benchmark_unique = int(float(summary_value(audit, "identifier_alignment", "benchmark_unique_tracts")))
    matched_geometry = int(float(summary_value(audit, "identifier_alignment", "matched_geometry_count")))
    missing_geometry = int(float(summary_value(audit, "identifier_alignment", "missing_geometry_count")))
    selected_count = int(float(summary_value(audit, "download", "selected_count")))
    downloaded_count = int(float(summary_value(audit, "download", "downloaded_or_existing_count")))
    failed_count = int(float(summary_value(audit, "download", "failed_count")))
    minimum_plan_coverage = float(summary_value(audit, "tile_selection", "minimum_tract_coverage_fraction"))

    if benchmark_unique != expected_tract_count:
        raise TerrainProcessingError(
            f"The acquisition audit covers {benchmark_unique} tracts, but the current "
            f"benchmark contains {expected_tract_count}."
        )
    if matched_geometry != expected_tract_count or missing_geometry != 0:
        raise TerrainProcessingError(
            "The acquisition audit does not confirm complete benchmark-to-geometry alignment."
        )
    if selected_count <= 0 or downloaded_count != selected_count or failed_count != 0:
        raise TerrainProcessingError(
            "The acquisition audit does not confirm that every selected MNT raster "
            "download passed."
        )

    mnt_rows = audit.loc[
        (audit["section"] == "mnt")
        & (audit["record_type"] == "selected_tile")
        & (audit["status"] == "selected")
    ]
    if len(mnt_rows) != selected_count:
        raise TerrainProcessingError(
            f"Audit summary reports {selected_count} selected rasters, but "
            f"{len(mnt_rows)} selected-tile rows were found."
        )

    tile_metadata = [
        parse_json_object(value, f"selected MNT tile {item}")
        for value, item in zip(mnt_rows["details_json"], mnt_rows["item"])
    ]
    selected_names = [str(item) for item in mnt_rows["item"]]
    units = sorted({str(item.get("UNITE_HAUTEUR", "")).strip() for item in tile_metadata})
    vertical_references = sorted(
        {str(item.get("SYSREF_ALTIMETRIQUE", "")).strip() for item in tile_metadata}
    )
    resolutions = sorted({str(item.get("RESOLUTION", "")).strip() for item in tile_metadata})
    projects = sorted({str(item.get("PROJET", "")).strip() for item in tile_metadata})
    epsg_codes = sorted({str(item.get("CODE_EPSG", "")).strip() for item in tile_metadata})

    normalized_units = {unit.casefold().replace("è", "e") for unit in units}
    accepted_units = {"metre", "meter", "meters", "metres", "m"}
    if not normalized_units or not normalized_units.issubset(accepted_units):
        raise TerrainProcessingError(
            "Elevation units are not unambiguously metres in the acquisition audit: "
            f"{units}. Slope percent thresholds cannot be applied safely."
        )

    return {
        "selected_tile_names": selected_names,
        "selected_tile_count": selected_count,
        "minimum_planned_footprint_coverage": minimum_plan_coverage,
        "elevation_units": units,
        "vertical_references": vertical_references,
        "resolutions": resolutions,
        "projects": projects,
        "epsg_codes": epsg_codes,
    }


def discover_selected_rasters(
    directory: Path,
    selected_tile_names: Sequence[str],
    recursive: bool,
) -> tuple[list[Path], list[Path]]:
    iterator: Iterable[Path] = directory.rglob("*") if recursive else directory.glob("*")
    all_rasters = sorted(
        path.resolve()
        for path in iterator
        if path.is_file() and path.suffix.lower() in RASTER_EXTENSIONS
    )
    if not all_rasters:
        raise TerrainProcessingError(f"No GeoTIFF rasters were found in {directory}")

    selected_lookup = {name.casefold(): name for name in selected_tile_names}
    matched: dict[str, Path] = {}
    extras: list[Path] = []
    for path in all_rasters:
        key = path.stem.casefold()
        if key in selected_lookup:
            canonical_name = selected_lookup[key]
            if canonical_name in matched:
                raise TerrainProcessingError(
                    f"Multiple raster files match selected tile {canonical_name}: "
                    f"{matched[canonical_name]} and {path}"
                )
            matched[canonical_name] = path
        else:
            extras.append(path)

    missing = [name for name in selected_tile_names if name not in matched]
    if missing:
        raise TerrainProcessingError(
            f"Missing {len(missing)} selected MNT raster files. Examples: {missing[:10]}"
        )
    ordered = [matched[name] for name in selected_tile_names]
    return ordered, extras


def nearly_equal(left: float, right: float, tolerance: float = 1e-9) -> bool:
    scale = max(1.0, abs(left), abs(right))
    return abs(left - right) <= tolerance * scale


def validate_open_rasters(sources: Sequence[RasterSource]) -> tuple[CRS, Affine, float, float]:
    if not sources:
        raise TerrainProcessingError("No MNT rasters were opened.")
    reference = sources[0].dataset
    if reference.crs is None:
        raise TerrainProcessingError(f"Raster has no CRS: {sources[0].path}")
    if reference.count != 1:
        raise TerrainProcessingError(
            f"Expected one MNT band, found {reference.count}: {sources[0].path}"
        )
    reference_crs = reference.crs
    reference_transform = reference.transform
    if not nearly_equal(reference_transform.b, 0.0) or not nearly_equal(reference_transform.d, 0.0):
        raise TerrainProcessingError("Rotated or sheared MNT grids are not supported.")
    resolution_x = float(reference_transform.a)
    resolution_y = float(-reference_transform.e)
    if resolution_x <= 0 or resolution_y <= 0:
        raise TerrainProcessingError("MNT pixel resolution must be positive.")

    for source in sources:
        dataset = source.dataset
        if dataset.crs is None:
            raise TerrainProcessingError(f"Raster has no CRS: {source.path}")
        if dataset.crs != reference_crs:
            raise TerrainProcessingError(
                f"CRS mismatch between MNT rasters: {sources[0].path} uses "
                f"{reference_crs}, while {source.path} uses {dataset.crs}."
            )
        if dataset.count != 1:
            raise TerrainProcessingError(
                f"Expected one band, found {dataset.count}: {source.path}"
            )
        transform = dataset.transform
        if not nearly_equal(transform.b, 0.0) or not nearly_equal(transform.d, 0.0):
            raise TerrainProcessingError(f"Rotated/sheared raster is unsupported: {source.path}")
        if not nearly_equal(float(transform.a), resolution_x) or not nearly_equal(
            float(-transform.e), resolution_y
        ):
            raise TerrainProcessingError(
                f"Pixel-resolution mismatch in {source.path}: "
                f"({transform.a}, {-transform.e}) versus ({resolution_x}, {resolution_y})."
            )
        horizontal_offset = (float(transform.c) - float(reference_transform.c)) / resolution_x
        vertical_offset = (float(reference_transform.f) - float(transform.f)) / resolution_y
        if not nearly_equal(horizontal_offset, round(horizontal_offset), 1e-8) or not nearly_equal(
            vertical_offset, round(vertical_offset), 1e-8
        ):
            raise TerrainProcessingError(
                f"Raster grid is not pixel-aligned with the reference grid: {source.path}"
            )
    return reference_crs, reference_transform, resolution_x, resolution_y


def aligned_window_for_bounds(bounds: tuple[float, float, float, float], transform: Affine) -> Window:
    left, bottom, right, top = bounds
    resolution_x = float(transform.a)
    resolution_y = float(-transform.e)
    col_start = math.floor((left - float(transform.c)) / resolution_x)
    col_stop = math.ceil((right - float(transform.c)) / resolution_x)
    row_start = math.floor((float(transform.f) - top) / resolution_y)
    row_stop = math.ceil((float(transform.f) - bottom) / resolution_y)
    return Window(
        col_off=col_start,
        row_off=row_start,
        width=max(0, col_stop - col_start),
        height=max(0, row_stop - row_start),
    )


def iter_core_windows(global_window: Window, chunk_size: int) -> Iterator[Window]:
    row_start = int(global_window.row_off)
    row_stop = row_start + int(global_window.height)
    col_start = int(global_window.col_off)
    col_stop = col_start + int(global_window.width)
    for row in range(row_start, row_stop, chunk_size):
        height = min(chunk_size, row_stop - row)
        for column in range(col_start, col_stop, chunk_size):
            width = min(chunk_size, col_stop - column)
            yield Window(column, row, width, height)


def intersects_bounds(
    left_bounds: tuple[float, float, float, float],
    right_bounds: tuple[float, float, float, float],
) -> bool:
    left_a, bottom_a, right_a, top_a = left_bounds
    left_b, bottom_b, right_b, top_b = right_bounds
    return not (
        right_a <= left_b
        or right_b <= left_a
        or top_a <= bottom_b
        or top_b <= bottom_a
    )


def read_aligned_mosaic(
    sources: Sequence[RasterSource],
    destination_window: Window,
    reference_transform: Affine,
) -> tuple[np.ndarray, set[str]]:
    height = int(destination_window.height)
    width = int(destination_window.width)
    destination = np.full((height, width), np.nan, dtype=np.float32)
    destination_transform = window_transform(destination_window, reference_transform)
    destination_bounds = window_bounds(destination_window, reference_transform)
    resolution_x = float(reference_transform.a)
    resolution_y = float(-reference_transform.e)
    contributors: set[str] = set()

    for source in sources:
        source_bounds = tuple(source.dataset.bounds)
        if not intersects_bounds(destination_bounds, source_bounds):
            continue

        left = max(destination_bounds[0], source_bounds[0])
        bottom = max(destination_bounds[1], source_bounds[1])
        right = min(destination_bounds[2], source_bounds[2])
        top = min(destination_bounds[3], source_bounds[3])
        if right <= left or top <= bottom:
            continue

        source_transform = source.dataset.transform
        source_col_start = int(round((left - float(source_transform.c)) / resolution_x))
        source_col_stop = int(round((right - float(source_transform.c)) / resolution_x))
        source_row_start = int(round((float(source_transform.f) - top) / resolution_y))
        source_row_stop = int(round((float(source_transform.f) - bottom) / resolution_y))

        destination_col_start = int(round((left - float(destination_transform.c)) / resolution_x))
        destination_col_stop = int(round((right - float(destination_transform.c)) / resolution_x))
        destination_row_start = int(round((float(destination_transform.f) - top) / resolution_y))
        destination_row_stop = int(round((float(destination_transform.f) - bottom) / resolution_y))

        source_col_start = max(0, source_col_start)
        source_row_start = max(0, source_row_start)
        source_col_stop = min(source.dataset.width, source_col_stop)
        source_row_stop = min(source.dataset.height, source_row_stop)
        destination_col_start = max(0, destination_col_start)
        destination_row_start = max(0, destination_row_start)
        destination_col_stop = min(width, destination_col_stop)
        destination_row_stop = min(height, destination_row_stop)

        copy_width = min(
            source_col_stop - source_col_start,
            destination_col_stop - destination_col_start,
        )
        copy_height = min(
            source_row_stop - source_row_start,
            destination_row_stop - destination_row_start,
        )
        if copy_width <= 0 or copy_height <= 0:
            continue

        source_window = Window(
            source_col_start,
            source_row_start,
            copy_width,
            copy_height,
        )
        data = source.dataset.read(1, window=source_window, masked=True, out_dtype="float32")
        source.window_read_count += 1
        source.pixels_read += int(data.size)

        values = np.asarray(data.filled(np.nan), dtype=np.float32)
        valid = ~np.ma.getmaskarray(data) & np.isfinite(values)
        if source.dataset.nodata is not None:
            valid &= values != np.float32(source.dataset.nodata)
        source.valid_pixels_read += int(valid.sum())

        destination_slice = destination[
            destination_row_start : destination_row_start + copy_height,
            destination_col_start : destination_col_start + copy_width,
        ]
        fill_mask = valid[:copy_height, :copy_width] & ~np.isfinite(destination_slice)
        if fill_mask.any():
            destination_slice[fill_mask] = values[:copy_height, :copy_width][fill_mask]
            contributors.add(source.path.name)
            source.chunks_contributed += 1

    return destination, contributors


def horn_slope_percent(
    elevation_with_halo: np.ndarray,
    pixel_size_x: float,
    pixel_size_y: float,
) -> np.ndarray:
    if elevation_with_halo.shape[0] < 3 or elevation_with_halo.shape[1] < 3:
        return np.empty((0, 0), dtype=np.float32)

    z1 = elevation_with_halo[:-2, :-2]
    z2 = elevation_with_halo[:-2, 1:-1]
    z3 = elevation_with_halo[:-2, 2:]
    z4 = elevation_with_halo[1:-1, :-2]
    z5 = elevation_with_halo[1:-1, 1:-1]
    z6 = elevation_with_halo[1:-1, 2:]
    z7 = elevation_with_halo[2:, :-2]
    z8 = elevation_with_halo[2:, 1:-1]
    z9 = elevation_with_halo[2:, 2:]
    valid = (
        np.isfinite(z1)
        & np.isfinite(z2)
        & np.isfinite(z3)
        & np.isfinite(z4)
        & np.isfinite(z5)
        & np.isfinite(z6)
        & np.isfinite(z7)
        & np.isfinite(z8)
        & np.isfinite(z9)
    )
    result = np.full(z5.shape, np.nan, dtype=np.float32)
    if not valid.any():
        return result

    dz_dx = (
        (z3[valid] + 2.0 * z6[valid] + z9[valid])
        - (z1[valid] + 2.0 * z4[valid] + z7[valid])
    ) / (8.0 * pixel_size_x)
    dz_dy = (
        (z7[valid] + 2.0 * z8[valid] + z9[valid])
        - (z1[valid] + 2.0 * z2[valid] + z3[valid])
    ) / (8.0 * pixel_size_y)
    result[valid] = (100.0 * np.hypot(dz_dx, dz_dy)).astype(np.float32)
    return result


def append_values_by_label(
    labels: np.ndarray,
    values: np.ndarray,
    accumulators: Sequence[TractAccumulator],
    attribute: str,
) -> None:
    valid = (labels > 0) & np.isfinite(values)
    if not valid.any():
        return
    active_labels = np.unique(labels[valid])
    for label in active_labels:
        index = int(label) - 1
        selected_values = values[valid & (labels == label)]
        spool = getattr(accumulators[index], attribute)
        spool.add(selected_values)
        if attribute == "slope":
            accumulators[index].flat_below_1_count += int(
                np.count_nonzero(selected_values < FLAT_THRESHOLDS_PERCENT[0])
            )
            accumulators[index].flat_below_2_count += int(
                np.count_nonzero(selected_values < FLAT_THRESHOLDS_PERCENT[1])
            )


def exact_distribution_statistics(values: np.ndarray) -> dict[str, float | int | None]:
    if values.size == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "p10": None,
            "p90": None,
            "maximum": None,
            "std": None,
        }
    percentiles = np.percentile(values, [10.0, 50.0, 90.0], method="linear")
    return {
        "count": int(values.size),
        "mean": float(np.mean(values, dtype=np.float64)),
        "median": float(percentiles[1]),
        "minimum": float(np.min(values)),
        "p10": float(percentiles[0]),
        "p90": float(percentiles[2]),
        "maximum": float(np.max(values)),
        "std": float(np.std(values, dtype=np.float64, ddof=0)),
    }


def finalise_tract(
    accumulator: TractAccumulator,
    metadata_row: Mapping[str, Any],
    benchmark_id_column: str,
    minimum_elevation_coverage: float,
    minimum_slope_coverage: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    elevation_values = accumulator.elevation.as_array()
    slope_values = accumulator.slope.as_array()
    elevation_stats = exact_distribution_statistics(elevation_values)
    slope_stats = exact_distribution_statistics(slope_values)

    expected = int(accumulator.expected_pixel_count)
    elevation_count = int(elevation_stats["count"] or 0)
    slope_count = int(slope_stats["count"] or 0)
    elevation_coverage = elevation_count / expected if expected else math.nan
    slope_coverage = slope_count / expected if expected else math.nan

    slope_p10 = slope_stats["p10"]
    slope_p90 = slope_stats["p90"]
    elevation_p10 = elevation_stats["p10"]
    elevation_p90 = elevation_stats["p90"]

    result: dict[str, Any] = {
        benchmark_id_column: metadata_row.get(benchmark_id_column),
        "benchmark_tract_id": metadata_row.get("benchmark_tract_id"),
        "DGUID": metadata_row.get("DGUID"),
        "CTUID": metadata_row.get("CTUID"),
        "tract_name": metadata_row.get("tract_name"),
        "elevation_mean_m": elevation_stats["mean"],
        "elevation_median_m": elevation_stats["median"],
        "elevation_min_m": elevation_stats["minimum"],
        "elevation_p10_m": elevation_p10,
        "elevation_p90_m": elevation_p90,
        "elevation_std_m": elevation_stats["std"],
        "elevation_relief_p90_p10_m": (
            float(elevation_p90) - float(elevation_p10)
            if elevation_p90 is not None and elevation_p10 is not None
            else None
        ),
        "slope_mean": slope_stats["mean"],
        "slope_median": slope_stats["median"],
        "slope_p10": slope_p10,
        "slope_p90": slope_p90,
        "slope_max": slope_stats["maximum"],
        "flat_fraction_below_1pct": (
            accumulator.flat_below_1_count / slope_count if slope_count else None
        ),
        "flat_fraction_below_2pct": (
            accumulator.flat_below_2_count / slope_count if slope_count else None
        ),
        "valid_elevation_pixel_count": elevation_count,
        "valid_slope_pixel_count": slope_count,
        "elevation_coverage_fraction": elevation_coverage,
        "slope_coverage_fraction": slope_coverage,
    }
    coverage_status = "pass"
    reasons: list[str] = []
    if expected == 0:
        coverage_status = "error"
        reasons.append("no_expected_pixels")
    if not math.isfinite(elevation_coverage) or elevation_coverage < minimum_elevation_coverage:
        coverage_status = "warning" if coverage_status != "error" else coverage_status
        reasons.append("low_elevation_coverage")
    if not math.isfinite(slope_coverage) or slope_coverage < minimum_slope_coverage:
        coverage_status = "warning" if coverage_status != "error" else coverage_status
        reasons.append("low_slope_coverage")

    coverage = {
        benchmark_id_column: metadata_row.get(benchmark_id_column),
        "benchmark_tract_id": metadata_row.get("benchmark_tract_id"),
        "DGUID": metadata_row.get("DGUID"),
        "CTUID": metadata_row.get("CTUID"),
        "tract_name": metadata_row.get("tract_name"),
        "expected_pixel_count": expected,
        "valid_elevation_pixel_count": elevation_count,
        "valid_slope_pixel_count": slope_count,
        "elevation_coverage_fraction": elevation_coverage,
        "slope_coverage_fraction": slope_coverage,
        "coverage_status": coverage_status,
        "coverage_reasons": "|".join(reasons),
        "source_tile_count": len(accumulator.raster_names),
        "source_tiles": "|".join(sorted(accumulator.raster_names)),
    }
    accumulator.elevation.cleanup()
    accumulator.slope.cleanup()
    return result, coverage


def create_missingness_report(features: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total = len(features)
    for column in features.columns:
        series = features[column]
        missing_count = int(series.isna().sum())
        infinite_count = 0
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            infinite_count = int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum())
        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "row_count": total,
                "missing_count": missing_count,
                "missing_fraction": missing_count / total if total else math.nan,
                "infinite_count": infinite_count,
            }
        )
    return pd.DataFrame(rows)


def create_extreme_values_report(
    features: pd.DataFrame,
    benchmark_id_column: str,
    extreme_count: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feature in FEATURE_COLUMNS:
        if feature not in features.columns:
            continue
        valid = features.loc[features[feature].notna()].copy()
        if valid.empty:
            continue
        for direction, selected in (
            ("lowest", valid.nsmallest(extreme_count, feature)),
            ("highest", valid.nlargest(extreme_count, feature)),
        ):
            for rank, (_, row) in enumerate(selected.iterrows(), start=1):
                rows.append(
                    {
                        "feature": feature,
                        "direction": direction,
                        "rank": rank,
                        benchmark_id_column: row[benchmark_id_column],
                        "benchmark_tract_id": row["benchmark_tract_id"],
                        "DGUID": row["DGUID"],
                        "CTUID": row["CTUID"],
                        "tract_name": row["tract_name"],
                        "value": row[feature],
                    }
                )
    return pd.DataFrame(rows)



def create_consolidated_audit(
    *,
    features: pd.DataFrame,
    coverage: pd.DataFrame,
    missingness: pd.DataFrame,
    extremes: pd.DataFrame,
    tile_manifest: pd.DataFrame,
    metadata: Mapping[str, Any],
    benchmark_id_column: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(
        section: str,
        record_type: str,
        item: Any,
        field_name: str,
        value: Any,
        status: str = "",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        rows.append(
            {
                "section": section,
                "record_type": record_type,
                "item": item,
                "field": field_name,
                "value": value,
                "status": status,
                "details_json": json.dumps(
                    json_ready(dict(details or {})),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )

    summary_values = {
        "output_tract_count": len(features),
        "unique_benchmark_ids": features[benchmark_id_column].nunique(),
        "duplicate_benchmark_ids": int(features[benchmark_id_column].duplicated().sum()),
        "missing_elevation_rows": int(features["elevation_mean_m"].isna().sum()),
        "missing_slope_rows": int(features["slope_mean"].isna().sum()),
        "minimum_elevation_coverage_fraction": float(
            coverage["elevation_coverage_fraction"].min()
        ),
        "minimum_slope_coverage_fraction": float(
            coverage["slope_coverage_fraction"].min()
        ),
        "coverage_pass_count": int((coverage["coverage_status"] == "pass").sum()),
        "coverage_warning_count": int((coverage["coverage_status"] == "warning").sum()),
        "coverage_error_count": int((coverage["coverage_status"] == "error").sum()),
        "raster_count": metadata["raster_count"],
        "raster_crs": metadata["raster_crs"],
        "pixel_size_x": metadata["pixel_size_x"],
        "pixel_size_y": metadata["pixel_size_y"],
        "slope_units": "percent rise",
        "flat_thresholds_percent": list(FLAT_THRESHOLDS_PERCENT),
        "imputation_performed": False,
    }
    for field_name, value in summary_values.items():
        add("summary", "processing_summary", "terrain_processing", field_name, value)

    for _, row in coverage.iterrows():
        add(
            "coverage",
            "tract_coverage",
            row[benchmark_id_column],
            "coverage_status",
            row["coverage_status"],
            str(row["coverage_status"]),
            row.to_dict(),
        )

    for _, row in missingness.iterrows():
        status = "pass" if int(row["missing_count"]) == 0 else "review"
        add(
            "missingness",
            "column_missingness",
            row["column"],
            "missing_count",
            row["missing_count"],
            status,
            row.to_dict(),
        )

    for _, row in extremes.iterrows():
        add(
            "extremes",
            "extreme_value",
            row[benchmark_id_column],
            str(row["feature"]),
            row["value"],
            str(row["direction"]),
            row.to_dict(),
        )

    for _, row in tile_manifest.iterrows():
        add(
            "raster",
            "tile_processing_manifest",
            row["tile_name"],
            "processing_status",
            "processed",
            "pass",
            row.to_dict(),
        )

    add(
        "conclusion",
        "next_step",
        "pipeline",
        "next_step",
        (
            "Review coverage, missingness, and extreme-value records. If they pass, "
            "join the Parquet feature table to the benchmark by the preserved "
            "benchmark tract identifier."
        ),
        "ready_for_review",
    )
    return pd.DataFrame(rows)

def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def create_tile_manifest(sources: Sequence[RasterSource]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for source in sources:
        dataset = source.dataset
        rows.append(
            {
                "tile_name": source.path.stem,
                "path": str(source.path),
                "file_size_bytes": source.path.stat().st_size,
                "sha256": sha256_file(source.path),
                "crs": dataset.crs.to_string() if dataset.crs else None,
                "epsg": dataset.crs.to_epsg() if dataset.crs else None,
                "width": dataset.width,
                "height": dataset.height,
                "band_count": dataset.count,
                "dtype": dataset.dtypes[0],
                "nodata": dataset.nodata,
                "pixel_size_x": dataset.transform.a,
                "pixel_size_y": -dataset.transform.e,
                "left": dataset.bounds.left,
                "bottom": dataset.bounds.bottom,
                "right": dataset.bounds.right,
                "top": dataset.bounds.top,
                "window_read_count": source.window_read_count,
                "pixels_read": source.pixels_read,
                "valid_pixels_read": source.valid_pixels_read,
                "chunks_contributed": source.chunks_contributed,
            }
        )
    return pd.DataFrame(rows)


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item) for item in value]
    return value


def write_processing_report(
    path: Path,
    *,
    metadata: Mapping[str, Any],
    features: pd.DataFrame,
    coverage: pd.DataFrame,
    benchmark_id_column: str,
) -> None:
    elevation_missing = int(features["elevation_mean_m"].isna().sum())
    slope_missing = int(features["slope_mean"].isna().sum())
    coverage_counts = coverage["coverage_status"].value_counts(dropna=False).to_dict()
    minimum_elevation_coverage = float(coverage["elevation_coverage_fraction"].min())
    minimum_slope_coverage = float(coverage["slope_coverage_fraction"].min())
    lines = [
        "# Montréal tract LiDAR terrain processing report",
        "",
        f"Script: `{SCRIPT_NAME}` version `{SCRIPT_VERSION}`",
        "",
        "## Result",
        "",
        f"- Output tracts: **{len(features)}**",
        f"- Unique `{benchmark_id_column}` values: **{features[benchmark_id_column].nunique()}**",
        f"- Missing elevation feature rows: **{elevation_missing}**",
        f"- Missing slope feature rows: **{slope_missing}**",
        f"- Minimum elevation coverage fraction: **{minimum_elevation_coverage:.6f}**",
        f"- Minimum slope coverage fraction: **{minimum_slope_coverage:.6f}**",
        f"- Coverage statuses: `{json.dumps(coverage_counts, sort_keys=True)}`",
        "",
        "## Methods",
        "",
        "- Elevation values are the valid MNT pixels whose centres fall inside each tract.",
        "- Negative elevations are preserved as valid measurements; only raster NoData/non-finite values are excluded.",
        "- Slope is derived from the MNT with the Horn 3×3 finite-difference method.",
        "- Slope statistics are expressed as **percent rise**.",
        "- Flat-terrain fractions use verified thresholds of **<1%** and **<2%** slope.",
        "- Quantiles are exact NumPy linear percentiles over valid pixels, not sampled approximations.",
        "- Rasterization uses pixel-centre assignment unless `--all-touched` was supplied.",
        "- No missing terrain value is imputed and no tract is removed.",
        "",
        "## Provenance",
        "",
        f"- MNT tiles: **{metadata['raster_count']}**",
        f"- Raster CRS: `{metadata['raster_crs']}`",
        f"- Raster resolution: `{metadata['pixel_size_x']} × {metadata['pixel_size_y']}` metres",
        f"- Elevation units from acquisition audit: `{metadata['acquisition']['elevation_units']}`",
        f"- Vertical reference from acquisition audit: `{metadata['acquisition']['vertical_references']}`",
        f"- Source project(s): `{metadata['acquisition']['projects']}`",
        "",
        "## Next step",
        "",
        "Review `missingness_report.csv`, `coverage_report.csv`, and `extreme_values_report.csv`. "
        "After those audits pass, join the Parquet terrain table to the benchmark by the preserved benchmark tract identifier. "
        "This script does not train or rerun the benchmark.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def ensure_output_targets(output_dir: Path, overwrite: bool) -> dict[str, Path]:
    paths = {
        "parquet": output_dir / "montreal_tract_lidar_terrain_features.parquet",
        "csv": output_dir / "montreal_tract_lidar_terrain_features.csv",
        "missingness": output_dir / "missingness_report.csv",
        "coverage": output_dir / "coverage_report.csv",
        "extremes": output_dir / "extreme_values_report.csv",
        "manifest": output_dir / "tile_processing_manifest.csv",
        "metadata": output_dir / "processing_metadata.json",
        "report": output_dir / "processing_report.md",
        "audit": output_dir / "terrain_processing_audit.csv",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise TerrainProcessingError(
            "Final output files already exist. Re-run with --overwrite to replace them: "
            + ", ".join(str(path) for path in existing)
        )
    if overwrite:
        for path in existing:
            path.unlink()
    return paths


def main() -> int:
    started_at = utc_now_iso()
    start_time = time.monotonic()
    args = parse_arguments()

    if args.chunk_size < 64:
        raise TerrainProcessingError("--chunk-size must be at least 64 pixels.")
    if args.spool_memory_limit_values < 1:
        raise TerrainProcessingError("--spool-memory-limit-values must be positive.")
    for name in ("minimum_elevation_coverage", "minimum_slope_coverage"):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            raise TerrainProcessingError(f"--{name.replace('_', '-')} must lie in [0, 1].")
    if args.extreme_count < 1:
        raise TerrainProcessingError("--extreme-count must be positive.")

    benchmark_path = require_existing_nonempty_file(args.benchmark_table, "benchmark table")
    geometry_path = require_existing_nonempty_file(args.tract_geometries, "tract geometry file")
    acquisition_audit_path = require_existing_nonempty_file(
        args.acquisition_audit, "acquisition audit"
    )
    mnt_directory = require_directory(args.mnt_directory, "MNT directory")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = ensure_output_targets(output_dir, args.overwrite)
    temp_dir = output_dir / ".terrain_processing_tmp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=False)

    print(f"Running {SCRIPT_NAME} v{SCRIPT_VERSION}", flush=True)
    print("Loading and aligning benchmark tracts...", flush=True)
    benchmark = read_table(benchmark_path)
    geometries = read_geometries(geometry_path, args.tract_layer)
    benchmark_aligned, selected_geometry, tract_metadata = align_benchmark_and_geometries(
        benchmark,
        geometries,
        args.benchmark_id_column,
        args.geometry_id_column,
    )
    tract_count = len(benchmark_aligned)
    if tract_count == 0:
        raise TerrainProcessingError("The benchmark table contains no tracts.")

    overlaps = find_positive_area_overlaps(selected_geometry)
    if overlaps:
        raise TerrainProcessingError(
            "Selected tract polygons have positive-area overlaps, making pixel assignment "
            f"ambiguous. First examples: {overlaps[:5]}"
        )

    acquisition = validate_acquisition_audit(acquisition_audit_path, tract_count)
    raster_paths, extra_rasters = discover_selected_rasters(
        mnt_directory,
        acquisition["selected_tile_names"],
        args.recursive,
    )
    print(
        f"Validated {tract_count} tracts and {len(raster_paths)} selected MNT rasters.",
        flush=True,
    )

    accumulators: list[TractAccumulator] = []
    for normalized_id in benchmark_aligned["__normalized_id"].astype(str):
        accumulators.append(
            TractAccumulator(
                tract_id=normalized_id,
                elevation=ValueSpool(
                    name=f"{normalized_id}_elevation",
                    temp_dir=temp_dir,
                    memory_limit_values=args.spool_memory_limit_values,
                ),
                slope=ValueSpool(
                    name=f"{normalized_id}_slope",
                    temp_dir=temp_dir,
                    memory_limit_values=args.spool_memory_limit_values,
                ),
            )
        )

    total_core_windows = 0
    processed_core_windows = 0
    skipped_core_windows = 0
    total_expected_pixels = 0

    try:
        with ExitStack() as stack:
            sources: list[RasterSource] = []
            for raster_path in raster_paths:
                dataset = stack.enter_context(rasterio.open(raster_path, sharing=False))
                sources.append(
                    RasterSource(
                        path=raster_path,
                        dataset=dataset,
                        bounds_geometry=box(*dataset.bounds),
                    )
                )

            raster_crs, reference_transform, pixel_size_x, pixel_size_y = validate_open_rasters(
                sources
            )
            tracts_raster_crs = selected_geometry.to_crs(raster_crs).reset_index(drop=True)
            spatial_index = tracts_raster_crs.sindex
            for tract_index, tract_geometry in enumerate(tracts_raster_crs.geometry):
                accumulators[tract_index].raster_names.update(
                    source.path.name
                    for source in sources
                    if tract_geometry.intersects(source.bounds_geometry)
                )

            raster_bounds_union = gpd.GeoSeries(
                [source.bounds_geometry for source in sources], crs=raster_crs
            ).union_all()
            study_bounds = tracts_raster_crs.geometry.union_all().bounds
            combined_bounds = (
                min(raster_bounds_union.bounds[0], study_bounds[0]),
                min(raster_bounds_union.bounds[1], study_bounds[1]),
                max(raster_bounds_union.bounds[2], study_bounds[2]),
                max(raster_bounds_union.bounds[3], study_bounds[3]),
            )
            global_window = aligned_window_for_bounds(combined_bounds, reference_transform)
            windows = list(iter_core_windows(global_window, args.chunk_size))
            total_core_windows = len(windows)
            print(
                f"Processing {total_core_windows} aligned windows; empty study-area windows are skipped.",
                flush=True,
            )

            progress_interval = max(1, total_core_windows // 100)
            for window_number, core_window in enumerate(windows, start=1):
                core_bounds = window_bounds(core_window, reference_transform)
                candidate_indices = spatial_index.query(box(*core_bounds), predicate="intersects")
                if len(candidate_indices) == 0:
                    skipped_core_windows += 1
                    continue
                candidate_indices = np.asarray(candidate_indices, dtype=int)

                halo_window = Window(
                    core_window.col_off - 1,
                    core_window.row_off - 1,
                    core_window.width + 2,
                    core_window.height + 2,
                )
                elevation_halo, contributors = read_aligned_mosaic(
                    sources,
                    halo_window,
                    reference_transform,
                )
                elevation_core = elevation_halo[1:-1, 1:-1]
                slope_core = horn_slope_percent(
                    elevation_halo,
                    pixel_size_x,
                    pixel_size_y,
                )
                core_shape = (int(core_window.height), int(core_window.width))
                core_transform = window_transform(core_window, reference_transform)

                shapes = [
                    (mapping(tracts_raster_crs.geometry.iloc[index]), int(index) + 1)
                    for index in candidate_indices
                ]
                labels = rasterize(
                    shapes,
                    out_shape=core_shape,
                    transform=core_transform,
                    fill=0,
                    all_touched=args.all_touched,
                    dtype="int32",
                )
                if not np.any(labels > 0):
                    skipped_core_windows += 1
                    continue

                label_counts = np.bincount(labels.reshape(-1), minlength=tract_count + 1)
                active_labels = np.flatnonzero(label_counts[1:]) + 1
                for label in active_labels:
                    index = int(label) - 1
                    count = int(label_counts[label])
                    accumulators[index].expected_pixel_count += count
                    total_expected_pixels += count

                append_values_by_label(labels, elevation_core, accumulators, "elevation")
                append_values_by_label(labels, slope_core, accumulators, "slope")
                processed_core_windows += 1

                if window_number % progress_interval == 0 or window_number == total_core_windows:
                    percent = 100.0 * window_number / total_core_windows
                    print(
                        f"Window progress: {window_number}/{total_core_windows} ({percent:.1f}%)",
                        flush=True,
                    )

            print("Computing exact tract statistics...", flush=True)
            feature_rows: list[dict[str, Any]] = []
            coverage_rows: list[dict[str, Any]] = []
            for index, accumulator in enumerate(accumulators):
                feature_row, coverage_row = finalise_tract(
                    accumulator,
                    tract_metadata.iloc[index].to_dict(),
                    args.benchmark_id_column,
                    args.minimum_elevation_coverage,
                    args.minimum_slope_coverage,
                )
                feature_rows.append(feature_row)
                coverage_rows.append(coverage_row)
                if (index + 1) % 50 == 0 or index + 1 == tract_count:
                    print(
                        f"Statistics progress: {index + 1}/{tract_count}",
                        flush=True,
                    )

            features = pd.DataFrame(feature_rows)
            coverage = pd.DataFrame(coverage_rows)
            tile_manifest = create_tile_manifest(sources)
            raster_crs_text = raster_crs.to_string()

        if len(features) != tract_count:
            raise TerrainProcessingError(
                f"Expected {tract_count} final rows, produced {len(features)}."
            )
        if features[args.benchmark_id_column].duplicated().any():
            raise TerrainProcessingError("Final feature table contains duplicate benchmark IDs.")
        expected_order = benchmark_aligned[args.benchmark_id_column].astype(str).tolist()
        output_order = features[args.benchmark_id_column].astype(str).tolist()
        if output_order != expected_order:
            raise TerrainProcessingError("Final feature rows do not preserve benchmark order.")

        missingness = create_missingness_report(features)
        extremes = create_extreme_values_report(
            features,
            args.benchmark_id_column,
            args.extreme_count,
        )

        try:
            features.to_parquet(output_paths["parquet"], index=False)
        except ImportError as error:
            raise TerrainProcessingError(
                "Writing the required Parquet output needs pyarrow or fastparquet. "
                "Install one in the active environment; no CSV-only substitute is "
                "published silently."
            ) from error
        features.to_csv(output_paths["csv"], index=False)
        missingness.to_csv(output_paths["missingness"], index=False)
        coverage.to_csv(output_paths["coverage"], index=False)
        extremes.to_csv(output_paths["extremes"], index=False)
        tile_manifest.to_csv(output_paths["manifest"], index=False)

        finished_at = utc_now_iso()
        elapsed_seconds = time.monotonic() - start_time
        coverage_status_counts = coverage["coverage_status"].value_counts().to_dict()
        processing_metadata = {
            "script": {
                "name": SCRIPT_NAME,
                "version": SCRIPT_VERSION,
                "python": sys.version,
                "platform": platform.platform(),
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
                "elapsed_seconds": elapsed_seconds,
            },
            "inputs": {
                "benchmark_table": str(benchmark_path),
                "tract_geometries": str(geometry_path),
                "mnt_directory": str(mnt_directory),
                "acquisition_audit": str(acquisition_audit_path),
                "benchmark_id_column": args.benchmark_id_column,
                "geometry_id_column": args.geometry_id_column,
                "tract_layer": args.tract_layer,
            },
            "acquisition": acquisition,
            "raster_count": len(raster_paths),
            "extra_rasters_ignored": [str(path) for path in extra_rasters],
            "raster_crs": raster_crs_text,
            "pixel_size_x": pixel_size_x,
            "pixel_size_y": pixel_size_y,
            "processing": {
                "tract_count": tract_count,
                "chunk_size": args.chunk_size,
                "total_core_windows": total_core_windows,
                "processed_core_windows": processed_core_windows,
                "skipped_core_windows": skipped_core_windows,
                "total_expected_tract_pixels": total_expected_pixels,
                "rasterization_all_touched": args.all_touched,
                "elevation_units": "metres",
                "elevation_negative_values_preserved": True,
                "slope_method": "Horn 3x3",
                "slope_units": "percent rise",
                "slope_z_factor": 1.0,
                "flat_thresholds_percent": list(FLAT_THRESHOLDS_PERCENT),
                "quantile_method": "numpy.percentile method=linear",
                "standard_deviation_ddof": 0,
                "imputation_performed": False,
                "geometry_repairs_performed": False,
                "minimum_elevation_coverage": args.minimum_elevation_coverage,
                "minimum_slope_coverage": args.minimum_slope_coverage,
                "coverage_status_counts": coverage_status_counts,
            },
            "outputs": {key: str(value) for key, value in output_paths.items()},
        }
        consolidated_audit = create_consolidated_audit(
            features=features,
            coverage=coverage,
            missingness=missingness,
            extremes=extremes,
            tile_manifest=tile_manifest,
            metadata=processing_metadata,
            benchmark_id_column=args.benchmark_id_column,
        )
        consolidated_audit.to_csv(output_paths["audit"], index=False)
        output_paths["metadata"].write_text(
            json.dumps(json_ready(processing_metadata), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        write_processing_report(
            output_paths["report"],
            metadata=processing_metadata,
            features=features,
            coverage=coverage,
            benchmark_id_column=args.benchmark_id_column,
        )

        print("Terrain processing completed successfully.", flush=True)
        print(f"Feature table: {output_paths['parquet']}", flush=True)
        print(f"Report: {output_paths['report']}", flush=True)
        return 0
    finally:
        for accumulator in accumulators:
            accumulator.elevation.cleanup()
            accumulator.slope.cleanup()
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TerrainProcessingError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
    except KeyboardInterrupt:
        print("Interrupted by user. No incomplete final feature table was published.", file=sys.stderr)
        raise SystemExit(130)
