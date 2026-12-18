#!/usr/bin/env python3
"""Inspect benchmark, tract geometry, and current LiDAR inputs.

This script performs read-only inspection. It never repairs geometries, drops
rows, downloads files, or computes final terrain features. It writes a bundle
of machine-readable audit artifacts and a Markdown report that determines the
next reproducible processing step.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

try:
    import rasterio
    from rasterio.enums import Resampling
except ImportError as exc:  # pragma: no cover - dependency failure is explicit
    raise SystemExit(
        "Missing dependency 'rasterio'. Install it in the active environment "
        "before running this inspection script."
    ) from exc


SCRIPT_VERSION = "1.2.1"

BENCHMARK_SUFFIXES = {".parquet", ".csv", ".feather", ".json", ".jsonl"}
GEOMETRY_SUFFIXES = {".gpkg", ".geojson", ".json", ".shp", ".parquet", ".feather"}
VECTOR_SUFFIXES = GEOMETRY_SUFFIXES
RASTER_SUFFIXES = {
    ".tif",
    ".tiff",
    ".vrt",
    ".img",
    ".jp2",
    ".asc",
    ".bil",
    ".dem",
}

EXACT_IDENTIFIER_NAMES = {
    "unit_id",
    "zone_id",
    "tract_id",
    "tractid",
    "tract_uid",
    "tractuid",
    "ctuid",
    "ct_uid",
    "dguid",
    "statcan_dguid",
    "census_tract_dguid",
    "geoid",
    "geo_uid",
    "geographic_unique_identifier",
    "census_tract_id",
    "census_tract_uid",
}

IDENTIFIER_TOKENS = (
    "dguid",
    "ctuid",
    "tract",
    "zone_id",
    "unit_id",
    "geoid",
    "geo_uid",
)

TILE_NAME_TOKENS = (
    "nom_tuile",
    "tile_name",
    "tile_id",
    "tileid",
    "name",
    "filename",
    "file_name",
)

DOWNLOAD_TOKENS = (
    "telechargement",
    "download",
    "url",
    "href",
    "link",
    "path",
    "fichier",
)

MNT_TOKENS = ("mnt", "dtm", "dem", "terrain", "elevation", "elev", "altitude")
SLOPE_TOKENS = ("slope", "pente", "inclinaison")


class InspectionError(RuntimeError):
    """Raised for a fatal, user-actionable inspection error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Issue:
    code: str
    severity: str
    message: str
    path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "path": self.path,
            "details": self.details,
        }


@dataclass
class IdentifierProfile:
    column: str
    dtype: str
    row_count: int
    null_count: int
    non_null_count: int
    unique_non_null_count: int
    duplicate_row_count: int
    duplicate_identifier_count: int
    sample_identifiers: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "dtype": self.dtype,
            "row_count": self.row_count,
            "null_count": self.null_count,
            "non_null_count": self.non_null_count,
            "unique_non_null_count": self.unique_non_null_count,
            "duplicate_row_count": self.duplicate_row_count,
            "duplicate_identifier_count": self.duplicate_identifier_count,
            "sample_identifiers": " | ".join(self.sample_identifiers),
        }


@dataclass
class IdentifierPairScore:
    benchmark_column: str
    geometry_column: str
    benchmark_unique: int
    geometry_unique: int
    overlap_count: int
    benchmark_missing_geometry: int
    geometry_absent_benchmark: int
    benchmark_coverage_fraction: float | None
    geometry_coverage_fraction: float | None
    semantic_score: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "benchmark_column": self.benchmark_column,
            "geometry_column": self.geometry_column,
            "benchmark_unique": self.benchmark_unique,
            "geometry_unique": self.geometry_unique,
            "overlap_count": self.overlap_count,
            "benchmark_missing_geometry": self.benchmark_missing_geometry,
            "geometry_absent_benchmark": self.geometry_absent_benchmark,
            "benchmark_coverage_fraction": self.benchmark_coverage_fraction,
            "geometry_coverage_fraction": self.geometry_coverage_fraction,
            "semantic_score": self.semantic_score,
        }


@dataclass
class TileIndexInspection:
    source_path: str
    layer: str
    row_count: int
    columns: list[str]
    crs: str | None
    bounds: list[float] | None
    geometry_types: dict[str, int]
    invalid_geometry_count: int
    empty_geometry_count: int
    intersects_study_area_count: int | None
    crs_mismatch_with_tracts: bool | None
    reprojected_for_intersection: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "layer": self.layer,
            "row_count": self.row_count,
            "columns": self.columns,
            "crs": self.crs,
            "bounds": self.bounds,
            "geometry_types": self.geometry_types,
            "invalid_geometry_count": self.invalid_geometry_count,
            "empty_geometry_count": self.empty_geometry_count,
            "intersects_study_area_count": self.intersects_study_area_count,
            "crs_mismatch_with_tracts": self.crs_mismatch_with_tracts,
            "reprojected_for_intersection": self.reprojected_for_intersection,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect a local benchmark table, census-tract geometries, and one "
            "or more local LiDAR sources. The script writes one consolidated CSV and "
            "does not compute final terrain features."
        )
    )
    parser.add_argument(
        "--benchmark-table",
        required=True,
        type=Path,
        help="Local benchmark table (Parquet, CSV, Feather, JSON, or JSONL).",
    )
    parser.add_argument(
        "--tract-geometries",
        required=True,
        type=Path,
        help="Local census-tract geometry file (GeoParquet, GPKG, GeoJSON, SHP, or Feather).",
    )
    parser.add_argument(
        "--lidar-source",
        required=True,
        action="append",
        type=Path,
        help=(
            "Local LiDAR source. Supply a tile-index file, a raster directory, "
            "or both by repeating --lidar-source."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory in which the single consolidated inspection CSV will be written.",
    )
    parser.add_argument(
        "--benchmark-id-column",
        default=None,
        help="Optional explicit benchmark tract identifier column.",
    )
    parser.add_argument(
        "--geometry-id-column",
        default=None,
        help="Optional explicit tract-geometry identifier column.",
    )
    parser.add_argument(
        "--tract-layer",
        default=None,
        help="Optional layer name when --tract-geometries is a multi-layer vector file.",
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recursively scan LiDAR directories (default: true).",
    )
    parser.add_argument(
        "--raster-sample-size",
        type=int,
        default=256,
        help=(
            "Maximum sampled raster width and height used for approximate min/max "
            "inspection (default: 256)."
        ),
    )
    args = parser.parse_args()

    if args.raster_sample_size < 8:
        parser.error("--raster-sample-size must be at least 8.")

    return args


def safe_resolve(path: Path) -> str:
    try:
        return str(path.expanduser().resolve(strict=False))
    except OSError:
        return str(path.expanduser().absolute())


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (Path, os.PathLike)):
        return safe_resolve(Path(value))
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: Sequence[str] | None = None) -> None:
    frame = pd.DataFrame(list(rows))
    if columns is not None:
        for column in columns:
            if column not in frame.columns:
                frame[column] = pd.Series(dtype="object")
        frame = frame[list(columns)]
    frame.to_csv(path, index=False)


def validate_required_input(path: Path, supported_suffixes: set[str], label: str) -> Path:
    expanded = path.expanduser()
    if not expanded.exists():
        raise InspectionError("missing_input", f"{label} does not exist: {expanded}")
    if not expanded.is_file():
        raise InspectionError("unsupported_file", f"{label} must be a file: {expanded}")
    if expanded.stat().st_size == 0:
        raise InspectionError("empty_file", f"{label} is empty: {expanded}")
    suffix = expanded.suffix.lower()
    if suffix not in supported_suffixes:
        raise InspectionError(
            "unsupported_file",
            f"Unsupported {label.lower()} format '{suffix}' for {expanded}. "
            f"Supported extensions: {sorted(supported_suffixes)}",
        )
    return expanded


def read_benchmark_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".csv":
            return pd.read_csv(path, low_memory=False)
        if suffix == ".feather":
            return pd.read_feather(path)
        if suffix == ".json":
            return pd.read_json(path)
        if suffix == ".jsonl":
            return pd.read_json(path, lines=True)
    except Exception as exc:
        raise InspectionError(
            "unsupported_file",
            f"Failed to read benchmark table {path}: {type(exc).__name__}: {exc}",
        ) from exc
    raise InspectionError("unsupported_file", f"Unsupported benchmark table: {path}")


def read_geometry_file(path: Path, layer: str | None = None) -> tuple[gpd.GeoDataFrame, str]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            return gpd.read_parquet(path), "GeoParquet"
        if suffix == ".feather":
            return gpd.read_feather(path), "GeoFeather"
        if suffix in {".gpkg", ".geojson", ".json", ".shp"}:
            kwargs: dict[str, Any] = {}
            if layer is not None:
                kwargs["layer"] = layer
            return gpd.read_file(path, **kwargs), suffix.lstrip(".").upper()
    except Exception as exc:
        raise InspectionError(
            "unsupported_file",
            f"Failed to read tract geometry file {path}: {type(exc).__name__}: {exc}",
        ) from exc
    raise InspectionError("unsupported_file", f"Unsupported tract geometry file: {path}")


def candidate_identifier_columns(columns: Iterable[str]) -> list[str]:
    ranked: list[tuple[int, int, str]] = []
    for position, column in enumerate(columns):
        name = str(column)
        lower = name.lower().strip()
        if lower in EXACT_IDENTIFIER_NAMES:
            score = 3
        elif any(token in lower for token in IDENTIFIER_TOKENS):
            score = 2
        elif lower.endswith("id") or lower.endswith("_id"):
            score = 1
        else:
            continue
        ranked.append((-score, position, name))
    return [name for _, _, name in sorted(ranked)]


def normalize_identifier(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace").strip()
    else:
        text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return None

    compact = "".join(text.split())

    # Normalize numeric-like tract codes without changing alphanumeric DGUIDs.
    if all(character in "+-0123456789.eE" for character in compact):
        try:
            number = Decimal(compact)
            normalized = format(number, "f")
            if "." in normalized:
                normalized = normalized.rstrip("0").rstrip(".")
            if normalized == "-0":
                normalized = "0"
            return normalized
        except (InvalidOperation, ValueError):
            pass

    return compact.upper()


def normalized_identifier_series(series: pd.Series) -> pd.Series:
    return series.map(normalize_identifier, na_action=None).astype("string")


def profile_identifier(frame: pd.DataFrame, column: str) -> IdentifierProfile:
    normalized = normalized_identifier_series(frame[column])
    non_null = normalized.dropna()
    counts = non_null.value_counts(dropna=False)
    duplicated_identifiers = counts[counts > 1]
    samples = [str(value) for value in non_null.drop_duplicates().head(10).tolist()]
    return IdentifierProfile(
        column=column,
        dtype=str(frame[column].dtype),
        row_count=len(frame),
        null_count=int(normalized.isna().sum()),
        non_null_count=int(non_null.shape[0]),
        unique_non_null_count=int(non_null.nunique(dropna=True)),
        duplicate_row_count=int(non_null.duplicated(keep=False).sum()),
        duplicate_identifier_count=int(duplicated_identifiers.shape[0]),
        sample_identifiers=samples,
    )


def schema_rows(frame: pd.DataFrame, candidate_ids: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for position, column in enumerate(frame.columns):
        series = frame[column]
        rows.append(
            {
                "position": position,
                "column": str(column),
                "dtype": str(series.dtype),
                "is_candidate_identifier": str(column) in candidate_ids,
                "null_count": int(series.isna().sum()),
                "non_null_count": int(series.notna().sum()),
            }
        )
    return rows


def semantic_identifier_family(column: str) -> str:
    lower = column.lower()
    if "dguid" in lower:
        return "dguid"
    if "ctuid" in lower or "tract" in lower:
        return "tract"
    if "zone_id" in lower or "unit_id" in lower:
        return "zone_unit"
    if "geoid" in lower or "geo_uid" in lower:
        return "geoid"
    return "generic"


def score_identifier_pairs(
    benchmark: pd.DataFrame,
    geometry: gpd.GeoDataFrame,
    benchmark_candidates: Sequence[str],
    geometry_candidates: Sequence[str],
) -> list[IdentifierPairScore]:
    benchmark_sets = {
        column: set(normalized_identifier_series(benchmark[column]).dropna().tolist())
        for column in benchmark_candidates
    }
    geometry_sets = {
        column: set(normalized_identifier_series(geometry[column]).dropna().tolist())
        for column in geometry_candidates
    }

    scores: list[IdentifierPairScore] = []
    for benchmark_column, benchmark_ids in benchmark_sets.items():
        for geometry_column, geometry_ids in geometry_sets.items():
            overlap = benchmark_ids & geometry_ids
            semantic_score = int(
                semantic_identifier_family(benchmark_column)
                == semantic_identifier_family(geometry_column)
            )
            scores.append(
                IdentifierPairScore(
                    benchmark_column=benchmark_column,
                    geometry_column=geometry_column,
                    benchmark_unique=len(benchmark_ids),
                    geometry_unique=len(geometry_ids),
                    overlap_count=len(overlap),
                    benchmark_missing_geometry=len(benchmark_ids - geometry_ids),
                    geometry_absent_benchmark=len(geometry_ids - benchmark_ids),
                    benchmark_coverage_fraction=(
                        len(overlap) / len(benchmark_ids) if benchmark_ids else None
                    ),
                    geometry_coverage_fraction=(
                        len(overlap) / len(geometry_ids) if geometry_ids else None
                    ),
                    semantic_score=semantic_score,
                )
            )
    return scores


def choose_identifier_pair(
    scores: Sequence[IdentifierPairScore],
    benchmark_override: str | None,
    geometry_override: str | None,
) -> tuple[IdentifierPairScore, bool]:
    eligible = list(scores)
    if benchmark_override is not None:
        eligible = [score for score in eligible if score.benchmark_column == benchmark_override]
    if geometry_override is not None:
        eligible = [score for score in eligible if score.geometry_column == geometry_override]

    if not eligible:
        raise InspectionError(
            "identifier_mismatch",
            "No benchmark/geometry identifier pair remained after applying the supplied column overrides.",
        )

    eligible.sort(
        key=lambda score: (
            score.overlap_count,
            score.benchmark_coverage_fraction or 0.0,
            score.semantic_score,
            -score.benchmark_missing_geometry,
            -score.geometry_absent_benchmark,
        ),
        reverse=True,
    )
    selected = eligible[0]

    selected_rank = (
        selected.overlap_count,
        selected.benchmark_coverage_fraction or 0.0,
        selected.semantic_score,
        selected.benchmark_missing_geometry,
    )
    equivalent_best = [
        score
        for score in eligible
        if (
            score.overlap_count,
            score.benchmark_coverage_fraction or 0.0,
            score.semantic_score,
            score.benchmark_missing_geometry,
        )
        == selected_rank
    ]
    ambiguous = len(equivalent_best) > 1 and benchmark_override is None and geometry_override is None
    return selected, ambiguous


def build_identifier_overlap(
    benchmark: pd.DataFrame,
    geometry: gpd.GeoDataFrame,
    benchmark_column: str,
    geometry_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame, set[str], set[str]]:
    benchmark_normalized = normalized_identifier_series(benchmark[benchmark_column])
    geometry_normalized = normalized_identifier_series(geometry[geometry_column])

    benchmark_counts = benchmark_normalized.value_counts(dropna=True)
    geometry_counts = geometry_normalized.value_counts(dropna=True)

    benchmark_ids = set(benchmark_counts.index.astype(str))
    geometry_ids = set(geometry_counts.index.astype(str))
    all_ids = sorted(benchmark_ids | geometry_ids)

    overlap_rows = []
    for identifier in all_ids:
        in_benchmark = identifier in benchmark_ids
        in_geometry = identifier in geometry_ids
        if in_benchmark and in_geometry:
            status = "matched"
        elif in_benchmark:
            status = "benchmark_without_geometry"
        else:
            status = "geometry_absent_from_benchmark"
        overlap_rows.append(
            {
                "normalized_identifier": identifier,
                "status": status,
                "benchmark_row_count": int(benchmark_counts.get(identifier, 0)),
                "geometry_row_count": int(geometry_counts.get(identifier, 0)),
                "benchmark_duplicate_identifier": int(benchmark_counts.get(identifier, 0)) > 1,
                "geometry_duplicate_identifier": int(geometry_counts.get(identifier, 0)) > 1,
            }
        )

    overlap = pd.DataFrame(overlap_rows)
    missing = overlap.loc[overlap["status"] == "benchmark_without_geometry"].copy()
    return overlap, missing, benchmark_ids, geometry_ids


def geometry_summary(frame: gpd.GeoDataFrame) -> dict[str, Any]:
    geometry = frame.geometry
    empty_mask = geometry.is_empty.fillna(False)
    null_mask = geometry.isna()
    valid_mask = geometry.is_valid.fillna(False)
    invalid_mask = (~valid_mask) & (~empty_mask) & (~null_mask)

    non_empty = frame.loc[(~empty_mask) & (~null_mask)]
    bounds: list[float] | None
    if non_empty.empty:
        bounds = None
    else:
        total_bounds = non_empty.total_bounds
        bounds = [float(value) for value in total_bounds]

    return {
        "row_count": len(frame),
        "crs": frame.crs.to_string() if frame.crs is not None else None,
        "geometry_column": frame.geometry.name,
        "geometry_types": {
            str(key): int(value)
            for key, value in geometry.geom_type.fillna("NULL").value_counts().items()
        },
        "null_geometry_count": int(null_mask.sum()),
        "empty_geometry_count": int(empty_mask.sum()),
        "invalid_geometry_count": int(invalid_mask.sum()),
        "bounds": bounds,
    }


def list_vector_layers(path: Path) -> list[str | None]:
    if path.suffix.lower() != ".gpkg":
        return [None]
    try:
        layers = gpd.list_layers(path)
        if "name" in layers.columns:
            return [str(name) for name in layers["name"].tolist()]
    except Exception:
        return [None]
    return [None]


def read_vector_source(path: Path, layer: str | None) -> gpd.GeoDataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return gpd.read_parquet(path)
    if suffix == ".feather":
        return gpd.read_feather(path)
    kwargs: dict[str, Any] = {}
    if layer is not None:
        kwargs["layer"] = layer
    return gpd.read_file(path, **kwargs)


def inventory_lidar_sources(
    sources: Sequence[Path], recursive: bool, issues: list[Issue]
) -> tuple[list[dict[str, Any]], list[Path]]:
    rows: list[dict[str, Any]] = []
    discovered_files: list[Path] = []

    for source_index, raw_source in enumerate(sources):
        source = raw_source.expanduser()
        resolved_source = safe_resolve(source)
        if not source.exists():
            issues.append(
                Issue(
                    code="missing_input",
                    severity="error",
                    message="Supplied LiDAR source does not exist.",
                    path=resolved_source,
                )
            )
            rows.append(
                {
                    "source_index": source_index,
                    "supplied_source": resolved_source,
                    "path": resolved_source,
                    "exists": False,
                    "is_file": False,
                    "is_directory": False,
                    "extension": "",
                    "size_bytes": None,
                    "size_mb": None,
                    "classification": "missing",
                }
            )
            continue

        if source.is_file():
            candidates = [source]
        elif source.is_dir():
            iterator = source.rglob("*") if recursive else source.glob("*")
            candidates = sorted(path for path in iterator if path.is_file())
            if not candidates:
                issues.append(
                    Issue(
                        code="empty_file",
                        severity="warning",
                        message="Supplied LiDAR directory contains no files.",
                        path=resolved_source,
                    )
                )
        else:
            candidates = []
            issues.append(
                Issue(
                    code="unsupported_file",
                    severity="error",
                    message="Supplied LiDAR source is neither a regular file nor a directory.",
                    path=resolved_source,
                )
            )

        for path in candidates:
            suffix = path.suffix.lower()
            name_lower = path.name.lower()
            if suffix in RASTER_SUFFIXES:
                classification = "raster"
            elif suffix in VECTOR_SUFFIXES:
                classification = "vector_candidate_tile_index"
            else:
                classification = "other"

            if classification == "raster":
                if any(token in name_lower for token in SLOPE_TOKENS):
                    product_candidate = "slope"
                elif any(token in name_lower for token in MNT_TOKENS):
                    product_candidate = "mnt"
                else:
                    product_candidate = "unclassified_raster"
            else:
                product_candidate = ""

            try:
                size_bytes = path.stat().st_size
            except OSError:
                size_bytes = None

            rows.append(
                {
                    "source_index": source_index,
                    "supplied_source": resolved_source,
                    "path": safe_resolve(path),
                    "exists": True,
                    "is_file": True,
                    "is_directory": False,
                    "extension": suffix,
                    "size_bytes": size_bytes,
                    "size_mb": (size_bytes / (1024 * 1024)) if size_bytes is not None else None,
                    "classification": classification,
                    "product_candidate": product_candidate,
                }
            )
            discovered_files.append(path)

    # Preserve first occurrence order while deduplicating files reached through overlapping sources.
    unique_files = list(dict.fromkeys(path.resolve(strict=False) for path in discovered_files))
    return rows, unique_files


def choose_attribute_column(columns: Iterable[str], tokens: Sequence[str]) -> str | None:
    lower_map = {str(column).lower(): str(column) for column in columns}
    for token in tokens:
        if token in lower_map:
            return lower_map[token]
    for lower, original in lower_map.items():
        if any(token in lower for token in tokens):
            return original
    return None


def safe_study_area_union(
    matched_geometry: gpd.GeoDataFrame,
    issues: list[Issue],
) -> BaseGeometry | None:
    if matched_geometry.empty:
        issues.append(
            Issue(
                code="identifier_mismatch",
                severity="error",
                message="No matched tract geometries are available to define the study area.",
            )
        )
        return None

    usable = matched_geometry.geometry.notna() & (~matched_geometry.geometry.is_empty)
    invalid = usable & (~matched_geometry.geometry.is_valid)
    if invalid.any():
        issues.append(
            Issue(
                code="invalid_geometry",
                severity="error",
                message=(
                    "Matched tract geometries contain invalid features. They were not repaired; "
                    "study-area union and coverage results may be unavailable."
                ),
                details={"invalid_matched_geometries": int(invalid.sum())},
            )
        )
        return None

    subset = matched_geometry.loc[usable]
    if subset.empty:
        return None
    return subset.geometry.union_all()


def inspect_tile_indices(
    vector_paths: Sequence[Path],
    tract_crs: Any,
    study_area: BaseGeometry | None,
    output_dir: Path,
    issues: list[Issue],
) -> tuple[list[TileIndexInspection], list[dict[str, Any]], list[dict[str, Any]]]:
    inspections: list[TileIndexInspection] = []
    schema_rows_out: list[dict[str, Any]] = []
    intersections: list[dict[str, Any]] = []

    for path in vector_paths:
        for layer in list_vector_layers(path):
            layer_label = layer or path.stem
            try:
                frame = read_vector_source(path, layer)
            except Exception as exc:
                issues.append(
                    Issue(
                        code="unsupported_file",
                        severity="warning",
                        message=f"Could not read candidate tile index: {type(exc).__name__}: {exc}",
                        path=safe_resolve(path),
                        details={"layer": layer_label},
                    )
                )
                continue

            if frame.empty:
                issues.append(
                    Issue(
                        code="empty_file",
                        severity="warning",
                        message="Candidate tile-index layer is empty.",
                        path=safe_resolve(path),
                        details={"layer": layer_label},
                    )
                )

            if frame.geometry.name not in frame.columns:
                issues.append(
                    Issue(
                        code="unsupported_file",
                        severity="warning",
                        message="Candidate tile index has no active geometry column.",
                        path=safe_resolve(path),
                        details={"layer": layer_label},
                    )
                )
                continue

            summary = geometry_summary(frame)
            for position, column in enumerate(frame.columns):
                schema_rows_out.append(
                    {
                        "source_path": safe_resolve(path),
                        "layer": layer_label,
                        "position": position,
                        "column": str(column),
                        "dtype": str(frame[column].dtype),
                        "is_geometry": str(column) == frame.geometry.name,
                    }
                )

            crs_mismatch: bool | None = None
            reprojected = False
            intersection_count: int | None = None
            working = frame
            can_intersect = study_area is not None

            if frame.crs is None:
                issues.append(
                    Issue(
                        code="crs_mismatch",
                        severity="error",
                        message="Tile-index layer has no CRS; tract intersection cannot be computed.",
                        path=safe_resolve(path),
                        details={"layer": layer_label},
                    )
                )
                can_intersect = False
            elif tract_crs is None:
                issues.append(
                    Issue(
                        code="crs_mismatch",
                        severity="error",
                        message="Tract geometry has no CRS; tile-index intersection cannot be computed.",
                        path=safe_resolve(path),
                        details={"layer": layer_label},
                    )
                )
                can_intersect = False
            else:
                crs_mismatch = frame.crs != tract_crs
                if crs_mismatch:
                    try:
                        working = frame.to_crs(tract_crs)
                        reprojected = True
                        issues.append(
                            Issue(
                                code="crs_mismatch",
                                severity="info",
                                message=(
                                    "Tile-index CRS differs from tract CRS. A temporary in-memory "
                                    "reprojection was used only for this audit intersection."
                                ),
                                path=safe_resolve(path),
                                details={
                                    "layer": layer_label,
                                    "tile_index_crs": frame.crs.to_string(),
                                    "tract_crs": tract_crs.to_string(),
                                },
                            )
                        )
                    except Exception as exc:
                        issues.append(
                            Issue(
                                code="crs_mismatch",
                                severity="error",
                                message=f"Tile-index reprojection failed: {type(exc).__name__}: {exc}",
                                path=safe_resolve(path),
                                details={"layer": layer_label},
                            )
                        )
                        can_intersect = False

            tile_name_column = choose_attribute_column(frame.columns, TILE_NAME_TOKENS)
            download_column = choose_attribute_column(frame.columns, DOWNLOAD_TOKENS)

            if can_intersect:
                valid_mask = (
                    working.geometry.notna()
                    & (~working.geometry.is_empty)
                    & working.geometry.is_valid
                )
                intersects = pd.Series(False, index=working.index)
                if valid_mask.any():
                    intersects.loc[valid_mask] = working.loc[valid_mask].geometry.intersects(study_area)
                intersection_count = int(intersects.sum())

                for row_index in working.index[intersects]:
                    source_row = frame.loc[row_index]
                    intersections.append(
                        {
                            "source_path": safe_resolve(path),
                            "layer": layer_label,
                            "tile_row_index": str(row_index),
                            "tile_name_column": tile_name_column,
                            "tile_name": (
                                source_row.get(tile_name_column) if tile_name_column else None
                            ),
                            "download_column": download_column,
                            "download_value": (
                                source_row.get(download_column) if download_column else None
                            ),
                            "source_crs": frame.crs.to_string() if frame.crs is not None else None,
                            "intersects_study_area": True,
                        }
                    )

            inspections.append(
                TileIndexInspection(
                    source_path=safe_resolve(path),
                    layer=layer_label,
                    row_count=len(frame),
                    columns=[str(column) for column in frame.columns],
                    crs=summary["crs"],
                    bounds=summary["bounds"],
                    geometry_types=summary["geometry_types"],
                    invalid_geometry_count=summary["invalid_geometry_count"],
                    empty_geometry_count=summary["empty_geometry_count"],
                    intersects_study_area_count=intersection_count,
                    crs_mismatch_with_tracts=crs_mismatch,
                    reprojected_for_intersection=reprojected,
                )
            )

    return inspections, schema_rows_out, intersections


def classify_raster_product(path: Path, dataset: rasterio.io.DatasetReader) -> str:
    searchable = " ".join(
        [path.name.lower()]
        + [str(value).lower() for value in dataset.tags().values() if value is not None]
    )
    if any(token in searchable for token in SLOPE_TOKENS):
        return "slope"
    if any(token in searchable for token in MNT_TOKENS):
        return "mnt"
    return "unclassified_raster"


def sampled_raster_range(
    dataset: rasterio.io.DatasetReader,
    sample_size: int,
) -> tuple[float | None, float | None, int]:
    if dataset.count < 1 or dataset.width < 1 or dataset.height < 1:
        return None, None, 0

    out_height = min(dataset.height, sample_size)
    out_width = min(dataset.width, sample_size)
    try:
        sample = dataset.read(
            1,
            out_shape=(1, out_height, out_width),
            masked=True,
            resampling=Resampling.nearest,
        )
    except Exception:
        return None, None, 0

    compressed = sample.compressed()
    if compressed.size == 0:
        return None, None, 0

    finite = compressed[np.isfinite(compressed)]
    if finite.size == 0:
        return None, None, 0
    return float(np.min(finite)), float(np.max(finite)), int(finite.size)


def transform_bounds_geometry(
    bounds: tuple[float, float, float, float],
    source_crs: Any,
    target_crs: Any,
) -> BaseGeometry:
    footprint = gpd.GeoSeries([box(*bounds)], crs=source_crs)
    if source_crs != target_crs:
        footprint = footprint.to_crs(target_crs)
    return footprint.iloc[0]


def inspect_rasters(
    raster_paths: Sequence[Path],
    tract_crs: Any,
    study_area: BaseGeometry | None,
    sample_size: int,
    issues: list[Issue],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    footprints_by_product: dict[str, list[BaseGeometry]] = {
        "mnt": [],
        "slope": [],
        "unclassified_raster": [],
    }

    for path in raster_paths:
        try:
            with rasterio.open(path) as dataset:
                sample_min, sample_max, sampled_valid_pixels = sampled_raster_range(
                    dataset, sample_size
                )
                product = classify_raster_product(path, dataset)
                source_crs = dataset.crs
                bounds_tuple = (
                    float(dataset.bounds.left),
                    float(dataset.bounds.bottom),
                    float(dataset.bounds.right),
                    float(dataset.bounds.top),
                )

                crs_mismatch: bool | None = None
                intersects_study_area: bool | None = None
                footprint_area_in_study_crs: float | None = None

                if source_crs is None:
                    issues.append(
                        Issue(
                            code="crs_mismatch",
                            severity="error",
                            message="Raster has no CRS; study-area coverage cannot be assessed.",
                            path=safe_resolve(path),
                        )
                    )
                elif tract_crs is None:
                    issues.append(
                        Issue(
                            code="crs_mismatch",
                            severity="error",
                            message="Tract geometry has no CRS; raster coverage cannot be assessed.",
                            path=safe_resolve(path),
                        )
                    )
                elif study_area is not None:
                    crs_mismatch = source_crs != tract_crs
                    try:
                        footprint = transform_bounds_geometry(bounds_tuple, source_crs, tract_crs)
                        intersects_study_area = bool(footprint.intersects(study_area))
                        footprint_area_in_study_crs = float(footprint.area)
                        footprints_by_product[product].append(footprint)
                        if crs_mismatch:
                            issues.append(
                                Issue(
                                    code="crs_mismatch",
                                    severity="info",
                                    message=(
                                        "Raster CRS differs from tract CRS. Its footprint was "
                                        "temporarily transformed for coverage inspection."
                                    ),
                                    path=safe_resolve(path),
                                    details={
                                        "raster_crs": source_crs.to_string(),
                                        "tract_crs": tract_crs.to_string(),
                                    },
                                )
                            )
                    except Exception as exc:
                        issues.append(
                            Issue(
                                code="crs_mismatch",
                                severity="error",
                                message=f"Could not transform raster bounds: {type(exc).__name__}: {exc}",
                                path=safe_resolve(path),
                            )
                        )

                rows.append(
                    {
                        "path": safe_resolve(path),
                        "filename": path.name,
                        "product_candidate": product,
                        "size_bytes": path.stat().st_size,
                        "size_mb": path.stat().st_size / (1024 * 1024),
                        "driver": dataset.driver,
                        "crs": source_crs.to_string() if source_crs is not None else None,
                        "bounds_left": bounds_tuple[0],
                        "bounds_bottom": bounds_tuple[1],
                        "bounds_right": bounds_tuple[2],
                        "bounds_top": bounds_tuple[3],
                        "pixel_width": float(dataset.res[0]),
                        "pixel_height": float(dataset.res[1]),
                        "width": dataset.width,
                        "height": dataset.height,
                        "band_count": dataset.count,
                        "dtypes": " | ".join(str(dtype) for dtype in dataset.dtypes),
                        "nodata_values": " | ".join(str(value) for value in dataset.nodatavals),
                        "sampled_band": 1 if dataset.count >= 1 else None,
                        "sampled_valid_pixel_count": sampled_valid_pixels,
                        "sampled_min": sample_min,
                        "sampled_max": sample_max,
                        "crs_mismatch_with_tracts": crs_mismatch,
                        "intersects_study_area": intersects_study_area,
                        "footprint_area_in_study_crs": footprint_area_in_study_crs,
                    }
                )
        except Exception as exc:
            issues.append(
                Issue(
                    code="unsupported_file",
                    severity="error",
                    message=f"Failed to inspect raster: {type(exc).__name__}: {exc}",
                    path=safe_resolve(path),
                )
            )
            rows.append(
                {
                    "path": safe_resolve(path),
                    "filename": path.name,
                    "product_candidate": "unreadable_raster",
                    "inspection_error": f"{type(exc).__name__}: {exc}",
                }
            )

    coverage: dict[str, Any] = {}
    if study_area is not None and not study_area.is_empty and study_area.area > 0:
        from shapely.ops import unary_union

        for product, footprints in footprints_by_product.items():
            if not footprints:
                coverage[product] = {
                    "raster_count": 0,
                    "footprint_coverage_fraction": 0.0,
                    "coverage_status": "no_rasters",
                }
                continue
            union = unary_union(footprints)
            covered_area = float(union.intersection(study_area).area)
            fraction = covered_area / float(study_area.area)
            status = "complete_by_footprint" if fraction >= 0.999 else "partial_by_footprint"
            coverage[product] = {
                "raster_count": len(footprints),
                "footprint_coverage_fraction": fraction,
                "coverage_status": status,
            }
            if product in {"mnt", "slope"} and fraction < 0.999:
                issues.append(
                    Issue(
                        code="raster_coverage_gap",
                        severity="warning",
                        message=(
                            f"{product.upper()} raster footprints cover only "
                            f"{fraction:.2%} of the matched tract study-area geometry."
                        ),
                        details={
                            "product": product,
                            "footprint_coverage_fraction": fraction,
                            "note": "Footprint coverage does not verify internal NoData coverage.",
                        },
                    )
                )
    else:
        for product in footprints_by_product:
            coverage[product] = {
                "raster_count": len(footprints_by_product[product]),
                "footprint_coverage_fraction": None,
                "coverage_status": "not_computable",
            }

    return rows, coverage


def markdown_table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:
    def clean(value: Any) -> str:
        if value is None:
            return ""
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(clean(header) for header in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(clean(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def determine_next_step(
    benchmark_missing_geometry_count: int,
    identifier_ambiguous: bool,
    tile_index_count: int,
    tile_intersection_count: int,
    actual_mnt_count: int,
    actual_slope_count: int,
    coverage: dict[str, Any],
) -> str:
    if identifier_ambiguous:
        return (
            "Resolve the ambiguous tract-identifier pairing, then rerun Stage 1 with "
            "--benchmark-id-column and --geometry-id-column."
        )
    if benchmark_missing_geometry_count > 0:
        return (
            "Resolve the benchmark-to-geometry identifier mismatch before selecting or "
            "processing any terrain rasters."
        )
    if actual_mnt_count == 0:
        if tile_index_count > 0 and tile_intersection_count > 0:
            return (
                "Generate Stage 2 as an acquisition script that selects the intersecting "
                "official tiles and downloads the required prepared MNT and slope products."
            )
        return (
            "Locate or supply an official tile index or prepared MNT rasters covering the "
            "matched benchmark tracts, then rerun Stage 1."
        )
    if actual_slope_count == 0:
        return (
            "Generate a targeted Stage 2 script to determine whether an official prepared "
            "slope product is available; otherwise derive slope from the verified MNT while "
            "recording units and method."
        )

    mnt_fraction = coverage.get("mnt", {}).get("footprint_coverage_fraction")
    slope_fraction = coverage.get("slope", {}).get("footprint_coverage_fraction")
    if (mnt_fraction is not None and mnt_fraction < 0.999) or (
        slope_fraction is not None and slope_fraction < 0.999
    ):
        return (
            "Generate a targeted Stage 2 coverage inspection/acquisition script for the "
            "identified MNT or slope footprint gaps before tract-level feature extraction."
        )

    return (
        "Review slope units and NoData behavior from the audit. If they are explicit and "
        "consistent, proceed to Stage 3 tract-level terrain feature extraction."
    )


def build_report(
    summary: dict[str, Any],
    issues: Sequence[Issue],
    next_step: str,
) -> str:
    benchmark = summary["benchmark"]
    geometry = summary["tract_geometry"]
    alignment = summary["identifier_alignment"]
    lidar = summary["lidar"]

    issue_rows = [
        [issue.severity, issue.code, issue.path or "", issue.message]
        for issue in issues
    ]
    if not issue_rows:
        issue_rows = [["info", "none", "", "No issues recorded."]]

    raster_coverage_rows = []
    for product, details in lidar["raster_coverage"].items():
        fraction = details.get("footprint_coverage_fraction")
        raster_coverage_rows.append(
            [
                product,
                details.get("raster_count"),
                f"{fraction:.4f}" if isinstance(fraction, (int, float)) else "",
                details.get("coverage_status"),
            ]
        )

    selected_identifier = (
        f"benchmark `{alignment['selected_benchmark_id_column']}` ↔ "
        f"geometry `{alignment['selected_geometry_id_column']}`"
    )

    lines = [
        "# LiDAR input inspection report",
        "",
        f"Script version: `{SCRIPT_VERSION}`",
        "",
        "## What is available",
        "",
        f"- Benchmark table: `{benchmark['path']}`",
        f"- Benchmark rows: **{benchmark['row_count']}**",
        f"- Census-tract geometry: `{geometry['path']}`",
        f"- Geometry rows: **{geometry['row_count']}**",
        f"- LiDAR files discovered: **{lidar['file_count']}**",
        f"- Candidate tile-index layers inspected: **{lidar['tile_index_layer_count']}**",
        f"- Actual raster files inspected: **{lidar['raster_count']}**",
        "",
        "## Identifier alignment",
        "",
        f"- Recommended identifier pairing from local overlap: {selected_identifier}",
        f"- Benchmark unique IDs: **{alignment['benchmark_unique_id_count']}**",
        f"- Geometry unique IDs: **{alignment['geometry_unique_id_count']}**",
        f"- Exact overlap: **{alignment['exact_overlap_count']}**",
        f"- Benchmark IDs without geometry: **{alignment['benchmark_ids_without_geometry']}**",
        f"- Geometry IDs absent from benchmark: **{alignment['geometry_ids_absent_from_benchmark']}**",
        f"- Identifier selection ambiguous: **{alignment['selection_ambiguous']}**",
        "",
        "## Tracts ready",
        "",
        f"**{alignment['exact_overlap_count']} benchmark tracts have matching geometry and are ready for LiDAR coverage inspection.**",
        "",
        "## Current raster availability",
        "",
        f"- Actual MNT/DTM raster files available: **{lidar['actual_mnt_raster_count'] > 0}** "
        f"({lidar['actual_mnt_raster_count']} files)",
        f"- Actual slope raster files available: **{lidar['actual_slope_raster_count'] > 0}** "
        f"({lidar['actual_slope_raster_count']} files)",
        f"- Candidate tile-index records intersecting the matched tract study area: "
        f"**{lidar['tile_intersection_count']}**",
        "",
        markdown_table(
            raster_coverage_rows,
            ["Raster class", "Count", "Footprint coverage fraction", "Status"],
        ),
        "",
        "> Raster footprint coverage is approximate. It does not prove that every pixel "
        "inside each footprint is valid rather than NoData.",
        "",
        "## What is missing or unresolved",
        "",
        markdown_table(issue_rows, ["Severity", "Code", "Path", "Message"]),
        "",
        "## Exact next processing step",
        "",
        next_step,
        "",
        "## Audit artifacts",
        "",
        "The CSV and JSON files in this directory preserve schemas, identifier overlap, "
        "file inventory, tile intersections, raster metadata, and all recorded issues.",
        "",
    ]
    return "\n".join(lines)



AUDIT_COLUMNS = [
    "section",
    "record_type",
    "source_path",
    "item",
    "field",
    "value",
    "status",
    "severity",
    "details_json",
]


def audit_text(value: Any) -> str:
    """Serialize a value safely for the long-form audit CSV."""
    if value is None:
        return ""
    safe = json_safe(value)
    if isinstance(safe, (dict, list)):
        return json.dumps(safe, ensure_ascii=False, sort_keys=True)
    return str(safe)


def append_audit_row(
    rows: list[dict[str, Any]],
    *,
    section: str,
    record_type: str,
    source_path: str = "",
    item: str = "",
    field: str = "",
    value: Any = "",
    status: str = "",
    severity: str = "",
    details: Any = None,
) -> None:
    rows.append(
        {
            "section": section,
            "record_type": record_type,
            "source_path": source_path,
            "item": item,
            "field": field,
            "value": audit_text(value),
            "status": status,
            "severity": severity,
            "details_json": audit_text(details),
        }
    )


def append_mapping_metrics(
    rows: list[dict[str, Any]],
    *,
    section: str,
    record_type: str,
    mapping: dict[str, Any],
    source_path: str = "",
    item: str = "",
) -> None:
    for field_name, field_value in mapping.items():
        append_audit_row(
            rows,
            section=section,
            record_type=record_type,
            source_path=source_path,
            item=item,
            field=str(field_name),
            value=field_value,
        )


def build_consolidated_audit(
    *,
    summary: dict[str, Any],
    benchmark_schema: list[dict[str, Any]],
    geometry_schema: list[dict[str, Any]],
    benchmark_profiles: Sequence[IdentifierProfile],
    geometry_profiles: Sequence[IdentifierProfile],
    pair_scores: Sequence[IdentifierPairScore],
    overlap: pd.DataFrame,
    input_inventory_rows: list[dict[str, Any]],
    lidar_inventory_rows: list[dict[str, Any]],
    tile_inspections: Sequence[TileIndexInspection],
    tile_schema_rows: list[dict[str, Any]],
    tile_intersection_rows: list[dict[str, Any]],
    raster_rows: list[dict[str, Any]],
    issues: Sequence[Issue],
) -> pd.DataFrame:
    """Build one long-form CSV containing every Stage-1 audit record."""
    rows: list[dict[str, Any]] = []

    script_info = summary["script"]
    append_mapping_metrics(
        rows,
        section="run",
        record_type="script_metadata",
        mapping=script_info,
        item=script_info.get("name", ""),
    )

    for role, supplied in summary["supplied_paths"].items():
        if isinstance(supplied, list):
            for index, supplied_path in enumerate(supplied):
                append_audit_row(
                    rows,
                    section="run",
                    record_type="supplied_path",
                    source_path=str(supplied_path),
                    item=f"{role}[{index}]",
                    field="path",
                    value=supplied_path,
                )
        else:
            append_audit_row(
                rows,
                section="run",
                record_type="supplied_path",
                source_path=str(supplied),
                item=role,
                field="path",
                value=supplied,
            )

    benchmark_summary = {
        key: value
        for key, value in summary["benchmark"].items()
        if key != "identifier_profiles"
    }
    append_mapping_metrics(
        rows,
        section="benchmark",
        record_type="summary_metric",
        source_path=summary["benchmark"]["path"],
        mapping=benchmark_summary,
    )

    for schema in benchmark_schema:
        append_audit_row(
            rows,
            section="benchmark",
            record_type="column_schema",
            source_path=summary["benchmark"]["path"],
            item=str(schema.get("column", "")),
            field="dtype",
            value=schema.get("dtype"),
            status=(
                "candidate_identifier"
                if schema.get("is_candidate_identifier")
                else "ordinary_column"
            ),
            details=schema,
        )

    for profile in benchmark_profiles:
        payload = profile.as_dict()
        append_audit_row(
            rows,
            section="benchmark",
            record_type="identifier_profile",
            source_path=summary["benchmark"]["path"],
            item=profile.column,
            field="unique_non_null_count",
            value=profile.unique_non_null_count,
            status="candidate_identifier",
            details=payload,
        )

    geometry_summary = {
        key: value
        for key, value in summary["tract_geometry"].items()
        if key != "identifier_profiles"
    }
    append_mapping_metrics(
        rows,
        section="tract_geometry",
        record_type="summary_metric",
        source_path=summary["tract_geometry"]["path"],
        mapping=geometry_summary,
    )

    for schema in geometry_schema:
        append_audit_row(
            rows,
            section="tract_geometry",
            record_type="column_schema",
            source_path=summary["tract_geometry"]["path"],
            item=str(schema.get("column", "")),
            field="dtype",
            value=schema.get("dtype"),
            status=(
                "candidate_identifier"
                if schema.get("is_candidate_identifier")
                else "ordinary_column"
            ),
            details=schema,
        )

    for profile in geometry_profiles:
        payload = profile.as_dict()
        append_audit_row(
            rows,
            section="tract_geometry",
            record_type="identifier_profile",
            source_path=summary["tract_geometry"]["path"],
            item=profile.column,
            field="unique_non_null_count",
            value=profile.unique_non_null_count,
            status="candidate_identifier",
            details=payload,
        )

    append_mapping_metrics(
        rows,
        section="identifier_alignment",
        record_type="selected_pair_summary",
        mapping=summary["identifier_alignment"],
        item=(
            f"{summary['identifier_alignment']['selected_benchmark_id_column']} -> "
            f"{summary['identifier_alignment']['selected_geometry_id_column']}"
        ),
    )

    for score in sorted(
        pair_scores,
        key=lambda item: (
            item.overlap_count,
            item.benchmark_coverage_fraction or 0.0,
            item.semantic_score,
        ),
        reverse=True,
    ):
        payload = score.as_dict()
        append_audit_row(
            rows,
            section="identifier_alignment",
            record_type="identifier_pair_score",
            item=f"{score.benchmark_column} -> {score.geometry_column}",
            field="overlap_count",
            value=score.overlap_count,
            status=(
                "selected"
                if score.benchmark_column
                == summary["identifier_alignment"]["selected_benchmark_id_column"]
                and score.geometry_column
                == summary["identifier_alignment"]["selected_geometry_id_column"]
                else "candidate"
            ),
            details=payload,
        )

    for record in overlap.to_dict(orient="records"):
        append_audit_row(
            rows,
            section="identifier_alignment",
            record_type="identifier_overlap",
            item=str(record.get("normalized_identifier", "")),
            field="membership",
            value=record.get("status", ""),
            status=str(record.get("status", "")),
            details=record,
        )

    for record in input_inventory_rows:
        append_audit_row(
            rows,
            section="input_inventory",
            record_type=str(record.get("role", "input")),
            source_path=str(record.get("path", "")),
            item=Path(str(record.get("path", ""))).name,
            field="size_bytes",
            value=record.get("size_bytes"),
            status="available" if record.get("exists") else "missing",
            details=record,
        )

    lidar_summary = {
        key: value
        for key, value in summary["lidar"].items()
        if key not in {"tile_indices", "raster_coverage"}
    }
    append_mapping_metrics(
        rows,
        section="lidar",
        record_type="summary_metric",
        mapping=lidar_summary,
    )

    for record in lidar_inventory_rows:
        append_audit_row(
            rows,
            section="lidar",
            record_type="file_inventory",
            source_path=str(record.get("path", "")),
            item=Path(str(record.get("path", ""))).name,
            field="classification",
            value=record.get("classification", ""),
            status="available" if record.get("exists") else "missing",
            details=record,
        )

    for inspection in tile_inspections:
        payload = inspection.as_dict()
        append_audit_row(
            rows,
            section="lidar_tile_index",
            record_type="layer_summary",
            source_path=inspection.source_path,
            item=inspection.layer,
            field="intersects_study_area_count",
            value=inspection.intersects_study_area_count,
            status="inspected",
            details=payload,
        )

    for record in tile_schema_rows:
        append_audit_row(
            rows,
            section="lidar_tile_index",
            record_type="column_schema",
            source_path=str(record.get("source_path", "")),
            item=f"{record.get('layer', '')}:{record.get('column', '')}",
            field="dtype",
            value=record.get("dtype", ""),
            status="geometry" if record.get("is_geometry") else "attribute",
            details=record,
        )

    for record in tile_intersection_rows:
        tile_item = record.get("tile_name") or record.get("tile_row_index") or "tile"
        append_audit_row(
            rows,
            section="lidar_tile_index",
            record_type="tile_intersection",
            source_path=str(record.get("source_path", "")),
            item=str(tile_item),
            field="download_value",
            value=record.get("download_value", ""),
            status="intersects_study_area",
            details=record,
        )

    for record in raster_rows:
        append_audit_row(
            rows,
            section="lidar_raster",
            record_type="raster_metadata",
            source_path=str(record.get("path", "")),
            item=str(record.get("filename", "")),
            field="product_candidate",
            value=record.get("product_candidate", ""),
            status=(
                "unreadable"
                if record.get("inspection_error")
                else "inspected"
            ),
            details=record,
        )

    for product, coverage in summary["lidar"]["raster_coverage"].items():
        append_audit_row(
            rows,
            section="lidar_raster",
            record_type="coverage_summary",
            item=product,
            field="footprint_coverage_fraction",
            value=coverage.get("footprint_coverage_fraction"),
            status=str(coverage.get("coverage_status", "")),
            details=coverage,
        )

    for issue in issues:
        append_audit_row(
            rows,
            section="issues",
            record_type="inspection_issue",
            source_path=issue.path or "",
            item=issue.code,
            field="message",
            value=issue.message,
            status=issue.code,
            severity=issue.severity,
            details=issue.details,
        )

    alignment = summary["identifier_alignment"]
    lidar = summary["lidar"]
    conclusions = {
        "selected_identifier": (
            f"benchmark:{alignment['selected_benchmark_id_column']} -> "
            f"geometry:{alignment['selected_geometry_id_column']}"
        ),
        "tracts_ready": alignment["exact_overlap_count"],
        "benchmark_ids_without_geometry": alignment["benchmark_ids_without_geometry"],
        "actual_mnt_rasters_available": lidar["actual_mnt_raster_count"] > 0,
        "actual_mnt_raster_count": lidar["actual_mnt_raster_count"],
        "actual_slope_rasters_available": lidar["actual_slope_raster_count"] > 0,
        "actual_slope_raster_count": lidar["actual_slope_raster_count"],
        "intersecting_tile_records": lidar["tile_intersection_count"],
        "next_processing_step": summary["next_processing_step"],
    }
    append_mapping_metrics(
        rows,
        section="conclusion",
        record_type="final_conclusion",
        mapping=conclusions,
    )

    frame = pd.DataFrame(rows)
    for column in AUDIT_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[AUDIT_COLUMNS]

LEGACY_AUDIT_FILENAMES = {
    "benchmark_identifier_profiles.csv",
    "benchmark_schema.csv",
    "identifier_pair_scores.csv",
    "input_file_inventory.csv",
    "inspection_issues.csv",
    "inspection_report.md",
    "inspection_summary.json",
    "lidar_file_inventory.csv",
    "lidar_tile_index_schema.csv",
    "lidar_tile_intersections.csv",
    "missing_benchmark_geometries.csv",
    "sample_raster_metadata.csv",
    "tract_geometry_schema.csv",
    "tract_identifier_overlap.csv",
    "tract_identifier_profiles.csv",
}


def remove_legacy_audit_artifacts(output_dir: Path) -> list[str]:
    """Remove only files generated by the earlier multi-artifact inspector.

    Unrelated files and subdirectories are never removed.
    """

    removed: list[str] = []
    for filename in sorted(LEGACY_AUDIT_FILENAMES):
        candidate = output_dir / filename
        if candidate.is_file():
            candidate.unlink()
            removed.append(filename)
    return removed


def main() -> int:
    args = parse_args()
    print(f"Running consolidated LiDAR inspector v{SCRIPT_VERSION}")
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    removed_legacy_files = remove_legacy_audit_artifacts(output_dir)
    if removed_legacy_files:
        print(
            "Removed legacy multi-file audit artifacts: "
            + ", ".join(removed_legacy_files)
        )

    issues: list[Issue] = []
    supplied_paths = {
        "benchmark_table": safe_resolve(args.benchmark_table),
        "tract_geometries": safe_resolve(args.tract_geometries),
        "lidar_sources": [safe_resolve(path) for path in args.lidar_source],
        "output_dir": safe_resolve(output_dir),
    }

    try:
        benchmark_path = validate_required_input(
            args.benchmark_table, BENCHMARK_SUFFIXES, "Benchmark table"
        )
        geometry_path = validate_required_input(
            args.tract_geometries, GEOMETRY_SUFFIXES, "Tract geometry"
        )

        benchmark = read_benchmark_table(benchmark_path)
        if benchmark.empty:
            raise InspectionError("empty_file", f"Benchmark table has zero rows: {benchmark_path}")

        tract_geometry, geometry_format = read_geometry_file(geometry_path, args.tract_layer)
        if tract_geometry.empty:
            raise InspectionError("empty_file", f"Tract geometry has zero rows: {geometry_path}")
        if tract_geometry.geometry.name not in tract_geometry.columns:
            raise InspectionError(
                "unsupported_file",
                f"Tract geometry file has no active geometry column: {geometry_path}",
            )

        benchmark_candidates = candidate_identifier_columns(benchmark.columns)
        geometry_candidates = candidate_identifier_columns(
            column for column in tract_geometry.columns if column != tract_geometry.geometry.name
        )

        if args.benchmark_id_column is not None:
            if args.benchmark_id_column not in benchmark.columns:
                raise InspectionError(
                    "identifier_mismatch",
                    f"Benchmark ID column not found: {args.benchmark_id_column}",
                )
            benchmark_candidates = list(
                dict.fromkeys([args.benchmark_id_column] + benchmark_candidates)
            )
        if args.geometry_id_column is not None:
            if args.geometry_id_column not in tract_geometry.columns:
                raise InspectionError(
                    "identifier_mismatch",
                    f"Geometry ID column not found: {args.geometry_id_column}",
                )
            geometry_candidates = list(
                dict.fromkeys([args.geometry_id_column] + geometry_candidates)
            )

        if not benchmark_candidates:
            raise InspectionError(
                "identifier_mismatch",
                "No candidate tract identifier columns were detected in the benchmark table.",
            )
        if not geometry_candidates:
            raise InspectionError(
                "identifier_mismatch",
                "No candidate tract identifier columns were detected in the tract geometry.",
            )

        benchmark_profiles = [
            profile_identifier(benchmark, column) for column in benchmark_candidates
        ]
        geometry_profiles = [
            profile_identifier(tract_geometry, column) for column in geometry_candidates
        ]

        pair_scores = score_identifier_pairs(
            benchmark,
            tract_geometry,
            benchmark_candidates,
            geometry_candidates,
        )
        selected_pair, selection_ambiguous = choose_identifier_pair(
            pair_scores,
            args.benchmark_id_column,
            args.geometry_id_column,
        )

        overlap, missing_benchmark_geometry, benchmark_ids, geometry_ids = build_identifier_overlap(
            benchmark,
            tract_geometry,
            selected_pair.benchmark_column,
            selected_pair.geometry_column,
        )

        if selection_ambiguous:
            issues.append(
                Issue(
                    code="identifier_mismatch",
                    severity="warning",
                    message=(
                        "Multiple identifier pairs achieved an equivalent best overlap. "
                        "Review the identifier_pair_score records in the consolidated CSV or rerun with explicit ID columns."
                    ),
                )
            )
        if selected_pair.overlap_count == 0:
            issues.append(
                Issue(
                    code="identifier_mismatch",
                    severity="error",
                    message="Selected identifier columns have zero overlapping non-null IDs.",
                )
            )
        if selected_pair.benchmark_missing_geometry > 0:
            issues.append(
                Issue(
                    code="identifier_mismatch",
                    severity="error",
                    message=(
                        f"{selected_pair.benchmark_missing_geometry} benchmark tract IDs have "
                        "no matching geometry."
                    ),
                )
            )

        geometry_norm = normalized_identifier_series(
            tract_geometry[selected_pair.geometry_column]
        )
        matched_geometry_mask = geometry_norm.isin(benchmark_ids)
        matched_geometry = tract_geometry.loc[matched_geometry_mask].copy()

        tract_summary = geometry_summary(tract_geometry)
        if tract_summary["invalid_geometry_count"] > 0:
            issues.append(
                Issue(
                    code="invalid_geometry",
                    severity="error",
                    message=(
                        f"Tract geometry contains {tract_summary['invalid_geometry_count']} "
                        "invalid geometries. No repair was attempted."
                    ),
                    path=safe_resolve(geometry_path),
                )
            )
        if tract_summary["empty_geometry_count"] > 0 or tract_summary["null_geometry_count"] > 0:
            issues.append(
                Issue(
                    code="empty_geometry",
                    severity="error",
                    message=(
                        "Tract geometry contains null or empty geometries. No rows were dropped."
                    ),
                    path=safe_resolve(geometry_path),
                    details={
                        "null_geometry_count": tract_summary["null_geometry_count"],
                        "empty_geometry_count": tract_summary["empty_geometry_count"],
                    },
                )
            )
        if tract_geometry.crs is None:
            issues.append(
                Issue(
                    code="crs_mismatch",
                    severity="error",
                    message="Tract geometry has no CRS.",
                    path=safe_resolve(geometry_path),
                )
            )

        study_area = safe_study_area_union(matched_geometry, issues)

        lidar_inventory_rows, lidar_files = inventory_lidar_sources(
            args.lidar_source, args.recursive, issues
        )
        vector_paths = [path for path in lidar_files if path.suffix.lower() in VECTOR_SUFFIXES]
        raster_paths = [path for path in lidar_files if path.suffix.lower() in RASTER_SUFFIXES]

        tile_inspections, tile_schema_rows, tile_intersection_rows = inspect_tile_indices(
            vector_paths,
            tract_geometry.crs,
            study_area,
            output_dir,
            issues,
        )
        raster_rows, raster_coverage = inspect_rasters(
            raster_paths,
            tract_geometry.crs,
            study_area,
            args.raster_sample_size,
            issues,
        )

        actual_mnt_count = sum(
            row.get("product_candidate") == "mnt" and not row.get("inspection_error")
            for row in raster_rows
        )
        actual_slope_count = sum(
            row.get("product_candidate") == "slope" and not row.get("inspection_error")
            for row in raster_rows
        )

        extension_counts = Counter(
            row.get("extension", "") for row in lidar_inventory_rows if row.get("exists")
        )
        classification_counts = Counter(
            row.get("classification", "") for row in lidar_inventory_rows if row.get("exists")
        )

        benchmark_schema = schema_rows(benchmark, set(benchmark_candidates))
        geometry_schema = schema_rows(tract_geometry, set(geometry_candidates))

        input_inventory_rows = [
            {
                "role": "benchmark_table",
                "path": safe_resolve(benchmark_path),
                "exists": True,
                "size_bytes": benchmark_path.stat().st_size,
                "size_mb": benchmark_path.stat().st_size / (1024 * 1024),
                "format": benchmark_path.suffix.lower().lstrip("."),
            },
            {
                "role": "tract_geometries",
                "path": safe_resolve(geometry_path),
                "exists": True,
                "size_bytes": geometry_path.stat().st_size,
                "size_mb": geometry_path.stat().st_size / (1024 * 1024),
                "format": geometry_format,
            },
        ]
        for row in lidar_inventory_rows:
            input_inventory_rows.append(
                {
                    "role": "lidar_source_file",
                    "path": row.get("path"),
                    "exists": row.get("exists"),
                    "size_bytes": row.get("size_bytes"),
                    "size_mb": row.get("size_mb"),
                    "format": row.get("extension", "").lstrip("."),
                    "classification": row.get("classification"),
                    "product_candidate": row.get("product_candidate"),
                    "supplied_source": row.get("supplied_source"),
                }
            )

        next_step = determine_next_step(
            selected_pair.benchmark_missing_geometry,
            selection_ambiguous,
            len(tile_inspections),
            len(tile_intersection_rows),
            actual_mnt_count,
            actual_slope_count,
            raster_coverage,
        )

        summary = {
            "script": {
                "name": Path(__file__).name,
                "version": SCRIPT_VERSION,
                "python": sys.version,
                "command_line": sys.argv,
            },
            "supplied_paths": supplied_paths,
            "benchmark": {
                "path": safe_resolve(benchmark_path),
                "format": benchmark_path.suffix.lower().lstrip("."),
                "row_count": len(benchmark),
                "column_count": len(benchmark.columns),
                "columns": [str(column) for column in benchmark.columns],
                "candidate_identifier_columns": benchmark_candidates,
                "identifier_profiles": [profile.as_dict() for profile in benchmark_profiles],
            },
            "tract_geometry": {
                "path": safe_resolve(geometry_path),
                "format": geometry_format,
                "layer": args.tract_layer,
                "row_count": len(tract_geometry),
                "column_count": len(tract_geometry.columns),
                "columns": [str(column) for column in tract_geometry.columns],
                "candidate_identifier_columns": geometry_candidates,
                "identifier_profiles": [profile.as_dict() for profile in geometry_profiles],
                **tract_summary,
            },
            "identifier_alignment": {
                "selected_benchmark_id_column": selected_pair.benchmark_column,
                "selected_geometry_id_column": selected_pair.geometry_column,
                "selection_ambiguous": selection_ambiguous,
                "benchmark_unique_id_count": selected_pair.benchmark_unique,
                "geometry_unique_id_count": selected_pair.geometry_unique,
                "exact_overlap_count": selected_pair.overlap_count,
                "benchmark_ids_without_geometry": selected_pair.benchmark_missing_geometry,
                "geometry_ids_absent_from_benchmark": selected_pair.geometry_absent_benchmark,
                "benchmark_null_identifier_rows": int(
                    normalized_identifier_series(
                        benchmark[selected_pair.benchmark_column]
                    ).isna().sum()
                ),
                "geometry_null_identifier_rows": int(
                    normalized_identifier_series(
                        tract_geometry[selected_pair.geometry_column]
                    ).isna().sum()
                ),
            },
            "lidar": {
                "sources": [safe_resolve(path) for path in args.lidar_source],
                "file_count": len(lidar_files),
                "extension_counts": dict(extension_counts),
                "classification_counts": dict(classification_counts),
                "sample_filenames": [path.name for path in lidar_files[:20]],
                "tile_index_layer_count": len(tile_inspections),
                "tile_indices": [inspection.as_dict() for inspection in tile_inspections],
                "tile_intersection_count": len(tile_intersection_rows),
                "raster_count": len(raster_rows),
                "actual_mnt_raster_count": actual_mnt_count,
                "actual_slope_raster_count": actual_slope_count,
                "raster_coverage": raster_coverage,
            },
            "issues": [issue.as_dict() for issue in issues],
            "next_processing_step": next_step,
        }

        # Write one consolidated audit CSV. No secondary artifacts are created.
        consolidated = build_consolidated_audit(
            summary=summary,
            benchmark_schema=benchmark_schema,
            geometry_schema=geometry_schema,
            benchmark_profiles=benchmark_profiles,
            geometry_profiles=geometry_profiles,
            pair_scores=pair_scores,
            overlap=overlap,
            input_inventory_rows=input_inventory_rows,
            lidar_inventory_rows=lidar_inventory_rows,
            tile_inspections=tile_inspections,
            tile_schema_rows=tile_schema_rows,
            tile_intersection_rows=tile_intersection_rows,
            raster_rows=raster_rows,
            issues=issues,
        )
        output_path = output_dir / "lidar_input_inspection.csv"
        consolidated.to_csv(output_path, index=False)

        print(f"Inspection complete. Consolidated audit: {safe_resolve(output_path)}")
        print(
            "Selected identifier pair: "
            f"{selected_pair.benchmark_column} -> {selected_pair.geometry_column}"
        )
        print(f"Exact tract overlap: {selected_pair.overlap_count}")
        print(f"Actual MNT rasters: {actual_mnt_count}")
        print(f"Actual slope rasters: {actual_slope_count}")
        print(f"Next step: {next_step}")
        return 0

    except InspectionError as exc:
        fatal_issue = Issue(
            code=exc.code,
            severity="fatal",
            message=exc.message,
        )
        issues.append(fatal_issue)
        failure_rows = [
            {
                "section": "run",
                "record_type": "fatal_error",
                "source_path": "",
                "item": exc.code,
                "field": "message",
                "value": exc.message,
                "status": "failed",
                "severity": "fatal",
                "details_json": audit_text(
                    {
                        "script": Path(__file__).name,
                        "version": SCRIPT_VERSION,
                        "command_line": sys.argv,
                        "supplied_paths": supplied_paths,
                    }
                ),
            }
        ]
        failure_frame = pd.DataFrame(failure_rows, columns=AUDIT_COLUMNS)
        failure_path = output_dir / "lidar_input_inspection.csv"
        failure_frame.to_csv(failure_path, index=False)
        print(f"ERROR [{exc.code}]: {exc.message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
