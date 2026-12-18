"""
Intersect the prepared Montréal 2021 runoff-retention depth patches with the
540 census tracts in the Montréal 311 water/drainage benchmark.

Inputs
------
data/external/montreal_cuvettes_retention_eau_ruissellement/output/
    cuvettes_2021_prepared.parquet
    cuvettes_2021_preparation_audit.json

urban_graph_benchmark/outputs/mtl_311_water_v0/datasets/
    tract_static_features.parquet

data/spatial_frame_population_2021/output/
    clean_quebec_census_tract_spatial_frame_with_population_2021.parquet

Outputs
-------
data/external/montreal_cuvettes_retention_eau_ruissellement/output/
    cuvette_patch_tract_intersections_2021.parquet
    tract_cuvette_features_2021.parquet
    cuvette_tract_intersection_audit.json

Contract
-------------------
- Use exactly the benchmark's 540-zone universe and preserve its row order.
- Match benchmark ``zone_id`` to spatial-frame ``unit_id`` one-to-one after
  canonical census-tract identifier normalization.
- Reproject tract geometries to EPSG:2950 before planar intersection.
- Preserve every positive-area patch/tract intersection, including tiny ones.
- Exclude boundary-only touches from exposure counts and areas.
- Treat source rows as depth-class polygon patches, not as reconstructed
  physical cuvettes.
- Report both summed patch-intersection area and unioned footprint area so
  overlap is explicit rather than silently double-counted.
- Write only under the dataset's existing ``output/`` directory.
- Never modify any input artifact.

Implementation notes
--------------------
The script deliberately uses PyArrow, Shapely, NumPy, and PyProj directly. It
requires neither Fiona nor GeoPandas.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "numpy is required. Install it in the active environment with:\n"
        "python -m pip install numpy"
    ) from exc

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit(
        "pyarrow is required. Install it in the active environment with:\n"
        "python -m pip install pyarrow"
    ) from exc

try:
    import pyproj
    from pyproj import CRS, Transformer
except ImportError as exc:
    raise SystemExit(
        "pyproj is required. Install it in the active environment with:\n"
        "python -m pip install pyproj"
    ) from exc

try:
    import shapely
    from shapely import (
        area as shapely_area,
        from_wkb,
        intersection as shapely_intersection,
        make_valid,
        normalize as shapely_normalize,
        to_wkb,
    )
    from shapely.ops import transform as transform_geometry
    from shapely.ops import unary_union
    from shapely.strtree import STRtree
except ImportError as exc:
    raise SystemExit(
        "Shapely 2.x is required. Install it in the active environment with:\n"
        "python -m pip install 'shapely>=2'"
    ) from exc


# =============================================================================
# Frozen stage contract
# =============================================================================


SCRIPT_VERSION = "1.0"
DATASET_YEAR = 2021
TARGET_EPSG = 2950
EXPECTED_BENCHMARK_TRACT_COUNT = 540
EXPECTED_PREPARED_PATCH_COUNT = 410_694
EXPECTED_PREPARED_SHA256 = (
    "f7e9fe533fc56ba298c4a85ca953dbb643a69f0b7717fafaf7853ac116f40195"
)

PATCH_BATCH_SIZE = 5_000
BRIDGE_ROW_GROUP_SIZE = 10_000
PROGRESS_INTERVAL = 25_000

# Positive-area intersections are retained regardless of how small they are.
# This tolerance is used only to reject exact or floating-point boundary-only
# contacts whose polygonal area is effectively zero.
MIN_POSITIVE_INTERSECTION_AREA_M2 = 1e-12

AREA_ABSOLUTE_TOLERANCE_M2 = 1e-6
AREA_RELATIVE_TOLERANCE = 1e-9
FRACTION_TOLERANCE = 1e-9

DEPTH_CLASSES: tuple[str, ...] = (
    "0_50_mm",
    "50_100_mm",
    "100_300_mm",
    "gt_300_mm",
)

DEPTH_CLASS_ORDERS = {
    "0_50_mm": 1,
    "50_100_mm": 2,
    "100_300_mm": 3,
    "gt_300_mm": 4,
}

PREPARED_REQUIRED_COLUMNS = (
    "patch_id",
    "source_feature_index",
    "source_dataset_year",
    "depth_class",
    "depth_class_order",
    "is_deep_class",
    "borough_name",
    "area_m2",
    "geometry",
)


# =============================================================================
# Paths
# =============================================================================


def find_repo_root(start: Path) -> Path:
    current = start.resolve()

    for candidate in (current, *current.parents):
        if (
            (candidate / "urban_graph_benchmark").is_dir()
            and (candidate / "data").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate the repository root containing both "
        "urban_graph_benchmark/ and data/."
    )


SCRIPT_PATH = Path(__file__).resolve()
DATASET_ROOT = SCRIPT_PATH.parent
REPO_ROOT = find_repo_root(DATASET_ROOT)
OUTPUT_DIR = DATASET_ROOT / "output"

PREPARED_PARQUET_PATH = OUTPUT_DIR / "cuvettes_2021_prepared.parquet"
PREPARATION_AUDIT_PATH = OUTPUT_DIR / "cuvettes_2021_preparation_audit.json"

BENCHMARK_STATIC_PATH = (
    REPO_ROOT
    / "urban_graph_benchmark"
    / "outputs"
    / "mtl_311_water_v0"
    / "datasets"
    / "tract_static_features.parquet"
)

SPATIAL_FRAME_PATH = (
    REPO_ROOT
    / "data"
    / "spatial_frame_population_2021"
    / "output"
    / "clean_quebec_census_tract_spatial_frame_with_population_2021.parquet"
)

BRIDGE_OUTPUT_PATH = OUTPUT_DIR / "cuvette_patch_tract_intersections_2021.parquet"
TRACT_FEATURE_OUTPUT_PATH = OUTPUT_DIR / "tract_cuvette_features_2021.parquet"
AUDIT_OUTPUT_PATH = OUTPUT_DIR / "cuvette_tract_intersection_audit.json"

TEMP_BRIDGE_PATH = OUTPUT_DIR / ".cuvette_patch_tract_intersections_2021.parquet.tmp"
TEMP_TRACT_FEATURE_PATH = OUTPUT_DIR / ".tract_cuvette_features_2021.parquet.tmp"
TEMP_AUDIT_PATH = OUTPUT_DIR / ".cuvette_tract_intersection_audit.json.tmp"


# =============================================================================
# Output schemas
# =============================================================================


BRIDGE_FIELDS = (
    pa.field("intersection_id", pa.string(), nullable=False),
    pa.field("zone_id", pa.string(), nullable=False),
    pa.field("unit_id", pa.string(), nullable=False),
    pa.field("patch_id", pa.string(), nullable=False),
    pa.field("source_feature_index", pa.int64(), nullable=False),
    pa.field("source_dataset_year", pa.int16(), nullable=False),
    pa.field("depth_class", pa.string(), nullable=False),
    pa.field("depth_class_order", pa.int8(), nullable=False),
    pa.field("is_deep_class", pa.bool_(), nullable=False),
    pa.field("borough_name", pa.string(), nullable=False),
    pa.field("patch_area_m2", pa.float64(), nullable=False),
    pa.field("tract_area_m2", pa.float64(), nullable=False),
    pa.field("intersection_area_m2", pa.float64(), nullable=False),
    pa.field("fraction_of_patch_area", pa.float64(), nullable=False),
    pa.field("fraction_of_tract_area", pa.float64(), nullable=False),
    pa.field("geometry", pa.binary(), nullable=False),
)


TRACT_FEATURE_FIELDS = (
    pa.field("zone_id", pa.string(), nullable=False),
    pa.field("unit_id", pa.string(), nullable=False),
    pa.field("source_dataset_year", pa.int16(), nullable=False),
    pa.field("tract_area_m2", pa.float64(), nullable=False),
    pa.field("has_cuvette_patch", pa.bool_(), nullable=False),
    pa.field("cuvette_patch_count", pa.int64(), nullable=False),
    pa.field("cuvette_patch_area_m2", pa.float64(), nullable=False),
    pa.field("cuvette_patch_area_fraction", pa.float64(), nullable=False),
    pa.field("cuvette_footprint_area_m2", pa.float64(), nullable=False),
    pa.field("cuvette_footprint_area_fraction", pa.float64(), nullable=False),
    pa.field("cuvette_overlap_area_m2", pa.float64(), nullable=False),
    pa.field(
        "cuvette_overlap_fraction_of_patch_area",
        pa.float64(),
        nullable=False,
    ),
    pa.field("patch_count_0_50_mm", pa.int64(), nullable=False),
    pa.field("patch_area_0_50_mm_m2", pa.float64(), nullable=False),
    pa.field("patch_area_fraction_0_50_mm", pa.float64(), nullable=False),
    pa.field("patch_count_50_100_mm", pa.int64(), nullable=False),
    pa.field("patch_area_50_100_mm_m2", pa.float64(), nullable=False),
    pa.field("patch_area_fraction_50_100_mm", pa.float64(), nullable=False),
    pa.field("patch_count_100_300_mm", pa.int64(), nullable=False),
    pa.field("patch_area_100_300_mm_m2", pa.float64(), nullable=False),
    pa.field("patch_area_fraction_100_300_mm", pa.float64(), nullable=False),
    pa.field("patch_count_gt_300_mm", pa.int64(), nullable=False),
    pa.field("patch_area_gt_300_mm_m2", pa.float64(), nullable=False),
    pa.field("patch_area_fraction_gt_300_mm", pa.float64(), nullable=False),
    pa.field("deep_patch_count", pa.int64(), nullable=False),
    pa.field("deep_patch_area_m2", pa.float64(), nullable=False),
    pa.field("deep_patch_area_fraction", pa.float64(), nullable=False),
    pa.field("largest_patch_intersection_area_m2", pa.float64(), nullable=False),
    pa.field("mean_patch_intersection_area_m2", pa.float64(), nullable=False),
    pa.field("median_patch_intersection_area_m2", pa.float64(), nullable=False),
    pa.field("p90_patch_intersection_area_m2", pa.float64(), nullable=False),
    pa.field("max_depth_class_order", pa.int8(), nullable=False),
)


# =============================================================================
# General utilities
# =============================================================================


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file is missing: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def script_sha256() -> str:
    return sha256_file(SCRIPT_PATH)


def canonicalize_tract_id(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="strict").strip()
    else:
        text = str(value).strip()

    if not text:
        return ""

    try:
        number = Decimal(text)
    except InvalidOperation:
        return text

    if not number.is_finite():
        return ""

    quantized = number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return format(quantized, "f")


def finite_float(value: Any, *, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not numeric: {value!r}.") from exc

    if not math.isfinite(number):
        raise ValueError(f"{label} is not finite: {number!r}.")

    return number


def percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)

    if len(ordered) == 1:
        return float(ordered[0])

    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return float(ordered[lower])

    weight = position - lower
    return float(ordered[lower] + weight * (ordered[upper] - ordered[lower]))


def summarize_numeric(values: Iterable[float]) -> dict[str, float | int | None]:
    materialized = [float(value) for value in values]

    if not materialized:
        return {
            "count": 0,
            "min": None,
            "p01": None,
            "p10": None,
            "median": None,
            "p90": None,
            "p99": None,
            "max": None,
            "mean": None,
            "sum": None,
        }

    ordered = sorted(materialized)

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p01": percentile(ordered, 0.01),
        "p10": percentile(ordered, 0.10),
        "median": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p99": percentile(ordered, 0.99),
        "max": ordered[-1],
        "mean": math.fsum(ordered) / len(ordered),
        "sum": math.fsum(ordered),
    }


def exceeds_area_tolerance(a: float, b: float) -> bool:
    allowed = max(
        AREA_ABSOLUTE_TOLERANCE_M2,
        AREA_RELATIVE_TOLERANCE * max(abs(a), abs(b)),
    )
    return abs(a - b) > allowed


def require_columns(
    available_columns: Iterable[str],
    required_columns: Iterable[str],
    *,
    label: str,
) -> None:
    available = {str(column) for column in available_columns}
    missing = sorted(set(required_columns) - available)

    if missing:
        raise ValueError(
            f"{label} is missing required columns {missing}. "
            f"Available columns: {sorted(available)}"
        )


def json_counter(counter: Counter[Any]) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in sorted(counter.items(), key=lambda item: str(item[0]))
    }


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build_intersection_id(patch_id: str, zone_id: str) -> str:
    digest = hashlib.sha256()
    digest.update(b"montreal_cuvette_patch_tract_intersection_2021\0")
    digest.update(patch_id.encode("utf-8"))
    digest.update(b"\0")
    digest.update(zone_id.encode("utf-8"))
    return f"cuvtract2021_{digest.hexdigest()[:32]}"


# =============================================================================
# GeoParquet and geometry utilities
# =============================================================================


def parse_geo_metadata(schema: pa.Schema, *, label: str) -> dict[str, Any]:
    metadata = schema.metadata or {}
    raw_geo = metadata.get(b"geo")

    if raw_geo is None:
        raise ValueError(f"{label} has no GeoParquet 'geo' schema metadata.")

    try:
        geo = json.loads(raw_geo.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} has invalid GeoParquet metadata.") from exc

    if not isinstance(geo, dict):
        raise ValueError(f"{label} GeoParquet metadata is not an object.")

    return geo


def geoparquet_geometry_column_and_crs(
    schema: pa.Schema,
    *,
    label: str,
) -> tuple[str, CRS]:
    geo = parse_geo_metadata(schema, label=label)
    primary_column = geo.get("primary_column")
    columns = geo.get("columns")

    if not isinstance(primary_column, str) or not primary_column:
        raise ValueError(f"{label} has no valid GeoParquet primary geometry column.")

    if not isinstance(columns, dict) or primary_column not in columns:
        raise ValueError(
            f"{label} GeoParquet metadata does not describe {primary_column!r}."
        )

    column_metadata = columns[primary_column]

    if not isinstance(column_metadata, dict):
        raise ValueError(f"{label} geometry metadata is malformed.")

    encoding = column_metadata.get("encoding")

    if str(encoding).upper() != "WKB":
        raise ValueError(
            f"{label} geometry encoding must be WKB; observed {encoding!r}."
        )

    crs_payload = column_metadata.get("crs")

    if crs_payload is None:
        raise ValueError(f"{label} geometry CRS is missing from GeoParquet metadata.")

    try:
        crs = CRS.from_user_input(crs_payload)
    except Exception as exc:
        raise ValueError(f"Could not parse the CRS for {label}.") from exc

    return primary_column, crs


def polygon_parts(geometry: Any) -> Iterator[Any]:
    if geometry.geom_type == "Polygon":
        yield geometry
        return

    if geometry.geom_type == "MultiPolygon":
        yield from geometry.geoms
        return

    if hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from polygon_parts(child)


def extract_polygonal_geometry(geometry: Any) -> Any | None:
    parts = [part for part in polygon_parts(geometry) if not part.is_empty]

    if not parts:
        return None

    if len(parts) == 1:
        result = parts[0]
    else:
        result = unary_union(parts)

    if result.is_empty:
        return None

    if not result.is_valid:
        repaired = make_valid(result)
        parts = [part for part in polygon_parts(repaired) if not part.is_empty]

        if not parts:
            return None

        result = parts[0] if len(parts) == 1 else unary_union(parts)

    result = shapely_normalize(result)

    if result.is_empty or result.geom_type not in {"Polygon", "MultiPolygon"}:
        return None

    if not result.is_valid:
        raise ValueError("A polygonal intersection remains invalid after repair.")

    return result


def prepare_tract_geometry(geometry: Any, *, zone_id: str) -> tuple[Any, bool]:
    if geometry is None or geometry.is_empty:
        raise ValueError(f"Tract {zone_id} has an empty geometry.")

    repaired = False
    candidate = geometry

    if not candidate.is_valid:
        candidate = make_valid(candidate)
        repaired = True

    candidate = extract_polygonal_geometry(candidate)

    if candidate is None:
        raise ValueError(f"Tract {zone_id} has no polygonal geometry after repair.")

    if not candidate.is_valid:
        raise ValueError(f"Tract {zone_id} remains invalid after repair.")

    return candidate, repaired


def geometry_to_wkb(geometry: Any) -> bytes:
    return bytes(
        to_wkb(
            geometry,
            hex=False,
            output_dimension=2,
            byte_order=1,
            include_srid=False,
        )
    )


def build_geoparquet_schema(
    fields: Sequence[pa.Field],
    *,
    bbox: Sequence[float],
    script_hash: str,
    source_hashes: dict[str, str],
) -> pa.Schema:
    target_crs = CRS.from_epsg(TARGET_EPSG)
    geo_metadata = {
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon", "MultiPolygon"],
                "crs": target_crs.to_json_dict(),
                "edges": "planar",
                "bbox": [float(value) for value in bbox],
            }
        },
    }

    metadata = {
        b"geo": json.dumps(
            geo_metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"dataset_name": b"montreal_cuvette_patch_tract_intersections_2021",
        b"dataset_year": str(DATASET_YEAR).encode("ascii"),
        b"processing_script": SCRIPT_PATH.name.encode("utf-8"),
        b"processing_script_version": SCRIPT_VERSION.encode("ascii"),
        b"processing_script_sha256": script_hash.encode("ascii"),
        b"source_sha256": json.dumps(
            source_hashes,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"intersection_policy": (
            b"exact_positive_area_intersections;exclude_boundary_only_touches;"
            b"preserve_tiny_positive_intersections;target_crs_epsg2950"
        ),
    }

    return pa.schema(fields, metadata=metadata)


def build_tract_feature_schema(
    *,
    script_hash: str,
    source_hashes: dict[str, str],
) -> pa.Schema:
    metadata = {
        b"dataset_name": b"montreal_tract_cuvette_features_2021",
        b"dataset_year": str(DATASET_YEAR).encode("ascii"),
        b"processing_script": SCRIPT_PATH.name.encode("utf-8"),
        b"processing_script_version": SCRIPT_VERSION.encode("ascii"),
        b"processing_script_sha256": script_hash.encode("ascii"),
        b"source_sha256": json.dumps(
            source_hashes,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"feature_policy": (
            b"one_row_per_benchmark_zone;zero_fill_no_intersection;"
            b"patch_rows_not_physical_cuvette_reconstruction;"
            b"summed_patch_area_and_unioned_footprint_both_reported"
        ),
    }

    return pa.schema(TRACT_FEATURE_FIELDS, metadata=metadata)


# =============================================================================
# Input loading and validation
# =============================================================================


def validate_preparation_contract() -> dict[str, Any]:
    require_file(PREPARED_PARQUET_PATH)
    require_file(PREPARATION_AUDIT_PATH)

    audit = json.loads(PREPARATION_AUDIT_PATH.read_text(encoding="utf-8"))

    if audit.get("status") != "PASS":
        raise ValueError(
            "The preparation audit must have status PASS before intersection."
        )

    observed_hash = sha256_file(PREPARED_PARQUET_PATH)

    if observed_hash != EXPECTED_PREPARED_SHA256:
        raise ValueError(
            "Prepared cuvette Parquet checksum mismatch.\n"
            f"Expected: {EXPECTED_PREPARED_SHA256}\n"
            f"Observed: {observed_hash}"
        )

    parquet_file = pq.ParquetFile(PREPARED_PARQUET_PATH)

    if parquet_file.metadata.num_rows != EXPECTED_PREPARED_PATCH_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PREPARED_PATCH_COUNT:,} prepared patches, observed "
            f"{parquet_file.metadata.num_rows:,}."
        )

    require_columns(
        parquet_file.schema_arrow.names,
        PREPARED_REQUIRED_COLUMNS,
        label="Prepared cuvette Parquet",
    )

    geometry_column, prepared_crs = geoparquet_geometry_column_and_crs(
        parquet_file.schema_arrow,
        label="Prepared cuvette Parquet",
    )

    if geometry_column != "geometry":
        raise ValueError(
            f"Expected prepared geometry column 'geometry', observed {geometry_column!r}."
        )

    if prepared_crs.to_epsg() != TARGET_EPSG:
        raise ValueError(
            f"Expected prepared cuvette CRS EPSG:{TARGET_EPSG}, observed "
            f"{prepared_crs.to_string()}."
        )

    return {
        "audit": audit,
        "sha256": observed_hash,
        "row_count": parquet_file.metadata.num_rows,
        "crs": prepared_crs,
    }


def load_benchmark_zone_ids() -> tuple[list[str], dict[str, Any]]:
    require_file(BENCHMARK_STATIC_PATH)
    parquet_file = pq.ParquetFile(BENCHMARK_STATIC_PATH)
    require_columns(
        parquet_file.schema_arrow.names,
        ("zone_id",),
        label="Benchmark tract-static table",
    )

    table = pq.read_table(BENCHMARK_STATIC_PATH, columns=["zone_id"])
    raw_values = table.column("zone_id").to_pylist()
    zone_ids = [canonicalize_tract_id(value) for value in raw_values]

    blank_count = sum(not value for value in zone_ids)
    duplicate_count = len(zone_ids) - len(set(zone_ids))

    if len(zone_ids) != EXPECTED_BENCHMARK_TRACT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_BENCHMARK_TRACT_COUNT} benchmark tracts, observed "
            f"{len(zone_ids)}."
        )

    if blank_count:
        raise ValueError(f"Benchmark zone_id contains {blank_count} blank values.")

    if duplicate_count:
        raise ValueError(
            f"Benchmark zone_id contains {duplicate_count} duplicate values."
        )

    return zone_ids, {
        "path": str(BENCHMARK_STATIC_PATH),
        "sha256": sha256_file(BENCHMARK_STATIC_PATH),
        "row_count": len(zone_ids),
        "blank_zone_id_count": blank_count,
        "duplicate_zone_id_count": duplicate_count,
    }


def load_benchmark_tract_geometries(
    benchmark_zone_ids: Sequence[str],
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    require_file(SPATIAL_FRAME_PATH)
    parquet_file = pq.ParquetFile(SPATIAL_FRAME_PATH)
    geometry_column, source_crs = geoparquet_geometry_column_and_crs(
        parquet_file.schema_arrow,
        label="Census-tract spatial frame",
    )

    require_columns(
        parquet_file.schema_arrow.names,
        ("unit_id", geometry_column),
        label="Census-tract spatial frame",
    )

    table = pq.read_table(
        SPATIAL_FRAME_PATH,
        columns=["unit_id", geometry_column],
    )

    raw_unit_ids = table.column("unit_id").to_pylist()
    raw_geometries = table.column(geometry_column).to_pylist()

    spatial_by_id: dict[str, bytes] = {}
    blank_unit_id_count = 0
    duplicate_unit_id_count = 0
    null_geometry_count = 0

    for raw_unit_id, raw_geometry in zip(raw_unit_ids, raw_geometries, strict=True):
        unit_id = canonicalize_tract_id(raw_unit_id)

        if not unit_id:
            blank_unit_id_count += 1
            continue

        if unit_id in spatial_by_id:
            duplicate_unit_id_count += 1
            continue

        if raw_geometry is None:
            null_geometry_count += 1
            continue

        spatial_by_id[unit_id] = bytes(raw_geometry)

    if blank_unit_id_count:
        raise ValueError(
            f"Spatial frame contains {blank_unit_id_count} blank unit_id values."
        )

    if duplicate_unit_id_count:
        raise ValueError(
            f"Spatial frame contains {duplicate_unit_id_count} duplicate unit_id values."
        )

    if null_geometry_count:
        raise ValueError(
            f"Spatial frame contains {null_geometry_count} null geometries."
        )

    missing_zone_ids = [
        zone_id
        for zone_id in benchmark_zone_ids
        if zone_id not in spatial_by_id
    ]

    if missing_zone_ids:
        raise ValueError(
            "Benchmark tract IDs missing from the spatial frame: "
            f"{missing_zone_ids[:30]}"
        )

    selected_wkb = [spatial_by_id[zone_id] for zone_id in benchmark_zone_ids]
    source_geometries = from_wkb(np.asarray(selected_wkb, dtype=object))

    source_epsg = source_crs.to_epsg()
    transformer: Transformer | None = None

    if source_epsg != TARGET_EPSG:
        transformer = Transformer.from_crs(
            source_crs,
            CRS.from_epsg(TARGET_EPSG),
            always_xy=True,
        )

    prepared_geometries: list[Any] = []
    tract_areas: list[float] = []
    repaired_count = 0

    for zone_id, source_geometry in zip(
        benchmark_zone_ids,
        source_geometries,
        strict=True,
    ):
        geometry, repaired = prepare_tract_geometry(
            source_geometry,
            zone_id=zone_id,
        )

        if repaired:
            repaired_count += 1

        if transformer is not None:
            geometry = transform_geometry(transformer.transform, geometry)
            geometry, repaired_after_transform = prepare_tract_geometry(
                geometry,
                zone_id=zone_id,
            )
            repaired_count += int(repaired_after_transform)

        area_m2 = float(geometry.area)

        if not math.isfinite(area_m2) or area_m2 <= 0.0:
            raise ValueError(
                f"Tract {zone_id} has a non-positive or non-finite area: {area_m2!r}."
            )

        prepared_geometries.append(shapely_normalize(geometry))
        tract_areas.append(area_m2)

    if len(prepared_geometries) != EXPECTED_BENCHMARK_TRACT_COUNT:
        raise ValueError(
            "The prepared benchmark geometry count does not equal 540."
        )

    geometry_array = np.asarray(prepared_geometries, dtype=object)
    area_array = np.asarray(tract_areas, dtype=np.float64)

    bounds = [
        min(float(geometry.bounds[0]) for geometry in prepared_geometries),
        min(float(geometry.bounds[1]) for geometry in prepared_geometries),
        max(float(geometry.bounds[2]) for geometry in prepared_geometries),
        max(float(geometry.bounds[3]) for geometry in prepared_geometries),
    ]

    return (
        list(benchmark_zone_ids),
        geometry_array,
        area_array,
        {
            "path": str(SPATIAL_FRAME_PATH),
            "sha256": sha256_file(SPATIAL_FRAME_PATH),
            "source_row_count": len(raw_unit_ids),
            "source_geometry_column": geometry_column,
            "source_crs": source_crs.to_string(),
            "source_epsg": source_epsg,
            "target_epsg": TARGET_EPSG,
            "matched_benchmark_tract_count": len(prepared_geometries),
            "missing_benchmark_tract_count": len(missing_zone_ids),
            "blank_unit_id_count": blank_unit_id_count,
            "duplicate_unit_id_count": duplicate_unit_id_count,
            "null_geometry_count": null_geometry_count,
            "geometry_repair_count": repaired_count,
            "target_bounds": bounds,
            "tract_area_m2": summarize_numeric(tract_areas),
        },
    )


# =============================================================================
# Intersection and aggregation
# =============================================================================


def create_empty_aggregate() -> dict[str, Any]:
    return {
        "patch_count": 0,
        "patch_area_m2": 0.0,
        "class_counts": Counter(),
        "class_areas": defaultdict(float),
        "deep_patch_count": 0,
        "deep_patch_area_m2": 0.0,
        "largest_patch_intersection_area_m2": 0.0,
        "intersection_areas": [],
        "max_depth_class_order": 0,
        "union_chunks": [],
    }


def safe_vectorized_intersection(
    left_geometries: np.ndarray,
    right_geometries: np.ndarray,
) -> np.ndarray:
    try:
        return np.asarray(
            shapely_intersection(left_geometries, right_geometries),
            dtype=object,
        )
    except Exception:
        results: list[Any] = []

        for left, right in zip(left_geometries, right_geometries, strict=True):
            try:
                result = left.intersection(right)
            except Exception:
                result = make_valid(left).intersection(make_valid(right))
            results.append(result)

        return np.asarray(results, dtype=object)


def intersect_and_aggregate(
    *,
    benchmark_zone_ids: Sequence[str],
    tract_geometries: np.ndarray,
    tract_areas: np.ndarray,
    bridge_schema: pa.Schema,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    parquet_file = pq.ParquetFile(PREPARED_PARQUET_PATH)
    tract_tree = STRtree(tract_geometries)

    aggregates = [
        create_empty_aggregate()
        for _ in range(EXPECTED_BENCHMARK_TRACT_COUNT)
    ]

    intersection_ids: set[str] = set()
    unique_intersected_patch_ids: set[str] = set()

    class_intersection_counts: Counter[str] = Counter()
    class_intersection_areas: defaultdict[str, float] = defaultdict(float)

    candidate_pair_count = 0
    boundary_only_pair_count = 0
    positive_intersection_count = 0
    geometry_collection_intersection_count = 0
    repaired_intersection_count = 0

    patches_without_positive_intersection = 0
    patches_intersecting_one_tract = 0
    patches_intersecting_multiple_tracts = 0
    patches_fully_covered_by_benchmark = 0
    patches_partially_covered_by_benchmark = 0
    patches_overcovered_by_benchmark = 0

    total_prepared_patch_area_m2 = 0.0
    total_positive_intersection_area_m2 = 0.0

    bridge_rows_buffer: list[dict[str, Any]] = []
    bridge_intersection_areas: list[float] = []
    bridge_patch_fractions: list[float] = []
    bridge_tract_fractions: list[float] = []

    processed_patch_count = 0
    writer = pq.ParquetWriter(
        TEMP_BRIDGE_PATH,
        bridge_schema,
        compression="zstd",
        use_dictionary=[
            "zone_id",
            "unit_id",
            "depth_class",
            "borough_name",
        ],
        write_statistics=True,
    )

    def flush_bridge_rows() -> None:
        if not bridge_rows_buffer:
            return

        writer.write_table(
            pa.Table.from_pylist(bridge_rows_buffer, schema=bridge_schema),
            row_group_size=len(bridge_rows_buffer),
        )
        bridge_rows_buffer.clear()

    try:
        for batch in parquet_file.iter_batches(
            batch_size=PATCH_BATCH_SIZE,
            columns=list(PREPARED_REQUIRED_COLUMNS),
        ):
            batch_size = batch.num_rows
            columns = {
                name: batch.column(index).to_pylist()
                for index, name in enumerate(batch.schema.names)
            }

            patch_ids = [str(value) for value in columns["patch_id"]]
            source_feature_indices = [
                int(value) for value in columns["source_feature_index"]
            ]
            source_dataset_years = [
                int(value) for value in columns["source_dataset_year"]
            ]
            depth_classes = [str(value) for value in columns["depth_class"]]
            depth_class_orders = [
                int(value) for value in columns["depth_class_order"]
            ]
            deep_flags = [bool(value) for value in columns["is_deep_class"]]
            borough_names = [str(value) for value in columns["borough_name"]]
            patch_areas = np.asarray(
                [finite_float(value, label="prepared patch area") for value in columns["area_m2"]],
                dtype=np.float64,
            )
            patch_geometries = np.asarray(
                from_wkb(np.asarray(columns["geometry"], dtype=object)),
                dtype=object,
            )

            if len(patch_geometries) != batch_size:
                raise ValueError("Prepared geometry batch length mismatch.")

            if any(value not in DEPTH_CLASSES for value in depth_classes):
                unexpected = sorted(set(depth_classes) - set(DEPTH_CLASSES))
                raise ValueError(f"Unexpected prepared depth classes: {unexpected}")

            total_prepared_patch_area_m2 += float(np.sum(patch_areas))

            pair_indices = tract_tree.query(
                patch_geometries,
                predicate="intersects",
            )

            if pair_indices.size == 0:
                patches_without_positive_intersection += batch_size
                processed_patch_count += batch_size
                continue

            patch_local_indices = np.asarray(pair_indices[0], dtype=np.int64)
            tract_indices = np.asarray(pair_indices[1], dtype=np.int64)
            candidate_pair_count += len(patch_local_indices)

            raw_intersections = safe_vectorized_intersection(
                patch_geometries[patch_local_indices],
                tract_geometries[tract_indices],
            )
            raw_areas = np.asarray(shapely_area(raw_intersections), dtype=np.float64)

            per_patch_positive_count = np.zeros(batch_size, dtype=np.int32)
            per_patch_intersection_area = np.zeros(batch_size, dtype=np.float64)
            batch_union_geometries: dict[int, list[Any]] = defaultdict(list)

            for candidate_index in range(len(patch_local_indices)):
                local_patch_index = int(patch_local_indices[candidate_index])
                tract_index = int(tract_indices[candidate_index])
                raw_area = float(raw_areas[candidate_index])

                if (
                    not math.isfinite(raw_area)
                    or raw_area <= MIN_POSITIVE_INTERSECTION_AREA_M2
                ):
                    boundary_only_pair_count += 1
                    continue

                raw_intersection = raw_intersections[candidate_index]

                if raw_intersection.geom_type == "GeometryCollection":
                    geometry_collection_intersection_count += 1

                polygonal_intersection = extract_polygonal_geometry(
                    raw_intersection
                )

                if polygonal_intersection is None:
                    boundary_only_pair_count += 1
                    continue

                if not polygonal_intersection.equals_exact(
                    raw_intersection,
                    tolerance=0.0,
                ):
                    repaired_intersection_count += 1

                intersection_area_m2 = float(polygonal_intersection.area)

                if (
                    not math.isfinite(intersection_area_m2)
                    or intersection_area_m2 <= MIN_POSITIVE_INTERSECTION_AREA_M2
                ):
                    boundary_only_pair_count += 1
                    continue

                patch_id = patch_ids[local_patch_index]
                zone_id = benchmark_zone_ids[tract_index]
                patch_area_m2 = float(patch_areas[local_patch_index])
                tract_area_m2 = float(tract_areas[tract_index])
                depth_class = depth_classes[local_patch_index]
                depth_class_order = depth_class_orders[local_patch_index]
                is_deep_class = deep_flags[local_patch_index]

                fraction_of_patch_area = intersection_area_m2 / patch_area_m2
                fraction_of_tract_area = intersection_area_m2 / tract_area_m2

                if fraction_of_patch_area < -FRACTION_TOLERANCE:
                    raise ValueError("Negative patch-area fraction produced.")

                if fraction_of_patch_area > 1.0 + FRACTION_TOLERANCE:
                    raise ValueError(
                        "An intersection exceeds its source patch area beyond tolerance: "
                        f"patch_id={patch_id}, zone_id={zone_id}, "
                        f"fraction={fraction_of_patch_area}."
                    )

                if fraction_of_tract_area < -FRACTION_TOLERANCE:
                    raise ValueError("Negative tract-area fraction produced.")

                if fraction_of_tract_area > 1.0 + FRACTION_TOLERANCE:
                    raise ValueError(
                        "An individual intersection exceeds its tract area beyond tolerance: "
                        f"patch_id={patch_id}, zone_id={zone_id}, "
                        f"fraction={fraction_of_tract_area}."
                    )

                fraction_of_patch_area = min(max(fraction_of_patch_area, 0.0), 1.0)
                fraction_of_tract_area = min(max(fraction_of_tract_area, 0.0), 1.0)

                intersection_id = build_intersection_id(patch_id, zone_id)

                if intersection_id in intersection_ids:
                    raise ValueError(
                        "Duplicate patch/tract intersection produced: "
                        f"{intersection_id}."
                    )

                intersection_ids.add(intersection_id)
                unique_intersected_patch_ids.add(patch_id)

                geometry_wkb = geometry_to_wkb(polygonal_intersection)

                bridge_rows_buffer.append(
                    {
                        "intersection_id": intersection_id,
                        "zone_id": zone_id,
                        "unit_id": zone_id,
                        "patch_id": patch_id,
                        "source_feature_index": source_feature_indices[
                            local_patch_index
                        ],
                        "source_dataset_year": source_dataset_years[
                            local_patch_index
                        ],
                        "depth_class": depth_class,
                        "depth_class_order": depth_class_order,
                        "is_deep_class": is_deep_class,
                        "borough_name": borough_names[local_patch_index],
                        "patch_area_m2": patch_area_m2,
                        "tract_area_m2": tract_area_m2,
                        "intersection_area_m2": intersection_area_m2,
                        "fraction_of_patch_area": fraction_of_patch_area,
                        "fraction_of_tract_area": fraction_of_tract_area,
                        "geometry": geometry_wkb,
                    }
                )

                positive_intersection_count += 1
                total_positive_intersection_area_m2 += intersection_area_m2
                bridge_intersection_areas.append(intersection_area_m2)
                bridge_patch_fractions.append(fraction_of_patch_area)
                bridge_tract_fractions.append(fraction_of_tract_area)

                per_patch_positive_count[local_patch_index] += 1
                per_patch_intersection_area[local_patch_index] += (
                    intersection_area_m2
                )

                aggregate = aggregates[tract_index]
                aggregate["patch_count"] += 1
                aggregate["patch_area_m2"] += intersection_area_m2
                aggregate["class_counts"][depth_class] += 1
                aggregate["class_areas"][depth_class] += intersection_area_m2
                aggregate["intersection_areas"].append(intersection_area_m2)
                aggregate["largest_patch_intersection_area_m2"] = max(
                    aggregate["largest_patch_intersection_area_m2"],
                    intersection_area_m2,
                )
                aggregate["max_depth_class_order"] = max(
                    aggregate["max_depth_class_order"],
                    depth_class_order,
                )

                if is_deep_class:
                    aggregate["deep_patch_count"] += 1
                    aggregate["deep_patch_area_m2"] += intersection_area_m2

                class_intersection_counts[depth_class] += 1
                class_intersection_areas[depth_class] += intersection_area_m2
                batch_union_geometries[tract_index].append(
                    polygonal_intersection
                )

                if len(bridge_rows_buffer) >= BRIDGE_ROW_GROUP_SIZE:
                    flush_bridge_rows()

            for tract_index, geometries in batch_union_geometries.items():
                union_chunk = extract_polygonal_geometry(unary_union(geometries))

                if union_chunk is None:
                    raise ValueError(
                        f"Could not build a positive-area union chunk for tract "
                        f"{benchmark_zone_ids[tract_index]}."
                    )

                aggregates[tract_index]["union_chunks"].append(union_chunk)

            for local_patch_index in range(batch_size):
                positive_count = int(per_patch_positive_count[local_patch_index])

                if positive_count == 0:
                    patches_without_positive_intersection += 1
                    continue

                if positive_count == 1:
                    patches_intersecting_one_tract += 1
                else:
                    patches_intersecting_multiple_tracts += 1

                covered_area = float(
                    per_patch_intersection_area[local_patch_index]
                )
                patch_area = float(patch_areas[local_patch_index])

                if covered_area > patch_area and exceeds_area_tolerance(
                    covered_area,
                    patch_area,
                ):
                    patches_overcovered_by_benchmark += 1
                elif exceeds_area_tolerance(covered_area, patch_area):
                    patches_partially_covered_by_benchmark += 1
                else:
                    patches_fully_covered_by_benchmark += 1

            processed_patch_count += batch_size

            if (
                processed_patch_count % PROGRESS_INTERVAL == 0
                or processed_patch_count == EXPECTED_PREPARED_PATCH_COUNT
            ):
                print(
                    f"Intersected {processed_patch_count:,}/"
                    f"{EXPECTED_PREPARED_PATCH_COUNT:,} patches; "
                    f"kept {positive_intersection_count:,} positive-area "
                    "patch/tract intersections.",
                    flush=True,
                )

        flush_bridge_rows()
    finally:
        writer.close()

    if processed_patch_count != EXPECTED_PREPARED_PATCH_COUNT:
        raise ValueError(
            f"Expected to process {EXPECTED_PREPARED_PATCH_COUNT:,} patches, "
            f"processed {processed_patch_count:,}."
        )

    if patches_overcovered_by_benchmark:
        raise ValueError(
            f"{patches_overcovered_by_benchmark} patches were overcovered by "
            "benchmark tract intersections. Review tract topology before continuing."
        )

    tract_feature_rows: list[dict[str, Any]] = []
    footprint_areas: list[float] = []
    overlap_areas: list[float] = []

    for tract_index, zone_id in enumerate(benchmark_zone_ids):
        aggregate = aggregates[tract_index]
        tract_area_m2 = float(tract_areas[tract_index])
        patch_area_m2 = float(aggregate["patch_area_m2"])
        union_chunks = aggregate["union_chunks"]

        if union_chunks:
            footprint_geometry = extract_polygonal_geometry(
                unary_union(union_chunks)
            )

            if footprint_geometry is None:
                raise ValueError(
                    f"Could not build the final cuvette footprint for tract {zone_id}."
                )

            footprint_area_m2 = float(footprint_geometry.area)
        else:
            footprint_area_m2 = 0.0

        if footprint_area_m2 > tract_area_m2 and exceeds_area_tolerance(
            footprint_area_m2,
            tract_area_m2,
        ):
            raise ValueError(
                f"Cuvette footprint exceeds tract area for {zone_id}: "
                f"{footprint_area_m2} > {tract_area_m2}."
            )

        footprint_area_m2 = min(footprint_area_m2, tract_area_m2)
        overlap_area_m2 = max(0.0, patch_area_m2 - footprint_area_m2)
        intersection_areas = aggregate["intersection_areas"]

        class_counts: Counter[str] = aggregate["class_counts"]
        class_areas: defaultdict[str, float] = aggregate["class_areas"]

        row = {
            "zone_id": zone_id,
            "unit_id": zone_id,
            "source_dataset_year": DATASET_YEAR,
            "tract_area_m2": tract_area_m2,
            "has_cuvette_patch": bool(aggregate["patch_count"]),
            "cuvette_patch_count": int(aggregate["patch_count"]),
            "cuvette_patch_area_m2": patch_area_m2,
            "cuvette_patch_area_fraction": patch_area_m2 / tract_area_m2,
            "cuvette_footprint_area_m2": footprint_area_m2,
            "cuvette_footprint_area_fraction": (
                footprint_area_m2 / tract_area_m2
            ),
            "cuvette_overlap_area_m2": overlap_area_m2,
            "cuvette_overlap_fraction_of_patch_area": (
                overlap_area_m2 / patch_area_m2
                if patch_area_m2 > 0.0
                else 0.0
            ),
            "patch_count_0_50_mm": int(class_counts["0_50_mm"]),
            "patch_area_0_50_mm_m2": float(class_areas["0_50_mm"]),
            "patch_area_fraction_0_50_mm": (
                float(class_areas["0_50_mm"]) / tract_area_m2
            ),
            "patch_count_50_100_mm": int(class_counts["50_100_mm"]),
            "patch_area_50_100_mm_m2": float(class_areas["50_100_mm"]),
            "patch_area_fraction_50_100_mm": (
                float(class_areas["50_100_mm"]) / tract_area_m2
            ),
            "patch_count_100_300_mm": int(class_counts["100_300_mm"]),
            "patch_area_100_300_mm_m2": float(
                class_areas["100_300_mm"]
            ),
            "patch_area_fraction_100_300_mm": (
                float(class_areas["100_300_mm"]) / tract_area_m2
            ),
            "patch_count_gt_300_mm": int(class_counts["gt_300_mm"]),
            "patch_area_gt_300_mm_m2": float(class_areas["gt_300_mm"]),
            "patch_area_fraction_gt_300_mm": (
                float(class_areas["gt_300_mm"]) / tract_area_m2
            ),
            "deep_patch_count": int(aggregate["deep_patch_count"]),
            "deep_patch_area_m2": float(aggregate["deep_patch_area_m2"]),
            "deep_patch_area_fraction": (
                float(aggregate["deep_patch_area_m2"]) / tract_area_m2
            ),
            "largest_patch_intersection_area_m2": float(
                aggregate["largest_patch_intersection_area_m2"]
            ),
            "mean_patch_intersection_area_m2": (
                math.fsum(intersection_areas) / len(intersection_areas)
                if intersection_areas
                else 0.0
            ),
            "median_patch_intersection_area_m2": percentile(
                intersection_areas,
                0.50,
            ),
            "p90_patch_intersection_area_m2": percentile(
                intersection_areas,
                0.90,
            ),
            "max_depth_class_order": int(
                aggregate["max_depth_class_order"]
            ),
        }

        tract_feature_rows.append(row)
        footprint_areas.append(footprint_area_m2)
        overlap_areas.append(overlap_area_m2)

    bridge_metadata = pq.ParquetFile(TEMP_BRIDGE_PATH).metadata

    if bridge_metadata.num_rows != positive_intersection_count:
        raise ValueError(
            "Bridge Parquet row count differs from the in-memory positive "
            "intersection count."
        )

    bridge_area_sum_from_tracts = math.fsum(
        float(row["cuvette_patch_area_m2"])
        for row in tract_feature_rows
    )

    if exceeds_area_tolerance(
        bridge_area_sum_from_tracts,
        total_positive_intersection_area_m2,
    ):
        raise ValueError(
            "Tract aggregate patch area does not equal the bridge intersection area."
        )

    return tract_feature_rows, {
        "processed_patch_count": processed_patch_count,
        "candidate_pair_count": candidate_pair_count,
        "boundary_only_pair_count": boundary_only_pair_count,
        "positive_intersection_count": positive_intersection_count,
        "unique_intersection_id_count": len(intersection_ids),
        "unique_intersected_patch_count": len(unique_intersected_patch_ids),
        "patches_without_positive_intersection": (
            patches_without_positive_intersection
        ),
        "patches_intersecting_one_tract": patches_intersecting_one_tract,
        "patches_intersecting_multiple_tracts": (
            patches_intersecting_multiple_tracts
        ),
        "patches_fully_covered_by_benchmark": (
            patches_fully_covered_by_benchmark
        ),
        "patches_partially_covered_by_benchmark": (
            patches_partially_covered_by_benchmark
        ),
        "patches_overcovered_by_benchmark": (
            patches_overcovered_by_benchmark
        ),
        "geometry_collection_intersection_count": (
            geometry_collection_intersection_count
        ),
        "polygonal_extraction_or_normalization_count": (
            repaired_intersection_count
        ),
        "class_intersection_counts": json_counter(
            class_intersection_counts
        ),
        "class_intersection_area_m2": {
            depth_class: float(class_intersection_areas[depth_class])
            for depth_class in DEPTH_CLASSES
        },
        "total_prepared_patch_area_m2": total_prepared_patch_area_m2,
        "total_positive_intersection_area_m2": (
            total_positive_intersection_area_m2
        ),
        "benchmark_coverage_fraction_of_prepared_patch_area": (
            total_positive_intersection_area_m2
            / total_prepared_patch_area_m2
            if total_prepared_patch_area_m2 > 0.0
            else 0.0
        ),
        "intersection_area_m2": summarize_numeric(
            bridge_intersection_areas
        ),
        "fraction_of_patch_area": summarize_numeric(
            bridge_patch_fractions
        ),
        "fraction_of_tract_area": summarize_numeric(
            bridge_tract_fractions
        ),
        "tract_patch_area_m2": summarize_numeric(
            row["cuvette_patch_area_m2"]
            for row in tract_feature_rows
        ),
        "tract_footprint_area_m2": summarize_numeric(footprint_areas),
        "tract_overlap_area_m2": summarize_numeric(overlap_areas),
        "tracts_with_positive_intersection": sum(
            bool(row["has_cuvette_patch"])
            for row in tract_feature_rows
        ),
        "tracts_without_positive_intersection": sum(
            not bool(row["has_cuvette_patch"])
            for row in tract_feature_rows
        ),
    }


# =============================================================================
# Main orchestration
# =============================================================================


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for temporary_path in (
        TEMP_BRIDGE_PATH,
        TEMP_TRACT_FEATURE_PATH,
        TEMP_AUDIT_PATH,
    ):
        if temporary_path.exists():
            temporary_path.unlink()

    for input_path in (
        PREPARED_PARQUET_PATH,
        PREPARATION_AUDIT_PATH,
        BENCHMARK_STATIC_PATH,
        SPATIAL_FRAME_PATH,
    ):
        require_file(input_path)

    script_hash = script_sha256()
    preparation_contract = validate_preparation_contract()
    benchmark_zone_ids, benchmark_audit = load_benchmark_zone_ids()
    (
        geometry_unit_ids,
        tract_geometries,
        tract_areas,
        spatial_audit,
    ) = load_benchmark_tract_geometries(benchmark_zone_ids)

    if geometry_unit_ids != list(benchmark_zone_ids):
        raise ValueError(
            "The tract-geometry row order does not match benchmark zone order."
        )

    source_hashes = {
        "cuvettes_2021_prepared.parquet": preparation_contract["sha256"],
        "tract_static_features.parquet": benchmark_audit["sha256"],
        SPATIAL_FRAME_PATH.name: spatial_audit["sha256"],
    }

    bridge_schema = build_geoparquet_schema(
        BRIDGE_FIELDS,
        bbox=spatial_audit["target_bounds"],
        script_hash=script_hash,
        source_hashes=source_hashes,
    )

    try:
        tract_feature_rows, intersection_audit = intersect_and_aggregate(
            benchmark_zone_ids=benchmark_zone_ids,
            tract_geometries=tract_geometries,
            tract_areas=tract_areas,
            bridge_schema=bridge_schema,
        )

        if len(tract_feature_rows) != EXPECTED_BENCHMARK_TRACT_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_BENCHMARK_TRACT_COUNT} tract feature rows, "
                f"observed {len(tract_feature_rows)}."
            )

        output_zone_ids = [str(row["zone_id"]) for row in tract_feature_rows]

        if output_zone_ids != list(benchmark_zone_ids):
            raise ValueError(
                "Tract feature output does not preserve benchmark row order."
            )

        if len(output_zone_ids) != len(set(output_zone_ids)):
            raise ValueError("Tract feature output contains duplicate zone_id values.")

        for row in tract_feature_rows:
            footprint_fraction = float(row["cuvette_footprint_area_fraction"])

            if not -FRACTION_TOLERANCE <= footprint_fraction <= 1.0 + FRACTION_TOLERANCE:
                raise ValueError(
                    "A tract footprint fraction falls outside [0, 1]: "
                    f"zone_id={row['zone_id']}, value={footprint_fraction}."
                )

            overlap_fraction = float(
                row["cuvette_overlap_fraction_of_patch_area"]
            )

            if not -FRACTION_TOLERANCE <= overlap_fraction <= 1.0 + FRACTION_TOLERANCE:
                raise ValueError(
                    "A tract overlap fraction falls outside [0, 1]: "
                    f"zone_id={row['zone_id']}, value={overlap_fraction}."
                )

        tract_feature_schema = build_tract_feature_schema(
            script_hash=script_hash,
            source_hashes=source_hashes,
        )
        tract_feature_table = pa.Table.from_pylist(
            tract_feature_rows,
            schema=tract_feature_schema,
        )
        pq.write_table(
            tract_feature_table,
            TEMP_TRACT_FEATURE_PATH,
            compression="zstd",
            use_dictionary=["zone_id", "unit_id"],
            write_statistics=True,
            row_group_size=EXPECTED_BENCHMARK_TRACT_COUNT,
        )

        tract_feature_metadata = pq.ParquetFile(
            TEMP_TRACT_FEATURE_PATH
        ).metadata

        if tract_feature_metadata.num_rows != EXPECTED_BENCHMARK_TRACT_COUNT:
            raise ValueError(
                "Temporary tract-feature Parquet does not contain exactly 540 rows."
            )

        os.replace(TEMP_BRIDGE_PATH, BRIDGE_OUTPUT_PATH)
        os.replace(TEMP_TRACT_FEATURE_PATH, TRACT_FEATURE_OUTPUT_PATH)

        bridge_hash = sha256_file(BRIDGE_OUTPUT_PATH)
        tract_feature_hash = sha256_file(TRACT_FEATURE_OUTPUT_PATH)

        audit = {
            "report_schema_version": "1.0",
            "status": "PASS",
            "dataset": {
                "name": (
                    "Montréal 2021 runoff-retention depth patches joined to "
                    "the Montréal 311 benchmark tract universe"
                ),
                "year": DATASET_YEAR,
                "target_crs_epsg": TARGET_EPSG,
            },
            "processor": {
                "file": SCRIPT_PATH.name,
                "version": SCRIPT_VERSION,
                "sha256": script_hash,
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "pyarrow_version": pa.__version__,
                "shapely_version": shapely.__version__,
                "pyproj_version": pyproj.__version__,
            },
            "policy": {
                "benchmark_universe_preserved": True,
                "benchmark_row_order_preserved": True,
                "expected_benchmark_tract_count": (
                    EXPECTED_BENCHMARK_TRACT_COUNT
                ),
                "positive_area_intersections_only": True,
                "boundary_only_touches_excluded": True,
                "tiny_positive_intersections_preserved": True,
                "minimum_positive_intersection_area_m2": (
                    MIN_POSITIVE_INTERSECTION_AREA_M2
                ),
                "patch_rows_interpreted_as_physical_cuvettes": False,
                "physical_cuvette_reconstruction_performed": False,
                "summed_patch_area_reported": True,
                "unioned_footprint_area_reported": True,
                "input_files_modified": False,
                "outputs_written_only_under_dataset_output_folder": True,
            },
            "inputs": {
                "prepared_cuvettes": {
                    "path": str(PREPARED_PARQUET_PATH),
                    "sha256": preparation_contract["sha256"],
                    "row_count": preparation_contract["row_count"],
                    "crs": preparation_contract["crs"].to_string(),
                    "preparation_audit_path": str(PREPARATION_AUDIT_PATH),
                    "preparation_audit_status": preparation_contract["audit"].get(
                        "status"
                    ),
                },
                "benchmark_static": benchmark_audit,
                "spatial_frame": spatial_audit,
            },
            "join_contract": {
                "benchmark_identifier": "zone_id",
                "spatial_frame_identifier": "unit_id",
                "canonicalization": (
                    "numeric census-tract identifiers normalized to two "
                    "decimal places"
                ),
                "benchmark_tract_count": len(benchmark_zone_ids),
                "matched_geometry_count": spatial_audit[
                    "matched_benchmark_tract_count"
                ],
                "missing_geometry_count": spatial_audit[
                    "missing_benchmark_tract_count"
                ],
                "duplicate_benchmark_zone_id_count": benchmark_audit[
                    "duplicate_zone_id_count"
                ],
                "duplicate_spatial_unit_id_count": spatial_audit[
                    "duplicate_unit_id_count"
                ],
            },
            "intersection": intersection_audit,
            "validation": {
                "benchmark_has_exactly_540_rows": (
                    len(benchmark_zone_ids)
                    == EXPECTED_BENCHMARK_TRACT_COUNT
                ),
                "all_benchmark_tracts_have_geometry": (
                    spatial_audit["missing_benchmark_tract_count"] == 0
                ),
                "tract_feature_output_has_exactly_540_rows": (
                    len(tract_feature_rows)
                    == EXPECTED_BENCHMARK_TRACT_COUNT
                ),
                "tract_feature_zone_ids_unique": (
                    len(output_zone_ids) == len(set(output_zone_ids))
                ),
                "tract_feature_order_matches_benchmark": (
                    output_zone_ids == list(benchmark_zone_ids)
                ),
                "intersection_ids_unique": (
                    intersection_audit["positive_intersection_count"]
                    == intersection_audit["unique_intersection_id_count"]
                ),
                "no_patch_overcoverage_across_tracts": (
                    intersection_audit["patches_overcovered_by_benchmark"] == 0
                ),
                "all_footprint_fractions_within_zero_one": all(
                    -FRACTION_TOLERANCE
                    <= float(row["cuvette_footprint_area_fraction"])
                    <= 1.0 + FRACTION_TOLERANCE
                    for row in tract_feature_rows
                ),
                "all_missing_tract_features_zero_filled": all(
                    row["has_cuvette_patch"]
                    or (
                        row["cuvette_patch_count"] == 0
                        and row["cuvette_patch_area_m2"] == 0.0
                        and row["cuvette_footprint_area_m2"] == 0.0
                    )
                    for row in tract_feature_rows
                ),
            },
            "outputs": {
                "bridge": {
                    "path": str(BRIDGE_OUTPUT_PATH),
                    "row_count": pq.ParquetFile(
                        BRIDGE_OUTPUT_PATH
                    ).metadata.num_rows,
                    "size_bytes": BRIDGE_OUTPUT_PATH.stat().st_size,
                    "sha256": bridge_hash,
                },
                "tract_features": {
                    "path": str(TRACT_FEATURE_OUTPUT_PATH),
                    "row_count": pq.ParquetFile(
                        TRACT_FEATURE_OUTPUT_PATH
                    ).metadata.num_rows,
                    "size_bytes": TRACT_FEATURE_OUTPUT_PATH.stat().st_size,
                    "sha256": tract_feature_hash,
                },
                "audit": {
                    "path": str(AUDIT_OUTPUT_PATH),
                },
            },
            "next_stage_contract": {
                "tract_feature_primary_identifier": "zone_id",
                "tract_feature_row_count": EXPECTED_BENCHMARK_TRACT_COUNT,
                "tract_feature_join_cardinality": "one_to_one",
                "bridge_primary_identifier": "intersection_id",
                "bridge_patch_identifier": "patch_id",
                "bridge_tract_identifier": "zone_id",
                "bridge_geometry_column": "geometry",
                "bridge_geometry_encoding": "WKB",
                "bridge_crs_epsg": TARGET_EPSG,
                "physical_cuvette_count_available": False,
                "reason_physical_cuvette_count_unavailable": (
                    "Source rows are depth-class polygon patches. Connected "
                    "patch reconstruction has not yet been performed."
                ),
            },
        }

        failed_validation = [
            name
            for name, passed in audit["validation"].items()
            if not passed
        ]

        if failed_validation:
            raise ValueError(
                f"Final validation failed: {failed_validation}."
            )

        atomic_json_write(AUDIT_OUTPUT_PATH, audit)

    except Exception:
        for temporary_path in (
            TEMP_BRIDGE_PATH,
            TEMP_TRACT_FEATURE_PATH,
            TEMP_AUDIT_PATH,
        ):
            if temporary_path.exists():
                temporary_path.unlink()
        raise

    print("===== CUVETTE PATCH / BENCHMARK TRACT INTERSECTION =====")
    print("status: PASS")
    print(f"benchmark tracts: {EXPECTED_BENCHMARK_TRACT_COUNT:,}")
    print(
        "positive patch/tract intersections: "
        f"{intersection_audit['positive_intersection_count']:,}"
    )
    print(
        "unique intersected patches: "
        f"{intersection_audit['unique_intersected_patch_count']:,}"
    )
    print(
        "patches outside the benchmark universe: "
        f"{intersection_audit['patches_without_positive_intersection']:,}"
    )
    print(f"bridge: {BRIDGE_OUTPUT_PATH}")
    print(f"tract features: {TRACT_FEATURE_OUTPUT_PATH}")
    print(f"audit: {AUDIT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
