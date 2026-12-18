"""
Reconstruct connected physical runoff-retention depressions from the prepared
Montréal 2021 depth-class polygon patches.

Inputs
------
data/external/montreal_cuvettes_retention_eau_ruissellement/output/
    cuvettes_2021_prepared.parquet
    cuvettes_2021_preparation_audit.json
    cuvette_patch_tract_intersections_2021.parquet
    tract_cuvette_features_2021.parquet
    cuvette_tract_intersection_audit.json

Outputs
-------
data/external/montreal_cuvettes_retention_eau_ruissellement/output/
    physical_cuvettes_2021.parquet
    physical_cuvette_patch_membership_2021.parquet
    physical_cuvette_tract_intersections_2021.parquet
    tract_physical_cuvette_features_2021.parquet
    physical_cuvette_reconstruction_audit.json

Reconstruction policy
---------------------
A physical cuvette is defined here as one connected component of prepared
polygon patches where adjacency requires either:

1. positive polygon-overlap area; or
2. a shared boundary segment with positive length.

Patches that meet only at isolated points are deliberately not connected.
This reconstructs contiguous mapped depression footprints; it does not infer
hydraulic catchments, flow paths, sewer connectivity, or observed flooding.

The script is deterministic, preserves every prepared patch exactly once,
uses EPSG:2950 planar geometry, writes only under output/, and commits outputs
atomically after all validation checks pass.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter, defaultdict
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
    from pyproj import CRS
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
        length as shapely_length,
        make_valid,
        normalize as shapely_normalize,
        to_wkb,
    )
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

EXPECTED_PREPARED_PATCH_COUNT = 410_694
EXPECTED_PATCH_TRACT_INTERSECTION_COUNT = 420_425
EXPECTED_BENCHMARK_TRACT_COUNT = 540

EXPECTED_PREPARED_SHA256 = (
    "f7e9fe533fc56ba298c4a85ca953dbb643a69f0b7717fafaf7853ac116f40195"
)
EXPECTED_PATCH_TRACT_BRIDGE_SHA256 = (
    "8dd6c9bd09ae6cbfa8dd4846809c3dc5da892604f785c925d0fafa5474e8f58a"
)
EXPECTED_PATCH_TRACT_FEATURE_SHA256 = (
    "4229ff92adf6c6abbfc9bc4b1e3a96eeb8a81cef94414bbe6ebad3b2174e6ac7"
)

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

DEPTH_CLASS_FROM_ORDER = {
    value: key for key, value in DEPTH_CLASS_ORDERS.items()
}

EXPECTED_PREPARED_CLASS_COUNTS = {
    "0_50_mm": 59_446,
    "50_100_mm": 83_875,
    "100_300_mm": 166_461,
    "gt_300_mm": 100_912,
}

CONNECTIVITY_QUERY_BATCH_SIZE = 5_000
OUTPUT_ROW_GROUP_SIZE = 10_000
PROGRESS_INTERVAL = 25_000

# Any genuinely positive polygon overlap connects two patches. The prepared
# source is effectively non-overlapping, but this rule makes the connectivity
# contract complete and auditable.
MIN_POSITIVE_OVERLAP_AREA_M2 = 1e-12

# Shared linear contact connects patches; point-only contact does not. This
# threshold rejects floating-point zero while preserving any meaningful edge.
MIN_SHARED_BOUNDARY_LENGTH_M = 1e-8

AREA_ABSOLUTE_TOLERANCE_M2 = 1e-6
AREA_RELATIVE_TOLERANCE = 1e-9
FRACTION_TOLERANCE = 1e-9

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

PATCH_TRACT_REQUIRED_COLUMNS = (
    "zone_id",
    "unit_id",
    "patch_id",
    "tract_area_m2",
    "intersection_area_m2",
    "geometry",
)

PATCH_TRACT_FEATURE_REQUIRED_COLUMNS = (
    "zone_id",
    "unit_id",
    "tract_area_m2",
    "cuvette_patch_area_m2",
    "cuvette_footprint_area_m2",
)


# =============================================================================
# Paths
# =============================================================================


SCRIPT_PATH = Path(__file__).resolve()
DATASET_ROOT = SCRIPT_PATH.parent
OUTPUT_DIR = DATASET_ROOT / "output"

PREPARED_PATH = OUTPUT_DIR / "cuvettes_2021_prepared.parquet"
PREPARATION_AUDIT_PATH = OUTPUT_DIR / "cuvettes_2021_preparation_audit.json"

PATCH_TRACT_BRIDGE_PATH = (
    OUTPUT_DIR / "cuvette_patch_tract_intersections_2021.parquet"
)
PATCH_TRACT_FEATURE_PATH = OUTPUT_DIR / "tract_cuvette_features_2021.parquet"
PATCH_TRACT_AUDIT_PATH = OUTPUT_DIR / "cuvette_tract_intersection_audit.json"

PHYSICAL_CUVETTES_PATH = OUTPUT_DIR / "physical_cuvettes_2021.parquet"
PATCH_MEMBERSHIP_PATH = (
    OUTPUT_DIR / "physical_cuvette_patch_membership_2021.parquet"
)
PHYSICAL_TRACT_BRIDGE_PATH = (
    OUTPUT_DIR / "physical_cuvette_tract_intersections_2021.parquet"
)
TRACT_PHYSICAL_FEATURE_PATH = (
    OUTPUT_DIR / "tract_physical_cuvette_features_2021.parquet"
)
RECONSTRUCTION_AUDIT_PATH = (
    OUTPUT_DIR / "physical_cuvette_reconstruction_audit.json"
)

TEMP_PHYSICAL_CUVETTES_PATH = (
    OUTPUT_DIR / ".physical_cuvettes_2021.parquet.tmp"
)
TEMP_PATCH_MEMBERSHIP_PATH = (
    OUTPUT_DIR / ".physical_cuvette_patch_membership_2021.parquet.tmp"
)
TEMP_PHYSICAL_TRACT_BRIDGE_PATH = (
    OUTPUT_DIR / ".physical_cuvette_tract_intersections_2021.parquet.tmp"
)
TEMP_TRACT_PHYSICAL_FEATURE_PATH = (
    OUTPUT_DIR / ".tract_physical_cuvette_features_2021.parquet.tmp"
)
TEMP_RECONSTRUCTION_AUDIT_PATH = (
    OUTPUT_DIR / ".physical_cuvette_reconstruction_audit.json.tmp"
)

TEMP_OUTPUTS = (
    TEMP_PHYSICAL_CUVETTES_PATH,
    TEMP_PATCH_MEMBERSHIP_PATH,
    TEMP_PHYSICAL_TRACT_BRIDGE_PATH,
    TEMP_TRACT_PHYSICAL_FEATURE_PATH,
    TEMP_RECONSTRUCTION_AUDIT_PATH,
)


# =============================================================================
# Output schemas
# =============================================================================


PHYSICAL_CUVETTE_FIELDS = (
    pa.field("physical_cuvette_id", pa.string(), nullable=False),
    pa.field("source_dataset_year", pa.int16(), nullable=False),
    pa.field("patch_count", pa.int32(), nullable=False),
    pa.field("borough_count", pa.int16(), nullable=False),
    pa.field("borough_names", pa.list_(pa.string()), nullable=False),
    pa.field("max_depth_class", pa.string(), nullable=False),
    pa.field("max_depth_class_order", pa.int8(), nullable=False),
    pa.field("has_deep_patch", pa.bool_(), nullable=False),
    pa.field("deep_patch_count", pa.int32(), nullable=False),
    pa.field("patch_count_0_50_mm", pa.int32(), nullable=False),
    pa.field("patch_count_50_100_mm", pa.int32(), nullable=False),
    pa.field("patch_count_100_300_mm", pa.int32(), nullable=False),
    pa.field("patch_count_gt_300_mm", pa.int32(), nullable=False),
    pa.field("component_patch_area_sum_m2", pa.float64(), nullable=False),
    pa.field("area_m2", pa.float64(), nullable=False),
    pa.field("component_overlap_area_m2", pa.float64(), nullable=False),
    pa.field("perimeter_m", pa.float64(), nullable=False),
    pa.field("area_0_50_mm_m2", pa.float64(), nullable=False),
    pa.field("area_50_100_mm_m2", pa.float64(), nullable=False),
    pa.field("area_100_300_mm_m2", pa.float64(), nullable=False),
    pa.field("area_gt_300_mm_m2", pa.float64(), nullable=False),
    pa.field("area_fraction_0_50_mm", pa.float64(), nullable=False),
    pa.field("area_fraction_50_100_mm", pa.float64(), nullable=False),
    pa.field("area_fraction_100_300_mm", pa.float64(), nullable=False),
    pa.field("area_fraction_gt_300_mm", pa.float64(), nullable=False),
    pa.field("deep_class_area_m2", pa.float64(), nullable=False),
    pa.field("deep_class_area_fraction", pa.float64(), nullable=False),
    pa.field("centroid_x", pa.float64(), nullable=False),
    pa.field("centroid_y", pa.float64(), nullable=False),
    pa.field("min_x", pa.float64(), nullable=False),
    pa.field("min_y", pa.float64(), nullable=False),
    pa.field("max_x", pa.float64(), nullable=False),
    pa.field("max_y", pa.float64(), nullable=False),
    pa.field("geometry_type", pa.string(), nullable=False),
    pa.field("polygon_component_count", pa.int32(), nullable=False),
    pa.field("geometry", pa.binary(), nullable=False),
)

PATCH_MEMBERSHIP_FIELDS = (
    pa.field("physical_cuvette_id", pa.string(), nullable=False),
    pa.field("patch_id", pa.string(), nullable=False),
    pa.field("source_feature_index", pa.int64(), nullable=False),
    pa.field("source_dataset_year", pa.int16(), nullable=False),
    pa.field("patch_rank_in_cuvette", pa.int32(), nullable=False),
    pa.field("depth_class", pa.string(), nullable=False),
    pa.field("depth_class_order", pa.int8(), nullable=False),
    pa.field("is_deep_class", pa.bool_(), nullable=False),
    pa.field("borough_name", pa.string(), nullable=False),
    pa.field("patch_area_m2", pa.float64(), nullable=False),
    pa.field("fraction_of_physical_cuvette_area", pa.float64(), nullable=False),
)

PHYSICAL_TRACT_BRIDGE_FIELDS = (
    pa.field("intersection_id", pa.string(), nullable=False),
    pa.field("zone_id", pa.string(), nullable=False),
    pa.field("unit_id", pa.string(), nullable=False),
    pa.field("physical_cuvette_id", pa.string(), nullable=False),
    pa.field("source_dataset_year", pa.int16(), nullable=False),
    pa.field("max_depth_class", pa.string(), nullable=False),
    pa.field("max_depth_class_order", pa.int8(), nullable=False),
    pa.field("has_deep_patch", pa.bool_(), nullable=False),
    pa.field("physical_cuvette_total_area_m2", pa.float64(), nullable=False),
    pa.field("tract_area_m2", pa.float64(), nullable=False),
    pa.field("component_patch_intersection_count", pa.int32(), nullable=False),
    pa.field("component_patch_intersection_area_sum_m2", pa.float64(), nullable=False),
    pa.field("intersection_area_m2", pa.float64(), nullable=False),
    pa.field("component_overlap_area_m2", pa.float64(), nullable=False),
    pa.field("fraction_of_physical_cuvette_area", pa.float64(), nullable=False),
    pa.field("fraction_of_tract_area", pa.float64(), nullable=False),
    pa.field("geometry", pa.binary(), nullable=False),
)

TRACT_PHYSICAL_FEATURE_FIELDS = (
    pa.field("zone_id", pa.string(), nullable=False),
    pa.field("unit_id", pa.string(), nullable=False),
    pa.field("source_dataset_year", pa.int16(), nullable=False),
    pa.field("tract_area_m2", pa.float64(), nullable=False),
    pa.field("has_physical_cuvette", pa.bool_(), nullable=False),
    pa.field("physical_cuvette_count", pa.int64(), nullable=False),
    pa.field("physical_cuvette_density_per_km2", pa.float64(), nullable=False),
    pa.field("physical_cuvette_area_m2", pa.float64(), nullable=False),
    pa.field("physical_cuvette_area_fraction", pa.float64(), nullable=False),
    pa.field("largest_physical_cuvette_intersection_area_m2", pa.float64(), nullable=False),
    pa.field("largest_intersecting_physical_cuvette_total_area_m2", pa.float64(), nullable=False),
    pa.field("mean_physical_cuvette_intersection_area_m2", pa.float64(), nullable=False),
    pa.field("median_physical_cuvette_intersection_area_m2", pa.float64(), nullable=False),
    pa.field("p90_physical_cuvette_intersection_area_m2", pa.float64(), nullable=False),
    pa.field("deep_physical_cuvette_count", pa.int64(), nullable=False),
    pa.field("deep_physical_cuvette_area_m2", pa.float64(), nullable=False),
    pa.field("deep_physical_cuvette_area_fraction", pa.float64(), nullable=False),
    pa.field("contained_physical_cuvette_count", pa.int64(), nullable=False),
    pa.field("cross_tract_physical_cuvette_count", pa.int64(), nullable=False),
    pa.field("physical_cuvette_count_max_0_50_mm", pa.int64(), nullable=False),
    pa.field("physical_cuvette_count_max_50_100_mm", pa.int64(), nullable=False),
    pa.field("physical_cuvette_count_max_100_300_mm", pa.int64(), nullable=False),
    pa.field("physical_cuvette_count_max_gt_300_mm", pa.int64(), nullable=False),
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


def validate_required_columns(
    available: Iterable[str],
    required: Iterable[str],
    *,
    label: str,
) -> None:
    available_set = {str(value) for value in available}
    missing = sorted(set(required) - available_set)

    if missing:
        raise ValueError(
            f"{label} is missing required columns {missing}. "
            f"Available columns: {sorted(available_set)}"
        )


def finite_float(value: Any, *, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not numeric: {value!r}") from exc

    if not math.isfinite(result):
        raise ValueError(f"{label} is not finite: {result!r}")

    return result


def percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(float(value) for value in values)

    if len(ordered) == 1:
        return ordered[0]

    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower
    return ordered[lower] + weight * (ordered[upper] - ordered[lower])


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
        "count": len(materialized),
        "min": ordered[0],
        "p01": percentile(ordered, 0.01),
        "p10": percentile(ordered, 0.10),
        "median": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p99": percentile(ordered, 0.99),
        "max": ordered[-1],
        "mean": math.fsum(materialized) / len(materialized),
        "sum": math.fsum(materialized),
    }


def json_counter(counter: Counter[Any]) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in sorted(counter.items(), key=lambda item: str(item[0]))
    }


def cleanup_temporary_outputs() -> None:
    for path in TEMP_OUTPUTS:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def area_tolerance(left: float, right: float) -> float:
    return max(
        AREA_ABSOLUTE_TOLERANCE_M2,
        AREA_RELATIVE_TOLERANCE * max(abs(left), abs(right), 1.0),
    )


def approximately_equal_area(left: float, right: float) -> bool:
    return abs(left - right) <= area_tolerance(left, right)


def build_physical_cuvette_id(
    sorted_patch_ids: Sequence[str],
    normalized_wkb: bytes,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"montreal_physical_cuvette_2021\0")

    for patch_id in sorted_patch_ids:
        digest.update(patch_id.encode("utf-8"))
        digest.update(b"\0")

    digest.update(normalized_wkb)
    return f"pcuv2021_{digest.hexdigest()[:32]}"


def build_physical_tract_intersection_id(
    physical_cuvette_id: str,
    zone_id: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"montreal_physical_cuvette_tract_intersection_2021\0")
    digest.update(physical_cuvette_id.encode("utf-8"))
    digest.update(b"\0")
    digest.update(zone_id.encode("utf-8"))
    return f"pcuvtract2021_{digest.hexdigest()[:32]}"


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


def geometry_column_crs_bbox(
    schema: pa.Schema,
    *,
    label: str,
) -> tuple[str, CRS, list[float]]:
    geo = parse_geo_metadata(schema, label=label)
    primary_column = geo.get("primary_column")
    columns = geo.get("columns")

    if not isinstance(primary_column, str) or not primary_column:
        raise ValueError(f"{label} has no valid primary geometry column.")

    if not isinstance(columns, dict) or primary_column not in columns:
        raise ValueError(
            f"{label} GeoParquet metadata does not describe {primary_column!r}."
        )

    column_metadata = columns[primary_column]

    if not isinstance(column_metadata, dict):
        raise ValueError(f"{label} geometry metadata is malformed.")

    if str(column_metadata.get("encoding")).upper() != "WKB":
        raise ValueError(f"{label} geometry encoding must be WKB.")

    crs_payload = column_metadata.get("crs")

    if crs_payload is None:
        raise ValueError(f"{label} geometry CRS is missing.")

    crs = CRS.from_user_input(crs_payload)
    bbox_raw = column_metadata.get("bbox")

    if not isinstance(bbox_raw, list) or len(bbox_raw) != 4:
        raise ValueError(f"{label} geometry bbox is missing or malformed.")

    bbox = [finite_float(value, label=f"{label} bbox") for value in bbox_raw]
    return primary_column, crs, bbox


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


def extract_polygonal_geometry(geometry: Any) -> Any:
    parts = [part for part in polygon_parts(geometry) if not part.is_empty]

    if not parts:
        raise ValueError("Geometry has no non-empty polygonal component.")

    result = parts[0] if len(parts) == 1 else unary_union(parts)

    if not result.is_valid:
        repaired = make_valid(result)
        repaired_parts = [
            part for part in polygon_parts(repaired) if not part.is_empty
        ]

        if not repaired_parts:
            raise ValueError("Geometry has no polygonal component after repair.")

        result = (
            repaired_parts[0]
            if len(repaired_parts) == 1
            else unary_union(repaired_parts)
        )

    result = shapely_normalize(result)

    if result.is_empty:
        raise ValueError("Geometry is empty after polygon extraction.")

    if result.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError(
            f"Expected Polygon or MultiPolygon, observed {result.geom_type}."
        )

    if not result.is_valid:
        raise ValueError("Polygonal geometry remains invalid after repair.")

    return result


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


def polygon_component_count(geometry: Any) -> int:
    if geometry.geom_type == "Polygon":
        return 1

    if geometry.geom_type == "MultiPolygon":
        return len(geometry.geoms)

    return sum(1 for _ in polygon_parts(geometry))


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


def build_geoparquet_schema(
    fields: Sequence[pa.Field],
    *,
    bbox: Sequence[float],
    dataset_name: str,
    policy: str,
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
        b"dataset_name": dataset_name.encode("utf-8"),
        b"dataset_year": str(DATASET_YEAR).encode("ascii"),
        b"processing_script": SCRIPT_PATH.name.encode("utf-8"),
        b"processing_script_version": SCRIPT_VERSION.encode("ascii"),
        b"processing_script_sha256": script_hash.encode("ascii"),
        b"source_sha256": json.dumps(
            source_hashes,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"processing_policy": policy.encode("utf-8"),
    }

    return pa.schema(fields, metadata=metadata)


def build_nonspatial_schema(
    fields: Sequence[pa.Field],
    *,
    dataset_name: str,
    policy: str,
    script_hash: str,
    source_hashes: dict[str, str],
) -> pa.Schema:
    metadata = {
        b"dataset_name": dataset_name.encode("utf-8"),
        b"dataset_year": str(DATASET_YEAR).encode("ascii"),
        b"processing_script": SCRIPT_PATH.name.encode("utf-8"),
        b"processing_script_version": SCRIPT_VERSION.encode("ascii"),
        b"processing_script_sha256": script_hash.encode("ascii"),
        b"source_sha256": json.dumps(
            source_hashes,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"processing_policy": policy.encode("utf-8"),
    }

    return pa.schema(fields, metadata=metadata)


# =============================================================================
# Union-find
# =============================================================================


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, value: int) -> int:
        parent = int(self.parent[value])

        while parent != int(self.parent[parent]):
            parent = int(self.parent[parent])

        root = parent
        current = value

        while int(self.parent[current]) != root:
            next_value = int(self.parent[current])
            self.parent[current] = root
            current = next_value

        return root

    def union(self, left: int, right: int) -> bool:
        left_root = self.find(left)
        right_root = self.find(right)

        if left_root == right_root:
            return False

        left_rank = int(self.rank[left_root])
        right_rank = int(self.rank[right_root])

        if left_rank < right_rank:
            left_root, right_root = right_root, left_root
            left_rank, right_rank = right_rank, left_rank

        self.parent[right_root] = left_root

        if left_rank == right_rank:
            self.rank[left_root] = left_rank + 1

        return True

    def compressed_roots(self) -> np.ndarray:
        roots = np.empty(len(self.parent), dtype=np.int64)

        for index in range(len(self.parent)):
            roots[index] = self.find(index)

        return roots


# =============================================================================
# Input contracts and loading
# =============================================================================


def validate_input_contracts() -> dict[str, Any]:
    for path in (
        PREPARED_PATH,
        PREPARATION_AUDIT_PATH,
        PATCH_TRACT_BRIDGE_PATH,
        PATCH_TRACT_FEATURE_PATH,
        PATCH_TRACT_AUDIT_PATH,
    ):
        require_file(path)

    preparation_audit = json.loads(
        PREPARATION_AUDIT_PATH.read_text(encoding="utf-8")
    )
    patch_tract_audit = json.loads(
        PATCH_TRACT_AUDIT_PATH.read_text(encoding="utf-8")
    )

    if preparation_audit.get("status") != "PASS":
        raise ValueError("Preparation audit must have status PASS.")

    if patch_tract_audit.get("status") != "PASS":
        raise ValueError("Patch-to-tract audit must have status PASS.")

    prepared_hash = sha256_file(PREPARED_PATH)
    bridge_hash = sha256_file(PATCH_TRACT_BRIDGE_PATH)
    tract_feature_hash = sha256_file(PATCH_TRACT_FEATURE_PATH)

    expected_hashes = {
        "prepared": EXPECTED_PREPARED_SHA256,
        "patch_tract_bridge": EXPECTED_PATCH_TRACT_BRIDGE_SHA256,
        "patch_tract_features": EXPECTED_PATCH_TRACT_FEATURE_SHA256,
    }
    observed_hashes = {
        "prepared": prepared_hash,
        "patch_tract_bridge": bridge_hash,
        "patch_tract_features": tract_feature_hash,
    }

    for label, expected in expected_hashes.items():
        observed = observed_hashes[label]

        if observed != expected:
            raise ValueError(
                f"Unexpected SHA-256 for {label}: expected {expected}, "
                f"observed {observed}."
            )

    prepared_rows = pq.ParquetFile(PREPARED_PATH).metadata.num_rows
    bridge_rows = pq.ParquetFile(PATCH_TRACT_BRIDGE_PATH).metadata.num_rows
    tract_feature_rows = pq.ParquetFile(PATCH_TRACT_FEATURE_PATH).metadata.num_rows

    if prepared_rows != EXPECTED_PREPARED_PATCH_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PREPARED_PATCH_COUNT} prepared rows, "
            f"observed {prepared_rows}."
        )

    if bridge_rows != EXPECTED_PATCH_TRACT_INTERSECTION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PATCH_TRACT_INTERSECTION_COUNT} patch-to-tract "
            f"rows, observed {bridge_rows}."
        )

    if tract_feature_rows != EXPECTED_BENCHMARK_TRACT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_BENCHMARK_TRACT_COUNT} tract feature rows, "
            f"observed {tract_feature_rows}."
        )

    audit_prepared_hash = (
        patch_tract_audit.get("inputs", {})
        .get("prepared_cuvettes", {})
        .get("sha256")
    )
    audit_bridge_hash = (
        patch_tract_audit.get("outputs", {})
        .get("bridge", {})
        .get("sha256")
    )
    audit_tract_hash = (
        patch_tract_audit.get("outputs", {})
        .get("tract_features", {})
        .get("sha256")
    )

    if audit_prepared_hash != prepared_hash:
        raise ValueError("Stage-3 audit prepared-file hash does not match disk.")

    if audit_bridge_hash != bridge_hash:
        raise ValueError("Stage-3 audit bridge hash does not match disk.")

    if audit_tract_hash != tract_feature_hash:
        raise ValueError("Stage-3 audit tract-feature hash does not match disk.")

    return {
        "preparation_audit": preparation_audit,
        "patch_tract_audit": patch_tract_audit,
        "prepared_sha256": prepared_hash,
        "patch_tract_bridge_sha256": bridge_hash,
        "patch_tract_feature_sha256": tract_feature_hash,
        "prepared_row_count": int(prepared_rows),
        "patch_tract_bridge_row_count": int(bridge_rows),
        "tract_feature_row_count": int(tract_feature_rows),
    }


def load_prepared_patches() -> dict[str, Any]:
    parquet_file = pq.ParquetFile(PREPARED_PATH)
    validate_required_columns(
        parquet_file.schema_arrow.names,
        PREPARED_REQUIRED_COLUMNS,
        label="Prepared cuvette table",
    )

    geometry_column, crs, bbox = geometry_column_crs_bbox(
        parquet_file.schema_arrow,
        label="Prepared cuvette table",
    )

    if geometry_column != "geometry":
        raise ValueError(
            f"Prepared primary geometry column must be 'geometry', observed "
            f"{geometry_column!r}."
        )

    if crs.to_epsg() != TARGET_EPSG:
        raise ValueError(
            f"Prepared cuvette CRS must be EPSG:{TARGET_EPSG}; "
            f"observed {crs.to_string()}."
        )

    table = pq.read_table(PREPARED_PATH, columns=list(PREPARED_REQUIRED_COLUMNS))

    patch_ids = [str(value) for value in table["patch_id"].to_pylist()]
    source_feature_indices = np.asarray(
        table["source_feature_index"].to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    source_years = np.asarray(
        table["source_dataset_year"].to_numpy(zero_copy_only=False),
        dtype=np.int16,
    )
    depth_classes = np.asarray(
        [str(value) for value in table["depth_class"].to_pylist()],
        dtype=object,
    )
    depth_orders = np.asarray(
        table["depth_class_order"].to_numpy(zero_copy_only=False),
        dtype=np.int8,
    )
    deep_flags = np.asarray(
        table["is_deep_class"].to_numpy(zero_copy_only=False),
        dtype=bool,
    )
    borough_names = np.asarray(
        [str(value) for value in table["borough_name"].to_pylist()],
        dtype=object,
    )
    areas = np.asarray(
        table["area_m2"].to_numpy(zero_copy_only=False),
        dtype=np.float64,
    )
    geometry_wkb = np.asarray(table["geometry"].to_pylist(), dtype=object)
    geometries = np.asarray(from_wkb(geometry_wkb), dtype=object)

    row_count = len(patch_ids)

    if row_count != EXPECTED_PREPARED_PATCH_COUNT:
        raise ValueError("Prepared patch count changed during loading.")

    if len(set(patch_ids)) != row_count:
        raise ValueError("Prepared patch_id values are not unique.")

    if np.any(source_years != DATASET_YEAR):
        raise ValueError("Prepared source_dataset_year contains unexpected values.")

    if len(set(int(value) for value in source_feature_indices)) != row_count:
        raise ValueError("source_feature_index values are not unique.")

    observed_class_counts = Counter(str(value) for value in depth_classes)

    if dict(observed_class_counts) != EXPECTED_PREPARED_CLASS_COUNTS:
        raise ValueError(
            "Prepared depth-class counts do not match the frozen contract: "
            f"{dict(observed_class_counts)}"
        )

    for index in range(row_count):
        depth_class = str(depth_classes[index])
        expected_order = DEPTH_CLASS_ORDERS.get(depth_class)

        if expected_order is None:
            raise ValueError(f"Unexpected depth class {depth_class!r}.")

        if int(depth_orders[index]) != expected_order:
            raise ValueError(
                f"Depth class/order mismatch at row {index}: "
                f"{depth_class!r}, {depth_orders[index]!r}."
            )

        if bool(deep_flags[index]) != (expected_order >= 3):
            raise ValueError(f"Deep-class flag mismatch at row {index}.")

        geometry = geometries[index]

        if geometry is None or geometry.is_empty:
            raise ValueError(f"Prepared geometry is empty at row {index}.")

        if not geometry.is_valid:
            raise ValueError(f"Prepared geometry is invalid at row {index}.")

        if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(
                f"Unexpected prepared geometry type at row {index}: "
                f"{geometry.geom_type}."
            )

        measured_area = float(geometry.area)
        stored_area = float(areas[index])

        if not approximately_equal_area(measured_area, stored_area):
            raise ValueError(
                f"Prepared area mismatch at row {index}: stored={stored_area}, "
                f"measured={measured_area}."
            )

    return {
        "patch_ids": patch_ids,
        "source_feature_indices": source_feature_indices,
        "source_years": source_years,
        "depth_classes": depth_classes,
        "depth_orders": depth_orders,
        "deep_flags": deep_flags,
        "borough_names": borough_names,
        "areas": areas,
        "geometries": geometries,
        "bbox": bbox,
        "crs": crs,
        "class_counts": observed_class_counts,
    }


def load_patch_tract_features() -> dict[str, Any]:
    parquet_file = pq.ParquetFile(PATCH_TRACT_FEATURE_PATH)
    validate_required_columns(
        parquet_file.schema_arrow.names,
        PATCH_TRACT_FEATURE_REQUIRED_COLUMNS,
        label="Patch-level tract feature table",
    )

    table = pq.read_table(
        PATCH_TRACT_FEATURE_PATH,
        columns=list(PATCH_TRACT_FEATURE_REQUIRED_COLUMNS),
    )

    zone_ids = [str(value) for value in table["zone_id"].to_pylist()]
    unit_ids = [str(value) for value in table["unit_id"].to_pylist()]
    tract_areas = np.asarray(
        table["tract_area_m2"].to_numpy(zero_copy_only=False),
        dtype=np.float64,
    )
    patch_areas = np.asarray(
        table["cuvette_patch_area_m2"].to_numpy(zero_copy_only=False),
        dtype=np.float64,
    )
    footprint_areas = np.asarray(
        table["cuvette_footprint_area_m2"].to_numpy(zero_copy_only=False),
        dtype=np.float64,
    )

    if len(zone_ids) != EXPECTED_BENCHMARK_TRACT_COUNT:
        raise ValueError("Patch-level tract feature table must contain 540 rows.")

    if len(set(zone_ids)) != len(zone_ids):
        raise ValueError("Patch-level tract feature zone_id values are duplicated.")

    if any(not value.strip() for value in zone_ids):
        raise ValueError("Patch-level tract feature table has blank zone_id values.")

    if any(not value.strip() for value in unit_ids):
        raise ValueError("Patch-level tract feature table has blank unit_id values.")

    if np.any(~np.isfinite(tract_areas)) or np.any(tract_areas <= 0.0):
        raise ValueError("Tract areas must be finite and positive.")

    return {
        "zone_ids": zone_ids,
        "unit_ids": unit_ids,
        "tract_areas": tract_areas,
        "patch_areas": patch_areas,
        "footprint_areas": footprint_areas,
    }


# =============================================================================
# Connectivity reconstruction
# =============================================================================


def reconstruct_connectivity(
    geometries: np.ndarray,
    depth_classes: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    patch_count = len(geometries)
    tree = STRtree(geometries)
    union_find = UnionFind(patch_count)

    candidate_pair_count = 0
    connected_pair_count = 0
    overlap_connected_pair_count = 0
    shared_boundary_connected_pair_count = 0
    point_only_contact_pair_count = 0
    same_class_connected_pair_count = 0
    cross_class_connected_pair_count = 0
    union_operation_count = 0

    overlap_areas: list[float] = []
    shared_boundary_lengths: list[float] = []

    for start in range(0, patch_count, CONNECTIVITY_QUERY_BATCH_SIZE):
        stop = min(start + CONNECTIVITY_QUERY_BATCH_SIZE, patch_count)
        query_geometries = geometries[start:stop]
        pair_indices = tree.query(query_geometries, predicate="intersects")

        if pair_indices.size:
            left_indices = (
                np.asarray(pair_indices[0], dtype=np.int64) + start
            )
            right_indices = np.asarray(pair_indices[1], dtype=np.int64)
            unique_mask = left_indices < right_indices
            left_indices = left_indices[unique_mask]
            right_indices = right_indices[unique_mask]

            candidate_pair_count += len(left_indices)

            if len(left_indices):
                intersections = safe_vectorized_intersection(
                    geometries[left_indices],
                    geometries[right_indices],
                )
                intersection_areas = np.asarray(
                    shapely_area(intersections),
                    dtype=np.float64,
                )
                intersection_lengths = np.asarray(
                    shapely_length(intersections),
                    dtype=np.float64,
                )

                for pair_index in range(len(left_indices)):
                    left = int(left_indices[pair_index])
                    right = int(right_indices[pair_index])
                    overlap_area = float(intersection_areas[pair_index])
                    shared_length = float(intersection_lengths[pair_index])

                    if not math.isfinite(overlap_area):
                        raise ValueError(
                            f"Non-finite pair-overlap area for patches "
                            f"{left} and {right}."
                        )

                    if not math.isfinite(shared_length):
                        raise ValueError(
                            f"Non-finite shared-contact length for patches "
                            f"{left} and {right}."
                        )

                    connects_by_overlap = (
                        overlap_area > MIN_POSITIVE_OVERLAP_AREA_M2
                    )
                    connects_by_boundary = (
                        not connects_by_overlap
                        and shared_length > MIN_SHARED_BOUNDARY_LENGTH_M
                    )

                    if connects_by_overlap:
                        overlap_connected_pair_count += 1
                        overlap_areas.append(overlap_area)
                    elif connects_by_boundary:
                        shared_boundary_connected_pair_count += 1
                        shared_boundary_lengths.append(shared_length)
                    else:
                        point_only_contact_pair_count += 1
                        continue

                    connected_pair_count += 1

                    if depth_classes[left] == depth_classes[right]:
                        same_class_connected_pair_count += 1
                    else:
                        cross_class_connected_pair_count += 1

                    if union_find.union(left, right):
                        union_operation_count += 1

        processed = stop

        if (
            processed % PROGRESS_INTERVAL == 0
            or processed == patch_count
        ):
            print(
                "Connectivity scan: "
                f"{processed:,}/{patch_count:,} patches; "
                f"{candidate_pair_count:,} unique intersecting pairs; "
                f"{connected_pair_count:,} connecting pairs.",
                flush=True,
            )

    roots = union_find.compressed_roots()

    stats = {
        "candidate_pair_count": candidate_pair_count,
        "connected_pair_count": connected_pair_count,
        "overlap_connected_pair_count": overlap_connected_pair_count,
        "shared_boundary_connected_pair_count": (
            shared_boundary_connected_pair_count
        ),
        "point_only_contact_pair_count": point_only_contact_pair_count,
        "same_class_connected_pair_count": same_class_connected_pair_count,
        "cross_class_connected_pair_count": cross_class_connected_pair_count,
        "union_operation_count": union_operation_count,
        "positive_overlap_area_m2": summarize_numeric(overlap_areas),
        "shared_boundary_length_m": summarize_numeric(
            shared_boundary_lengths
        ),
    }

    return roots, stats


def component_slices_in_stable_order(
    roots: np.ndarray,
    source_feature_indices: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    order = np.argsort(roots, kind="stable")
    sorted_roots = roots[order]
    slices: list[tuple[int, int, int]] = []

    start = 0

    while start < len(order):
        root = sorted_roots[start]
        stop = start + 1

        while stop < len(order) and sorted_roots[stop] == root:
            stop += 1

        component_indices = order[start:stop]
        stable_key = int(np.min(source_feature_indices[component_indices]))
        slices.append((stable_key, start, stop))
        start = stop

    slices.sort(key=lambda item: item[0])
    return order, slices


# =============================================================================
# Physical-cuvette construction
# =============================================================================


def reconstruct_physical_cuvettes(
    prepared: dict[str, Any],
    roots: np.ndarray,
    *,
    physical_schema: pa.Schema,
    membership_schema: pa.Schema,
) -> tuple[dict[str, Any], dict[str, Any]]:
    patch_ids: list[str] = prepared["patch_ids"]
    source_feature_indices: np.ndarray = prepared["source_feature_indices"]
    depth_classes: np.ndarray = prepared["depth_classes"]
    depth_orders: np.ndarray = prepared["depth_orders"]
    deep_flags: np.ndarray = prepared["deep_flags"]
    borough_names: np.ndarray = prepared["borough_names"]
    patch_areas: np.ndarray = prepared["areas"]
    geometries: np.ndarray = prepared["geometries"]

    order, component_slices = component_slices_in_stable_order(
        roots,
        source_feature_indices,
    )

    physical_writer = pq.ParquetWriter(
        TEMP_PHYSICAL_CUVETTES_PATH,
        physical_schema,
        compression="zstd",
        use_dictionary=[
            "max_depth_class",
            "geometry_type",
        ],
        write_statistics=True,
    )
    membership_writer = pq.ParquetWriter(
        TEMP_PATCH_MEMBERSHIP_PATH,
        membership_schema,
        compression="zstd",
        use_dictionary=[
            "depth_class",
            "borough_name",
        ],
        write_statistics=True,
    )

    physical_rows_buffer: list[dict[str, Any]] = []
    membership_rows_buffer: list[dict[str, Any]] = []

    patch_to_physical_ordinal = np.full(
        len(patch_ids),
        -1,
        dtype=np.int64,
    )
    patch_id_to_physical_ordinal: dict[str, int] = {}

    physical_ids: list[str] = []
    physical_areas: list[float] = []
    physical_max_depth_orders: list[int] = []
    physical_max_depth_classes: list[str] = []
    physical_has_deep: list[bool] = []
    physical_patch_counts: list[int] = []

    physical_id_set: set[str] = set()
    physical_geometry_type_counts: Counter[str] = Counter()
    max_depth_class_counts: Counter[str] = Counter()
    patch_count_distribution: list[int] = []
    area_distribution: list[float] = []
    perimeter_distribution: list[float] = []
    component_overlap_areas: list[float] = []

    singleton_count = 0
    multi_patch_count = 0
    multi_borough_count = 0
    mixed_depth_class_count = 0
    deep_physical_count = 0
    invalid_output_geometry_count = 0
    total_component_patch_area = 0.0
    total_physical_area = 0.0
    total_deep_class_area = 0.0

    def flush_physical_rows() -> None:
        if not physical_rows_buffer:
            return

        physical_writer.write_table(
            pa.Table.from_pylist(
                physical_rows_buffer,
                schema=physical_schema,
            ),
            row_group_size=len(physical_rows_buffer),
        )
        physical_rows_buffer.clear()

    def flush_membership_rows() -> None:
        if not membership_rows_buffer:
            return

        membership_writer.write_table(
            pa.Table.from_pylist(
                membership_rows_buffer,
                schema=membership_schema,
            ),
            row_group_size=len(membership_rows_buffer),
        )
        membership_rows_buffer.clear()

    try:
        for physical_ordinal, (_, slice_start, slice_stop) in enumerate(
            component_slices
        ):
            component_indices = np.asarray(
                order[slice_start:slice_stop],
                dtype=np.int64,
            )
            component_indices = component_indices[
                np.argsort(
                    source_feature_indices[component_indices],
                    kind="stable",
                )
            ]

            component_geometries = geometries[component_indices]

            if len(component_indices) == 1:
                physical_geometry = component_geometries[0]
                singleton_count += 1
            else:
                physical_geometry = unary_union(list(component_geometries))
                multi_patch_count += 1

            physical_geometry = extract_polygonal_geometry(physical_geometry)

            if not physical_geometry.is_valid:
                invalid_output_geometry_count += 1
                raise ValueError(
                    "A reconstructed physical cuvette remains invalid."
                )

            physical_wkb = geometry_to_wkb(physical_geometry)
            sorted_component_patch_ids = sorted(
                patch_ids[int(index)] for index in component_indices
            )
            physical_id = build_physical_cuvette_id(
                sorted_component_patch_ids,
                physical_wkb,
            )

            if physical_id in physical_id_set:
                raise ValueError(
                    f"Duplicate reconstructed physical_cuvette_id: {physical_id}"
                )

            physical_id_set.add(physical_id)

            component_patch_count = len(component_indices)
            component_patch_area_sum = math.fsum(
                float(patch_areas[int(index)])
                for index in component_indices
            )
            physical_area = float(physical_geometry.area)
            physical_perimeter = float(physical_geometry.length)
            overlap_area = max(0.0, component_patch_area_sum - physical_area)

            if physical_area <= 0.0 or not math.isfinite(physical_area):
                raise ValueError(
                    f"Physical cuvette {physical_id} has invalid area "
                    f"{physical_area}."
                )

            if physical_perimeter <= 0.0 or not math.isfinite(physical_perimeter):
                raise ValueError(
                    f"Physical cuvette {physical_id} has invalid perimeter "
                    f"{physical_perimeter}."
                )

            if component_patch_area_sum + area_tolerance(
                component_patch_area_sum,
                physical_area,
            ) < physical_area:
                raise ValueError(
                    f"Physical cuvette {physical_id} union area exceeds the "
                    "sum of its component patch areas."
                )

            class_counts: Counter[str] = Counter()
            class_areas: defaultdict[str, float] = defaultdict(float)
            boroughs: set[str] = set()

            for index in component_indices:
                row_index = int(index)
                depth_class = str(depth_classes[row_index])
                class_counts[depth_class] += 1
                class_areas[depth_class] += float(patch_areas[row_index])
                boroughs.add(str(borough_names[row_index]))

            max_depth_order = max(
                int(depth_orders[int(index)])
                for index in component_indices
            )
            max_depth_class = DEPTH_CLASS_FROM_ORDER[max_depth_order]
            has_deep_patch = max_depth_order >= 3
            deep_patch_count = sum(
                1 for index in component_indices if deep_flags[int(index)]
            )
            deep_class_area = (
                class_areas["100_300_mm"] + class_areas["gt_300_mm"]
            )

            if len(boroughs) > 1:
                multi_borough_count += 1

            if len(class_counts) > 1:
                mixed_depth_class_count += 1

            if has_deep_patch:
                deep_physical_count += 1

            centroid = physical_geometry.centroid
            min_x, min_y, max_x, max_y = physical_geometry.bounds
            geometry_type = physical_geometry.geom_type
            polygon_count = polygon_component_count(physical_geometry)

            physical_geometry_type_counts[geometry_type] += 1
            max_depth_class_counts[max_depth_class] += 1
            patch_count_distribution.append(component_patch_count)
            area_distribution.append(physical_area)
            perimeter_distribution.append(physical_perimeter)
            component_overlap_areas.append(overlap_area)

            total_component_patch_area += component_patch_area_sum
            total_physical_area += physical_area
            total_deep_class_area += deep_class_area

            physical_row = {
                "physical_cuvette_id": physical_id,
                "source_dataset_year": DATASET_YEAR,
                "patch_count": component_patch_count,
                "borough_count": len(boroughs),
                "borough_names": sorted(boroughs),
                "max_depth_class": max_depth_class,
                "max_depth_class_order": max_depth_order,
                "has_deep_patch": has_deep_patch,
                "deep_patch_count": deep_patch_count,
                "patch_count_0_50_mm": class_counts["0_50_mm"],
                "patch_count_50_100_mm": class_counts["50_100_mm"],
                "patch_count_100_300_mm": class_counts["100_300_mm"],
                "patch_count_gt_300_mm": class_counts["gt_300_mm"],
                "component_patch_area_sum_m2": component_patch_area_sum,
                "area_m2": physical_area,
                "component_overlap_area_m2": overlap_area,
                "perimeter_m": physical_perimeter,
                "area_0_50_mm_m2": class_areas["0_50_mm"],
                "area_50_100_mm_m2": class_areas["50_100_mm"],
                "area_100_300_mm_m2": class_areas["100_300_mm"],
                "area_gt_300_mm_m2": class_areas["gt_300_mm"],
                "area_fraction_0_50_mm": (
                    class_areas["0_50_mm"] / physical_area
                ),
                "area_fraction_50_100_mm": (
                    class_areas["50_100_mm"] / physical_area
                ),
                "area_fraction_100_300_mm": (
                    class_areas["100_300_mm"] / physical_area
                ),
                "area_fraction_gt_300_mm": (
                    class_areas["gt_300_mm"] / physical_area
                ),
                "deep_class_area_m2": deep_class_area,
                "deep_class_area_fraction": deep_class_area / physical_area,
                "centroid_x": float(centroid.x),
                "centroid_y": float(centroid.y),
                "min_x": float(min_x),
                "min_y": float(min_y),
                "max_x": float(max_x),
                "max_y": float(max_y),
                "geometry_type": geometry_type,
                "polygon_component_count": polygon_count,
                "geometry": physical_wkb,
            }
            physical_rows_buffer.append(physical_row)

            physical_ids.append(physical_id)
            physical_areas.append(physical_area)
            physical_max_depth_orders.append(max_depth_order)
            physical_max_depth_classes.append(max_depth_class)
            physical_has_deep.append(has_deep_patch)
            physical_patch_counts.append(component_patch_count)

            for rank, index in enumerate(component_indices, start=1):
                row_index = int(index)
                patch_id = patch_ids[row_index]

                if patch_id in patch_id_to_physical_ordinal:
                    raise ValueError(
                        f"Patch {patch_id} was assigned to more than one "
                        "physical cuvette."
                    )

                patch_to_physical_ordinal[row_index] = physical_ordinal
                patch_id_to_physical_ordinal[patch_id] = physical_ordinal

                membership_rows_buffer.append(
                    {
                        "physical_cuvette_id": physical_id,
                        "patch_id": patch_id,
                        "source_feature_index": int(
                            source_feature_indices[row_index]
                        ),
                        "source_dataset_year": DATASET_YEAR,
                        "patch_rank_in_cuvette": rank,
                        "depth_class": str(depth_classes[row_index]),
                        "depth_class_order": int(depth_orders[row_index]),
                        "is_deep_class": bool(deep_flags[row_index]),
                        "borough_name": str(borough_names[row_index]),
                        "patch_area_m2": float(patch_areas[row_index]),
                        "fraction_of_physical_cuvette_area": (
                            float(patch_areas[row_index]) / physical_area
                        ),
                    }
                )

            if len(physical_rows_buffer) >= OUTPUT_ROW_GROUP_SIZE:
                flush_physical_rows()

            if len(membership_rows_buffer) >= OUTPUT_ROW_GROUP_SIZE:
                flush_membership_rows()

            completed = physical_ordinal + 1

            if (
                completed % PROGRESS_INTERVAL == 0
                or completed == len(component_slices)
            ):
                print(
                    "Physical reconstruction: "
                    f"{completed:,}/{len(component_slices):,} components; "
                    f"{int(np.count_nonzero(patch_to_physical_ordinal >= 0)):,}/"
                    f"{len(patch_ids):,} patches assigned.",
                    flush=True,
                )

        flush_physical_rows()
        flush_membership_rows()
    finally:
        physical_writer.close()
        membership_writer.close()

    if np.any(patch_to_physical_ordinal < 0):
        missing_count = int(np.count_nonzero(patch_to_physical_ordinal < 0))
        raise ValueError(
            f"{missing_count} prepared patches were not assigned to a physical "
            "cuvette."
        )

    if len(patch_id_to_physical_ordinal) != len(patch_ids):
        raise ValueError("Patch-to-physical mapping cardinality is incorrect.")

    physical_count = len(physical_ids)

    if physical_count != len(component_slices):
        raise ValueError("Physical cuvette output cardinality is incorrect.")

    if not approximately_equal_area(
        total_component_patch_area,
        float(np.sum(patch_areas)),
    ):
        raise ValueError("Component patch-area total does not match prepared area.")

    total_overlap = total_component_patch_area - total_physical_area

    if total_overlap < -area_tolerance(
        total_component_patch_area,
        total_physical_area,
    ):
        raise ValueError("Total reconstructed area exceeds total patch area.")

    metadata = {
        "physical_ids": physical_ids,
        "physical_areas": np.asarray(physical_areas, dtype=np.float64),
        "physical_max_depth_orders": np.asarray(
            physical_max_depth_orders,
            dtype=np.int8,
        ),
        "physical_max_depth_classes": physical_max_depth_classes,
        "physical_has_deep": np.asarray(physical_has_deep, dtype=bool),
        "physical_patch_counts": np.asarray(
            physical_patch_counts,
            dtype=np.int32,
        ),
        "patch_to_physical_ordinal": patch_to_physical_ordinal,
        "patch_id_to_physical_ordinal": patch_id_to_physical_ordinal,
    }

    audit = {
        "physical_cuvette_count": physical_count,
        "unique_physical_cuvette_id_count": len(physical_id_set),
        "patch_membership_row_count": len(patch_id_to_physical_ordinal),
        "singleton_physical_cuvette_count": singleton_count,
        "multi_patch_physical_cuvette_count": multi_patch_count,
        "multi_borough_physical_cuvette_count": multi_borough_count,
        "mixed_depth_class_physical_cuvette_count": mixed_depth_class_count,
        "deep_physical_cuvette_count": deep_physical_count,
        "invalid_output_geometry_count": invalid_output_geometry_count,
        "geometry_type_counts": json_counter(physical_geometry_type_counts),
        "max_depth_class_counts": json_counter(max_depth_class_counts),
        "patch_count_per_physical_cuvette": summarize_numeric(
            patch_count_distribution
        ),
        "physical_cuvette_area_m2": summarize_numeric(area_distribution),
        "physical_cuvette_perimeter_m": summarize_numeric(
            perimeter_distribution
        ),
        "component_overlap_area_m2": summarize_numeric(
            component_overlap_areas
        ),
        "total_component_patch_area_m2": total_component_patch_area,
        "total_physical_cuvette_area_m2": total_physical_area,
        "total_component_overlap_area_m2": max(0.0, total_overlap),
        "total_deep_class_area_m2": total_deep_class_area,
    }

    return metadata, audit


# =============================================================================
# Physical-cuvette-to-tract bridge and tract features
# =============================================================================


def build_physical_tract_bridge_and_features(
    physical: dict[str, Any],
    tract_reference: dict[str, Any],
    *,
    bridge_schema: pa.Schema,
    tract_feature_schema: pa.Schema,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    parquet_file = pq.ParquetFile(PATCH_TRACT_BRIDGE_PATH)
    validate_required_columns(
        parquet_file.schema_arrow.names,
        PATCH_TRACT_REQUIRED_COLUMNS,
        label="Patch-to-tract bridge",
    )

    geometry_column, crs, _ = geometry_column_crs_bbox(
        parquet_file.schema_arrow,
        label="Patch-to-tract bridge",
    )

    if geometry_column != "geometry":
        raise ValueError("Patch-to-tract bridge geometry column must be geometry.")

    if crs.to_epsg() != TARGET_EPSG:
        raise ValueError(
            f"Patch-to-tract bridge CRS must be EPSG:{TARGET_EPSG}."
        )

    table = pq.read_table(
        PATCH_TRACT_BRIDGE_PATH,
        columns=list(PATCH_TRACT_REQUIRED_COLUMNS),
    )

    zone_ids = [str(value) for value in table["zone_id"].to_pylist()]
    unit_ids = [str(value) for value in table["unit_id"].to_pylist()]
    patch_ids = [str(value) for value in table["patch_id"].to_pylist()]
    tract_areas = np.asarray(
        table["tract_area_m2"].to_numpy(zero_copy_only=False),
        dtype=np.float64,
    )
    source_intersection_areas = np.asarray(
        table["intersection_area_m2"].to_numpy(zero_copy_only=False),
        dtype=np.float64,
    )
    source_intersection_wkb = table["geometry"].to_pylist()

    row_count = len(patch_ids)

    if row_count != EXPECTED_PATCH_TRACT_INTERSECTION_COUNT:
        raise ValueError("Patch-to-tract bridge row count changed during loading.")

    benchmark_zone_ids: list[str] = tract_reference["zone_ids"]
    benchmark_unit_ids: list[str] = tract_reference["unit_ids"]
    benchmark_tract_areas: np.ndarray = tract_reference["tract_areas"]
    zone_to_ordinal = {
        zone_id: index for index, zone_id in enumerate(benchmark_zone_ids)
    }

    physical_ids: list[str] = physical["physical_ids"]
    physical_areas: np.ndarray = physical["physical_areas"]
    physical_max_depth_orders: np.ndarray = physical[
        "physical_max_depth_orders"
    ]
    physical_max_depth_classes: list[str] = physical[
        "physical_max_depth_classes"
    ]
    physical_has_deep: np.ndarray = physical["physical_has_deep"]
    patch_id_to_physical_ordinal: dict[str, int] = physical[
        "patch_id_to_physical_ordinal"
    ]

    physical_ordinals = np.empty(row_count, dtype=np.int64)
    zone_ordinals = np.empty(row_count, dtype=np.int16)

    for row_index, patch_id in enumerate(patch_ids):
        try:
            physical_ordinals[row_index] = patch_id_to_physical_ordinal[patch_id]
        except KeyError as exc:
            raise ValueError(
                f"Patch-to-tract bridge references unknown patch_id {patch_id}."
            ) from exc

        try:
            zone_ordinal = zone_to_ordinal[zone_ids[row_index]]
        except KeyError as exc:
            raise ValueError(
                f"Patch-to-tract bridge references unknown zone_id "
                f"{zone_ids[row_index]}."
            ) from exc

        zone_ordinals[row_index] = zone_ordinal

        if unit_ids[row_index] != benchmark_unit_ids[zone_ordinal]:
            raise ValueError(
                f"unit_id mismatch for zone {zone_ids[row_index]}."
            )

        if not approximately_equal_area(
            float(tract_areas[row_index]),
            float(benchmark_tract_areas[zone_ordinal]),
        ):
            raise ValueError(
                f"Tract area mismatch for zone {zone_ids[row_index]}."
            )

    sort_order = np.lexsort((zone_ordinals, physical_ordinals))

    bridge_writer = pq.ParquetWriter(
        TEMP_PHYSICAL_TRACT_BRIDGE_PATH,
        bridge_schema,
        compression="zstd",
        use_dictionary=[
            "zone_id",
            "unit_id",
            "max_depth_class",
        ],
        write_statistics=True,
    )
    bridge_rows_buffer: list[dict[str, Any]] = []

    zone_records: list[list[tuple[int, float, float]]] = [
        [] for _ in range(EXPECTED_BENCHMARK_TRACT_COUNT)
    ]
    physical_zone_count = np.zeros(len(physical_ids), dtype=np.int32)
    physical_intersection_area_sum = np.zeros(
        len(physical_ids),
        dtype=np.float64,
    )

    physical_tract_intersection_ids: set[str] = set()
    intersection_areas: list[float] = []
    physical_fractions: list[float] = []
    tract_fractions: list[float] = []
    component_overlap_areas: list[float] = []

    component_patch_intersection_count_distribution: list[int] = []
    patch_sum_area_mismatch_count = 0
    maximum_patch_sum_area_delta = 0.0
    invalid_bridge_geometry_count = 0

    bridge_row_count = 0

    def flush_bridge_rows() -> None:
        if not bridge_rows_buffer:
            return

        bridge_writer.write_table(
            pa.Table.from_pylist(
                bridge_rows_buffer,
                schema=bridge_schema,
            ),
            row_group_size=len(bridge_rows_buffer),
        )
        bridge_rows_buffer.clear()

    try:
        sorted_position = 0

        while sorted_position < row_count:
            first_source_row = int(sort_order[sorted_position])
            physical_ordinal = int(physical_ordinals[first_source_row])
            zone_ordinal = int(zone_ordinals[first_source_row])
            stop_position = sorted_position + 1

            while stop_position < row_count:
                source_row = int(sort_order[stop_position])

                if (
                    int(physical_ordinals[source_row]) != physical_ordinal
                    or int(zone_ordinals[source_row]) != zone_ordinal
                ):
                    break

                stop_position += 1

            group_source_rows = np.asarray(
                sort_order[sorted_position:stop_position],
                dtype=np.int64,
            )
            group_geometries = np.asarray(
                from_wkb(
                    np.asarray(
                        [
                            source_intersection_wkb[int(index)]
                            for index in group_source_rows
                        ],
                        dtype=object,
                    )
                ),
                dtype=object,
            )

            if len(group_geometries) == 1:
                union_geometry = group_geometries[0]
            else:
                union_geometry = unary_union(list(group_geometries))

            union_geometry = extract_polygonal_geometry(union_geometry)

            if not union_geometry.is_valid:
                invalid_bridge_geometry_count += 1
                raise ValueError(
                    "A physical-cuvette-to-tract intersection is invalid."
                )

            source_area_sum = math.fsum(
                float(source_intersection_areas[int(index)])
                for index in group_source_rows
            )
            union_area = float(union_geometry.area)
            overlap_area = max(0.0, source_area_sum - union_area)
            area_delta = abs(source_area_sum - union_area)
            maximum_patch_sum_area_delta = max(
                maximum_patch_sum_area_delta,
                area_delta,
            )

            if not approximately_equal_area(source_area_sum, union_area):
                patch_sum_area_mismatch_count += 1

            physical_area = float(physical_areas[physical_ordinal])
            tract_area = float(benchmark_tract_areas[zone_ordinal])
            fraction_of_physical = union_area / physical_area
            fraction_of_tract = union_area / tract_area

            if fraction_of_physical > 1.0 + FRACTION_TOLERANCE:
                raise ValueError(
                    "Physical-cuvette intersection exceeds physical-cuvette area."
                )

            if fraction_of_tract > 1.0 + FRACTION_TOLERANCE:
                raise ValueError("Physical-cuvette intersection exceeds tract area.")

            physical_id = physical_ids[physical_ordinal]
            zone_id = benchmark_zone_ids[zone_ordinal]
            intersection_id = build_physical_tract_intersection_id(
                physical_id,
                zone_id,
            )

            if intersection_id in physical_tract_intersection_ids:
                raise ValueError(
                    f"Duplicate physical-cuvette-to-tract intersection ID: "
                    f"{intersection_id}"
                )

            physical_tract_intersection_ids.add(intersection_id)

            bridge_rows_buffer.append(
                {
                    "intersection_id": intersection_id,
                    "zone_id": zone_id,
                    "unit_id": benchmark_unit_ids[zone_ordinal],
                    "physical_cuvette_id": physical_id,
                    "source_dataset_year": DATASET_YEAR,
                    "max_depth_class": physical_max_depth_classes[
                        physical_ordinal
                    ],
                    "max_depth_class_order": int(
                        physical_max_depth_orders[physical_ordinal]
                    ),
                    "has_deep_patch": bool(
                        physical_has_deep[physical_ordinal]
                    ),
                    "physical_cuvette_total_area_m2": physical_area,
                    "tract_area_m2": tract_area,
                    "component_patch_intersection_count": len(
                        group_source_rows
                    ),
                    "component_patch_intersection_area_sum_m2": (
                        source_area_sum
                    ),
                    "intersection_area_m2": union_area,
                    "component_overlap_area_m2": overlap_area,
                    "fraction_of_physical_cuvette_area": min(
                        1.0,
                        max(0.0, fraction_of_physical),
                    ),
                    "fraction_of_tract_area": min(
                        1.0,
                        max(0.0, fraction_of_tract),
                    ),
                    "geometry": geometry_to_wkb(union_geometry),
                }
            )

            zone_records[zone_ordinal].append(
                (
                    physical_ordinal,
                    union_area,
                    min(1.0, max(0.0, fraction_of_physical)),
                )
            )
            physical_zone_count[physical_ordinal] += 1
            physical_intersection_area_sum[physical_ordinal] += union_area

            bridge_row_count += 1
            intersection_areas.append(union_area)
            physical_fractions.append(
                min(1.0, max(0.0, fraction_of_physical))
            )
            tract_fractions.append(
                min(1.0, max(0.0, fraction_of_tract))
            )
            component_overlap_areas.append(overlap_area)
            component_patch_intersection_count_distribution.append(
                len(group_source_rows)
            )

            if len(bridge_rows_buffer) >= OUTPUT_ROW_GROUP_SIZE:
                flush_bridge_rows()

            if (
                bridge_row_count % PROGRESS_INTERVAL == 0
                or stop_position == row_count
            ):
                print(
                    "Physical-to-tract bridge: "
                    f"{bridge_row_count:,} grouped intersections from "
                    f"{stop_position:,}/{row_count:,} patch intersections.",
                    flush=True,
                )

            sorted_position = stop_position

        flush_bridge_rows()
    finally:
        bridge_writer.close()

    physical_overcoverage_count = 0
    physical_partial_coverage_count = 0
    physical_full_coverage_count = 0
    physical_without_benchmark_intersection_count = 0

    for physical_ordinal, physical_area in enumerate(physical_areas):
        covered_area = float(physical_intersection_area_sum[physical_ordinal])
        tolerance = area_tolerance(float(physical_area), covered_area)

        if covered_area > float(physical_area) + tolerance:
            physical_overcoverage_count += 1
        elif covered_area >= float(physical_area) - tolerance:
            physical_full_coverage_count += 1
        elif covered_area > 0.0:
            physical_partial_coverage_count += 1
        else:
            physical_without_benchmark_intersection_count += 1

    if physical_overcoverage_count:
        raise ValueError(
            f"{physical_overcoverage_count} physical cuvettes are overcovered "
            "across benchmark tracts."
        )

    tract_rows: list[dict[str, Any]] = []
    tract_area_deltas_vs_patch_footprint: list[float] = []
    tract_area_mismatch_count = 0

    for zone_ordinal in range(EXPECTED_BENCHMARK_TRACT_COUNT):
        records = zone_records[zone_ordinal]
        tract_area = float(benchmark_tract_areas[zone_ordinal])
        intersection_values = [record[1] for record in records]
        physical_count = len(records)
        total_area = math.fsum(intersection_values)

        expected_patch_footprint = float(
            tract_reference["footprint_areas"][zone_ordinal]
        )
        expected_patch_area = float(
            tract_reference["patch_areas"][zone_ordinal]
        )
        area_delta = total_area - expected_patch_footprint
        tract_area_deltas_vs_patch_footprint.append(area_delta)

        if not approximately_equal_area(total_area, expected_patch_footprint):
            tract_area_mismatch_count += 1

        if not approximately_equal_area(total_area, expected_patch_area):
            raise ValueError(
                f"Physical area for zone {benchmark_zone_ids[zone_ordinal]} "
                "does not match the stage-3 patch-area total."
            )

        max_depth_counts: Counter[str] = Counter()
        deep_count = 0
        deep_area = 0.0
        contained_count = 0
        cross_tract_count = 0
        max_depth_order = 0
        largest_total_area = 0.0

        for physical_ordinal, intersection_area, physical_fraction in records:
            depth_class = physical_max_depth_classes[physical_ordinal]
            depth_order = int(physical_max_depth_orders[physical_ordinal])
            max_depth_counts[depth_class] += 1
            max_depth_order = max(max_depth_order, depth_order)
            largest_total_area = max(
                largest_total_area,
                float(physical_areas[physical_ordinal]),
            )

            if bool(physical_has_deep[physical_ordinal]):
                deep_count += 1
                deep_area += intersection_area

            if physical_fraction >= 1.0 - FRACTION_TOLERANCE:
                contained_count += 1

            if int(physical_zone_count[physical_ordinal]) > 1:
                cross_tract_count += 1

        tract_rows.append(
            {
                "zone_id": benchmark_zone_ids[zone_ordinal],
                "unit_id": benchmark_unit_ids[zone_ordinal],
                "source_dataset_year": DATASET_YEAR,
                "tract_area_m2": tract_area,
                "has_physical_cuvette": physical_count > 0,
                "physical_cuvette_count": physical_count,
                "physical_cuvette_density_per_km2": (
                    physical_count / (tract_area / 1_000_000.0)
                ),
                "physical_cuvette_area_m2": total_area,
                "physical_cuvette_area_fraction": total_area / tract_area,
                "largest_physical_cuvette_intersection_area_m2": (
                    max(intersection_values) if intersection_values else 0.0
                ),
                "largest_intersecting_physical_cuvette_total_area_m2": (
                    largest_total_area
                ),
                "mean_physical_cuvette_intersection_area_m2": (
                    total_area / physical_count if physical_count else 0.0
                ),
                "median_physical_cuvette_intersection_area_m2": (
                    percentile(intersection_values, 0.50)
                    if intersection_values
                    else 0.0
                ),
                "p90_physical_cuvette_intersection_area_m2": (
                    percentile(intersection_values, 0.90)
                    if intersection_values
                    else 0.0
                ),
                "deep_physical_cuvette_count": deep_count,
                "deep_physical_cuvette_area_m2": deep_area,
                "deep_physical_cuvette_area_fraction": deep_area / tract_area,
                "contained_physical_cuvette_count": contained_count,
                "cross_tract_physical_cuvette_count": cross_tract_count,
                "physical_cuvette_count_max_0_50_mm": max_depth_counts[
                    "0_50_mm"
                ],
                "physical_cuvette_count_max_50_100_mm": max_depth_counts[
                    "50_100_mm"
                ],
                "physical_cuvette_count_max_100_300_mm": max_depth_counts[
                    "100_300_mm"
                ],
                "physical_cuvette_count_max_gt_300_mm": max_depth_counts[
                    "gt_300_mm"
                ],
                "max_depth_class_order": max_depth_order,
            }
        )

    tract_table = pa.Table.from_pylist(
        tract_rows,
        schema=tract_feature_schema,
    )
    pq.write_table(
        tract_table,
        TEMP_TRACT_PHYSICAL_FEATURE_PATH,
        compression="zstd",
        use_dictionary=["zone_id", "unit_id"],
        write_statistics=True,
        row_group_size=EXPECTED_BENCHMARK_TRACT_COUNT,
    )

    total_physical_intersection_area = math.fsum(intersection_areas)
    expected_total_patch_intersection_area = float(
        np.sum(tract_reference["patch_areas"])
    )

    if not approximately_equal_area(
        total_physical_intersection_area,
        expected_total_patch_intersection_area,
    ):
        raise ValueError(
            "Total physical-to-tract intersection area does not match the "
            "stage-3 patch-intersection total."
        )

    bridge_audit = {
        "physical_tract_intersection_row_count": bridge_row_count,
        "unique_intersection_id_count": len(
            physical_tract_intersection_ids
        ),
        "physical_cuvettes_with_benchmark_intersection": int(
            np.count_nonzero(physical_zone_count > 0)
        ),
        "physical_cuvettes_without_benchmark_intersection": (
            physical_without_benchmark_intersection_count
        ),
        "physical_cuvettes_intersecting_one_tract": int(
            np.count_nonzero(physical_zone_count == 1)
        ),
        "physical_cuvettes_intersecting_multiple_tracts": int(
            np.count_nonzero(physical_zone_count > 1)
        ),
        "physical_cuvettes_fully_covered_by_benchmark": (
            physical_full_coverage_count
        ),
        "physical_cuvettes_partially_covered_by_benchmark": (
            physical_partial_coverage_count
        ),
        "physical_cuvettes_overcovered_by_benchmark": (
            physical_overcoverage_count
        ),
        "invalid_bridge_geometry_count": invalid_bridge_geometry_count,
        "patch_sum_area_mismatch_count": patch_sum_area_mismatch_count,
        "maximum_patch_sum_area_delta_m2": maximum_patch_sum_area_delta,
        "component_patch_intersection_count": summarize_numeric(
            component_patch_intersection_count_distribution
        ),
        "intersection_area_m2": summarize_numeric(intersection_areas),
        "fraction_of_physical_cuvette_area": summarize_numeric(
            physical_fractions
        ),
        "fraction_of_tract_area": summarize_numeric(tract_fractions),
        "component_overlap_area_m2": summarize_numeric(
            component_overlap_areas
        ),
        "total_physical_intersection_area_m2": (
            total_physical_intersection_area
        ),
        "expected_stage3_patch_intersection_area_m2": (
            expected_total_patch_intersection_area
        ),
    }

    feature_audit = {
        "tract_feature_row_count": len(tract_rows),
        "unique_zone_id_count": len(
            {row["zone_id"] for row in tract_rows}
        ),
        "tracts_with_physical_cuvettes": sum(
            1 for row in tract_rows if row["has_physical_cuvette"]
        ),
        "tracts_without_physical_cuvettes": sum(
            1 for row in tract_rows if not row["has_physical_cuvette"]
        ),
        "physical_cuvette_count": summarize_numeric(
            row["physical_cuvette_count"] for row in tract_rows
        ),
        "physical_cuvette_density_per_km2": summarize_numeric(
            row["physical_cuvette_density_per_km2"] for row in tract_rows
        ),
        "physical_cuvette_area_m2": summarize_numeric(
            row["physical_cuvette_area_m2"] for row in tract_rows
        ),
        "physical_cuvette_area_fraction": summarize_numeric(
            row["physical_cuvette_area_fraction"] for row in tract_rows
        ),
        "deep_physical_cuvette_count": summarize_numeric(
            row["deep_physical_cuvette_count"] for row in tract_rows
        ),
        "cross_tract_physical_cuvette_count": summarize_numeric(
            row["cross_tract_physical_cuvette_count"] for row in tract_rows
        ),
        "tract_area_mismatch_vs_stage3_footprint_count": (
            tract_area_mismatch_count
        ),
        "tract_area_delta_vs_stage3_footprint_m2": summarize_numeric(
            tract_area_deltas_vs_patch_footprint
        ),
    }

    return bridge_audit, tract_rows


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_temporary_outputs()

    print("===== PHYSICAL CUVETTE RECONSTRUCTION =====", flush=True)
    print("Validating frozen Stage-2 and Stage-3 contracts...", flush=True)

    input_contract = validate_input_contracts()
    script_hash = script_sha256()

    prepared_parquet = pq.ParquetFile(PREPARED_PATH)
    _, prepared_crs, prepared_bbox = geometry_column_crs_bbox(
        prepared_parquet.schema_arrow,
        label="Prepared cuvette table",
    )
    bridge_parquet = pq.ParquetFile(PATCH_TRACT_BRIDGE_PATH)
    _, bridge_crs, bridge_bbox = geometry_column_crs_bbox(
        bridge_parquet.schema_arrow,
        label="Patch-to-tract bridge",
    )

    if prepared_crs.to_epsg() != TARGET_EPSG:
        raise ValueError("Prepared CRS contract failed.")

    if bridge_crs.to_epsg() != TARGET_EPSG:
        raise ValueError("Patch-to-tract bridge CRS contract failed.")

    source_hashes = {
        "cuvettes_2021_prepared.parquet": input_contract[
            "prepared_sha256"
        ],
        "cuvette_patch_tract_intersections_2021.parquet": input_contract[
            "patch_tract_bridge_sha256"
        ],
        "tract_cuvette_features_2021.parquet": input_contract[
            "patch_tract_feature_sha256"
        ],
    }

    physical_schema = build_geoparquet_schema(
        PHYSICAL_CUVETTE_FIELDS,
        bbox=prepared_bbox,
        dataset_name="montreal_physical_cuvettes_2021",
        policy=(
            "connected_components_of_prepared_depth_patches;"
            "connect_positive_area_overlap_or_positive_length_shared_boundary;"
            "exclude_point_only_contacts;no_simplification;no_filtering;"
            "target_crs_epsg2950"
        ),
        script_hash=script_hash,
        source_hashes=source_hashes,
    )
    membership_schema = build_nonspatial_schema(
        PATCH_MEMBERSHIP_FIELDS,
        dataset_name="montreal_physical_cuvette_patch_membership_2021",
        policy=(
            "every_prepared_patch_assigned_exactly_once;"
            "deterministic_component_and_patch_order"
        ),
        script_hash=script_hash,
        source_hashes=source_hashes,
    )
    physical_tract_bridge_schema = build_geoparquet_schema(
        PHYSICAL_TRACT_BRIDGE_FIELDS,
        bbox=bridge_bbox,
        dataset_name="montreal_physical_cuvette_tract_intersections_2021",
        policy=(
            "group_stage3_patch_tract_intersections_by_physical_cuvette_and_zone;"
            "union_component_intersection_geometries;preserve_positive_area;"
            "target_crs_epsg2950"
        ),
        script_hash=script_hash,
        source_hashes=source_hashes,
    )
    tract_physical_feature_schema = build_nonspatial_schema(
        TRACT_PHYSICAL_FEATURE_FIELDS,
        dataset_name="montreal_tract_physical_cuvette_features_2021",
        policy=(
            "one_row_per_540_benchmark_zones;benchmark_order_preserved;"
            "zero_fill_no_intersection;physical_counts_from_reconstructed_components"
        ),
        script_hash=script_hash,
        source_hashes=source_hashes,
    )

    try:
        print("Loading and validating 410,694 prepared patches...", flush=True)
        prepared = load_prepared_patches()

        print(
            "Building the exact edge-sharing connectivity graph...",
            flush=True,
        )
        roots, connectivity_audit = reconstruct_connectivity(
            prepared["geometries"],
            prepared["depth_classes"],
        )

        print("Dissolving connected components...", flush=True)
        physical, reconstruction_audit = reconstruct_physical_cuvettes(
            prepared,
            roots,
            physical_schema=physical_schema,
            membership_schema=membership_schema,
        )

        print(
            "Grouping Stage-3 patch intersections into physical cuvette "
            "intersections...",
            flush=True,
        )
        tract_reference = load_patch_tract_features()
        bridge_audit, tract_rows = build_physical_tract_bridge_and_features(
            physical,
            tract_reference,
            bridge_schema=physical_tract_bridge_schema,
            tract_feature_schema=tract_physical_feature_schema,
        )

        physical_output_rows = pq.ParquetFile(
            TEMP_PHYSICAL_CUVETTES_PATH
        ).metadata.num_rows
        membership_output_rows = pq.ParquetFile(
            TEMP_PATCH_MEMBERSHIP_PATH
        ).metadata.num_rows
        physical_bridge_output_rows = pq.ParquetFile(
            TEMP_PHYSICAL_TRACT_BRIDGE_PATH
        ).metadata.num_rows
        tract_feature_output_rows = pq.ParquetFile(
            TEMP_TRACT_PHYSICAL_FEATURE_PATH
        ).metadata.num_rows

        validation = {
            "all_prepared_patches_assigned_exactly_once": (
                membership_output_rows == EXPECTED_PREPARED_PATCH_COUNT
                and len(physical["patch_id_to_physical_ordinal"])
                == EXPECTED_PREPARED_PATCH_COUNT
            ),
            "physical_cuvette_ids_unique": (
                physical_output_rows
                == reconstruction_audit["unique_physical_cuvette_id_count"]
            ),
            "all_physical_geometries_valid": (
                reconstruction_audit["invalid_output_geometry_count"] == 0
            ),
            "physical_area_does_not_exceed_component_patch_area": (
                reconstruction_audit["total_component_overlap_area_m2"]
                >= 0.0
            ),
            "physical_tract_intersection_ids_unique": (
                physical_bridge_output_rows
                == bridge_audit["unique_intersection_id_count"]
            ),
            "no_physical_cuvette_overcoverage_across_tracts": (
                bridge_audit[
                    "physical_cuvettes_overcovered_by_benchmark"
                ]
                == 0
            ),
            "physical_intersection_area_matches_stage3_patch_area": (
                approximately_equal_area(
                    bridge_audit["total_physical_intersection_area_m2"],
                    bridge_audit[
                        "expected_stage3_patch_intersection_area_m2"
                    ],
                )
            ),
            "tract_feature_output_has_exactly_540_rows": (
                tract_feature_output_rows == EXPECTED_BENCHMARK_TRACT_COUNT
            ),
            "tract_feature_zone_ids_unique": (
                len({row["zone_id"] for row in tract_rows})
                == EXPECTED_BENCHMARK_TRACT_COUNT
            ),
            "tract_feature_order_matches_stage3": (
                [row["zone_id"] for row in tract_rows]
                == tract_reference["zone_ids"]
            ),
            "tract_physical_area_matches_stage3_footprint": (
                all(
                    approximately_equal_area(
                        float(row["physical_cuvette_area_m2"]),
                        float(tract_reference["footprint_areas"][index]),
                    )
                    for index, row in enumerate(tract_rows)
                )
            ),
        }

        failed_validations = [
            name for name, passed in validation.items() if not passed
        ]

        if failed_validations:
            raise ValueError(
                "Final reconstruction validations failed: "
                f"{failed_validations}"
            )

        os.replace(TEMP_PHYSICAL_CUVETTES_PATH, PHYSICAL_CUVETTES_PATH)
        os.replace(TEMP_PATCH_MEMBERSHIP_PATH, PATCH_MEMBERSHIP_PATH)
        os.replace(
            TEMP_PHYSICAL_TRACT_BRIDGE_PATH,
            PHYSICAL_TRACT_BRIDGE_PATH,
        )
        os.replace(
            TEMP_TRACT_PHYSICAL_FEATURE_PATH,
            TRACT_PHYSICAL_FEATURE_PATH,
        )

        output_manifest = {
            "physical_cuvettes": {
                "path": str(PHYSICAL_CUVETTES_PATH),
                "row_count": int(physical_output_rows),
                "size_bytes": PHYSICAL_CUVETTES_PATH.stat().st_size,
                "sha256": sha256_file(PHYSICAL_CUVETTES_PATH),
            },
            "patch_membership": {
                "path": str(PATCH_MEMBERSHIP_PATH),
                "row_count": int(membership_output_rows),
                "size_bytes": PATCH_MEMBERSHIP_PATH.stat().st_size,
                "sha256": sha256_file(PATCH_MEMBERSHIP_PATH),
            },
            "physical_tract_bridge": {
                "path": str(PHYSICAL_TRACT_BRIDGE_PATH),
                "row_count": int(physical_bridge_output_rows),
                "size_bytes": PHYSICAL_TRACT_BRIDGE_PATH.stat().st_size,
                "sha256": sha256_file(PHYSICAL_TRACT_BRIDGE_PATH),
            },
            "tract_physical_features": {
                "path": str(TRACT_PHYSICAL_FEATURE_PATH),
                "row_count": int(tract_feature_output_rows),
                "size_bytes": TRACT_PHYSICAL_FEATURE_PATH.stat().st_size,
                "sha256": sha256_file(TRACT_PHYSICAL_FEATURE_PATH),
            },
            "audit": {
                "path": str(RECONSTRUCTION_AUDIT_PATH),
            },
        }

        audit = {
            "report_schema_version": "1.0",
            "status": "PASS",
            "dataset": {
                "name": (
                    "Reconstructed physical runoff-retention cuvettes from "
                    "Montréal 2021 depth patches"
                ),
                "year": DATASET_YEAR,
                "crs_epsg": TARGET_EPSG,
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
                "physical_cuvette_definition": (
                    "connected component of prepared depth-class polygons"
                ),
                "positive_overlap_connects": True,
                "shared_boundary_segment_connects": True,
                "point_only_contact_connects": False,
                "minimum_positive_overlap_area_m2": (
                    MIN_POSITIVE_OVERLAP_AREA_M2
                ),
                "minimum_shared_boundary_length_m": (
                    MIN_SHARED_BOUNDARY_LENGTH_M
                ),
                "hydraulic_catchment_inference_performed": False,
                "sewer_connectivity_inference_performed": False,
                "simplification_applied": False,
                "minimum_area_filter_applied": False,
                "prepared_patches_dropped": False,
                "benchmark_universe_preserved": True,
                "benchmark_row_order_preserved": True,
                "outputs_written_only_under_dataset_output_folder": True,
                "input_files_modified": False,
            },
            "inputs": {
                "prepared_cuvettes": {
                    "path": str(PREPARED_PATH),
                    "sha256": input_contract["prepared_sha256"],
                    "row_count": input_contract["prepared_row_count"],
                    "audit_path": str(PREPARATION_AUDIT_PATH),
                    "audit_status": input_contract[
                        "preparation_audit"
                    ].get("status"),
                },
                "patch_tract_bridge": {
                    "path": str(PATCH_TRACT_BRIDGE_PATH),
                    "sha256": input_contract[
                        "patch_tract_bridge_sha256"
                    ],
                    "row_count": input_contract[
                        "patch_tract_bridge_row_count"
                    ],
                    "audit_path": str(PATCH_TRACT_AUDIT_PATH),
                    "audit_status": input_contract[
                        "patch_tract_audit"
                    ].get("status"),
                },
                "patch_tract_features": {
                    "path": str(PATCH_TRACT_FEATURE_PATH),
                    "sha256": input_contract[
                        "patch_tract_feature_sha256"
                    ],
                    "row_count": input_contract[
                        "tract_feature_row_count"
                    ],
                },
            },
            "connectivity": connectivity_audit,
            "reconstruction": reconstruction_audit,
            "physical_tract_intersection": bridge_audit,
            "tract_features": {
                "row_count": tract_feature_output_rows,
                "zone_id_order": tract_reference["zone_ids"],
                "physical_cuvette_count": summarize_numeric(
                    row["physical_cuvette_count"] for row in tract_rows
                ),
                "physical_cuvette_density_per_km2": summarize_numeric(
                    row["physical_cuvette_density_per_km2"]
                    for row in tract_rows
                ),
                "physical_cuvette_area_m2": summarize_numeric(
                    row["physical_cuvette_area_m2"] for row in tract_rows
                ),
                "physical_cuvette_area_fraction": summarize_numeric(
                    row["physical_cuvette_area_fraction"]
                    for row in tract_rows
                ),
                "deep_physical_cuvette_count": summarize_numeric(
                    row["deep_physical_cuvette_count"]
                    for row in tract_rows
                ),
                "cross_tract_physical_cuvette_count": summarize_numeric(
                    row["cross_tract_physical_cuvette_count"]
                    for row in tract_rows
                ),
            },
            "validation": validation,
            "outputs": output_manifest,
            "next_stage_contract": {
                "physical_cuvette_primary_identifier": (
                    "physical_cuvette_id"
                ),
                "patch_membership_cardinality": (
                    "many patches to exactly one physical cuvette"
                ),
                "physical_tract_bridge_primary_identifier": (
                    "intersection_id"
                ),
                "physical_tract_bridge_geometry_column": "geometry",
                "physical_tract_bridge_geometry_encoding": "WKB",
                "physical_tract_bridge_crs_epsg": TARGET_EPSG,
                "tract_feature_primary_identifier": "zone_id",
                "tract_feature_row_count": EXPECTED_BENCHMARK_TRACT_COUNT,
                "tract_feature_join_cardinality": "one_to_one",
                "physical_count_semantics": (
                    "connected mapped depression footprints reconstructed "
                    "from depth-class patches"
                ),
            },
        }

        TEMP_RECONSTRUCTION_AUDIT_PATH.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(
            TEMP_RECONSTRUCTION_AUDIT_PATH,
            RECONSTRUCTION_AUDIT_PATH,
        )

    except Exception:
        cleanup_temporary_outputs()
        raise

    print()
    print("===== RECONSTRUCTION COMPLETE =====")
    print(f"status: PASS")
    print(
        "physical cuvettes: "
        f"{reconstruction_audit['physical_cuvette_count']:,}"
    )
    print(
        "patch memberships: "
        f"{reconstruction_audit['patch_membership_row_count']:,}"
    )
    print(
        "physical-to-tract intersections: "
        f"{bridge_audit['physical_tract_intersection_row_count']:,}"
    )
    print(f"tract feature rows: {len(tract_rows):,}")
    print()
    print("Outputs:")
    print(PHYSICAL_CUVETTES_PATH)
    print(PATCH_MEMBERSHIP_PATH)
    print(PHYSICAL_TRACT_BRIDGE_PATH)
    print(TRACT_PHYSICAL_FEATURE_PATH)
    print(RECONSTRUCTION_AUDIT_PATH)


if __name__ == "__main__":
    main()
