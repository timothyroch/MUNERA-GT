"""
Prepare the Montréal 2021 runoff-retention depression polygons.

Input
-----
data/external/montreal_cuvettes_retention_eau_ruissellement/
    raw/cuvettes-retention-eau-ruissellement-2021/
        cuvettes-retention-eau-ruissellement-2021.shp
        cuvettes-retention-eau-ruissellement-2021.shx
        cuvettes-retention-eau-ruissellement-2021.dbf
        cuvettes-retention-eau-ruissellement-2021.prj
        cuvettes-retention-eau-ruissellement-2021.CPG

Outputs
-------
data/external/montreal_cuvettes_retention_eau_ruissellement/output/
    cuvettes_2021_prepared.parquet
    cuvettes_2021_preparation_audit.json

The Parquet file follows the GeoParquet convention: the ``geometry`` column
contains WKB geometries in EPSG:2950 and the file schema contains GeoParquet
metadata.

Frozen preparation policy
-------------------------
- Verify the exact inspected source files with SHA-256 checksums.
- Preserve all 410,694 source records and their original row indices.
- Normalize the four published depth-class labels.
- Repair invalid geometries deterministically.
- Keep polygonal repair results only; fail rather than silently discard a row.
- Recompute area and perimeter from the prepared EPSG:2950 geometry.
- Retain Shape_Area and Shape_Leng only as source provenance.
- Create a deterministic patch ID from normalized attributes and prepared WKB.
- Do not simplify, clip, dissolve, deduplicate, or apply a minimum-area filter.
- Write outputs atomically under output/ only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit(
        "pyarrow is required to write the prepared GeoParquet output.\n"
        "Install it in the active environment with:\n"
        "python -m pip install pyarrow"
    ) from exc

try:
    import shapefile
except ImportError as exc:
    raise SystemExit(
        "pyshp is required to read the source Shapefile.\n"
        "Install it in the active environment with:\n"
        "python -m pip install pyshp"
    ) from exc

try:
    from pyproj import CRS
except ImportError as exc:
    raise SystemExit(
        "pyproj is required to verify the source CRS.\n"
        "Install it in the active environment with:\n"
        "python -m pip install pyproj"
    ) from exc

try:
    from shapely.geometry import shape as shapely_shape
    from shapely.ops import unary_union
    from shapely.validation import explain_validity
except ImportError as exc:
    raise SystemExit(
        "shapely is required to repair and measure the geometries.\n"
        "Install it in the active environment with:\n"
        "python -m pip install shapely"
    ) from exc

try:
    from shapely import make_valid as _shapely_make_valid
except ImportError:
    try:
        from shapely.validation import make_valid as _shapely_make_valid
    except ImportError:
        _shapely_make_valid = None

try:
    from shapely import normalize as _shapely_normalize
except ImportError:
    _shapely_normalize = None

try:
    from shapely import to_wkb as _shapely_to_wkb
except ImportError:
    _shapely_to_wkb = None

try:
    from shapely.wkb import dumps as _shapely_wkb_dumps
except ImportError:
    _shapely_wkb_dumps = None


# =============================================================================
# Frozen dataset contract
# =============================================================================


SCRIPT_VERSION = "1.0"
DATASET_YEAR = 2021
EXPECTED_EPSG = 2950
EXPECTED_FEATURE_COUNT = 410_694
EXPECTED_SOURCE_INVALID_GEOMETRY_COUNT = 14_807
EXPECTED_SOURCE_AREA_MISMATCH_COUNT = 4_346

BATCH_SIZE = 5_000
PROGRESS_INTERVAL = 25_000

AREA_ABSOLUTE_TOLERANCE_M2 = 0.05
AREA_RELATIVE_TOLERANCE = 1e-6
LENGTH_ABSOLUTE_TOLERANCE_M = 0.05
LENGTH_RELATIVE_TOLERANCE = 1e-6

EXPECTED_FIELDS = (
    "Shape_Leng",
    "Shape_Area",
    "Classe",
    "NOM_OFFICI",
)

EXPECTED_CLASS_COUNTS = {
    "0 à 50 mm": 59_446,
    "50 à 100 mm": 83_875,
    "100 à 300 mm": 166_461,
    "> 300 mm": 100_912,
}

CLASS_DEFINITIONS: dict[str, dict[str, Any]] = {
    "0 à 50 mm": {
        "depth_class": "0_50_mm",
        "depth_class_order": 1,
        "depth_min_mm": 0,
        "depth_max_mm": 50,
        "is_deep_class": False,
    },
    "50 à 100 mm": {
        "depth_class": "50_100_mm",
        "depth_class_order": 2,
        "depth_min_mm": 50,
        "depth_max_mm": 100,
        "is_deep_class": False,
    },
    "100 à 300 mm": {
        "depth_class": "100_300_mm",
        "depth_class_order": 3,
        "depth_min_mm": 100,
        "depth_max_mm": 300,
        "is_deep_class": True,
    },
    "> 300 mm": {
        "depth_class": "gt_300_mm",
        "depth_class_order": 4,
        "depth_min_mm": 300,
        "depth_max_mm": None,
        "is_deep_class": True,
    },
}

EXPECTED_SOURCE_SHA256 = {
    "cuvettes-retention-eau-ruissellement-2021.shp": (
        "b31a2708bed2be631ca09e315211afb2065c1490439b5aea4e5f06a0bda70e27"
    ),
    "cuvettes-retention-eau-ruissellement-2021.dbf": (
        "5b99fd136a90b7069eaf79a3be5848d8b42013c26da709e4ada18093fe5ad501"
    ),
    "cuvettes-retention-eau-ruissellement-2021.shx": (
        "2126ac6176d7ebc23bd08fa23f220f13847483ce3e4f6c55e9256c908d8bb420"
    ),
    "cuvettes-retention-eau-ruissellement-2021.prj": (
        "0fe479e32481787d12e61f71af4870b14eb23b114794d533ed30e5232d92010a"
    ),
    "cuvettes-retention-eau-ruissellement-2021.CPG": (
        "3ad3031f5503a4404af825262ee8232cc04d4ea6683d42c5dd0a2f2a27ac9824"
    ),
}


# =============================================================================
# Paths
# =============================================================================


DATASET_ROOT = Path(__file__).resolve().parent
RAW_DIR = (
    DATASET_ROOT
    / "raw"
    / "cuvettes-retention-eau-ruissellement-2021"
)
RAW_STEM = RAW_DIR / "cuvettes-retention-eau-ruissellement-2021"

SHP_PATH = RAW_STEM.with_suffix(".shp")
DBF_PATH = RAW_STEM.with_suffix(".dbf")
SHX_PATH = RAW_STEM.with_suffix(".shx")
PRJ_PATH = RAW_STEM.with_suffix(".prj")
CPG_PATH = RAW_STEM.with_suffix(".CPG")

OUTPUT_DIR = DATASET_ROOT / "output"
PREPARED_PARQUET_PATH = OUTPUT_DIR / "cuvettes_2021_prepared.parquet"
PREPARATION_AUDIT_PATH = OUTPUT_DIR / "cuvettes_2021_preparation_audit.json"

TEMP_PARQUET_PATH = OUTPUT_DIR / ".cuvettes_2021_prepared.parquet.tmp"
TEMP_AUDIT_PATH = OUTPUT_DIR / ".cuvettes_2021_preparation_audit.json.tmp"


# =============================================================================
# Output schema
# =============================================================================


OUTPUT_FIELDS = (
    pa.field("patch_id", pa.string(), nullable=False),
    pa.field("source_feature_index", pa.int64(), nullable=False),
    pa.field("source_dataset_year", pa.int16(), nullable=False),
    pa.field("depth_class_raw", pa.string(), nullable=False),
    pa.field("depth_class", pa.string(), nullable=False),
    pa.field("depth_class_order", pa.int8(), nullable=False),
    pa.field("depth_min_mm", pa.int16(), nullable=False),
    pa.field("depth_max_mm", pa.int16(), nullable=True),
    pa.field("is_deep_class", pa.bool_(), nullable=False),
    pa.field("borough_name", pa.string(), nullable=False),
    pa.field("source_shape_area_m2", pa.float64(), nullable=False),
    pa.field("source_shape_length_m", pa.float64(), nullable=False),
    pa.field("source_geometry_type", pa.string(), nullable=False),
    pa.field("source_geometry_valid", pa.bool_(), nullable=False),
    pa.field("source_validity_reason", pa.string(), nullable=True),
    pa.field("source_geometry_area_m2", pa.float64(), nullable=False),
    pa.field("source_geometry_perimeter_m", pa.float64(), nullable=False),
    pa.field("repair_applied", pa.bool_(), nullable=False),
    pa.field("repair_method", pa.string(), nullable=False),
    pa.field("prepared_geometry_type", pa.string(), nullable=False),
    pa.field("polygon_component_count", pa.int32(), nullable=False),
    pa.field("interior_ring_count", pa.int32(), nullable=False),
    pa.field("area_m2", pa.float64(), nullable=False),
    pa.field("perimeter_m", pa.float64(), nullable=False),
    pa.field("centroid_x", pa.float64(), nullable=False),
    pa.field("centroid_y", pa.float64(), nullable=False),
    pa.field("min_x", pa.float64(), nullable=False),
    pa.field("min_y", pa.float64(), nullable=False),
    pa.field("max_x", pa.float64(), nullable=False),
    pa.field("max_y", pa.float64(), nullable=False),
    pa.field("repair_area_delta_m2", pa.float64(), nullable=False),
    pa.field("repair_area_relative_delta", pa.float64(), nullable=False),
    pa.field("source_area_delta_m2", pa.float64(), nullable=False),
    pa.field("source_area_relative_delta", pa.float64(), nullable=False),
    pa.field("source_length_delta_m", pa.float64(), nullable=False),
    pa.field("source_length_relative_delta", pa.float64(), nullable=False),
    pa.field("geometry", pa.binary(), nullable=False),
)


# =============================================================================
# General utilities
# =============================================================================


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required source file is missing: {path}")


def require_nonblank_text(value: Any, field_name: str, index: int) -> str:
    if value is None:
        raise ValueError(
            f"Feature {index} has a null value for required field {field_name!r}."
        )

    text = str(value).strip()

    if not text:
        raise ValueError(
            f"Feature {index} has a blank value for required field {field_name!r}."
        )

    return text


def require_finite_float(value: Any, field_name: str, index: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Feature {index} has a non-numeric {field_name!r}: {value!r}."
        ) from exc

    if not math.isfinite(number):
        raise ValueError(
            f"Feature {index} has a non-finite {field_name!r}: {number!r}."
        )

    return number


def symmetric_relative_difference(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def signed_relative_delta(new_value: float, reference_value: float) -> float:
    return (new_value - reference_value) / max(abs(reference_value), 1e-12)


def exceeds_tolerance(
    a: float,
    b: float,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> bool:
    absolute_error = abs(a - b)
    permitted_error = max(
        absolute_tolerance,
        relative_tolerance * max(abs(a), abs(b)),
    )
    return absolute_error > permitted_error


def percentile_from_sorted(values: list[float], probability: float) -> float | None:
    if not values:
        return None

    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between zero and one.")

    if len(values) == 1:
        return values[0]

    position = probability * (len(values) - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    if lower_index == upper_index:
        return values[lower_index]

    lower_value = values[lower_index]
    upper_value = values[upper_index]
    interpolation_weight = position - lower_index

    return lower_value + interpolation_weight * (upper_value - lower_value)


def summarize_numeric(values: Iterable[float]) -> dict[str, float | int | None]:
    materialized = list(values)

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
        "p01": percentile_from_sorted(ordered, 0.01),
        "p10": percentile_from_sorted(ordered, 0.10),
        "median": percentile_from_sorted(ordered, 0.50),
        "p90": percentile_from_sorted(ordered, 0.90),
        "p99": percentile_from_sorted(ordered, 0.99),
        "max": ordered[-1],
        "mean": math.fsum(ordered) / len(ordered),
        "sum": math.fsum(ordered),
    }


def counter_as_sorted_dict(counter: Counter[Any]) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in sorted(counter.items(), key=lambda item: str(item[0]))
    }


def script_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


# =============================================================================
# Geometry utilities
# =============================================================================


def iter_polygon_parts(geometry: Any) -> Iterable[Any]:
    geometry_type = geometry.geom_type

    if geometry_type == "Polygon":
        yield geometry
        return

    if geometry_type == "MultiPolygon":
        yield from geometry.geoms
        return

    if hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from iter_polygon_parts(child)


def extract_polygonal_geometry(geometry: Any) -> Any:
    parts = [part for part in iter_polygon_parts(geometry) if not part.is_empty]

    if not parts:
        raise ValueError(
            "Geometry repair produced no polygonal component."
        )

    if len(parts) == 1:
        return parts[0]

    return unary_union(parts)


def normalize_geometry(geometry: Any) -> Any:
    if _shapely_normalize is not None:
        normalized = _shapely_normalize(geometry)
        if normalized is not None:
            return normalized

    normalize_method: Callable[[], Any] | None = getattr(
        geometry,
        "normalize",
        None,
    )

    if normalize_method is not None:
        normalized = normalize_method()
        if normalized is not None:
            return normalized

    return geometry


def geometry_to_wkb(geometry: Any) -> bytes:
    if _shapely_to_wkb is not None:
        return bytes(
            _shapely_to_wkb(
                geometry,
                hex=False,
                output_dimension=2,
                byte_order=1,
                include_srid=False,
            )
        )

    if _shapely_wkb_dumps is not None:
        return bytes(
            _shapely_wkb_dumps(
                geometry,
                hex=False,
                output_dimension=2,
                big_endian=False,
            )
        )

    return bytes(geometry.wkb)


def repair_geometry(source_geometry: Any) -> tuple[Any, str]:
    if source_geometry.is_empty:
        raise ValueError("Source geometry is empty.")

    if source_geometry.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError(
            "Source geometry must be Polygon or MultiPolygon; observed "
            f"{source_geometry.geom_type!r}."
        )

    if source_geometry.is_valid:
        candidate = source_geometry
        repair_method = "none"
    else:
        if _shapely_make_valid is not None:
            candidate = _shapely_make_valid(source_geometry)
            repair_method = "make_valid"
        else:
            candidate = source_geometry.buffer(0)
            repair_method = "buffer_0"

        candidate = extract_polygonal_geometry(candidate)

        if not candidate.is_valid:
            candidate = extract_polygonal_geometry(candidate.buffer(0))
            repair_method = f"{repair_method}_then_buffer_0"

    candidate = extract_polygonal_geometry(candidate)
    candidate = normalize_geometry(candidate)

    if candidate.is_empty:
        raise ValueError("Prepared geometry is empty.")

    if candidate.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError(
            "Prepared geometry is not polygonal; observed "
            f"{candidate.geom_type!r}."
        )

    if not candidate.is_valid:
        raise ValueError(
            "Prepared geometry remains invalid: "
            f"{explain_validity(candidate)}"
        )

    if not math.isfinite(candidate.area) or candidate.area <= 0.0:
        raise ValueError(
            f"Prepared geometry has non-positive or non-finite area: {candidate.area!r}."
        )

    return candidate, repair_method


def polygon_component_count(geometry: Any) -> int:
    if geometry.geom_type == "Polygon":
        return 1
    return len(geometry.geoms)


def interior_ring_count(geometry: Any) -> int:
    if geometry.geom_type == "Polygon":
        return len(geometry.interiors)
    return sum(len(part.interiors) for part in geometry.geoms)


def build_patch_id(
    *,
    source_feature_index: int,
    depth_class: str,
    borough_name: str,
    geometry_wkb: bytes,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"montreal_cuvettes_2021\0")
    digest.update(str(source_feature_index).encode("ascii"))
    digest.update(b"\0")
    digest.update(depth_class.encode("utf-8"))
    digest.update(b"\0")
    digest.update(borough_name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(geometry_wkb)
    return f"cuv2021_{digest.hexdigest()[:32]}"


# =============================================================================
# Contract validation and metadata
# =============================================================================


def validate_source_files() -> dict[str, dict[str, Any]]:
    source_paths = (SHP_PATH, DBF_PATH, SHX_PATH, PRJ_PATH, CPG_PATH)
    manifest: dict[str, dict[str, Any]] = {}

    for path in source_paths:
        require_file(path)
        observed_sha256 = sha256_file(path)
        expected_sha256 = EXPECTED_SOURCE_SHA256[path.name]

        if observed_sha256 != expected_sha256:
            raise ValueError(
                f"Source checksum mismatch for {path.name}.\n"
                f"Expected: {expected_sha256}\n"
                f"Observed: {observed_sha256}\n"
                "The preparation contract was frozen against a different source file."
            )

        manifest[path.name] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": observed_sha256,
        }

    declared_encoding = CPG_PATH.read_text(
        encoding="utf-8",
        errors="strict",
    ).strip()

    if declared_encoding.casefold().replace("-", "") != "utf8":
        raise ValueError(
            f"Expected UTF-8 in the CPG file, observed {declared_encoding!r}."
        )

    crs = CRS.from_wkt(
        PRJ_PATH.read_text(encoding="utf-8", errors="strict")
    )
    observed_epsg = crs.to_epsg()

    if observed_epsg != EXPECTED_EPSG:
        raise ValueError(
            f"Expected EPSG:{EXPECTED_EPSG}, observed EPSG:{observed_epsg}."
        )

    if not crs.is_projected:
        raise ValueError("The source CRS must be projected for metric measurements.")

    return manifest


def build_output_schema(
    *,
    crs: CRS,
    source_bounds: list[float],
    source_manifest: dict[str, dict[str, Any]],
    script_hash: str,
) -> pa.Schema:
    geo_metadata = {
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon", "MultiPolygon"],
                "crs": crs.to_json_dict(),
                "edges": "planar",
                "bbox": source_bounds,
            }
        },
    }

    source_hashes = {
        name: details["sha256"]
        for name, details in sorted(source_manifest.items())
    }

    metadata = {
        b"geo": json.dumps(
            geo_metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"dataset_name": b"montreal_cuvettes_retention_eau_ruissellement_2021",
        b"dataset_year": str(DATASET_YEAR).encode("ascii"),
        b"processing_script": Path(__file__).name.encode("utf-8"),
        b"processing_script_version": SCRIPT_VERSION.encode("ascii"),
        b"processing_script_sha256": script_hash.encode("ascii"),
        b"source_sha256": json.dumps(
            source_hashes,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"preparation_policy": (
            b"preserve_all_records;repair_invalid_polygonal_geometry;"
            b"recompute_metric_measurements;no_simplification;no_clipping;"
            b"no_dissolve;no_deduplication;no_minimum_area_filter"
        ),
    }

    return pa.schema(OUTPUT_FIELDS, metadata=metadata)


# =============================================================================
# Main preparation
# =============================================================================


def prepare() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for temporary_path in (TEMP_PARQUET_PATH, TEMP_AUDIT_PATH):
        if temporary_path.exists():
            temporary_path.unlink()

    source_manifest = validate_source_files()
    script_hash = script_sha256()

    logging.getLogger("shapefile").setLevel(logging.ERROR)

    reader = shapefile.Reader(str(SHP_PATH), encoding="utf-8")

    try:
        field_names = [field[0] for field in reader.fields[1:]]

        if tuple(field_names) != EXPECTED_FIELDS:
            raise ValueError(
                "Unexpected DBF schema.\n"
                f"Expected: {EXPECTED_FIELDS}\n"
                f"Observed: {tuple(field_names)}"
            )

        if len(reader) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_FEATURE_COUNT:,} features, observed {len(reader):,}."
            )

        if reader.shapeType != shapefile.POLYGON:
            observed_type = shapefile.SHAPETYPE_LOOKUP.get(
                reader.shapeType,
                str(reader.shapeType),
            )
            raise ValueError(
                f"Expected Shapefile POLYGON type, observed {observed_type}."
            )

        crs = CRS.from_wkt(
            PRJ_PATH.read_text(encoding="utf-8", errors="strict")
        )
        source_bounds = [float(value) for value in reader.bbox]
        output_schema = build_output_schema(
            crs=crs,
            source_bounds=source_bounds,
            source_manifest=source_manifest,
            script_hash=script_hash,
        )

        source_class_counts: Counter[str] = Counter()
        prepared_class_counts: Counter[str] = Counter()
        borough_counts: Counter[str] = Counter()
        source_geometry_type_counts: Counter[str] = Counter()
        prepared_geometry_type_counts: Counter[str] = Counter()
        repair_method_counts: Counter[str] = Counter()
        source_invalid_reason_prefix_counts: Counter[str] = Counter()

        patch_ids: set[str] = set()
        output_rows: list[dict[str, Any]] = []

        prepared_areas: list[float] = []
        prepared_perimeters: list[float] = []
        repair_area_deltas: list[float] = []
        repair_area_relative_deltas: list[float] = []
        source_area_relative_differences: list[float] = []

        source_invalid_geometry_count = 0
        repair_applied_count = 0
        final_invalid_geometry_count = 0
        source_area_mismatch_count = 0
        source_length_mismatch_count = 0
        tiny_area_below_1_m2_count = 0
        tiny_area_below_0_01_m2_count = 0

        global_min_x = math.inf
        global_min_y = math.inf
        global_max_x = -math.inf
        global_max_y = -math.inf

        writer = pq.ParquetWriter(
            TEMP_PARQUET_PATH,
            output_schema,
            compression="zstd",
            use_dictionary=[
                "depth_class_raw",
                "depth_class",
                "borough_name",
                "source_geometry_type",
                "repair_method",
                "prepared_geometry_type",
            ],
            write_statistics=True,
        )

        try:
            for source_feature_index, shape_record in enumerate(
                reader.iterShapeRecords()
            ):
                properties = shape_record.record.as_dict()

                raw_class = require_nonblank_text(
                    properties.get("Classe"),
                    "Classe",
                    source_feature_index,
                )
                borough_name = require_nonblank_text(
                    properties.get("NOM_OFFICI"),
                    "NOM_OFFICI",
                    source_feature_index,
                )

                if raw_class not in CLASS_DEFINITIONS:
                    raise ValueError(
                        f"Feature {source_feature_index} has an unexpected depth class: "
                        f"{raw_class!r}."
                    )

                class_definition = CLASS_DEFINITIONS[raw_class]
                depth_class = str(class_definition["depth_class"])

                source_shape_area_m2 = require_finite_float(
                    properties.get("Shape_Area"),
                    "Shape_Area",
                    source_feature_index,
                )
                source_shape_length_m = require_finite_float(
                    properties.get("Shape_Leng"),
                    "Shape_Leng",
                    source_feature_index,
                )

                source_geometry = shapely_shape(
                    shape_record.shape.__geo_interface__
                )

                if source_geometry.is_empty:
                    raise ValueError(
                        f"Feature {source_feature_index} has an empty source geometry."
                    )

                source_geometry_type = source_geometry.geom_type

                if source_geometry_type not in {"Polygon", "MultiPolygon"}:
                    raise ValueError(
                        f"Feature {source_feature_index} is not polygonal: "
                        f"{source_geometry_type!r}."
                    )

                source_geometry_valid = bool(source_geometry.is_valid)
                source_validity_reason: str | None = None

                if not source_geometry_valid:
                    source_invalid_geometry_count += 1
                    source_validity_reason = explain_validity(source_geometry)
                    reason_prefix = source_validity_reason.split("[", 1)[0].strip()
                    source_invalid_reason_prefix_counts[reason_prefix] += 1

                source_geometry_area_m2 = float(source_geometry.area)
                source_geometry_perimeter_m = float(source_geometry.length)

                if not math.isfinite(source_geometry_area_m2):
                    raise ValueError(
                        f"Feature {source_feature_index} has non-finite source geometry area."
                    )

                prepared_geometry, repair_method = repair_geometry(source_geometry)
                repair_applied = repair_method != "none"

                if repair_applied:
                    repair_applied_count += 1

                if not prepared_geometry.is_valid:
                    final_invalid_geometry_count += 1
                    raise ValueError(
                        f"Feature {source_feature_index} remains invalid after repair: "
                        f"{explain_validity(prepared_geometry)}"
                    )

                prepared_geometry_type = prepared_geometry.geom_type
                area_m2 = float(prepared_geometry.area)
                perimeter_m = float(prepared_geometry.length)
                centroid = prepared_geometry.centroid
                min_x, min_y, max_x, max_y = (
                    float(value) for value in prepared_geometry.bounds
                )

                if not all(
                    math.isfinite(value)
                    for value in (
                        area_m2,
                        perimeter_m,
                        centroid.x,
                        centroid.y,
                        min_x,
                        min_y,
                        max_x,
                        max_y,
                    )
                ):
                    raise ValueError(
                        f"Feature {source_feature_index} produced non-finite prepared measurements."
                    )

                if area_m2 <= 0.0:
                    raise ValueError(
                        f"Feature {source_feature_index} produced non-positive prepared area."
                    )

                if area_m2 < 1.0:
                    tiny_area_below_1_m2_count += 1

                if area_m2 < 0.01:
                    tiny_area_below_0_01_m2_count += 1

                geometry_wkb = geometry_to_wkb(prepared_geometry)
                patch_id = build_patch_id(
                    source_feature_index=source_feature_index,
                    depth_class=depth_class,
                    borough_name=borough_name,
                    geometry_wkb=geometry_wkb,
                )

                if patch_id in patch_ids:
                    raise ValueError(
                        "A duplicate deterministic patch ID was produced: "
                        f"{patch_id}. The source must be reviewed before continuing."
                    )

                patch_ids.add(patch_id)

                repair_area_delta_m2 = area_m2 - source_geometry_area_m2
                repair_area_relative_delta = signed_relative_delta(
                    area_m2,
                    source_geometry_area_m2,
                )
                source_area_delta_m2 = area_m2 - source_shape_area_m2
                source_area_relative_delta = signed_relative_delta(
                    area_m2,
                    source_shape_area_m2,
                )
                source_length_delta_m = perimeter_m - source_shape_length_m
                source_length_relative_delta = signed_relative_delta(
                    perimeter_m,
                    source_shape_length_m,
                )

                if exceeds_tolerance(
                    source_geometry_area_m2,
                    source_shape_area_m2,
                    absolute_tolerance=AREA_ABSOLUTE_TOLERANCE_M2,
                    relative_tolerance=AREA_RELATIVE_TOLERANCE,
                ):
                    source_area_mismatch_count += 1

                if exceeds_tolerance(
                    source_geometry_perimeter_m,
                    source_shape_length_m,
                    absolute_tolerance=LENGTH_ABSOLUTE_TOLERANCE_M,
                    relative_tolerance=LENGTH_RELATIVE_TOLERANCE,
                ):
                    source_length_mismatch_count += 1

                source_class_counts[raw_class] += 1
                prepared_class_counts[depth_class] += 1
                borough_counts[borough_name] += 1
                source_geometry_type_counts[source_geometry_type] += 1
                prepared_geometry_type_counts[prepared_geometry_type] += 1
                repair_method_counts[repair_method] += 1

                prepared_areas.append(area_m2)
                prepared_perimeters.append(perimeter_m)
                source_area_relative_differences.append(
                    symmetric_relative_difference(
                        area_m2,
                        source_shape_area_m2,
                    )
                )

                if repair_applied:
                    repair_area_deltas.append(repair_area_delta_m2)
                    repair_area_relative_deltas.append(
                        repair_area_relative_delta
                    )

                global_min_x = min(global_min_x, min_x)
                global_min_y = min(global_min_y, min_y)
                global_max_x = max(global_max_x, max_x)
                global_max_y = max(global_max_y, max_y)

                output_rows.append(
                    {
                        "patch_id": patch_id,
                        "source_feature_index": source_feature_index,
                        "source_dataset_year": DATASET_YEAR,
                        "depth_class_raw": raw_class,
                        "depth_class": depth_class,
                        "depth_class_order": class_definition[
                            "depth_class_order"
                        ],
                        "depth_min_mm": class_definition["depth_min_mm"],
                        "depth_max_mm": class_definition["depth_max_mm"],
                        "is_deep_class": class_definition[
                            "is_deep_class"
                        ],
                        "borough_name": borough_name,
                        "source_shape_area_m2": source_shape_area_m2,
                        "source_shape_length_m": source_shape_length_m,
                        "source_geometry_type": source_geometry_type,
                        "source_geometry_valid": source_geometry_valid,
                        "source_validity_reason": source_validity_reason,
                        "source_geometry_area_m2": source_geometry_area_m2,
                        "source_geometry_perimeter_m": (
                            source_geometry_perimeter_m
                        ),
                        "repair_applied": repair_applied,
                        "repair_method": repair_method,
                        "prepared_geometry_type": prepared_geometry_type,
                        "polygon_component_count": polygon_component_count(
                            prepared_geometry
                        ),
                        "interior_ring_count": interior_ring_count(
                            prepared_geometry
                        ),
                        "area_m2": area_m2,
                        "perimeter_m": perimeter_m,
                        "centroid_x": float(centroid.x),
                        "centroid_y": float(centroid.y),
                        "min_x": min_x,
                        "min_y": min_y,
                        "max_x": max_x,
                        "max_y": max_y,
                        "repair_area_delta_m2": repair_area_delta_m2,
                        "repair_area_relative_delta": (
                            repair_area_relative_delta
                        ),
                        "source_area_delta_m2": source_area_delta_m2,
                        "source_area_relative_delta": (
                            source_area_relative_delta
                        ),
                        "source_length_delta_m": source_length_delta_m,
                        "source_length_relative_delta": (
                            source_length_relative_delta
                        ),
                        "geometry": geometry_wkb,
                    }
                )

                if len(output_rows) >= BATCH_SIZE:
                    writer.write_table(
                        pa.Table.from_pylist(
                            output_rows,
                            schema=output_schema,
                        ),
                        row_group_size=len(output_rows),
                    )
                    output_rows.clear()

                processed_count = source_feature_index + 1

                if (
                    processed_count % PROGRESS_INTERVAL == 0
                    or processed_count == EXPECTED_FEATURE_COUNT
                ):
                    print(
                        f"Prepared {processed_count:,}/{EXPECTED_FEATURE_COUNT:,} "
                        f"features; repaired {repair_applied_count:,}.",
                        flush=True,
                    )

            if output_rows:
                writer.write_table(
                    pa.Table.from_pylist(
                        output_rows,
                        schema=output_schema,
                    ),
                    row_group_size=len(output_rows),
                )
                output_rows.clear()
        finally:
            writer.close()

        observed_source_class_counts = dict(source_class_counts)

        if observed_source_class_counts != EXPECTED_CLASS_COUNTS:
            raise ValueError(
                "Source depth-class counts changed.\n"
                f"Expected: {EXPECTED_CLASS_COUNTS}\n"
                f"Observed: {observed_source_class_counts}"
            )

        if source_invalid_geometry_count != EXPECTED_SOURCE_INVALID_GEOMETRY_COUNT:
            raise ValueError(
                "The source invalid-geometry count changed.\n"
                f"Expected: {EXPECTED_SOURCE_INVALID_GEOMETRY_COUNT:,}\n"
                f"Observed: {source_invalid_geometry_count:,}"
            )

        if source_area_mismatch_count != EXPECTED_SOURCE_AREA_MISMATCH_COUNT:
            raise ValueError(
                "The source-versus-prepared area mismatch count changed.\n"
                f"Expected: {EXPECTED_SOURCE_AREA_MISMATCH_COUNT:,}\n"
                f"Observed: {source_area_mismatch_count:,}"
            )

        if repair_applied_count != source_invalid_geometry_count:
            raise ValueError(
                "Every invalid source geometry should be repaired exactly once.\n"
                f"Invalid source geometries: {source_invalid_geometry_count:,}\n"
                f"Repair-applied rows: {repair_applied_count:,}"
            )

        if final_invalid_geometry_count != 0:
            raise ValueError(
                f"Prepared output contains {final_invalid_geometry_count:,} invalid geometries."
            )

        if len(patch_ids) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_FEATURE_COUNT:,} unique patch IDs, "
                f"observed {len(patch_ids):,}."
            )

        parquet_file = pq.ParquetFile(TEMP_PARQUET_PATH)
        parquet_row_count = parquet_file.metadata.num_rows

        if parquet_row_count != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Prepared Parquet row count is {parquet_row_count:,}; "
                f"expected {EXPECTED_FEATURE_COUNT:,}."
            )

        observed_output_fields = tuple(parquet_file.schema_arrow.names)
        expected_output_fields = tuple(field.name for field in OUTPUT_FIELDS)

        if observed_output_fields != expected_output_fields:
            raise ValueError(
                "Prepared Parquet schema does not match the frozen output schema."
            )

        parquet_sha256 = sha256_file(TEMP_PARQUET_PATH)

        audit = {
            "report_schema_version": "1.0",
            "status": "PASS",
            "dataset": {
                "name": "Cuvettes de rétention des eaux de ruissellement 2021",
                "year": DATASET_YEAR,
                "crs_epsg": EXPECTED_EPSG,
            },
            "processor": {
                "file": Path(__file__).name,
                "version": SCRIPT_VERSION,
                "sha256": script_hash,
                "python_version": sys.version.split()[0],
                "pyshp_version": getattr(shapefile, "__version__", None),
                "pyarrow_version": pa.__version__,
            },
            "source_manifest": source_manifest,
            "policy": {
                "records_preserved": True,
                "invalid_geometry_repair": True,
                "metric_measurements_recomputed": True,
                "source_measurements_used_as_authoritative": False,
                "simplification_applied": False,
                "clipping_applied": False,
                "dissolve_applied": False,
                "deduplication_applied": False,
                "minimum_area_filter_applied": False,
                "tiny_slivers_preserved": True,
                "patch_id_basis": (
                    "sha256(source feature index, normalized depth class, borough, normalized prepared WKB)"
                ),
            },
            "input_contract": {
                "expected_feature_count": EXPECTED_FEATURE_COUNT,
                "observed_feature_count": parquet_row_count,
                "expected_source_invalid_geometry_count": (
                    EXPECTED_SOURCE_INVALID_GEOMETRY_COUNT
                ),
                "observed_source_invalid_geometry_count": (
                    source_invalid_geometry_count
                ),
                "expected_source_area_mismatch_count": (
                    EXPECTED_SOURCE_AREA_MISMATCH_COUNT
                ),
                "observed_source_area_mismatch_count": (
                    source_area_mismatch_count
                ),
                "expected_class_counts": EXPECTED_CLASS_COUNTS,
                "observed_class_counts": observed_source_class_counts,
            },
            "preparation": {
                "output_row_count": parquet_row_count,
                "unique_patch_id_count": len(patch_ids),
                "repair_applied_count": repair_applied_count,
                "repair_method_counts": counter_as_sorted_dict(
                    repair_method_counts
                ),
                "source_geometry_type_counts": counter_as_sorted_dict(
                    source_geometry_type_counts
                ),
                "prepared_geometry_type_counts": counter_as_sorted_dict(
                    prepared_geometry_type_counts
                ),
                "final_invalid_geometry_count": final_invalid_geometry_count,
                "source_invalid_reason_prefix_counts": counter_as_sorted_dict(
                    source_invalid_reason_prefix_counts
                ),
                "source_length_mismatch_count": source_length_mismatch_count,
                "tiny_area_below_1_m2_count": tiny_area_below_1_m2_count,
                "tiny_area_below_0_01_m2_count": (
                    tiny_area_below_0_01_m2_count
                ),
                "prepared_class_counts": counter_as_sorted_dict(
                    prepared_class_counts
                ),
                "borough_count": len(borough_counts),
                "borough_counts": counter_as_sorted_dict(borough_counts),
                "prepared_bounds": [
                    global_min_x,
                    global_min_y,
                    global_max_x,
                    global_max_y,
                ],
            },
            "measurements": {
                "prepared_area_m2": summarize_numeric(prepared_areas),
                "prepared_perimeter_m": summarize_numeric(
                    prepared_perimeters
                ),
                "repair_area_delta_m2_on_repaired_rows": summarize_numeric(
                    repair_area_deltas
                ),
                "repair_area_relative_delta_on_repaired_rows": (
                    summarize_numeric(repair_area_relative_deltas)
                ),
                "source_area_symmetric_relative_difference": (
                    summarize_numeric(source_area_relative_differences)
                ),
            },
            "output": {
                "prepared_parquet": str(PREPARED_PARQUET_PATH),
                "prepared_parquet_size_bytes": TEMP_PARQUET_PATH.stat().st_size,
                "prepared_parquet_sha256": parquet_sha256,
                "preparation_audit": str(PREPARATION_AUDIT_PATH),
            },
            "next_stage_contract": {
                "geometry_column": "geometry",
                "geometry_encoding": "WKB",
                "crs_epsg": EXPECTED_EPSG,
                "primary_identifier": "patch_id",
                "source_index_column": "source_feature_index",
                "authoritative_area_column": "area_m2",
                "authoritative_perimeter_column": "perimeter_m",
                "source_area_column_is_provenance_only": True,
                "source_length_column_is_provenance_only": True,
            },
        }

        TEMP_AUDIT_PATH.write_text(
            json.dumps(
                audit,
                ensure_ascii=False,
                indent=2,
                sort_keys=False,
            )
            + "\n",
            encoding="utf-8",
        )

        os.replace(TEMP_PARQUET_PATH, PREPARED_PARQUET_PATH)
        os.replace(TEMP_AUDIT_PATH, PREPARATION_AUDIT_PATH)

        print("\n===== CUVETTES 2021 PREPARATION COMPLETE =====")
        print(f"status: PASS")
        print(f"source rows: {EXPECTED_FEATURE_COUNT:,}")
        print(f"output rows: {parquet_row_count:,}")
        print(f"repaired geometries: {repair_applied_count:,}")
        print(f"final invalid geometries: {final_invalid_geometry_count:,}")
        print(f"unique patch IDs: {len(patch_ids):,}")
        print(f"prepared Parquet: {PREPARED_PARQUET_PATH}")
        print(f"audit JSON: {PREPARATION_AUDIT_PATH}")
    finally:
        reader.close()


def main() -> None:
    try:
        prepare()
    except Exception:
        for temporary_path in (TEMP_PARQUET_PATH, TEMP_AUDIT_PATH):
            if temporary_path.exists():
                temporary_path.unlink()
        raise


if __name__ == "__main__":
    main()
