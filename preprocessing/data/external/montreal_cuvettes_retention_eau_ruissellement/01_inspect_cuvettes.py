"""
Inspect the raw Montréal 2021 runoff-retention depressions dataset.

This script is strictly read-only with respect to the raw source. It audits:

- source files and checksums;
- DBF schema and text encoding;
- CRS identity;
- feature, class, and borough counts;
- geometry types, validity, multipart structure, and holes;
- source versus recomputed geometry areas and lengths;
- area distributions overall and by depth class;
- exact duplicate geometries and records;
- missing, blank, malformed, or unexpected values;
- deterministic provenance needed by the canonicalization stage.

Output
------
A JSON report is written beside this script:

    inspection_cuvettes_2021.json

The script does not clean, repair, clip, union, simplify, or overwrite any
source geometry.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import shapefile

try:
    from shapely.geometry import shape as shapely_shape
    from shapely.validation import explain_validity
except ImportError as exc:
    raise SystemExit(
        "Shapely is required. Install it with:\n"
        "python -m pip install shapely"
    ) from exc

try:
    from pyproj import CRS
except ImportError:
    CRS = None


# =============================================================================
# Frozen paths and source expectations
# =============================================================================


DATASET_ROOT = Path(__file__).resolve().parent

RAW_STEM = (
    DATASET_ROOT
    / "raw"
    / "cuvettes-retention-eau-ruissellement-2021"
    / "cuvettes-retention-eau-ruissellement-2021"
)

SHP_PATH = RAW_STEM.with_suffix(".shp")
DBF_PATH = RAW_STEM.with_suffix(".dbf")
SHX_PATH = RAW_STEM.with_suffix(".shx")
PRJ_PATH = RAW_STEM.with_suffix(".prj")
CPG_PATH = RAW_STEM.with_suffix(".CPG")

REPORT_PATH = DATASET_ROOT / "inspection_cuvettes_2021.json"

REQUIRED_SOURCE_FILES = (
    SHP_PATH,
    DBF_PATH,
    SHX_PATH,
    PRJ_PATH,
    CPG_PATH,
)

OPTIONAL_SOURCE_FILES = (
    RAW_STEM.with_suffix(".sbn"),
    RAW_STEM.with_suffix(".sbx"),
    RAW_STEM.with_suffix(".xml"),
)

EXPECTED_EPSG = 2950

EXPECTED_CLASS_VALUES = (
    "0 à 50 mm",
    "50 à 100 mm",
    "100 à 300 mm",
    "> 300 mm",
)

EXPECTED_FIELDS = (
    "Shape_Leng",
    "Shape_Area",
    "Classe",
    "NOM_OFFICI",
)

TOP_EXAMPLE_LIMIT = 20

AREA_ABSOLUTE_TOLERANCE_M2 = 0.05
AREA_RELATIVE_TOLERANCE = 1e-6

LENGTH_ABSOLUTE_TOLERANCE_M = 0.05
LENGTH_RELATIVE_TOLERANCE = 1e-6


# =============================================================================
# Utilities
# =============================================================================


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def clean_text(value: Any) -> str | None:
    if value is None:
        return None

    cleaned = str(value).strip()
    return cleaned if cleaned else None


def finite_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result


def percentile_from_sorted(
    sorted_values: list[float],
    probability: float,
) -> float | None:
    if not sorted_values:
        return None

    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must fall between zero and one.")

    if len(sorted_values) == 1:
        return sorted_values[0]

    position = probability * (len(sorted_values) - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    if lower_index == upper_index:
        return sorted_values[lower_index]

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    weight = position - lower_index

    return lower_value + weight * (upper_value - lower_value)


def summarize_numeric(values: list[float]) -> dict[str, float | int | None]:
    if not values:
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

    sorted_values = sorted(values)

    return {
        "count": len(values),
        "min": sorted_values[0],
        "p01": percentile_from_sorted(sorted_values, 0.01),
        "p10": percentile_from_sorted(sorted_values, 0.10),
        "median": percentile_from_sorted(sorted_values, 0.50),
        "p90": percentile_from_sorted(sorted_values, 0.90),
        "p99": percentile_from_sorted(sorted_values, 0.99),
        "max": sorted_values[-1],
        "mean": math.fsum(values) / len(values),
        "sum": math.fsum(values),
    }


def push_largest(
    heap: list[tuple[float, int, dict[str, Any]]],
    score: float,
    feature_index: int,
    payload: dict[str, Any],
) -> None:
    item = (score, feature_index, payload)

    if len(heap) < TOP_EXAMPLE_LIMIT:
        heapq.heappush(heap, item)
        return

    if (score, feature_index) > (heap[0][0], heap[0][1]):
        heapq.heapreplace(heap, item)


def sorted_heap_payloads(
    heap: list[tuple[float, int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    return [
        payload
        for _, _, payload in sorted(
            heap,
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )
    ]


def json_counter(counter: Counter[Any]) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in sorted(
            counter.items(),
            key=lambda item: str(item[0]),
        )
    }


def polygon_components(geometry: Any) -> list[Any]:
    if geometry.geom_type == "Polygon":
        return [geometry]

    if geometry.geom_type == "MultiPolygon":
        return list(geometry.geoms)

    return []


# =============================================================================
# Inspection
# =============================================================================


def main() -> None:
    missing_required = [
        str(path)
        for path in REQUIRED_SOURCE_FILES
        if not path.exists()
    ]

    if missing_required:
        raise FileNotFoundError(
            "Missing required Shapefile components:\n- "
            + "\n- ".join(missing_required)
        )

    # PyShp can emit a large number of ring-orientation warnings while
    # constructing GeoJSON-like mappings. Geometry validity is audited
    # independently below.
    logging.getLogger("shapefile").setLevel(logging.ERROR)

    encoding = CPG_PATH.read_text(
        encoding="utf-8",
        errors="replace",
    ).strip()

    if not encoding:
        encoding = "utf-8"

    prj_wkt = PRJ_PATH.read_text(
        encoding="utf-8",
        errors="replace",
    ).strip()

    crs_epsg: int | None = None
    crs_name: str | None = None
    crs_is_projected: bool | None = None
    crs_axis_units: list[str] = []

    if CRS is not None:
        parsed_crs = CRS.from_wkt(prj_wkt)
        crs_epsg = parsed_crs.to_epsg()
        crs_name = parsed_crs.name
        crs_is_projected = parsed_crs.is_projected
        crs_axis_units = [
            axis.unit_name
            for axis in parsed_crs.axis_info
        ]

    reader = shapefile.Reader(
        str(SHP_PATH),
        encoding=encoding,
    )

    field_definitions = reader.fields[1:]
    field_names = [field[0] for field in field_definitions]

    property_schema = {
        field[0]: {
            "type": field[1],
            "size": field[2],
            "decimal": field[3],
        }
        for field in field_definitions
    }

    missing_expected_fields = sorted(
        set(EXPECTED_FIELDS) - set(field_names)
    )
    unexpected_fields = sorted(
        set(field_names) - set(EXPECTED_FIELDS)
    )

    source_manifest: dict[str, dict[str, Any]] = {}

    for path in (*REQUIRED_SOURCE_FILES, *OPTIONAL_SOURCE_FILES):
        source_manifest[path.name] = {
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else None,
            "sha256": sha256_file(path) if path.exists() else None,
        }

    attribute_null_counts: Counter[str] = Counter()
    attribute_blank_counts: Counter[str] = Counter()

    class_counts: Counter[str] = Counter()
    raw_class_counts: Counter[str] = Counter()
    borough_counts: Counter[str] = Counter()
    raw_borough_counts: Counter[str] = Counter()

    borough_class_counts: dict[str, Counter[str]] = defaultdict(Counter)

    geometry_type_counts: Counter[str] = Counter()
    invalid_reason_counts: Counter[str] = Counter()

    source_areas: list[float] = []
    computed_areas: list[float] = []
    source_lengths: list[float] = []
    computed_lengths: list[float] = []

    source_areas_by_class: dict[str, list[float]] = defaultdict(list)
    computed_areas_by_class: dict[str, list[float]] = defaultdict(list)

    exact_geometry_hash_counts: Counter[str] = Counter()
    exact_record_hash_counts: Counter[str] = Counter()

    largest_geometry_heap: list[
        tuple[float, int, dict[str, Any]]
    ] = []

    largest_area_discrepancy_heap: list[
        tuple[float, int, dict[str, Any]]
    ] = []

    largest_length_discrepancy_heap: list[
        tuple[float, int, dict[str, Any]]
    ] = []

    first_records: list[dict[str, Any]] = []
    geometry_conversion_errors: list[dict[str, Any]] = []
    invalid_geometry_examples: list[dict[str, Any]] = []

    null_geometry_count = 0
    empty_geometry_count = 0
    invalid_geometry_count = 0
    geometry_conversion_error_count = 0

    polygon_count = 0
    multipolygon_count = 0
    other_geometry_count = 0

    polygon_component_count = 0
    interior_ring_count = 0

    nonpositive_computed_area_count = 0
    nonfinite_computed_area_count = 0

    nonpositive_source_area_count = 0
    malformed_source_area_count = 0
    malformed_source_length_count = 0

    area_mismatch_count = 0
    length_mismatch_count = 0

    area_below_1_m2_count = 0
    area_below_5_m2_count = 0
    area_below_10_m2_count = 0
    area_above_10_000_m2_count = 0

    whitespace_normalized_class_count = 0
    whitespace_normalized_borough_count = 0

    feature_count_processed = 0

    for feature_index, shape_record in enumerate(
        reader.iterShapeRecords()
    ):
        feature_count_processed += 1

        raw_properties = shape_record.record.as_dict()
        source_shape = shape_record.shape

        for field_name in field_names:
            value = raw_properties.get(field_name)

            if value is None:
                attribute_null_counts[field_name] += 1
            elif isinstance(value, str) and not value.strip():
                attribute_blank_counts[field_name] += 1

        raw_class = raw_properties.get("Classe")
        raw_borough = raw_properties.get("NOM_OFFICI")

        class_value = clean_text(raw_class)
        borough_value = clean_text(raw_borough)

        raw_class_counts[str(raw_class)] += 1
        raw_borough_counts[str(raw_borough)] += 1

        if class_value is not None:
            class_counts[class_value] += 1

        if borough_value is not None:
            borough_counts[borough_value] += 1

        if class_value is not None and borough_value is not None:
            borough_class_counts[borough_value][class_value] += 1

        if isinstance(raw_class, str) and raw_class != raw_class.strip():
            whitespace_normalized_class_count += 1

        if (
            isinstance(raw_borough, str)
            and raw_borough != raw_borough.strip()
        ):
            whitespace_normalized_borough_count += 1

        source_area = finite_float(
            raw_properties.get("Shape_Area")
        )
        source_length = finite_float(
            raw_properties.get("Shape_Leng")
        )

        if source_area is None:
            malformed_source_area_count += 1
        else:
            source_areas.append(source_area)

            if class_value is not None:
                source_areas_by_class[class_value].append(source_area)

            if source_area <= 0.0:
                nonpositive_source_area_count += 1

        if source_length is None:
            malformed_source_length_count += 1
        else:
            source_lengths.append(source_length)

        geometry_type_from_header = shapefile.SHAPETYPE_LOOKUP.get(
            source_shape.shapeType,
            str(source_shape.shapeType),
        )

        if source_shape.shapeType == shapefile.NULL:
            null_geometry_count += 1
            geometry_type_counts["NULL"] += 1
            continue

        try:
            geometry = shapely_shape(
                source_shape.__geo_interface__
            )
        except Exception as exc:
            geometry_conversion_error_count += 1

            if len(geometry_conversion_errors) < TOP_EXAMPLE_LIMIT:
                geometry_conversion_errors.append(
                    {
                        "feature_index": feature_index,
                        "source_geometry_type": (
                            geometry_type_from_header
                        ),
                        "class": class_value,
                        "borough": borough_value,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

            continue

        geometry_type_counts[geometry.geom_type] += 1

        if geometry.is_empty:
            empty_geometry_count += 1
            continue

        if geometry.geom_type == "Polygon":
            polygon_count += 1
        elif geometry.geom_type == "MultiPolygon":
            multipolygon_count += 1
        else:
            other_geometry_count += 1

        components = polygon_components(geometry)
        polygon_component_count += len(components)
        interior_ring_count += sum(
            len(component.interiors)
            for component in components
        )

        computed_area = float(geometry.area)
        computed_length = float(geometry.length)

        if not math.isfinite(computed_area):
            nonfinite_computed_area_count += 1
            continue

        computed_areas.append(computed_area)
        computed_lengths.append(computed_length)

        if class_value is not None:
            computed_areas_by_class[class_value].append(
                computed_area
            )

        if computed_area <= 0.0:
            nonpositive_computed_area_count += 1

        if computed_area < 1.0:
            area_below_1_m2_count += 1

        if computed_area < 5.0:
            area_below_5_m2_count += 1

        if computed_area < 10.0:
            area_below_10_m2_count += 1

        if computed_area > 10_000.0:
            area_above_10_000_m2_count += 1

        is_valid = bool(geometry.is_valid)

        if not is_valid:
            invalid_geometry_count += 1
            reason = explain_validity(geometry)
            invalid_reason_counts[reason] += 1

            if len(invalid_geometry_examples) < TOP_EXAMPLE_LIMIT:
                invalid_geometry_examples.append(
                    {
                        "feature_index": feature_index,
                        "class": class_value,
                        "borough": borough_value,
                        "geometry_type": geometry.geom_type,
                        "computed_area_m2": computed_area,
                        "reason": reason,
                    }
                )

        geometry_wkb = geometry.wkb
        geometry_hash = hashlib.blake2b(
            geometry_wkb,
            digest_size=16,
        ).hexdigest()

        exact_geometry_hash_counts[geometry_hash] += 1

        record_digest = hashlib.blake2b(digest_size=16)
        record_digest.update(geometry_wkb)
        record_digest.update(
            (class_value or "<NULL>").encode("utf-8")
        )
        record_digest.update(b"\0")
        record_digest.update(
            (borough_value or "<NULL>").encode("utf-8")
        )

        exact_record_hash_counts[
            record_digest.hexdigest()
        ] += 1

        if source_area is not None:
            area_absolute_error = abs(
                computed_area - source_area
            )
            area_relative_error = (
                area_absolute_error
                / max(abs(source_area), abs(computed_area), 1e-12)
            )

            area_tolerance = max(
                AREA_ABSOLUTE_TOLERANCE_M2,
                AREA_RELATIVE_TOLERANCE
                * max(abs(source_area), abs(computed_area)),
            )

            if area_absolute_error > area_tolerance:
                area_mismatch_count += 1

            push_largest(
                largest_area_discrepancy_heap,
                area_relative_error,
                feature_index,
                {
                    "feature_index": feature_index,
                    "class": class_value,
                    "borough": borough_value,
                    "source_area_m2": source_area,
                    "computed_area_m2": computed_area,
                    "absolute_error_m2": area_absolute_error,
                    "relative_error": area_relative_error,
                    "is_valid": is_valid,
                },
            )

        if source_length is not None:
            length_absolute_error = abs(
                computed_length - source_length
            )
            length_relative_error = (
                length_absolute_error
                / max(
                    abs(source_length),
                    abs(computed_length),
                    1e-12,
                )
            )

            length_tolerance = max(
                LENGTH_ABSOLUTE_TOLERANCE_M,
                LENGTH_RELATIVE_TOLERANCE
                * max(
                    abs(source_length),
                    abs(computed_length),
                ),
            )

            if length_absolute_error > length_tolerance:
                length_mismatch_count += 1

            push_largest(
                largest_length_discrepancy_heap,
                length_relative_error,
                feature_index,
                {
                    "feature_index": feature_index,
                    "class": class_value,
                    "borough": borough_value,
                    "source_length_m": source_length,
                    "computed_length_m": computed_length,
                    "absolute_error_m": length_absolute_error,
                    "relative_error": length_relative_error,
                    "is_valid": is_valid,
                },
            )

        push_largest(
            largest_geometry_heap,
            computed_area,
            feature_index,
            {
                "feature_index": feature_index,
                "class": class_value,
                "borough": borough_value,
                "geometry_type": geometry.geom_type,
                "source_area_m2": source_area,
                "computed_area_m2": computed_area,
                "computed_length_m": computed_length,
                "is_valid": is_valid,
            },
        )

        if len(first_records) < 10:
            first_records.append(
                {
                    "feature_index": feature_index,
                    "class": class_value,
                    "borough": borough_value,
                    "geometry_type": geometry.geom_type,
                    "source_area_m2": source_area,
                    "computed_area_m2": computed_area,
                    "source_length_m": source_length,
                    "computed_length_m": computed_length,
                    "is_valid": is_valid,
                }
            )

    reader.close()

    exact_geometry_duplicate_groups = sum(
        1
        for count in exact_geometry_hash_counts.values()
        if count > 1
    )
    exact_geometry_duplicate_excess_records = sum(
        count - 1
        for count in exact_geometry_hash_counts.values()
        if count > 1
    )

    exact_record_duplicate_groups = sum(
        1
        for count in exact_record_hash_counts.values()
        if count > 1
    )
    exact_record_duplicate_excess_records = sum(
        count - 1
        for count in exact_record_hash_counts.values()
        if count > 1
    )

    observed_classes = sorted(class_counts)
    unexpected_class_values = sorted(
        set(observed_classes) - set(EXPECTED_CLASS_VALUES)
    )
    missing_class_values = sorted(
        set(EXPECTED_CLASS_VALUES) - set(observed_classes)
    )

    stable_id_candidates = [
        field_name
        for field_name in field_names
        if field_name.casefold()
        in {
            "id",
            "cuvette_id",
            "objectid",
            "fid",
            "uuid",
            "guid",
        }
    ]

    computed_area_stats_by_class = {
        class_value: summarize_numeric(
            computed_areas_by_class[class_value]
        )
        for class_value in sorted(computed_areas_by_class)
    }

    source_area_stats_by_class = {
        class_value: summarize_numeric(
            source_areas_by_class[class_value]
        )
        for class_value in sorted(source_areas_by_class)
    }

    critical_findings: list[str] = []
    warnings: list[str] = []

    if missing_expected_fields:
        critical_findings.append(
            "Expected DBF fields are missing: "
            f"{missing_expected_fields}."
        )

    if crs_epsg is not None and crs_epsg != EXPECTED_EPSG:
        critical_findings.append(
            f"Expected EPSG:{EXPECTED_EPSG}, observed "
            f"EPSG:{crs_epsg}."
        )

    if missing_class_values:
        critical_findings.append(
            "Expected depth classes are missing: "
            f"{missing_class_values}."
        )

    if unexpected_class_values:
        critical_findings.append(
            "Unexpected depth classes were observed: "
            f"{unexpected_class_values}."
        )

    if feature_count_processed != len(computed_areas):
        warnings.append(
            "Not every source feature produced a finite, non-empty "
            "Shapely geometry."
        )

    if invalid_geometry_count:
        warnings.append(
            f"{invalid_geometry_count} geometries are invalid."
        )

    if exact_record_duplicate_excess_records:
        warnings.append(
            f"{exact_record_duplicate_excess_records} excess records "
            "are exact geometry-plus-attribute duplicates."
        )

    if area_mismatch_count:
        warnings.append(
            f"{area_mismatch_count} records exceed the configured "
            "source-versus-computed area tolerance."
        )

    if not stable_id_candidates:
        warnings.append(
            "The source has no stable cuvette identifier. The "
            "canonicalization stage must create one deterministically."
        )

    if critical_findings:
        overall_status = "FAIL"
    elif warnings:
        overall_status = "WARN"
    else:
        overall_status = "PASS"

    report: dict[str, Any] = {
        "report_schema_version": "1.0",
        "overall_status": overall_status,
        "source": {
            "dataset_name": (
                "Cuvettes de rétention des eaux de ruissellement 2021"
            ),
            "shapefile_path": str(SHP_PATH),
            "encoding": encoding,
            "manifest": source_manifest,
        },
        "crs": {
            "expected_epsg": EXPECTED_EPSG,
            "observed_epsg": crs_epsg,
            "name": crs_name,
            "is_projected": crs_is_projected,
            "axis_units": crs_axis_units,
            "wkt": prj_wkt,
        },
        "schema": {
            "feature_count_declared": feature_count_processed,
            "shape_type_declared": shapefile.SHAPETYPE_LOOKUP.get(
                shapefile.POLYGON,
                "POLYGON",
            ),
            "bounds": [
                float(value)
                for value in (
                    267525.85874961904,
                    5029246.450000001,
                    306662.08375000115,
                    5062617.894686888,
                )
            ],
            "fields": property_schema,
            "field_names": field_names,
            "missing_expected_fields": missing_expected_fields,
            "unexpected_fields": unexpected_fields,
            "stable_id_candidates": stable_id_candidates,
            "source_has_stable_cuvette_id": bool(
                stable_id_candidates
            ),
        },
        "attributes": {
            "null_counts": json_counter(
                attribute_null_counts
            ),
            "blank_counts": json_counter(
                attribute_blank_counts
            ),
            "raw_class_counts": json_counter(
                raw_class_counts
            ),
            "normalized_class_counts": json_counter(
                class_counts
            ),
            "expected_class_values": list(
                EXPECTED_CLASS_VALUES
            ),
            "missing_class_values": missing_class_values,
            "unexpected_class_values": unexpected_class_values,
            "whitespace_normalized_class_count": (
                whitespace_normalized_class_count
            ),
            "borough_count": len(borough_counts),
            "borough_counts": json_counter(
                borough_counts
            ),
            "raw_borough_counts": json_counter(
                raw_borough_counts
            ),
            "whitespace_normalized_borough_count": (
                whitespace_normalized_borough_count
            ),
            "borough_class_counts": {
                borough: json_counter(class_counter)
                for borough, class_counter in sorted(
                    borough_class_counts.items()
                )
            },
        },
        "geometry": {
            "feature_count_processed": feature_count_processed,
            "geometry_type_counts": json_counter(
                geometry_type_counts
            ),
            "null_geometry_count": null_geometry_count,
            "empty_geometry_count": empty_geometry_count,
            "geometry_conversion_error_count": (
                geometry_conversion_error_count
            ),
            "polygon_count": polygon_count,
            "multipolygon_count": multipolygon_count,
            "other_geometry_count": other_geometry_count,
            "polygon_component_count": polygon_component_count,
            "interior_ring_count": interior_ring_count,
            "invalid_geometry_count": invalid_geometry_count,
            "invalid_reason_counts": json_counter(
                invalid_reason_counts
            ),
            "nonpositive_computed_area_count": (
                nonpositive_computed_area_count
            ),
            "nonfinite_computed_area_count": (
                nonfinite_computed_area_count
            ),
            "exact_geometry_duplicate_groups": (
                exact_geometry_duplicate_groups
            ),
            "exact_geometry_duplicate_excess_records": (
                exact_geometry_duplicate_excess_records
            ),
            "exact_record_duplicate_groups": (
                exact_record_duplicate_groups
            ),
            "exact_record_duplicate_excess_records": (
                exact_record_duplicate_excess_records
            ),
            "overlap_analysis": {
                "performed": False,
                "reason": (
                    "Exhaustive pairwise overlap and nesting analysis "
                    "is intentionally deferred to the canonicalization "
                    "stage, where a spatial index and class-aware "
                    "topology policy will be applied."
                ),
            },
        },
        "measurements": {
            "source_area_m2": summarize_numeric(
                source_areas
            ),
            "computed_area_m2": summarize_numeric(
                computed_areas
            ),
            "source_length_m": summarize_numeric(
                source_lengths
            ),
            "computed_length_m": summarize_numeric(
                computed_lengths
            ),
            "source_area_m2_by_class": (
                source_area_stats_by_class
            ),
            "computed_area_m2_by_class": (
                computed_area_stats_by_class
            ),
            "malformed_source_area_count": (
                malformed_source_area_count
            ),
            "malformed_source_length_count": (
                malformed_source_length_count
            ),
            "nonpositive_source_area_count": (
                nonpositive_source_area_count
            ),
            "area_mismatch_count": area_mismatch_count,
            "length_mismatch_count": length_mismatch_count,
            "area_threshold_counts": {
                "below_1_m2": area_below_1_m2_count,
                "below_5_m2": area_below_5_m2_count,
                "below_10_m2": area_below_10_m2_count,
                "above_10_000_m2": (
                    area_above_10_000_m2_count
                ),
            },
            "comparison_tolerances": {
                "area_absolute_m2": (
                    AREA_ABSOLUTE_TOLERANCE_M2
                ),
                "area_relative": AREA_RELATIVE_TOLERANCE,
                "length_absolute_m": (
                    LENGTH_ABSOLUTE_TOLERANCE_M
                ),
                "length_relative": (
                    LENGTH_RELATIVE_TOLERANCE
                ),
            },
        },
        "examples": {
            "first_records": first_records,
            "invalid_geometries": invalid_geometry_examples,
            "geometry_conversion_errors": (
                geometry_conversion_errors
            ),
            "largest_geometries": sorted_heap_payloads(
                largest_geometry_heap
            ),
            "largest_area_discrepancies": (
                sorted_heap_payloads(
                    largest_area_discrepancy_heap
                )
            ),
            "largest_length_discrepancies": (
                sorted_heap_payloads(
                    largest_length_discrepancy_heap
                )
            ),
        },
        "findings": {
            "critical": critical_findings,
            "warnings": warnings,
        },
    }

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("===== CUVETTES 2021 INSPECTION =====")
    print(f"status: {overall_status}")
    print(f"source: {SHP_PATH}")
    print(f"report: {REPORT_PATH}")
    print()
    print(f"features: {feature_count_processed:,}")
    print(f"EPSG: {crs_epsg}")
    print(f"geometry types: {dict(geometry_type_counts)}")
    print(f"invalid geometries: {invalid_geometry_count:,}")
    print(
        "geometry conversion errors: "
        f"{geometry_conversion_error_count:,}"
    )
    print(
        "exact duplicate records: "
        f"{exact_record_duplicate_excess_records:,}"
    )
    print(f"area mismatches: {area_mismatch_count:,}")
    print()
    print("depth classes:")

    for class_value in EXPECTED_CLASS_VALUES:
        print(
            f"  {class_value}: "
            f"{class_counts.get(class_value, 0):,}"
        )

    print()
    print(f"boroughs: {len(borough_counts)}")
    print(
        "computed total cuvette area: "
        f"{math.fsum(computed_areas):,.3f} m²"
    )
    print(
        "computed median polygon area: "
        f"{summarize_numeric(computed_areas)['median']:,.3f} m²"
    )

    if critical_findings:
        print()
        print("critical findings:")

        for finding in critical_findings:
            print(f"  - {finding}")

    if warnings:
        print()
        print("warnings:")

        for warning in warnings:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()