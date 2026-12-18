"""
Build the final training-ready Montréal 2021 runoff-retention cuvette features.

This stage consolidates the two validated 540-row tract tables:

1. exact depth-class exposure derived from the official source polygons; and
2. mapped-cuvette counts and size distributions reconstructed after restoring
   polygons split by administrative boundaries.

The final terminology follows the validated Stage 5 semantic contract:
``mapped_cuvette_*`` means a mapped topographic runoff-retention cuvette. It
does not mean an observed flood event, sewer catchment, or hydraulically
validated drainage basin.

Inputs
------
data/external/montreal_cuvettes_retention_eau_ruissellement/output/
    tract_cuvette_features_2021.parquet
    cuvette_tract_intersection_audit.json
    tract_physical_cuvette_features_2021.parquet
    physical_cuvette_reconstruction_audit.json
    source_polygon_semantics_audit.json

Outputs
-------
data/external/montreal_cuvettes_retention_eau_ruissellement/output/
    tract_cuvette_features_training_ready_2021.parquet
    cuvette_training_feature_dictionary.json
    cuvette_training_ready_audit.json

Contract
--------
- Preserve exactly 540 benchmark tracts and their existing row order.
- Join Stage 3 and Stage 4 one-to-one on ``zone_id``.
- Retain ``unit_id`` and ``tract_area_m2`` as join/context metadata.
- Rename every accepted reconstructed feature to ``mapped_cuvette_*``.
- Collapse exact duplicate measurements rather than retaining both Stage 3
  and Stage 4 aliases for the same area.
- Preserve official maximum-fill-depth class areas and fractions.
- Exclude raw administrative-fragment counts and overlap diagnostics from the
  training-ready table.
- Reject missing values, infinities, negative measures, inconsistent totals,
  duplicate identifiers, invalid fractions, or semantic-contract drift.
- Write all outputs atomically and only under the dataset ``output/`` folder.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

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


# =============================================================================
# Frozen stage contract
# =============================================================================


SCRIPT_VERSION = "1.0"
DATASET_YEAR = 2021
EXPECTED_TRACT_COUNT = 540

EXPECTED_PATCH_FEATURE_SHA256 = (
    "4229ff92adf6c6abbfc9bc4b1e3a96eeb8a81cef94414bbe6ebad3b2174e6ac7"
)
EXPECTED_MAPPED_FEATURE_SHA256 = (
    "c9790568966bb57a8ed4166b3e92fe10120a00a34ec66f7c10263d8830832138"
)
EXPECTED_SEMANTIC_SCRIPT_SHA256 = (
    "81cb381370084eb4495b8946954e2096067d1ae8f8190fd87dbf870ae93436be"
)

ABSOLUTE_TOLERANCE = 1e-6
RELATIVE_TOLERANCE = 1e-9
FRACTION_TOLERANCE = 1e-9

METADATA_COLUMNS: tuple[str, ...] = (
    "zone_id",
    "unit_id",
    "source_dataset_year",
    "tract_area_m2",
)

FINAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "mapped_cuvette_count",
    "mapped_cuvette_density_per_km2",
    "mapped_cuvette_area_m2",
    "mapped_cuvette_area_fraction",
    "mapped_cuvette_count_max_depth_0_50_mm",
    "mapped_cuvette_count_max_depth_50_100_mm",
    "mapped_cuvette_count_max_depth_100_300_mm",
    "mapped_cuvette_count_max_depth_gt_300_mm",
    "mapped_cuvette_area_max_depth_0_50_mm_m2",
    "mapped_cuvette_area_fraction_max_depth_0_50_mm",
    "mapped_cuvette_area_max_depth_50_100_mm_m2",
    "mapped_cuvette_area_fraction_max_depth_50_100_mm",
    "mapped_cuvette_area_max_depth_100_300_mm_m2",
    "mapped_cuvette_area_fraction_max_depth_100_300_mm",
    "mapped_cuvette_area_max_depth_gt_300_mm_m2",
    "mapped_cuvette_area_fraction_max_depth_gt_300_mm",
    "mapped_cuvette_deep_count",
    "mapped_cuvette_deep_area_m2",
    "mapped_cuvette_deep_area_fraction",
    "mapped_cuvette_largest_intersection_area_m2",
    "mapped_cuvette_largest_intersecting_total_area_m2",
    "mapped_cuvette_mean_intersection_area_m2",
    "mapped_cuvette_median_intersection_area_m2",
    "mapped_cuvette_p90_intersection_area_m2",
    "mapped_cuvette_contained_count",
    "mapped_cuvette_cross_tract_count",
    "mapped_cuvette_max_depth_class_order",
)

COUNT_COLUMNS: tuple[str, ...] = (
    "mapped_cuvette_count",
    "mapped_cuvette_count_max_depth_0_50_mm",
    "mapped_cuvette_count_max_depth_50_100_mm",
    "mapped_cuvette_count_max_depth_100_300_mm",
    "mapped_cuvette_count_max_depth_gt_300_mm",
    "mapped_cuvette_deep_count",
    "mapped_cuvette_contained_count",
    "mapped_cuvette_cross_tract_count",
)

FRACTION_COLUMNS: tuple[str, ...] = (
    "mapped_cuvette_area_fraction",
    "mapped_cuvette_area_fraction_max_depth_0_50_mm",
    "mapped_cuvette_area_fraction_max_depth_50_100_mm",
    "mapped_cuvette_area_fraction_max_depth_100_300_mm",
    "mapped_cuvette_area_fraction_max_depth_gt_300_mm",
    "mapped_cuvette_deep_area_fraction",
)

NONNEGATIVE_FLOAT_COLUMNS: tuple[str, ...] = (
    "tract_area_m2",
    "mapped_cuvette_density_per_km2",
    "mapped_cuvette_area_m2",
    "mapped_cuvette_area_fraction",
    "mapped_cuvette_area_max_depth_0_50_mm_m2",
    "mapped_cuvette_area_fraction_max_depth_0_50_mm",
    "mapped_cuvette_area_max_depth_50_100_mm_m2",
    "mapped_cuvette_area_fraction_max_depth_50_100_mm",
    "mapped_cuvette_area_max_depth_100_300_mm_m2",
    "mapped_cuvette_area_fraction_max_depth_100_300_mm",
    "mapped_cuvette_area_max_depth_gt_300_mm_m2",
    "mapped_cuvette_area_fraction_max_depth_gt_300_mm",
    "mapped_cuvette_deep_area_m2",
    "mapped_cuvette_deep_area_fraction",
    "mapped_cuvette_largest_intersection_area_m2",
    "mapped_cuvette_largest_intersecting_total_area_m2",
    "mapped_cuvette_mean_intersection_area_m2",
    "mapped_cuvette_median_intersection_area_m2",
    "mapped_cuvette_p90_intersection_area_m2",
)

PATCH_REQUIRED_COLUMNS: tuple[str, ...] = (
    "zone_id",
    "unit_id",
    "source_dataset_year",
    "tract_area_m2",
    "cuvette_footprint_area_m2",
    "cuvette_footprint_area_fraction",
    "patch_area_0_50_mm_m2",
    "patch_area_fraction_0_50_mm",
    "patch_area_50_100_mm_m2",
    "patch_area_fraction_50_100_mm",
    "patch_area_100_300_mm_m2",
    "patch_area_fraction_100_300_mm",
    "patch_area_gt_300_mm_m2",
    "patch_area_fraction_gt_300_mm",
    "deep_patch_area_m2",
    "deep_patch_area_fraction",
    "max_depth_class_order",
)

MAPPED_REQUIRED_COLUMNS: tuple[str, ...] = (
    "zone_id",
    "unit_id",
    "source_dataset_year",
    "tract_area_m2",
    "physical_cuvette_count",
    "physical_cuvette_density_per_km2",
    "physical_cuvette_area_m2",
    "physical_cuvette_area_fraction",
    "largest_physical_cuvette_intersection_area_m2",
    "largest_intersecting_physical_cuvette_total_area_m2",
    "mean_physical_cuvette_intersection_area_m2",
    "median_physical_cuvette_intersection_area_m2",
    "p90_physical_cuvette_intersection_area_m2",
    "deep_physical_cuvette_count",
    "deep_physical_cuvette_area_m2",
    "deep_physical_cuvette_area_fraction",
    "contained_physical_cuvette_count",
    "cross_tract_physical_cuvette_count",
    "physical_cuvette_count_max_0_50_mm",
    "physical_cuvette_count_max_50_100_mm",
    "physical_cuvette_count_max_100_300_mm",
    "physical_cuvette_count_max_gt_300_mm",
    "max_depth_class_order",
)


# =============================================================================
# Paths
# =============================================================================


SCRIPT_PATH = Path(__file__).resolve()
DATASET_ROOT = SCRIPT_PATH.parent
OUTPUT_DIR = DATASET_ROOT / "output"

PATCH_FEATURE_PATH = OUTPUT_DIR / "tract_cuvette_features_2021.parquet"
PATCH_AUDIT_PATH = OUTPUT_DIR / "cuvette_tract_intersection_audit.json"

MAPPED_FEATURE_PATH = OUTPUT_DIR / "tract_physical_cuvette_features_2021.parquet"
RECONSTRUCTION_AUDIT_PATH = (
    OUTPUT_DIR / "physical_cuvette_reconstruction_audit.json"
)
SEMANTIC_AUDIT_PATH = OUTPUT_DIR / "source_polygon_semantics_audit.json"

FINAL_FEATURE_PATH = (
    OUTPUT_DIR / "tract_cuvette_features_training_ready_2021.parquet"
)
FEATURE_DICTIONARY_PATH = (
    OUTPUT_DIR / "cuvette_training_feature_dictionary.json"
)
FINAL_AUDIT_PATH = OUTPUT_DIR / "cuvette_training_ready_audit.json"

TEMP_FINAL_FEATURE_PATH = (
    OUTPUT_DIR / ".tract_cuvette_features_training_ready_2021.parquet.tmp"
)
TEMP_FEATURE_DICTIONARY_PATH = (
    OUTPUT_DIR / ".cuvette_training_feature_dictionary.json.tmp"
)
TEMP_FINAL_AUDIT_PATH = (
    OUTPUT_DIR / ".cuvette_training_ready_audit.json.tmp"
)

TEMP_OUTPUTS = (
    TEMP_FINAL_FEATURE_PATH,
    TEMP_FEATURE_DICTIONARY_PATH,
    TEMP_FINAL_AUDIT_PATH,
)


# =============================================================================
# Final schema
# =============================================================================


FINAL_SCHEMA = pa.schema(
    [
        pa.field("zone_id", pa.string(), nullable=False),
        pa.field("unit_id", pa.string(), nullable=False),
        pa.field("source_dataset_year", pa.int16(), nullable=False),
        pa.field("tract_area_m2", pa.float64(), nullable=False),
        pa.field("mapped_cuvette_count", pa.int64(), nullable=False),
        pa.field(
            "mapped_cuvette_density_per_km2",
            pa.float64(),
            nullable=False,
        ),
        pa.field("mapped_cuvette_area_m2", pa.float64(), nullable=False),
        pa.field(
            "mapped_cuvette_area_fraction",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_count_max_depth_0_50_mm",
            pa.int64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_count_max_depth_50_100_mm",
            pa.int64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_count_max_depth_100_300_mm",
            pa.int64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_count_max_depth_gt_300_mm",
            pa.int64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_area_max_depth_0_50_mm_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_area_fraction_max_depth_0_50_mm",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_area_max_depth_50_100_mm_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_area_fraction_max_depth_50_100_mm",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_area_max_depth_100_300_mm_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_area_fraction_max_depth_100_300_mm",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_area_max_depth_gt_300_mm_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_area_fraction_max_depth_gt_300_mm",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_deep_count",
            pa.int64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_deep_area_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_deep_area_fraction",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_largest_intersection_area_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_largest_intersecting_total_area_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_mean_intersection_area_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_median_intersection_area_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_p90_intersection_area_m2",
            pa.float64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_contained_count",
            pa.int64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_cross_tract_count",
            pa.int64(),
            nullable=False,
        ),
        pa.field(
            "mapped_cuvette_max_depth_class_order",
            pa.int8(),
            nullable=False,
        ),
    ],
    metadata={
        b"dataset": b"Montreal 2021 runoff-retention mapped cuvette tract features",
        b"primary_identifier": b"zone_id",
        b"row_count_contract": b"540",
        b"source_year": b"2021",
        b"static_or_temporal": b"static",
        b"semantic_prefix": b"mapped_cuvette_",
    },
)


# =============================================================================
# Utilities
# =============================================================================


class FinalizationError(RuntimeError):
    """Raised when the final training-ready contract cannot be satisfied."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    value = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise FinalizationError(
            f"Expected a JSON object in {path}, observed {type(value).__name__}."
        )

    return value


def require_equal(label: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        raise FinalizationError(
            f"{label} mismatch: expected {expected!r}, observed {observed!r}."
        )


def require_true(label: str, condition: bool) -> None:
    if not condition:
        raise FinalizationError(f"Required validation failed: {label}.")


def require_columns(
    label: str,
    table: pa.Table,
    required_columns: Iterable[str],
) -> None:
    missing = sorted(set(required_columns) - set(table.column_names))

    if missing:
        raise FinalizationError(
            f"{label} is missing required columns: {missing}. "
            f"Available columns: {table.column_names}"
        )


def as_python_rows(table: pa.Table) -> list[dict[str, Any]]:
    return [dict(row) for row in table.to_pylist()]


def finite_number(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise FinalizationError(
            f"{label} is not numeric: {value!r}."
        ) from exc

    if not math.isfinite(result):
        raise FinalizationError(
            f"{label} is not finite: {value!r}."
        )

    return result


def integer_value(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise FinalizationError(f"{label} must be an integer, not boolean.")

    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise FinalizationError(
            f"{label} is not an integer: {value!r}."
        ) from exc

    if float(result) != float(value):
        raise FinalizationError(
            f"{label} is not an exact integer: {value!r}."
        )

    return result


def close_enough(left: float, right: float) -> bool:
    tolerance = max(
        ABSOLUTE_TOLERANCE,
        RELATIVE_TOLERANCE * max(abs(left), abs(right), 1.0),
    )
    return abs(left - right) <= tolerance


def require_close(label: str, left: float, right: float) -> None:
    if not close_enough(left, right):
        raise FinalizationError(
            f"{label} mismatch: left={left!r}, right={right!r}, "
            f"absolute_delta={abs(left - right)!r}."
        )


def quantile_from_sorted(
    values: Sequence[float],
    probability: float,
) -> float | None:
    if not values:
        return None

    if len(values) == 1:
        return float(values[0])

    position = probability * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return float(values[lower])

    weight = position - lower
    return float(
        values[lower] + weight * (values[upper] - values[lower])
    )


def summarize_numeric(values: Sequence[float]) -> dict[str, float | int | None]:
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

    ordered = sorted(float(value) for value in values)

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p01": quantile_from_sorted(ordered, 0.01),
        "p10": quantile_from_sorted(ordered, 0.10),
        "median": quantile_from_sorted(ordered, 0.50),
        "p90": quantile_from_sorted(ordered, 0.90),
        "p99": quantile_from_sorted(ordered, 0.99),
        "max": ordered[-1],
        "mean": math.fsum(ordered) / len(ordered),
        "sum": math.fsum(ordered),
    }


def atomic_write_json(
    temporary_path: Path,
    final_path: Path,
    payload: Mapping[str, Any],
) -> None:
    temporary_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, final_path)


def cleanup_temporary_outputs() -> None:
    for path in TEMP_OUTPUTS:
        if path.exists():
            path.unlink()


# =============================================================================
# Feature dictionary
# =============================================================================


def feature_entry(
    name: str,
    *,
    arrow_type: str,
    role: str,
    unit: str | None,
    source_stage: str,
    source_columns: Sequence[str],
    definition: str,
    default_model_input: bool,
    derived: bool = False,
) -> dict[str, Any]:
    return {
        "name": name,
        "arrow_type": arrow_type,
        "role": role,
        "unit": unit,
        "static_or_temporal": "static",
        "source_stage": source_stage,
        "source_columns": list(source_columns),
        "definition": definition,
        "default_model_input": default_model_input,
        "derived": derived,
    }


def build_feature_dictionary() -> dict[str, Any]:
    features = [
        feature_entry(
            "zone_id",
            arrow_type="string",
            role="primary_identifier",
            unit=None,
            source_stage="Stages 3 and 4",
            source_columns=["zone_id"],
            definition=(
                "Canonical 2021 census-tract identifier normalized to two "
                "decimal places."
            ),
            default_model_input=False,
        ),
        feature_entry(
            "unit_id",
            arrow_type="string",
            role="join_identifier",
            unit=None,
            source_stage="Stages 3 and 4",
            source_columns=["unit_id"],
            definition=(
                "Spatial-frame census-tract identifier matched one-to-one "
                "with zone_id."
            ),
            default_model_input=False,
        ),
        feature_entry(
            "source_dataset_year",
            arrow_type="int16",
            role="provenance",
            unit="year",
            source_stage="Stages 3 and 4",
            source_columns=["source_dataset_year"],
            definition="Reference year of the static cuvette source.",
            default_model_input=False,
        ),
        feature_entry(
            "tract_area_m2",
            arrow_type="float64",
            role="denominator_context",
            unit="m²",
            source_stage="Stages 3 and 4",
            source_columns=["tract_area_m2"],
            definition=(
                "Planar census-tract geometry area in EPSG:2950 used to "
                "compute density and area-fraction features."
            ),
            default_model_input=False,
        ),
        feature_entry(
            "mapped_cuvette_count",
            arrow_type="int64",
            role="count_feature",
            unit="mapped cuvettes",
            source_stage="Stage 4",
            source_columns=["physical_cuvette_count"],
            definition=(
                "Number of mapped topographic cuvettes with positive-area "
                "intersection with the tract. A cross-tract cuvette is counted "
                "once in each tract it intersects."
            ),
            default_model_input=True,
        ),
        feature_entry(
            "mapped_cuvette_density_per_km2",
            arrow_type="float64",
            role="density_feature",
            unit="mapped cuvettes/km²",
            source_stage="Stage 4",
            source_columns=["physical_cuvette_density_per_km2"],
            definition=(
                "mapped_cuvette_count divided by tract geometry area in km²."
            ),
            default_model_input=True,
            derived=True,
        ),
        feature_entry(
            "mapped_cuvette_area_m2",
            arrow_type="float64",
            role="exposure_feature",
            unit="m²",
            source_stage="Stages 3 and 4",
            source_columns=[
                "physical_cuvette_area_m2",
                "cuvette_footprint_area_m2",
            ],
            definition=(
                "Unioned mapped-cuvette footprint area inside the tract. "
                "Stage 3 and Stage 4 representations are required to agree; "
                "only one final column is retained."
            ),
            default_model_input=True,
        ),
        feature_entry(
            "mapped_cuvette_area_fraction",
            arrow_type="float64",
            role="exposure_feature",
            unit="fraction",
            source_stage="Stages 3 and 4",
            source_columns=[
                "physical_cuvette_area_fraction",
                "cuvette_footprint_area_fraction",
            ],
            definition=(
                "Fraction of tract geometry area covered by mapped cuvettes."
            ),
            default_model_input=True,
            derived=True,
        ),
    ]

    class_specs = (
        (
            "0_50_mm",
            "0 to 50 mm",
            "physical_cuvette_count_max_0_50_mm",
            "patch_area_0_50_mm_m2",
            "patch_area_fraction_0_50_mm",
        ),
        (
            "50_100_mm",
            "50 to 100 mm",
            "physical_cuvette_count_max_50_100_mm",
            "patch_area_50_100_mm_m2",
            "patch_area_fraction_50_100_mm",
        ),
        (
            "100_300_mm",
            "100 to 300 mm",
            "physical_cuvette_count_max_100_300_mm",
            "patch_area_100_300_mm_m2",
            "patch_area_fraction_100_300_mm",
        ),
        (
            "gt_300_mm",
            "greater than 300 mm",
            "physical_cuvette_count_max_gt_300_mm",
            "patch_area_gt_300_mm_m2",
            "patch_area_fraction_gt_300_mm",
        ),
    )

    for suffix, readable, count_source, area_source, fraction_source in class_specs:
        features.extend(
            [
                feature_entry(
                    f"mapped_cuvette_count_max_depth_{suffix}",
                    arrow_type="int64",
                    role="count_feature",
                    unit="mapped cuvettes",
                    source_stage="Stage 4",
                    source_columns=[count_source],
                    definition=(
                        "Number of mapped cuvettes intersecting the tract "
                        f"whose maximum fill-height class is {readable}."
                    ),
                    default_model_input=True,
                ),
                feature_entry(
                    f"mapped_cuvette_area_max_depth_{suffix}_m2",
                    arrow_type="float64",
                    role="exposure_feature",
                    unit="m²",
                    source_stage="Stage 3",
                    source_columns=[area_source],
                    definition=(
                        "Mapped-cuvette footprint area inside the tract for "
                        f"the {readable} maximum fill-height class."
                    ),
                    default_model_input=True,
                ),
                feature_entry(
                    f"mapped_cuvette_area_fraction_max_depth_{suffix}",
                    arrow_type="float64",
                    role="exposure_feature",
                    unit="fraction",
                    source_stage="Stage 3",
                    source_columns=[fraction_source],
                    definition=(
                        "Fraction of tract geometry area covered by mapped "
                        f"cuvettes in the {readable} maximum fill-height class."
                    ),
                    default_model_input=True,
                    derived=True,
                ),
            ]
        )

    features.extend(
        [
            feature_entry(
                "mapped_cuvette_deep_count",
                arrow_type="int64",
                role="count_feature",
                unit="mapped cuvettes",
                source_stage="Stage 4",
                source_columns=["deep_physical_cuvette_count"],
                definition=(
                    "Number of intersecting mapped cuvettes with maximum "
                    "fill-height class of at least 100 mm."
                ),
                default_model_input=True,
                derived=True,
            ),
            feature_entry(
                "mapped_cuvette_deep_area_m2",
                arrow_type="float64",
                role="exposure_feature",
                unit="m²",
                source_stage="Stages 3 and 4",
                source_columns=[
                    "deep_physical_cuvette_area_m2",
                    "deep_patch_area_m2",
                ],
                definition=(
                    "Mapped-cuvette area inside the tract belonging to the "
                    "100–300 mm or >300 mm maximum fill-height classes."
                ),
                default_model_input=True,
                derived=True,
            ),
            feature_entry(
                "mapped_cuvette_deep_area_fraction",
                arrow_type="float64",
                role="exposure_feature",
                unit="fraction",
                source_stage="Stages 3 and 4",
                source_columns=[
                    "deep_physical_cuvette_area_fraction",
                    "deep_patch_area_fraction",
                ],
                definition=(
                    "Fraction of tract geometry area covered by mapped "
                    "cuvettes whose maximum fill-height class is at least "
                    "100 mm."
                ),
                default_model_input=True,
                derived=True,
            ),
            feature_entry(
                "mapped_cuvette_largest_intersection_area_m2",
                arrow_type="float64",
                role="size_distribution_feature",
                unit="m²",
                source_stage="Stage 4",
                source_columns=[
                    "largest_physical_cuvette_intersection_area_m2"
                ],
                definition=(
                    "Largest area contributed inside the tract by one mapped "
                    "cuvette."
                ),
                default_model_input=True,
            ),
            feature_entry(
                "mapped_cuvette_largest_intersecting_total_area_m2",
                arrow_type="float64",
                role="size_distribution_feature",
                unit="m²",
                source_stage="Stage 4",
                source_columns=[
                    "largest_intersecting_physical_cuvette_total_area_m2"
                ],
                definition=(
                    "Total full-footprint area of the largest mapped cuvette "
                    "that intersects the tract, including any portion outside "
                    "the tract."
                ),
                default_model_input=True,
            ),
            feature_entry(
                "mapped_cuvette_mean_intersection_area_m2",
                arrow_type="float64",
                role="size_distribution_feature",
                unit="m²",
                source_stage="Stage 4",
                source_columns=[
                    "mean_physical_cuvette_intersection_area_m2"
                ],
                definition=(
                    "Mean positive mapped-cuvette intersection area within "
                    "the tract."
                ),
                default_model_input=True,
            ),
            feature_entry(
                "mapped_cuvette_median_intersection_area_m2",
                arrow_type="float64",
                role="size_distribution_feature",
                unit="m²",
                source_stage="Stage 4",
                source_columns=[
                    "median_physical_cuvette_intersection_area_m2"
                ],
                definition=(
                    "Median positive mapped-cuvette intersection area within "
                    "the tract."
                ),
                default_model_input=True,
            ),
            feature_entry(
                "mapped_cuvette_p90_intersection_area_m2",
                arrow_type="float64",
                role="size_distribution_feature",
                unit="m²",
                source_stage="Stage 4",
                source_columns=[
                    "p90_physical_cuvette_intersection_area_m2"
                ],
                definition=(
                    "90th percentile of positive mapped-cuvette intersection "
                    "areas within the tract."
                ),
                default_model_input=True,
            ),
            feature_entry(
                "mapped_cuvette_contained_count",
                arrow_type="int64",
                role="topology_feature",
                unit="mapped cuvettes",
                source_stage="Stage 4",
                source_columns=["contained_physical_cuvette_count"],
                definition=(
                    "Number of mapped cuvettes for which this tract contains "
                    "essentially the entire mapped footprint within the "
                    "Stage 4 fraction tolerance. This category may overlap "
                    "with mapped_cuvette_cross_tract_count when another tract "
                    "receives only a negligible sliver."
                ),
                default_model_input=True,
            ),
            feature_entry(
                "mapped_cuvette_cross_tract_count",
                arrow_type="int64",
                role="topology_feature",
                unit="mapped cuvettes",
                source_stage="Stage 4",
                source_columns=["cross_tract_physical_cuvette_count"],
                definition=(
                    "Number of mapped cuvettes intersecting this tract and at "
                    "least one other benchmark tract."
                ),
                default_model_input=True,
            ),
            feature_entry(
                "mapped_cuvette_max_depth_class_order",
                arrow_type="int8",
                role="ordinal_feature",
                unit="ordinal class",
                source_stage="Stages 3 and 4",
                source_columns=["max_depth_class_order"],
                definition=(
                    "Highest maximum fill-height class intersecting the tract: "
                    "1=0–50 mm, 2=50–100 mm, 3=100–300 mm, 4=>300 mm."
                ),
                default_model_input=True,
            ),
        ]
    )

    by_name = {entry["name"]: entry for entry in features}
    expected_feature_names = (
        *METADATA_COLUMNS,
        *FINAL_FEATURE_COLUMNS,
    )
    require_equal(
        "feature dictionary name set",
        frozenset(by_name),
        frozenset(expected_feature_names),
    )

    # Emit dictionary entries in the same canonical order as the output table.
    features = [
        by_name[name]
        for name in expected_feature_names
    ]

    return {
        "report_schema_version": "1.0",
        "dataset": {
            "name": (
                "Training-ready Montréal 2021 mapped runoff-retention "
                "cuvette features"
            ),
            "year": DATASET_YEAR,
            "temporal_scope": "static",
            "row_unit": "2021 census tract",
        },
        "primary_identifier": "zone_id",
        "join_cardinality": "one_to_one",
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": list(FINAL_FEATURE_COLUMNS),
        "default_training_feature_columns": [
            entry["name"]
            for entry in features
            if entry["default_model_input"]
        ],
        "excluded_source_columns": {
            "has_cuvette_patch": (
                "Constant across the 540 benchmark tracts and therefore not "
                "informative for training."
            ),
            "has_physical_cuvette": (
                "Constant across the 540 benchmark tracts and replaced by "
                "the validated mapped-cuvette semantics."
            ),
            "cuvette_patch_count": (
                "Counts source polygon fragments and can overcount cuvettes "
                "split by administrative boundaries."
            ),
            "patch_count_*": (
                "Administrative-fragment counts are replaced by reconstructed "
                "mapped-cuvette counts by maximum depth class."
            ),
            "cuvette_patch_area_m2": (
                "Summed source-patch area duplicates the unioned footprint "
                "within floating-point precision."
            ),
            "cuvette_patch_area_fraction": (
                "Duplicate representation of the accepted unioned footprint "
                "fraction."
            ),
            "cuvette_overlap_*": (
                "Quality-control diagnostics, not model features; observed "
                "overlap is only floating-point noise."
            ),
            "largest_patch_intersection_area_m2": (
                "Replaced by mapped-cuvette size statistics."
            ),
            "mean_patch_intersection_area_m2": (
                "Replaced by mapped-cuvette size statistics."
            ),
            "median_patch_intersection_area_m2": (
                "Replaced by mapped-cuvette size statistics."
            ),
            "p90_patch_intersection_area_m2": (
                "Replaced by mapped-cuvette size statistics."
            ),
            "physical_cuvette_*": (
                "Renamed to mapped_cuvette_* according to the validated "
                "Stage 5 semantic contract."
            ),
        },
        "features": features,
    }


# =============================================================================
# Consolidation and validation
# =============================================================================


def validate_input_audits(
    patch_audit: Mapping[str, Any],
    reconstruction_audit: Mapping[str, Any],
    semantic_audit: Mapping[str, Any],
) -> None:
    require_equal("Stage 3 audit status", patch_audit.get("status"), "PASS")
    require_equal(
        "Stage 4 audit status",
        reconstruction_audit.get("status"),
        "PASS",
    )
    require_equal(
        "Stage 5 semantic audit status",
        semantic_audit.get("status"),
        "PASS",
    )

    require_equal(
        "Stage 3 tract-feature row count",
        patch_audit.get("outputs", {})
        .get("tract_features", {})
        .get("row_count"),
        EXPECTED_TRACT_COUNT,
    )
    require_equal(
        "Stage 4 tract-feature row count",
        reconstruction_audit.get("outputs", {})
        .get("tract_physical_features", {})
        .get("row_count"),
        EXPECTED_TRACT_COUNT,
    )

    semantic_contract = semantic_audit.get("next_stage_contract", {})
    require_true(
        "semantic question resolved",
        bool(semantic_contract.get("semantic_question_resolved")),
    )
    require_true(
        "Stage 4 outputs accepted",
        bool(semantic_contract.get("stage4_outputs_accepted")),
    )
    require_true(
        "Stage 4 count features accepted for training",
        bool(
            semantic_contract.get(
                "stage4_count_features_accepted_for_training"
            )
        ),
    )
    require_equal(
        "final semantic prefix",
        semantic_contract.get("final_feature_prefix"),
        "mapped_cuvette_",
    )
    require_equal(
        "Stage 5 processor hash",
        semantic_audit.get("processor", {}).get("sha256"),
        EXPECTED_SEMANTIC_SCRIPT_SHA256,
    )


def build_final_rows(
    patch_rows: Sequence[Mapping[str, Any]],
    mapped_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    require_equal(
        "Stage 3 tract row count",
        len(patch_rows),
        EXPECTED_TRACT_COUNT,
    )
    require_equal(
        "Stage 4 tract row count",
        len(mapped_rows),
        EXPECTED_TRACT_COUNT,
    )

    patch_zone_ids = [str(row["zone_id"]) for row in patch_rows]
    mapped_zone_ids = [str(row["zone_id"]) for row in mapped_rows]

    require_equal(
        "Stage 3 unique zone_id count",
        len(set(patch_zone_ids)),
        EXPECTED_TRACT_COUNT,
    )
    require_equal(
        "Stage 4 unique zone_id count",
        len(set(mapped_zone_ids)),
        EXPECTED_TRACT_COUNT,
    )
    require_equal(
        "Stage 3 and Stage 4 zone_id order",
        mapped_zone_ids,
        patch_zone_ids,
    )

    mapped_by_zone = {
        str(row["zone_id"]): row
        for row in mapped_rows
    }

    final_rows: list[dict[str, Any]] = []

    maximum_area_alias_delta = 0.0
    maximum_fraction_alias_delta = 0.0
    maximum_deep_area_alias_delta = 0.0
    maximum_deep_fraction_alias_delta = 0.0
    maximum_density_delta = 0.0
    maximum_class_area_sum_delta = 0.0
    maximum_class_fraction_sum_delta = 0.0

    for row_index, patch in enumerate(patch_rows):
        zone_id = str(patch["zone_id"])
        mapped = mapped_by_zone[zone_id]
        row_label = f"row {row_index}, zone_id={zone_id}"

        require_equal(
            f"{row_label} unit_id",
            str(mapped["unit_id"]),
            str(patch["unit_id"]),
        )
        require_equal(
            f"{row_label} source year",
            int(mapped["source_dataset_year"]),
            int(patch["source_dataset_year"]),
        )
        require_equal(
            f"{row_label} source year contract",
            int(patch["source_dataset_year"]),
            DATASET_YEAR,
        )

        tract_area = finite_number(
            patch["tract_area_m2"],
            f"{row_label} Stage 3 tract_area_m2",
        )
        mapped_tract_area = finite_number(
            mapped["tract_area_m2"],
            f"{row_label} Stage 4 tract_area_m2",
        )
        require_close(
            f"{row_label} tract area agreement",
            tract_area,
            mapped_tract_area,
        )
        require_true(f"{row_label} positive tract area", tract_area > 0.0)

        mapped_area = finite_number(
            mapped["physical_cuvette_area_m2"],
            f"{row_label} physical_cuvette_area_m2",
        )
        patch_footprint_area = finite_number(
            patch["cuvette_footprint_area_m2"],
            f"{row_label} cuvette_footprint_area_m2",
        )
        require_close(
            f"{row_label} Stage 3/4 mapped area",
            mapped_area,
            patch_footprint_area,
        )
        maximum_area_alias_delta = max(
            maximum_area_alias_delta,
            abs(mapped_area - patch_footprint_area),
        )

        mapped_fraction = finite_number(
            mapped["physical_cuvette_area_fraction"],
            f"{row_label} physical_cuvette_area_fraction",
        )
        patch_footprint_fraction = finite_number(
            patch["cuvette_footprint_area_fraction"],
            f"{row_label} cuvette_footprint_area_fraction",
        )
        require_close(
            f"{row_label} Stage 3/4 mapped fraction",
            mapped_fraction,
            patch_footprint_fraction,
        )
        maximum_fraction_alias_delta = max(
            maximum_fraction_alias_delta,
            abs(mapped_fraction - patch_footprint_fraction),
        )

        class_areas = {
            "0_50_mm": finite_number(
                patch["patch_area_0_50_mm_m2"],
                f"{row_label} patch_area_0_50_mm_m2",
            ),
            "50_100_mm": finite_number(
                patch["patch_area_50_100_mm_m2"],
                f"{row_label} patch_area_50_100_mm_m2",
            ),
            "100_300_mm": finite_number(
                patch["patch_area_100_300_mm_m2"],
                f"{row_label} patch_area_100_300_mm_m2",
            ),
            "gt_300_mm": finite_number(
                patch["patch_area_gt_300_mm_m2"],
                f"{row_label} patch_area_gt_300_mm_m2",
            ),
        }
        class_fractions = {
            "0_50_mm": finite_number(
                patch["patch_area_fraction_0_50_mm"],
                f"{row_label} patch_area_fraction_0_50_mm",
            ),
            "50_100_mm": finite_number(
                patch["patch_area_fraction_50_100_mm"],
                f"{row_label} patch_area_fraction_50_100_mm",
            ),
            "100_300_mm": finite_number(
                patch["patch_area_fraction_100_300_mm"],
                f"{row_label} patch_area_fraction_100_300_mm",
            ),
            "gt_300_mm": finite_number(
                patch["patch_area_fraction_gt_300_mm"],
                f"{row_label} patch_area_fraction_gt_300_mm",
            ),
        }

        class_area_sum = math.fsum(class_areas.values())
        class_fraction_sum = math.fsum(class_fractions.values())
        require_close(
            f"{row_label} class-area sum",
            class_area_sum,
            mapped_area,
        )
        require_close(
            f"{row_label} class-fraction sum",
            class_fraction_sum,
            mapped_fraction,
        )
        maximum_class_area_sum_delta = max(
            maximum_class_area_sum_delta,
            abs(class_area_sum - mapped_area),
        )
        maximum_class_fraction_sum_delta = max(
            maximum_class_fraction_sum_delta,
            abs(class_fraction_sum - mapped_fraction),
        )

        deep_area = finite_number(
            mapped["deep_physical_cuvette_area_m2"],
            f"{row_label} deep_physical_cuvette_area_m2",
        )
        patch_deep_area = finite_number(
            patch["deep_patch_area_m2"],
            f"{row_label} deep_patch_area_m2",
        )
        expected_deep_area = (
            class_areas["100_300_mm"] + class_areas["gt_300_mm"]
        )
        require_close(
            f"{row_label} Stage 3/4 deep area",
            deep_area,
            patch_deep_area,
        )
        require_close(
            f"{row_label} deep area from classes",
            deep_area,
            expected_deep_area,
        )
        maximum_deep_area_alias_delta = max(
            maximum_deep_area_alias_delta,
            abs(deep_area - patch_deep_area),
        )

        deep_fraction = finite_number(
            mapped["deep_physical_cuvette_area_fraction"],
            f"{row_label} deep_physical_cuvette_area_fraction",
        )
        patch_deep_fraction = finite_number(
            patch["deep_patch_area_fraction"],
            f"{row_label} deep_patch_area_fraction",
        )
        expected_deep_fraction = (
            class_fractions["100_300_mm"]
            + class_fractions["gt_300_mm"]
        )
        require_close(
            f"{row_label} Stage 3/4 deep fraction",
            deep_fraction,
            patch_deep_fraction,
        )
        require_close(
            f"{row_label} deep fraction from classes",
            deep_fraction,
            expected_deep_fraction,
        )
        maximum_deep_fraction_alias_delta = max(
            maximum_deep_fraction_alias_delta,
            abs(deep_fraction - patch_deep_fraction),
        )

        total_count = integer_value(
            mapped["physical_cuvette_count"],
            f"{row_label} physical_cuvette_count",
        )
        class_counts = {
            "0_50_mm": integer_value(
                mapped["physical_cuvette_count_max_0_50_mm"],
                f"{row_label} physical_cuvette_count_max_0_50_mm",
            ),
            "50_100_mm": integer_value(
                mapped["physical_cuvette_count_max_50_100_mm"],
                f"{row_label} physical_cuvette_count_max_50_100_mm",
            ),
            "100_300_mm": integer_value(
                mapped["physical_cuvette_count_max_100_300_mm"],
                f"{row_label} physical_cuvette_count_max_100_300_mm",
            ),
            "gt_300_mm": integer_value(
                mapped["physical_cuvette_count_max_gt_300_mm"],
                f"{row_label} physical_cuvette_count_max_gt_300_mm",
            ),
        }

        require_equal(
            f"{row_label} mapped class-count sum",
            sum(class_counts.values()),
            total_count,
        )

        deep_count = integer_value(
            mapped["deep_physical_cuvette_count"],
            f"{row_label} deep_physical_cuvette_count",
        )
        require_equal(
            f"{row_label} deep count from classes",
            deep_count,
            class_counts["100_300_mm"] + class_counts["gt_300_mm"],
        )

        contained_count = integer_value(
            mapped["contained_physical_cuvette_count"],
            f"{row_label} contained_physical_cuvette_count",
        )
        cross_tract_count = integer_value(
            mapped["cross_tract_physical_cuvette_count"],
            f"{row_label} cross_tract_physical_cuvette_count",
        )
        require_true(
            f"{row_label} contained count does not exceed total",
            contained_count <= total_count,
        )
        require_true(
            f"{row_label} cross-tract count does not exceed total",
            cross_tract_count <= total_count,
        )

        density = finite_number(
            mapped["physical_cuvette_density_per_km2"],
            f"{row_label} physical_cuvette_density_per_km2",
        )
        expected_density = total_count / (tract_area / 1_000_000.0)
        require_close(
            f"{row_label} density",
            density,
            expected_density,
        )
        maximum_density_delta = max(
            maximum_density_delta,
            abs(density - expected_density),
        )

        max_depth_stage3 = integer_value(
            patch["max_depth_class_order"],
            f"{row_label} Stage 3 max_depth_class_order",
        )
        max_depth_stage4 = integer_value(
            mapped["max_depth_class_order"],
            f"{row_label} Stage 4 max_depth_class_order",
        )
        require_equal(
            f"{row_label} maximum depth-class order",
            max_depth_stage4,
            max_depth_stage3,
        )
        require_true(
            f"{row_label} maximum depth-class order range",
            0 <= max_depth_stage4 <= 4,
        )

        final_rows.append(
            {
                "zone_id": zone_id,
                "unit_id": str(patch["unit_id"]),
                "source_dataset_year": DATASET_YEAR,
                "tract_area_m2": tract_area,
                "mapped_cuvette_count": total_count,
                "mapped_cuvette_density_per_km2": density,
                "mapped_cuvette_area_m2": mapped_area,
                "mapped_cuvette_area_fraction": mapped_fraction,
                "mapped_cuvette_count_max_depth_0_50_mm": (
                    class_counts["0_50_mm"]
                ),
                "mapped_cuvette_count_max_depth_50_100_mm": (
                    class_counts["50_100_mm"]
                ),
                "mapped_cuvette_count_max_depth_100_300_mm": (
                    class_counts["100_300_mm"]
                ),
                "mapped_cuvette_count_max_depth_gt_300_mm": (
                    class_counts["gt_300_mm"]
                ),
                "mapped_cuvette_area_max_depth_0_50_mm_m2": (
                    class_areas["0_50_mm"]
                ),
                "mapped_cuvette_area_fraction_max_depth_0_50_mm": (
                    class_fractions["0_50_mm"]
                ),
                "mapped_cuvette_area_max_depth_50_100_mm_m2": (
                    class_areas["50_100_mm"]
                ),
                "mapped_cuvette_area_fraction_max_depth_50_100_mm": (
                    class_fractions["50_100_mm"]
                ),
                "mapped_cuvette_area_max_depth_100_300_mm_m2": (
                    class_areas["100_300_mm"]
                ),
                "mapped_cuvette_area_fraction_max_depth_100_300_mm": (
                    class_fractions["100_300_mm"]
                ),
                "mapped_cuvette_area_max_depth_gt_300_mm_m2": (
                    class_areas["gt_300_mm"]
                ),
                "mapped_cuvette_area_fraction_max_depth_gt_300_mm": (
                    class_fractions["gt_300_mm"]
                ),
                "mapped_cuvette_deep_count": deep_count,
                "mapped_cuvette_deep_area_m2": deep_area,
                "mapped_cuvette_deep_area_fraction": deep_fraction,
                "mapped_cuvette_largest_intersection_area_m2": finite_number(
                    mapped[
                        "largest_physical_cuvette_intersection_area_m2"
                    ],
                    (
                        f"{row_label} "
                        "largest_physical_cuvette_intersection_area_m2"
                    ),
                ),
                "mapped_cuvette_largest_intersecting_total_area_m2": (
                    finite_number(
                        mapped[
                            "largest_intersecting_physical_cuvette_total_area_m2"
                        ],
                        (
                            f"{row_label} "
                            "largest_intersecting_physical_cuvette_total_area_m2"
                        ),
                    )
                ),
                "mapped_cuvette_mean_intersection_area_m2": finite_number(
                    mapped[
                        "mean_physical_cuvette_intersection_area_m2"
                    ],
                    (
                        f"{row_label} "
                        "mean_physical_cuvette_intersection_area_m2"
                    ),
                ),
                "mapped_cuvette_median_intersection_area_m2": finite_number(
                    mapped[
                        "median_physical_cuvette_intersection_area_m2"
                    ],
                    (
                        f"{row_label} "
                        "median_physical_cuvette_intersection_area_m2"
                    ),
                ),
                "mapped_cuvette_p90_intersection_area_m2": finite_number(
                    mapped[
                        "p90_physical_cuvette_intersection_area_m2"
                    ],
                    (
                        f"{row_label} "
                        "p90_physical_cuvette_intersection_area_m2"
                    ),
                ),
                "mapped_cuvette_contained_count": contained_count,
                "mapped_cuvette_cross_tract_count": cross_tract_count,
                "mapped_cuvette_max_depth_class_order": max_depth_stage4,
            }
        )

    diagnostics = {
        "maximum_stage3_stage4_area_alias_delta_m2": (
            maximum_area_alias_delta
        ),
        "maximum_stage3_stage4_fraction_alias_delta": (
            maximum_fraction_alias_delta
        ),
        "maximum_stage3_stage4_deep_area_alias_delta_m2": (
            maximum_deep_area_alias_delta
        ),
        "maximum_stage3_stage4_deep_fraction_alias_delta": (
            maximum_deep_fraction_alias_delta
        ),
        "maximum_density_recomputation_delta": maximum_density_delta,
        "maximum_class_area_sum_delta_m2": maximum_class_area_sum_delta,
        "maximum_class_fraction_sum_delta": (
            maximum_class_fraction_sum_delta
        ),
    }

    return final_rows, diagnostics


def validate_final_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    require_equal("final output row count", len(rows), EXPECTED_TRACT_COUNT)

    zone_ids = [str(row["zone_id"]) for row in rows]
    require_equal(
        "final unique zone_id count",
        len(set(zone_ids)),
        EXPECTED_TRACT_COUNT,
    )

    missing_value_count = 0
    nonfinite_value_count = 0
    negative_count_value_count = 0
    negative_float_value_count = 0
    invalid_fraction_value_count = 0
    invalid_depth_order_count = 0

    for row_index, row in enumerate(rows):
        require_equal(
            f"row {row_index} final columns",
            tuple(row),
            (*METADATA_COLUMNS, *FINAL_FEATURE_COLUMNS),
        )

        for column, value in row.items():
            if value is None:
                missing_value_count += 1

            if column in COUNT_COLUMNS:
                count = integer_value(
                    value,
                    f"row {row_index} {column}",
                )
                if count < 0:
                    negative_count_value_count += 1

            if column in NONNEGATIVE_FLOAT_COLUMNS:
                number = finite_number(
                    value,
                    f"row {row_index} {column}",
                )
                if not math.isfinite(number):
                    nonfinite_value_count += 1
                if number < -ABSOLUTE_TOLERANCE:
                    negative_float_value_count += 1

            if column in FRACTION_COLUMNS:
                fraction = finite_number(
                    value,
                    f"row {row_index} {column}",
                )
                if (
                    fraction < -FRACTION_TOLERANCE
                    or fraction > 1.0 + FRACTION_TOLERANCE
                ):
                    invalid_fraction_value_count += 1

        depth_order = integer_value(
            row["mapped_cuvette_max_depth_class_order"],
            f"row {row_index} mapped_cuvette_max_depth_class_order",
        )
        if depth_order < 0 or depth_order > 4:
            invalid_depth_order_count += 1

    require_equal("missing final values", missing_value_count, 0)
    require_equal("nonfinite final values", nonfinite_value_count, 0)
    require_equal(
        "negative final count values",
        negative_count_value_count,
        0,
    )
    require_equal(
        "negative final floating values",
        negative_float_value_count,
        0,
    )
    require_equal(
        "invalid final fractions",
        invalid_fraction_value_count,
        0,
    )
    require_equal(
        "invalid maximum depth orders",
        invalid_depth_order_count,
        0,
    )

    constant_feature_columns: list[str] = []
    numeric_summaries: dict[str, dict[str, float | int | None]] = {}

    for column in FINAL_FEATURE_COLUMNS:
        values = [float(row[column]) for row in rows]
        numeric_summaries[column] = summarize_numeric(values)

        if len(set(values)) == 1:
            constant_feature_columns.append(column)

    return {
        "row_count": len(rows),
        "unique_zone_id_count": len(set(zone_ids)),
        "column_count": len(METADATA_COLUMNS) + len(FINAL_FEATURE_COLUMNS),
        "metadata_column_count": len(METADATA_COLUMNS),
        "feature_column_count": len(FINAL_FEATURE_COLUMNS),
        "missing_value_count": missing_value_count,
        "nonfinite_value_count": nonfinite_value_count,
        "negative_count_value_count": negative_count_value_count,
        "negative_float_value_count": negative_float_value_count,
        "invalid_fraction_value_count": invalid_fraction_value_count,
        "invalid_depth_order_count": invalid_depth_order_count,
        "constant_feature_columns": constant_feature_columns,
        "numeric_summaries": numeric_summaries,
    }


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_temporary_outputs()

    required_paths = (
        PATCH_FEATURE_PATH,
        PATCH_AUDIT_PATH,
        MAPPED_FEATURE_PATH,
        RECONSTRUCTION_AUDIT_PATH,
        SEMANTIC_AUDIT_PATH,
    )
    missing_paths = [
        str(path)
        for path in required_paths
        if not path.exists()
    ]
    if missing_paths:
        raise FileNotFoundError(
            "Missing required Stage 3–5 artifacts:\n- "
            + "\n- ".join(missing_paths)
        )

    patch_feature_hash = sha256_file(PATCH_FEATURE_PATH)
    mapped_feature_hash = sha256_file(MAPPED_FEATURE_PATH)

    require_equal(
        "Stage 3 tract feature SHA-256",
        patch_feature_hash,
        EXPECTED_PATCH_FEATURE_SHA256,
    )
    require_equal(
        "Stage 4 tract feature SHA-256",
        mapped_feature_hash,
        EXPECTED_MAPPED_FEATURE_SHA256,
    )

    patch_audit = load_json(PATCH_AUDIT_PATH)
    reconstruction_audit = load_json(RECONSTRUCTION_AUDIT_PATH)
    semantic_audit = load_json(SEMANTIC_AUDIT_PATH)

    validate_input_audits(
        patch_audit,
        reconstruction_audit,
        semantic_audit,
    )

    patch_table = pq.read_table(PATCH_FEATURE_PATH)
    mapped_table = pq.read_table(MAPPED_FEATURE_PATH)

    require_columns(
        "Stage 3 tract feature table",
        patch_table,
        PATCH_REQUIRED_COLUMNS,
    )
    require_columns(
        "Stage 4 tract feature table",
        mapped_table,
        MAPPED_REQUIRED_COLUMNS,
    )

    patch_rows = as_python_rows(patch_table)
    mapped_rows = as_python_rows(mapped_table)

    final_rows, cross_stage_diagnostics = build_final_rows(
        patch_rows,
        mapped_rows,
    )
    validation_summary = validate_final_rows(final_rows)

    final_table = pa.Table.from_pylist(
        final_rows,
        schema=FINAL_SCHEMA,
    )
    require_equal(
        "final Arrow table row count",
        final_table.num_rows,
        EXPECTED_TRACT_COUNT,
    )
    require_equal(
        "final Arrow table schema",
        final_table.schema,
        FINAL_SCHEMA,
    )

    feature_dictionary = build_feature_dictionary()

    constant_feature_columns = set(
        validation_summary["constant_feature_columns"]
    )
    if constant_feature_columns:
        feature_dictionary["default_training_feature_columns"] = [
            name
            for name in feature_dictionary["default_training_feature_columns"]
            if name not in constant_feature_columns
        ]
        for feature in feature_dictionary["features"]:
            if feature["name"] in constant_feature_columns:
                feature["default_model_input"] = False
                feature["constant_across_current_540_tract_universe"] = True

    constant_feature_columns = set(
        validation_summary["constant_feature_columns"]
    )
    if constant_feature_columns:
        feature_dictionary["default_training_feature_columns"] = [
            name
            for name in feature_dictionary["default_training_feature_columns"]
            if name not in constant_feature_columns
        ]
        for feature in feature_dictionary["features"]:
            if feature["name"] in constant_feature_columns:
                feature["default_model_input"] = False
                feature["constant_across_current_540_tract_universe"] = True

    pq.write_table(
        final_table,
        TEMP_FINAL_FEATURE_PATH,
        compression="zstd",
        compression_level=9,
        use_dictionary=True,
        write_statistics=True,
        version="2.6",
        data_page_version="1.0",
        row_group_size=EXPECTED_TRACT_COUNT,
    )

    # Read back the temporary artifact before committing it.
    reloaded = pq.read_table(TEMP_FINAL_FEATURE_PATH)
    require_equal(
        "reloaded final row count",
        reloaded.num_rows,
        EXPECTED_TRACT_COUNT,
    )
    require_equal(
        "reloaded final schema",
        reloaded.schema,
        FINAL_SCHEMA,
    )
    require_equal(
        "reloaded zone_id order",
        reloaded.column("zone_id").to_pylist(),
        [row["zone_id"] for row in final_rows],
    )

    TEMP_FEATURE_DICTIONARY_PATH.write_text(
        json.dumps(
            feature_dictionary,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    final_parquet_hash = sha256_file(TEMP_FINAL_FEATURE_PATH)
    dictionary_hash = sha256_file(TEMP_FEATURE_DICTIONARY_PATH)

    audit = {
        "report_schema_version": "1.0",
        "status": "PASS",
        "dataset": {
            "name": (
                "Training-ready Montréal 2021 mapped runoff-retention "
                "cuvette tract features"
            ),
            "year": DATASET_YEAR,
            "row_unit": "2021 census tract",
            "temporal_scope": "static",
            "training_join_key": "zone_id",
            "training_join_cardinality": "one_to_one",
        },
        "processor": {
            "file": SCRIPT_PATH.name,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(SCRIPT_PATH),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pyarrow_version": pa.__version__,
        },
        "policy": {
            "benchmark_universe_preserved": True,
            "benchmark_row_order_preserved": True,
            "expected_benchmark_tract_count": EXPECTED_TRACT_COUNT,
            "semantic_prefix": "mapped_cuvette_",
            "physical_prefix_retained_in_final_table": False,
            "administrative_fragment_counts_retained": False,
            "exact_duplicate_area_aliases_retained": False,
            "official_depth_class_areas_retained": True,
            "mapped_cuvette_counts_retained": True,
            "quality_control_overlap_columns_retained": False,
            "source_files_modified": False,
            "outputs_written_only_under_dataset_output_folder": True,
        },
        "inputs": {
            "stage3_patch_features": {
                "path": str(PATCH_FEATURE_PATH),
                "sha256": patch_feature_hash,
                "row_count": patch_table.num_rows,
                "column_count": patch_table.num_columns,
                "audit_path": str(PATCH_AUDIT_PATH),
                "audit_status": patch_audit.get("status"),
            },
            "stage4_mapped_features": {
                "path": str(MAPPED_FEATURE_PATH),
                "sha256": mapped_feature_hash,
                "row_count": mapped_table.num_rows,
                "column_count": mapped_table.num_columns,
                "audit_path": str(RECONSTRUCTION_AUDIT_PATH),
                "audit_status": reconstruction_audit.get("status"),
            },
            "stage5_semantic_contract": {
                "path": str(SEMANTIC_AUDIT_PATH),
                "sha256": sha256_file(SEMANTIC_AUDIT_PATH),
                "status": semantic_audit.get("status"),
                "accepted_prefix": semantic_audit.get(
                    "next_stage_contract",
                    {},
                ).get("final_feature_prefix"),
            },
        },
        "consolidation": {
            "metadata_columns": list(METADATA_COLUMNS),
            "feature_columns": list(FINAL_FEATURE_COLUMNS),
            "default_training_feature_columns": (
                feature_dictionary[
                    "default_training_feature_columns"
                ]
            ),
            "excluded_source_columns": (
                feature_dictionary["excluded_source_columns"]
            ),
            "cross_stage_diagnostics": cross_stage_diagnostics,
        },
        "validation": {
            "stage3_stage4_join_is_one_to_one": True,
            "exactly_540_rows": (
                validation_summary["row_count"]
                == EXPECTED_TRACT_COUNT
            ),
            "zone_ids_unique": (
                validation_summary["unique_zone_id_count"]
                == EXPECTED_TRACT_COUNT
            ),
            "row_order_preserved": True,
            "all_values_present": (
                validation_summary["missing_value_count"] == 0
            ),
            "all_numeric_values_finite": (
                validation_summary["nonfinite_value_count"] == 0
            ),
            "counts_nonnegative": (
                validation_summary["negative_count_value_count"] == 0
            ),
            "floating_features_nonnegative": (
                validation_summary["negative_float_value_count"] == 0
            ),
            "fractions_within_zero_one": (
                validation_summary["invalid_fraction_value_count"] == 0
            ),
            "depth_orders_valid": (
                validation_summary["invalid_depth_order_count"] == 0
            ),
            "constant_features_identified_and_excluded_from_default_model_inputs": True,
            "class_counts_sum_to_total": True,
            "deep_counts_equal_100_300_plus_gt_300": True,
            "contained_count_not_greater_than_total": True,
            "cross_tract_count_not_greater_than_total": True,
            "contained_and_cross_tract_are_nonexclusive": True,
            "partial_single_tract_cuvettes_outside_benchmark_allowed": True,
            "class_areas_sum_to_total_area": True,
            "class_fractions_sum_to_total_fraction": True,
            "stage3_stage4_area_aliases_agree": True,
            "stage3_stage4_deep_aliases_agree": True,
            "density_recomputes_from_count_and_tract_area": True,
            "temporary_parquet_readback_passed": True,
        },
        "summary": validation_summary,
        "outputs": {
            "training_ready_features": {
                "path": str(FINAL_FEATURE_PATH),
                "row_count": final_table.num_rows,
                "column_count": final_table.num_columns,
                "metadata_column_count": len(METADATA_COLUMNS),
                "feature_column_count": len(FINAL_FEATURE_COLUMNS),
                "size_bytes": TEMP_FINAL_FEATURE_PATH.stat().st_size,
                "sha256": final_parquet_hash,
            },
            "feature_dictionary": {
                "path": str(FEATURE_DICTIONARY_PATH),
                "feature_entry_count": len(
                    feature_dictionary["features"]
                ),
                "size_bytes": (
                    TEMP_FEATURE_DICTIONARY_PATH.stat().st_size
                ),
                "sha256": dictionary_hash,
            },
            "audit": {
                "path": str(FINAL_AUDIT_PATH),
            },
        },
        "training_contract": {
            "dataset_ready_for_training_join": True,
            "primary_identifier": "zone_id",
            "join_cardinality": "one_to_one",
            "row_count": EXPECTED_TRACT_COUNT,
            "static_feature_source_year": DATASET_YEAR,
            "join_target": (
                "Montréal 311 benchmark tract_static_features or "
                "tract-month panel through zone_id"
            ),
            "recommended_join_validation": "one_to_one for tract static data",
            "temporal_broadcast_rule": (
                "After a validated one-to-one tract join, these static "
                "features may be repeated across all months for the same "
                "zone_id."
            ),
            "semantic_limit": (
                "Features describe modelled topographic runoff-retention "
                "cuvettes under the official saturated-sewer and infinite-rain "
                "assumptions. They are not observed flood-event labels."
            ),
            "next_dataset_allowed": True,
        },
    }

    TEMP_FINAL_AUDIT_PATH.write_text(
        json.dumps(
            audit,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    os.replace(TEMP_FINAL_FEATURE_PATH, FINAL_FEATURE_PATH)
    os.replace(
        TEMP_FEATURE_DICTIONARY_PATH,
        FEATURE_DICTIONARY_PATH,
    )
    os.replace(TEMP_FINAL_AUDIT_PATH, FINAL_AUDIT_PATH)

    print("===== TRAINING-READY CUVETTE FEATURES =====")
    print("status: PASS")
    print(f"rows: {final_table.num_rows}")
    print(f"metadata columns: {len(METADATA_COLUMNS)}")
    print(f"training feature columns: {len(FINAL_FEATURE_COLUMNS)}")
    print(f"features: {FINAL_FEATURE_PATH}")
    print(f"dictionary: {FEATURE_DICTIONARY_PATH}")
    print(f"audit: {FINAL_AUDIT_PATH}")
    print("dataset ready for training join: yes")
    print("next dataset allowed: yes")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        cleanup_temporary_outputs()
        raise
