#!/usr/bin/env python3
"""Finalize Montréal INSPQ-masked canopy features for UGNN ingestion.

This stage does not read or process raw rasters. It validates the 540-row output
from ``03b_process_montreal_canopy_with_inspq_mask.py``, preserves the five
recommended model features, adds explicit quality fields, restores the exact
benchmark tract order, and writes a compact training-ready table plus audits.

Default inputs
--------------
- data/external/quebec_canopy/output/montreal_ugnn_inspq_masked/
  montreal_tract_canopy_features_inspq_masked.parquet
- urban_graph_benchmark/outputs/mtl_311_water_v0/datasets/
  tract_static_features.parquet

Default outputs
---------------
- data/external/quebec_canopy/output/montreal_ugnn_final/
  montreal_tract_canopy_features_final.parquet
- data/external/quebec_canopy/output/montreal_ugnn_final/
  montreal_tract_canopy_features_final.csv
- data/external/quebec_canopy/output/montreal_ugnn_final/
  canopy_quality_report.csv
- data/external/quebec_canopy/output/montreal_ugnn_final/
  canopy_feature_dictionary_final.json
- data/external/quebec_canopy/output/montreal_ugnn_final/
  canopy_finalization_audit.json

The exact INSPQ polygon fraction >=2 m remains valid independently of MHC
coverage. The >=3 m, >=7 m, mean-height, and height-standard-deviation features
are accompanied by MHC coverage and reliability fields; no values are silently
imputed or discarded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
    import pandas as pd
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install pandas, numpy, and a Parquet engine "
        "such as pyarrow before running this script."
    ) from error


SCRIPT_NAME = "04_finalize_montreal_canopy_features.py"
SCRIPT_VERSION = "1.0.0"
EXPECTED_TRACT_COUNT = 540

DEFAULT_INPUT = Path(
    "data/external/quebec_canopy/output/montreal_ugnn_inspq_masked/"
    "montreal_tract_canopy_features_inspq_masked.parquet"
)
DEFAULT_BENCHMARK = Path(
    "urban_graph_benchmark/outputs/mtl_311_water_v0/datasets/"
    "tract_static_features.parquet"
)
DEFAULT_OUTPUT_DIR = Path(
    "data/external/quebec_canopy/output/montreal_ugnn_final"
)

TRAINING_FEATURES = [
    "canopy_fraction_ge_2m",
    "canopy_fraction_ge_3m",
    "canopy_fraction_ge_7m",
    "canopy_height_mean_m",
    "canopy_height_std_m",
]

REQUIRED_SOURCE_COLUMNS = {
    "benchmark_order",
    "zone_id",
    "unit_id",
    "tract_area_m2",
    "mhc_catalog_coverage_fraction",
    "mhc_catalog_coverage_status",
    "source_tile_count",
    "inspq_mask_rasterization_ratio",
    "masked_mhc_valid_fraction_of_rasterized_inspq_canopy",
    "masked_mhc_below_2m_fraction_of_valid_mask",
    "masked_mhc_pixel_count_ge_2m",
    "height_warning_pixel_count",
    "canopy_ge_3m_materially_exceeds_vector_mask",
    "source_dataset",
    "source_resolution_m",
    *TRAINING_FEATURES,
}

FINAL_COLUMNS = [
    "benchmark_order",
    "zone_id",
    "unit_id",
    *TRAINING_FEATURES,
    "canopy_mhc_valid_coverage_fraction",
    "canopy_mhc_coverage_quality",
    "canopy_height_features_reliable",
    "canopy_height_warning_present",
    "canopy_height_warning_pixel_count",
    "canopy_mhc_below_2m_fraction_of_valid_mask",
    "canopy_mask_rasterization_ratio",
    "canopy_ge_3m_materially_exceeds_vector_mask",
    "source_tile_count",
    "source_dataset",
    "source_resolution_m",
]

QUALITY_REPORT_COLUMNS = [
    "benchmark_order",
    "zone_id",
    "unit_id",
    "canopy_mhc_valid_coverage_fraction",
    "canopy_mhc_coverage_quality",
    "canopy_height_features_reliable",
    "canopy_height_warning_present",
    "canopy_height_warning_pixel_count",
    "canopy_mhc_below_2m_fraction_of_valid_mask",
    "canopy_mask_rasterization_ratio",
    "canopy_ge_3m_materially_exceeds_vector_mask",
    "quality_issue_codes",
]


class FinalizationError(RuntimeError):
    """Raised when the final canopy feature contract is violated."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Stage 3b INSPQ-masked canopy feature table.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK,
        help="Benchmark table providing the authoritative 540-zone order.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for final tables and audits.",
    )
    parser.add_argument(
        "--expected-tract-count",
        type=int,
        default=EXPECTED_TRACT_COUNT,
        help="Required number of benchmark tracts.",
    )
    parser.add_argument(
        "--excellent-coverage-threshold",
        type=float,
        default=0.99,
        help="Minimum valid masked-MHC coverage classified as excellent.",
    )
    parser.add_argument(
        "--high-coverage-threshold",
        type=float,
        default=0.95,
        help="Minimum valid masked-MHC coverage classified as high.",
    )
    parser.add_argument(
        "--reliable-coverage-threshold",
        type=float,
        default=0.90,
        help="Minimum coverage for height-derived features to be reliable.",
    )
    parser.add_argument(
        "--limited-coverage-threshold",
        type=float,
        default=0.75,
        help="Coverage below this threshold is classified as limited.",
    )
    return parser.parse_args()


def validate_thresholds(args: argparse.Namespace) -> None:
    thresholds = {
        "excellent": args.excellent_coverage_threshold,
        "high": args.high_coverage_threshold,
        "reliable": args.reliable_coverage_threshold,
        "limited": args.limited_coverage_threshold,
    }
    for name, value in thresholds.items():
        if not 0.0 <= value <= 1.0:
            raise FinalizationError(f"{name} coverage threshold is outside [0,1]: {value}")
    if not (
        args.excellent_coverage_threshold
        >= args.high_coverage_threshold
        >= args.reliable_coverage_threshold
        >= args.limited_coverage_threshold
    ):
        raise FinalizationError(
            "Coverage thresholds must satisfy excellent >= high >= reliable >= limited."
        )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_metadata(path: Path, row_count: int | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
    }
    if path.exists():
        result["size_bytes"] = path.stat().st_size
        result["sha256"] = sha256_file(path)
    if row_count is not None:
        result["row_count"] = int(row_count)
    return result


def canonicalize_id(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError):
        return text
    return f"{number:.2f}"


def load_table(path: Path, columns: Iterable[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.casefold()
    requested = list(columns) if columns is not None else None
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path, columns=requested)
    if suffix == ".csv":
        frame = pd.read_csv(
            path,
            dtype={"zone_id": "string", "unit_id": "string"},
            low_memory=False,
        )
        if requested is not None:
            missing = sorted(set(requested).difference(frame.columns))
            if missing:
                raise FinalizationError(f"{path}: missing requested columns: {missing}")
            frame = frame[requested]
        return frame
    raise FinalizationError(f"Unsupported table format: {path}")


def python_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def numeric_summary(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce")
    description = numeric.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        str(key): python_value(value)
        for key, value in description.items()
    }


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, path)


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=python_value)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def normalize_boolean(series: pd.Series, field: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "oui": True,
        "false": False,
        "0": False,
        "no": False,
        "non": False,
    }
    normalized = series.astype("string").str.strip().str.casefold().map(mapping)
    if normalized.isna().any():
        examples = series.loc[normalized.isna()].astype(str).unique()[:10].tolist()
        raise FinalizationError(f"{field}: invalid boolean values: {examples}")
    return normalized.astype(bool)


def load_authoritative_benchmark(path: Path, expected_count: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    benchmark = load_table(path, columns=["zone_id"])
    benchmark = benchmark.copy()
    benchmark["zone_id"] = benchmark["zone_id"].map(canonicalize_id)
    if len(benchmark) != expected_count:
        raise FinalizationError(
            f"Expected {expected_count} benchmark rows, observed {len(benchmark)}."
        )
    if (benchmark["zone_id"] == "").any():
        raise FinalizationError("Benchmark contains empty zone_id values.")
    if benchmark["zone_id"].duplicated().any():
        duplicates = benchmark.loc[
            benchmark["zone_id"].duplicated(keep=False), "zone_id"
        ].unique()[:20]
        raise FinalizationError(f"Benchmark contains duplicate zone_id values: {duplicates}")
    benchmark["benchmark_order_authoritative"] = np.arange(1, len(benchmark) + 1)
    return benchmark, file_metadata(path, len(benchmark))


def load_masked_features(path: Path, expected_count: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = load_table(path)
    missing = sorted(REQUIRED_SOURCE_COLUMNS.difference(source.columns))
    if missing:
        raise FinalizationError(f"Masked feature table is missing columns: {missing}")
    if len(source) != expected_count:
        raise FinalizationError(
            f"Expected {expected_count} masked feature rows, observed {len(source)}."
        )

    source = source.copy()
    source["zone_id"] = source["zone_id"].map(canonicalize_id)
    source["unit_id"] = source["unit_id"].map(canonicalize_id)
    if (source[["zone_id", "unit_id"]] == "").any().any():
        raise FinalizationError("Masked feature table contains empty zone_id or unit_id values.")
    if source["zone_id"].duplicated().any():
        raise FinalizationError("Masked feature table contains duplicate zone_id values.")
    if source["unit_id"].duplicated().any():
        raise FinalizationError("Masked feature table contains duplicate unit_id values.")
    if not (source["zone_id"] == source["unit_id"]).all():
        mismatches = source.loc[
            source["zone_id"] != source["unit_id"], ["zone_id", "unit_id"]
        ].head(20)
        raise FinalizationError(
            "zone_id and unit_id do not agree:\n" + mismatches.to_string(index=False)
        )

    numeric_columns = [
        "benchmark_order",
        "tract_area_m2",
        "mhc_catalog_coverage_fraction",
        "source_tile_count",
        "inspq_mask_rasterization_ratio",
        "masked_mhc_valid_fraction_of_rasterized_inspq_canopy",
        "masked_mhc_below_2m_fraction_of_valid_mask",
        "masked_mhc_pixel_count_ge_2m",
        "height_warning_pixel_count",
        "source_resolution_m",
        *TRAINING_FEATURES,
    ]
    for column in numeric_columns:
        source[column] = pd.to_numeric(source[column], errors="raise")

    source["canopy_ge_3m_materially_exceeds_vector_mask"] = normalize_boolean(
        source["canopy_ge_3m_materially_exceeds_vector_mask"],
        "canopy_ge_3m_materially_exceeds_vector_mask",
    )
    return source, file_metadata(path, len(source))


def validate_source_semantics(source: pd.DataFrame) -> dict[str, bool]:
    validations = {
        "source_has_expected_row_count": len(source) == EXPECTED_TRACT_COUNT,
        "source_zone_ids_unique": not source["zone_id"].duplicated().any(),
        "source_unit_ids_unique": not source["unit_id"].duplicated().any(),
        "source_zone_id_equals_unit_id": bool((source["zone_id"] == source["unit_id"]).all()),
        "training_features_complete": bool(source[TRAINING_FEATURES].notna().all().all()),
        "training_features_finite": bool(
            np.isfinite(source[TRAINING_FEATURES].to_numpy(dtype=float)).all()
        ),
        "fractions_within_zero_one": bool(
            source[
                [
                    "canopy_fraction_ge_2m",
                    "canopy_fraction_ge_3m",
                    "canopy_fraction_ge_7m",
                    "masked_mhc_valid_fraction_of_rasterized_inspq_canopy",
                    "masked_mhc_below_2m_fraction_of_valid_mask",
                ]
            ].apply(lambda column: column.between(0.0, 1.0, inclusive="both").all()).all()
        ),
        "threshold_fractions_monotonic": bool(
            (
                source["canopy_fraction_ge_2m"] + 1e-12
                >= source["canopy_fraction_ge_3m"]
            ).all()
            and (
                source["canopy_fraction_ge_3m"] + 1e-12
                >= source["canopy_fraction_ge_7m"]
            ).all()
        ),
        "height_means_at_least_two_metres": bool(
            (source["canopy_height_mean_m"] >= 2.0 - 1e-9).all()
        ),
        "height_standard_deviations_nonnegative": bool(
            (source["canopy_height_std_m"] >= 0.0).all()
        ),
        "catalogue_coverage_full": bool(
            source["mhc_catalog_coverage_status"].astype(str).str.casefold().eq("full").all()
        ),
        "no_material_ge3_vector_exceedance": bool(
            (~source["canopy_ge_3m_materially_exceeds_vector_mask"]).all()
        ),
    }
    failed = [name for name, passed in validations.items() if not passed]
    if failed:
        raise FinalizationError(f"Source semantic validations failed: {failed}")
    return validations


def classify_coverage(
    coverage: pd.Series,
    excellent: float,
    high: float,
    limited: float,
) -> pd.Series:
    conditions = [
        coverage >= excellent,
        coverage >= high,
        coverage >= limited,
    ]
    choices = ["excellent", "high", "moderate"]
    return pd.Series(
        np.select(conditions, choices, default="limited"),
        index=coverage.index,
        dtype="string",
    )


def issue_codes(row: pd.Series, reliable_threshold: float, limited_threshold: float) -> str:
    issues: list[str] = []
    coverage = float(row["canopy_mhc_valid_coverage_fraction"])
    if coverage < reliable_threshold:
        issues.append("MHC_COVERAGE_BELOW_RELIABLE_THRESHOLD")
    if coverage < limited_threshold:
        issues.append("MHC_COVERAGE_LIMITED")
    if bool(row["canopy_height_warning_present"]):
        issues.append("HEIGHT_WARNING_PIXELS_PRESENT")
    if bool(row["canopy_ge_3m_materially_exceeds_vector_mask"]):
        issues.append("GE3_AREA_EXCEEDS_VECTOR_MASK")
    if not bool(row["canopy_height_features_reliable"]):
        issues.append("HEIGHT_FEATURES_NOT_RELIABLE")
    return ";".join(issues)


def build_final_table(
    source: pd.DataFrame,
    benchmark: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    source_ids = set(source["zone_id"])
    benchmark_ids = set(benchmark["zone_id"])
    missing = sorted(benchmark_ids.difference(source_ids))
    extras = sorted(source_ids.difference(benchmark_ids))
    if missing or extras:
        raise FinalizationError(
            f"Masked/benchmark ID mismatch. Missing={missing[:20]}, extras={extras[:20]}"
        )

    merged = benchmark.merge(
        source,
        on="zone_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if merged["unit_id"].isna().any():
        raise FinalizationError("Benchmark merge produced missing unit_id values.")

    original_order_matches = bool(
        pd.to_numeric(merged["benchmark_order"], errors="coerce")
        .astype("Int64")
        .equals(merged["benchmark_order_authoritative"].astype("Int64"))
    )
    merged["benchmark_order"] = merged["benchmark_order_authoritative"].astype("int64")

    merged["canopy_mhc_valid_coverage_fraction"] = pd.to_numeric(
        merged["masked_mhc_valid_fraction_of_rasterized_inspq_canopy"],
        errors="raise",
    ).astype(float)
    merged["canopy_mhc_coverage_quality"] = classify_coverage(
        merged["canopy_mhc_valid_coverage_fraction"],
        args.excellent_coverage_threshold,
        args.high_coverage_threshold,
        args.limited_coverage_threshold,
    )
    merged["canopy_height_warning_pixel_count"] = pd.to_numeric(
        merged["height_warning_pixel_count"], errors="raise"
    ).astype("int64")
    merged["canopy_height_warning_present"] = (
        merged["canopy_height_warning_pixel_count"] > 0
    )
    merged["canopy_mhc_below_2m_fraction_of_valid_mask"] = pd.to_numeric(
        merged["masked_mhc_below_2m_fraction_of_valid_mask"], errors="raise"
    ).astype(float)
    merged["canopy_mask_rasterization_ratio"] = pd.to_numeric(
        merged["inspq_mask_rasterization_ratio"], errors="raise"
    ).astype(float)

    finite_height_features = np.isfinite(
        merged[["canopy_height_mean_m", "canopy_height_std_m"]].to_numpy(dtype=float)
    ).all(axis=1)
    merged["canopy_height_features_reliable"] = (
        (
            merged["canopy_mhc_valid_coverage_fraction"]
            >= args.reliable_coverage_threshold
        )
        & (~merged["canopy_ge_3m_materially_exceeds_vector_mask"].astype(bool))
        & (pd.to_numeric(merged["masked_mhc_pixel_count_ge_2m"], errors="raise") > 0)
        & finite_height_features
    )

    final = merged[FINAL_COLUMNS].copy()
    final["zone_id"] = final["zone_id"].astype("string")
    final["unit_id"] = final["unit_id"].astype("string")
    final["benchmark_order"] = final["benchmark_order"].astype("int64")
    final["source_tile_count"] = pd.to_numeric(
        final["source_tile_count"], errors="raise"
    ).astype("int64")

    quality = final[QUALITY_REPORT_COLUMNS[:-1]].copy()
    quality["quality_issue_codes"] = quality.apply(
        issue_codes,
        axis=1,
        reliable_threshold=args.reliable_coverage_threshold,
        limited_threshold=args.limited_coverage_threshold,
    )
    quality = quality[QUALITY_REPORT_COLUMNS]

    metadata = {
        "original_source_benchmark_order_matches_authoritative": original_order_matches,
        "source_and_benchmark_id_sets_match": not missing and not extras,
    }
    return final, quality, metadata


def validate_final_table(final: pd.DataFrame, benchmark: pd.DataFrame, expected_count: int) -> dict[str, bool]:
    expected_order = list(range(1, expected_count + 1))
    validations = {
        "final_row_count_correct": len(final) == expected_count,
        "final_zone_ids_unique": not final["zone_id"].duplicated().any(),
        "final_unit_ids_unique": not final["unit_id"].duplicated().any(),
        "final_zone_id_equals_unit_id": bool((final["zone_id"] == final["unit_id"]).all()),
        "final_order_is_contiguous": final["benchmark_order"].tolist() == expected_order,
        "final_order_matches_benchmark": final["zone_id"].tolist() == benchmark["zone_id"].tolist(),
        "final_has_exact_columns": final.columns.tolist() == FINAL_COLUMNS,
        "final_training_features_complete": bool(final[TRAINING_FEATURES].notna().all().all()),
        "final_training_features_finite": bool(
            np.isfinite(final[TRAINING_FEATURES].to_numpy(dtype=float)).all()
        ),
        "final_threshold_fractions_monotonic": bool(
            (
                final["canopy_fraction_ge_2m"] + 1e-12
                >= final["canopy_fraction_ge_3m"]
            ).all()
            and (
                final["canopy_fraction_ge_3m"] + 1e-12
                >= final["canopy_fraction_ge_7m"]
            ).all()
        ),
        "final_quality_labels_valid": bool(
            final["canopy_mhc_coverage_quality"]
            .isin(["excellent", "high", "moderate", "limited"])
            .all()
        ),
    }
    failed = [name for name, passed in validations.items() if not passed]
    if failed:
        raise FinalizationError(f"Final table validations failed: {failed}")
    return validations


def build_feature_dictionary(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "dataset": "Final Montréal UGNN tract-level INSPQ-masked canopy features",
        "row_key": "zone_id",
        "rows": args.expected_tract_count,
        "script": {"name": SCRIPT_NAME, "version": SCRIPT_VERSION},
        "training_features": {
            "canopy_fraction_ge_2m": (
                "Exact INSPQ canopy polygon area, representing vegetation taller than "
                "2 m, divided by tract area."
            ),
            "canopy_fraction_ge_3m": (
                "Area of source-valid MRNF MHC pixels >=3 m whose centres lie inside "
                "the INSPQ canopy mask, divided by tract area."
            ),
            "canopy_fraction_ge_7m": (
                "Area of source-valid MRNF MHC pixels >=7 m whose centres lie inside "
                "the INSPQ canopy mask, divided by tract area."
            ),
            "canopy_height_mean_m": (
                "Mean MRNF MHC height among source-valid pixels >=2 m inside the "
                "INSPQ canopy mask."
            ),
            "canopy_height_std_m": (
                "Population standard deviation of MRNF MHC height among source-valid "
                "pixels >=2 m inside the INSPQ canopy mask."
            ),
        },
        "quality_fields": {
            "canopy_mhc_valid_coverage_fraction": (
                "Valid masked-MHC pixel area divided by rasterized INSPQ canopy area."
            ),
            "canopy_mhc_coverage_quality": (
                "Categorical valid-coverage class: excellent, high, moderate, or limited."
            ),
            "canopy_height_features_reliable": (
                "True when valid masked-MHC coverage meets the reliability threshold, "
                "valid >=2 m pixels exist, height moments are finite, and no material "
                ">=3 m area/vector-mask inconsistency is present."
            ),
            "canopy_height_warning_present": (
                "True when Stage 3b observed one or more MHC height-warning pixels."
            ),
            "canopy_height_warning_pixel_count": (
                "Number of Stage 3b masked MHC pixels above its height-warning threshold."
            ),
            "canopy_mhc_below_2m_fraction_of_valid_mask": (
                "Fraction of valid MHC pixels inside the INSPQ mask whose MHC value "
                "was below 2 m."
            ),
            "canopy_mask_rasterization_ratio": (
                "Rasterized INSPQ canopy area divided by exact vector canopy area."
            ),
            "canopy_ge_3m_materially_exceeds_vector_mask": (
                "Stage 3b consistency flag for >=3 m raster area materially exceeding "
                "the exact INSPQ vector canopy footprint."
            ),
        },
        "coverage_thresholds": {
            "excellent_minimum": args.excellent_coverage_threshold,
            "high_minimum": args.high_coverage_threshold,
            "height_reliable_minimum": args.reliable_coverage_threshold,
            "limited_below": args.limited_coverage_threshold,
            "classification": {
                "excellent": f">= {args.excellent_coverage_threshold}",
                "high": (
                    f">= {args.high_coverage_threshold} and "
                    f"< {args.excellent_coverage_threshold}"
                ),
                "moderate": (
                    f">= {args.limited_coverage_threshold} and "
                    f"< {args.high_coverage_threshold}"
                ),
                "limited": f"< {args.limited_coverage_threshold}",
            },
        },
        "modeling_guidance": {
            "recommended_model_inputs": TRAINING_FEATURES,
            "recommended_quality_covariate": "canopy_mhc_valid_coverage_fraction",
            "recommended_filter_or_sensitivity_flag": "canopy_height_features_reliable",
            "do_not_use_as_primary_feature": "canopy_height_max_m",
            "imputation_performed": False,
            "rows_removed": False,
        },
        "provenance": {
            "canopy_presence": "INSPQ Canop_RMR_ vector polygons",
            "height_strata_and_moments": "MRNF 1 m MHC rasters masked by INSPQ canopy",
            "raw_raster_retention": "none after durable Stage 3b checkpoint",
        },
    }


def main() -> int:
    args = parse_args()
    validate_thresholds(args)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    output_parquet = output_dir / "montreal_tract_canopy_features_final.parquet"
    output_csv = output_dir / "montreal_tract_canopy_features_final.csv"
    quality_csv = output_dir / "canopy_quality_report.csv"
    dictionary_json = output_dir / "canopy_feature_dictionary_final.json"
    audit_json = output_dir / "canopy_finalization_audit.json"

    benchmark, benchmark_metadata = load_authoritative_benchmark(
        args.benchmark, args.expected_tract_count
    )
    source, source_metadata = load_masked_features(args.input, args.expected_tract_count)
    source_validations = validate_source_semantics(source)

    final, quality, merge_metadata = build_final_table(source, benchmark, args)
    final_validations = validate_final_table(final, benchmark, args.expected_tract_count)

    atomic_write_parquet(final, output_parquet)
    atomic_write_csv(final, output_csv)
    atomic_write_csv(quality, quality_csv)
    atomic_write_json(build_feature_dictionary(args), dictionary_json)

    unreliable = final.loc[
        ~final["canopy_height_features_reliable"],
        [
            "benchmark_order",
            "zone_id",
            "canopy_mhc_valid_coverage_fraction",
            "canopy_mhc_coverage_quality",
            "canopy_height_warning_pixel_count",
        ],
    ]
    limited = final.loc[
        final["canopy_mhc_valid_coverage_fraction"] < args.limited_coverage_threshold,
        ["benchmark_order", "zone_id", "canopy_mhc_valid_coverage_fraction"],
    ]
    warnings = final.loc[
        final["canopy_height_warning_present"],
        [
            "benchmark_order",
            "zone_id",
            "canopy_height_warning_pixel_count",
            "canopy_height_mean_m",
            "canopy_height_std_m",
        ],
    ]

    audit = {
        "status": "PASS",
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "inputs": {
            "masked_canopy_features": source_metadata,
            "benchmark_table": benchmark_metadata,
        },
        "parameters": {
            "expected_tract_count": args.expected_tract_count,
            "excellent_coverage_threshold": args.excellent_coverage_threshold,
            "high_coverage_threshold": args.high_coverage_threshold,
            "reliable_coverage_threshold": args.reliable_coverage_threshold,
            "limited_coverage_threshold": args.limited_coverage_threshold,
        },
        "validation": {
            **source_validations,
            **merge_metadata,
            **final_validations,
        },
        "summary": {
            "row_count": len(final),
            "training_features": TRAINING_FEATURES,
            "coverage_quality_counts": {
                str(key): int(value)
                for key, value in final["canopy_mhc_coverage_quality"]
                .value_counts()
                .sort_index()
                .items()
            },
            "height_features_reliable_count": int(
                final["canopy_height_features_reliable"].sum()
            ),
            "height_features_unreliable_count": int(
                (~final["canopy_height_features_reliable"]).sum()
            ),
            "height_warning_tract_count": int(
                final["canopy_height_warning_present"].sum()
            ),
            "material_ge3_vector_exceedance_count": int(
                final["canopy_ge_3m_materially_exceeds_vector_mask"].sum()
            ),
            "coverage_fraction_summary": numeric_summary(
                final["canopy_mhc_valid_coverage_fraction"]
            ),
            "training_feature_summaries": {
                column: numeric_summary(final[column])
                for column in TRAINING_FEATURES
            },
        },
        "quality_flags": {
            "unreliable_height_feature_tracts": unreliable.to_dict(orient="records"),
            "limited_coverage_tracts": limited.to_dict(orient="records"),
            "height_warning_tracts": warnings.to_dict(orient="records"),
        },
        "outputs": {
            "final_parquet": file_metadata(output_parquet, len(final)),
            "final_csv": file_metadata(output_csv, len(final)),
            "quality_report": file_metadata(quality_csv, len(quality)),
            "feature_dictionary": file_metadata(dictionary_json),
        },
        "modeling_contract": {
            "imputation_performed": False,
            "rows_removed": False,
            "benchmark_order_preserved": True,
            "height_warning_does_not_automatically_invalidate_mean_or_std": True,
            "height_reliability_rule": (
                f"valid masked-MHC coverage >= {args.reliable_coverage_threshold}, "
                "at least one valid masked pixel >=2 m, finite mean/std, and no "
                "material >=3 m area/vector-mask inconsistency"
            ),
        },
        "next_step": (
            "Register the five training features and accompanying quality fields in "
            "the UGNN static-feature adapter; do not use canopy_height_max_m."
        ),
    }
    atomic_write_json(audit, audit_json)

    print("Status: PASS")
    print(f"Rows: {len(final)}")
    print(
        "Reliable height-feature rows: "
        f"{int(final['canopy_height_features_reliable'].sum())}/{len(final)}"
    )
    print(f"Output: {output_parquet}")
    print(f"Audit: {audit_json}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FinalizationError, FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
