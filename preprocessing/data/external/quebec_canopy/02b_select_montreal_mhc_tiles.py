#!/usr/bin/env python3
"""Refine the province-wide MHC selection to the exact Montréal UGNN scope.

This script is selection-only. It does not download or open any raster.

Why this stage exists
---------------------
``02_select_mhc_tiles.py`` intentionally selected MHC sheets for all 1,480
Québec 2021 census tracts. The current UGNN experiment uses the exact 540
Montréal benchmark tracts listed in ``tract_static_features.parquet``. This
script filters the validated province-wide tract/tile crosswalk to those
benchmark IDs and creates a smaller, storage-aware manifest for the subsequent
one-tile-at-a-time processing stage.

The province-wide outputs remain unchanged and reusable for future Québec-wide
work.

Default inputs
--------------
urban_graph_benchmark/outputs/mtl_311_water_v0/datasets/
    tract_static_features.parquet

data/external/quebec_canopy/selection/
    selected_mhc_tiles.csv
    tract_mhc_tile_crosswalk.parquet
    tract_mhc_coverage.csv

Default outputs
---------------
data/external/quebec_canopy/selection/montreal_ugnn/
    selected_mhc_tiles_montreal_ugnn.csv
    tract_mhc_tile_crosswalk_montreal_ugnn.parquet
    tract_mhc_coverage_montreal_ugnn.csv
    mhc_tile_selection_montreal_ugnn_audit.json

The output manifest uses ``temporary_local_path`` under
``data/external/quebec_canopy/work/mhc_tiles``. Future processing should
download one tile to that path, accumulate tract-level statistics, checkpoint
the result, and delete the raster before proceeding to the next tile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

try:
    import numpy as np
    import pandas as pd
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install pandas, numpy and pyarrow before running "
        "this script."
    ) from error


SCRIPT_NAME = "02b_select_montreal_mhc_tiles.py"
SCRIPT_VERSION = "1.0.0"

DATASET_ROOT = Path("data/external/quebec_canopy")
PROVINCE_SELECTION_DIR = DATASET_ROOT / "selection"
DEFAULT_BENCHMARK_TABLE = (
    Path("urban_graph_benchmark")
    / "outputs"
    / "mtl_311_water_v0"
    / "datasets"
    / "tract_static_features.parquet"
)
DEFAULT_PROVINCE_MANIFEST = PROVINCE_SELECTION_DIR / "selected_mhc_tiles.csv"
DEFAULT_PROVINCE_CROSSWALK = (
    PROVINCE_SELECTION_DIR / "tract_mhc_tile_crosswalk.parquet"
)
DEFAULT_PROVINCE_COVERAGE = PROVINCE_SELECTION_DIR / "tract_mhc_coverage.csv"
DEFAULT_OUTPUT_DIR = PROVINCE_SELECTION_DIR / "montreal_ugnn"
DEFAULT_TEMPORARY_RASTER_DIR = DATASET_ROOT / "work" / "mhc_tiles"

OUTPUT_MANIFEST_FILENAME = "selected_mhc_tiles_montreal_ugnn.csv"
OUTPUT_CROSSWALK_FILENAME = "tract_mhc_tile_crosswalk_montreal_ugnn.parquet"
OUTPUT_COVERAGE_FILENAME = "tract_mhc_coverage_montreal_ugnn.csv"
OUTPUT_AUDIT_FILENAME = "mhc_tile_selection_montreal_ugnn_audit.json"

EXPECTED_BENCHMARK_TRACTS = 540
MHC_FILENAME_PATTERN = re.compile(r"^MHC_(?P<sheet>[^/]+)\.tif$", re.IGNORECASE)
DIRECT_TIFF_PATTERN = re.compile(r"^https?://.+\.tif(?:\?.*)?$", re.IGNORECASE)

REQUIRED_BENCHMARK_COLUMNS = {"zone_id"}
REQUIRED_MANIFEST_COLUMNS = {
    "selection_order",
    "tile_num",
    "feuillet250k",
    "feuillet20k",
    "region",
    "repertoire_url",
    "mhc_url",
    "mhc_filename",
    "intersecting_tract_count",
    "total_intersection_area_m2",
    "tile_area_m2",
}
REQUIRED_CROSSWALK_COLUMNS = {
    "unit_id",
    "feuillet20k",
    "feuillet250k",
    "region",
    "tile_num",
    "mhc_url",
    "mhc_filename",
    "intersection_area_m2",
    "fraction_of_tract_area",
    "fraction_of_tile_area",
}
REQUIRED_COVERAGE_COLUMNS = {
    "unit_id",
    "tract_area_m2",
    "mhc_catalog_coverage_area_m2",
    "mhc_catalog_coverage_fraction",
    "mhc_catalog_coverage_status",
    "intersecting_tile_count",
    "intersecting_feuillet20k",
}


class ScopeSelectionError(RuntimeError):
    """Raised when Montréal scope refinement violates the selection contract."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter the validated Québec-wide MHC tract/tile selection to the "
            "exact 540-tract Montréal UGNN benchmark scope."
        )
    )
    parser.add_argument(
        "--benchmark-table",
        type=Path,
        default=DEFAULT_BENCHMARK_TABLE,
        help=f"Benchmark static table. Default: {DEFAULT_BENCHMARK_TABLE}",
    )
    parser.add_argument(
        "--province-manifest",
        type=Path,
        default=DEFAULT_PROVINCE_MANIFEST,
        help=f"Province-wide selected tile manifest. Default: {DEFAULT_PROVINCE_MANIFEST}",
    )
    parser.add_argument(
        "--province-crosswalk",
        type=Path,
        default=DEFAULT_PROVINCE_CROSSWALK,
        help=f"Province-wide tract/tile crosswalk. Default: {DEFAULT_PROVINCE_CROSSWALK}",
    )
    parser.add_argument(
        "--province-coverage",
        type=Path,
        default=DEFAULT_PROVINCE_COVERAGE,
        help=f"Province-wide tract coverage table. Default: {DEFAULT_PROVINCE_COVERAGE}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Montréal selection output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--temporary-raster-dir",
        type=Path,
        default=DEFAULT_TEMPORARY_RASTER_DIR,
        help=(
            "Temporary one-tile processing cache recorded in the manifest. "
            f"Default: {DEFAULT_TEMPORARY_RASTER_DIR}"
        ),
    )
    parser.add_argument(
        "--expected-tract-count",
        type=int,
        default=EXPECTED_BENCHMARK_TRACTS,
        help=(
            "Expected number of unique benchmark tracts. "
            f"Default: {EXPECTED_BENCHMARK_TRACTS}."
        ),
    )
    return parser.parse_args()


def normalize_text(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def canonicalize_tract_id(value: Any) -> str:
    text = normalize_text(value)
    if not text:
        return ""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    if not math.isfinite(number):
        return ""
    return f"{number:.2f}"


def python_scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def json_safe(value: Any) -> Any:
    converted = python_scalar(value)
    if converted is not value:
        return json_safe(converted)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    return value


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_record(path: Path, row_count: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
    }
    if path.exists():
        record["size_bytes"] = path.stat().st_size
        record["sha256"] = sha256_file(path)
    if row_count is not None:
        record["row_count"] = int(row_count)
    return record


def output_record(path: Path, row_count: int | None = None) -> dict[str, Any]:
    record = input_record(path, row_count=row_count)
    return record


def validate_required_columns(
    table: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ScopeSelectionError(f"{label} is missing required columns: {missing}")


def load_inputs(
    benchmark_path: Path,
    manifest_path: Path,
    crosswalk_path: Path,
    coverage_path: Path,
    expected_tract_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    for path in (benchmark_path, manifest_path, crosswalk_path, coverage_path):
        if not path.exists():
            raise FileNotFoundError(path)

    benchmark = pd.read_parquet(benchmark_path, columns=["zone_id"])
    manifest = pd.read_csv(manifest_path, dtype={"feuillet20k": "string"})
    crosswalk = pd.read_parquet(crosswalk_path)
    coverage = pd.read_csv(coverage_path, dtype={"unit_id": "string"})

    validate_required_columns(benchmark, REQUIRED_BENCHMARK_COLUMNS, "Benchmark table")
    validate_required_columns(manifest, REQUIRED_MANIFEST_COLUMNS, "Province manifest")
    validate_required_columns(crosswalk, REQUIRED_CROSSWALK_COLUMNS, "Province crosswalk")
    validate_required_columns(coverage, REQUIRED_COVERAGE_COLUMNS, "Province coverage")

    benchmark = benchmark.copy()
    benchmark["zone_id"] = benchmark["zone_id"].map(canonicalize_tract_id)
    if (benchmark["zone_id"] == "").any():
        bad_rows = benchmark.index[benchmark["zone_id"] == ""].tolist()[:20]
        raise ScopeSelectionError(f"Benchmark contains empty/invalid zone_id rows: {bad_rows}")
    if len(benchmark) != expected_tract_count:
        raise ScopeSelectionError(
            f"Expected {expected_tract_count} benchmark rows, observed {len(benchmark)}."
        )
    if benchmark["zone_id"].duplicated().any():
        duplicates = sorted(
            benchmark.loc[benchmark["zone_id"].duplicated(keep=False), "zone_id"]
            .unique()
            .tolist()
        )
        raise ScopeSelectionError(
            f"Benchmark zone_id values are not unique: {duplicates[:20]}"
        )
    benchmark.insert(0, "benchmark_order", np.arange(1, len(benchmark) + 1))

    manifest = manifest.copy()
    manifest["feuillet20k"] = manifest["feuillet20k"].map(normalize_text)
    manifest["mhc_url"] = manifest["mhc_url"].map(normalize_text)
    manifest["mhc_filename"] = manifest["mhc_filename"].map(normalize_text)
    if manifest["feuillet20k"].duplicated().any():
        raise ScopeSelectionError("Province manifest has duplicate feuillet20k values.")
    if manifest["mhc_url"].duplicated().any():
        raise ScopeSelectionError("Province manifest has duplicate MHC URLs.")

    crosswalk = crosswalk.copy()
    crosswalk["unit_id"] = crosswalk["unit_id"].map(canonicalize_tract_id)
    crosswalk["feuillet20k"] = crosswalk["feuillet20k"].map(normalize_text)
    if (crosswalk["unit_id"] == "").any():
        raise ScopeSelectionError("Province crosswalk contains empty/invalid unit_id values.")
    if crosswalk.duplicated(["unit_id", "feuillet20k"]).any():
        raise ScopeSelectionError(
            "Province crosswalk has duplicate unit_id/feuillet20k rows."
        )

    coverage = coverage.copy()
    coverage["unit_id"] = coverage["unit_id"].map(canonicalize_tract_id)
    if (coverage["unit_id"] == "").any():
        raise ScopeSelectionError("Province coverage contains empty/invalid unit_id values.")
    if coverage["unit_id"].duplicated().any():
        raise ScopeSelectionError("Province coverage has duplicate unit_id values.")

    input_audit = {
        "benchmark_table": input_record(benchmark_path, len(benchmark)),
        "province_manifest": input_record(manifest_path, len(manifest)),
        "province_crosswalk": input_record(crosswalk_path, len(crosswalk)),
        "province_coverage": input_record(coverage_path, len(coverage)),
    }
    return benchmark, manifest, crosswalk, coverage, input_audit


def refine_to_montreal_scope(
    benchmark: pd.DataFrame,
    province_manifest: pd.DataFrame,
    province_crosswalk: pd.DataFrame,
    province_coverage: pd.DataFrame,
    temporary_raster_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    benchmark_ids = benchmark["zone_id"].tolist()
    benchmark_id_set = set(benchmark_ids)
    benchmark_order = benchmark.set_index("zone_id")["benchmark_order"]

    coverage_id_set = set(province_coverage["unit_id"])
    missing_coverage_ids = [zone_id for zone_id in benchmark_ids if zone_id not in coverage_id_set]
    if missing_coverage_ids:
        raise ScopeSelectionError(
            f"{len(missing_coverage_ids)} benchmark IDs are absent from the province "
            f"coverage table: {missing_coverage_ids[:20]}"
        )

    scoped_coverage = province_coverage.loc[
        province_coverage["unit_id"].isin(benchmark_id_set)
    ].copy()
    scoped_coverage["zone_id"] = scoped_coverage["unit_id"]
    scoped_coverage["benchmark_order"] = scoped_coverage["unit_id"].map(benchmark_order)
    if scoped_coverage["benchmark_order"].isna().any():
        raise ScopeSelectionError("Failed to assign benchmark order to coverage rows.")
    scoped_coverage["benchmark_order"] = scoped_coverage["benchmark_order"].astype(int)
    scoped_coverage = scoped_coverage.sort_values("benchmark_order", kind="stable")
    scoped_coverage = scoped_coverage.reset_index(drop=True)

    scoped_crosswalk = province_crosswalk.loc[
        province_crosswalk["unit_id"].isin(benchmark_id_set)
    ].copy()
    scoped_crosswalk["zone_id"] = scoped_crosswalk["unit_id"]
    scoped_crosswalk["benchmark_order"] = scoped_crosswalk["unit_id"].map(benchmark_order)
    if scoped_crosswalk["benchmark_order"].isna().any():
        raise ScopeSelectionError("Failed to assign benchmark order to crosswalk rows.")
    scoped_crosswalk["benchmark_order"] = scoped_crosswalk["benchmark_order"].astype(int)
    scoped_crosswalk = scoped_crosswalk.sort_values(
        ["benchmark_order", "feuillet20k"],
        kind="stable",
    ).reset_index(drop=True)

    covered_ids = set(scoped_crosswalk["unit_id"])
    expected_covered_ids = set(
        scoped_coverage.loc[
            scoped_coverage["mhc_catalog_coverage_status"] != "none",
            "unit_id",
        ]
    )
    if covered_ids != expected_covered_ids:
        missing_crosswalk = sorted(expected_covered_ids.difference(covered_ids))
        unexpected_crosswalk = sorted(covered_ids.difference(expected_covered_ids))
        raise ScopeSelectionError(
            "Coverage/crosswalk mismatch. "
            f"Missing crosswalk IDs: {missing_crosswalk[:20]}; "
            f"unexpected crosswalk IDs: {unexpected_crosswalk[:20]}."
        )

    selected_sheets = sorted(scoped_crosswalk["feuillet20k"].unique().tolist())
    province_sheet_set = set(province_manifest["feuillet20k"])
    missing_manifest_sheets = sorted(set(selected_sheets).difference(province_sheet_set))
    if missing_manifest_sheets:
        raise ScopeSelectionError(
            "Scoped crosswalk references sheets absent from the province manifest: "
            f"{missing_manifest_sheets[:20]}"
        )

    scoped_manifest = province_manifest.loc[
        province_manifest["feuillet20k"].isin(selected_sheets)
    ].copy()
    scoped_manifest = scoped_manifest.sort_values("feuillet20k", kind="stable")
    scoped_manifest = scoped_manifest.reset_index(drop=True)
    scoped_manifest["selection_order"] = np.arange(1, len(scoped_manifest) + 1)

    tract_counts = scoped_crosswalk.groupby("feuillet20k")["unit_id"].nunique()
    intersection_sums = scoped_crosswalk.groupby("feuillet20k")[
        "intersection_area_m2"
    ].sum()
    scoped_manifest["intersecting_tract_count"] = (
        scoped_manifest["feuillet20k"].map(tract_counts).astype(int)
    )
    scoped_manifest["total_intersection_area_m2"] = scoped_manifest[
        "feuillet20k"
    ].map(intersection_sums).astype(float)
    scoped_manifest["temporary_local_path"] = scoped_manifest["mhc_filename"].map(
        lambda filename: str(temporary_raster_dir / normalize_text(filename))
    )
    scoped_manifest["storage_policy"] = "temporary_delete_after_checkpoint"
    scoped_manifest["retain_raster_after_processing"] = False

    # Remove the province-wide permanent-looking path to avoid accidental use by
    # the subsequent storage-conscious processing stage.
    if "expected_local_path" in scoped_manifest.columns:
        scoped_manifest = scoped_manifest.drop(columns=["expected_local_path"])

    preferred_manifest_columns = [
        "selection_order",
        "tile_num",
        "feuillet250k",
        "feuillet20k",
        "region",
        "repertoire_url",
        "mhc_url",
        "mhc_filename",
        "temporary_local_path",
        "storage_policy",
        "retain_raster_after_processing",
        "intersecting_tract_count",
        "total_intersection_area_m2",
        "tile_area_m2",
    ]
    remaining_manifest_columns = [
        column
        for column in scoped_manifest.columns
        if column not in preferred_manifest_columns
    ]
    scoped_manifest = scoped_manifest[
        preferred_manifest_columns + remaining_manifest_columns
    ]

    preferred_crosswalk_columns = [
        "benchmark_order",
        "zone_id",
        "unit_id",
        "feuillet20k",
        "feuillet250k",
        "region",
        "tile_num",
        "mhc_url",
        "mhc_filename",
        "intersection_area_m2",
        "fraction_of_tract_area",
        "fraction_of_tile_area",
    ]
    remaining_crosswalk_columns = [
        column
        for column in scoped_crosswalk.columns
        if column not in preferred_crosswalk_columns
        and column != "expected_local_path"
    ]
    scoped_crosswalk = scoped_crosswalk[
        preferred_crosswalk_columns + remaining_crosswalk_columns
    ]

    preferred_coverage_columns = [
        "benchmark_order",
        "zone_id",
        "unit_id",
        "tract_area_m2",
        "mhc_catalog_coverage_area_m2",
        "mhc_catalog_coverage_fraction",
        "mhc_catalog_coverage_status",
        "intersecting_tile_count",
        "summed_tile_intersection_area_m2",
        "tile_overlap_area_m2",
        "intersecting_feuillet20k",
    ]
    remaining_coverage_columns = [
        column
        for column in scoped_coverage.columns
        if column not in preferred_coverage_columns
    ]
    scoped_coverage = scoped_coverage[
        [column for column in preferred_coverage_columns if column in scoped_coverage]
        + remaining_coverage_columns
    ]

    status_counts = Counter(scoped_coverage["mhc_catalog_coverage_status"])
    province_tile_count = len(province_manifest)
    selected_tile_count = len(scoped_manifest)
    removed_tile_count = province_tile_count - selected_tile_count
    reduction_fraction = (
        removed_tile_count / province_tile_count if province_tile_count else None
    )

    selection_report = {
        "scope": "montreal_ugnn_exact_benchmark_tracts",
        "benchmark_tract_count": len(benchmark),
        "province_tile_count": province_tile_count,
        "selected_tile_count": selected_tile_count,
        "removed_province_tiles": removed_tile_count,
        "tile_count_reduction_fraction": reduction_fraction,
        "crosswalk_row_count": len(scoped_crosswalk),
        "coverage_status_counts": {
            status: int(status_counts.get(status, 0))
            for status in ("full", "partial", "none")
        },
        "selected_feuillet20k": selected_sheets,
        "selected_region_counts": {
            str(key): int(value)
            for key, value in scoped_manifest["region"].value_counts().sort_index().items()
        },
        "intersecting_tile_count_summary": {
            str(key): python_scalar(value)
            for key, value in scoped_coverage["intersecting_tile_count"]
            .describe()
            .to_dict()
            .items()
        },
        "coverage_fraction_summary": {
            str(key): python_scalar(value)
            for key, value in scoped_coverage["mhc_catalog_coverage_fraction"]
            .describe()
            .to_dict()
            .items()
        },
        "storage_policy": {
            "permanent_local_geotiff_storage_required": False,
            "temporary_raster_directory": str(temporary_raster_dir),
            "maximum_concurrent_full_tiles_recommended": 1,
            "delete_tile_after_durable_checkpoint": True,
        },
    }
    return scoped_manifest, scoped_crosswalk, scoped_coverage, selection_report


def write_csv_atomic(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, path)


def write_parquet_atomic(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    table.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def write_json_atomic(payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build_audit(
    *,
    arguments: argparse.Namespace,
    input_audit: dict[str, Any],
    manifest: pd.DataFrame,
    crosswalk: pd.DataFrame,
    coverage: pd.DataFrame,
    selection_report: dict[str, Any],
    outputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected_sheet_set = set(manifest["feuillet20k"])
    crosswalk_sheet_set = set(crosswalk["feuillet20k"])
    coverage_ids = set(coverage["unit_id"])
    crosswalk_ids = set(crosswalk["unit_id"])
    covered_coverage_ids = set(
        coverage.loc[
            coverage["mhc_catalog_coverage_status"] != "none",
            "unit_id",
        ]
    )

    filename_matches_sheet = bool(
        all(
            (match := MHC_FILENAME_PATTERN.fullmatch(str(row.mhc_filename)))
            and match.group("sheet").casefold() == str(row.feuillet20k).casefold()
            for row in manifest.itertuples(index=False)
        )
    )
    direct_tiffs = bool(
        manifest["mhc_url"].map(
            lambda value: bool(DIRECT_TIFF_PATTERN.fullmatch(normalize_text(value)))
        ).all()
    )
    validations = {
        "coverage_has_one_row_per_benchmark_tract": bool(
            len(coverage) == arguments.expected_tract_count
            and not coverage["unit_id"].duplicated().any()
        ),
        "crosswalk_unique_by_unit_id_and_feuillet20k": bool(
            not crosswalk.duplicated(["unit_id", "feuillet20k"]).any()
        ),
        "manifest_unique_by_feuillet20k": bool(
            not manifest["feuillet20k"].duplicated().any()
        ),
        "manifest_mhc_urls_unique": bool(not manifest["mhc_url"].duplicated().any()),
        "manifest_temporary_paths_unique": bool(
            not manifest["temporary_local_path"].duplicated().any()
        ),
        "all_selected_tiles_referenced_by_crosswalk": bool(
            selected_sheet_set == crosswalk_sheet_set
        ),
        "crosswalk_tracts_match_covered_coverage_tracts": bool(
            crosswalk_ids == covered_coverage_ids
        ),
        "all_crosswalk_tracts_exist_in_coverage": bool(
            crosswalk_ids.issubset(coverage_ids)
        ),
        "all_mhc_urls_are_direct_tiffs": direct_tiffs,
        "mhc_filenames_match_sheet_ids": filename_matches_sheet,
        "manifest_has_no_expected_permanent_local_path": bool(
            "expected_local_path" not in manifest.columns
        ),
        "all_manifest_rows_mark_delete_after_checkpoint": bool(
            (manifest["storage_policy"] == "temporary_delete_after_checkpoint").all()
            and (~manifest["retain_raster_after_processing"].astype(bool)).all()
        ),
        "coverage_fractions_within_zero_one": bool(
            coverage["mhc_catalog_coverage_fraction"].between(0.0, 1.0).all()
        ),
    }
    status = "PASS" if all(validations.values()) else "FAIL"

    audit: dict[str, Any] = {
        "status": status,
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "parameters": {
            "expected_tract_count": arguments.expected_tract_count,
            "temporary_raster_dir": str(arguments.temporary_raster_dir),
        },
        "inputs": input_audit,
        "selection": selection_report,
        "validation": validations,
        "next_step": (
            "Process selected Montréal MHC tiles one at a time: download to "
            "temporary_local_path, validate and hash, accumulate tract-level "
            "statistics, checkpoint, then delete the raster before the next tile."
        ),
    }
    if outputs is not None:
        audit["outputs"] = outputs
    return audit


def main() -> int:
    arguments = parse_arguments()
    output_dir = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / OUTPUT_MANIFEST_FILENAME
    crosswalk_path = output_dir / OUTPUT_CROSSWALK_FILENAME
    coverage_path = output_dir / OUTPUT_COVERAGE_FILENAME
    audit_path = output_dir / OUTPUT_AUDIT_FILENAME

    try:
        (
            benchmark,
            province_manifest,
            province_crosswalk,
            province_coverage,
            input_audit,
        ) = load_inputs(
            arguments.benchmark_table,
            arguments.province_manifest,
            arguments.province_crosswalk,
            arguments.province_coverage,
            arguments.expected_tract_count,
        )
        manifest, crosswalk, coverage, selection_report = refine_to_montreal_scope(
            benchmark,
            province_manifest,
            province_crosswalk,
            province_coverage,
            arguments.temporary_raster_dir,
        )

        preliminary_audit = build_audit(
            arguments=arguments,
            input_audit=input_audit,
            manifest=manifest,
            crosswalk=crosswalk,
            coverage=coverage,
            selection_report=selection_report,
        )
        if preliminary_audit["status"] != "PASS":
            failed_checks = [
                key
                for key, value in preliminary_audit["validation"].items()
                if not value
            ]
            raise ScopeSelectionError(
                f"Pre-write validation failed: {failed_checks}"
            )

        write_csv_atomic(manifest, manifest_path)
        write_parquet_atomic(crosswalk, crosswalk_path)
        write_csv_atomic(coverage, coverage_path)

        outputs = {
            "selected_mhc_tiles_montreal_ugnn": output_record(
                manifest_path, len(manifest)
            ),
            "tract_mhc_tile_crosswalk_montreal_ugnn": output_record(
                crosswalk_path, len(crosswalk)
            ),
            "tract_mhc_coverage_montreal_ugnn": output_record(
                coverage_path, len(coverage)
            ),
        }
        final_audit = build_audit(
            arguments=arguments,
            input_audit=input_audit,
            manifest=manifest,
            crosswalk=crosswalk,
            coverage=coverage,
            selection_report=selection_report,
            outputs=outputs,
        )
        write_json_atomic(final_audit, audit_path)

        print("Montréal UGNN MHC scope selection completed.")
        print(f"Benchmark tracts: {len(coverage):,}")
        print(f"Selected MHC tiles: {len(manifest):,}")
        print(f"Tract/tile crosswalk rows: {len(crosswalk):,}")
        print(
            "Province-wide tiles excluded: "
            f"{selection_report['removed_province_tiles']:,}"
        )
        print(f"Output directory: {output_dir}")
        print(f"Audit status: {final_audit['status']}")
        return 0

    except Exception as error:
        failure_audit = {
            "status": "FAIL",
            "script": {
                "name": SCRIPT_NAME,
                "version": SCRIPT_VERSION,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            "parameters": {
                "expected_tract_count": arguments.expected_tract_count,
                "temporary_raster_dir": str(arguments.temporary_raster_dir),
            },
            "error": {
                "type": type(error).__name__,
                "message": str(error),
            },
        }
        try:
            write_json_atomic(failure_audit, audit_path)
        except Exception:
            pass
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
