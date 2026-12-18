#!/usr/bin/env python3
"""
Stage 03b — Validate exact G2/G2.1 information containment in the assembled G2.2 release.

This is a read-only regression audit. It proves that the frozen information profile
used by G2 and G2.1 is preserved inside the Stage 03 G2.2 assembly before any
Stage 04 imputation, scaling, window construction, or tensor compilation occurs.

The validator checks, at the readable-table level:

* exact 484-tract identity and ordering
* exact supervision, targets, and split assignments
* exact preservation of the 98 frozen static features and masks
* exact preservation of the 5 as-of snapshot features and masks
* exact preservation of every causally usable row from the 20-feature 311 history
* exact preservation of the frozen spatial-adjacency relation and edge attributes
* exact G2.1 compatibility views in the G2.2 feature/relation manifests
* strict superset evidence for new longitudinal, hydrology, ERA5, overflow,
  D8 surface-flow, and shared-cuvette information

The script does not mutate the sealed Stage 02, G2.1, or assembled G2.2 releases.
It writes a separate audit release under ``containment_validation/``.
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
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    import pyarrow  # type: ignore
except Exception:  # pragma: no cover - dependency diagnostic only
    pyarrow = None


SCRIPT_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"
STAGE_NAME = "03b_validate_g21_containment_in_v22"
PROFILE_NAME = "g21_information_containment_in_v22"

EXPECTED_TRACTS = 484
EXPECTED_TARGET_MONTHS = 53
EXPECTED_TARGET_ROWS = 25_652
EXPECTED_STATIC_FEATURES = 98
EXPECTED_SNAPSHOT_FEATURES = 5
EXPECTED_BASE_HISTORY_FEATURES = 20
EXPECTED_G21_CURRENT_FEATURES = 103
EXPECTED_G21_HISTORY_FEATURES = 20
EXPECTED_V22_CURRENT_ALL = 462
EXPECTED_V22_CURRENT_DEFAULT = 445
EXPECTED_V22_HISTORY_ALL = 158
EXPECTED_V22_HISTORY_DEFAULT = 137
EXPECTED_SPATIAL_EDGES = 2_300
EXPECTED_D8_EDGES = 2_138
EXPECTED_SHARED_CUVETTE_EDGES = 2_540
TARGET_NAME = "water_drainage_count"

IDENTITY_COLUMNS = (
    "zone_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
)

DEFAULT_RELEASE_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment"
)
DEFAULT_BASE_STAGE2_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/materialized/present_prediction_v0"
)
DEFAULT_BASE_MODEL_INPUT_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v0"
)
DEFAULT_V22_ASSEMBLED_ROOT = DEFAULT_RELEASE_ROOT / "assembled"
DEFAULT_OUTPUT_ROOT = DEFAULT_RELEASE_ROOT / "containment_validation"

BASE_STAGE2_INPUTS = {
    "nodes": "nodes/tract_nodes.parquet",
    "static": "features/tract_static_features.parquet",
    "static_mask": "quality/static_feature_availability_mask.parquet",
    "snapshot": "features/tract_month_snapshot_features_asof.parquet",
    "snapshot_mask": "quality/snapshot_asof_feature_availability_mask.parquet",
    "history": "history/tract_month_history.parquet",
    "history_mask": "quality/history_feature_availability_mask.parquet",
    "target": "targets/water_drainage_target.parquet",
    "splits": "splits/split_assignments.parquet",
    "supervision": "supervision/tract_month_supervision_index.parquet",
    "feature_dictionary": "metadata/feature_dictionary.csv",
    "audit": "metadata/materialization_audit.json",
    "schema": "metadata/materialization_schema.json",
}

V22_INPUTS = {
    "nodes": "nodes/tract_nodes.parquet",
    "current": "current/tract_month_current_state_all_candidates.parquet",
    "current_mask": "current/tract_month_current_observed_mask.parquet",
    "current_metadata": "current/tract_month_current_metadata.parquet",
    "history": "history/tract_month_history_context_all_candidates.parquet",
    "history_mask": "history/tract_month_history_context_observed_mask.parquet",
    "history_metadata": "history/tract_month_history_context_metadata.parquet",
    "target": "targets/water_drainage_target.parquet",
    "splits": "splits/split_assignments.parquet",
    "supervision": "supervision/tract_month_supervision_index.parquet",
    "spatial": "relations/spatial_adjacency.parquet",
    "d8": "relations/d8_surface_flow.parquet",
    "shared_cuvette": "relations/shared_cuvette.parquet",
    "feature_manifest": "metadata/feature_manifest.csv",
    "view_manifest": "metadata/feature_and_ablation_views.json",
    "relation_manifest": "metadata/relation_manifest.json",
    "source_inventory": "metadata/source_inventory.csv",
    "audit": "metadata/information_enrichment_audit.json",
    "schema": "metadata/information_enrichment_schema.json",
}

STATIC_METADATA = set(IDENTITY_COLUMNS)
SNAPSHOT_METADATA = {
    "example_id",
    *IDENTITY_COLUMNS,
    "history_cutoff_period_month",
    "prediction_origin_period_month",
    "origin_period_month",
    "target_period_month",
    "snapshot_available",
    "source_year",
    "effective_from_period_month",
    "effective_until_period_month",
}
HISTORY_METADATA = {
    *IDENTITY_COLUMNS,
    "period_month",
    "available_from_period_month",
}


class ContainmentError(RuntimeError):
    """Raised when an input contract is malformed or cannot be evaluated."""


@dataclass
class CheckRecord:
    check_id: str
    category: str
    description: str
    passed: bool
    detail: str = ""


@dataclass
class FeatureComparisonRecord:
    axis: str
    source_family: str
    old_feature_name: str
    v22_feature_name: str
    compared_row_count: int
    value_mismatch_count: int
    mask_mismatch_count: int
    maximum_absolute_difference: float | None
    exact_value_match: bool
    exact_mask_match: bool


@dataclass
class SourceRecord:
    source_id: str
    role: str
    path: str
    sha256: str
    size_bytes: int
    audit_status: str | None = None


class CheckBook:
    def __init__(self) -> None:
        self.records: list[CheckRecord] = []

    def add(
        self,
        check_id: str,
        category: str,
        description: str,
        passed: Any,
        detail: str = "",
    ) -> bool:
        status = bool(passed)
        self.records.append(
            CheckRecord(
                check_id=check_id,
                category=category,
                description=description,
                passed=status,
                detail=detail,
            )
        )
        marker = "PASS" if status else "FAIL"
        print(f"{marker} | {check_id} | {description}", flush=True)
        if detail:
            print(f"       {detail}", flush=True)
        return status

    @property
    def passed(self) -> bool:
        return bool(self.records) and all(record.passed for record in self.records)

    @property
    def failure_count(self) -> int:
        return sum(not record.passed for record in self.records)


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def resolve_repo_path(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ContainmentError(f"Unable to read JSON file {path}") from exc
    if not isinstance(payload, dict):
        raise ContainmentError(f"Expected a JSON object in {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def require_file(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ContainmentError(f"Missing or empty {label}: {path}")


def require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ContainmentError(f"{label} is missing columns: {missing}")


def require_unique(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    duplicated = frame.duplicated(list(columns), keep=False)
    if bool(duplicated.any()):
        examples = frame.loc[duplicated, list(columns)].head(20).to_dict("records")
        raise ContainmentError(
            f"{label} contains duplicate keys {tuple(columns)}. Examples: {examples}"
        )


def canonical_month_series(series: pd.Series, label: str) -> pd.Series:
    try:
        periods = pd.PeriodIndex(series.astype(str), freq="M")
    except Exception as exc:
        raise ContainmentError(f"Unable to parse monthly values in {label}") from exc
    return pd.Series(periods.astype(str), index=series.index, dtype="string")


def bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    normalized = series.astype(str).str.strip().str.casefold()
    return normalized.isin({"true", "1", "yes", "y"})


def exact_series_comparison(
    old: pd.Series,
    new: pd.Series,
    *,
    atol: float,
    rtol: float,
) -> tuple[int, float | None]:
    if len(old) != len(new):
        return max(len(old), len(new)), None

    old_numeric = pd.to_numeric(old, errors="coerce")
    new_numeric = pd.to_numeric(new, errors="coerce")
    old_non_null = old.notna()
    new_non_null = new.notna()

    numeric_compatible = (
        bool((~old_non_null | old_numeric.notna()).all())
        and bool((~new_non_null | new_numeric.notna()).all())
    )

    if numeric_compatible:
        old_array = old_numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        new_array = new_numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        equal = np.isclose(
            old_array,
            new_array,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
        mismatch_count = int(np.count_nonzero(~equal))
        both_finite = np.isfinite(old_array) & np.isfinite(new_array)
        maximum_difference = (
            float(np.max(np.abs(old_array[both_finite] - new_array[both_finite])))
            if bool(both_finite.any())
            else None
        )
        return mismatch_count, maximum_difference

    old_string = old.astype("string")
    new_string = new.astype("string")
    equal = (old_string == new_string).fillna(
        old_string.isna() & new_string.isna()
    )
    return int((~equal).sum()), None


def compare_frame_columns(
    *,
    old: pd.DataFrame,
    new: pd.DataFrame,
    key_columns: Sequence[str],
    mappings: Sequence[tuple[str, str]],
    old_mask: pd.DataFrame | None,
    new_mask: pd.DataFrame | None,
    axis: str,
    source_family: str,
    atol: float,
    rtol: float,
) -> list[FeatureComparisonRecord]:
    require_unique(old, key_columns, f"old {source_family}")
    require_unique(new, key_columns, f"new {source_family}")

    old_work = old.copy()
    new_work = new.copy()
    for column in key_columns:
        old_work[column] = old_work[column].astype(str)
        new_work[column] = new_work[column].astype(str)

    old_index = pd.MultiIndex.from_frame(old_work[list(key_columns)])
    new_index = pd.MultiIndex.from_frame(new_work[list(key_columns)])
    if set(old_index.tolist()) != set(new_index.tolist()):
        missing = sorted(set(old_index.tolist()) - set(new_index.tolist()))[:20]
        extra = sorted(set(new_index.tolist()) - set(old_index.tolist()))[:20]
        raise ContainmentError(
            f"{source_family} key mismatch. Missing in V2.2={missing}, extra={extra}"
        )

    new_work.index = new_index
    new_aligned = new_work.loc[old_index].reset_index(drop=True)
    old_aligned = old_work.reset_index(drop=True)

    old_mask_aligned: pd.DataFrame | None = None
    new_mask_aligned: pd.DataFrame | None = None
    if old_mask is not None and new_mask is not None:
        old_mask_work = old_mask.copy()
        new_mask_work = new_mask.copy()
        for column in key_columns:
            old_mask_work[column] = old_mask_work[column].astype(str)
            new_mask_work[column] = new_mask_work[column].astype(str)
        require_unique(old_mask_work, key_columns, f"old {source_family} mask")
        require_unique(new_mask_work, key_columns, f"new {source_family} mask")
        old_mask_index = pd.MultiIndex.from_frame(old_mask_work[list(key_columns)])
        new_mask_index = pd.MultiIndex.from_frame(new_mask_work[list(key_columns)])
        if set(old_mask_index.tolist()) != set(old_index.tolist()):
            raise ContainmentError(f"Old {source_family} mask keys differ from values")
        if set(new_mask_index.tolist()) != set(new_index.tolist()):
            raise ContainmentError(f"V2.2 {source_family} mask keys differ from values")
        old_mask_work.index = old_mask_index
        new_mask_work.index = new_mask_index
        old_mask_aligned = old_mask_work.loc[old_index].reset_index(drop=True)
        new_mask_aligned = new_mask_work.loc[old_index].reset_index(drop=True)

    records: list[FeatureComparisonRecord] = []
    for old_column, new_column in mappings:
        require_columns(old_aligned, (old_column,), f"old {source_family}")
        require_columns(new_aligned, (new_column,), f"V2.2 {source_family}")
        value_mismatches, maximum_difference = exact_series_comparison(
            old_aligned[old_column],
            new_aligned[new_column],
            atol=atol,
            rtol=rtol,
        )
        mask_mismatches = 0
        if old_mask_aligned is not None and new_mask_aligned is not None:
            require_columns(old_mask_aligned, (old_column,), f"old {source_family} mask")
            require_columns(new_mask_aligned, (new_column,), f"V2.2 {source_family} mask")
            old_observed = bool_series(old_mask_aligned[old_column]).to_numpy(dtype=bool)
            new_observed = bool_series(new_mask_aligned[new_column]).to_numpy(dtype=bool)
            mask_mismatches = int(np.count_nonzero(old_observed != new_observed))

        records.append(
            FeatureComparisonRecord(
                axis=axis,
                source_family=source_family,
                old_feature_name=old_column,
                v22_feature_name=new_column,
                compared_row_count=len(old_aligned),
                value_mismatch_count=value_mismatches,
                mask_mismatch_count=mask_mismatches,
                maximum_absolute_difference=maximum_difference,
                exact_value_match=value_mismatches == 0,
                exact_mask_match=mask_mismatches == 0,
            )
        )
    return records


def compare_shared_columns_exact(
    old: pd.DataFrame,
    new: pd.DataFrame,
    *,
    key_columns: Sequence[str],
    label: str,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    require_unique(old, key_columns, f"old {label}")
    require_unique(new, key_columns, f"V2.2 {label}")
    missing_columns = sorted(set(old.columns) - set(new.columns))
    if missing_columns:
        return {
            "passed": False,
            "missing_columns": missing_columns,
            "mismatched_columns": [],
            "compared_columns": 0,
        }

    old_work = old.copy()
    new_work = new.copy()
    for column in key_columns:
        old_work[column] = old_work[column].astype(str)
        new_work[column] = new_work[column].astype(str)
    old_index = pd.MultiIndex.from_frame(old_work[list(key_columns)])
    new_index = pd.MultiIndex.from_frame(new_work[list(key_columns)])
    if set(old_index.tolist()) != set(new_index.tolist()):
        return {
            "passed": False,
            "missing_columns": [],
            "mismatched_columns": ["<key_set>"],
            "compared_columns": 0,
        }
    new_work.index = new_index
    new_aligned = new_work.loc[old_index].reset_index(drop=True)
    old_aligned = old_work.reset_index(drop=True)

    mismatched_columns: list[str] = []
    mismatch_counts: dict[str, int] = {}
    maximum_differences: dict[str, float | None] = {}
    for column in old.columns:
        if column in key_columns:
            continue
        mismatch_count, maximum_difference = exact_series_comparison(
            old_aligned[column],
            new_aligned[column],
            atol=atol,
            rtol=rtol,
        )
        if mismatch_count:
            mismatched_columns.append(column)
            mismatch_counts[column] = mismatch_count
            maximum_differences[column] = maximum_difference
    return {
        "passed": not mismatched_columns,
        "missing_columns": [],
        "mismatched_columns": mismatched_columns,
        "mismatch_counts": mismatch_counts,
        "maximum_absolute_differences": maximum_differences,
        "compared_columns": len(old.columns) - len(key_columns),
    }


def records_from_audit_outputs(
    audit: Mapping[str, Any], release_root: Path
) -> dict[str, Mapping[str, Any]]:
    outputs = audit.get("outputs")
    if not isinstance(outputs, Mapping):
        raise ContainmentError("Audit outputs must be an object")
    records: dict[str, Mapping[str, Any]] = {}
    root_name = release_root.name
    marker = f"/{root_name}/"
    for key, value in outputs.items():
        if not isinstance(value, Mapping):
            continue
        raw_path = value.get("relative_path") or value.get("path") or key
        if not isinstance(raw_path, str):
            continue
        normalized = raw_path.replace("\\", "/")
        if marker in normalized:
            relpath = normalized.split(marker, 1)[1]
        else:
            path = Path(normalized)
            if path.is_absolute():
                try:
                    relpath = path.relative_to(release_root).as_posix()
                except ValueError:
                    continue
            else:
                relpath = path.as_posix()
        records[relpath] = value
    return records


def verify_audited_files(
    *,
    release_root: Path,
    audit_path: Path,
    required_relpaths: Sequence[str],
    label: str,
) -> tuple[dict[str, Any], list[SourceRecord]]:
    require_file(audit_path, f"{label} audit")
    audit = read_json(audit_path)
    if audit.get("status") != "PASS":
        raise ContainmentError(
            f"{label} audit status must be PASS, observed {audit.get('status')!r}"
        )
    records = records_from_audit_outputs(audit, release_root)
    sources: list[SourceRecord] = []
    for relpath in required_relpaths:
        path = release_root / relpath
        require_file(path, f"{label} output {relpath}")
        record = records.get(relpath)
        if record is None:
            raise ContainmentError(f"{label} audit does not record {relpath}")
        expected_hash = record.get("sha256")
        observed_hash = sha256_file(path)
        if expected_hash != observed_hash:
            raise ContainmentError(
                f"{label} hash mismatch for {relpath}: observed {observed_hash}, "
                f"expected {expected_hash}"
            )
        sources.append(
            SourceRecord(
                source_id=f"{label}_{relpath}",
                role=label,
                path=relpath,
                sha256=observed_hash,
                size_bytes=path.stat().st_size,
                audit_status="PASS",
            )
        )
    sources.append(
        SourceRecord(
            source_id=f"{label}_audit",
            role=f"{label}_contract",
            path=audit_path.name,
            sha256=sha256_file(audit_path),
            size_bytes=audit_path.stat().st_size,
            audit_status="PASS",
        )
    )
    return audit, sources


def infer_old_feature_axes(tables: Mapping[str, pd.DataFrame]) -> dict[str, list[str]]:
    static_features = [
        column for column in tables["static"].columns if column not in STATIC_METADATA
    ]
    snapshot_features = [
        column for column in tables["snapshot"].columns if column not in SNAPSHOT_METADATA
    ]
    history_features = [
        column for column in tables["history"].columns if column not in HISTORY_METADATA
    ]
    return {
        "static": static_features,
        "snapshot": snapshot_features,
        "history": history_features,
    }


def relation_endpoint_columns(frame: pd.DataFrame) -> tuple[str, str]:
    source = next(
        (
            column
            for column in (
                "source_node_index",
                "source_benchmark_tract_index",
                "source_index",
            )
            if column in frame.columns
        ),
        None,
    )
    target = next(
        (
            column
            for column in (
                "target_node_index",
                "target_benchmark_tract_index",
                "target_index",
            )
            if column in frame.columns
        ),
        None,
    )
    if source is None or target is None:
        raise ContainmentError(
            f"Unable to identify relation endpoints from columns {list(frame.columns)}"
        )
    return source, target


def normalize_spatial_relation(frame: pd.DataFrame) -> pd.DataFrame:
    source_column, target_column = relation_endpoint_columns(frame)
    work = frame.copy()
    work["source_node_index"] = pd.to_numeric(
        work[source_column], errors="raise"
    ).astype("int64")
    work["target_node_index"] = pd.to_numeric(
        work[target_column], errors="raise"
    ).astype("int64")
    standard = ["source_node_index", "target_node_index"]
    preferred = [
        "source_zone_id",
        "target_zone_id",
        "semantic_edge_weight",
        "shared_boundary_m",
        "centroid_distance_m",
        "stable_relation_id",
        "relation_index",
        "relation_name",
    ]
    columns = standard + [column for column in preferred if column in work.columns]
    result = work[columns].copy()
    return result.sort_values(
        ["target_node_index", "source_node_index"], kind="stable"
    ).reset_index(drop=True)


def find_and_verify_old_spatial_relation(
    model_input_root: Path,
) -> tuple[Path, dict[str, Any], list[SourceRecord]]:
    audit_path = model_input_root / "metadata/training_input_audit.json"
    require_file(audit_path, "frozen G2.1 training-input audit")
    audit = read_json(audit_path)
    if audit.get("status") != "PASS":
        raise ContainmentError("Frozen G2.1 training-input audit is not PASS")
    candidates = sorted(
        path
        for path in (model_input_root / "relations").rglob("*.parquet")
        if "spatial" in path.name.casefold()
        and "adjacency" in path.name.casefold()
    )
    if len(candidates) != 1:
        raise ContainmentError(
            "Expected exactly one frozen spatial-adjacency Parquet, observed "
            f"{len(candidates)}: {candidates}"
        )
    relation_path = candidates[0]
    relpath = relation_path.relative_to(model_input_root).as_posix()
    records = records_from_audit_outputs(audit, model_input_root)
    record = records.get(relpath)
    if record is None:
        raise ContainmentError(
            f"Frozen G2.1 training-input audit does not record {relpath}"
        )
    expected_hash = record.get("sha256")
    observed_hash = sha256_file(relation_path)
    if expected_hash != observed_hash:
        raise ContainmentError(
            f"Frozen spatial relation hash mismatch: {observed_hash} != {expected_hash}"
        )
    sources = [
        SourceRecord(
            source_id="frozen_g21_spatial_adjacency",
            role="frozen_g21_relation",
            path=relpath,
            sha256=observed_hash,
            size_bytes=relation_path.stat().st_size,
            audit_status="PASS",
        ),
        SourceRecord(
            source_id="frozen_g21_training_input_audit",
            role="frozen_g21_relation_contract",
            path="metadata/training_input_audit.json",
            sha256=sha256_file(audit_path),
            size_bytes=audit_path.stat().st_size,
            audit_status="PASS",
        ),
    ]
    return relation_path, audit, sources


def build_report(
    *,
    status: str,
    checks: CheckBook,
    feature_records: Sequence[FeatureComparisonRecord],
    counts: Mapping[str, Any],
    output_paths: Mapping[str, str],
) -> str:
    failures = [record for record in checks.records if not record.passed]
    lines = [
        f"# Stage 03b — {PROFILE_NAME}",
        "",
        "## Status",
        "",
        status,
        "",
        "## Question answered",
        "",
        "Does the assembled G2.2 release preserve the complete model-information "
        "profile used by G2 and G2.1, while adding new information without replacing "
        "the old channels?",
        "",
        "## Summary",
        "",
        f"- Checks: {len(checks.records)}",
        f"- Failed checks: {len(failures)}",
        f"- Feature channels compared exactly: {len(feature_records)}",
        f"- Static channels: {counts.get('static_feature_count')}",
        f"- Snapshot channels: {counts.get('snapshot_feature_count')}",
        f"- Causally usable 311 history channels: {counts.get('history_feature_count')}",
        f"- G2.1 current view: {counts.get('g21_current_feature_count')}",
        f"- G2.2 default current view: {counts.get('v22_current_default_feature_count')}",
        f"- G2.1 history view: {counts.get('g21_history_feature_count')}",
        f"- G2.2 default history view: {counts.get('v22_history_default_feature_count')}",
        "",
        "## Interpretation",
        "",
        "This audit operates before Stage 04. It compares readable source values, "
        "availability masks, causal month mappings, targets, splits, and spatial edges. "
        "It does not compare standardized tensors because those do not exist until "
        "Stage 04.",
        "",
    ]
    if failures:
        lines.extend(["## Failed checks", ""])
        for failure in failures:
            lines.append(
                f"- `{failure.check_id}` — {failure.description}: {failure.detail}"
            )
        lines.append("")
    lines.extend(
        [
            "## Outputs",
            "",
            *[f"- `{name}`: `{path}`" for name, path in output_paths.items()],
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    if args.absolute_tolerance < 0 or args.relative_tolerance < 0:
        raise ContainmentError("Comparison tolerances cannot be negative")
    if pyarrow is None:
        raise ContainmentError(
            "Stage 03b requires pyarrow for Parquet reads. Run it with the project "
            "virtual environment used for the preceding data stages."
        )

    repo_root = args.repo_root.resolve()
    stage2_root = resolve_repo_path(repo_root, args.base_stage2_dir)
    model_input_root = resolve_repo_path(repo_root, args.base_model_input_dir)
    v22_root = resolve_repo_path(repo_root, args.v22_assembled_dir)
    output_root = resolve_repo_path(repo_root, args.output_dir)

    checks = CheckBook()
    sources: list[SourceRecord] = []
    feature_records: list[FeatureComparisonRecord] = []

    print("Verifying frozen G2/G2.1 materialization hashes", flush=True)
    stage2_required = [
        relpath
        for key, relpath in BASE_STAGE2_INPUTS.items()
        if key not in {"audit", "schema"}
    ]
    stage2_audit, stage2_sources = verify_audited_files(
        release_root=stage2_root,
        audit_path=stage2_root / BASE_STAGE2_INPUTS["audit"],
        required_relpaths=stage2_required,
        label="frozen_g21_stage2",
    )
    sources.extend(stage2_sources)
    checks.add(
        "source.g21_stage2_audit_pass",
        "source_integrity",
        "Frozen G2/G2.1 materialization audit is PASS and all required hashes match",
        stage2_audit.get("status") == "PASS",
    )

    print("Verifying assembled G2.2 hashes", flush=True)
    v22_required = [
        relpath
        for key, relpath in V22_INPUTS.items()
        if key not in {"audit", "schema"}
    ]
    v22_audit, v22_sources = verify_audited_files(
        release_root=v22_root,
        audit_path=v22_root / V22_INPUTS["audit"],
        required_relpaths=v22_required,
        label="assembled_v22",
    )
    sources.extend(v22_sources)
    checks.add(
        "source.v22_audit_pass",
        "source_integrity",
        "Assembled G2.2 audit is PASS and all required hashes match",
        v22_audit.get("status") == "PASS",
    )

    old_spatial_path, old_training_audit, spatial_sources = (
        find_and_verify_old_spatial_relation(model_input_root)
    )
    sources.extend(spatial_sources)
    checks.add(
        "source.g21_spatial_hash_pass",
        "source_integrity",
        "Frozen G2.1 spatial-adjacency relation matches its training-input audit",
        old_training_audit.get("status") == "PASS",
    )

    print("Loading frozen G2/G2.1 and assembled G2.2 tables", flush=True)
    old = {
        key: (
            pd.read_csv(stage2_root / relpath)
            if relpath.endswith(".csv")
            else pd.read_parquet(stage2_root / relpath)
        )
        for key, relpath in BASE_STAGE2_INPUTS.items()
        if key not in {"audit", "schema"}
    }
    new = {
        key: (
            pd.read_csv(v22_root / relpath)
            if relpath.endswith(".csv")
            else pd.read_parquet(v22_root / relpath)
        )
        for key, relpath in V22_INPUTS.items()
        if key
        not in {
            "audit",
            "schema",
            "view_manifest",
            "relation_manifest",
        }
    }
    views = read_json(v22_root / V22_INPUTS["view_manifest"])
    relation_manifest = read_json(v22_root / V22_INPUTS["relation_manifest"])
    v22_schema = read_json(v22_root / V22_INPUTS["schema"])

    axes = infer_old_feature_axes(old)
    checks.add(
        "axis.static_count",
        "feature_axis",
        "Frozen G2/G2.1 static axis contains exactly 98 channels",
        len(axes["static"]) == EXPECTED_STATIC_FEATURES,
        f"observed={len(axes['static'])}",
    )
    checks.add(
        "axis.snapshot_count",
        "feature_axis",
        "Frozen G2/G2.1 snapshot axis contains exactly 5 channels",
        len(axes["snapshot"]) == EXPECTED_SNAPSHOT_FEATURES,
        f"observed={len(axes['snapshot'])}",
    )
    checks.add(
        "axis.history_count",
        "feature_axis",
        "Frozen G2/G2.1 history axis contains exactly 20 channels",
        len(axes["history"]) == EXPECTED_BASE_HISTORY_FEATURES,
        f"observed={len(axes['history'])}",
    )

    print("Comparing node, supervision, target, and split contracts", flush=True)
    node_result = compare_shared_columns_exact(
        old["nodes"],
        new["nodes"],
        key_columns=("zone_id",),
        label="tract nodes",
        atol=args.absolute_tolerance,
        rtol=args.relative_tolerance,
    )
    checks.add(
        "identity.nodes_exact",
        "identity",
        "Every frozen G2/G2.1 node column and value is preserved in G2.2",
        node_result["passed"],
        json.dumps(node_result, default=str),
    )
    checks.add(
        "identity.node_order",
        "identity",
        "G2.2 node order is exactly benchmark_tract_index 0 through 483",
        len(new["nodes"]) == EXPECTED_TRACTS
        and pd.to_numeric(
            new["nodes"]["benchmark_tract_index"], errors="raise"
        ).astype(int).tolist()
        == list(range(EXPECTED_TRACTS)),
    )

    supervision_result = compare_shared_columns_exact(
        old["supervision"],
        new["supervision"],
        key_columns=("example_id",),
        label="supervision",
        atol=args.absolute_tolerance,
        rtol=args.relative_tolerance,
    )
    checks.add(
        "supervision.old_columns_exact",
        "supervision",
        "Every frozen supervision column and value is preserved in G2.2",
        supervision_result["passed"],
        json.dumps(supervision_result, default=str),
    )
    checks.add(
        "supervision.row_count",
        "supervision",
        "G2.2 retains exactly 25,652 examples across 53 target months",
        len(new["supervision"]) == EXPECTED_TARGET_ROWS
        and new["supervision"]["target_period_month"].nunique()
        == EXPECTED_TARGET_MONTHS,
    )

    target_result = compare_shared_columns_exact(
        old["target"],
        new["target"],
        key_columns=("zone_id", "period_month"),
        label="targets",
        atol=args.absolute_tolerance,
        rtol=args.relative_tolerance,
    )
    checks.add(
        "target.exact",
        "target",
        "All frozen targets and target-side diagnostic columns are unchanged",
        target_result["passed"],
        json.dumps(target_result, default=str),
    )

    split_result = compare_shared_columns_exact(
        old["splits"],
        new["splits"],
        key_columns=("zone_id", "period_month"),
        label="splits",
        atol=args.absolute_tolerance,
        rtol=args.relative_tolerance,
    )
    checks.add(
        "splits.exact",
        "split",
        "All temporal, random-debug, spatial-block, and magnitude assignments are unchanged",
        split_result["passed"],
        json.dumps(split_result, default=str),
    )

    print("Comparing the 98 static channels and masks", flush=True)
    current_identity = new["current"][["example_id", "zone_id", "benchmark_tract_index"]].copy()
    expected_static = current_identity.merge(
        old["static"][["zone_id", "benchmark_tract_index", *axes["static"]]],
        on=["zone_id", "benchmark_tract_index"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    expected_static_mask = current_identity.merge(
        old["static_mask"][["zone_id", "benchmark_tract_index", *axes["static"]]],
        on=["zone_id", "benchmark_tract_index"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    static_mappings = [
        (feature, f"base_static__{feature}") for feature in axes["static"]
    ]
    static_records = compare_frame_columns(
        old=expected_static,
        new=new["current"],
        key_columns=("example_id",),
        mappings=static_mappings,
        old_mask=expected_static_mask,
        new_mask=new["current_mask"],
        axis="current",
        source_family="base_static",
        atol=args.absolute_tolerance,
        rtol=args.relative_tolerance,
    )
    feature_records.extend(static_records)
    checks.add(
        "features.static_values_exact",
        "feature_values",
        "All 98 static values are reproduced exactly for every G2.2 example",
        all(record.exact_value_match for record in static_records),
        f"mismatched_channels={sum(not record.exact_value_match for record in static_records)}",
    )
    checks.add(
        "features.static_masks_exact",
        "feature_masks",
        "All 98 static availability masks are reproduced exactly",
        all(record.exact_mask_match for record in static_records),
        f"mismatched_channels={sum(not record.exact_mask_match for record in static_records)}",
    )

    print("Comparing the 5 as-of snapshot channels and masks", flush=True)
    snapshot_mappings = [
        (feature, f"base_snapshot__{feature}") for feature in axes["snapshot"]
    ]
    snapshot_records = compare_frame_columns(
        old=old["snapshot"],
        new=new["current"],
        key_columns=("example_id",),
        mappings=snapshot_mappings,
        old_mask=old["snapshot_mask"],
        new_mask=new["current_mask"],
        axis="current",
        source_family="base_snapshot",
        atol=args.absolute_tolerance,
        rtol=args.relative_tolerance,
    )
    feature_records.extend(snapshot_records)
    checks.add(
        "features.snapshot_values_exact",
        "feature_values",
        "All 5 as-of snapshot values are reproduced exactly",
        all(record.exact_value_match for record in snapshot_records),
        f"mismatched_channels={sum(not record.exact_value_match for record in snapshot_records)}",
    )
    checks.add(
        "features.snapshot_masks_exact",
        "feature_masks",
        "All 5 snapshot availability masks are reproduced exactly",
        all(record.exact_mask_match for record in snapshot_records),
        f"mismatched_channels={sum(not record.exact_mask_match for record in snapshot_records)}",
    )
    if "snapshot_available" in old["snapshot"].columns:
        snapshot_available_result = compare_shared_columns_exact(
            old["snapshot"][["example_id", "snapshot_available"]],
            new["supervision"][["example_id", "snapshot_available"]],
            key_columns=("example_id",),
            label="snapshot row availability",
            atol=0.0,
            rtol=0.0,
        )
        checks.add(
            "features.snapshot_row_availability_exact",
            "feature_masks",
            "Snapshot row-availability indicator is preserved",
            snapshot_available_result["passed"],
            json.dumps(snapshot_available_result, default=str),
        )

    print("Comparing all causally usable 311 history rows and masks", flush=True)
    old_history = old["history"].copy()
    old_history_mask = old["history_mask"].copy()
    old_history["period_month"] = canonical_month_series(
        old_history["period_month"], "old history period_month"
    )
    old_history["available_from_period_month"] = canonical_month_series(
        old_history["available_from_period_month"],
        "old history available_from_period_month",
    )
    old_history_mask["period_month"] = canonical_month_series(
        old_history_mask["period_month"], "old history mask period_month"
    )

    new_history_metadata = new["history_metadata"].copy()
    new_history_metadata["context_period_month"] = canonical_month_series(
        new_history_metadata["context_period_month"], "V2.2 context month"
    )
    available_base = bool_series(
        new_history_metadata["base_311_row_available"]
    ) & new_history_metadata["base_311_source_period_month"].notna()
    mapped_metadata = new_history_metadata.loc[
        available_base,
        [
            "zone_id",
            "context_period_month",
            "base_311_source_period_month",
            "base_311_available_from_period_month",
        ],
    ].copy()
    mapped_metadata["period_month"] = canonical_month_series(
        mapped_metadata["base_311_source_period_month"],
        "V2.2 base 311 source month",
    )
    mapped_metadata["available_from_period_month"] = canonical_month_series(
        mapped_metadata["base_311_available_from_period_month"],
        "V2.2 base 311 availability month",
    )

    available_contexts = set(
        new_history_metadata["context_period_month"].astype(str)
    )
    expected_old_history = old_history[
        old_history["available_from_period_month"].astype(str).isin(
            available_contexts
        )
    ].copy()
    expected_old_history_mask = old_history_mask.merge(
        expected_old_history[["zone_id", "period_month"]],
        on=["zone_id", "period_month"],
        how="inner",
        validate="one_to_one",
    )

    new_history_keys = new["history"][["zone_id", "context_period_month"]].copy()
    new_history_selected = mapped_metadata.merge(
        new["history"][[
            "zone_id",
            "context_period_month",
            *[f"history311__{feature}" for feature in axes["history"]],
        ]],
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
    )
    new_history_mask_selected = mapped_metadata.merge(
        new["history_mask"][[
            "zone_id",
            "context_period_month",
            *[f"history311__{feature}" for feature in axes["history"]],
        ]],
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
    )

    history_mappings = [
        (feature, f"history311__{feature}") for feature in axes["history"]
    ]
    history_records = compare_frame_columns(
        old=expected_old_history,
        new=new_history_selected,
        key_columns=("zone_id", "period_month"),
        mappings=history_mappings,
        old_mask=expected_old_history_mask,
        new_mask=new_history_mask_selected,
        axis="history",
        source_family="base_311",
        atol=args.absolute_tolerance,
        rtol=args.relative_tolerance,
    )
    feature_records.extend(history_records)
    checks.add(
        "features.history_values_exact",
        "feature_values",
        "All causally usable 311 history values are reproduced exactly",
        all(record.exact_value_match for record in history_records),
        f"rows={len(expected_old_history)}, mismatched_channels={sum(not record.exact_value_match for record in history_records)}",
    )
    checks.add(
        "features.history_masks_exact",
        "feature_masks",
        "All causally usable 311 history masks are reproduced exactly",
        all(record.exact_mask_match for record in history_records),
        f"rows={len(expected_old_history_mask)}, mismatched_channels={sum(not record.exact_mask_match for record in history_records)}",
    )

    old_availability = expected_old_history[
        ["zone_id", "period_month", "available_from_period_month"]
    ].copy()
    new_availability = new_history_selected[
        ["zone_id", "period_month", "available_from_period_month"]
    ].copy()
    availability_result = compare_shared_columns_exact(
        old_availability,
        new_availability,
        key_columns=("zone_id", "period_month"),
        label="311 availability months",
        atol=0.0,
        rtol=0.0,
    )
    checks.add(
        "history.availability_exact",
        "causality",
        "The old 311 available-from month is preserved exactly",
        availability_result["passed"],
        json.dumps(availability_result, default=str),
    )

    max_origin = max(
        pd.Period(str(value), freq="M")
        for value in new["supervision"]["prediction_origin_period_month"].unique()
    )
    max_cutoff = max(
        pd.Period(str(value), freq="M")
        for value in new["supervision"]["history_cutoff_period_month"].unique()
    )
    source_periods = pd.PeriodIndex(old_history["period_month"].astype(str), freq="M")
    availability_periods = pd.PeriodIndex(
        old_history["available_from_period_month"].astype(str), freq="M"
    )
    usable_by_any_graph = (
        source_periods <= max_cutoff
    ) & (
        availability_periods <= max_origin
    )
    expected_usable_keys = set(
        zip(
            old_history.loc[usable_by_any_graph, "zone_id"].astype(str),
            old_history.loc[usable_by_any_graph, "period_month"].astype(str),
        )
    )
    mapped_keys = set(
        zip(
            mapped_metadata["zone_id"].astype(str),
            mapped_metadata["period_month"].astype(str),
        )
    )
    checks.add(
        "history.all_usable_rows_present",
        "causality",
        "Every old 311 row usable by at least one current graph is present in G2.2",
        expected_usable_keys == mapped_keys,
        f"expected={len(expected_usable_keys)}, mapped={len(mapped_keys)}",
    )
    excluded_rows = len(old_history) - int(np.count_nonzero(usable_by_any_graph))
    checks.add(
        "history.excluded_rows_are_future_only",
        "causality",
        "Old 311 rows omitted from the context calendar are unavailable to every retained target graph",
        all(not value for value in usable_by_any_graph[~usable_by_any_graph]),
        f"intentionally_unusable_rows={excluded_rows}",
    )

    unavailable_metadata = new_history_metadata.loc[~available_base]
    unavailable_keys = unavailable_metadata[["zone_id", "context_period_month"]].copy()
    if len(unavailable_keys):
        unavailable_values = unavailable_keys.merge(
            new["history"][[
                "zone_id",
                "context_period_month",
                *[f"history311__{feature}" for feature in axes["history"]],
            ]],
            on=["zone_id", "context_period_month"],
            how="left",
            validate="one_to_one",
        )
        unavailable_masks = unavailable_keys.merge(
            new["history_mask"][[
                "zone_id",
                "context_period_month",
                *[f"history311__{feature}" for feature in axes["history"]],
            ]],
            on=["zone_id", "context_period_month"],
            how="left",
            validate="one_to_one",
        )
        unavailable_feature_names = [
            f"history311__{feature}" for feature in axes["history"]
        ]
        unavailable_numeric = unavailable_values[unavailable_feature_names].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float64, na_value=np.nan)
        unavailable_mask_array = unavailable_masks[
            unavailable_feature_names
        ].fillna(False).astype(bool).to_numpy(dtype=bool)
        checks.add(
            "history.unavailable_contexts_are_masked",
            "causality",
            "Contexts without an old 311 row contain no finite 311 values and all masks are false",
            not np.isfinite(unavailable_numeric).any()
            and not unavailable_mask_array.any(),
            f"unavailable_context_rows={len(unavailable_keys)}",
        )

    print("Comparing the frozen spatial-adjacency relation", flush=True)
    old_spatial = normalize_spatial_relation(pd.read_parquet(old_spatial_path))
    new_spatial = normalize_spatial_relation(new["spatial"])
    old_spatial_pairs = set(
        zip(
            old_spatial["source_node_index"].astype(int),
            old_spatial["target_node_index"].astype(int),
        )
    )
    new_spatial_pairs = set(
        zip(
            new_spatial["source_node_index"].astype(int),
            new_spatial["target_node_index"].astype(int),
        )
    )
    checks.add(
        "relation.spatial_pairs_exact",
        "relation",
        "G2.2 preserves the exact frozen spatial-adjacency directed edge set",
        old_spatial_pairs == new_spatial_pairs,
        f"old={len(old_spatial_pairs)}, new={len(new_spatial_pairs)}",
    )
    spatial_shared_columns = [
        column
        for column in (
            "semantic_edge_weight",
            "shared_boundary_m",
            "centroid_distance_m",
        )
        if column in old_spatial.columns and column in new_spatial.columns
    ]
    spatial_attribute_result = compare_shared_columns_exact(
        old_spatial[[
            "source_node_index",
            "target_node_index",
            *spatial_shared_columns,
        ]],
        new_spatial[[
            "source_node_index",
            "target_node_index",
            *spatial_shared_columns,
        ]],
        key_columns=("source_node_index", "target_node_index"),
        label="spatial relation attributes",
        atol=args.absolute_tolerance,
        rtol=args.relative_tolerance,
    )
    checks.add(
        "relation.spatial_attributes_exact",
        "relation",
        "G2.2 preserves all shared frozen spatial edge attributes exactly",
        spatial_attribute_result["passed"],
        json.dumps(spatial_attribute_result, default=str),
    )
    checks.add(
        "relation.spatial_edge_count",
        "relation",
        "Frozen and G2.2 spatial relations both contain 2,300 directed edges",
        len(old_spatial) == len(new_spatial) == EXPECTED_SPATIAL_EDGES,
    )

    print("Validating compatibility views and strict-superset additions", flush=True)
    expected_current_view = [
        *[f"base_static__{feature}" for feature in axes["static"]],
        *[f"base_snapshot__{feature}" for feature in axes["snapshot"]],
    ]
    expected_history_view = [
        f"history311__{feature}" for feature in axes["history"]
    ]
    current_views = views.get("current_views", {})
    history_views = views.get("history_views", {})
    relation_views = views.get("relation_views", {})
    experiments = views.get("experiments", {})

    observed_g21_current = current_views.get("g21_baseline_current", {}).get(
        "features", []
    )
    observed_g21_history = history_views.get("baseline_311", {}).get(
        "features", []
    )
    observed_spatial_only = relation_views.get("spatial_only", [])
    checks.add(
        "views.g21_current_exact",
        "view_manifest",
        "The G2.1 current compatibility view is exactly the old 98+5 feature axis",
        observed_g21_current == expected_current_view,
        f"expected={len(expected_current_view)}, observed={len(observed_g21_current)}",
    )
    checks.add(
        "views.g21_history_exact",
        "view_manifest",
        "The G2.1 history compatibility view is exactly the old 20-feature axis",
        observed_g21_history == expected_history_view,
        f"expected={len(expected_history_view)}, observed={len(observed_g21_history)}",
    )
    checks.add(
        "views.g21_relation_exact",
        "view_manifest",
        "The G2.1 relation compatibility view contains spatial adjacency only",
        observed_spatial_only == ["spatial_adjacency"],
        f"observed={observed_spatial_only}",
    )
    expected_experiment = {
        "current_view": "g21_baseline_current",
        "history_view": "baseline_311",
        "relation_view": "spatial_only",
    }
    experiment = experiments.get("g21_information_profile", {})
    experiment_matches = all(
        experiment.get(key) == value for key, value in expected_experiment.items()
    )
    checks.add(
        "views.g21_experiment_resolves_exactly",
        "view_manifest",
        "The named G2.1 experiment resolves to the exact compatibility views",
        experiment_matches,
        f"observed={experiment}",
    )

    full_current = current_views.get("g22_current_full", {}).get("features", [])
    all_current = current_views.get("g22_current_all_candidates", {}).get(
        "features", []
    )
    full_history = history_views.get("full_311_era5_overflow", {}).get(
        "features", []
    )
    all_history = history_views.get("all_history_candidates", {}).get(
        "features", []
    )
    full_relations = relation_views.get("full_multi_relation", [])
    checks.add(
        "superset.current_default",
        "strict_superset",
        "The default G2.2 current view strictly contains the complete G2.1 current view",
        set(expected_current_view).issubset(full_current)
        and len(full_current) == EXPECTED_V22_CURRENT_DEFAULT
        and len(full_current) > len(expected_current_view),
        f"g21={len(expected_current_view)}, g22={len(full_current)}",
    )
    checks.add(
        "superset.current_all_candidates",
        "strict_superset",
        "The all-candidate G2.2 current view strictly contains the G2.1 current view",
        set(expected_current_view).issubset(all_current)
        and len(all_current) == EXPECTED_V22_CURRENT_ALL,
        f"g21={len(expected_current_view)}, g22_all={len(all_current)}",
    )
    checks.add(
        "superset.history_default",
        "strict_superset",
        "The default G2.2 history view strictly contains the complete G2.1 history view",
        set(expected_history_view).issubset(full_history)
        and len(full_history) == EXPECTED_V22_HISTORY_DEFAULT
        and len(full_history) > len(expected_history_view),
        f"g21={len(expected_history_view)}, g22={len(full_history)}",
    )
    checks.add(
        "superset.history_all_candidates",
        "strict_superset",
        "The all-candidate G2.2 history view strictly contains the G2.1 history view",
        set(expected_history_view).issubset(all_history)
        and len(all_history) == EXPECTED_V22_HISTORY_ALL,
        f"g21={len(expected_history_view)}, g22_all={len(all_history)}",
    )
    checks.add(
        "superset.relations",
        "strict_superset",
        "The full G2.2 relation view preserves spatial adjacency and adds D8 and shared cuvette",
        full_relations
        == ["spatial_adjacency", "d8_surface_flow", "shared_cuvette"],
        f"observed={full_relations}",
    )
    checks.add(
        "superset.new_relation_edge_counts",
        "strict_superset",
        "G2.2 adds the sealed D8 and shared-cuvette relations with expected edge counts",
        len(new["d8"]) == EXPECTED_D8_EDGES
        and len(new["shared_cuvette"]) == EXPECTED_SHARED_CUVETTE_EDGES,
        f"d8={len(new['d8'])}, shared_cuvette={len(new['shared_cuvette'])}",
    )

    feature_manifest = new["feature_manifest"].copy()
    require_columns(
        feature_manifest,
        (
            "output_feature_name",
            "axis",
            "source_family",
            "source_column",
            "default_model_input",
        ),
        "G2.2 feature manifest",
    )
    checks.add(
        "manifest.row_count",
        "feature_manifest",
        "Feature manifest records all 462 current and 158 history candidates",
        len(feature_manifest)
        == EXPECTED_V22_CURRENT_ALL + EXPECTED_V22_HISTORY_ALL,
        f"observed={len(feature_manifest)}",
    )
    checks.add(
        "manifest.feature_names_unique_by_axis",
        "feature_manifest",
        "Feature manifest names are unique within each model axis",
        not feature_manifest.duplicated(["axis", "output_feature_name"]).any(),
    )
    default_flags = bool_series(feature_manifest["default_model_input"])
    current_default_count = int(
        default_flags[feature_manifest["axis"].astype(str).eq("current")].sum()
    )
    history_default_count = int(
        default_flags[feature_manifest["axis"].astype(str).eq("history")].sum()
    )
    checks.add(
        "manifest.default_counts",
        "feature_manifest",
        "Feature manifest declares exactly 445 current and 137 history defaults",
        current_default_count == EXPECTED_V22_CURRENT_DEFAULT
        and history_default_count == EXPECTED_V22_HISTORY_DEFAULT,
        f"current={current_default_count}, history={history_default_count}",
    )
    old_manifest_names = set(expected_current_view + expected_history_view)
    old_manifest_rows = feature_manifest[
        feature_manifest["output_feature_name"].astype(str).isin(old_manifest_names)
    ]
    checks.add(
        "manifest.old_features_all_present_and_default",
        "feature_manifest",
        "Every G2/G2.1 feature is present exactly once and remains default-enabled",
        len(old_manifest_rows) == len(old_manifest_names)
        and bool(bool_series(old_manifest_rows["default_model_input"]).all()),
        f"expected={len(old_manifest_names)}, observed={len(old_manifest_rows)}",
    )
    checks.add(
        "manifest.target_absent",
        "leakage",
        "The target is absent from every G2.2 feature axis and view",
        TARGET_NAME not in set(feature_manifest["output_feature_name"].astype(str))
        and TARGET_NAME not in set(all_current)
        and TARGET_NAME not in set(all_history),
    )

    relation_items = {
        item.get("relation_name"): item
        for item in relation_manifest.get("relations", [])
        if isinstance(item, Mapping)
    }
    checks.add(
        "manifest.relations_complete",
        "relation_manifest",
        "Relation manifest records spatial, D8, and shared-cuvette relations",
        set(relation_items)
        == {"spatial_adjacency", "d8_surface_flow", "shared_cuvette"},
        f"observed={sorted(relation_items)}",
    )

    dimensions = v22_schema.get("dimensions", {})
    checks.add(
        "schema.expected_dimensions",
        "schema",
        "G2.2 schema dimensions remain the sealed Stage 03 dimensions",
        dimensions.get("tract_count") == EXPECTED_TRACTS
        and dimensions.get("target_month_count") == EXPECTED_TARGET_MONTHS
        and dimensions.get("target_row_count") == EXPECTED_TARGET_ROWS
        and dimensions.get("current_all_candidate_feature_count")
        == EXPECTED_V22_CURRENT_ALL
        and dimensions.get("current_default_feature_count")
        == EXPECTED_V22_CURRENT_DEFAULT
        and dimensions.get("history_all_candidate_feature_count")
        == EXPECTED_V22_HISTORY_ALL
        and dimensions.get("history_default_feature_count")
        == EXPECTED_V22_HISTORY_DEFAULT,
        json.dumps(dimensions, sort_keys=True),
    )

    feature_frame = pd.DataFrame([asdict(record) for record in feature_records])
    check_frame = pd.DataFrame([asdict(record) for record in checks.records])
    source_frame = pd.DataFrame([asdict(record) for record in sources])

    counts = {
        "tract_count": int(len(new["nodes"])),
        "target_row_count": int(len(new["target"])),
        "target_month_count": int(new["target"]["period_month"].nunique()),
        "static_feature_count": len(axes["static"]),
        "snapshot_feature_count": len(axes["snapshot"]),
        "history_feature_count": len(axes["history"]),
        "g21_current_feature_count": len(expected_current_view),
        "g21_history_feature_count": len(expected_history_view),
        "v22_current_default_feature_count": len(full_current),
        "v22_current_all_feature_count": len(all_current),
        "v22_history_default_feature_count": len(full_history),
        "v22_history_all_feature_count": len(all_history),
        "causally_usable_old_history_row_count": int(len(expected_old_history)),
        "old_history_row_count_not_usable_by_retained_graphs": int(excluded_rows),
        "spatial_edge_count": int(len(new_spatial)),
        "d8_edge_count": int(len(new["d8"])),
        "shared_cuvette_edge_count": int(len(new["shared_cuvette"])),
        "feature_channel_comparison_count": int(len(feature_records)),
        "feature_value_mismatch_count": int(
            feature_frame["value_mismatch_count"].sum()
            if not feature_frame.empty
            else 0
        ),
        "feature_mask_mismatch_count": int(
            feature_frame["mask_mismatch_count"].sum()
            if not feature_frame.empty
            else 0
        ),
        "check_count": len(checks.records),
        "failed_check_count": checks.failure_count,
    }

    checks.add(
        "verdict.exact_old_feature_values",
        "verdict",
        "No old current or history feature value differs in the G2.2 compatibility profile",
        counts["feature_value_mismatch_count"] == 0,
        f"mismatched_cells={counts['feature_value_mismatch_count']}",
    )
    checks.add(
        "verdict.exact_old_feature_masks",
        "verdict",
        "No old current or history availability-mask value differs",
        counts["feature_mask_mismatch_count"] == 0,
        f"mismatched_cells={counts['feature_mask_mismatch_count']}",
    )

    # Refresh after final verdict checks.
    check_frame = pd.DataFrame([asdict(record) for record in checks.records])
    counts["check_count"] = len(checks.records)
    counts["failed_check_count"] = checks.failure_count
    status = "PASS" if checks.passed else "FAIL"

    staging_root = output_root.parent / f".{output_root.name}.building-{os.getpid()}"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=False)

    paths = {
        "audit": staging_root / "g21_containment_in_v22_audit.json",
        "report": staging_root / "g21_containment_in_v22_report.md",
        "checks": staging_root / "g21_containment_checks.csv",
        "feature_comparisons": staging_root / "g21_feature_comparisons.csv",
        "source_inventory": staging_root / "g21_containment_source_inventory.csv",
    }
    write_csv(paths["checks"], check_frame)
    write_csv(paths["feature_comparisons"], feature_frame)
    write_csv(paths["source_inventory"], source_frame)

    output_relpaths = {
        name: path.relative_to(staging_root).as_posix()
        for name, path in paths.items()
    }
    report = build_report(
        status=status,
        checks=checks,
        feature_records=feature_records,
        counts=counts,
        output_paths=output_relpaths,
    )
    paths["report"].write_text(report, encoding="utf-8")

    output_records = {
        name: {
            "relative_path": path.relative_to(staging_root).as_posix(),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in paths.items()
        if name != "audit"
    }
    audit_payload = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "generated_at_utc": utc_now_iso(),
        "stage": STAGE_NAME,
        "profile_name": PROFILE_NAME,
        "scientific_question": (
            "Does assembled G2.2 contain the exact G2/G2.1 information profile "
            "and add information without replacing old model channels?"
        ),
        "script": {
            "name": Path(__file__).name,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "pyarrow_version": getattr(pyarrow, "__version__", None),
        },
        "parameters": {
            "absolute_tolerance": args.absolute_tolerance,
            "relative_tolerance": args.relative_tolerance,
            "comparison_policy": (
                "Exact equality by default, with NaN equal to NaN. Numeric "
                "tolerances are configurable but default to zero."
            ),
        },
        "roots": {
            "repo_root": str(repo_root),
            "frozen_g21_stage2_root": str(stage2_root),
            "frozen_g21_model_input_root": str(model_input_root),
            "assembled_v22_root": str(v22_root),
            "output_root": str(output_root),
        },
        "counts": counts,
        "containment_contract": {
            "g2_and_g21_information_profile_shared": True,
            "old_current_values_and_masks_exact": bool(
                counts["feature_value_mismatch_count"] == 0
                and counts["feature_mask_mismatch_count"] == 0
            ),
            "old_targets_exact": bool(target_result["passed"]),
            "old_splits_exact": bool(split_result["passed"]),
            "old_supervision_exact": bool(supervision_result["passed"]),
            "old_spatial_relation_exact": bool(
                old_spatial_pairs == new_spatial_pairs
                and spatial_attribute_result["passed"]
            ),
            "g21_compatibility_views_exact": bool(
                observed_g21_current == expected_current_view
                and observed_g21_history == expected_history_view
                and observed_spatial_only == ["spatial_adjacency"]
            ),
            "v22_is_strict_information_superset": bool(
                set(expected_current_view).issubset(full_current)
                and set(expected_history_view).issubset(full_history)
                and full_relations
                == [
                    "spatial_adjacency",
                    "d8_surface_flow",
                    "shared_cuvette",
                ]
            ),
            "ready_for_04_build_v22_model_inputs": status == "PASS",
            "post_stage04_tensor_equivalence_still_required": True,
        },
        "checks": [asdict(record) for record in checks.records],
        "sources": [asdict(record) for record in sources],
        "outputs": output_records,
    }
    write_json(paths["audit"], audit_payload)

    # Verify finalized bytes before atomic replacement.
    for name, record in output_records.items():
        path = staging_root / record["relative_path"]
        if sha256_file(path) != record["sha256"]:
            raise ContainmentError(f"Output changed before finalize: {name}")

    previous_root: Path | None = None
    if output_root.exists():
        previous_root = output_root.parent / f".{output_root.name}.previous-{os.getpid()}"
        if previous_root.exists():
            shutil.rmtree(previous_root)
        output_root.rename(previous_root)
    try:
        staging_root.rename(output_root)
    except Exception:
        if previous_root is not None and previous_root.exists() and not output_root.exists():
            previous_root.rename(output_root)
        raise
    if previous_root is not None and previous_root.exists():
        shutil.rmtree(previous_root)

    final_audit = read_json(output_root / paths["audit"].name)
    return output_root, final_audit


# ---------------------------------------------------------------------------
# Self-test and CLI
# ---------------------------------------------------------------------------


def self_test() -> None:
    old = pd.Series([1.0, np.nan, 3.5])
    same = pd.Series([1.0, np.nan, 3.5])
    changed = pd.Series([1.0, np.nan, 3.6])
    mismatch, maximum = exact_series_comparison(old, same, atol=0.0, rtol=0.0)
    if mismatch != 0 or maximum != 0.0:
        raise AssertionError("Exact numeric equality self-test failed")
    mismatch, maximum = exact_series_comparison(old, changed, atol=0.0, rtol=0.0)
    if mismatch != 1 or not math.isclose(float(maximum), 0.1):
        raise AssertionError("Numeric mismatch self-test failed")

    old_frame = pd.DataFrame(
        {"key": ["a", "b"], "x": [1.0, np.nan], "y": [2, 3]}
    )
    new_frame = pd.DataFrame(
        {"key": ["b", "a"], "new_x": [np.nan, 1.0], "new_y": [3, 2]}
    )
    old_mask = pd.DataFrame({"key": ["a", "b"], "x": [True, False], "y": [True, True]})
    new_mask = pd.DataFrame(
        {"key": ["b", "a"], "new_x": [False, True], "new_y": [True, True]}
    )
    records = compare_frame_columns(
        old=old_frame,
        new=new_frame,
        key_columns=("key",),
        mappings=(("x", "new_x"), ("y", "new_y")),
        old_mask=old_mask,
        new_mask=new_mask,
        axis="test",
        source_family="synthetic",
        atol=0.0,
        rtol=0.0,
    )
    if not all(record.exact_value_match and record.exact_mask_match for record in records):
        raise AssertionError("Mapped feature comparison self-test failed")

    relation = pd.DataFrame(
        {
            "source_node_index": [1, 0],
            "target_node_index": [0, 1],
            "semantic_edge_weight": [2.0, 2.0],
        }
    )
    normalized = normalize_spatial_relation(relation)
    if normalized[["source_node_index", "target_node_index"]].to_records(index=False).tolist() != [(1, 0), (0, 1)]:
        raise AssertionError("Relation normalization self-test failed")
    print("Self-test: PASS")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root. Defaults to the current working directory.",
    )
    parser.add_argument(
        "--base-stage2-dir",
        type=Path,
        default=DEFAULT_BASE_STAGE2_ROOT,
        help="Frozen present_prediction_v0 materialization directory.",
    )
    parser.add_argument(
        "--base-model-input-dir",
        type=Path,
        default=DEFAULT_BASE_MODEL_INPUT_ROOT,
        help="Frozen G2.1 model-input directory containing spatial adjacency.",
    )
    parser.add_argument(
        "--v22-assembled-dir",
        type=Path,
        default=DEFAULT_V22_ASSEMBLED_ROOT,
        help="Sealed Stage 03 assembled G2.2 release.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Separate output directory for the containment audit.",
    )
    parser.add_argument(
        "--absolute-tolerance",
        type=float,
        default=0.0,
        help="Absolute numeric comparison tolerance. Default: exact equality.",
    )
    parser.add_argument(
        "--relative-tolerance",
        type=float,
        default=0.0,
        help="Relative numeric comparison tolerance. Default: exact equality.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run internal comparison tests without reading repository data.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0

    try:
        output_root, audit = run(args)
    except Exception:
        print("", flush=True)
        print("Status: FAIL", flush=True)
        traceback.print_exc()
        return 1

    status = str(audit.get("status"))
    counts = audit.get("counts", {})
    contract = audit.get("containment_contract", {})
    print("", flush=True)
    print(f"Status: {status}", flush=True)
    print(
        "G2/G2.1 compatibility features: "
        f"current={counts.get('g21_current_feature_count')}, "
        f"history={counts.get('g21_history_feature_count')}",
        flush=True,
    )
    print(
        "Exact feature-cell mismatches: "
        f"values={counts.get('feature_value_mismatch_count')}, "
        f"masks={counts.get('feature_mask_mismatch_count')}",
        flush=True,
    )
    print(
        "Relations: "
        f"spatial={counts.get('spatial_edge_count')}, "
        f"d8={counts.get('d8_edge_count')}, "
        f"shared_cuvette={counts.get('shared_cuvette_edge_count')}",
        flush=True,
    )
    print(
        "Strict information superset: "
        f"{contract.get('v22_is_strict_information_superset')}",
        flush=True,
    )
    print(
        "Ready for Stage 04: "
        f"{contract.get('ready_for_04_build_v22_model_inputs')}",
        flush=True,
    )
    print(f"Audit release: {output_root}", flush=True)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
