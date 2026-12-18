#!/usr/bin/env python3
"""
Stage 04b — Validate frozen G2/G2.1 tensor equivalence inside Stage 04 G2.2.

This is a read-only, fail-closed integration audit. It compares the frozen
``v2_pluvial_drainage_graph_v0`` model-input pack against the explicitly
compiled G2.1 compatibility view inside
``v2_pluvial_drainage_graph_v22_information_enriched_v1_1``.

The validator checks:

* frozen audit status, source identities, sizes, and SHA-256 records
* exact node, graph-month, target, split, and temporal-window axes
* exact G2.1 current model tensors, raw standardized channels, and masks
* exact 12 x 20 baseline 311 history tensors and masks
* exact targets and target masks
* exact frozen spatial-adjacency table and compiled relation arrays
* exact named-view indices and feature ordering
* absence of target leakage into current or history feature axes

The script does not import a model, construct a loader, inspect test
predictions, or mutate either sealed model-input release. It writes a separate
analysis release under the separate
``v22_information_enrichment/tensor_equivalence_validation_v1_1_ulp_patch`` root.

Expected repository placement:

    data/ville_ai_unified_484_v0_ugnnv2/
    v22_information_enrichment/
    04b_validate_g21_tensor_equivalence_in_v22.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    import pyarrow  # type: ignore
except Exception:  # pragma: no cover - dependency diagnostic only
    pyarrow = None


SCRIPT_VERSION = "1.1.1"
SCHEMA_VERSION = "1.1"
STAGE_NAME = "04b_validate_g21_tensor_equivalence_in_v22"
PROFILE_NAME = "g21_tensor_equivalence_in_v22"

EXPECTED_GRAPHS = 53
EXPECTED_TRACTS = 484
EXPECTED_CURRENT_RAW = 103
EXPECTED_CURRENT_MODEL = 206
EXPECTED_HISTORY_LENGTH = 12
EXPECTED_HISTORY_FEATURES = 20
EXPECTED_TARGET_DIM = 1
EXPECTED_SPATIAL_EDGES = 2_300
EXPECTED_G22_CURRENT_CANDIDATES = 462
EXPECTED_G22_CURRENT_MODEL = 924
EXPECTED_G22_HISTORY_CANDIDATES = 158
TARGET_NAME = "water_drainage_count"

G21_PROFILE = "v2_pluvial_drainage_graph_v0"
G22_PROFILE = "v2_pluvial_drainage_graph_v22_information_enriched"
G21_EXPECTED_STAGE04_VERSION = "1.0.2"
G21_EXPECTED_STAGE04_SCRIPT_SHA256 = (
    "cd2aac1a347954c8ef0fef1bf44346d20c6bedd9ba9c1ade62d0d3e57dec97a2"
)
G21_EXPECTED_AUDIT_SHA256 = (
    "f4e9188f8b160731a74b732064b74dae5ec27d0517f9dcf35bc3b694930e50bb"
)
G22_EXPECTED_STAGE04_VERSION = "1.1.0"
G22_EXPECTED_STAGE04_SCRIPT_SHA256 = "9fc1f8000a2880aa1d8b465b4046520894fe73d6a7f60839e1366b9040f1c6cd"
G21_CONTAINMENT_SCRIPT_SHA256 = (
    "d1bc95d5258e681cb4cd31e99b1ce140cd3e07280f37bae0e34f10d28dc8463b"
)

DEFAULT_RELEASE_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment"
)
DEFAULT_G21_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v0"
)
DEFAULT_G22_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v22_information_enriched_v1_1"
)
DEFAULT_OLD_G22_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v22_information_enriched"
)
DEFAULT_CONTAINMENT_ROOT = DEFAULT_RELEASE_ROOT / "containment_validation"
DEFAULT_OUTPUT_ROOT = DEFAULT_RELEASE_ROOT / "tensor_equivalence_validation_v1_1_ulp_patch"
DEFAULT_G22_BUILDER = DEFAULT_RELEASE_ROOT / "04_build_v22_model_inputs.py"

G21_REQUIRED = {
    "audit": "metadata/training_input_audit.json",
    "manifest": "metadata/dataset_manifest.json",
    "feature_contract": "metadata/feature_contract.json",
    "runtime_contract": "metadata/runtime_adapter_contract.json",
    "node_index": "indices/node_index.parquet",
    "graph_index": "indices/graph_sample_index.parquet",
    "history_time_index": "indices/history_time_index.parquet",
    "current_values": "features/current_node_values.npy",
    "current_mask": "features/current_node_observed_mask.npy",
    "history_values": "history/history_values.npy",
    "history_timestep_mask": "history/history_timestep_mask.npy",
    "history_feature_mask": "history/history_feature_observed_mask.npy",
    "training_statistics": "preprocessing/training_statistics.csv",
    "targets": "targets/targets.npy",
    "target_mask": "targets/target_mask.npy",
    "spatial_table": "relations/spatial_adjacency.parquet",
}

G22_REQUIRED = {
    "audit": "metadata/model_input_audit.json",
    "manifest": "metadata/dataset_manifest.json",
    "feature_contract": "metadata/feature_contract.json",
    "runtime_contract": "metadata/runtime_adapter_contract.json",
    "compiled_views": "metadata/compiled_experiment_views.json",
    "source_provenance": "metadata/source_provenance.json",
    "node_index": "indices/node_index.parquet",
    "graph_index": "indices/graph_sample_index.parquet",
    "history_time_index": "indices/history_time_index.parquet",
    "current_values": "features/current_node_values.npy",
    "current_standardized": (
        "features/current_node_standardized_values_all_candidates.npy"
    ),
    "current_mask": "features/current_node_observed_mask.npy",
    "history_values": "history/history_values.npy",
    "history_timestep_mask": "history/history_timestep_mask.npy",
    "history_family_timestep_mask": "history/history_family_timestep_mask.npy",
    "history_feature_mask": "history/history_feature_observed_mask.npy",
    "baseline_history_timestep_mask": "views/history/baseline_311_timestep_mask.npy",
    "baseline_history_time_index": "views/history/baseline_311_time_index.parquet",
    "effective_statistics": "preprocessing/training_statistics.csv",
    "native_statistics": "preprocessing/g22_native_training_statistics.csv",
    "frozen_g21_statistics": "preprocessing/frozen_g21_training_statistics.csv",
    "channel_provenance": "preprocessing/channel_transform_provenance.csv",
    "targets": "targets/targets.npy",
    "target_mask": "targets/target_mask.npy",
    "current_raw_indices": (
        "views/current/g21_baseline_current_raw_indices.npy"
    ),
    "current_indicator_indices": (
        "views/current/g21_baseline_current_indicator_indices.npy"
    ),
    "current_model_indices": (
        "views/current/g21_baseline_current_model_indices.npy"
    ),
    "history_indices": "views/history/baseline_311_indices.npy",
    "spatial_table": "relations/spatial_adjacency.parquet",
    "spatial_contract": "relations/spatial_adjacency/relation_contract.json",
    "spatial_edge_index": "relations/spatial_adjacency/edge_index.npy",
    "spatial_edge_attributes": (
        "relations/spatial_adjacency/edge_attributes.npy"
    ),
    "spatial_edge_mask": (
        "relations/spatial_adjacency/edge_attribute_observed_mask.npy"
    ),
    "spatial_weight": "relations/spatial_adjacency/semantic_edge_weight.npy",
    "relation_manifest": "relations/relation_pack_manifest.json",
}

OLD_G22_REQUIRED = {
    "audit": "metadata/model_input_audit.json",
    "manifest": "metadata/dataset_manifest.json",
    "native_statistics": "preprocessing/training_statistics.csv",
}

CONTAINMENT_AUDIT = "g21_containment_in_v22_audit.json"


class EquivalenceError(RuntimeError):
    """Expected, actionable Stage 04b contract failure."""


@dataclass
class CheckRecord:
    check_id: str
    category: str
    description: str
    passed: bool
    detail: str = ""
    required: bool = True


@dataclass
class SourceRecord:
    source_id: str
    role: str
    path: str
    sha256: str
    size_bytes: int
    audit_status: str | None = None


@dataclass
class ArrayComparisonRecord:
    comparison_id: str
    left_name: str
    right_name: str
    left_shape: str
    right_shape: str
    left_dtype: str
    right_dtype: str
    element_count: int
    mismatch_count: int
    maximum_absolute_difference: float | None
    bitwise_equal: bool
    within_tolerance: bool
    first_mismatch_index: str | None


@dataclass
class TableComparisonRecord:
    comparison_id: str
    left_name: str
    right_name: str
    row_count_left: int
    row_count_right: int
    compared_columns: str
    missing_right_columns: str
    mismatched_columns: str
    exact: bool


@dataclass
class UlpDifferenceRecord:
    comparison_id: str
    row_index: int
    axis: str
    feature_name: str
    source_feature_index: int | None
    compared_column: str
    left_value: float | None
    right_value: float | None
    absolute_difference: float | None
    ulp_distance: int | None
    classification: str
    passed: bool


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
        *,
        required: bool = True,
    ) -> bool:
        status = bool(passed)
        record = CheckRecord(
            check_id=check_id,
            category=category,
            description=description,
            passed=status,
            detail=detail,
            required=required,
        )
        self.records.append(record)
        marker = "PASS" if status else ("FAIL" if required else "WARN")
        print(f"{marker} | {check_id} | {description}", flush=True)
        if detail:
            print(f"       {detail}", flush=True)
        return status

    @property
    def passed(self) -> bool:
        required = [record for record in self.records if record.required]
        return bool(required) and all(record.passed for record in required)

    @property
    def failure_count(self) -> int:
        return sum(record.required and not record.passed for record in self.records)

    @property
    def warning_count(self) -> int:
        return sum(not record.required and not record.passed for record in self.records)


class HashCache:
    def __init__(self) -> None:
        self._values: dict[Path, str] = {}

    def sha256(self, path: Path) -> str:
        resolved = path.resolve()
        cached = self._values.get(resolved)
        if cached is not None:
            return cached
        digest = hashlib.sha256()
        with resolved.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        value = digest.hexdigest()
        self._values[resolved] = value
        return value


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise EquivalenceError(f"Unable to read JSON file {path}") from exc
    if not isinstance(payload, dict):
        raise EquivalenceError(f"Expected a JSON object in {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise EquivalenceError(f"Missing required {label}: {path}")
    if path.stat().st_size <= 0:
        raise EquivalenceError(f"Required {label} is empty: {path}")


def resolve_repo_path(repo_root: Path, path: Path) -> Path:
    if path.is_absolute():
        return path.expanduser().resolve()
    return (repo_root / path).expanduser().resolve()


def relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def output_record(root: Path, path: Path, hashes: HashCache) -> dict[str, Any]:
    record: dict[str, Any] = {
        "relative_path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": hashes.sha256(path),
    }
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        record["shape"] = list(array.shape)
        record["dtype"] = str(array.dtype)
    return record


def source_record(
    *,
    source_id: str,
    role: str,
    path: Path,
    repo_root: Path,
    hashes: HashCache,
    audit_status: str | None = None,
) -> SourceRecord:
    require_file(path, source_id)
    return SourceRecord(
        source_id=source_id,
        role=role,
        path=relative_to_repo(path, repo_root),
        sha256=hashes.sha256(path),
        size_bytes=path.stat().st_size,
        audit_status=audit_status,
    )


def unique_source_records(records: Iterable[SourceRecord]) -> list[SourceRecord]:
    result: list[SourceRecord] = []
    seen: set[tuple[str, str]] = set()
    for record in records:
        key = (record.source_id, record.path)
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def canonical_text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, pd.Period):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def git_state(repo_root: Path) -> dict[str, Any]:
    state: dict[str, Any] = {
        "available": False,
        "repository_root": str(repo_root),
    }
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short", "--untracked-files=all"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        state.update(
            {
                "available": True,
                "top_level": top,
                "commit": commit,
                "branch": branch,
                "dirty": bool(status),
                "status_short": status,
            }
        )
    except Exception as exc:  # pragma: no cover - environment diagnostic only
        state["error"] = f"{type(exc).__name__}: {exc}"
    return state


# ---------------------------------------------------------------------------
# Audit and manifest verification
# ---------------------------------------------------------------------------


def verify_audit_outputs(
    *,
    root: Path,
    audit: Mapping[str, Any],
    label: str,
    checks: CheckBook,
    records: list[SourceRecord],
    repo_root: Path,
    hashes: HashCache,
) -> None:
    outputs = audit.get("outputs")
    if not isinstance(outputs, Mapping) or not outputs:
        raise EquivalenceError(f"{label} audit has no output hash mapping")

    missing: list[str] = []
    size_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    verified = 0

    for key, raw_record in outputs.items():
        if not isinstance(raw_record, Mapping):
            raise EquivalenceError(f"{label} output record {key!r} is invalid")
        relative = raw_record.get("relative_path", key)
        expected_hash = raw_record.get("sha256")
        expected_size = raw_record.get("size_bytes")
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise EquivalenceError(
                f"{label} output record {key!r} lacks relative_path or sha256"
            )
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        if expected_size is not None and path.stat().st_size != int(expected_size):
            size_mismatches.append(relative)
            continue
        observed_hash = hashes.sha256(path)
        if observed_hash != expected_hash:
            hash_mismatches.append(relative)
            continue
        verified += 1
        records.append(
            source_record(
                source_id=f"{label}_output::{relative}",
                role=f"{label}_sealed_output",
                path=path,
                repo_root=repo_root,
                hashes=hashes,
            )
        )

    checks.add(
        f"hashes.{label}.outputs_complete",
        "source_identity",
        f"Every declared {label} output exists",
        not missing,
        f"declared={len(outputs)}, missing={missing[:10]}",
    )
    checks.add(
        f"hashes.{label}.sizes_exact",
        "source_identity",
        f"Every declared {label} output size matches",
        not size_mismatches,
        f"mismatches={size_mismatches[:10]}",
    )
    checks.add(
        f"hashes.{label}.sha256_exact",
        "source_identity",
        f"Every declared {label} output SHA-256 matches",
        not hash_mismatches and verified == len(outputs),
        (
            f"verified={verified}/{len(outputs)}, "
            f"mismatches={hash_mismatches[:10]}"
        ),
    )


def verify_manifest_artifacts(
    *,
    root: Path,
    manifest: Mapping[str, Any],
    label: str,
    checks: CheckBook,
    hashes: HashCache,
) -> None:
    raw_artifacts = manifest.get("artifacts")
    if isinstance(raw_artifacts, Mapping):
        artifacts: list[Any] = []
        for key, value in raw_artifacts.items():
            if isinstance(value, Mapping):
                record = dict(value)
                record.setdefault("relative_path", str(key))
                artifacts.append(record)
            else:
                artifacts.append(value)
    elif isinstance(raw_artifacts, list):
        artifacts = list(raw_artifacts)
    else:
        artifacts = []

    if not artifacts:
        checks.add(
            f"manifest.{label}.artifact_records",
            "source_identity",
            f"{label} dataset manifest exposes artifact records",
            False,
            "artifacts is missing or empty",
        )
        return

    missing: list[str] = []
    mismatch: list[str] = []
    for record in artifacts:
        if not isinstance(record, Mapping):
            mismatch.append("<invalid record>")
            continue
        relative = record.get("relative_path")
        expected = record.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            mismatch.append(str(relative))
            continue
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        if hashes.sha256(path) != expected:
            mismatch.append(relative)
    checks.add(
        f"manifest.{label}.artifacts_exist",
        "source_identity",
        f"Every {label} manifest artifact exists",
        not missing,
        f"records={len(artifacts)}, missing={missing[:10]}",
    )
    checks.add(
        f"manifest.{label}.artifact_hashes",
        "source_identity",
        f"Every {label} manifest artifact SHA-256 matches",
        not mismatch,
        f"mismatches={mismatch[:10]}",
    )


# ---------------------------------------------------------------------------
# Comparison utilities
# ---------------------------------------------------------------------------


def compare_arrays(
    *,
    comparison_id: str,
    left_name: str,
    right_name: str,
    left: np.ndarray,
    right: np.ndarray,
    atol: float,
    rtol: float,
) -> ArrayComparisonRecord:
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    same_shape = left_array.shape == right_array.shape
    same_dtype = left_array.dtype == right_array.dtype

    if not same_shape:
        return ArrayComparisonRecord(
            comparison_id=comparison_id,
            left_name=left_name,
            right_name=right_name,
            left_shape=str(tuple(left_array.shape)),
            right_shape=str(tuple(right_array.shape)),
            left_dtype=str(left_array.dtype),
            right_dtype=str(right_array.dtype),
            element_count=0,
            mismatch_count=-1,
            maximum_absolute_difference=None,
            bitwise_equal=False,
            within_tolerance=False,
            first_mismatch_index=None,
        )

    bitwise_equal = bool(np.array_equal(left_array, right_array, equal_nan=True))
    if left_array.dtype.kind in "bOSUVMm" or right_array.dtype.kind in "bOSUVMm":
        equal = np.equal(left_array, right_array)
        if left_array.dtype.kind in "f" or right_array.dtype.kind in "f":
            equal = equal | (np.isnan(left_array) & np.isnan(right_array))
        within = bool(np.all(equal))
        mismatch_mask = ~equal
        max_abs: float | None = None
    else:
        close = np.isclose(
            left_array,
            right_array,
            atol=atol,
            rtol=rtol,
            equal_nan=True,
        )
        within = bool(np.all(close))
        mismatch_mask = ~close
        finite = np.isfinite(left_array) & np.isfinite(right_array)
        if bool(finite.any()):
            max_abs = float(
                np.max(
                    np.abs(
                        left_array[finite].astype(np.float64)
                        - right_array[finite].astype(np.float64)
                    )
                )
            )
        else:
            max_abs = 0.0

    mismatch_count = int(np.count_nonzero(mismatch_mask))
    first_index: str | None = None
    if mismatch_count:
        first = tuple(int(value) for value in np.argwhere(mismatch_mask)[0])
        first_index = str(first)

    return ArrayComparisonRecord(
        comparison_id=comparison_id,
        left_name=left_name,
        right_name=right_name,
        left_shape=str(tuple(left_array.shape)),
        right_shape=str(tuple(right_array.shape)),
        left_dtype=str(left_array.dtype),
        right_dtype=str(right_array.dtype),
        element_count=int(left_array.size),
        mismatch_count=mismatch_count,
        maximum_absolute_difference=max_abs,
        bitwise_equal=bitwise_equal and same_dtype,
        within_tolerance=within and same_dtype,
        first_mismatch_index=first_index,
    )


def series_equal(
    left: pd.Series,
    right: pd.Series,
    *,
    atol: float,
    rtol: float,
) -> bool:
    if len(left) != len(right):
        return False
    left_missing = left.isna().to_numpy(dtype=bool)
    right_missing = right.isna().to_numpy(dtype=bool)
    if not np.array_equal(left_missing, right_missing):
        return False
    valid = ~left_missing
    if not bool(valid.any()):
        return True

    left_valid = left.loc[valid]
    right_valid = right.loc[valid]
    if pd.api.types.is_numeric_dtype(left_valid.dtype) and pd.api.types.is_numeric_dtype(
        right_valid.dtype
    ):
        return bool(
            np.allclose(
                left_valid.to_numpy(dtype=np.float64),
                right_valid.to_numpy(dtype=np.float64),
                atol=atol,
                rtol=rtol,
                equal_nan=True,
            )
        )

    left_text = [canonical_text(value) for value in left_valid.tolist()]
    right_text = [canonical_text(value) for value in right_valid.tolist()]
    return left_text == right_text


def compare_tables(
    *,
    comparison_id: str,
    left_name: str,
    right_name: str,
    left: pd.DataFrame,
    right: pd.DataFrame,
    columns: Sequence[str],
    atol: float,
    rtol: float,
) -> TableComparisonRecord:
    missing_right = [column for column in columns if column not in right.columns]
    missing_left = [column for column in columns if column not in left.columns]
    missing = [*missing_left, *missing_right]
    mismatched: list[str] = []
    if len(left) != len(right):
        mismatched.append("<row_count>")
    if not missing and len(left) == len(right):
        for column in columns:
            if not series_equal(left[column], right[column], atol=atol, rtol=rtol):
                mismatched.append(column)
    return TableComparisonRecord(
        comparison_id=comparison_id,
        left_name=left_name,
        right_name=right_name,
        row_count_left=len(left),
        row_count_right=len(right),
        compared_columns="|".join(columns),
        missing_right_columns="|".join(missing),
        mismatched_columns="|".join(mismatched),
        exact=not missing and not mismatched,
    )


def float64_ulp_distance(left: float, right: float) -> int:
    """Return the representable binary64 distance between two finite values."""
    left64 = np.float64(left)
    right64 = np.float64(right)
    if not np.isfinite(left64) or not np.isfinite(right64):
        raise ValueError("ULP distance is defined here only for finite float64 values")
    if left64 == right64:
        return 0

    sign_mask = 1 << 63
    full_mask = (1 << 64) - 1

    def ordered_integer(value: np.float64) -> int:
        bits = int(np.asarray(value, dtype=np.float64).view(np.uint64).item())
        if bits & sign_mask:
            return int((~bits) & full_mask)
        return int(bits | sign_mask)

    return abs(ordered_integer(left64) - ordered_integer(right64))


def compare_float64_series_with_one_ulp(
    *,
    comparison_id: str,
    column: str,
    left: pd.Series,
    right: pd.Series,
    axes: pd.Series,
    feature_names: pd.Series,
    source_feature_indices: pd.Series,
    maximum_ulps: int = 1,
) -> tuple[bool, list[UlpDifferenceRecord]]:
    """Compare one inherited-statistics column under a one-ULP-only policy.

    This helper is intentionally scoped to
    ``table.effective_inherited_training_statistics``. It requires identical
    null positions and identical finite/nonfinite classification. Equal signed
    infinities pass. Finite unequal values pass only when their binary64 ULP
    distance is at most ``maximum_ulps``.
    """
    if maximum_ulps != 1:
        raise ValueError("The inherited-statistics contract permits exactly one ULP")
    lengths = {
        len(left),
        len(right),
        len(axes),
        len(feature_names),
        len(source_feature_indices),
    }
    if len(lengths) != 1:
        raise ValueError("Inherited-statistics comparison series must have equal length")

    records: list[UlpDifferenceRecord] = []
    passed = True
    for position in range(len(left)):
        left_raw = left.iloc[position]
        right_raw = right.iloc[position]
        left_null = bool(pd.isna(left_raw))
        right_null = bool(pd.isna(right_raw))
        axis = canonical_text(axes.iloc[position])
        feature_name = canonical_text(feature_names.iloc[position])
        source_raw = source_feature_indices.iloc[position]
        source_index = None if pd.isna(source_raw) else int(source_raw)

        def append_record(
            *,
            left_value: float | None,
            right_value: float | None,
            absolute_difference: float | None,
            ulp_distance: int | None,
            classification: str,
            row_passed: bool,
        ) -> None:
            records.append(
                UlpDifferenceRecord(
                    comparison_id=comparison_id,
                    row_index=position,
                    axis=axis,
                    feature_name=feature_name,
                    source_feature_index=source_index,
                    compared_column=column,
                    left_value=left_value,
                    right_value=right_value,
                    absolute_difference=absolute_difference,
                    ulp_distance=ulp_distance,
                    classification=classification,
                    passed=row_passed,
                )
            )

        if left_null or right_null:
            if left_null and right_null:
                continue
            passed = False
            append_record(
                left_value=None if left_null else float(left_raw),
                right_value=None if right_null else float(right_raw),
                absolute_difference=None,
                ulp_distance=None,
                classification="null_position_mismatch",
                row_passed=False,
            )
            continue

        left_value = np.float64(left_raw)
        right_value = np.float64(right_raw)
        left_finite = bool(np.isfinite(left_value))
        right_finite = bool(np.isfinite(right_value))
        if left_finite != right_finite:
            passed = False
            append_record(
                left_value=float(left_value),
                right_value=float(right_value),
                absolute_difference=None,
                ulp_distance=None,
                classification="finite_nonfinite_classification_mismatch",
                row_passed=False,
            )
            continue

        if not left_finite:
            equal_nonfinite = bool(left_value == right_value)
            if not equal_nonfinite:
                passed = False
                append_record(
                    left_value=float(left_value),
                    right_value=float(right_value),
                    absolute_difference=None,
                    ulp_distance=None,
                    classification="infinity_sign_mismatch",
                    row_passed=False,
                )
            continue

        if left_value == right_value:
            continue

        distance = float64_ulp_distance(float(left_value), float(right_value))
        absolute_difference = float(abs(left_value - right_value))
        row_passed = distance <= maximum_ulps
        if not row_passed:
            passed = False
        append_record(
            left_value=float(left_value),
            right_value=float(right_value),
            absolute_difference=absolute_difference,
            ulp_distance=distance,
            classification=("serialization_only" if row_passed else "numerical_mismatch"),
            row_passed=row_passed,
        )

    return passed, records


def compare_effective_inherited_statistics(
    *,
    left_name: str,
    right_name: str,
    left: pd.DataFrame,
    right: pd.DataFrame,
) -> tuple[TableComparisonRecord, list[UlpDifferenceRecord]]:
    """Compare inherited metadata with exact identity and one-ULP numerics."""
    comparison_id = "effective_inherited_training_statistics"
    exact_columns = (
        "axis",
        "canonical_feature_name",
        "source_feature_index",
        "training_observed_count",
        "std_replaced_with_one",
    )
    numeric_columns = (
        "imputation_median",
        "scaling_mean_after_imputation",
        "scaling_std_after_imputation",
    )
    columns = (*exact_columns, *numeric_columns)
    missing_left = [column for column in columns if column not in left.columns]
    missing_right = [column for column in columns if column not in right.columns]
    missing = [*missing_left, *missing_right]
    mismatched: list[str] = []
    differences: list[UlpDifferenceRecord] = []

    if len(left) != len(right):
        mismatched.append("<row_count>")
    if not missing and len(left) == len(right):
        for column in exact_columns:
            if not series_equal(left[column], right[column], atol=0.0, rtol=0.0):
                mismatched.append(column)
        identity_ok = not any(column in mismatched for column in exact_columns)
        if identity_ok:
            for column in numeric_columns:
                column_ok, column_records = compare_float64_series_with_one_ulp(
                    comparison_id=comparison_id,
                    column=column,
                    left=left[column],
                    right=right[column],
                    axes=left["axis"],
                    feature_names=left["canonical_feature_name"],
                    source_feature_indices=left["source_feature_index"],
                    maximum_ulps=1,
                )
                differences.extend(column_records)
                if not column_ok:
                    mismatched.append(column)

    return (
        TableComparisonRecord(
            comparison_id=comparison_id,
            left_name=left_name,
            right_name=right_name,
            row_count_left=len(left),
            row_count_right=len(right),
            compared_columns="|".join(columns),
            missing_right_columns="|".join(missing),
            mismatched_columns="|".join(mismatched),
            exact=not missing and not mismatched,
        ),
        differences,
    )


def add_array_check(
    checks: CheckBook,
    records: list[ArrayComparisonRecord],
    record: ArrayComparisonRecord,
    description: str,
) -> None:
    records.append(record)
    checks.add(
        f"tensor.{record.comparison_id}",
        "tensor_equivalence",
        description,
        record.within_tolerance,
        (
            f"left={record.left_shape} {record.left_dtype}, "
            f"right={record.right_shape} {record.right_dtype}, "
            f"mismatches={record.mismatch_count}, "
            f"max_abs={record.maximum_absolute_difference}, "
            f"bitwise_equal={record.bitwise_equal}, "
            f"first_mismatch={record.first_mismatch_index}"
        ),
    )


def add_table_check(
    checks: CheckBook,
    records: list[TableComparisonRecord],
    record: TableComparisonRecord,
    description: str,
) -> None:
    records.append(record)
    checks.add(
        f"table.{record.comparison_id}",
        "axis_equivalence",
        description,
        record.exact,
        (
            f"rows={record.row_count_left}/{record.row_count_right}, "
            f"missing={record.missing_right_columns or 'none'}, "
            f"mismatched={record.mismatched_columns or 'none'}"
        ),
    )


# ---------------------------------------------------------------------------
# Feature-contract interpretation
# ---------------------------------------------------------------------------


def strip_g22_current_prefix(name: str) -> str:
    for prefix in ("base_static__", "base_snapshot__"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def strip_g22_history_prefix(name: str) -> str:
    prefix = "history311__"
    return name[len(prefix) :] if name.startswith(prefix) else name


def old_current_raw_names(contract: Mapping[str, Any]) -> tuple[str, ...]:
    section = contract.get("current_node_features")
    if not isinstance(section, Mapping):
        raise EquivalenceError(
            "G2.1 feature contract lacks current_node_features"
        )
    for key in (
        "raw_value_feature_names",
        "raw_feature_names",
        "feature_names",
    ):
        values = section.get(key)
        if isinstance(values, list) and len(values) == EXPECTED_CURRENT_RAW:
            return tuple(str(value) for value in values)
    model_names = section.get("model_feature_names")
    if isinstance(model_names, list) and len(model_names) == EXPECTED_CURRENT_MODEL:
        return tuple(str(value) for value in model_names[:EXPECTED_CURRENT_RAW])
    raise EquivalenceError(
        "Unable to extract the 103 G2.1 raw current feature names"
    )


def old_current_model_names(contract: Mapping[str, Any]) -> tuple[str, ...]:
    section = contract.get("current_node_features")
    if not isinstance(section, Mapping):
        raise EquivalenceError(
            "G2.1 feature contract lacks current_node_features"
        )
    values = section.get("model_feature_names")
    if not isinstance(values, list):
        raise EquivalenceError(
            "G2.1 feature contract lacks current model_feature_names"
        )
    return tuple(str(value) for value in values)


def old_history_names(contract: Mapping[str, Any]) -> tuple[str, ...]:
    section = contract.get("history_features")
    if not isinstance(section, Mapping):
        raise EquivalenceError("G2.1 feature contract lacks history_features")
    for key in ("feature_names", "history_feature_names"):
        values = section.get(key)
        if isinstance(values, list):
            return tuple(str(value) for value in values)
    raise EquivalenceError(
        "Unable to extract G2.1 history feature names"
    )


def relation_payload(
    manifest: Mapping[str, Any], relation_name: str
) -> Mapping[str, Any]:
    relations = manifest.get("relations")
    if isinstance(relations, Mapping):
        payload = relations.get(relation_name)
        if isinstance(payload, Mapping):
            return payload
    if isinstance(relations, list):
        for payload in relations:
            if (
                isinstance(payload, Mapping)
                and payload.get("relation_name") == relation_name
            ):
                return payload
    raise EquivalenceError(
        f"Unable to resolve relation {relation_name!r} in manifest"
    )


# ---------------------------------------------------------------------------
# Core audit
# ---------------------------------------------------------------------------


def run_audit(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    repo_root = Path(args.repo_root).expanduser().resolve()
    if not repo_root.is_dir():
        raise EquivalenceError(f"Repository root does not exist: {repo_root}")

    g21_root = resolve_repo_path(repo_root, Path(args.g21_root))
    g22_root = resolve_repo_path(repo_root, Path(args.g22_root))
    old_g22_root = resolve_repo_path(repo_root, Path(args.old_g22_root))
    containment_root = resolve_repo_path(repo_root, Path(args.containment_root))
    g22_builder = resolve_repo_path(repo_root, Path(args.g22_builder))

    checks = CheckBook()
    hashes = HashCache()
    sources: list[SourceRecord] = []
    array_records: list[ArrayComparisonRecord] = []
    table_records: list[TableComparisonRecord] = []

    checks.add(
        "scope.read_only",
        "scope",
        "The validator is configured as a read-only comparison",
        True,
        "No model import, loader construction, training, or sealed-input write path exists.",
    )
    checks.add(
        "scope.test_quarantine",
        "scope",
        "No test loader or test prediction evaluation is constructed",
        True,
        "The validator reads compiled arrays across all graph months only for identity comparison.",
    )

    for key, relative in G21_REQUIRED.items():
        require_file(g21_root / relative, f"G2.1 {key}")
    for key, relative in G22_REQUIRED.items():
        require_file(g22_root / relative, f"G2.2 v1.1 {key}")
    for key, relative in OLD_G22_REQUIRED.items():
        require_file(old_g22_root / relative, f"immutable G2.2 v1.0.1 {key}")
    require_file(containment_root / CONTAINMENT_AUDIT, "Stage 03b containment audit")
    require_file(g22_builder, "Stage 04 G2.2 builder")

    g21_audit_path = g21_root / G21_REQUIRED["audit"]
    g22_audit_path = g22_root / G22_REQUIRED["audit"]
    containment_path = containment_root / CONTAINMENT_AUDIT

    g21_audit = read_json(g21_audit_path)
    g22_audit = read_json(g22_audit_path)
    old_g22_audit_path = old_g22_root / OLD_G22_REQUIRED["audit"]
    old_g22_audit = read_json(old_g22_audit_path)
    old_g22_manifest = read_json(old_g22_root / OLD_G22_REQUIRED["manifest"])
    g21_manifest = read_json(g21_root / G21_REQUIRED["manifest"])
    g22_manifest = read_json(g22_root / G22_REQUIRED["manifest"])
    g21_features = read_json(g21_root / G21_REQUIRED["feature_contract"])
    g22_features = read_json(g22_root / G22_REQUIRED["feature_contract"])
    g21_runtime = read_json(g21_root / G21_REQUIRED["runtime_contract"])
    g22_runtime = read_json(g22_root / G22_REQUIRED["runtime_contract"])
    g22_views = read_json(g22_root / G22_REQUIRED["compiled_views"])
    g22_provenance = read_json(g22_root / G22_REQUIRED["source_provenance"])
    containment_audit = read_json(containment_path)
    spatial_contract = read_json(g22_root / G22_REQUIRED["spatial_contract"])
    relation_manifest = read_json(g22_root / G22_REQUIRED["relation_manifest"])

    metadata_inputs = [
        ("g21_audit", "frozen_g21_audit", g21_audit_path, g21_audit.get("status")),
        (
            "g21_manifest",
            "frozen_g21_manifest",
            g21_root / G21_REQUIRED["manifest"],
            None,
        ),
        (
            "g21_feature_contract",
            "frozen_g21_feature_contract",
            g21_root / G21_REQUIRED["feature_contract"],
            None,
        ),
        (
            "g21_runtime_contract",
            "frozen_g21_runtime_contract",
            g21_root / G21_REQUIRED["runtime_contract"],
            None,
        ),
        ("g22_audit", "sealed_g22_v11_audit", g22_audit_path, g22_audit.get("status")),
        ("old_g22_audit", "immutable_g22_v101_audit", old_g22_audit_path, old_g22_audit.get("status")),
        (
            "old_g22_manifest",
            "immutable_g22_v101_manifest",
            old_g22_root / OLD_G22_REQUIRED["manifest"],
            None,
        ),
        (
            "g22_manifest",
            "sealed_g22_manifest",
            g22_root / G22_REQUIRED["manifest"],
            None,
        ),
        (
            "g22_feature_contract",
            "sealed_g22_feature_contract",
            g22_root / G22_REQUIRED["feature_contract"],
            None,
        ),
        (
            "g22_runtime_contract",
            "sealed_g22_runtime_contract",
            g22_root / G22_REQUIRED["runtime_contract"],
            None,
        ),
        (
            "g22_compiled_views",
            "sealed_g22_view_contract",
            g22_root / G22_REQUIRED["compiled_views"],
            None,
        ),
        (
            "g22_source_provenance",
            "sealed_g22_provenance",
            g22_root / G22_REQUIRED["source_provenance"],
            None,
        ),
        (
            "stage03b_containment_audit",
            "frozen_containment_audit",
            containment_path,
            containment_audit.get("status"),
        ),
        (
            "g22_stage04_builder",
            "sealed_builder_source",
            g22_builder,
            None,
        ),
        (
            "g22_spatial_contract",
            "sealed_relation_contract",
            g22_root / G22_REQUIRED["spatial_contract"],
            None,
        ),
        (
            "g22_relation_manifest",
            "sealed_relation_manifest",
            g22_root / G22_REQUIRED["relation_manifest"],
            None,
        ),
    ]
    for source_id, role, path, status in metadata_inputs:
        sources.append(
            source_record(
                source_id=source_id,
                role=role,
                path=path,
                repo_root=repo_root,
                hashes=hashes,
                audit_status=None if status is None else str(status),
            )
        )

    checks.add(
        "g21.audit_status",
        "source_identity",
        "Frozen G2.1 training-input audit status is PASS",
        g21_audit.get("status") == "PASS",
        f"observed={g21_audit.get('status')!r}",
    )
    checks.add(
        "g22.audit_status",
        "source_identity",
        "Sealed G2.2 Stage 04 audit status is PASS",
        g22_audit.get("status") == "PASS",
        f"observed={g22_audit.get('status')!r}",
    )
    checks.add(
        "old_g22.audit_status",
        "source_identity",
        "Immutable G2.2 Stage 04 v1.0.1 audit status is PASS",
        old_g22_audit.get("status") == "PASS",
        f"observed={old_g22_audit.get('status')!r}",
    )
    checks.add(
        "containment.audit_status",
        "source_identity",
        "Stage 03b containment audit status is PASS",
        containment_audit.get("status") == "PASS",
        f"observed={containment_audit.get('status')!r}",
    )

    checks.add(
        "g21.audit_sha256",
        "source_identity",
        "Frozen G2.1 audit SHA-256 matches the authoritative containment source",
        hashes.sha256(g21_audit_path) == G21_EXPECTED_AUDIT_SHA256,
        (
            f"observed={hashes.sha256(g21_audit_path)}, "
            f"expected={G21_EXPECTED_AUDIT_SHA256}"
        ),
    )
    checks.add(
        "g22.audit_release_version",
        "source_identity",
        "G2.2 Stage 04 audit identifies the v1.1 corrected release",
        g22_audit.get("parameters", {}).get("release_version") == "stage04_v1_1",
        json.dumps(g22_audit.get("parameters", {}), sort_keys=True, default=str),
    )

    g21_script = g21_audit.get("script", {})
    g22_script = g22_audit.get("script", {})
    checks.add(
        "g21.builder_identity",
        "source_identity",
        "Frozen G2.1 builder version and source hash match",
        isinstance(g21_script, Mapping)
        and g21_script.get("version") == G21_EXPECTED_STAGE04_VERSION
        and g21_script.get("sha256") == G21_EXPECTED_STAGE04_SCRIPT_SHA256,
        json.dumps(g21_script, sort_keys=True, default=str),
    )
    checks.add(
        "g22.builder_identity",
        "source_identity",
        "G2.2 Stage 04 builder version and source hash match",
        isinstance(g22_script, Mapping)
        and g22_script.get("version") == G22_EXPECTED_STAGE04_VERSION
        and g22_script.get("sha256") == G22_EXPECTED_STAGE04_SCRIPT_SHA256
        and hashes.sha256(g22_builder) == G22_EXPECTED_STAGE04_SCRIPT_SHA256,
        (
            f"audit={json.dumps(g22_script, sort_keys=True, default=str)}, "
            f"observed_source_sha256={hashes.sha256(g22_builder)}"
        ),
    )

    containment_script = containment_audit.get("script", {})
    checks.add(
        "containment.builder_identity",
        "source_identity",
        "Stage 03b containment script hash matches the frozen source",
        isinstance(containment_script, Mapping)
        and containment_script.get("sha256") == G21_CONTAINMENT_SCRIPT_SHA256,
        json.dumps(containment_script, sort_keys=True, default=str),
    )
    provenance_containment = g22_provenance.get("containment_audit", {})
    checks.add(
        "containment.provenance_hash",
        "source_identity",
        "G2.2 Stage 04 provenance points to this exact containment audit",
        isinstance(provenance_containment, Mapping)
        and provenance_containment.get("sha256") == hashes.sha256(containment_path),
        (
            f"provenance={provenance_containment.get('sha256') if isinstance(provenance_containment, Mapping) else None}, "
            f"observed={hashes.sha256(containment_path)}"
        ),
    )

    verify_audit_outputs(
        root=g21_root,
        audit=g21_audit,
        label="g21",
        checks=checks,
        records=sources,
        repo_root=repo_root,
        hashes=hashes,
    )
    verify_audit_outputs(
        root=g22_root,
        audit=g22_audit,
        label="g22_v11",
        checks=checks,
        records=sources,
        repo_root=repo_root,
        hashes=hashes,
    )
    verify_audit_outputs(
        root=old_g22_root,
        audit=old_g22_audit,
        label="old_g22_v101",
        checks=checks,
        records=sources,
        repo_root=repo_root,
        hashes=hashes,
    )
    verify_manifest_artifacts(
        root=old_g22_root,
        manifest=old_g22_manifest,
        label="old_g22_v101",
        checks=checks,
        hashes=hashes,
    )
    verify_manifest_artifacts(
        root=g21_root,
        manifest=g21_manifest,
        label="g21",
        checks=checks,
        hashes=hashes,
    )
    verify_manifest_artifacts(
        root=g22_root,
        manifest=g22_manifest,
        label="g22",
        checks=checks,
        hashes=hashes,
    )

    g21_profile = g21_audit.get("profile", {})
    g22_profile = g22_audit.get("profile", {})
    checks.add(
        "profile.g21",
        "contract",
        "G2.1 profile is the frozen v2_pluvial_drainage_graph_v0 pack",
        isinstance(g21_profile, Mapping)
        and g21_profile.get("name") == G21_PROFILE
        and g21_profile.get("target_name") == TARGET_NAME,
        json.dumps(g21_profile, sort_keys=True, default=str),
    )
    checks.add(
        "profile.g22",
        "contract",
        "G2.2 profile is the sealed information-enriched Stage 04 pack",
        isinstance(g22_profile, Mapping)
        and g22_profile.get("name") == G22_PROFILE
        and g22_profile.get("target_name") == TARGET_NAME,
        json.dumps(g22_profile, sort_keys=True, default=str),
    )

    containment_contract = containment_audit.get("containment_contract", {})
    required_containment = {
        "old_current_values_and_masks_exact": True,
        "old_targets_exact": True,
        "old_splits_exact": True,
        "old_supervision_exact": True,
        "old_spatial_relation_exact": True,
        "g21_compatibility_views_exact": True,
        "v22_is_strict_information_superset": True,
        "ready_for_04_build_v22_model_inputs": True,
        "post_stage04_tensor_equivalence_still_required": True,
    }
    missing_contract = [
        key
        for key, expected in required_containment.items()
        if not isinstance(containment_contract, Mapping)
        or containment_contract.get(key) is not expected
    ]
    checks.add(
        "containment.contract",
        "contract",
        "Stage 03b exposes every required containment premise",
        not missing_contract,
        f"missing_or_false={missing_contract}",
    )

    g21_current_names = old_current_raw_names(g21_features)
    g21_model_names = old_current_model_names(g21_features)
    g21_history_names = old_history_names(g21_features)

    current_views = g22_views.get("current_views", {})
    history_views = g22_views.get("history_views", {})
    experiments = g22_views.get("experiments", {})
    if not isinstance(current_views, Mapping) or not isinstance(history_views, Mapping):
        raise EquivalenceError("G2.2 compiled view contract is malformed")
    current_view = current_views.get("g21_baseline_current")
    history_view = history_views.get("baseline_311")
    experiment_view = experiments.get("g21_information_profile") if isinstance(experiments, Mapping) else None
    if not isinstance(current_view, Mapping):
        raise EquivalenceError("Missing G2.2 g21_baseline_current view")
    if not isinstance(history_view, Mapping):
        raise EquivalenceError("Missing G2.2 baseline_311 history view")
    if not isinstance(experiment_view, Mapping):
        raise EquivalenceError("Missing G2.2 g21_information_profile experiment view")

    g22_current_names = tuple(str(value) for value in current_view.get("features", []))
    g22_history_names = tuple(str(value) for value in history_view.get("features", []))
    checks.add(
        "view.current_counts",
        "view_contract",
        "G2.2 G2.1 current view declares 103 raw and 206 model channels",
        current_view.get("feature_count") == EXPECTED_CURRENT_RAW
        and current_view.get("model_channel_count") == EXPECTED_CURRENT_MODEL
        and len(g22_current_names) == EXPECTED_CURRENT_RAW,
        json.dumps(
            {
                "feature_count": current_view.get("feature_count"),
                "model_channel_count": current_view.get("model_channel_count"),
                "observed_name_count": len(g22_current_names),
            },
            sort_keys=True,
        ),
    )
    checks.add(
        "view.history_counts",
        "view_contract",
        "G2.2 baseline history view declares exactly 20 channels",
        history_view.get("feature_count") == EXPECTED_HISTORY_FEATURES
        and len(g22_history_names) == EXPECTED_HISTORY_FEATURES,
        json.dumps(
            {
                "feature_count": history_view.get("feature_count"),
                "observed_name_count": len(g22_history_names),
            },
            sort_keys=True,
        ),
    )
    checks.add(
        "view.experiment_binding",
        "view_contract",
        "The named G2.1 information profile binds the intended views and spatial relation",
        experiment_view.get("current_view") == "g21_baseline_current"
        and experiment_view.get("history_view") == "baseline_311"
        and experiment_view.get("relation_view") == "spatial_only"
        and experiment_view.get("relations") == ["spatial_adjacency"],
        json.dumps(experiment_view, sort_keys=True, default=str),
    )

    normalized_new_current = tuple(
        strip_g22_current_prefix(value) for value in g22_current_names
    )
    normalized_old_current = tuple(
        strip_g22_current_prefix(value) for value in g21_current_names
    )
    normalized_new_history = tuple(
        strip_g22_history_prefix(value) for value in g22_history_names
    )
    normalized_old_history = tuple(
        strip_g22_history_prefix(value) for value in g21_history_names
    )
    checks.add(
        "features.current_order",
        "feature_axis",
        "The 103 G2.1 current raw features retain exact semantic order",
        normalized_old_current == normalized_new_current,
        (
            "first_difference="
            + str(
                next(
                    (
                        (index, normalized_old_current[index], normalized_new_current[index])
                        for index in range(min(len(normalized_old_current), len(normalized_new_current)))
                        if normalized_old_current[index] != normalized_new_current[index]
                    ),
                    None,
                )
            )
        ),
    )
    checks.add(
        "features.history_order",
        "feature_axis",
        "The 20 G2.1 history features retain exact semantic order",
        normalized_old_history == normalized_new_history,
        (
            "first_difference="
            + str(
                next(
                    (
                        (index, normalized_old_history[index], normalized_new_history[index])
                        for index in range(min(len(normalized_old_history), len(normalized_new_history)))
                        if normalized_old_history[index] != normalized_new_history[index]
                    ),
                    None,
                )
            )
        ),
    )
    checks.add(
        "features.old_model_width",
        "feature_axis",
        "The frozen G2.1 current model axis contains exactly 206 channels",
        len(g21_model_names) == EXPECTED_CURRENT_MODEL,
        f"observed={len(g21_model_names)}",
    )
    checks.add(
        "features.target_excluded",
        "leakage",
        "Target is absent from both compatibility feature axes",
        TARGET_NAME not in g22_current_names
        and TARGET_NAME not in g22_history_names
        and all(TARGET_NAME not in value for value in g22_current_names)
        and all(TARGET_NAME not in value for value in g22_history_names),
    )

    # Load index arrays and validate named-view geometry.
    current_raw_indices = np.load(
        g22_root / G22_REQUIRED["current_raw_indices"], allow_pickle=False
    )
    current_indicator_indices = np.load(
        g22_root / G22_REQUIRED["current_indicator_indices"], allow_pickle=False
    )
    current_model_indices = np.load(
        g22_root / G22_REQUIRED["current_model_indices"], allow_pickle=False
    )
    history_indices = np.load(
        g22_root / G22_REQUIRED["history_indices"], allow_pickle=False
    )

    checks.add(
        "view.current_raw_indices",
        "view_contract",
        "Current raw view indices are unique int64 positions inside 0..461",
        current_raw_indices.dtype == np.int64
        and current_raw_indices.shape == (EXPECTED_CURRENT_RAW,)
        and len(np.unique(current_raw_indices)) == EXPECTED_CURRENT_RAW
        and int(current_raw_indices.min()) >= 0
        and int(current_raw_indices.max()) < EXPECTED_G22_CURRENT_CANDIDATES,
        f"shape={current_raw_indices.shape}, dtype={current_raw_indices.dtype}",
    )
    checks.add(
        "view.current_indicator_indices",
        "view_contract",
        "Indicator indices are the selected raw indices offset by 462",
        current_indicator_indices.dtype == np.int64
        and np.array_equal(
            current_indicator_indices,
            current_raw_indices + EXPECTED_G22_CURRENT_CANDIDATES,
        ),
    )
    expected_model_indices = np.concatenate(
        [current_raw_indices, current_indicator_indices]
    ).astype(np.int64)
    checks.add(
        "view.current_model_indices",
        "view_contract",
        "Model indices concatenate selected values followed by their indicators",
        current_model_indices.dtype == np.int64
        and current_model_indices.shape == (EXPECTED_CURRENT_MODEL,)
        and np.array_equal(current_model_indices, expected_model_indices),
    )
    checks.add(
        "view.history_indices",
        "view_contract",
        "History indices are unique int64 positions inside 0..157",
        history_indices.dtype == np.int64
        and history_indices.shape == (EXPECTED_HISTORY_FEATURES,)
        and len(np.unique(history_indices)) == EXPECTED_HISTORY_FEATURES
        and int(history_indices.min()) >= 0
        and int(history_indices.max()) < EXPECTED_G22_HISTORY_CANDIDATES,
        f"shape={history_indices.shape}, dtype={history_indices.dtype}",
    )

    # Read model axes without sorting so stored order is tested.
    g21_nodes = pd.read_parquet(g21_root / G21_REQUIRED["node_index"])
    g22_nodes = pd.read_parquet(g22_root / G22_REQUIRED["node_index"])
    g21_graphs = pd.read_parquet(g21_root / G21_REQUIRED["graph_index"])
    g22_graphs = pd.read_parquet(g22_root / G22_REQUIRED["graph_index"])
    g21_times = pd.read_parquet(g21_root / G21_REQUIRED["history_time_index"])
    g22_times = pd.read_parquet(g22_root / G22_REQUIRED["history_time_index"])
    g22_baseline_times = pd.read_parquet(
        g22_root / G22_REQUIRED["baseline_history_time_index"]
    )

    for source_id, role, root, relative in (
        ("g21_node_index", "frozen_axis", g21_root, G21_REQUIRED["node_index"]),
        ("g22_node_index", "sealed_axis", g22_root, G22_REQUIRED["node_index"]),
        ("g21_graph_index", "frozen_axis", g21_root, G21_REQUIRED["graph_index"]),
        ("g22_graph_index", "sealed_axis", g22_root, G22_REQUIRED["graph_index"]),
        ("g21_history_time_index", "frozen_axis", g21_root, G21_REQUIRED["history_time_index"]),
        ("g22_history_time_index", "sealed_full_history_axis", g22_root, G22_REQUIRED["history_time_index"]),
        ("g22_baseline_history_time_index", "sealed_baseline_history_axis", g22_root, G22_REQUIRED["baseline_history_time_index"]),
    ):
        sources.append(
            source_record(
                source_id=source_id,
                role=role,
                path=root / relative,
                repo_root=repo_root,
                hashes=hashes,
            )
        )

    required_node_columns = (
        "internal_node_index",
        "zone_id",
        "CTUID",
        "CTNAME",
        "DGUID",
        "benchmark_tract_index",
        "node_type",
        "node_type_id",
    )
    node_record = compare_tables(
        comparison_id="node_axis",
        left_name="G2.1 node_index",
        right_name="G2.2 node_index",
        left=g21_nodes,
        right=g22_nodes,
        columns=required_node_columns,
        atol=0.0,
        rtol=0.0,
    )
    add_table_check(
        checks,
        table_records,
        node_record,
        "Node identity, order, and type metadata are exact",
    )
    checks.add(
        "axis.node_order",
        "axis_equivalence",
        "Both node axes are exactly 0 through 483",
        len(g21_nodes) == EXPECTED_TRACTS
        and len(g22_nodes) == EXPECTED_TRACTS
        and g21_nodes["internal_node_index"].astype(int).tolist()
        == list(range(EXPECTED_TRACTS))
        and g22_nodes["internal_node_index"].astype(int).tolist()
        == list(range(EXPECTED_TRACTS)),
    )

    shared_graph_columns = (
        "graph_index",
        "target_period_month",
        "prediction_origin_period_month",
        "history_cutoff_period_month",
        "forecast_horizon_months",
        "temporal_split",
    )
    graph_record = compare_tables(
        comparison_id="graph_axis_and_shared_splits",
        left_name="G2.1 graph_sample_index",
        right_name="G2.2 v1.1 graph_sample_index",
        left=g21_graphs,
        right=g22_graphs,
        columns=shared_graph_columns,
        atol=0.0,
        rtol=0.0,
    )
    add_table_check(
        checks,
        table_records,
        graph_record,
        "Shared graph-month identity and temporal split assignments are exact",
    )
    eligibility_record = compare_tables(
        comparison_id="baseline_graph_eligibility",
        left_name="G2.1 graph eligibility",
        right_name="G2.2 baseline-311 view eligibility",
        left=g21_graphs.rename(
            columns={
                "model_eligible": "baseline_311_model_eligible",
                "default_training_eligible": "baseline_311_default_training_eligible",
            }
        ),
        right=g22_graphs,
        columns=(
            "graph_index",
            "baseline_311_model_eligible",
            "baseline_311_default_training_eligible",
        ),
        atol=0.0,
        rtol=0.0,
    )
    add_table_check(
        checks,
        table_records,
        eligibility_record,
        "Frozen G2.1 eligibility equals the G2.2 baseline-311 view eligibility",
    )
    checks.add(
        "axis.graph_order",
        "axis_equivalence",
        "Both graph axes are exactly 0 through 52",
        len(g21_graphs) == EXPECTED_GRAPHS
        and len(g22_graphs) == EXPECTED_GRAPHS
        and g21_graphs["graph_index"].astype(int).tolist()
        == list(range(EXPECTED_GRAPHS))
        and g22_graphs["graph_index"].astype(int).tolist()
        == list(range(EXPECTED_GRAPHS)),
    )

    required_time_columns = (
        "graph_index",
        "history_position",
        "period_month",
        "period_ordinal",
        "timestep_available",
    )
    time_record = compare_tables(
        comparison_id="baseline_history_time_index",
        left_name="G2.1 history_time_index",
        right_name="G2.2 baseline_311_time_index",
        left=g21_times,
        right=g22_baseline_times,
        columns=required_time_columns,
        atol=0.0,
        rtol=0.0,
    )
    add_table_check(
        checks,
        table_records,
        time_record,
        "Baseline-311 source-month, padding, and availability semantics are exact",
    )
    checks.add(
        "axis.full_history_time_semantics",
        "axis_equivalence",
        "The full G2.2 time index remains a distinct multi-family context calendar",
        all(
            column in g22_times.columns
            for column in (
                "context_period_month",
                "nominal_source_period_month",
                "timestep_available",
            )
        ),
        f"columns={list(g22_times.columns)}",
    )

    # Load and compare tensors.
    g21_current = np.load(
        g21_root / G21_REQUIRED["current_values"], mmap_mode="r", allow_pickle=False
    )
    g21_current_mask = np.load(
        g21_root / G21_REQUIRED["current_mask"], mmap_mode="r", allow_pickle=False
    )
    g21_history = np.load(
        g21_root / G21_REQUIRED["history_values"], mmap_mode="r", allow_pickle=False
    )
    g21_history_timestep = np.load(
        g21_root / G21_REQUIRED["history_timestep_mask"],
        mmap_mode="r",
        allow_pickle=False,
    )
    g21_history_mask = np.load(
        g21_root / G21_REQUIRED["history_feature_mask"],
        mmap_mode="r",
        allow_pickle=False,
    )
    g21_targets = np.load(
        g21_root / G21_REQUIRED["targets"], mmap_mode="r", allow_pickle=False
    )
    g21_target_mask = np.load(
        g21_root / G21_REQUIRED["target_mask"], mmap_mode="r", allow_pickle=False
    )

    g22_current = np.load(
        g22_root / G22_REQUIRED["current_values"], mmap_mode="r", allow_pickle=False
    )
    g22_current_standardized = np.load(
        g22_root / G22_REQUIRED["current_standardized"],
        mmap_mode="r",
        allow_pickle=False,
    )
    g22_current_mask = np.load(
        g22_root / G22_REQUIRED["current_mask"], mmap_mode="r", allow_pickle=False
    )
    g22_history = np.load(
        g22_root / G22_REQUIRED["history_values"], mmap_mode="r", allow_pickle=False
    )
    g22_history_timestep = np.load(
        g22_root / G22_REQUIRED["history_timestep_mask"],
        mmap_mode="r",
        allow_pickle=False,
    )
    g22_baseline_history_timestep = np.load(
        g22_root / G22_REQUIRED["baseline_history_timestep_mask"],
        mmap_mode="r",
        allow_pickle=False,
    )
    g22_family_history_timestep = np.load(
        g22_root / G22_REQUIRED["history_family_timestep_mask"],
        mmap_mode="r",
        allow_pickle=False,
    )
    g22_history_mask = np.load(
        g22_root / G22_REQUIRED["history_feature_mask"],
        mmap_mode="r",
        allow_pickle=False,
    )
    g22_targets = np.load(
        g22_root / G22_REQUIRED["targets"], mmap_mode="r", allow_pickle=False
    )
    g22_target_mask = np.load(
        g22_root / G22_REQUIRED["target_mask"], mmap_mode="r", allow_pickle=False
    )

    array_sources = [
        ("g21_current_values", g21_root, G21_REQUIRED["current_values"]),
        ("g21_current_mask", g21_root, G21_REQUIRED["current_mask"]),
        ("g21_history_values", g21_root, G21_REQUIRED["history_values"]),
        ("g21_history_timestep_mask", g21_root, G21_REQUIRED["history_timestep_mask"]),
        ("g21_history_feature_mask", g21_root, G21_REQUIRED["history_feature_mask"]),
        ("g21_targets", g21_root, G21_REQUIRED["targets"]),
        ("g21_target_mask", g21_root, G21_REQUIRED["target_mask"]),
        ("g22_current_values", g22_root, G22_REQUIRED["current_values"]),
        ("g22_current_standardized", g22_root, G22_REQUIRED["current_standardized"]),
        ("g22_current_mask", g22_root, G22_REQUIRED["current_mask"]),
        ("g22_history_values", g22_root, G22_REQUIRED["history_values"]),
        ("g22_history_timestep_mask", g22_root, G22_REQUIRED["history_timestep_mask"]),
        ("g22_baseline_history_timestep_mask", g22_root, G22_REQUIRED["baseline_history_timestep_mask"]),
        ("g22_history_family_timestep_mask", g22_root, G22_REQUIRED["history_family_timestep_mask"]),
        ("g22_history_feature_mask", g22_root, G22_REQUIRED["history_feature_mask"]),
        ("g22_targets", g22_root, G22_REQUIRED["targets"]),
        ("g22_target_mask", g22_root, G22_REQUIRED["target_mask"]),
        ("g22_current_raw_indices", g22_root, G22_REQUIRED["current_raw_indices"]),
        ("g22_current_indicator_indices", g22_root, G22_REQUIRED["current_indicator_indices"]),
        ("g22_current_model_indices", g22_root, G22_REQUIRED["current_model_indices"]),
        ("g22_history_indices", g22_root, G22_REQUIRED["history_indices"]),
    ]
    for source_id, root, relative in array_sources:
        sources.append(
            source_record(
                source_id=source_id,
                role="tensor_or_view_index",
                path=root / relative,
                repo_root=repo_root,
                hashes=hashes,
            )
        )

    expected_shapes = {
        "g21_current": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_CURRENT_MODEL), np.dtype("float32")),
        "g21_current_mask": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_CURRENT_RAW), np.dtype("bool")),
        "g21_history": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_HISTORY_LENGTH, EXPECTED_HISTORY_FEATURES), np.dtype("float32")),
        "g21_history_timestep": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_HISTORY_LENGTH), np.dtype("bool")),
        "g21_history_mask": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_HISTORY_LENGTH, EXPECTED_HISTORY_FEATURES), np.dtype("bool")),
        "g21_targets": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_TARGET_DIM), np.dtype("float32")),
        "g21_target_mask": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_TARGET_DIM), np.dtype("bool")),
        "g22_current": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_G22_CURRENT_MODEL), np.dtype("float32")),
        "g22_current_standardized": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_G22_CURRENT_CANDIDATES), np.dtype("float32")),
        "g22_current_mask": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_G22_CURRENT_CANDIDATES), np.dtype("bool")),
        "g22_history": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_HISTORY_LENGTH, EXPECTED_G22_HISTORY_CANDIDATES), np.dtype("float32")),
        "g22_history_timestep": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_HISTORY_LENGTH), np.dtype("bool")),
        "g22_baseline_history_timestep": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_HISTORY_LENGTH), np.dtype("bool")),
        "g22_family_history_timestep": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_HISTORY_LENGTH, 3), np.dtype("bool")),
        "g22_history_mask": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_HISTORY_LENGTH, EXPECTED_G22_HISTORY_CANDIDATES), np.dtype("bool")),
        "g22_targets": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_TARGET_DIM), np.dtype("float32")),
        "g22_target_mask": ((EXPECTED_GRAPHS, EXPECTED_TRACTS, EXPECTED_TARGET_DIM), np.dtype("bool")),
    }
    observed_arrays = {
        "g21_current": g21_current,
        "g21_current_mask": g21_current_mask,
        "g21_history": g21_history,
        "g21_history_timestep": g21_history_timestep,
        "g21_history_mask": g21_history_mask,
        "g21_targets": g21_targets,
        "g21_target_mask": g21_target_mask,
        "g22_current": g22_current,
        "g22_current_standardized": g22_current_standardized,
        "g22_current_mask": g22_current_mask,
        "g22_history": g22_history,
        "g22_history_timestep": g22_history_timestep,
        "g22_baseline_history_timestep": g22_baseline_history_timestep,
        "g22_family_history_timestep": g22_family_history_timestep,
        "g22_history_mask": g22_history_mask,
        "g22_targets": g22_targets,
        "g22_target_mask": g22_target_mask,
    }
    for name, (shape, dtype) in expected_shapes.items():
        array = observed_arrays[name]
        checks.add(
            f"shape_dtype.{name}",
            "tensor_contract",
            f"{name} has the registered shape and dtype",
            tuple(array.shape) == shape and array.dtype == dtype,
            f"observed={tuple(array.shape)} {array.dtype}, expected={shape} {dtype}",
        )

    selected_current_model = np.take(
        g22_current, current_model_indices, axis=-1
    )
    selected_current_standardized = np.take(
        g22_current_standardized, current_raw_indices, axis=-1
    )
    selected_current_mask = np.take(
        g22_current_mask, current_raw_indices, axis=-1
    )
    selected_history = np.take(g22_history, history_indices, axis=-1)
    selected_history_mask = np.take(g22_history_mask, history_indices, axis=-1)

    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="current_model_values",
            left_name="G2.1 current_node_values",
            right_name="G2.2 g21_baseline_current model view",
            left=g21_current,
            right=selected_current_model,
            atol=args.absolute_tolerance,
            rtol=args.relative_tolerance,
        ),
        "The complete 206-channel current model tensor is equivalent",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="current_standardized_values",
            left_name="G2.1 current value channels",
            right_name="G2.2 selected standardized current channels",
            left=g21_current[..., :EXPECTED_CURRENT_RAW],
            right=selected_current_standardized,
            atol=args.absolute_tolerance,
            rtol=args.relative_tolerance,
        ),
        "The 103 standardized or imputed current value channels are equivalent",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="current_observed_mask",
            left_name="G2.1 current observed mask",
            right_name="G2.2 selected current observed mask",
            left=g21_current_mask,
            right=selected_current_mask,
            atol=0.0,
            rtol=0.0,
        ),
        "The 103-channel current observed mask is exactly equal",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="current_indicator_values",
            left_name="G2.1 current indicator channels",
            right_name="G2.2 selected mask cast to float32",
            left=g21_current[..., EXPECTED_CURRENT_RAW:],
            right=selected_current_mask.astype(np.float32),
            atol=0.0,
            rtol=0.0,
        ),
        "The model-facing current indicator channels exactly encode observation masks",
    )
    reconstructed_current = np.concatenate(
        [selected_current_standardized, selected_current_mask.astype(np.float32)],
        axis=-1,
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="current_view_reconstruction",
            left_name="G2.2 selected model view",
            right_name="G2.2 selected value-mask reconstruction",
            left=selected_current_model,
            right=reconstructed_current,
            atol=0.0,
            rtol=0.0,
        ),
        "The named G2.1 current model view follows the declared value-then-indicator layout",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="history_values",
            left_name="G2.1 history_values",
            right_name="G2.2 baseline_311 history view",
            left=g21_history,
            right=selected_history,
            atol=args.absolute_tolerance,
            rtol=args.relative_tolerance,
        ),
        "The full 53 x 484 x 12 x 20 history tensor is equivalent",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="history_timestep_mask",
            left_name="G2.1 history timestep mask",
            right_name="G2.2 baseline-311 timestep mask",
            left=g21_history_timestep,
            right=g22_baseline_history_timestep,
            atol=0.0,
            rtol=0.0,
        ),
        "Baseline-311 padding and timestep availability are exactly equal",
    )
    checks.add(
        "history.full_mask_superset",
        "history_semantics",
        "The full G2.2 timestep mask is a superset of the baseline-311 mask",
        bool(np.all(~g22_baseline_history_timestep | g22_history_timestep)),
    )
    checks.add(
        "history.family_union",
        "history_semantics",
        "The full G2.2 timestep mask equals the union of its three family masks",
        np.array_equal(g22_history_timestep, g22_family_history_timestep.any(axis=-1)),
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="history_feature_mask",
            left_name="G2.1 history feature mask",
            right_name="G2.2 selected baseline_311 feature mask",
            left=g21_history_mask,
            right=selected_history_mask,
            atol=0.0,
            rtol=0.0,
        ),
        "History feature-level observation masks are exactly equal",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="targets",
            left_name="G2.1 targets",
            right_name="G2.2 targets",
            left=g21_targets,
            right=g22_targets,
            atol=0.0,
            rtol=0.0,
        ),
        "Target tensors are exactly equal",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="target_mask",
            left_name="G2.1 target mask",
            right_name="G2.2 target mask",
            left=g21_target_mask,
            right=g22_target_mask,
            atol=0.0,
            rtol=0.0,
        ),
        "Target masks are exactly equal",
    )

    # Spatial adjacency table and compiled relation arrays.
    g21_spatial = pd.read_parquet(g21_root / G21_REQUIRED["spatial_table"])
    g22_spatial = pd.read_parquet(g22_root / G22_REQUIRED["spatial_table"])
    for source_id, root, relative in (
        ("g21_spatial_table", g21_root, G21_REQUIRED["spatial_table"]),
        ("g22_spatial_table", g22_root, G22_REQUIRED["spatial_table"]),
        ("g22_spatial_edge_index", g22_root, G22_REQUIRED["spatial_edge_index"]),
        ("g22_spatial_edge_attributes", g22_root, G22_REQUIRED["spatial_edge_attributes"]),
        ("g22_spatial_edge_mask", g22_root, G22_REQUIRED["spatial_edge_mask"]),
        ("g22_spatial_weight", g22_root, G22_REQUIRED["spatial_weight"]),
    ):
        sources.append(
            source_record(
                source_id=source_id,
                role="spatial_relation",
                path=root / relative,
                repo_root=repo_root,
                hashes=hashes,
            )
        )

    spatial_columns = tuple(str(value) for value in g21_spatial.columns)
    spatial_table_record = compare_tables(
        comparison_id="spatial_adjacency_table",
        left_name="G2.1 spatial_adjacency.parquet",
        right_name="G2.2 spatial_adjacency.parquet",
        left=g21_spatial,
        right=g22_spatial,
        columns=spatial_columns,
        atol=0.0,
        rtol=0.0,
    )
    add_table_check(
        checks,
        table_records,
        spatial_table_record,
        "The frozen spatial-adjacency source table and row order are exact",
    )

    relation = relation_payload(g22_manifest, "spatial_adjacency")
    declared_attributes = tuple(
        str(value) for value in relation.get("edge_attribute_names", [])
    )
    checks.add(
        "relation.spatial_contract",
        "relation_contract",
        "Spatial relation metadata retains ID 200, 2,300 symmetric directed edges, and three attributes",
        relation.get("stable_relation_id") == 200
        and relation.get("relation_index") == 0
        and relation.get("edge_count") == EXPECTED_SPATIAL_EDGES
        and relation.get("directed") is True
        and relation.get("symmetric") is True
        and declared_attributes
        == (
            "semantic_edge_weight",
            "shared_boundary_m",
            "centroid_distance_m",
        ),
        json.dumps(relation, sort_keys=True, default=str),
    )
    checks.add(
        "relation.contract_consistency",
        "relation_contract",
        "The standalone and pack-level spatial relation contracts agree",
        spatial_contract.get("relation_name") == "spatial_adjacency"
        and spatial_contract.get("stable_relation_id") == 200
        and spatial_contract.get("edge_count") == EXPECTED_SPATIAL_EDGES
        and relation_manifest.get("schema_version") is not None,
        json.dumps(spatial_contract, sort_keys=True, default=str),
    )

    g22_edge_index = np.load(
        g22_root / G22_REQUIRED["spatial_edge_index"], allow_pickle=False
    )
    g22_edge_attributes = np.load(
        g22_root / G22_REQUIRED["spatial_edge_attributes"], allow_pickle=False
    )
    g22_edge_mask = np.load(
        g22_root / G22_REQUIRED["spatial_edge_mask"], allow_pickle=False
    )
    g22_weight = np.load(
        g22_root / G22_REQUIRED["spatial_weight"], allow_pickle=False
    )

    for column in ("source_node_index", "target_node_index"):
        if column not in g21_spatial.columns:
            raise EquivalenceError(f"G2.1 spatial table lacks {column}")
    missing_attributes = [
        value for value in declared_attributes if value not in g21_spatial.columns
    ]
    if missing_attributes:
        raise EquivalenceError(
            f"G2.1 spatial table lacks declared attributes {missing_attributes}"
        )

    expected_edge_index = np.stack(
        [
            pd.to_numeric(g21_spatial["source_node_index"], errors="raise").to_numpy(
                dtype=np.int64
            ),
            pd.to_numeric(g21_spatial["target_node_index"], errors="raise").to_numpy(
                dtype=np.int64
            ),
        ],
        axis=0,
    )
    expected_edge_attributes = g21_spatial.loc[:, list(declared_attributes)].to_numpy(
        dtype=np.float32, copy=True
    )
    expected_edge_mask = np.isfinite(expected_edge_attributes)
    expected_edge_attributes = np.where(
        expected_edge_mask, expected_edge_attributes, 0.0
    ).astype(np.float32)
    expected_weight = pd.to_numeric(
        g21_spatial["semantic_edge_weight"], errors="raise"
    ).to_numpy(dtype=np.float32)

    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="spatial_edge_index",
            left_name="G2.1 spatial table endpoints",
            right_name="G2.2 compiled edge_index",
            left=expected_edge_index,
            right=g22_edge_index,
            atol=0.0,
            rtol=0.0,
        ),
        "Compiled spatial endpoints exactly reproduce the frozen relation table",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="spatial_edge_attributes",
            left_name="G2.1 spatial table attributes",
            right_name="G2.2 compiled edge_attributes",
            left=expected_edge_attributes,
            right=g22_edge_attributes,
            atol=0.0,
            rtol=0.0,
        ),
        "Compiled spatial attributes exactly reproduce the frozen relation table",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="spatial_edge_attribute_mask",
            left_name="G2.1 spatial finite-value mask",
            right_name="G2.2 compiled edge-attribute mask",
            left=expected_edge_mask,
            right=g22_edge_mask,
            atol=0.0,
            rtol=0.0,
        ),
        "Compiled spatial attribute masks exactly reproduce finite-value status",
    )
    add_array_check(
        checks,
        array_records,
        compare_arrays(
            comparison_id="spatial_semantic_weight",
            left_name="G2.1 spatial semantic weights",
            right_name="G2.2 compiled semantic weights",
            left=expected_weight,
            right=g22_weight,
            atol=0.0,
            rtol=0.0,
        ),
        "Compiled semantic edge weights exactly reproduce the frozen relation table",
    )

    # Effective inherited statistics and unchanged native-enrichment statistics.
    g21_stats_path = g21_root / "preprocessing/training_statistics.csv"
    g22_effective_stats_path = g22_root / G22_REQUIRED["effective_statistics"]
    g22_native_stats_path = g22_root / G22_REQUIRED["native_statistics"]
    old_g22_native_stats_path = old_g22_root / OLD_G22_REQUIRED["native_statistics"]
    for source_id, role, path in (
        ("g21_training_statistics", "frozen_preprocessing", g21_stats_path),
        ("g22_effective_statistics", "effective_preprocessing", g22_effective_stats_path),
        ("g22_native_statistics", "native_preprocessing", g22_native_stats_path),
        ("old_g22_native_statistics", "immutable_native_preprocessing", old_g22_native_stats_path),
        ("g22_channel_provenance", "preprocessing_provenance", g22_root / G22_REQUIRED["channel_provenance"]),
    ):
        sources.append(
            source_record(
                source_id=source_id,
                role=role,
                path=path,
                repo_root=repo_root,
                hashes=hashes,
            )
        )
    g21_stats = pd.read_csv(g21_stats_path)
    effective_stats = pd.read_csv(g22_effective_stats_path)
    native_stats = pd.read_csv(g22_native_stats_path)
    old_native_stats = pd.read_csv(old_g22_native_stats_path)

    old_stats = g21_stats.copy()
    old_stats["axis"] = old_stats["feature_family"].map(
        {"current_node": "current", "history": "history"}
    )
    old_stats["canonical_feature_name"] = old_stats.apply(
        lambda row: str(row["feature_name"]), axis=1
    )
    effective_selected = effective_stats[
        effective_stats["transformation_policy"].astype(str).eq(
            "frozen_g21_model_facing"
        )
    ].copy()
    effective_selected["canonical_feature_name"] = effective_selected.apply(
        lambda row: (
            strip_g22_current_prefix(str(row["feature_name"]))
            if str(row["axis"]) == "current"
            else strip_g22_history_prefix(str(row["feature_name"]))
        ),
        axis=1,
    )
    old_stats["source_feature_index"] = old_stats["feature_index"].astype(np.int64)
    old_stats = old_stats.sort_values(["axis", "source_feature_index"], kind="stable")
    effective_selected = effective_selected.sort_values(
        ["axis", "source_feature_index"], kind="stable"
    )
    stats_record, effective_stats_ulp_records = compare_effective_inherited_statistics(
        left_name="Frozen G2.1 training statistics",
        right_name="G2.2 v1.1 effective inherited statistics",
        left=old_stats.reset_index(drop=True),
        right=effective_selected.reset_index(drop=True),
    )
    add_table_check(
        checks,
        table_records,
        stats_record,
        "Effective inherited preprocessing statistics equal the frozen G2.1 statistics within one binary64 ULP",
    )
    serialization_only_count = sum(
        record.classification == "serialization_only" and record.passed
        for record in effective_stats_ulp_records
    )
    numerical_source_mismatch_count = sum(
        not record.passed for record in effective_stats_ulp_records
    )
    observed_ulp_distances = [
        record.ulp_distance
        for record in effective_stats_ulp_records
        if record.ulp_distance is not None
    ]
    maximum_observed_ulp_distance = (
        max(observed_ulp_distances) if observed_ulp_distances else 0
    )
    checks.add(
        "metadata.effective_inherited_statistics_ulp_policy",
        "preprocessing_metadata",
        "Only serialization-equivalent one-ULP differences are accepted for inherited numeric metadata",
        numerical_source_mismatch_count == 0
        and maximum_observed_ulp_distance <= 1,
        (
            f"maximum_observed_ulp_distance={maximum_observed_ulp_distance}, "
            f"serialization_only_difference_count={serialization_only_count}, "
            f"numerical_source_mismatch_count={numerical_source_mismatch_count}"
        ),
    )

    native_columns = (
        "axis",
        "feature_index",
        "feature_name",
        "default_model_input",
        "training_population_count",
        "training_observed_count",
        "training_missing_count",
        "imputation_median",
        "scaling_mean_after_imputation",
        "scaling_std_after_imputation",
        "std_replaced_with_one",
        "zero_observed_training_feature",
        "model_channel_neutralized",
    )
    native_record = compare_tables(
        comparison_id="g22_native_training_statistics_unchanged",
        left_name="Stage 04 v1.0.1 native statistics",
        right_name="Stage 04 v1.1 native statistics",
        left=old_native_stats.reset_index(drop=True),
        right=native_stats.reset_index(drop=True),
        columns=native_columns,
        atol=0.0,
        rtol=0.0,
    )
    add_table_check(
        checks,
        table_records,
        native_record,
        "All registered G2.2-native preprocessing statistics remain unchanged",
    )

    exact_float_comparisons = [
        record
        for record in array_records
        if record.left_dtype.startswith("float")
        or record.right_dtype.startswith("float")
    ]
    bitwise_float = all(record.bitwise_equal for record in exact_float_comparisons)
    checks.add(
        "equivalence.bitwise_float",
        "final_contract",
        "All compared floating-point tensors are bitwise equal",
        bitwise_float,
        f"non_bitwise={[record.comparison_id for record in exact_float_comparisons if not record.bitwise_equal]}",
        required=args.absolute_tolerance == 0.0 and args.relative_tolerance == 0.0,
    )
    checks.add(
        "equivalence.required_checks",
        "final_contract",
        "Every required Stage 04b check passes",
        checks.failure_count == 0,
        f"failure_count_before_final={checks.failure_count}",
    )

    source_records = unique_source_records(sources)
    git = git_state(repo_root)
    status = "PASS" if checks.passed else "FAIL"
    audit = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "stage": STAGE_NAME,
        "profile_name": PROFILE_NAME,
        "generated_at_utc": utc_now_iso(),
        "script": {
            "name": Path(__file__).name,
            "version": SCRIPT_VERSION,
            "sha256": hashes.sha256(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "pyarrow_version": getattr(pyarrow, "__version__", None),
        },
        "parameters": {
            "repo_root": str(repo_root),
            "g21_root": str(g21_root),
            "g22_root": str(g22_root),
            "old_g22_root": str(old_g22_root),
            "containment_root": str(containment_root),
            "g22_builder": str(g22_builder),
            "absolute_tolerance": args.absolute_tolerance,
            "relative_tolerance": args.relative_tolerance,
        },
        "git_state": git,
        "equivalence_contract": {
            "g21_profile": G21_PROFILE,
            "g22_profile": G22_PROFILE,
            "current_view": "g21_baseline_current",
            "history_view": "baseline_311",
            "relation_view": "spatial_only",
            "target_name": TARGET_NAME,
            "exact_node_axis": True,
            "exact_graph_and_shared_split_axis": graph_record.exact,
            "exact_baseline_history_time_axis": time_record.exact,
            "baseline_view_eligibility_exact": eligibility_record.exact,
            "current_tensor_equivalent": next(
                record.within_tolerance
                for record in array_records
                if record.comparison_id == "current_model_values"
            ),
            "history_tensor_equivalent": next(
                record.within_tolerance
                for record in array_records
                if record.comparison_id == "history_values"
            ),
            "targets_exact": next(
                record.bitwise_equal
                for record in array_records
                if record.comparison_id == "targets"
            ),
            "spatial_relation_exact": all(
                record.bitwise_equal
                for record in array_records
                if record.comparison_id.startswith("spatial_")
            )
            and spatial_table_record.exact,
            "bitwise_float_equivalence": bitwise_float,
            "effective_inherited_statistics_equivalent_with_one_ulp": stats_record.exact,
            "effective_inherited_statistics_maximum_observed_ulp_distance": maximum_observed_ulp_distance,
            "effective_inherited_statistics_serialization_only_difference_count": serialization_only_count,
            "effective_inherited_statistics_numerical_source_mismatch_count": numerical_source_mismatch_count,
            "test_loader_constructed": False,
            "test_predictions_evaluated": False,
            "ready_for_runtime_adapter_implementation": status == "PASS",
        },
        "counts": {
            "checks": len(checks.records),
            "required_failures": checks.failure_count,
            "warnings": checks.warning_count,
            "inspected_source_files": len(source_records),
            "array_comparisons": len(array_records),
            "table_comparisons": len(table_records),
            "effective_inherited_statistics_ulp_difference_records": len(effective_stats_ulp_records),
        },
        "checks": [asdict(record) for record in checks.records],
        "source_inventory": [asdict(record) for record in source_records],
        "array_comparisons": [asdict(record) for record in array_records],
        "table_comparisons": [asdict(record) for record in table_records],
        "effective_inherited_statistics_ulp_differences": [
            asdict(record) for record in effective_stats_ulp_records
        ],
    }

    frames = {
        "checks": pd.DataFrame([asdict(record) for record in checks.records]),
        "sources": pd.DataFrame([asdict(record) for record in source_records]),
        "arrays": pd.DataFrame([asdict(record) for record in array_records]),
        "tables": pd.DataFrame([asdict(record) for record in table_records]),
        "effective_stats_ulp": pd.DataFrame(
            [asdict(record) for record in effective_stats_ulp_records],
            columns=[field.name for field in fields(UlpDifferenceRecord)],
        ),
    }
    return audit, frames


# ---------------------------------------------------------------------------
# Output release
# ---------------------------------------------------------------------------


def render_report(audit: Mapping[str, Any]) -> str:
    status = audit.get("status", "FAIL")
    contract = audit.get("equivalence_contract", {})
    counts = audit.get("counts", {})
    failures = [
        record
        for record in audit.get("checks", [])
        if isinstance(record, Mapping)
        and record.get("required")
        and not record.get("passed")
    ]
    warnings = [
        record
        for record in audit.get("checks", [])
        if isinstance(record, Mapping)
        and not record.get("required")
        and not record.get("passed")
    ]

    lines = [
        f"# Stage 04b — {PROFILE_NAME}",
        "",
        "## Status",
        "",
        f"**{status}**",
        "",
        "## Compared compatibility profile",
        "",
        "- Current view: `g21_baseline_current`",
        "- History view: `baseline_311`",
        "- Relation view: `spatial_only`",
        "- Target: `water_drainage_count`",
        "",
        "## Equivalence conclusions",
        "",
        f"- Current tensor equivalent: {contract.get('current_tensor_equivalent')}",
        f"- History tensor equivalent: {contract.get('history_tensor_equivalent')}",
        f"- Targets exact: {contract.get('targets_exact')}",
        f"- Spatial relation exact: {contract.get('spatial_relation_exact')}",
        f"- Bitwise floating-point equivalence: {contract.get('bitwise_float_equivalence')}",
        f"- Effective inherited statistics equivalent within one ULP: {contract.get('effective_inherited_statistics_equivalent_with_one_ulp')}",
        f"- Maximum inherited-statistics ULP distance: {contract.get('effective_inherited_statistics_maximum_observed_ulp_distance')}",
        f"- Serialization-only inherited-statistics differences: {contract.get('effective_inherited_statistics_serialization_only_difference_count')}",
        f"- Numerical inherited-statistics source mismatches: {contract.get('effective_inherited_statistics_numerical_source_mismatch_count')}",
        f"- Test loader constructed: {contract.get('test_loader_constructed')}",
        f"- Test predictions evaluated: {contract.get('test_predictions_evaluated')}",
        "",
        "## Audit counts",
        "",
        f"- Checks: {counts.get('checks')}",
        f"- Required failures: {counts.get('required_failures')}",
        f"- Warnings: {counts.get('warnings')}",
        f"- Inspected source files: {counts.get('inspected_source_files')}",
        f"- Array comparisons: {counts.get('array_comparisons')}",
        f"- Table comparisons: {counts.get('table_comparisons')}",
        f"- Inherited-statistics ULP difference records: {counts.get('effective_inherited_statistics_ulp_difference_records')}",
        "",
    ]
    if failures:
        lines.extend(["## Required failures", ""])
        for record in failures:
            lines.append(
                f"- `{record.get('check_id')}` — {record.get('description')}: "
                f"{record.get('detail', '')}"
            )
        lines.append("")
    if warnings:
        lines.extend(["## Non-blocking warnings", ""])
        for record in warnings:
            lines.append(
                f"- `{record.get('check_id')}` — {record.get('description')}: "
                f"{record.get('detail', '')}"
            )
        lines.append("")
    lines.extend(
        [
            "## Integration boundary",
            "",
            (
                "A PASS permits implementation of the additive G2.2 runtime adapter. "
                "It does not prove that typed relations, the configured temporal "
                "architecture, visual hooks, training, checkpointing, or CUDA execution work."
                if status == "PASS"
                else "The runtime-adapter gate remains blocked until every required failure is resolved."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_release(
    *,
    output_root: Path,
    audit: dict[str, Any],
    frames: Mapping[str, pd.DataFrame],
    overwrite: bool,
) -> None:
    output_root = output_root.resolve()
    if output_root.exists() and not overwrite:
        raise FileExistsError(
            "Tensor-equivalence outputs already exist. Pass --overwrite-analysis "
            "to replace only the Stage 04b analysis release."
        )

    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    previous = output_root.parent / f".{output_root.name}.previous-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=False)

    try:
        checks_path = staging / "g21_tensor_equivalence_checks.csv"
        sources_path = staging / "g21_tensor_equivalence_source_inventory.csv"
        arrays_path = staging / "g21_tensor_equivalence_array_comparisons.csv"
        tables_path = staging / "g21_tensor_equivalence_table_comparisons.csv"
        ulp_path = staging / "effective_inherited_statistics_ulp_differences.csv"
        report_path = staging / "g21_tensor_equivalence_report.md"
        audit_path = staging / "g21_tensor_equivalence_in_v22_audit.json"

        frames["checks"].to_csv(checks_path, index=False)
        frames["sources"].to_csv(sources_path, index=False)
        frames["arrays"].to_csv(arrays_path, index=False)
        frames["tables"].to_csv(tables_path, index=False)
        frames["effective_stats_ulp"].to_csv(ulp_path, index=False)
        report_path.write_text(render_report(audit), encoding="utf-8")

        hashes = HashCache()
        output_files = [
            checks_path,
            sources_path,
            arrays_path,
            tables_path,
            ulp_path,
            report_path,
        ]
        audit["outputs"] = {
            path.relative_to(staging).as_posix(): output_record(staging, path, hashes)
            for path in output_files
        }
        write_json(audit_path, audit)

        if output_root.exists():
            if previous.exists():
                shutil.rmtree(previous)
            output_root.rename(previous)
        staging.rename(output_root)
        if previous.exists():
            shutil.rmtree(previous)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        if previous.exists() and not output_root.exists():
            previous.rename(output_root)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate frozen G2/G2.1 tensor equivalence inside the Stage 04 G2.2 "
            "compatibility views."
        )
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Repository root. Defaults to the current directory.",
    )
    parser.add_argument(
        "--g21-root",
        default=str(DEFAULT_G21_ROOT),
        help="Frozen G2.1 model-input root, relative to --repo-root unless absolute.",
    )
    parser.add_argument(
        "--g22-root",
        default=str(DEFAULT_G22_ROOT),
        help="Sealed G2.2 Stage 04 model-input root.",
    )
    parser.add_argument(
        "--old-g22-root",
        default=str(DEFAULT_OLD_G22_ROOT),
        help="Immutable Stage 04 v1.0.1 root used for native-statistics parity.",
    )
    parser.add_argument(
        "--containment-root",
        default=str(DEFAULT_CONTAINMENT_ROOT),
        help="Stage 03b containment-validation root.",
    )
    parser.add_argument(
        "--g22-builder",
        default=str(DEFAULT_G22_BUILDER),
        help="Path to the sealed Stage 04 G2.2 builder source.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Separate Stage 04b analysis output root.",
    )
    parser.add_argument(
        "--absolute-tolerance",
        type=float,
        default=0.0,
        help="Absolute tolerance for floating tensor comparisons. Default: 0.",
    )
    parser.add_argument(
        "--relative-tolerance",
        type=float,
        default=0.0,
        help="Relative tolerance for floating tensor comparisons. Default: 0.",
    )
    parser.add_argument(
        "--overwrite-analysis",
        action="store_true",
        help="Replace only the Stage 04b analysis release if it already exists.",
    )
    args = parser.parse_args(argv)
    if args.absolute_tolerance < 0.0 or args.relative_tolerance < 0.0:
        parser.error("Comparison tolerances must be non-negative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(args.repo_root).expanduser().resolve()
    output_root = resolve_repo_path(repo_root, Path(args.output_root))

    print("=" * 100, flush=True)
    print("STAGE 04B — G2/G2.1 TENSOR EQUIVALENCE IN G2.2", flush=True)
    print("=" * 100, flush=True)
    print(f"Repository root: {repo_root}", flush=True)
    print(f"G2.1 root: {resolve_repo_path(repo_root, Path(args.g21_root))}", flush=True)
    print(f"G2.2 v1.1 root: {resolve_repo_path(repo_root, Path(args.g22_root))}", flush=True)
    print(f"G2.2 v1.0.1 root: {resolve_repo_path(repo_root, Path(args.old_g22_root))}", flush=True)
    print(f"Output root: {output_root}", flush=True)
    print(flush=True)

    try:
        audit, frames = run_audit(args)
        write_release(
            output_root=output_root,
            audit=audit,
            frames=frames,
            overwrite=args.overwrite_analysis,
        )
    except Exception as exc:
        print(flush=True)
        print("STAGE 04B STOPPED", flush=True)
        print(f"{type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("V22_STAGE04B_TRACEBACK") == "1":
            traceback.print_exc()
        return 1

    print(flush=True)
    print("=" * 100, flush=True)
    print(f"FINAL STATUS: {audit['status']}", flush=True)
    print(f"Audit: {output_root / 'g21_tensor_equivalence_in_v22_audit.json'}", flush=True)
    print(f"Report: {output_root / 'g21_tensor_equivalence_report.md'}", flush=True)
    print("=" * 100, flush=True)
    return 0 if audit["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
