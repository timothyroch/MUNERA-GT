#!/usr/bin/env python3
"""
Stage 04 — Compile the sealed G2.2 information-enrichment release into model inputs.

This stage consumes the read-only Stage 03 ``assembled`` release and produces a
model-neutral tensor pack for the V2 hazard-conditioned functional UGNN. It does
not train a model and it does not modify the sealed source release.

Core contracts
--------------
- 53 graph samples, one per target month
- 484 census-tract nodes per graph in frozen benchmark order
- 462 current-state candidate value channels plus 462 observation indicators
- 158 history candidate channels over a configurable trailing context window
- training-only median imputation and z-score scaling
- explicit masks retained before imputation
- named G2.1-compatible and G2.2 ablation views compiled as channel indices
- spatial-adjacency, D8 surface-flow, and shared-cuvette relations preserved
- targets, supervision, and split assignments remain unchanged

The default output profile stores every candidate channel once. Experiment views
select channel indices without rebuilding or refitting the underlying tensors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    import pyarrow  # type: ignore
except Exception:  # pragma: no cover - dependency diagnostic only
    pyarrow = None


SCRIPT_VERSION = "1.1.0"
SCHEMA_VERSION = "1.1"
RELEASE_VERSION = "stage04_v1_1"
STAGE_NAME = "04_build_v22_model_inputs"
PROFILE_NAME = "v2_pluvial_drainage_graph_v22_information_enriched"
SOURCE_PROFILE_NAME = "v22_information_enriched"

EXPECTED_TRACTS = 484
EXPECTED_GRAPHS = 53
EXPECTED_CURRENT_CANDIDATES = 462
EXPECTED_CURRENT_DEFAULT = 445
EXPECTED_HISTORY_CANDIDATES = 158
EXPECTED_HISTORY_DEFAULT = 137
EXPECTED_RELATIONS = {
    "spatial_adjacency": 2300,
    "d8_surface_flow": 2138,
    "shared_cuvette": 2540,
}

TARGET_NAME = "water_drainage_count"
TARGET_HORIZON = "next_1_month"
HAZARD_NAME = "pluvial_flood"
STABLE_HAZARD_ID = 120
NODE_TYPE = "census_tract"
NODE_TYPE_ID = 0

DEFAULT_ASSEMBLED_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/"
    "v22_information_enrichment/assembled"
)
DEFAULT_CONTAINMENT_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/"
    "v22_information_enrichment/containment_validation"
)
DEFAULT_G21_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v0"
)
DEFAULT_EXISTING_G22_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v22_information_enriched"
)
DEFAULT_OUTPUT_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v22_information_enriched_v1_1"
)
G21_BUILDER_SOURCE = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/03_build_v2_training_inputs.py"
)
G21_BUILDER_SHA256 = (
    "cd2aac1a347954c8ef0fef1bf44346d20c6bedd9ba9c1ade62d0d3e57dec97a2"
)
G21_EXPECTED_VERSION = "1.0.2"
G22_V1_EXPECTED_VERSION = "1.0.1"
HISTORY_FAMILIES = ("base_311", "era5", "overflow")
HISTORY_VIEW_FAMILIES = {
    "baseline_311": ("base_311",),
    "baseline_311_plus_era5": ("base_311", "era5"),
    "baseline_311_plus_overflow": ("base_311", "overflow"),
    "full_311_era5_overflow": HISTORY_FAMILIES,
    "all_history_candidates": HISTORY_FAMILIES,
}

ASSEMBLED_INPUTS = {
    "nodes": "nodes/tract_nodes.parquet",
    "supervision": "supervision/tract_month_supervision_index.parquet",
    "target": "targets/water_drainage_target.parquet",
    "splits": "splits/split_assignments.parquet",
    "current": "current/tract_month_current_state_all_candidates.parquet",
    "current_mask": "current/tract_month_current_observed_mask.parquet",
    "current_metadata": "current/tract_month_current_metadata.parquet",
    "history": "history/tract_month_history_context_all_candidates.parquet",
    "history_mask": "history/tract_month_history_context_observed_mask.parquet",
    "history_metadata": "history/tract_month_history_context_metadata.parquet",
    "feature_manifest": "metadata/feature_manifest.csv",
    "views": "metadata/feature_and_ablation_views.json",
    "relation_manifest": "metadata/relation_manifest.json",
    "schema": "metadata/information_enrichment_schema.json",
    "audit": "metadata/information_enrichment_audit.json",
    "spatial_adjacency": "relations/spatial_adjacency.parquet",
    "d8_surface_flow": "relations/d8_surface_flow.parquet",
    "shared_cuvette": "relations/shared_cuvette.parquet",
}

CONTAINMENT_AUDIT = "g21_containment_in_v22_audit.json"

G21_REQUIRED = {
    "audit": "metadata/training_input_audit.json",
    "manifest": "metadata/dataset_manifest.json",
    "feature_contract": "metadata/feature_contract.json",
    "preprocessing_contract": "preprocessing/preprocessing_contract.json",
    "training_statistics": "preprocessing/training_statistics.csv",
    "node_index": "indices/node_index.parquet",
    "graph_index": "indices/graph_sample_index.parquet",
    "history_time_index": "indices/history_time_index.parquet",
    "current_values": "features/current_node_values.npy",
    "current_mask": "features/current_node_observed_mask.npy",
    "history_values": "history/history_values.npy",
    "history_timestep_mask": "history/history_timestep_mask.npy",
    "history_feature_mask": "history/history_feature_observed_mask.npy",
    "targets": "targets/targets.npy",
    "target_mask": "targets/target_mask.npy",
}

G22_V1_REQUIRED = {
    "audit": "metadata/model_input_audit.json",
    "manifest": "metadata/dataset_manifest.json",
    "training_statistics": "preprocessing/training_statistics.csv",
}

IDENTITY_COLUMNS = (
    "zone_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
)

CURRENT_METADATA_COLUMNS = (
    "zone_id",
    "example_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
    "history_cutoff_period_month",
    "prediction_origin_period_month",
    "target_period_month",
    "forecast_horizon_months",
    "temporal_split",
    "random_debug_split",
    "spatial_block_split",
    "magnitude_class_temporal",
    "magnitude_class_random_debug",
    "magnitude_class_spatial_block",
    "history_row_available",
    "snapshot_available",
    "graph_index",
    "node_index",
)

HISTORY_METADATA_COLUMNS = (
    "zone_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
    "context_period_month",
    "context_period_ordinal",
)


class Stage04Error(RuntimeError):
    """Raised when a Stage 04 reproducibility or scientific invariant fails."""


@dataclass(frozen=True)
class FittedTransform:
    feature_names: tuple[str, ...]
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    observed_count: np.ndarray
    population_count: np.ndarray
    scale_was_replaced: np.ndarray
    zero_observed: np.ndarray
    default_enabled: np.ndarray

    def transform(
        self,
        values: np.ndarray,
        observed_mask: np.ndarray,
        *,
        zero_where_unavailable: bool = False,
    ) -> np.ndarray:
        values_array = np.asarray(values, dtype=np.float64)
        mask_array = np.asarray(observed_mask, dtype=bool)
        if values_array.shape != mask_array.shape:
            raise Stage04Error("Transform values and mask shapes differ.")
        if values_array.shape[-1] != len(self.feature_names):
            raise Stage04Error("Transform feature width differs from fitted axis.")

        result = values_array.copy()
        for index in range(result.shape[-1]):
            channel = result[..., index]
            valid = mask_array[..., index] & np.isfinite(channel)
            channel[~valid] = self.median[index]
            channel -= self.mean[index]
            channel /= self.scale[index]
            if self.zero_observed[index]:
                channel[...] = 0.0
            elif zero_where_unavailable:
                channel[~valid] = 0.0
            result[..., index] = channel

        if not np.isfinite(result).all():
            raise Stage04Error("Preprocessing produced non-finite model values.")
        return result.astype(np.float32, copy=False)


# =============================================================================
# Generic utilities
# =============================================================================


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def json_fingerprint(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise Stage04Error(f"Unable to read JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise Stage04Error(f"JSON root must be an object: {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(array), allow_pickle=False)


def resolve_path(repo_root: Path, value: Path) -> Path:
    candidate = value if value.is_absolute() else repo_root / value
    return candidate.resolve()


def require_file(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise Stage04Error(f"Missing or empty {label}: {path}")


def require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise Stage04Error(f"{label} is missing required columns: {missing}")


def require_unique(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    duplicates = frame.duplicated(list(columns), keep=False)
    if bool(duplicates.any()):
        examples = frame.loc[duplicates, list(columns)].head(20).to_dict("records")
        raise Stage04Error(
            f"{label} contains duplicate keys {tuple(columns)}. Examples: {examples}"
        )


def require_exact_order(
    observed: Sequence[Any],
    expected: Sequence[Any],
    label: str,
) -> None:
    observed_list = list(observed)
    expected_list = list(expected)
    if observed_list == expected_list:
        return
    maximum = max(len(observed_list), len(expected_list))
    for index in range(maximum):
        left = observed_list[index] if index < len(observed_list) else None
        right = expected_list[index] if index < len(expected_list) else None
        if left != right:
            raise Stage04Error(
                f"{label} order mismatch at {index}: observed={left!r}, expected={right!r}."
            )
    raise Stage04Error(f"{label} order mismatch.")


def period(value: Any, *, label: str) -> pd.Period:
    try:
        return pd.Period(str(value), freq="M")
    except Exception as exc:
        raise Stage04Error(f"Invalid monthly period in {label}: {value!r}") from exc


def period_start_iso(value: pd.Period) -> str:
    return value.start_time.to_pydatetime().replace(tzinfo=timezone.utc).isoformat()


def period_end_iso(value: pd.Period) -> str:
    timestamp = value.to_timestamp(how="end").floor("us").to_pydatetime()
    return timestamp.replace(tzinfo=timezone.utc).isoformat()


def target_start_iso(value: pd.Period) -> str:
    timestamp = value.start_time.to_pydatetime().replace(tzinfo=timezone.utc)
    return timestamp.replace(microsecond=1).isoformat()


def output_record(root: Path, path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        record["shape"] = list(array.shape)
        record["dtype"] = str(array.dtype)
    return record


def bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    normalized = series.astype(str).str.strip().str.casefold()
    return normalized.isin({"true", "1", "yes", "y"})


# =============================================================================
# Source verification
# =============================================================================


def audit_records_by_path(audit: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    outputs = audit.get("outputs")
    if not isinstance(outputs, Mapping):
        raise Stage04Error("Source audit.outputs must be an object.")
    records: dict[str, Mapping[str, Any]] = {}
    for key, value in outputs.items():
        if not isinstance(value, Mapping):
            continue
        raw_path = value.get("path") or value.get("relative_path") or key
        if isinstance(raw_path, str):
            normalized = raw_path.replace("\\", "/")
            if "/assembled/" in normalized:
                normalized = normalized.split("/assembled/", 1)[1]
            records[normalized.lstrip("/")] = value
    return records


def verify_assembled_release(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    for label, relative in ASSEMBLED_INPUTS.items():
        require_file(root / relative, f"assembled input {label}")

    audit = read_json(root / ASSEMBLED_INPUTS["audit"])
    schema = read_json(root / ASSEMBLED_INPUTS["schema"])
    if audit.get("status") != "PASS":
        raise Stage04Error(
            f"Stage 03 audit status must be PASS, observed {audit.get('status')!r}."
        )
    if audit.get("profile_name") != SOURCE_PROFILE_NAME:
        raise Stage04Error(
            f"Expected source profile {SOURCE_PROFILE_NAME!r}, observed "
            f"{audit.get('profile_name')!r}."
        )
    if not bool(
        audit.get("readiness", {}).get("ready_for_04_build_v22_model_inputs")
    ):
        raise Stage04Error("Stage 03 audit does not declare Stage 04 readiness.")

    records = audit_records_by_path(audit)
    required_relpaths = set(ASSEMBLED_INPUTS.values()) - {
        ASSEMBLED_INPUTS["audit"]
    }
    missing_records = sorted(required_relpaths - set(records))
    if missing_records:
        raise Stage04Error(
            f"Stage 03 audit does not record required outputs: {missing_records}"
        )

    for relative in sorted(required_relpaths):
        expected = records[relative].get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise Stage04Error(f"Invalid Stage 03 hash record for {relative}.")
        observed = sha256_file(root / relative)
        if observed != expected:
            raise Stage04Error(
                f"Stage 03 hash mismatch for {relative}: "
                f"observed={observed}, expected={expected}."
            )

    dimensions = schema.get("dimensions", {})
    expected_dimensions = {
        "tract_count": EXPECTED_TRACTS,
        "target_month_count": EXPECTED_GRAPHS,
        "target_row_count": EXPECTED_TRACTS * EXPECTED_GRAPHS,
        "current_all_candidate_feature_count": EXPECTED_CURRENT_CANDIDATES,
        "current_default_feature_count": EXPECTED_CURRENT_DEFAULT,
        "history_all_candidate_feature_count": EXPECTED_HISTORY_CANDIDATES,
        "history_default_feature_count": EXPECTED_HISTORY_DEFAULT,
    }
    for key, expected in expected_dimensions.items():
        if dimensions.get(key) != expected:
            raise Stage04Error(
                f"Stage 03 schema {key}={dimensions.get(key)!r}, expected {expected}."
            )
    return audit, schema


def verify_containment_audit(root: Path, *, required: bool) -> dict[str, Any] | None:
    path = root / CONTAINMENT_AUDIT
    if not path.is_file():
        if required:
            raise Stage04Error(
                "Missing G2/G2.1 containment audit. Run "
                "03b_validate_g21_containment_in_v22.py first."
            )
        return None

    audit = read_json(path)
    contract = audit.get("containment_contract", {})
    if audit.get("status") != "PASS":
        raise Stage04Error(
            f"Containment audit status must be PASS, observed {audit.get('status')!r}."
        )
    required_contract = {
        "old_current_values_and_masks_exact": True,
        "old_targets_exact": True,
        "old_splits_exact": True,
        "old_supervision_exact": True,
        "old_spatial_relation_exact": True,
        "g21_compatibility_views_exact": True,
        "v22_is_strict_information_superset": True,
        "ready_for_04_build_v22_model_inputs": True,
    }
    failures = [
        key for key, expected in required_contract.items()
        if contract.get(key) is not expected
    ]
    if failures:
        raise Stage04Error(
            f"Containment audit is missing required PASS contracts: {failures}"
        )

    outputs = audit.get("outputs", {})
    if isinstance(outputs, Mapping):
        for key, record in outputs.items():
            if not isinstance(record, Mapping):
                continue
            relative = record.get("relative_path") or key
            expected_hash = record.get("sha256")
            if not isinstance(relative, str) or not isinstance(expected_hash, str):
                continue
            output_path = root / relative
            require_file(output_path, f"containment output {relative}")
            observed_hash = sha256_file(output_path)
            if observed_hash != expected_hash:
                raise Stage04Error(
                    f"Containment output hash mismatch for {relative}."
                )
    return audit


def verify_declared_output_hashes(
    root: Path,
    audit: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, dict[str, Any]]:
    outputs = audit.get("outputs")
    if not isinstance(outputs, Mapping) or not outputs:
        raise Stage04Error(f"{label} audit does not declare outputs.")
    verified: dict[str, dict[str, Any]] = {}
    for key, record in outputs.items():
        if not isinstance(record, Mapping):
            raise Stage04Error(f"{label} output record {key!r} is invalid.")
        relative = record.get("relative_path") or key
        expected_hash = record.get("sha256")
        expected_size = record.get("size_bytes")
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise Stage04Error(f"{label} output record {key!r} is incomplete.")
        path = root / relative
        require_file(path, f"{label} output {relative}")
        observed_size = path.stat().st_size
        if expected_size is not None and observed_size != int(expected_size):
            raise Stage04Error(
                f"{label} output size mismatch for {relative}: "
                f"{observed_size} != {expected_size}."
            )
        observed_hash = sha256_file(path)
        if observed_hash != expected_hash:
            raise Stage04Error(f"{label} output hash mismatch for {relative}.")
        verified[relative] = {
            "sha256": observed_hash,
            "size_bytes": observed_size,
        }
    return verified


def fingerprint_verified_release(
    root: Path,
    audit_path: Path,
    verified_outputs: Mapping[str, Mapping[str, Any]],
) -> str:
    return json_fingerprint(
        {
            "root": str(root),
            "audit_sha256": sha256_file(audit_path),
            "outputs": {
                key: dict(value) for key, value in sorted(verified_outputs.items())
            },
        }
    )


def verify_frozen_g21_release(repo_root: Path, g21_root: Path) -> dict[str, Any]:
    builder_source = repo_root / G21_BUILDER_SOURCE
    require_file(builder_source, "frozen G2.1 builder source")
    observed_builder_hash = sha256_file(builder_source)
    if observed_builder_hash != G21_BUILDER_SHA256:
        raise Stage04Error(
            "Frozen G2.1 builder source hash mismatch: "
            f"{observed_builder_hash} != {G21_BUILDER_SHA256}."
        )
    for relative in G21_REQUIRED.values():
        require_file(g21_root / relative, f"frozen G2.1 artifact {relative}")
    audit_path = g21_root / G21_REQUIRED["audit"]
    audit = read_json(audit_path)
    script = audit.get("script", {})
    if audit.get("status") != "PASS":
        raise Stage04Error("Frozen G2.1 audit status is not PASS.")
    if (
        script.get("name") != G21_BUILDER_SOURCE.name
        or script.get("version") != G21_EXPECTED_VERSION
        or script.get("sha256") != G21_BUILDER_SHA256
    ):
        raise Stage04Error(f"Frozen G2.1 builder identity differs: {script}")
    outputs = verify_declared_output_hashes(g21_root, audit, label="frozen G2.1")
    feature_contract = read_json(g21_root / G21_REQUIRED["feature_contract"])
    statistics = pd.read_csv(g21_root / G21_REQUIRED["training_statistics"])
    required_statistics = (
        "feature_family",
        "feature_index",
        "feature_name",
        "training_observed_count",
        "imputation_median",
        "scaling_mean_after_imputation",
        "scaling_std_after_imputation",
        "std_replaced_with_one",
    )
    require_columns(statistics, required_statistics, "frozen G2.1 statistics")
    require_unique(
        statistics,
        ("feature_family", "feature_index"),
        "frozen G2.1 statistics",
    )
    return {
        "root": g21_root,
        "audit": audit,
        "audit_path": audit_path,
        "outputs": outputs,
        "fingerprint": fingerprint_verified_release(g21_root, audit_path, outputs),
        "builder_source": builder_source,
        "builder_sha256": observed_builder_hash,
        "feature_contract": feature_contract,
        "statistics": statistics,
    }


def verify_existing_g22_release(root: Path) -> dict[str, Any]:
    for relative in G22_V1_REQUIRED.values():
        require_file(root / relative, f"existing G2.2 Stage 04 artifact {relative}")
    audit_path = root / G22_V1_REQUIRED["audit"]
    audit = read_json(audit_path)
    if audit.get("status") != "PASS":
        raise Stage04Error("Existing G2.2 Stage 04 audit status is not PASS.")
    script = audit.get("script", {})
    if script.get("version") != G22_V1_EXPECTED_VERSION:
        raise Stage04Error(
            "Existing G2.2 Stage 04 release has an unexpected builder version: "
            f"{script.get('version')!r}."
        )
    outputs = verify_declared_output_hashes(root, audit, label="existing G2.2 Stage 04")
    return {
        "root": root,
        "audit": audit,
        "audit_path": audit_path,
        "outputs": outputs,
        "fingerprint": fingerprint_verified_release(root, audit_path, outputs),
        "statistics": pd.read_csv(root / G22_V1_REQUIRED["training_statistics"]),
    }


def strip_g22_current_prefix(name: str) -> str:
    for prefix in ("base_static__", "base_snapshot__"):
        if str(name).startswith(prefix):
            return str(name)[len(prefix):]
    return str(name)


def strip_g22_history_prefix(name: str) -> str:
    prefix = "history311__"
    return str(name)[len(prefix):] if str(name).startswith(prefix) else str(name)


def resolve_inherited_channel_mappings(
    axes: Mapping[str, Any],
    frozen_contract: Mapping[str, Any],
) -> dict[str, Any]:
    old_current = tuple(
        str(value)
        for value in frozen_contract["current_node_features"]["raw_feature_names"]
    )
    old_history = tuple(
        str(value) for value in frozen_contract["history_features"]["feature_names"]
    )
    current_lookup = {
        strip_g22_current_prefix(name): index
        for index, name in enumerate(axes["current"])
    }
    history_lookup = {
        strip_g22_history_prefix(name): index
        for index, name in enumerate(axes["history"])
    }
    missing_current = [name for name in old_current if name not in current_lookup]
    missing_history = [name for name in old_history if name not in history_lookup]
    if missing_current or missing_history:
        raise Stage04Error(
            "Inherited feature mappings are incomplete. "
            f"current={missing_current}, history={missing_history}."
        )
    current_indices = np.asarray(
        [current_lookup[name] for name in old_current], dtype=np.int64
    )
    history_indices = np.asarray(
        [history_lookup[name] for name in old_history], dtype=np.int64
    )
    if tuple(strip_g22_current_prefix(axes["current"][int(i)]) for i in current_indices) != old_current:
        raise Stage04Error("Inherited current feature order differs from frozen G2.1.")
    if tuple(strip_g22_history_prefix(axes["history"][int(i)]) for i in history_indices) != old_history:
        raise Stage04Error("Inherited history feature order differs from frozen G2.1.")
    return {
        "current_names": old_current,
        "history_names": old_history,
        "current_indices": current_indices,
        "history_indices": history_indices,
        "current_native_indices": np.asarray(
            [i for i in range(len(axes["current"])) if i not in set(current_indices.tolist())],
            dtype=np.int64,
        ),
        "history_native_indices": np.asarray(
            [i for i in range(len(axes["history"])) if i not in set(history_indices.tolist())],
            dtype=np.int64,
        ),
    }


def build_history_family_semantics(
    *,
    history_metadata: pd.DataFrame,
    nodes: pd.DataFrame,
    graph_index: pd.DataFrame,
    history_length: int,
) -> dict[str, Any]:
    required = (
        "zone_id",
        "context_period_month",
        "base_311_source_period_month",
        "base_311_available_from_period_month",
        "base_311_row_available",
        "era5_source_period_month",
        "era5_row_available",
        "overflow_source_period_month",
        "overflow_row_available",
    )
    require_columns(history_metadata, required, "history context metadata")
    require_unique(
        history_metadata,
        ("zone_id", "context_period_month"),
        "history context metadata",
    )
    work = history_metadata.copy()
    work["zone_id"] = work["zone_id"].astype(str)
    work["__context"] = work["context_period_month"].map(
        lambda value: period(value, label="history metadata context")
    )
    node_ids = nodes["zone_id"].astype(str).tolist()
    context_payload: dict[pd.Period, dict[str, Any]] = {}
    for context, part in work.groupby("__context", sort=True):
        if len(part) != EXPECTED_TRACTS:
            raise Stage04Error(
                f"History metadata context {context} does not contain 484 rows."
            )
        aligned = part.set_index("zone_id").loc[node_ids]
        availability = {
            family: aligned[f"{family}_row_available"].fillna(False).astype(bool).to_numpy()
            for family in HISTORY_FAMILIES
        }
        context_payload[context] = {
            "availability": availability,
            "base_source": aligned["base_311_source_period_month"].tolist(),
            "base_available": aligned["base_311_available_from_period_month"].tolist(),
        }

    contexts = tuple(sorted(context_payload))
    family_mask = np.zeros(
        (len(graph_index), EXPECTED_TRACTS, history_length, len(HISTORY_FAMILIES)),
        dtype=bool,
    )
    baseline_time_rows: list[dict[str, Any]] = []
    for graph_row in graph_index.itertuples(index=False):
        graph_id = int(graph_row.graph_index)
        origin = period(
            graph_row.prediction_origin_period_month,
            label="history family prediction origin",
        )
        selected = [context for context in contexts if context <= origin][-history_length:]
        left_padding = history_length - len(selected)
        for position in range(history_length):
            selected_index = position - left_padding
            if selected_index < 0:
                baseline_time_rows.append(
                    {
                        "graph_index": graph_id,
                        "history_position": position,
                        "period_month": None,
                        "period_ordinal": -1,
                        "timestep_available": False,
                    }
                )
                continue
            context = selected[selected_index]
            payload = context_payload[context]
            for family_index, family in enumerate(HISTORY_FAMILIES):
                family_mask[graph_id, :, position, family_index] = payload[
                    "availability"
                ][family]
            base_available = payload["availability"]["base_311"]
            if bool(base_available.any()) and not bool(base_available.all()):
                raise Stage04Error(
                    f"Baseline-311 row availability is not uniform in context {context}."
                )
            if bool(base_available.all()):
                source_values = {
                    str(value) for value in payload["base_source"] if pd.notna(value)
                }
                available_values = {
                    str(value) for value in payload["base_available"] if pd.notna(value)
                }
                if len(source_values) != 1 or len(available_values) != 1:
                    raise Stage04Error(
                        f"Baseline-311 source semantics are not graph-uniform at {context}."
                    )
                source = period(next(iter(source_values)), label="baseline source month")
                available = period(
                    next(iter(available_values)), label="baseline availability month"
                )
                if available != context:
                    raise Stage04Error(
                        f"Baseline availability {available} does not equal context {context}."
                    )
                baseline_time_rows.append(
                    {
                        "graph_index": graph_id,
                        "history_position": position,
                        "period_month": str(source),
                        "period_ordinal": int(source.ordinal),
                        "timestep_available": True,
                    }
                )
            else:
                baseline_time_rows.append(
                    {
                        "graph_index": graph_id,
                        "history_position": position,
                        "period_month": None,
                        "period_ordinal": -1,
                        "timestep_available": False,
                    }
                )

    family_lookup = {name: index for index, name in enumerate(HISTORY_FAMILIES)}
    view_masks: dict[str, np.ndarray] = {}
    view_eligibility: dict[str, pd.DataFrame] = {}
    temporal_train = graph_index["temporal_split"].astype(str).eq("train").to_numpy()
    for view_name, families in HISTORY_VIEW_FAMILIES.items():
        indices = [family_lookup[family] for family in families]
        mask = family_mask[..., indices].any(axis=-1)
        view_masks[view_name] = mask
        rows: list[dict[str, Any]] = []
        for graph_id in range(len(graph_index)):
            position_available = mask[graph_id].any(axis=0)
            count = int(position_available.sum())
            rows.append(
                {
                    "graph_index": graph_id,
                    "history_timestep_count": count,
                    "has_nonempty_history": count > 0,
                    "history_window_fully_populated": count == history_length,
                    "model_eligible": count > 0,
                    "default_training_eligible": bool(count > 0 and temporal_train[graph_id]),
                }
            )
        view_eligibility[view_name] = pd.DataFrame(rows)
    full_mask = view_masks["full_311_era5_overflow"]
    if not np.array_equal(full_mask, family_mask.any(axis=-1)):
        raise Stage04Error("Full history mask does not equal the family union.")
    return {
        "family_mask": family_mask,
        "view_masks": view_masks,
        "view_eligibility": view_eligibility,
        "baseline_time_index": pd.DataFrame(baseline_time_rows),
    }


def overlay_frozen_g21_channels(
    *,
    g21_root: Path,
    mappings: Mapping[str, Any],
    current_standardized_native: np.ndarray,
    current_observed_mask: np.ndarray,
    history_values_native: np.ndarray,
    history_feature_mask: np.ndarray,
    baseline_timestep_mask: np.ndarray,
    baseline_time_index: pd.DataFrame,
) -> dict[str, Any]:
    frozen_current = np.load(g21_root / G21_REQUIRED["current_values"], allow_pickle=False)
    frozen_current_mask = np.load(g21_root / G21_REQUIRED["current_mask"], allow_pickle=False)
    frozen_history = np.load(g21_root / G21_REQUIRED["history_values"], allow_pickle=False)
    frozen_history_timestep = np.load(
        g21_root / G21_REQUIRED["history_timestep_mask"], allow_pickle=False
    )
    frozen_history_mask = np.load(
        g21_root / G21_REQUIRED["history_feature_mask"], allow_pickle=False
    )
    frozen_time_index = pd.read_parquet(g21_root / G21_REQUIRED["history_time_index"])

    current_indices = np.asarray(mappings["current_indices"], dtype=np.int64)
    history_indices = np.asarray(mappings["history_indices"], dtype=np.int64)
    selected_current_mask = np.take(current_observed_mask, current_indices, axis=-1)
    selected_history_mask = np.take(history_feature_mask, history_indices, axis=-1)
    if not np.array_equal(selected_current_mask, frozen_current_mask):
        raise Stage04Error("Inherited current observation masks differ from frozen G2.1.")
    if not np.array_equal(selected_history_mask, frozen_history_mask):
        raise Stage04Error("Inherited history feature masks differ from frozen G2.1.")
    if not np.array_equal(baseline_timestep_mask, frozen_history_timestep):
        raise Stage04Error("Replayed baseline-311 timestep mask differs from frozen G2.1.")
    expected_time_columns = (
        "graph_index",
        "history_position",
        "period_month",
        "period_ordinal",
        "timestep_available",
    )
    require_columns(frozen_time_index, expected_time_columns, "frozen history time index")
    require_columns(baseline_time_index, expected_time_columns, "replayed history time index")
    left = frozen_time_index[list(expected_time_columns)].reset_index(drop=True)
    right = baseline_time_index[list(expected_time_columns)].reset_index(drop=True)
    if not left.equals(right):
        raise Stage04Error("Replayed baseline-311 time index differs from frozen G2.1.")

    current_standardized = np.asarray(current_standardized_native, dtype=np.float32).copy()
    current_standardized[..., current_indices] = frozen_current[..., : len(current_indices)]
    current_model_values = np.concatenate(
        (current_standardized, current_observed_mask.astype(np.float32)), axis=-1
    ).astype(np.float32, copy=False)
    indicator_indices = current_indices + current_standardized.shape[-1]
    current_model_values[..., indicator_indices] = frozen_current[..., len(current_indices) :]

    history_values = np.asarray(history_values_native, dtype=np.float32).copy()
    history_values[..., history_indices] = frozen_history
    history_mask_effective = np.asarray(history_feature_mask, dtype=bool).copy()
    history_mask_effective[..., history_indices] = frozen_history_mask

    if not np.array_equal(
        np.take(current_model_values, np.concatenate((current_indices, indicator_indices)), axis=-1),
        frozen_current,
    ):
        raise Stage04Error("Final inherited current model channels are not bitwise exact.")
    if not np.array_equal(np.take(history_values, history_indices, axis=-1), frozen_history):
        raise Stage04Error("Final inherited history channels are not bitwise exact.")
    return {
        "current_standardized": current_standardized,
        "current_model_values": current_model_values,
        "history_values": history_values,
        "history_feature_mask": history_mask_effective,
        "frozen_current": frozen_current,
        "frozen_history": frozen_history,
        "frozen_history_timestep": frozen_history_timestep,
        "frozen_time_index": frozen_time_index,
    }


def effective_statistics_rows(
    *,
    axes: Mapping[str, Any],
    mappings: Mapping[str, Any],
    current_native: FittedTransform,
    history_native: FittedTransform,
    frozen_statistics: pd.DataFrame,
    frozen_train_population_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    native_rows = transform_rows(current_native, axis="current") + transform_rows(
        history_native, axis="history"
    )
    effective = [dict(row) for row in native_rows]
    provenance: list[dict[str, Any]] = []
    frozen_lookup = {
        (str(row.feature_family), int(row.feature_index)): row
        for row in frozen_statistics.itertuples(index=False)
    }
    current_old_by_new = {
        int(new): old for old, new in enumerate(mappings["current_indices"])
    }
    history_old_by_new = {
        int(new): old for old, new in enumerate(mappings["history_indices"])
    }
    for row in effective:
        axis = str(row["axis"])
        index = int(row["feature_index"])
        old_index = (
            current_old_by_new.get(index)
            if axis == "current"
            else history_old_by_new.get(index)
        )
        if old_index is None:
            row.update(
                {
                    "transformation_policy": "g22_native_training_fit",
                    "source_profile": SOURCE_PROFILE_NAME,
                    "source_feature_index": index,
                    "source_feature_name": row["feature_name"],
                }
            )
        else:
            family = "current_node" if axis == "current" else "history"
            old = frozen_lookup[(family, int(old_index))]
            row.update(
                {
                    "training_population_count": frozen_train_population_count,
                    "training_observed_count": int(old.training_observed_count),
                    "training_missing_count": int(
                        frozen_train_population_count - int(old.training_observed_count)
                    ),
                    "imputation_median": float(old.imputation_median),
                    "scaling_mean_after_imputation": float(
                        old.scaling_mean_after_imputation
                    ),
                    "scaling_std_after_imputation": float(
                        old.scaling_std_after_imputation
                    ),
                    "std_replaced_with_one": bool(old.std_replaced_with_one),
                    "zero_observed_training_feature": False,
                    "model_channel_neutralized": bool(
                        axis == "history" and old.std_replaced_with_one
                    ),
                    "transformation_policy": "frozen_g21_model_facing",
                    "source_profile": "v2_pluvial_drainage_graph_v0",
                    "source_feature_index": int(old_index),
                    "source_feature_name": str(old.feature_name),
                }
            )
        provenance.append(
            {
                "axis": axis,
                "canonical_feature_index": index,
                "canonical_feature_name": row["feature_name"],
                "transformation_policy": row["transformation_policy"],
                "source_profile": row["source_profile"],
                "source_feature_index": row["source_feature_index"],
                "source_feature_name": row["source_feature_name"],
            }
        )
    native_with_policy: list[dict[str, Any]] = []
    for row in native_rows:
        item = dict(row)
        item["transformation_policy"] = "g22_native_training_fit"
        item["source_profile"] = SOURCE_PROFILE_NAME
        item["source_feature_index"] = item["feature_index"]
        item["source_feature_name"] = item["feature_name"]
        native_with_policy.append(item)
    return effective, native_with_policy, provenance


# =============================================================================
# Axis and table preparation
# =============================================================================


def read_source_tables(root: Path) -> dict[str, Any]:
    return {
        "nodes": pd.read_parquet(root / ASSEMBLED_INPUTS["nodes"]),
        "supervision": pd.read_parquet(root / ASSEMBLED_INPUTS["supervision"]),
        "target": pd.read_parquet(root / ASSEMBLED_INPUTS["target"]),
        "splits": pd.read_parquet(root / ASSEMBLED_INPUTS["splits"]),
        "current": pd.read_parquet(root / ASSEMBLED_INPUTS["current"]),
        "current_mask": pd.read_parquet(root / ASSEMBLED_INPUTS["current_mask"]),
        "history": pd.read_parquet(root / ASSEMBLED_INPUTS["history"]),
        "history_mask": pd.read_parquet(root / ASSEMBLED_INPUTS["history_mask"]),
        "history_metadata": pd.read_parquet(
            root / ASSEMBLED_INPUTS["history_metadata"]
        ),
        "feature_manifest": pd.read_csv(root / ASSEMBLED_INPUTS["feature_manifest"]),
        "views": read_json(root / ASSEMBLED_INPUTS["views"]),
        "relation_manifest": read_json(root / ASSEMBLED_INPUTS["relation_manifest"]),
        "relations": {
            name: pd.read_parquet(root / ASSEMBLED_INPUTS[name])
            for name in EXPECTED_RELATIONS
        },
    }


def infer_axes(tables: Mapping[str, Any]) -> dict[str, Any]:
    views = tables["views"]
    try:
        current_features = tuple(
            views["current_views"]["g22_current_all_candidates"]["features"]
        )
        history_features = tuple(
            views["history_views"]["all_history_candidates"]["features"]
        )
        current_default = tuple(
            views["current_views"]["g22_current_full"]["features"]
        )
        history_default = tuple(
            views["history_views"]["full_311_era5_overflow"]["features"]
        )
    except Exception as exc:
        raise Stage04Error("Unable to resolve required Stage 03 feature views.") from exc

    if len(current_features) != EXPECTED_CURRENT_CANDIDATES:
        raise Stage04Error(
            f"Expected {EXPECTED_CURRENT_CANDIDATES} current candidates, "
            f"observed {len(current_features)}."
        )
    if len(history_features) != EXPECTED_HISTORY_CANDIDATES:
        raise Stage04Error(
            f"Expected {EXPECTED_HISTORY_CANDIDATES} history candidates, "
            f"observed {len(history_features)}."
        )
    if len(current_default) != EXPECTED_CURRENT_DEFAULT:
        raise Stage04Error("Current default view width is incorrect.")
    if len(history_default) != EXPECTED_HISTORY_DEFAULT:
        raise Stage04Error("History default view width is incorrect.")
    if len(set(current_features)) != len(current_features):
        raise Stage04Error("Current all-candidate view contains duplicate names.")
    if len(set(history_features)) != len(history_features):
        raise Stage04Error("History all-candidate view contains duplicate names.")
    if not set(current_default).issubset(current_features):
        raise Stage04Error("Current default view is not a subset of all candidates.")
    if not set(history_default).issubset(history_features):
        raise Stage04Error("History default view is not a subset of all candidates.")

    missing_current = sorted(set(current_features) - set(tables["current"].columns))
    missing_history = sorted(set(history_features) - set(tables["history"].columns))
    if missing_current:
        raise Stage04Error(f"Current table is missing features: {missing_current}")
    if missing_history:
        raise Stage04Error(f"History table is missing features: {missing_history}")

    manifest = tables["feature_manifest"].copy()
    require_columns(
        manifest,
        ("output_feature_name", "axis", "default_model_input"),
        "feature manifest",
    )
    require_unique(manifest, ("axis", "output_feature_name"), "feature manifest")
    if len(manifest) != EXPECTED_CURRENT_CANDIDATES + EXPECTED_HISTORY_CANDIDATES:
        raise Stage04Error("Feature manifest row count is incorrect.")

    manifest_default = bool_series(manifest["default_model_input"])
    manifest = manifest.assign(__default=manifest_default)
    current_manifest = manifest[manifest["axis"].astype(str).eq("current")]
    history_manifest = manifest[manifest["axis"].astype(str).eq("history")]

    manifest_current_order = current_manifest["output_feature_name"].astype(str).tolist()
    manifest_history_order = history_manifest["output_feature_name"].astype(str).tolist()
    require_exact_order(manifest_current_order, current_features, "current manifest axis")
    require_exact_order(manifest_history_order, history_features, "history manifest axis")

    observed_current_default = tuple(
        current_manifest.loc[current_manifest["__default"], "output_feature_name"].astype(str)
    )
    observed_history_default = tuple(
        history_manifest.loc[history_manifest["__default"], "output_feature_name"].astype(str)
    )
    # The feature manifest follows the canonical all-candidate axis order, while
    # named views may intentionally group the same selected channels by scientific
    # family.  Selection equality is therefore a set contract, not an ordering
    # contract.  Tensor/view indices below are resolved explicitly against the
    # canonical all-candidate axes.
    if len(observed_current_default) != len(set(observed_current_default)):
        raise Stage04Error("Feature manifest current defaults contain duplicates.")
    if len(observed_history_default) != len(set(observed_history_default)):
        raise Stage04Error("Feature manifest history defaults contain duplicates.")
    if set(observed_current_default) != set(current_default):
        missing = sorted(set(current_default) - set(observed_current_default))
        extra = sorted(set(observed_current_default) - set(current_default))
        raise Stage04Error(
            "Feature manifest current defaults differ from view manifest. "
            f"Missing={missing}, extra={extra}."
        )
    if set(observed_history_default) != set(history_default):
        missing = sorted(set(history_default) - set(observed_history_default))
        extra = sorted(set(observed_history_default) - set(history_default))
        raise Stage04Error(
            "Feature manifest history defaults differ from view manifest. "
            f"Missing={missing}, extra={extra}."
        )

    return {
        "current": current_features,
        "history": history_features,
        "current_default": current_default,
        "history_default": history_default,
        "current_default_flags": np.asarray(
            [name in set(current_default) for name in current_features], dtype=bool
        ),
        "history_default_flags": np.asarray(
            [name in set(history_default) for name in history_features], dtype=bool
        ),
    }


def canonicalize_nodes(nodes: pd.DataFrame) -> pd.DataFrame:
    require_columns(nodes, IDENTITY_COLUMNS, "nodes")
    require_unique(nodes, ("zone_id",), "nodes")
    result = nodes.copy()
    result["zone_id"] = result["zone_id"].astype(str)
    result["benchmark_tract_index"] = pd.to_numeric(
        result["benchmark_tract_index"], errors="raise"
    ).astype(int)
    result = result.sort_values("benchmark_tract_index", kind="stable").reset_index(drop=True)
    if len(result) != EXPECTED_TRACTS:
        raise Stage04Error(f"Expected {EXPECTED_TRACTS} nodes, observed {len(result)}.")
    require_exact_order(
        result["benchmark_tract_index"].tolist(),
        list(range(EXPECTED_TRACTS)),
        "benchmark_tract_index",
    )
    return result


def canonicalize_supervision(
    supervision: pd.DataFrame,
    nodes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = (
        "example_id",
        "zone_id",
        "benchmark_tract_index",
        "history_cutoff_period_month",
        "prediction_origin_period_month",
        "target_period_month",
        "forecast_horizon_months",
        "temporal_split",
        "graph_index",
        "node_index",
    )
    require_columns(supervision, required, "supervision")
    require_unique(supervision, ("example_id",), "supervision")
    require_unique(supervision, ("zone_id", "target_period_month"), "supervision")

    result = supervision.copy()
    result["zone_id"] = result["zone_id"].astype(str)
    result["graph_index"] = pd.to_numeric(result["graph_index"], errors="raise").astype(int)
    result["node_index"] = pd.to_numeric(result["node_index"], errors="raise").astype(int)
    result = result.sort_values(["graph_index", "node_index"], kind="stable").reset_index(drop=True)

    if len(result) != EXPECTED_GRAPHS * EXPECTED_TRACTS:
        raise Stage04Error("Supervision row count is not 53 × 484.")
    node_ids = nodes["zone_id"].astype(str).tolist()
    graph_rows: list[dict[str, Any]] = []
    for graph_id, part in result.groupby("graph_index", sort=True):
        if len(part) != EXPECTED_TRACTS:
            raise Stage04Error(f"Graph {graph_id} does not contain 484 nodes.")
        require_exact_order(part["node_index"].tolist(), list(range(EXPECTED_TRACTS)), f"graph {graph_id} node index")
        require_exact_order(part["zone_id"].tolist(), node_ids, f"graph {graph_id} node identity")
        if part["target_period_month"].nunique() != 1:
            raise Stage04Error(f"Graph {graph_id} spans target months.")
        if part["prediction_origin_period_month"].nunique() != 1:
            raise Stage04Error(f"Graph {graph_id} spans prediction origins.")
        if part["history_cutoff_period_month"].nunique() != 1:
            raise Stage04Error(f"Graph {graph_id} spans history cutoffs.")
        if part["temporal_split"].nunique() != 1:
            raise Stage04Error(f"Graph {graph_id} spans temporal splits.")
        first = part.iloc[0]
        target_period = period(first["target_period_month"], label="target month")
        origin_period = period(first["prediction_origin_period_month"], label="origin month")
        cutoff_period = period(first["history_cutoff_period_month"], label="cutoff month")
        row: dict[str, Any] = {
            "graph_index": int(graph_id),
            "target_period_month": str(target_period),
            "prediction_origin_period_month": str(origin_period),
            "history_cutoff_period_month": str(cutoff_period),
            "origin_time_utc": period_start_iso(origin_period),
            "history_end_time_utc_declared": period_end_iso(cutoff_period),
            "target_start_time_utc": target_start_iso(target_period),
            "target_end_time_utc": period_end_iso(target_period),
            "forecast_horizon_months": int(first["forecast_horizon_months"]),
            "temporal_split": str(first["temporal_split"]),
        }
        for column in (
            "random_debug_split",
            "spatial_block_split",
            "magnitude_class_temporal",
            "magnitude_class_random_debug",
            "magnitude_class_spatial_block",
        ):
            if column in part.columns:
                values = part[column].drop_duplicates()
                row[column] = values.iloc[0] if len(values) == 1 else "mixed"
        graph_rows.append(row)

    graph_index = pd.DataFrame(graph_rows).sort_values("graph_index", kind="stable")
    graph_index = graph_index.reset_index(drop=True)
    require_exact_order(
        graph_index["graph_index"].tolist(),
        list(range(EXPECTED_GRAPHS)),
        "graph index",
    )
    return result, graph_index


def align_example_table(
    frame: pd.DataFrame,
    supervision: pd.DataFrame,
    *,
    label: str,
) -> pd.DataFrame:
    require_columns(frame, ("example_id", "zone_id"), label)
    require_unique(frame, ("example_id",), label)
    working = frame.copy()
    working["example_id"] = working["example_id"].astype(str)
    indexed = working.set_index("example_id")
    expected_ids = supervision["example_id"].astype(str).tolist()
    missing = sorted(set(expected_ids) - set(indexed.index))
    extra = sorted(set(indexed.index) - set(expected_ids))
    if missing or extra:
        raise Stage04Error(
            f"{label} example axis mismatch. Missing={missing[:10]}, extra={extra[:10]}."
        )
    aligned = indexed.loc[expected_ids].reset_index()
    require_exact_order(
        aligned["zone_id"].astype(str).tolist(),
        supervision["zone_id"].astype(str).tolist(),
        f"{label}.zone_id",
    )
    return aligned


# =============================================================================
# Preprocessing and history-window construction
# =============================================================================


def fit_transform_parameters(
    values: np.ndarray,
    observed_mask: np.ndarray,
    feature_names: Sequence[str],
    *,
    default_enabled: np.ndarray,
    population_mask: np.ndarray | None = None,
    label: str,
) -> FittedTransform:
    values_array = np.asarray(values, dtype=np.float64)
    observed_array = np.asarray(observed_mask, dtype=bool)
    default_array = np.asarray(default_enabled, dtype=bool)
    if values_array.shape != observed_array.shape:
        raise Stage04Error(f"{label}: value and mask shapes differ.")
    if values_array.shape[-1] != len(feature_names):
        raise Stage04Error(f"{label}: feature-name width differs.")
    if default_array.shape != (len(feature_names),):
        raise Stage04Error(f"{label}: default-enabled axis differs.")

    flat_values = values_array.reshape(-1, values_array.shape[-1])
    flat_observed = observed_array.reshape(-1, observed_array.shape[-1])
    if population_mask is None:
        flat_population = np.ones(flat_values.shape[0], dtype=bool)
    else:
        population = np.asarray(population_mask, dtype=bool)
        if population.shape != values_array.shape[:-1]:
            raise Stage04Error(f"{label}: population mask shape differs.")
        flat_population = population.reshape(-1)

    median = np.zeros(len(feature_names), dtype=np.float64)
    mean = np.zeros(len(feature_names), dtype=np.float64)
    scale = np.ones(len(feature_names), dtype=np.float64)
    observed_count = np.zeros(len(feature_names), dtype=np.int64)
    population_count = np.full(
        len(feature_names), int(flat_population.sum()), dtype=np.int64
    )
    scale_was_replaced = np.zeros(len(feature_names), dtype=bool)
    zero_observed = np.zeros(len(feature_names), dtype=bool)

    if not bool(flat_population.any()):
        raise Stage04Error(f"{label}: preprocessing population is empty.")

    for index, feature_name in enumerate(feature_names):
        valid = (
            flat_population
            & flat_observed[:, index]
            & np.isfinite(flat_values[:, index])
        )
        count = int(valid.sum())
        observed_count[index] = count
        if count == 0:
            zero_observed[index] = True
            scale_was_replaced[index] = True
            if default_array[index]:
                raise Stage04Error(
                    f"{label}: default feature {feature_name!r} has no observed "
                    "training values."
                )
            continue

        observed = flat_values[valid, index]
        feature_median = float(np.median(observed))
        population_values = flat_values[flat_population, index].copy()
        population_valid = (
            flat_observed[flat_population, index]
            & np.isfinite(population_values)
        )
        population_values[~population_valid] = feature_median
        feature_mean = float(np.mean(population_values))
        feature_scale = float(np.std(population_values, ddof=0))
        if not math.isfinite(feature_scale) or feature_scale <= 1e-12:
            feature_scale = 1.0
            scale_was_replaced[index] = True

        median[index] = feature_median
        mean[index] = feature_mean
        scale[index] = feature_scale

    return FittedTransform(
        feature_names=tuple(str(name) for name in feature_names),
        median=median,
        mean=mean,
        scale=scale,
        observed_count=observed_count,
        population_count=population_count,
        scale_was_replaced=scale_was_replaced,
        zero_observed=zero_observed,
        default_enabled=default_array,
    )


def transform_rows(transform: FittedTransform, *, axis: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, feature_name in enumerate(transform.feature_names):
        rows.append(
            {
                "axis": axis,
                "feature_index": index,
                "feature_name": feature_name,
                "default_model_input": bool(transform.default_enabled[index]),
                "training_population_count": int(transform.population_count[index]),
                "training_observed_count": int(transform.observed_count[index]),
                "training_missing_count": int(
                    transform.population_count[index] - transform.observed_count[index]
                ),
                "imputation_median": float(transform.median[index]),
                "scaling_mean_after_imputation": float(transform.mean[index]),
                "scaling_std_after_imputation": float(transform.scale[index]),
                "std_replaced_with_one": bool(transform.scale_was_replaced[index]),
                "zero_observed_training_feature": bool(transform.zero_observed[index]),
                "model_channel_neutralized": bool(
                    axis == "history" and transform.scale_was_replaced[index]
                    or transform.zero_observed[index]
                ),
            }
        )
    return rows


def build_history_arrays(
    *,
    history: pd.DataFrame,
    history_mask: pd.DataFrame,
    nodes: pd.DataFrame,
    graph_index: pd.DataFrame,
    history_features: Sequence[str],
    history_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    if history_length <= 0:
        raise Stage04Error("history_length must be positive.")
    require_columns(
        history,
        (*HISTORY_METADATA_COLUMNS, *history_features),
        "history context",
    )
    require_columns(
        history_mask,
        (*HISTORY_METADATA_COLUMNS, *history_features),
        "history context mask",
    )
    require_unique(history, ("zone_id", "context_period_month"), "history context")
    require_unique(
        history_mask,
        ("zone_id", "context_period_month"),
        "history context mask",
    )

    history_work = history.copy()
    history_mask_work = history_mask.copy()
    history_work["zone_id"] = history_work["zone_id"].astype(str)
    history_mask_work["zone_id"] = history_mask_work["zone_id"].astype(str)
    history_work["__context"] = history_work["context_period_month"].map(
        lambda value: period(value, label="history context month")
    )
    history_mask_work["__context"] = history_mask_work[
        "context_period_month"
    ].map(lambda value: period(value, label="history mask context month"))

    value_keys = set(zip(history_work["zone_id"], history_work["__context"]))
    mask_keys = set(zip(history_mask_work["zone_id"], history_mask_work["__context"]))
    if value_keys != mask_keys:
        raise Stage04Error("History values and masks do not share exact keys.")

    node_ids = nodes["zone_id"].astype(str).tolist()
    values_by_context: dict[pd.Period, np.ndarray] = {}
    masks_by_context: dict[pd.Period, np.ndarray] = {}

    for context, part in history_work.groupby("__context", sort=True):
        if len(part) != EXPECTED_TRACTS:
            raise Stage04Error(f"Context month {context} does not contain 484 rows.")
        aligned = part.set_index("zone_id").loc[node_ids]
        values = aligned[list(history_features)].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float64)
        values_by_context[context] = values

    for context, part in history_mask_work.groupby("__context", sort=True):
        aligned = part.set_index("zone_id").loc[node_ids]
        masks = aligned[list(history_features)].astype(bool).to_numpy(copy=True)
        masks_by_context[context] = masks

    context_periods = tuple(sorted(values_by_context))
    graph_count = len(graph_index)
    raw_values = np.full(
        (graph_count, EXPECTED_TRACTS, history_length, len(history_features)),
        np.nan,
        dtype=np.float64,
    )
    timestep_mask = np.zeros(
        (graph_count, EXPECTED_TRACTS, history_length), dtype=bool
    )
    feature_mask = np.zeros_like(raw_values, dtype=bool)
    time_rows: list[dict[str, Any]] = []
    eligibility_rows: list[dict[str, Any]] = []

    for graph_row in graph_index.itertuples(index=False):
        graph_id = int(graph_row.graph_index)
        origin = period(
            graph_row.prediction_origin_period_month,
            label="graph prediction origin",
        )
        selected = [context for context in context_periods if context <= origin][
            -history_length:
        ]
        left_padding = history_length - len(selected)

        for position in range(history_length):
            selected_index = position - left_padding
            if selected_index < 0:
                time_rows.append(
                    {
                        "graph_index": graph_id,
                        "history_position": position,
                        "context_period_month": None,
                        "context_period_ordinal": -1,
                        "nominal_source_period_month": None,
                        "nominal_source_period_ordinal": -1,
                        "nominal_source_start_time_utc": None,
                        "nominal_source_end_time_utc": None,
                        "timestep_available": False,
                    }
                )
                continue

            context = selected[selected_index]
            values = values_by_context[context]
            masks = masks_by_context[context] & np.isfinite(values)
            raw_values[graph_id, :, position, :] = values
            feature_mask[graph_id, :, position, :] = masks
            timestep_mask[graph_id, :, position] = True
            nominal_source = context - 1
            time_rows.append(
                {
                    "graph_index": graph_id,
                    "history_position": position,
                    "context_period_month": str(context),
                    "context_period_ordinal": int(context.ordinal),
                    "nominal_source_period_month": str(nominal_source),
                    "nominal_source_period_ordinal": int(nominal_source.ordinal),
                    "nominal_source_start_time_utc": period_start_iso(nominal_source),
                    "nominal_source_end_time_utc": period_end_iso(nominal_source),
                    "timestep_available": True,
                }
            )

        count = len(selected)
        eligibility_rows.append(
            {
                "graph_index": graph_id,
                "history_timestep_count": count,
                "has_nonempty_history": count > 0,
                "history_window_fully_populated": count == history_length,
                "history_start_context_period_month": (
                    str(selected[0]) if selected else None
                ),
                "history_end_context_period_month": (
                    str(selected[-1]) if selected else None
                ),
                "history_start_time_utc": (
                    period_start_iso(selected[0] - 1) if selected else None
                ),
                "history_end_time_utc": (
                    period_end_iso(selected[-1] - 1) if selected else None
                ),
            }
        )

    return (
        raw_values,
        timestep_mask,
        feature_mask,
        pd.DataFrame(time_rows),
        pd.DataFrame(eligibility_rows),
    )


# =============================================================================
# Relation and view compilation
# =============================================================================


def relation_statistics(frame: pd.DataFrame) -> dict[str, Any]:
    require_columns(
        frame,
        ("source_node_index", "target_node_index"),
        "relation",
    )
    source = pd.to_numeric(frame["source_node_index"], errors="raise").astype(int)
    target = pd.to_numeric(frame["target_node_index"], errors="raise").astype(int)
    pairs = set(zip(source.tolist(), target.tolist()))
    if len(pairs) != len(frame):
        raise Stage04Error("Relation contains duplicate directed endpoint pairs.")
    if bool((source == target).any()):
        raise Stage04Error("Relation contains self-loops.")
    if not bool(source.between(0, EXPECTED_TRACTS - 1).all()):
        raise Stage04Error("Relation source endpoint is out of range.")
    if not bool(target.between(0, EXPECTED_TRACTS - 1).all()):
        raise Stage04Error("Relation target endpoint is out of range.")
    reverse_count = sum((target_value, source_value) in pairs for source_value, target_value in pairs)
    in_degree = np.bincount(target.to_numpy(dtype=np.int64), minlength=EXPECTED_TRACTS)
    out_degree = np.bincount(source.to_numpy(dtype=np.int64), minlength=EXPECTED_TRACTS)
    return {
        "edge_count": int(len(frame)),
        "self_loop_count": 0,
        "duplicate_pair_count": 0,
        "source_node_count": int(source.nunique()),
        "target_node_count": int(target.nunique()),
        "in_degree_min": int(in_degree.min()),
        "in_degree_max": int(in_degree.max()),
        "out_degree_min": int(out_degree.min()),
        "out_degree_max": int(out_degree.max()),
        "reciprocal_directed_edge_count": int(reverse_count),
        "reciprocal_directed_edge_fraction": float(reverse_count / len(frame)),
    }


def compile_relation(
    *,
    name: str,
    frame: pd.DataFrame,
    manifest_item: Mapping[str, Any],
    source_root: Path,
    build_root: Path,
) -> dict[str, Any]:
    statistics = relation_statistics(frame)
    expected_count = EXPECTED_RELATIONS[name]
    if statistics["edge_count"] != expected_count:
        raise Stage04Error(
            f"Relation {name} has {statistics['edge_count']} edges, expected {expected_count}."
        )

    source = pd.to_numeric(frame["source_node_index"], errors="raise").to_numpy(dtype=np.int64)
    target = pd.to_numeric(frame["target_node_index"], errors="raise").to_numpy(dtype=np.int64)
    edge_index = np.stack((source, target), axis=0)

    raw_attributes = manifest_item.get("edge_attribute_columns", [])
    if not isinstance(raw_attributes, list) or not all(
        isinstance(value, str) for value in raw_attributes
    ):
        raise Stage04Error(f"Relation {name} has invalid edge attribute manifest.")
    declared_attribute_names = tuple(raw_attributes)
    require_columns(
        frame, declared_attribute_names, f"relation {name} attributes"
    )
    numeric_attribute_names: list[str] = []
    non_numeric_metadata_names: list[str] = []
    numeric_columns: list[np.ndarray] = []
    for attribute_name in declared_attribute_names:
        original = frame[attribute_name]
        numeric = pd.to_numeric(original, errors="coerce")
        conversion_failed = original.notna() & numeric.isna()
        if bool(conversion_failed.any()):
            non_numeric_metadata_names.append(attribute_name)
            continue
        values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(values).all():
            raise Stage04Error(
                f"Relation {name} numeric attribute {attribute_name!r} "
                "contains missing or non-finite values."
            )
        numeric_attribute_names.append(attribute_name)
        numeric_columns.append(values)

    attribute_names = tuple(numeric_attribute_names)
    if numeric_columns:
        edge_attributes = np.stack(numeric_columns, axis=1)
        observed_mask = np.ones(edge_attributes.shape, dtype=bool)
        edge_attributes_float = edge_attributes.astype(np.float32)
    else:
        edge_attributes_float = np.empty((len(frame), 0), dtype=np.float32)
        observed_mask = np.empty((len(frame), 0), dtype=bool)

    relation_dir = build_root / "relations" / name
    relation_dir.mkdir(parents=True, exist_ok=True)
    source_parquet = source_root / ASSEMBLED_INPUTS[name]
    copied_parquet = build_root / "relations" / f"{name}.parquet"
    shutil.copy2(source_parquet, copied_parquet)
    save_npy(relation_dir / "edge_index.npy", edge_index)
    save_npy(relation_dir / "edge_attributes.npy", edge_attributes_float)
    save_npy(relation_dir / "edge_attribute_observed_mask.npy", observed_mask)
    if "semantic_edge_weight" in frame.columns:
        semantic_weight = pd.to_numeric(
            frame["semantic_edge_weight"], errors="raise"
        ).to_numpy(dtype=np.float32)
    else:
        semantic_weight = np.ones(len(frame), dtype=np.float32)
    save_npy(relation_dir / "semantic_edge_weight.npy", semantic_weight)

    relation_contract = {
        "schema_version": SCHEMA_VERSION,
        "relation_name": name,
        "stable_relation_id": int(manifest_item.get("stable_relation_id")),
        "relation_index": int(manifest_item.get("relation_index")),
        "directed": bool(manifest_item.get("directed", True)),
        "symmetric": bool(manifest_item.get("symmetric", False)),
        "edge_count": int(len(frame)),
        "declared_edge_attribute_names": list(declared_attribute_names),
        "edge_attribute_names": list(attribute_names),
        "edge_attribute_count": len(attribute_names),
        "non_numeric_edge_metadata_columns": non_numeric_metadata_names,
        "edge_index_path": f"relations/{name}/edge_index.npy",
        "edge_attributes_path": f"relations/{name}/edge_attributes.npy",
        "edge_attribute_observed_mask_path": (
            f"relations/{name}/edge_attribute_observed_mask.npy"
        ),
        "semantic_edge_weight_path": (
            f"relations/{name}/semantic_edge_weight.npy"
        ),
        "source_table_path": f"relations/{name}.parquet",
        "statistics": statistics,
        "packing_rule": (
            "For graph b, add b * 484 to both rows of the base edge_index."
        ),
    }
    write_json(relation_dir / "relation_contract.json", relation_contract)
    return relation_contract


def compile_views(
    *,
    views: Mapping[str, Any],
    current_features: Sequence[str],
    history_features: Sequence[str],
    history_view_masks: Mapping[str, np.ndarray],
    history_view_eligibility: Mapping[str, pd.DataFrame],
    build_root: Path,
) -> dict[str, Any]:
    current_lookup = {name: index for index, name in enumerate(current_features)}
    history_lookup = {name: index for index, name in enumerate(history_features)}
    current_width = len(current_features)

    compiled_current: dict[str, Any] = {}
    for name, payload in views.get("current_views", {}).items():
        if not isinstance(payload, Mapping):
            raise Stage04Error(f"Current view {name} is not an object.")
        features = payload.get("features")
        if not isinstance(features, list) or not all(isinstance(value, str) for value in features):
            raise Stage04Error(f"Current view {name} has invalid feature list.")
        missing = [feature for feature in features if feature not in current_lookup]
        if missing:
            raise Stage04Error(f"Current view {name} has unknown features: {missing}")
        raw_indices = np.asarray([current_lookup[feature] for feature in features], dtype=np.int64)
        indicator_indices = raw_indices + current_width
        model_indices = np.concatenate((raw_indices, indicator_indices))
        view_dir = build_root / "views" / "current"
        save_npy(view_dir / f"{name}_raw_indices.npy", raw_indices)
        save_npy(view_dir / f"{name}_indicator_indices.npy", indicator_indices)
        save_npy(view_dir / f"{name}_model_indices.npy", model_indices)
        compiled_current[name] = {
            "feature_count": len(features),
            "model_channel_count": int(len(model_indices)),
            "features": features,
            "raw_indices_path": f"views/current/{name}_raw_indices.npy",
            "indicator_indices_path": f"views/current/{name}_indicator_indices.npy",
            "model_indices_path": f"views/current/{name}_model_indices.npy",
        }

    compiled_history: dict[str, Any] = {}
    for name, payload in views.get("history_views", {}).items():
        if not isinstance(payload, Mapping):
            raise Stage04Error(f"History view {name} is not an object.")
        features = payload.get("features")
        if not isinstance(features, list) or not all(isinstance(value, str) for value in features):
            raise Stage04Error(f"History view {name} has invalid feature list.")
        missing = [feature for feature in features if feature not in history_lookup]
        if missing:
            raise Stage04Error(f"History view {name} has unknown features: {missing}")
        if name not in history_view_masks or name not in history_view_eligibility:
            raise Stage04Error(f"History view {name} lacks view-specific semantics.")
        indices = np.asarray([history_lookup[feature] for feature in features], dtype=np.int64)
        view_root = build_root / "views" / "history"
        indices_path = view_root / f"{name}_indices.npy"
        mask_path = view_root / f"{name}_timestep_mask.npy"
        model_path = view_root / f"{name}_model_eligible.npy"
        train_path = view_root / f"{name}_default_training_eligible.npy"
        save_npy(indices_path, indices)
        save_npy(mask_path, np.asarray(history_view_masks[name], dtype=bool))
        eligibility = history_view_eligibility[name].sort_values("graph_index")
        save_npy(model_path, eligibility["model_eligible"].to_numpy(dtype=bool))
        save_npy(
            train_path,
            eligibility["default_training_eligible"].to_numpy(dtype=bool),
        )
        time_index_path = (
            "views/history/baseline_311_time_index.parquet"
            if name == "baseline_311"
            else "indices/history_time_index.parquet"
        )
        compiled_history[name] = {
            "feature_count": len(features),
            "features": features,
            "indices_path": indices_path.relative_to(build_root).as_posix(),
            "timestep_mask_path": mask_path.relative_to(build_root).as_posix(),
            "model_eligible_path": model_path.relative_to(build_root).as_posix(),
            "default_training_eligible_path": train_path.relative_to(build_root).as_posix(),
            "time_index_path": time_index_path,
            "source_families": list(HISTORY_VIEW_FAMILIES[name]),
            "timestep_semantics": (
                "Exact frozen G2.1 baseline-311 row availability."
                if name == "baseline_311"
                else "Per-node union of the selected history-family row-availability masks."
            ),
        }

    relation_views = views.get("relation_views", {})
    if not isinstance(relation_views, Mapping):
        raise Stage04Error("relation_views must be an object.")
    compiled_relations: dict[str, Any] = {}
    for name, relation_names in relation_views.items():
        if not isinstance(relation_names, list) or not all(
            isinstance(value, str) for value in relation_names
        ):
            raise Stage04Error(f"Relation view {name} is invalid.")
        unknown = [value for value in relation_names if value not in EXPECTED_RELATIONS]
        if unknown:
            raise Stage04Error(f"Relation view {name} has unknown relations: {unknown}")
        compiled_relations[name] = {
            "relation_count": len(relation_names),
            "relations": relation_names,
        }

    experiments = views.get("experiments", {})
    if not isinstance(experiments, Mapping):
        raise Stage04Error("experiments must be an object.")
    compiled_experiments: dict[str, Any] = {}
    for name, payload in experiments.items():
        if not isinstance(payload, Mapping):
            raise Stage04Error(f"Experiment {name} is invalid.")
        current_view = str(payload.get("current_view"))
        history_view = str(payload.get("history_view"))
        relation_view = str(payload.get("relation_view"))
        if current_view not in compiled_current:
            raise Stage04Error(f"Experiment {name} has unknown current view.")
        if history_view not in compiled_history:
            raise Stage04Error(f"Experiment {name} has unknown history view.")
        if relation_view not in compiled_relations:
            raise Stage04Error(f"Experiment {name} has unknown relation view.")
        compiled_experiments[name] = {
            "current_view": current_view,
            "history_view": history_view,
            "relation_view": relation_view,
            "current_model_channel_count": compiled_current[current_view]["model_channel_count"],
            "history_feature_count": compiled_history[history_view]["feature_count"],
            "history_timestep_mask_path": compiled_history[history_view]["timestep_mask_path"],
            "history_time_index_path": compiled_history[history_view]["time_index_path"],
            "relations": compiled_relations[relation_view]["relations"],
            **({"note": payload["note"]} if "note" in payload else {}),
        }

    contract = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "release_version": RELEASE_VERSION,
        "current_views": compiled_current,
        "history_views": compiled_history,
        "relation_views": compiled_relations,
        "experiments": compiled_experiments,
        "selection_policy": views.get("selection_policy", {}),
        "storage_policy": (
            "One canonical mixed tensor release stores exact frozen G2.1 inherited "
            "channels and G2.2-native enrichment channels. Views select axes and "
            "view-specific history semantics without refitting."
        ),
    }
    write_json(build_root / "metadata" / "compiled_experiment_views.json", contract)
    return contract


# =============================================================================
# Main build
# =============================================================================


def build_stage04(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    repo_root = args.repo_root.resolve()
    assembled_root = resolve_path(repo_root, args.assembled_dir)
    containment_root = resolve_path(repo_root, args.containment_dir)
    g21_root = resolve_path(repo_root, args.g21_root)
    existing_g22_root = resolve_path(repo_root, args.existing_g22_root)
    output_root = resolve_path(repo_root, args.output_dir)
    if output_root.exists():
        raise FileExistsError(
            f"Stage 04 v1.1 output already exists and is immutable: {output_root}"
        )
    if output_root == existing_g22_root:
        raise Stage04Error("Stage 04 v1.1 output must differ from the v1.0.1 root.")

    print("Verifying sealed Stage 03 assembled release hashes", flush=True)
    stage03_audit, stage03_schema = verify_assembled_release(assembled_root)
    print("Verifying G2/G2.1-in-G2.2 containment audit", flush=True)
    containment_audit = verify_containment_audit(
        containment_root,
        required=not args.allow_missing_containment_audit,
    )
    print("Verifying frozen G2.1 release and builder source", flush=True)
    frozen_g21 = verify_frozen_g21_release(repo_root, g21_root)
    print("Verifying immutable Stage 04 v1.0.1 release", flush=True)
    existing_g22 = verify_existing_g22_release(existing_g22_root)
    immutable_before = {
        "stage03_audit_sha256": sha256_file(assembled_root / ASSEMBLED_INPUTS["audit"]),
        "g21_release_fingerprint": frozen_g21["fingerprint"],
        "existing_g22_release_fingerprint": existing_g22["fingerprint"],
    }

    print("Loading assembled nodes, supervision, features, masks, and relations", flush=True)
    tables = read_source_tables(assembled_root)
    axes = infer_axes(tables)
    inherited = resolve_inherited_channel_mappings(
        axes, frozen_g21["feature_contract"]
    )
    nodes = canonicalize_nodes(tables["nodes"])
    supervision, graph_index = canonicalize_supervision(
        tables["supervision"], nodes
    )

    current = align_example_table(
        tables["current"], supervision, label="current values"
    )
    current_mask_frame = align_example_table(
        tables["current_mask"], supervision, label="current mask"
    )

    graph_count = len(graph_index)
    if graph_count != EXPECTED_GRAPHS:
        raise Stage04Error(f"Expected 53 graphs, observed {graph_count}.")

    print("Building graph-major current-state tensors", flush=True)
    current_raw_flat = current[list(axes["current"])].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    current_mask_flat = current_mask_frame[list(axes["current"])].astype(bool).to_numpy(copy=True)
    current_mask_flat &= np.isfinite(current_raw_flat)
    current_raw = current_raw_flat.reshape(
        graph_count, EXPECTED_TRACTS, len(axes["current"])
    )
    current_observed_mask = current_mask_flat.reshape(current_raw.shape)

    print(
        f"Building trailing {args.history_length}-month history tensors",
        flush=True,
    )
    (
        history_raw,
        _context_slot_mask,
        history_feature_mask,
        history_time_index,
        _context_eligibility,
    ) = build_history_arrays(
        history=tables["history"],
        history_mask=tables["history_mask"],
        nodes=nodes,
        graph_index=graph_index,
        history_features=axes["history"],
        history_length=args.history_length,
    )
    family_semantics = build_history_family_semantics(
        history_metadata=tables["history_metadata"],
        nodes=nodes,
        graph_index=graph_index,
        history_length=args.history_length,
    )
    history_timestep_mask = family_semantics["view_masks"][
        "full_311_era5_overflow"
    ]
    full_eligibility = family_semantics["view_eligibility"][
        "full_311_era5_overflow"
    ]
    graph_index = graph_index.merge(
        full_eligibility,
        on="graph_index",
        how="left",
        validate="one_to_one",
    )
    baseline_eligibility = family_semantics["view_eligibility"]["baseline_311"]
    baseline_columns = baseline_eligibility.rename(
        columns={
            "history_timestep_count": "baseline_311_history_timestep_count",
            "has_nonempty_history": "baseline_311_has_nonempty_history",
            "history_window_fully_populated": "baseline_311_history_window_fully_populated",
            "model_eligible": "baseline_311_model_eligible",
            "default_training_eligible": "baseline_311_default_training_eligible",
        }
    )
    graph_index = graph_index.merge(
        baseline_columns,
        on="graph_index",
        how="left",
        validate="one_to_one",
    )
    if not bool(graph_index["default_training_eligible"].any()):
        raise Stage04Error("No model-eligible temporal training graphs remain.")

    print("Fitting current-feature preprocessing on temporal training graphs only", flush=True)
    train_graph_mask = graph_index["default_training_eligible"].to_numpy(dtype=bool)
    current_native_transform = fit_transform_parameters(
        current_raw[train_graph_mask],
        current_observed_mask[train_graph_mask],
        axes["current"],
        default_enabled=axes["current_default_flags"],
        label="current preprocessing",
    )
    current_standardized_native = current_native_transform.transform(
        current_raw, current_observed_mask
    )

    print("Fitting history preprocessing on unique training-available context rows", flush=True)
    latest_train_origin = max(
        period(value, label="latest training origin")
        for value in graph_index.loc[
            graph_index["default_training_eligible"],
            "prediction_origin_period_month",
        ]
    )
    history_fit = tables["history"].copy()
    history_fit_mask = tables["history_mask"].copy()
    history_fit["__context"] = history_fit["context_period_month"].map(
        lambda value: period(value, label="history fit context")
    )
    history_fit_mask["__context"] = history_fit_mask[
        "context_period_month"
    ].map(lambda value: period(value, label="history mask fit context"))
    history_fit = history_fit[history_fit["__context"].le(latest_train_origin)].copy()
    history_fit_mask = history_fit_mask[
        history_fit_mask["__context"].le(latest_train_origin)
    ].copy()
    fit_keys = list(
        zip(
            history_fit["zone_id"].astype(str),
            history_fit["context_period_month"].astype(str),
        )
    )
    mask_lookup = history_fit_mask.copy()
    mask_lookup["__key"] = list(
        zip(
            mask_lookup["zone_id"].astype(str),
            mask_lookup["context_period_month"].astype(str),
        )
    )
    mask_lookup = mask_lookup.set_index("__key")
    missing_fit_keys = [key for key in fit_keys if key not in mask_lookup.index]
    if missing_fit_keys:
        raise Stage04Error(f"History fit masks are missing keys: {missing_fit_keys[:10]}")
    history_fit_mask_aligned = mask_lookup.loc[fit_keys]
    history_fit_values = history_fit[list(axes["history"])].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    history_fit_observed = history_fit_mask_aligned[
        list(axes["history"])
    ].astype(bool).to_numpy(copy=True)
    history_fit_observed &= np.isfinite(history_fit_values)
    history_native_transform = fit_transform_parameters(
        history_fit_values,
        history_fit_observed,
        axes["history"],
        default_enabled=axes["history_default_flags"],
        label="history preprocessing",
    )
    history_model_values_native = history_native_transform.transform(
        history_raw, history_feature_mask
    )

    history_neutralized_indices = np.flatnonzero(
        history_native_transform.scale_was_replaced | history_native_transform.zero_observed
    )
    if history_neutralized_indices.size:
        history_model_values_native[..., history_neutralized_indices] = 0.0
    padding = np.broadcast_to(
        (~history_timestep_mask)[..., None], history_model_values_native.shape
    )
    history_model_values_native[padding] = 0.0
    history_feature_mask[padding] = False

    print("Overlaying exact frozen G2.1 model-facing inherited channels", flush=True)
    overlaid = overlay_frozen_g21_channels(
        g21_root=g21_root,
        mappings=inherited,
        current_standardized_native=current_standardized_native,
        current_observed_mask=current_observed_mask,
        history_values_native=history_model_values_native,
        history_feature_mask=history_feature_mask,
        baseline_timestep_mask=family_semantics["view_masks"]["baseline_311"],
        baseline_time_index=family_semantics["baseline_time_index"],
    )
    current_standardized = overlaid["current_standardized"]
    current_model_values = overlaid["current_model_values"]
    history_model_values = overlaid["history_values"]
    history_feature_mask = overlaid["history_feature_mask"]
    # The locally reconstructed baseline semantics have already been checked
    # against the frozen G2.1 release. Store the frozen objects themselves so
    # parquet dtypes, null representation, and boolean layout remain exact.
    family_semantics["view_masks"]["baseline_311"] = np.asarray(
        overlaid["frozen_history_timestep"], dtype=bool
    ).copy()
    family_semantics["baseline_time_index"] = overlaid[
        "frozen_time_index"
    ].copy()

    print("Aligning target tensors without transformation", flush=True)
    target = tables["target"].copy()
    require_columns(target, ("zone_id", "period_month", TARGET_NAME), "target")
    require_unique(target, ("zone_id", "period_month"), "target")
    target["__key"] = list(
        zip(target["zone_id"].astype(str), target["period_month"].astype(str))
    )
    target_lookup = target.set_index("__key")
    target_keys = list(
        zip(
            supervision["zone_id"].astype(str),
            supervision["target_period_month"].astype(str),
        )
    )
    missing_target_keys = [key for key in target_keys if key not in target_lookup.index]
    if missing_target_keys:
        raise Stage04Error(f"Missing target keys: {missing_target_keys[:10]}")
    target_aligned = target_lookup.loc[target_keys]
    target_flat = pd.to_numeric(
        target_aligned[TARGET_NAME], errors="coerce"
    ).to_numpy(dtype=np.float64)
    target_mask_flat = np.isfinite(target_flat)
    if not bool(target_mask_flat.all()):
        raise Stage04Error("Target contains missing or non-finite values.")
    if bool((target_flat < 0).any()):
        raise Stage04Error("Target contains negative counts.")
    targets = target_flat.reshape(graph_count, EXPECTED_TRACTS, 1).astype(np.float32)
    target_mask = target_mask_flat.reshape(graph_count, EXPECTED_TRACTS, 1)

    output_root.parent.mkdir(parents=True, exist_ok=True)
    build_root = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.stage04-building-",
            dir=output_root.parent,
        )
    )

    try:
        print("Writing node, graph, time, tensor, relation, and view artifacts", flush=True)
        node_index = nodes[list(IDENTITY_COLUMNS)].copy()
        node_index.insert(
            0,
            "internal_node_index",
            np.arange(EXPECTED_TRACTS, dtype=np.int64),
        )
        node_index["node_type"] = NODE_TYPE
        node_index["node_type_id"] = NODE_TYPE_ID
        indices_root = build_root / "indices"
        indices_root.mkdir(parents=True, exist_ok=True)
        node_index.to_parquet(indices_root / "node_index.parquet", index=False)
        graph_index.to_parquet(
            indices_root / "graph_sample_index.parquet", index=False
        )
        history_time_index.to_parquet(
            indices_root / "history_time_index.parquet", index=False
        )
        baseline_time_index_path = (
            build_root / "views/history/baseline_311_time_index.parquet"
        )
        baseline_time_index_path.parent.mkdir(parents=True, exist_ok=True)
        family_semantics["baseline_time_index"].to_parquet(
            baseline_time_index_path,
            index=False,
        )

        save_npy(
            build_root / "features/current_node_values.npy",
            current_model_values,
        )
        save_npy(
            build_root / "features/current_node_standardized_values_all_candidates.npy",
            current_standardized,
        )
        save_npy(
            build_root / "features/current_node_observed_mask.npy",
            current_observed_mask.astype(bool),
        )
        save_npy(
            build_root / "history/history_values.npy",
            history_model_values,
        )
        save_npy(
            build_root / "history/history_timestep_mask.npy",
            history_timestep_mask.astype(bool),
        )
        save_npy(
            build_root / "history/history_family_timestep_mask.npy",
            family_semantics["family_mask"].astype(bool),
        )
        save_npy(
            build_root / "history/history_feature_observed_mask.npy",
            history_feature_mask.astype(bool),
        )
        save_npy(build_root / "targets/targets.npy", targets)
        save_npy(
            build_root / "targets/target_mask.npy",
            target_mask.astype(bool),
        )

        manifest_relations = {
            item.get("relation_name"): item
            for item in tables["relation_manifest"].get("relations", [])
            if isinstance(item, Mapping)
        }
        if set(manifest_relations) != set(EXPECTED_RELATIONS):
            raise Stage04Error(
                f"Relation manifest names differ: {sorted(manifest_relations)}"
            )
        relation_contracts = {
            name: compile_relation(
                name=name,
                frame=tables["relations"][name],
                manifest_item=manifest_relations[name],
                source_root=assembled_root,
                build_root=build_root,
            )
            for name in EXPECTED_RELATIONS
        }

        compiled_views = compile_views(
            views=tables["views"],
            current_features=axes["current"],
            history_features=axes["history"],
            history_view_masks=family_semantics["view_masks"],
            history_view_eligibility=family_semantics["view_eligibility"],
            build_root=build_root,
        )

        frozen_train_population_count = int(
            frozen_g21["audit"]["counts"]["graph_count_train_eligible"]
        ) * EXPECTED_TRACTS
        preprocessing_rows, native_preprocessing_rows, channel_provenance = (
            effective_statistics_rows(
                axes=axes,
                mappings=inherited,
                current_native=current_native_transform,
                history_native=history_native_transform,
                frozen_statistics=frozen_g21["statistics"],
                frozen_train_population_count=frozen_train_population_count,
            )
        )
        statistics_columns = (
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
            "transformation_policy",
            "source_profile",
            "source_feature_index",
            "source_feature_name",
        )
        write_csv(
            build_root / "preprocessing/training_statistics.csv",
            preprocessing_rows,
            statistics_columns,
        )
        write_csv(
            build_root / "preprocessing/g22_native_training_statistics.csv",
            native_preprocessing_rows,
            statistics_columns,
        )
        shutil.copyfile(
            g21_root / G21_REQUIRED["training_statistics"],
            build_root / "preprocessing/frozen_g21_training_statistics.csv",
        )
        write_csv(
            build_root / "preprocessing/channel_transform_provenance.csv",
            channel_provenance,
            (
                "axis",
                "canonical_feature_index",
                "canonical_feature_name",
                "transformation_policy",
                "source_profile",
                "source_feature_index",
                "source_feature_name",
            ),
        )

        current_never_observed = [
            axes["current"][int(index)]
            for index in np.flatnonzero(current_native_transform.zero_observed)
        ]
        history_never_observed = [
            axes["history"][int(index)]
            for index in np.flatnonzero(history_native_transform.zero_observed)
        ]
        history_neutralized = [
            axes["history"][int(index)]
            for index in history_neutralized_indices
        ]

        preprocessing_contract = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "release_version": RELEASE_VERSION,
            "effective_policy": (
                "Exact frozen G2.1 model-facing transformations for 103 inherited "
                "current and 20 inherited baseline-311 history channels; registered "
                "G2.2-native training-only transformations for enrichment channels."
            ),
            "fit_scope": {
                "current": (
                    "All tract rows from model-eligible temporal training graphs."
                ),
                "history": (
                    "Unique Stage 03 history-context rows whose context month is no "
                    "later than the latest model-eligible temporal training origin."
                ),
                "latest_training_origin_month": str(latest_train_origin),
            },
            "imputation": "Per-feature median fitted on observed training values.",
            "scaling": (
                "Per-feature population mean and standard deviation after median "
                "imputation. Zero or near-zero standard deviations are replaced by 1."
            ),
            "current_missingness": (
                "Standardized values are followed by float observation indicators."
            ),
            "history_missingness": (
                "Pre-imputation feature masks are stored separately."
            ),
            "history_padding": (
                "Left padding with exact zero model values and false masks."
            ),
            "history_constant_policy": (
                "Training-constant and training-unobserved history channels are "
                "neutralized to exact zero for every split."
            ),
            "current_training_unobserved_features": current_never_observed,
            "history_training_unobserved_features": history_never_observed,
            "history_neutralized_features": history_neutralized,
            "history_timestep_policy": (
                "The canonical full-history mask is the per-node union of base-311, "
                "ERA5, and overflow row availability. Every named history view has a "
                "separate stored timestep mask."
            ),
            "statistics_table": "preprocessing/training_statistics.csv",
            "native_statistics_table": "preprocessing/g22_native_training_statistics.csv",
            "frozen_g21_statistics_table": "preprocessing/frozen_g21_training_statistics.csv",
            "channel_provenance_table": "preprocessing/channel_transform_provenance.csv",
        }
        write_json(
            build_root / "preprocessing/preprocessing_contract.json",
            preprocessing_contract,
        )

        feature_contract = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "current": {
                "raw_candidate_feature_count": len(axes["current"]),
                "raw_candidate_feature_names": list(axes["current"]),
                "default_feature_count": len(axes["current_default"]),
                "default_feature_names": list(axes["current_default"]),
                "model_channel_count_all_candidates": int(
                    current_model_values.shape[-1]
                ),
                "model_layout": (
                    "standardized values in all-candidate order, followed by "
                    "float observation indicators in the same order"
                ),
                "native_training_fit_fingerprint": json_fingerprint(
                    {
                        "names": list(current_native_transform.feature_names),
                        "median": current_native_transform.median.tolist(),
                        "mean": current_native_transform.mean.tolist(),
                        "scale": current_native_transform.scale.tolist(),
                    }
                ),
                "inherited_g21_indices": inherited["current_indices"].tolist(),
                "native_enrichment_indices": inherited["current_native_indices"].tolist(),
                "effective_transformation_policy": "mixed_frozen_g21_plus_g22_native",
            },
            "history": {
                "candidate_feature_count": len(axes["history"]),
                "candidate_feature_names": list(axes["history"]),
                "default_feature_count": len(axes["history_default"]),
                "default_feature_names": list(axes["history_default"]),
                "history_length": args.history_length,
                "native_training_fit_fingerprint": json_fingerprint(
                    {
                        "names": list(history_native_transform.feature_names),
                        "median": history_native_transform.median.tolist(),
                        "mean": history_native_transform.mean.tolist(),
                        "scale": history_native_transform.scale.tolist(),
                    }
                ),
                "inherited_g21_indices": inherited["history_indices"].tolist(),
                "native_enrichment_indices": inherited["history_native_indices"].tolist(),
                "family_axis": list(HISTORY_FAMILIES),
                "family_timestep_mask_source": "history/history_family_timestep_mask.npy",
                "effective_transformation_policy": "mixed_frozen_g21_plus_g22_native",
            },
            "target": {
                "target_names": [TARGET_NAME],
                "target_horizons": [TARGET_HORIZON],
                "stored_transform": "none",
                "dtype": "float32",
            },
        }
        write_json(build_root / "metadata/feature_contract.json", feature_contract)

        relation_pack_manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "node_count_per_graph": EXPECTED_TRACTS,
            "relations": relation_contracts,
            "relation_views": compiled_views["relation_views"],
        }
        write_json(
            build_root / "relations/relation_pack_manifest.json",
            relation_pack_manifest,
        )

        runtime_contract = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "runtime_objects_to_construct": [
                "UrbanGraphBatch",
                "HistoricalSequenceInputs",
                "HazardQueryEncoding",
                "CompiledRelationRegistry",
                "CompleteModelInputs",
            ],
            "graph_batch_contract": {
                "one_graph_instance_per_target_month": True,
                "nodes_per_graph": EXPECTED_TRACTS,
                "external_node_id_rule": "{target_period_month}::{zone_id}",
                "node_batch_index_rule": "graph index repeated 484 times",
                "graph_ptr_rule": "[0, 484, 968, ...]",
                "all_candidate_node_features_source": (
                    "features/current_node_values.npy"
                ),
                "all_candidate_node_feature_shape": list(
                    current_model_values.shape
                ),
                "view_selection_source": (
                    "metadata/compiled_experiment_views.json"
                ),
                "node_type": NODE_TYPE,
                "node_type_id": NODE_TYPE_ID,
            },
            "history_contract": {
                "values_source": "history/history_values.npy",
                "default_full_timestep_mask_source": "history/history_timestep_mask.npy",
                "family_timestep_mask_source": "history/history_family_timestep_mask.npy",
                "view_timestep_mask_policy": (
                    "Select the timestep mask declared by the named history view in "
                    "metadata/compiled_experiment_views.json."
                ),
                "feature_mask_source": (
                    "history/history_feature_observed_mask.npy"
                ),
                "all_candidate_shape": list(history_model_values.shape),
                "time_index_source": "indices/history_time_index.parquet",
                "time_index_policy": (
                    "Context months index causal rows. Nominal source months are "
                    "stored separately and are one month earlier."
                ),
                "padding_direction": "left",
                "view_selection_source": (
                    "metadata/compiled_experiment_views.json"
                ),
            },
            "relation_contract": {
                "manifest_source": "relations/relation_pack_manifest.json",
                "packing_rule": (
                    "Offset base relation endpoints by graph_index * 484."
                ),
                "relation_capability_gate": (
                    "Do not declare a relation implemented until the additive runtime "
                    "adapter passes endpoint, forward, backward, and batching tests."
                ),
            },
            "hazard_contract": {
                "hazard_name": HAZARD_NAME,
                "stable_hazard_id": STABLE_HAZARD_ID,
                "scope": "graph",
                "month_context_source": "prediction_origin_period_month",
                "forecast_horizon_steps": 1,
            },
            "target_contract": {
                "values_source": "targets/targets.npy",
                "mask_source": "targets/target_mask.npy",
                "target_names": [TARGET_NAME],
                "target_horizons": [TARGET_HORIZON],
            },
        }
        write_json(
            build_root / "metadata/runtime_adapter_contract.json",
            runtime_contract,
        )

        source_provenance = {
            "assembled_root": str(assembled_root),
            "stage03_audit_path": ASSEMBLED_INPUTS["audit"],
            "stage03_audit_sha256": sha256_file(
                assembled_root / ASSEMBLED_INPUTS["audit"]
            ),
            "stage03_schema_sha256": sha256_file(
                assembled_root / ASSEMBLED_INPUTS["schema"]
            ),
            "stage03_script": stage03_audit.get("script"),
            "stage03_dimensions": stage03_schema.get("dimensions"),
            "release_version": RELEASE_VERSION,
            "supersedes": str(existing_g22_root),
            "supersession_reason": (
                "Exact frozen G2.1 model-facing channel parity and view-specific "
                "history timestep semantics."
            ),
            "frozen_g21": {
                "root": str(g21_root),
                "audit_sha256": sha256_file(frozen_g21["audit_path"]),
                "builder_source": str(frozen_g21["builder_source"]),
                "builder_sha256": frozen_g21["builder_sha256"],
                "release_fingerprint": frozen_g21["fingerprint"],
            },
            "existing_g22_stage04": {
                "root": str(existing_g22_root),
                "audit_sha256": sha256_file(existing_g22["audit_path"]),
                "release_fingerprint": existing_g22["fingerprint"],
            },
            "containment_audit": (
                None
                if containment_audit is None
                else {
                    "path": str(containment_root / CONTAINMENT_AUDIT),
                    "sha256": sha256_file(containment_root / CONTAINMENT_AUDIT),
                    "script": containment_audit.get("script"),
                    "containment_contract": containment_audit.get(
                        "containment_contract"
                    ),
                }
            ),
        }
        write_json(
            build_root / "metadata/source_provenance.json",
            source_provenance,
        )

        immutable_after = {
            "stage03_audit_sha256": sha256_file(assembled_root / ASSEMBLED_INPUTS["audit"]),
            "g21_release_fingerprint": verify_frozen_g21_release(repo_root, g21_root)["fingerprint"],
            "existing_g22_release_fingerprint": verify_existing_g22_release(existing_g22_root)["fingerprint"],
        }
        source_artifacts_unchanged = immutable_before == immutable_after
        if not source_artifacts_unchanged:
            raise Stage04Error(
                "A Stage 03, frozen G2.1, or existing G2.2 source artifact changed during the build."
            )

        data_paths = sorted(
            path
            for path in build_root.rglob("*")
            if path.is_file()
            and path.name
            not in {
                "dataset_manifest.json",
                "model_input_audit.json",
                "model_input_report.md",
            }
        )
        artifact_records = [output_record(build_root, path) for path in data_paths]

        dimensions = {
            "graph_count_all": graph_count,
            "graph_count_model_eligible": int(graph_index["model_eligible"].sum()),
            "graph_count_train_eligible": int(
                graph_index["default_training_eligible"].sum()
            ),
            "graph_count_baseline_311_model_eligible": int(
                graph_index["baseline_311_model_eligible"].sum()
            ),
            "graph_count_baseline_311_train_eligible": int(
                graph_index["baseline_311_default_training_eligible"].sum()
            ),
            "node_count_per_graph": EXPECTED_TRACTS,
            "current_raw_candidate_feature_count": len(axes["current"]),
            "current_default_feature_count": len(axes["current_default"]),
            "current_model_channel_count_all_candidates": int(
                current_model_values.shape[-1]
            ),
            "history_length": args.history_length,
            "history_candidate_feature_count": len(axes["history"]),
            "history_default_feature_count": len(axes["history_default"]),
            "target_count": 1,
            "relation_count": len(relation_contracts),
        }
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "source_profile_name": SOURCE_PROFILE_NAME,
            "generated_at_utc": utc_now_iso(),
            "dimensions": dimensions,
            "tensor_shapes": {
                "current_node_values": list(current_model_values.shape),
                "current_node_standardized_values_all_candidates": list(
                    current_standardized.shape
                ),
                "current_node_observed_mask": list(current_observed_mask.shape),
                "history_values": list(history_model_values.shape),
                "history_timestep_mask": list(history_timestep_mask.shape),
                "history_family_timestep_mask": list(
                    family_semantics["family_mask"].shape
                ),
                "history_feature_observed_mask": list(history_feature_mask.shape),
                "targets": list(targets.shape),
                "target_mask": list(target_mask.shape),
            },
            "relations": relation_contracts,
            "experiments": compiled_views["experiments"],
            "artifacts": artifact_records,
        }
        manifest_path = build_root / "metadata/dataset_manifest.json"
        write_json(manifest_path, manifest)

        report_lines = [
            f"# Stage 04 — {PROFILE_NAME}",
            "",
            "## Status",
            "",
            "PASS",
            "",
            "## Dimensions",
            "",
            f"- Graph months: {graph_count}",
            f"- Nodes per graph: {EXPECTED_TRACTS}",
            f"- Current candidates: {len(axes['current'])}",
            f"- Current default features: {len(axes['current_default'])}",
            f"- Current all-candidate model channels: {current_model_values.shape[-1]}",
            f"- History: {args.history_length} × {len(axes['history'])}",
            f"- History default features: {len(axes['history_default'])}",
            f"- Relations: {', '.join(relation_contracts)}",
            "",
            "## Scientific contracts",
            "",
            "- Stage 03 and containment hashes were verified before compilation.",
            "- Targets and split assignments were not transformed.",
            "- Inherited G2.1 model-facing channels are copied from the verified frozen release.",
            "- Enrichment channels retain the registered G2.2-native training-only preprocessing.",
            "- Missingness remains explicit through current indicators and history masks.",
            "- Named history views use stored view-specific timestep masks.",
            "- History contexts end at prediction origin and contain only strictly earlier source information.",
            "- G2.1 and G2.2 ablations share the same underlying candidate tensors.",
            "",
            "## Next boundary",
            "",
            "The additive G2.2 runtime adapter must now select a named experiment view, "
            "construct live V2 schema objects, compile typed relations, and pass real "
            "forward/backward smoke tests. A post-Stage-04 G2.1 tensor-equivalence "
            "audit must pass before any Stage 05 implementation begins.",
            "",
        ]
        report_path = build_root / "metadata/model_input_report.md"
        report_path.write_text("\n".join(report_lines), encoding="utf-8")

        audit_payload = {
            "schema_version": SCHEMA_VERSION,
            "status": "PASS",
            "stage": STAGE_NAME,
            "generated_at_utc": utc_now_iso(),
            "script": {
                "name": Path(__file__).name,
                "version": SCRIPT_VERSION,
                "sha256": sha256_file(Path(__file__).resolve()),
                "python_version": platform.python_version(),
                "pandas_version": pd.__version__,
                "numpy_version": np.__version__,
                "pyarrow_version": getattr(pyarrow, "__version__", None),
            },
            "profile": {
                "name": PROFILE_NAME,
                "source_profile": SOURCE_PROFILE_NAME,
                "hazard_name": HAZARD_NAME,
                "stable_hazard_id": STABLE_HAZARD_ID,
                "target_name": TARGET_NAME,
                "target_horizon": TARGET_HORIZON,
            },
            "parameters": {
                "history_length": args.history_length,
                "require_containment_audit": not args.allow_missing_containment_audit,
                "g21_root": str(g21_root),
                "existing_g22_root": str(existing_g22_root),
                "release_version": RELEASE_VERSION,
            },
            "validation": {
                "stage03_hashes_verified": True,
                "source_artifacts_unchanged": source_artifacts_unchanged,
                "containment_audit_verified": containment_audit is not None,
                "exact_484_node_order": True,
                "exact_53_graph_axis": True,
                "graph_major_node_major_alignment": True,
                "target_separate_from_features": True,
                "training_only_preprocessing": True,
                "inherited_current_values_bitwise_equal": bool(
                    np.array_equal(
                        np.take(
                            current_standardized,
                            inherited["current_indices"],
                            axis=-1,
                        ),
                        overlaid["frozen_current"][..., : len(inherited["current_indices"])],
                    )
                ),
                "inherited_current_indicators_bitwise_equal": bool(
                    np.array_equal(
                        np.take(
                            current_model_values,
                            inherited["current_indices"] + len(axes["current"]),
                            axis=-1,
                        ),
                        overlaid["frozen_current"][..., len(inherited["current_indices"]):],
                    )
                ),
                "inherited_history_values_bitwise_equal": bool(
                    np.array_equal(
                        np.take(
                            history_model_values,
                            inherited["history_indices"],
                            axis=-1,
                        ),
                        overlaid["frozen_history"],
                    )
                ),
                "inherited_history_feature_masks_bitwise_equal": bool(
                    np.array_equal(
                        np.take(
                            history_feature_mask,
                            inherited["history_indices"],
                            axis=-1,
                        ),
                        np.load(
                            g21_root / G21_REQUIRED["history_feature_mask"],
                            allow_pickle=False,
                        ),
                    )
                ),
                "baseline_history_timestep_mask_bitwise_equal": bool(
                    np.array_equal(
                        family_semantics["view_masks"]["baseline_311"],
                        overlaid["frozen_history_timestep"],
                    )
                ),
                "baseline_history_time_index_exact": bool(
                    family_semantics["baseline_time_index"].equals(
                        overlaid["frozen_time_index"]
                    )
                ),
                "finite_current_model_values": bool(
                    np.isfinite(current_model_values).all()
                ),
                "finite_history_model_values": bool(
                    np.isfinite(history_model_values).all()
                ),
                "current_mask_matches_source_finite_values": bool(
                    np.array_equal(current_observed_mask, np.isfinite(current_raw))
                ),
                "history_mask_matches_source_finite_values_on_real_timesteps": bool(
                    np.array_equal(
                        history_feature_mask,
                        np.isfinite(history_raw)
                        & np.broadcast_to(
                            history_timestep_mask[..., None], history_raw.shape
                        ),
                    )
                ),
                "canonical_zero_history_padding": bool(
                    np.all(history_model_values[padding] == 0.0)
                ),
                "default_current_features_have_training_observations": bool(
                    np.all(
                        current_native_transform.observed_count[
                            axes["current_default_flags"]
                        ]
                        > 0
                    )
                ),
                "default_history_features_have_training_observations": bool(
                    np.all(
                        history_native_transform.observed_count[
                            axes["history_default_flags"]
                        ]
                        > 0
                    )
                ),
                "relations_compiled": sorted(relation_contracts),
                "named_experiment_views_compiled": sorted(
                    compiled_views["experiments"]
                ),
                "ready_for_stage04b": True,
                "ready_for_runtime_adapter": False,
                "post_stage04_g21_tensor_equivalence_required": True,
            },
            "counts": dimensions,
            "preprocessing": {
                "latest_training_origin_month": str(latest_train_origin),
                "current_training_unobserved_feature_count": len(
                    current_never_observed
                ),
                "history_training_unobserved_feature_count": len(
                    history_never_observed
                ),
                "history_neutralized_feature_count": len(history_neutralized),
            },
            "source_provenance": source_provenance,
            "immutability": {
                "before": immutable_before,
                "after": immutable_after,
                "source_artifacts_unchanged": source_artifacts_unchanged,
            },
            "outputs": {
                **{
                    record["relative_path"]: record
                    for record in artifact_records
                },
                manifest_path.relative_to(build_root).as_posix(): output_record(
                    build_root, manifest_path
                ),
                report_path.relative_to(build_root).as_posix(): output_record(
                    build_root, report_path
                ),
            },
        }
        mandatory_validation_keys = (
            "stage03_hashes_verified",
            "source_artifacts_unchanged",
            "exact_484_node_order",
            "exact_53_graph_axis",
            "graph_major_node_major_alignment",
            "target_separate_from_features",
            "training_only_preprocessing",
            "inherited_current_values_bitwise_equal",
            "inherited_current_indicators_bitwise_equal",
            "inherited_history_values_bitwise_equal",
            "inherited_history_feature_masks_bitwise_equal",
            "baseline_history_timestep_mask_bitwise_equal",
            "baseline_history_time_index_exact",
            "finite_current_model_values",
            "finite_history_model_values",
            "current_mask_matches_source_finite_values",
            "history_mask_matches_source_finite_values_on_real_timesteps",
            "canonical_zero_history_padding",
            "default_current_features_have_training_observations",
            "default_history_features_have_training_observations",
            "ready_for_stage04b",
        )
        failed_validation = [
            key
            for key in mandatory_validation_keys
            if audit_payload["validation"].get(key) is not True
        ]
        if failed_validation:
            raise Stage04Error(
                "Mandatory Stage 04 v1.1 validation failed: "
                + ", ".join(failed_validation)
            )

        audit_path = build_root / "metadata/model_input_audit.json"
        write_json(audit_path, audit_payload)

        for relative, record in audit_payload["outputs"].items():
            path = build_root / relative
            require_file(path, f"Stage 04 output {relative}")
            if sha256_file(path) != record["sha256"]:
                raise Stage04Error(f"Output hash changed before finalize: {relative}")

        if output_root.exists():
            raise FileExistsError(
                f"Refusing to overwrite immutable Stage 04 v1.1 output: {output_root}"
            )
        build_root.rename(output_root)

        final_audit = read_json(output_root / "metadata/model_input_audit.json")
        for relative, record in final_audit["outputs"].items():
            path = output_root / relative
            require_file(path, f"finalized Stage 04 output {relative}")
            if sha256_file(path) != record["sha256"]:
                raise Stage04Error(f"Finalized output hash mismatch: {relative}")

        if args.archive_path is not None:
            archive_path = resolve_path(repo_root, args.archive_path)
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            if archive_path.exists():
                raise FileExistsError(f"Refusing to overwrite archive: {archive_path}")
            with tarfile.open(archive_path, "w:gz") as archive:
                archive.add(output_root, arcname=output_root.name)

        return output_root, final_audit
    except Exception:
        if build_root.exists():
            shutil.rmtree(build_root, ignore_errors=True)
        raise


# =============================================================================
# Self-test and CLI
# =============================================================================


def run_self_test() -> None:
    values = np.asarray(
        [
            [[1.0, np.nan, np.nan], [3.0, 5.0, np.nan]],
            [[5.0, 7.0, np.nan], [7.0, 9.0, np.nan]],
        ],
        dtype=np.float64,
    )
    mask = np.isfinite(values)
    transform = fit_transform_parameters(
        values[:1],
        mask[:1],
        ("a", "b", "unused"),
        default_enabled=np.asarray([True, True, False]),
        label="self-test",
    )
    transformed = transform.transform(values, mask)
    if transformed.shape != values.shape or not np.isfinite(transformed).all():
        raise Stage04Error("Self-test transform failed.")
    if not transform.zero_observed[2] or not np.all(transformed[..., 2] == 0.0):
        raise Stage04Error("Self-test zero-observed neutralization failed.")

    zone_ids = [f"z{index:03d}" for index in range(EXPECTED_TRACTS)]
    nodes = pd.DataFrame(
        {
            "zone_id": zone_ids,
            "benchmark_tract_index": list(range(EXPECTED_TRACTS)),
        }
    )
    history_rows = []
    for month_index, month in enumerate(("2020-01", "2020-02", "2020-03")):
        for node_index, zone_id in enumerate(zone_ids):
            history_rows.append(
                {
                    "zone_id": zone_id,
                    "CTUID": zone_id,
                    "CTNAME": zone_id,
                    "DGUID": zone_id,
                    "benchmark_tract_index": node_index,
                    "context_period_month": month,
                    "context_period_ordinal": month_index,
                    "x": float(month_index + node_index),
                }
            )
    history = pd.DataFrame(history_rows)
    history_mask = history.copy()
    history_mask["x"] = True
    graph_index = pd.DataFrame(
        {
            "graph_index": [0],
            "prediction_origin_period_month": ["2020-03"],
        }
    )
    raw, timestep, feature_mask, time_index, eligibility = build_history_arrays(
        history=history,
        history_mask=history_mask,
        nodes=nodes,
        graph_index=graph_index,
        history_features=("x",),
        history_length=2,
    )
    if raw.shape != (1, EXPECTED_TRACTS, 2, 1):
        raise Stage04Error("Self-test history shape failed.")
    if not bool(timestep.all()) or not bool(feature_mask.all()):
        raise Stage04Error("Self-test history masks failed.")
    if time_index["context_period_month"].tolist() != ["2020-02", "2020-03"]:
        raise Stage04Error("Self-test history selection failed.")
    if time_index["nominal_source_period_month"].tolist() != [
        "2020-01",
        "2020-02",
    ]:
        raise Stage04Error("Self-test nominal source-time mapping failed.")
    if int(eligibility.iloc[0]["history_timestep_count"]) != 2:
        raise Stage04Error("Self-test history eligibility failed.")

    # The manifest stores flags in canonical all-candidate order, while a named
    # view may group the same selected features in a different scientific order.
    # Containment is a membership contract, not an order-equality contract.
    synthetic_current = tuple(
        f"current_{index:03d}" for index in range(EXPECTED_CURRENT_CANDIDATES)
    )
    synthetic_history = tuple(
        f"history_{index:03d}" for index in range(EXPECTED_HISTORY_CANDIDATES)
    )
    synthetic_current_default = tuple(
        reversed(synthetic_current[:EXPECTED_CURRENT_DEFAULT])
    )
    synthetic_history_default = tuple(
        reversed(synthetic_history[:EXPECTED_HISTORY_DEFAULT])
    )
    synthetic_manifest = pd.DataFrame(
        [
            {
                "output_feature_name": name,
                "axis": "current",
                "default_model_input": index < EXPECTED_CURRENT_DEFAULT,
            }
            for index, name in enumerate(synthetic_current)
        ]
        + [
            {
                "output_feature_name": name,
                "axis": "history",
                "default_model_input": index < EXPECTED_HISTORY_DEFAULT,
            }
            for index, name in enumerate(synthetic_history)
        ]
    )
    synthetic_axes = infer_axes(
        {
            "views": {
                "current_views": {
                    "g22_current_all_candidates": {
                        "features": list(synthetic_current),
                    },
                    "g22_current_full": {
                        "features": list(synthetic_current_default),
                    },
                },
                "history_views": {
                    "all_history_candidates": {
                        "features": list(synthetic_history),
                    },
                    "full_311_era5_overflow": {
                        "features": list(synthetic_history_default),
                    },
                },
            },
            "current": pd.DataFrame(columns=list(synthetic_current)),
            "history": pd.DataFrame(columns=list(synthetic_history)),
            "feature_manifest": synthetic_manifest,
        }
    )
    if int(synthetic_axes["current_default_flags"].sum()) != EXPECTED_CURRENT_DEFAULT:
        raise Stage04Error("Self-test current default membership resolution failed.")
    if int(synthetic_axes["history_default_flags"].sum()) != EXPECTED_HISTORY_DEFAULT:
        raise Stage04Error("Self-test history default membership resolution failed.")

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
        "--assembled-dir",
        type=Path,
        default=DEFAULT_ASSEMBLED_ROOT,
        help="Sealed Stage 03 assembled release.",
    )
    parser.add_argument(
        "--containment-dir",
        type=Path,
        default=DEFAULT_CONTAINMENT_ROOT,
        help="Stage 03b G2/G2.1 containment-validation release.",
    )
    parser.add_argument(
        "--g21-root",
        type=Path,
        default=DEFAULT_G21_ROOT,
        help="Frozen G2.1 model-input release used for exact inherited channels.",
    )
    parser.add_argument(
        "--existing-g22-root",
        type=Path,
        default=DEFAULT_EXISTING_G22_ROOT,
        help="Immutable Stage 04 v1.0.1 release used for native-enrichment parity.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="New immutable Stage 04 v1.1 model-input directory.",
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=12,
        help="Trailing history-context length. Default: 12 months.",
    )
    parser.add_argument(
        "--archive-path",
        type=Path,
        default=None,
        help="Optional tar.gz path. No archive is created unless supplied.",
    )
    parser.add_argument(
        "--allow-missing-containment-audit",
        action="store_true",
        help="Permit compilation without Stage 03b. Not recommended.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run in-memory contract tests and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    try:
        output_root, audit = build_stage04(args)
    except Exception as exc:
        print(f"Status: FAIL\n{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    counts = audit.get("counts", {})
    validation = audit.get("validation", {})
    print("Status: PASS")
    print(
        "Graphs: {graphs}; nodes/graph: {nodes}; current candidates: {current}; "
        "history: {history_length}×{history}".format(
            graphs=counts.get("graph_count_all"),
            nodes=counts.get("node_count_per_graph"),
            current=counts.get("current_raw_candidate_feature_count"),
            history_length=counts.get("history_length"),
            history=counts.get("history_candidate_feature_count"),
        )
    )
    print(
        "Default views: current={current}; history={history}; relations=3".format(
            current=counts.get("current_default_feature_count"),
            history=counts.get("history_default_feature_count"),
        )
    )
    print(f"Model-input release: {output_root}")
    print(f"Ready for Stage 04b: {validation.get('ready_for_stage04b')}")
    print(
        "Post-Stage-04 G2.1 tensor-equivalence required: "
        f"{validation.get('post_stage04_g21_tensor_equivalence_required')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
