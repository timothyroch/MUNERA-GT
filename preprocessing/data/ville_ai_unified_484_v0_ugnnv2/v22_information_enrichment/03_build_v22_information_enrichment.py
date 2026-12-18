#!/usr/bin/env python3
"""
Stage 03 — Assemble the sealed G2.2 information-enrichment release.

This stage is intentionally model-neutral. It verifies and joins the frozen
G2.1 materialization with the sealed G2.2 source branches:

- the original 98 static, 5 snapshot, and 20 monthly 311 features
- the 100-feature ERA5-Land forecast-safe tract-month release
- the corrected wastewater-overflow history release
- the causal longitudinal census and remote-sensing state
- the detailed hydrological tract state
- spatial adjacency, directed D8 surface flow, and shared-cuvette relations

It performs no imputation, scaling, model fitting, target transformation, or
split-dependent preprocessing. Those operations belong to Stage 04 and must be
fit on training data only.

The assembled release contains complete candidate feature tables, explicit
observation masks, source-period metadata, relation tables, feature views, and
an auditable ablation plan. The frozen G2.1 directories are read-only inputs.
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCRIPT_NAME = "03_build_v22_information_enrichment.py"
SCRIPT_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"
STAGE_NAME = "03_build_v22_information_enrichment"
PROFILE_NAME = "v22_information_enriched"

EXPECTED_TRACTS = 484
EXPECTED_TARGET_MONTHS = 53
EXPECTED_TARGET_ROWS = EXPECTED_TRACTS * EXPECTED_TARGET_MONTHS
EXPECTED_HISTORY_CONTEXT_MONTHS = 124
EXPECTED_HISTORY_CONTEXT_ROWS = EXPECTED_TRACTS * EXPECTED_HISTORY_CONTEXT_MONTHS

EXPECTED_BASE_STATIC_FEATURES = 98
EXPECTED_BASE_SNAPSHOT_FEATURES = 5
EXPECTED_BASE_HISTORY_FEATURES = 20
EXPECTED_LONGITUDINAL_ALL_FEATURES = 295
EXPECTED_LONGITUDINAL_DEFAULT_FEATURES = 287
EXPECTED_HYDROLOGY_ALL_FEATURES = 64
EXPECTED_HYDROLOGY_DEFAULT_FEATURES = 55
EXPECTED_ERA5_FEATURES = 100
EXPECTED_OVERFLOW_RAW_FEATURES = 19
EXPECTED_OVERFLOW_TRANSFORMED_FEATURES = 19
EXPECTED_OVERFLOW_DEFAULT_FEATURES = 17

EXPECTED_CURRENT_ALL_FEATURES = (
    EXPECTED_BASE_STATIC_FEATURES
    + EXPECTED_BASE_SNAPSHOT_FEATURES
    + EXPECTED_LONGITUDINAL_ALL_FEATURES
    + EXPECTED_HYDROLOGY_ALL_FEATURES
)
EXPECTED_CURRENT_DEFAULT_FEATURES = (
    EXPECTED_BASE_STATIC_FEATURES
    + EXPECTED_BASE_SNAPSHOT_FEATURES
    + EXPECTED_LONGITUDINAL_DEFAULT_FEATURES
    + EXPECTED_HYDROLOGY_DEFAULT_FEATURES
)
EXPECTED_HISTORY_ALL_FEATURES = (
    EXPECTED_BASE_HISTORY_FEATURES
    + EXPECTED_ERA5_FEATURES
    + EXPECTED_OVERFLOW_RAW_FEATURES
    + EXPECTED_OVERFLOW_TRANSFORMED_FEATURES
)
EXPECTED_HISTORY_DEFAULT_FEATURES = (
    EXPECTED_BASE_HISTORY_FEATURES
    + EXPECTED_ERA5_FEATURES
    + EXPECTED_OVERFLOW_DEFAULT_FEATURES
)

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
DEFAULT_OUTPUT_ROOT = DEFAULT_RELEASE_ROOT / "assembled"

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

# These hashes were independently sealed from the completed branches.
SEALED_FILES: dict[str, tuple[str, str]] = {
    "longitudinal_script": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "01_prepare_longitudinal_evolution.py",
        "a3e932ad74912ef52e0c651197c2a99517d175952d10a23a1a9d444f1e533e7e",
    ),
    "longitudinal_state": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "longitudinal/tract_month_longitudinal_state.parquet",
        "8b7756d9b1568749654fa3c75a12674273636b7268a1a64fecb0655e41f627ca",
    ),
    "longitudinal_mask": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "longitudinal/tract_month_longitudinal_observed_mask.parquet",
        "b336311e89062bf5eeecdd42e568548dfd32aee3f6ea57c9a978d519c287952f",
    ),
    "longitudinal_schema": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "metadata/longitudinal_feature_schema.json",
        "672138843ef8acd21e362c4a3495aed52ac8df5d8b1d5f63641ba48cd19434a2",
    ),
    "longitudinal_audit": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "metadata/longitudinal_preparation_audit.json",
        "ae6adb7aa3dbccd3f5ef299556261f731c95e760bf81a2e7e74b57e5a72a4b7e",
    ),
    "hydrology_script": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "02_prepare_detailed_hydrology.py",
        "494f8f262ff8188d8d9b8aaa69cbeb15f138a686a8234d55ffeea8b6fc4f4d5c",
    ),
    "hydrology_features": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "hydrology/tract_hydrology_features.parquet",
        "f0b2b156e4d1ef92187de1c9c10a814c5c49606a75f31642dd5aced06cd0b050",
    ),
    "hydrology_mask": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "hydrology/tract_hydrology_observed_mask.parquet",
        "5c44a5515e79bdc91f656ebcaf47955cf002d6d8bf1d7a5973b4aa5db4c6639a",
    ),
    "d8_relation": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "hydrology/d8_surface_flow_relation.parquet",
        "f37ea5553b509aa0b41815cf4ef161c5fc1d8c2a7075b1c8051d79dc36343f97",
    ),
    "shared_cuvette_relation": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "hydrology/shared_cuvette_relation.parquet",
        "8fd03e0f714fc5f4fde2d99ef1df256bab1a63f21fa74813a4c7b36b040b6815",
    ),
    "hydrology_schema": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "metadata/hydrology_feature_schema.json",
        "31556181a4e84385cca3e61f426773404a9edb28d7f019a5099e2b36e2785924",
    ),
    "hydrology_relation_manifest": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "metadata/hydrology_relation_manifest.json",
        "eb96e51cef308d63036050597f87c94292a9277043d7e64bef0bd455ed1001e9",
    ),
    "hydrology_audit": (
        "data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/"
        "metadata/hydrology_preparation_audit.json",
        "90f80fbac39478fd44163923518b0d484395ab035f9403a218109e3bd9bba4f5",
    ),
    "overflow_script": (
        "data/external/montreal_wastewater_overflows/"
        "07_prepare_v22_overflow_history.py",
        "654764b6ebad5ec785fe2d08b4b92c0b278ea606aaf3bc3f3616adcc0656eedf",
    ),
    "overflow_extended": (
        "data/external/montreal_wastewater_overflows/outputs/v22_prepared/"
        "overflow_v22_extended_tract_month.parquet",
        "6e1f30d893653c61b51023c44fe1b79605256a3d06e3d6eaf20d8a89ea1beae5",
    ),
    "overflow_schema": (
        "data/external/montreal_wastewater_overflows/outputs/v22_prepared/"
        "overflow_v22_feature_schema.json",
        "dff330244a336b3bc578566eb4390ebaca9ff4739f158c27e2cd1b5bd9ea50bd",
    ),
    "overflow_audit": (
        "data/external/montreal_wastewater_overflows/outputs/v22_prepared/"
        "overflow_v22_preparation_audit.json",
        "7c806fc4b62f6eb98a6a20230ac5bcbf2cc98def402b6a9f190bb8d9d5a773e4",
    ),
    "era5_tract_month": (
        "data/external/era5_land/processed/"
        "era5_land_complete_forecast_safe_tract_month.parquet",
        "aa949c1d7e4fc268a2fd9d8fb1175a5bf8601a50cf878fe8559d36733665c2c1",
    ),
    "era5_schema": (
        "data/external/era5_land/output/"
        "era5_land_complete_tract_feature_schema.json",
        "935bac1d1423709007dd43206cdfc80e6c5e9b4317d01aec2f2071ab6f928c45",
    ),
    "era5_audit": (
        "data/external/era5_land/output/"
        "era5_land_complete_tract_attachment_audit.json",
        "85514d107f2aa19ca6f7d21ec83b7f501297bc1a83db16ec51f966b516e8031e",
    ),
}


class AssemblyError(RuntimeError):
    """Raised when a source or assembly contract is violated."""


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    role: str
    path: str
    sha256: str
    size_bytes: int
    status: str
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "role": self.role,
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "status": self.status,
            "notes": self.notes,
        }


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


def resolve_path(repo_root: Path, path: Path | str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    return candidate.resolve()


def relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AssemblyError(f"Unable to read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AssemblyError(f"JSON root must be an object: {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise AssemblyError(f"{label} is missing required columns: {missing}")


def require_unique(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    duplicated = frame.duplicated(list(columns), keep=False)
    if bool(duplicated.any()):
        examples = frame.loc[duplicated, list(columns)].head(20).to_dict("records")
        raise AssemblyError(
            f"{label} contains duplicate keys {tuple(columns)}. Examples: {examples}"
        )


def require_exact_order(
    observed: Sequence[Any], expected: Sequence[Any], label: str
) -> None:
    observed_list = list(observed)
    expected_list = list(expected)
    if observed_list == expected_list:
        return
    limit = max(len(observed_list), len(expected_list))
    mismatch = None
    for index in range(limit):
        left = observed_list[index] if index < len(observed_list) else None
        right = expected_list[index] if index < len(expected_list) else None
        if left != right:
            mismatch = (index, left, right)
            break
    raise AssemblyError(
        f"{label} order mismatch at index {mismatch[0]}: "
        f"observed={mismatch[1]!r}, expected={mismatch[2]!r}"
    )


def normalize_month_series(series: pd.Series, label: str) -> pd.Series:
    try:
        periods = pd.PeriodIndex(series.astype(str), freq="M")
    except Exception as exc:
        raise AssemblyError(f"Unable to parse monthly values in {label}") from exc
    return pd.Series(periods.astype(str), index=series.index, dtype="string")


def add_months_value(value: Any, months: int) -> str:
    try:
        return str(pd.Period(str(value), freq="M") + months)
    except Exception as exc:
        raise AssemblyError(f"Invalid period value {value!r}") from exc


def add_months_series(series: pd.Series, months: int) -> pd.Series:
    return series.astype(str).map(lambda value: add_months_value(value, months)).astype(
        "string"
    )


def finite_numeric_frame(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    numeric = frame[list(columns)].apply(pd.to_numeric, errors="coerce")
    return np.isfinite(numeric.to_numpy(dtype=np.float64, na_value=np.nan))


def validate_value_mask(
    values: pd.DataFrame,
    mask: pd.DataFrame,
    feature_columns: Sequence[str],
    label: str,
) -> None:
    require_columns(values, feature_columns, f"{label} values")
    require_columns(mask, feature_columns, f"{label} mask")
    finite = finite_numeric_frame(values, feature_columns)
    mask_values = mask[list(feature_columns)].astype(bool).to_numpy(copy=True)
    invalid_true = mask_values & ~finite
    if invalid_true.any():
        row, column = np.argwhere(invalid_true)[0]
        raise AssemblyError(
            f"{label} mask marks a non-finite value as observed at row {row}, "
            f"feature {feature_columns[int(column)]!r}"
        )


def output_record(root: Path, path: Path, row_count: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }
    if row_count is not None:
        record["row_count"] = int(row_count)
    return record


def prefixed_columns(columns: Sequence[str], prefix: str) -> list[str]:
    return [f"{prefix}{column}" for column in columns]


def rename_feature_frame(
    frame: pd.DataFrame, columns: Sequence[str], prefix: str
) -> pd.DataFrame:
    return frame[list(columns)].rename(
        columns={column: f"{prefix}{column}" for column in columns}
    )


def bool_mask_frame(
    frame: pd.DataFrame, columns: Sequence[str], prefix: str
) -> pd.DataFrame:
    result = frame[list(columns)].copy()
    for column in columns:
        result[column] = result[column].astype("boolean").fillna(False).astype(bool)
    return result.rename(columns={column: f"{prefix}{column}" for column in columns})


def safe_unique_count(series: pd.Series) -> int:
    return int(series.dropna().nunique())


# ---------------------------------------------------------------------------
# Source verification
# ---------------------------------------------------------------------------


def verify_sealed_files(
    repo_root: Path, skip_hash_checks: bool
) -> tuple[dict[str, Path], list[SourceRecord]]:
    resolved: dict[str, Path] = {}
    records: list[SourceRecord] = []
    for source_id, (relative_path, expected_hash) in SEALED_FILES.items():
        path = resolve_path(repo_root, relative_path)
        if not path.is_file():
            raise AssemblyError(f"Missing sealed source {source_id}: {path}")
        observed_hash = sha256_file(path)
        if not skip_hash_checks and observed_hash != expected_hash:
            raise AssemblyError(
                f"Sealed hash mismatch for {source_id}: observed {observed_hash}, "
                f"expected {expected_hash}"
            )
        resolved[source_id] = path
        records.append(
            SourceRecord(
                source_id=source_id,
                role="sealed_g22_source",
                path=relative_to_repo(path, repo_root),
                sha256=observed_hash,
                size_bytes=path.stat().st_size,
                status="HASH_SKIPPED" if skip_hash_checks else "PASS",
            )
        )
    return resolved, records


def records_from_audit_outputs(
    audit: Mapping[str, Any], root: Path
) -> dict[str, Mapping[str, Any]]:
    outputs = audit.get("outputs")
    if not isinstance(outputs, Mapping):
        raise AssemblyError("Audit outputs must be an object")
    result: dict[str, Mapping[str, Any]] = {}
    for key, value in outputs.items():
        if not isinstance(value, Mapping):
            continue
        path_value = value.get("path") or value.get("relative_path")
        if not isinstance(path_value, str):
            if isinstance(key, str) and "/" in key:
                path_value = key
            else:
                continue
        normalized = path_value.replace("\\", "/")
        path_obj = Path(normalized)
        if path_obj.is_absolute():
            try:
                relpath = path_obj.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                marker = root.name + "/"
                if marker in normalized:
                    relpath = normalized.split(marker, 1)[1]
                else:
                    continue
        else:
            relpath = path_obj.as_posix()
        result[relpath] = value
    return result


def verify_audited_file(
    root: Path,
    relpath: str,
    records: Mapping[str, Mapping[str, Any]],
    label: str,
) -> Path:
    path = root / relpath
    if not path.is_file():
        raise AssemblyError(f"Missing {label}: {path}")
    record = records.get(relpath)
    if record is None:
        matching = [
            value
            for key, value in records.items()
            if key.endswith(relpath) or relpath.endswith(key)
        ]
        if len(matching) == 1:
            record = matching[0]
    if record is None:
        raise AssemblyError(f"Audit does not record {label}: {relpath}")
    expected_hash = record.get("sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise AssemblyError(f"Audit has no valid SHA-256 for {label}: {relpath}")
    observed_hash = sha256_file(path)
    if observed_hash != expected_hash:
        raise AssemblyError(
            f"Audited hash mismatch for {label}: observed {observed_hash}, "
            f"expected {expected_hash}"
        )
    return path


def verify_base_stage2(
    repo_root: Path, stage2_root: Path
) -> tuple[dict[str, Path], dict[str, Any], list[SourceRecord]]:
    audit_path = stage2_root / BASE_STAGE2_INPUTS["audit"]
    schema_path = stage2_root / BASE_STAGE2_INPUTS["schema"]
    if not audit_path.is_file() or not schema_path.is_file():
        raise AssemblyError(f"Frozen Stage 02 release is incomplete: {stage2_root}")
    audit = read_json(audit_path)
    schema = read_json(schema_path)
    if audit.get("status") != "PASS":
        raise AssemblyError(
            f"Frozen Stage 02 audit status must be PASS, observed {audit.get('status')!r}"
        )
    records = records_from_audit_outputs(audit, stage2_root)
    paths: dict[str, Path] = {}
    source_records: list[SourceRecord] = []
    for source_id, relpath in BASE_STAGE2_INPUTS.items():
        if source_id in {"audit", "schema"}:
            continue
        path = verify_audited_file(
            stage2_root, relpath, records, f"Stage 02 {source_id}"
        )
        paths[source_id] = path
        source_records.append(
            SourceRecord(
                source_id=f"base_stage2_{source_id}",
                role="frozen_g21_materialization",
                path=relative_to_repo(path, repo_root),
                sha256=sha256_file(path),
                size_bytes=path.stat().st_size,
                status="PASS",
            )
        )
    for source_id, path in (("base_stage2_audit", audit_path), ("base_stage2_schema", schema_path)):
        source_records.append(
            SourceRecord(
                source_id=source_id,
                role="frozen_g21_materialization_contract",
                path=relative_to_repo(path, repo_root),
                sha256=sha256_file(path),
                size_bytes=path.stat().st_size,
                status="PASS",
            )
        )
    return paths, {"audit": audit, "schema": schema}, source_records


def locate_and_verify_spatial_adjacency(
    repo_root: Path, model_input_root: Path
) -> tuple[Path, dict[str, Any], list[SourceRecord]]:
    audit_path = model_input_root / "metadata/training_input_audit.json"
    if not audit_path.is_file():
        raise AssemblyError(f"Missing frozen G2.1 training-input audit: {audit_path}")
    audit = read_json(audit_path)
    if audit.get("status") != "PASS":
        raise AssemblyError(
            f"Frozen G2.1 training-input audit must be PASS, observed {audit.get('status')!r}"
        )
    relation_root = model_input_root / "relations"
    candidates = sorted(
        path
        for path in relation_root.rglob("*.parquet")
        if "spatial" in path.name.casefold()
        and "adjacency" in path.name.casefold()
    )
    if len(candidates) != 1:
        raise AssemblyError(
            "Expected exactly one frozen spatial-adjacency Parquet under "
            f"{relation_root}, observed {len(candidates)}: {candidates}"
        )
    spatial_path = candidates[0]
    relpath = spatial_path.relative_to(model_input_root).as_posix()
    records = records_from_audit_outputs(audit, model_input_root)
    record = records.get(relpath)
    if record is None:
        output_map = audit.get("outputs", {})
        if isinstance(output_map, Mapping):
            raw = output_map.get(relpath)
            if isinstance(raw, Mapping):
                record = raw
    if record is None:
        raise AssemblyError(
            f"Frozen training-input audit does not record spatial adjacency: {relpath}"
        )
    expected_hash = record.get("sha256")
    observed_hash = sha256_file(spatial_path)
    if expected_hash != observed_hash:
        raise AssemblyError(
            f"Frozen spatial-adjacency hash mismatch: observed {observed_hash}, "
            f"expected {expected_hash}"
        )
    records_out = [
        SourceRecord(
            source_id="frozen_spatial_adjacency",
            role="frozen_g21_relation",
            path=relative_to_repo(spatial_path, repo_root),
            sha256=observed_hash,
            size_bytes=spatial_path.stat().st_size,
            status="PASS",
        ),
        SourceRecord(
            source_id="frozen_g21_training_input_audit",
            role="frozen_g21_relation_contract",
            path=relative_to_repo(audit_path, repo_root),
            sha256=sha256_file(audit_path),
            size_bytes=audit_path.stat().st_size,
            status="PASS",
        ),
    ]
    return spatial_path, audit, records_out


def validate_branch_audits(paths: Mapping[str, Path]) -> dict[str, Any]:
    longitudinal = read_json(paths["longitudinal_audit"])
    hydrology = read_json(paths["hydrology_audit"])
    overflow = read_json(paths["overflow_audit"])
    era5 = read_json(paths["era5_audit"])

    if longitudinal.get("status") != "PASS" or not longitudinal.get(
        "ready_for_information_enrichment_overlay"
    ):
        raise AssemblyError("Longitudinal branch is not ready for the G2.2 overlay")
    hydrology_ready = hydrology.get("readiness", {}).get(
        "ready_for_information_enrichment_overlay"
    )
    if hydrology.get("status") != "PASS" or hydrology_ready is not True:
        raise AssemblyError("Hydrology branch is not ready for the G2.2 overlay")
    overflow_ready = overflow.get("readiness", {}).get(
        "ready_for_information_enriched_history_overlay"
    )
    if overflow.get("status") != "PASS" or overflow_ready is not True:
        raise AssemblyError("Overflow branch is not ready for the G2.2 overlay")
    if era5.get("status") != "PASS":
        raise AssemblyError("ERA5 tract attachment audit is not PASS")
    era5_validation = era5.get("validation", {})
    expected_era5 = {
        "tract_count": EXPECTED_TRACTS,
        "month_count": EXPECTED_TARGET_MONTHS,
        "row_count": EXPECTED_TARGET_ROWS,
        "feature_count": EXPECTED_ERA5_FEATURES,
        "null_count": 0,
        "feature_infinite_count": 0,
    }
    for key, expected in expected_era5.items():
        if era5_validation.get(key) != expected:
            raise AssemblyError(
                f"ERA5 audit {key} mismatch: observed {era5_validation.get(key)!r}, "
                f"expected {expected!r}"
            )
    return {
        "longitudinal": longitudinal,
        "hydrology": hydrology,
        "overflow": overflow,
        "era5": era5,
    }


# ---------------------------------------------------------------------------
# Base-table loading and alignment
# ---------------------------------------------------------------------------


def read_base_tables(paths: Mapping[str, Path]) -> dict[str, pd.DataFrame]:
    return {
        "nodes": pd.read_parquet(paths["nodes"]),
        "static": pd.read_parquet(paths["static"]),
        "static_mask": pd.read_parquet(paths["static_mask"]),
        "snapshot": pd.read_parquet(paths["snapshot"]),
        "snapshot_mask": pd.read_parquet(paths["snapshot_mask"]),
        "history": pd.read_parquet(paths["history"]),
        "history_mask": pd.read_parquet(paths["history_mask"]),
        "target": pd.read_parquet(paths["target"]),
        "splits": pd.read_parquet(paths["splits"]),
        "supervision": pd.read_parquet(paths["supervision"]),
        "feature_dictionary": pd.read_csv(paths["feature_dictionary"]),
    }


def infer_base_feature_axes(
    tables: Mapping[str, pd.DataFrame]
) -> dict[str, tuple[str, ...]]:
    static_features = tuple(
        column for column in tables["static"].columns if column not in IDENTITY_COLUMNS
    )
    snapshot_metadata = {
        "example_id",
        *IDENTITY_COLUMNS,
        "history_cutoff_period_month",
        "prediction_origin_period_month",
        "origin_period_month",
        "target_period_month",
        "forecast_horizon_months",
        "snapshot_available",
        "source_year",
        "effective_from_period_month",
        "effective_until_period_month",
    }
    snapshot_features = tuple(
        column
        for column in tables["snapshot"].columns
        if column not in snapshot_metadata
    )
    history_metadata = {
        *IDENTITY_COLUMNS,
        "period_month",
        "available_from_period_month",
    }
    history_features = tuple(
        column
        for column in tables["history"].columns
        if column not in history_metadata
    )
    counts = {
        "static": len(static_features),
        "snapshot": len(snapshot_features),
        "history": len(history_features),
    }
    expected = {
        "static": EXPECTED_BASE_STATIC_FEATURES,
        "snapshot": EXPECTED_BASE_SNAPSHOT_FEATURES,
        "history": EXPECTED_BASE_HISTORY_FEATURES,
    }
    if counts != expected:
        raise AssemblyError(
            f"Frozen base feature counts changed: observed {counts}, expected {expected}"
        )
    all_names = set(static_features) | set(snapshot_features) | set(history_features)
    if TARGET_NAME in all_names:
        raise AssemblyError("Target column leaked into a frozen model-input feature axis")
    return {
        "static": static_features,
        "snapshot": snapshot_features,
        "history": history_features,
    }


def canonical_nodes(nodes: pd.DataFrame) -> pd.DataFrame:
    require_columns(nodes, IDENTITY_COLUMNS, "tract_nodes")
    require_unique(nodes, ("zone_id",), "tract_nodes")
    result = nodes.copy()
    result["zone_id"] = result["zone_id"].astype("string")
    result["benchmark_tract_index"] = pd.to_numeric(
        result["benchmark_tract_index"], errors="raise"
    ).astype("int64")
    result = result.sort_values("benchmark_tract_index", kind="stable").reset_index(
        drop=True
    )
    if len(result) != EXPECTED_TRACTS:
        raise AssemblyError(
            f"Expected {EXPECTED_TRACTS} nodes, observed {len(result)}"
        )
    require_exact_order(
        result["benchmark_tract_index"].tolist(),
        list(range(EXPECTED_TRACTS)),
        "benchmark_tract_index",
    )
    return result


def align_tract_table(
    frame: pd.DataFrame, nodes: pd.DataFrame, label: str
) -> pd.DataFrame:
    require_columns(frame, ("zone_id", "benchmark_tract_index"), label)
    require_unique(frame, ("zone_id",), label)
    work = frame.copy()
    work["zone_id"] = work["zone_id"].astype("string")
    work["benchmark_tract_index"] = pd.to_numeric(
        work["benchmark_tract_index"], errors="raise"
    ).astype("int64")
    indexed = work.set_index("zone_id")
    expected_zone_ids = nodes["zone_id"].astype(str).tolist()
    missing = sorted(set(expected_zone_ids) - set(indexed.index.astype(str)))
    extra = sorted(set(indexed.index.astype(str)) - set(expected_zone_ids))
    if missing or extra:
        raise AssemblyError(
            f"{label} node mismatch. Missing={missing[:20]}, extra={extra[:20]}"
        )
    indexed.index = indexed.index.astype(str)
    aligned = indexed.loc[expected_zone_ids].reset_index()
    require_exact_order(
        aligned["benchmark_tract_index"].astype(int).tolist(),
        list(range(EXPECTED_TRACTS)),
        f"{label}.benchmark_tract_index",
    )
    return aligned


def canonical_supervision(
    supervision: pd.DataFrame, nodes: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    origin_column = (
        "prediction_origin_period_month"
        if "prediction_origin_period_month" in supervision.columns
        else "origin_period_month"
    )
    required = {
        "example_id",
        *IDENTITY_COLUMNS,
        "history_cutoff_period_month",
        origin_column,
        "target_period_month",
        "forecast_horizon_months",
    }
    require_columns(supervision, required, "supervision")
    require_unique(supervision, ("example_id",), "supervision")
    require_unique(supervision, ("zone_id", "target_period_month"), "supervision")

    result = supervision.copy()
    if origin_column != "prediction_origin_period_month":
        result = result.rename(
            columns={origin_column: "prediction_origin_period_month"}
        )
    result["zone_id"] = result["zone_id"].astype("string")
    for column in (
        "history_cutoff_period_month",
        "prediction_origin_period_month",
        "target_period_month",
    ):
        result[column] = normalize_month_series(result[column], f"supervision.{column}")

    target_months = sorted(result["target_period_month"].astype(str).unique())
    if len(target_months) != EXPECTED_TARGET_MONTHS:
        raise AssemblyError(
            f"Expected {EXPECTED_TARGET_MONTHS} target months, observed {len(target_months)}"
        )
    node_ids = nodes["zone_id"].astype(str).tolist()
    parts: list[pd.DataFrame] = []
    for graph_index, month in enumerate(target_months):
        part = result.loc[result["target_period_month"].astype(str).eq(month)].copy()
        if len(part) != EXPECTED_TRACTS:
            raise AssemblyError(
                f"Target month {month} has {len(part)} rows, expected {EXPECTED_TRACTS}"
            )
        part = part.set_index("zone_id")
        part.index = part.index.astype(str)
        part = part.loc[node_ids].reset_index()
        require_exact_order(
            pd.to_numeric(part["benchmark_tract_index"], errors="raise")
            .astype(int)
            .tolist(),
            list(range(EXPECTED_TRACTS)),
            f"supervision[{month}] node order",
        )
        if part["forecast_horizon_months"].nunique() != 1 or int(
            part["forecast_horizon_months"].iloc[0]
        ) != 1:
            raise AssemblyError(f"Target month {month} is not a one-month horizon")
        expected_cutoff = add_months_value(month, -1)
        if set(part["history_cutoff_period_month"].astype(str)) != {expected_cutoff}:
            raise AssemblyError(
                f"Target month {month} has an unexpected history cutoff"
            )
        if set(part["prediction_origin_period_month"].astype(str)) != {month}:
            raise AssemblyError(
                f"Target month {month} has an unexpected prediction origin"
            )
        part["graph_index"] = graph_index
        part["node_index"] = np.arange(EXPECTED_TRACTS, dtype=np.int64)
        parts.append(part)
    ordered = pd.concat(parts, ignore_index=True)
    if len(ordered) != EXPECTED_TARGET_ROWS:
        raise AssemblyError(
            f"Supervision row count is {len(ordered)}, expected {EXPECTED_TARGET_ROWS}"
        )
    return ordered, target_months


def align_example_table(
    frame: pd.DataFrame, supervision: pd.DataFrame, label: str
) -> pd.DataFrame:
    require_columns(frame, ("example_id", "zone_id"), label)
    require_unique(frame, ("example_id",), label)
    expected_ids = supervision["example_id"].astype(str).tolist()
    work = frame.copy()
    work["example_id"] = work["example_id"].astype(str)
    indexed = work.set_index("example_id")
    missing = sorted(set(expected_ids) - set(indexed.index))
    extra = sorted(set(indexed.index) - set(expected_ids))
    if missing or extra:
        raise AssemblyError(
            f"{label} example mismatch. Missing={missing[:20]}, extra={extra[:20]}"
        )
    aligned = indexed.loc[expected_ids].reset_index()
    require_exact_order(
        aligned["zone_id"].astype(str).tolist(),
        supervision["zone_id"].astype(str).tolist(),
        f"{label}.zone_id",
    )
    return aligned


# ---------------------------------------------------------------------------
# Schema loading
# ---------------------------------------------------------------------------


def load_prepared_schemas(paths: Mapping[str, Path]) -> dict[str, Any]:
    longitudinal = read_json(paths["longitudinal_schema"])
    hydrology = read_json(paths["hydrology_schema"])
    overflow = read_json(paths["overflow_schema"])
    era5 = read_json(paths["era5_schema"])
    relation_manifest = read_json(paths["hydrology_relation_manifest"])

    longitudinal_all = list(longitudinal.get("all_value_feature_names", []))
    longitudinal_default = list(longitudinal.get("default_model_feature_names", []))
    hydrology_features = [
        str(entry["name"]) for entry in hydrology.get("features", [])
    ]
    hydrology_default = list(hydrology.get("default_model_features", []))
    era5_features = [str(entry["name"]) for entry in era5.get("features", [])]
    overflow_raw = list(overflow.get("raw_local_measurement_columns", []))
    overflow_transformed = list(overflow.get("transformed_feature_columns", []))
    overflow_default = list(overflow.get("default_model_feature_columns", []))

    observed_counts = {
        "longitudinal_all": len(longitudinal_all),
        "longitudinal_default": len(longitudinal_default),
        "hydrology_all": len(hydrology_features),
        "hydrology_default": len(hydrology_default),
        "era5": len(era5_features),
        "overflow_raw": len(overflow_raw),
        "overflow_transformed": len(overflow_transformed),
        "overflow_default": len(overflow_default),
    }
    expected_counts = {
        "longitudinal_all": EXPECTED_LONGITUDINAL_ALL_FEATURES,
        "longitudinal_default": EXPECTED_LONGITUDINAL_DEFAULT_FEATURES,
        "hydrology_all": EXPECTED_HYDROLOGY_ALL_FEATURES,
        "hydrology_default": EXPECTED_HYDROLOGY_DEFAULT_FEATURES,
        "era5": EXPECTED_ERA5_FEATURES,
        "overflow_raw": EXPECTED_OVERFLOW_RAW_FEATURES,
        "overflow_transformed": EXPECTED_OVERFLOW_TRANSFORMED_FEATURES,
        "overflow_default": EXPECTED_OVERFLOW_DEFAULT_FEATURES,
    }
    if observed_counts != expected_counts:
        raise AssemblyError(
            f"Prepared feature schema counts changed: observed {observed_counts}, "
            f"expected {expected_counts}"
        )
    if not set(longitudinal_default).issubset(longitudinal_all):
        raise AssemblyError("Longitudinal default features are not a subset of all features")
    if not set(hydrology_default).issubset(hydrology_features):
        raise AssemblyError("Hydrology default features are not a subset of all features")
    if not set(overflow_default).issubset(overflow_transformed):
        raise AssemblyError("Overflow defaults are not a subset of transformed features")

    return {
        "longitudinal": longitudinal,
        "longitudinal_all": longitudinal_all,
        "longitudinal_default": longitudinal_default,
        "longitudinal_metadata": list(
            longitudinal.get("family_metadata_columns", [])
        ),
        "hydrology": hydrology,
        "hydrology_all": hydrology_features,
        "hydrology_default": hydrology_default,
        "overflow": overflow,
        "overflow_raw": overflow_raw,
        "overflow_transformed": overflow_transformed,
        "overflow_default": overflow_default,
        "overflow_qc": list(overflow.get("quality_control_columns", [])),
        "overflow_availability": str(overflow.get("availability_column")),
        "era5": era5,
        "era5_features": era5_features,
        "hydrology_relation_manifest": relation_manifest,
    }


# ---------------------------------------------------------------------------
# Current-state assembly
# ---------------------------------------------------------------------------


def build_current_state(
    *,
    tables: Mapping[str, pd.DataFrame],
    axes: Mapping[str, Sequence[str]],
    nodes: pd.DataFrame,
    supervision: pd.DataFrame,
    longitudinal_state: pd.DataFrame,
    longitudinal_mask: pd.DataFrame,
    hydrology_features: pd.DataFrame,
    hydrology_mask: pd.DataFrame,
    schemas: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    static = align_tract_table(tables["static"], nodes, "base static")
    static_mask = align_tract_table(tables["static_mask"], nodes, "base static mask")
    snapshot = align_example_table(tables["snapshot"], supervision, "base snapshot")
    snapshot_mask = align_example_table(
        tables["snapshot_mask"], supervision, "base snapshot mask"
    )
    longitudinal_state = align_example_table(
        longitudinal_state, supervision, "longitudinal state"
    )
    longitudinal_mask = align_example_table(
        longitudinal_mask, supervision, "longitudinal mask"
    )
    hydrology_features = align_tract_table(
        hydrology_features, nodes, "hydrology features"
    )
    hydrology_mask = align_tract_table(hydrology_mask, nodes, "hydrology mask")

    static_features = list(axes["static"])
    snapshot_features = list(axes["snapshot"])
    longitudinal_features = list(schemas["longitudinal_all"])
    hydrology_feature_names = list(schemas["hydrology_all"])

    validate_value_mask(static, static_mask, static_features, "base static")
    validate_value_mask(snapshot, snapshot_mask, snapshot_features, "base snapshot")
    validate_value_mask(
        longitudinal_state,
        longitudinal_mask,
        longitudinal_features,
        "longitudinal",
    )
    validate_value_mask(
        hydrology_features,
        hydrology_mask,
        hydrology_feature_names,
        "hydrology",
    )

    identity_columns = [
        column
        for column in supervision.columns
        if column not in {"target_period_obj", "origin_period_obj", "cutoff_period_obj"}
    ]
    identity = supervision[identity_columns].reset_index(drop=True).copy()

    static_by_example = identity[["zone_id"]].merge(
        static[["zone_id", *static_features]],
        on="zone_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    static_mask_by_example = identity[["zone_id"]].merge(
        static_mask[["zone_id", *static_features]],
        on="zone_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    hydrology_by_example = identity[["zone_id"]].merge(
        hydrology_features[["zone_id", *hydrology_feature_names]],
        on="zone_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    hydrology_mask_by_example = identity[["zone_id"]].merge(
        hydrology_mask[["zone_id", *hydrology_feature_names]],
        on="zone_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    static_output = rename_feature_frame(
        static_by_example, static_features, "base_static__"
    )
    snapshot_output = rename_feature_frame(
        snapshot, snapshot_features, "base_snapshot__"
    )
    longitudinal_output = longitudinal_state[longitudinal_features].copy()
    hydrology_output = rename_feature_frame(
        hydrology_by_example, hydrology_feature_names, "hydrology__"
    )

    static_mask_output = bool_mask_frame(
        static_mask_by_example, static_features, "base_static__"
    )
    snapshot_mask_output = bool_mask_frame(
        snapshot_mask, snapshot_features, "base_snapshot__"
    )
    longitudinal_mask_output = bool_mask_frame(
        longitudinal_mask, longitudinal_features, ""
    )
    hydrology_mask_output = bool_mask_frame(
        hydrology_mask_by_example, hydrology_feature_names, "hydrology__"
    )

    values = pd.concat(
        [
            identity,
            static_output.reset_index(drop=True),
            snapshot_output.reset_index(drop=True),
            longitudinal_output.reset_index(drop=True),
            hydrology_output.reset_index(drop=True),
        ],
        axis=1,
    )
    mask = pd.concat(
        [
            identity,
            static_mask_output.reset_index(drop=True),
            snapshot_mask_output.reset_index(drop=True),
            longitudinal_mask_output.reset_index(drop=True),
            hydrology_mask_output.reset_index(drop=True),
        ],
        axis=1,
    )

    current_feature_groups = {
        "base_static": prefixed_columns(static_features, "base_static__"),
        "base_snapshot": prefixed_columns(snapshot_features, "base_snapshot__"),
        "longitudinal_all": longitudinal_features,
        "longitudinal_default": list(schemas["longitudinal_default"]),
        "hydrology_all": prefixed_columns(hydrology_feature_names, "hydrology__"),
        "hydrology_default": prefixed_columns(
            list(schemas["hydrology_default"]), "hydrology__"
        ),
    }
    current_all = (
        current_feature_groups["base_static"]
        + current_feature_groups["base_snapshot"]
        + current_feature_groups["longitudinal_all"]
        + current_feature_groups["hydrology_all"]
    )
    current_default = (
        current_feature_groups["base_static"]
        + current_feature_groups["base_snapshot"]
        + current_feature_groups["longitudinal_default"]
        + current_feature_groups["hydrology_default"]
    )
    if len(current_all) != EXPECTED_CURRENT_ALL_FEATURES:
        raise AssemblyError(
            f"Current all-candidate width is {len(current_all)}, expected "
            f"{EXPECTED_CURRENT_ALL_FEATURES}"
        )
    if len(current_default) != EXPECTED_CURRENT_DEFAULT_FEATURES:
        raise AssemblyError(
            f"Current default width is {len(current_default)}, expected "
            f"{EXPECTED_CURRENT_DEFAULT_FEATURES}"
        )
    if len(set(current_all)) != len(current_all):
        raise AssemblyError("Current feature names are not unique")
    require_columns(values, current_all, "assembled current values")
    require_columns(mask, current_all, "assembled current mask")
    validate_value_mask(values, mask, current_all, "assembled current")
    if TARGET_NAME in values.columns:
        raise AssemblyError("Target leaked into assembled current-state table")

    metadata_columns = [
        column
        for column in schemas["longitudinal_metadata"]
        if column in longitudinal_state.columns
    ]
    metadata = identity.copy()
    if "snapshot_available" in snapshot.columns:
        metadata["base_snapshot_row_available"] = (
            snapshot["snapshot_available"].fillna(False).astype(bool).to_numpy()
        )
    else:
        metadata["base_snapshot_row_available"] = snapshot_mask_output.any(axis=1)
    metadata["longitudinal_any_feature_available"] = longitudinal_mask_output.any(
        axis=1
    )
    metadata["hydrology_row_available"] = hydrology_mask_output.any(axis=1)
    if metadata_columns:
        metadata = pd.concat(
            [
                metadata.reset_index(drop=True),
                longitudinal_state[metadata_columns].reset_index(drop=True),
            ],
            axis=1,
        )

    if len(values) != EXPECTED_TARGET_ROWS or len(mask) != EXPECTED_TARGET_ROWS:
        raise AssemblyError("Current-state output row count is incorrect")
    require_unique(values, ("example_id",), "assembled current values")
    require_unique(mask, ("example_id",), "assembled current mask")
    return values, mask, metadata, current_feature_groups


# ---------------------------------------------------------------------------
# History-context assembly
# ---------------------------------------------------------------------------


def build_context_grid(
    nodes: pd.DataFrame, overflow_source_months: Sequence[str]
) -> tuple[pd.DataFrame, list[str]]:
    source_months = sorted(
        {str(pd.Period(str(value), freq="M")) for value in overflow_source_months}
    )
    context_months = [add_months_value(month, 1) for month in source_months]
    if len(context_months) != EXPECTED_HISTORY_CONTEXT_MONTHS:
        raise AssemblyError(
            f"Overflow-derived context calendar has {len(context_months)} months, "
            f"expected {EXPECTED_HISTORY_CONTEXT_MONTHS}"
        )
    if context_months[0] != "2016-02" or context_months[-1] != "2026-05":
        raise AssemblyError(
            f"Unexpected history context calendar: {context_months[0]} through "
            f"{context_months[-1]}"
        )
    grid = pd.MultiIndex.from_product(
        [context_months, list(range(EXPECTED_TRACTS))],
        names=["context_period_month", "benchmark_tract_index"],
    ).to_frame(index=False)
    node_identity = nodes[list(IDENTITY_COLUMNS)].copy()
    grid = grid.merge(
        node_identity,
        on="benchmark_tract_index",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    grid["context_period_month"] = grid["context_period_month"].astype("string")
    grid["context_period_ordinal"] = grid["context_period_month"].map(
        lambda value: int(pd.Period(str(value), freq="M").ordinal)
    )
    grid = grid[
        [
            *IDENTITY_COLUMNS,
            "context_period_month",
            "context_period_ordinal",
        ]
    ]
    if len(grid) != EXPECTED_HISTORY_CONTEXT_ROWS:
        raise AssemblyError(
            f"History context grid has {len(grid)} rows, expected "
            f"{EXPECTED_HISTORY_CONTEXT_ROWS}"
        )
    require_unique(
        grid,
        ("zone_id", "context_period_month"),
        "history context grid",
    )
    return grid, context_months


def prepare_base_311_history(
    history: pd.DataFrame,
    history_mask: pd.DataFrame,
    history_features: Sequence[str],
    nodes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    required = (
        "zone_id",
        "benchmark_tract_index",
        "period_month",
        "available_from_period_month",
        *history_features,
    )
    require_columns(history, required, "base 311 history")
    require_columns(
        history_mask,
        ("zone_id", "period_month", *history_features),
        "base 311 history mask",
    )
    require_unique(history, ("zone_id", "period_month"), "base 311 history")
    require_unique(
        history_mask,
        ("zone_id", "period_month"),
        "base 311 history mask",
    )

    work = history.copy()
    work["zone_id"] = work["zone_id"].astype("string")
    work["period_month"] = normalize_month_series(
        work["period_month"], "base 311 period_month"
    )
    work["available_from_period_month"] = normalize_month_series(
        work["available_from_period_month"],
        "base 311 available_from_period_month",
    )
    work["context_period_month"] = work["available_from_period_month"]
    source_ord = work["period_month"].map(
        lambda value: pd.Period(str(value), freq="M").ordinal
    )
    context_ord = work["context_period_month"].map(
        lambda value: pd.Period(str(value), freq="M").ordinal
    )
    if bool((source_ord >= context_ord).any()):
        examples = work.loc[source_ord >= context_ord, ["period_month", "context_period_month"]].head(10)
        raise AssemblyError(
            "Base 311 history is not strictly prior to its availability context. "
            f"Examples: {examples.to_dict('records')}"
        )

    mask_work = history_mask.copy()
    mask_work["zone_id"] = mask_work["zone_id"].astype("string")
    mask_work["period_month"] = normalize_month_series(
        mask_work["period_month"], "base 311 mask period_month"
    )
    merged = work.merge(
        mask_work[["zone_id", "period_month", *history_features]],
        on=["zone_id", "period_month"],
        how="left",
        validate="one_to_one",
        suffixes=("", "__mask"),
    )
    value_columns = list(history_features)
    output_feature_names = prefixed_columns(value_columns, "history311__")
    values = merged[
        [
            "zone_id",
            "benchmark_tract_index",
            "context_period_month",
            "period_month",
            "available_from_period_month",
            *value_columns,
        ]
    ].copy()
    values = values.rename(
        columns={
            "period_month": "base_311_source_period_month",
            "available_from_period_month": "base_311_available_from_period_month",
            **{
                column: f"history311__{column}"
                for column in value_columns
            },
        }
    )
    mask_output = merged[
        [
            "zone_id",
            "context_period_month",
            *[f"{column}__mask" for column in value_columns],
        ]
    ].copy()
    mask_output = mask_output.rename(
        columns={
            f"{column}__mask": f"history311__{column}"
            for column in value_columns
        }
    )
    for column in output_feature_names:
        mask_output[column] = mask_output[column].astype("boolean").fillna(False).astype(bool)
    values["base_311_row_available"] = True
    return values, mask_output, output_feature_names


def prepare_era5_history(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    require_columns(
        frame,
        (
            "zone_id",
            "benchmark_tract_index",
            "period_month",
            "source_month",
            *feature_names,
        ),
        "ERA5 tract-month",
    )
    require_unique(frame, ("zone_id", "period_month"), "ERA5 tract-month")
    work = frame.copy()
    work["zone_id"] = work["zone_id"].astype("string")
    work["context_period_month"] = normalize_month_series(
        work["period_month"], "ERA5 period_month"
    )
    work["era5_source_period_month"] = normalize_month_series(
        work["source_month"], "ERA5 source_month"
    )
    source_ord = work["era5_source_period_month"].map(
        lambda value: pd.Period(str(value), freq="M").ordinal
    )
    context_ord = work["context_period_month"].map(
        lambda value: pd.Period(str(value), freq="M").ordinal
    )
    if bool((source_ord >= context_ord).any()):
        raise AssemblyError("ERA5 source months are not strictly prior to context months")
    finite = finite_numeric_frame(work, feature_names)
    if not finite.all():
        row, column = np.argwhere(~finite)[0]
        raise AssemblyError(
            f"ERA5 contains a non-finite value at row {row}, "
            f"feature {feature_names[int(column)]!r}"
        )
    values = work[
        [
            "zone_id",
            "benchmark_tract_index",
            "context_period_month",
            "era5_source_period_month",
            *feature_names,
        ]
    ].copy()
    values["era5_row_available"] = True
    mask = values[["zone_id", "context_period_month"]].copy()
    for column in feature_names:
        mask[column] = True
    return values, mask, list(feature_names)


def prepare_overflow_history(
    frame: pd.DataFrame,
    schemas: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], pd.DataFrame]:
    raw_features = list(schemas["overflow_raw"])
    transformed_features = list(schemas["overflow_transformed"])
    all_features = raw_features + transformed_features
    qc_columns = list(schemas["overflow_qc"])
    availability = schemas["overflow_availability"]
    require_columns(
        frame,
        (
            "zone_id",
            "benchmark_tract_index",
            "period_month",
            *all_features,
            *qc_columns,
            availability,
        ),
        "overflow extended history",
    )
    require_unique(
        frame,
        ("zone_id", "period_month"),
        "overflow extended history",
    )
    work = frame.copy()
    work["zone_id"] = work["zone_id"].astype("string")
    work["overflow_source_period_month"] = normalize_month_series(
        work["period_month"], "overflow period_month"
    )
    work["context_period_month"] = add_months_series(
        work["overflow_source_period_month"], 1
    )
    work["overflow_row_available"] = work[availability].fillna(False).astype(bool)
    output_features = list(all_features)
    finite = finite_numeric_frame(work, all_features)
    availability_array = work["overflow_row_available"].to_numpy(dtype=bool)
    if (finite[~availability_array]).any():
        raise AssemblyError(
            "Unavailable overflow rows contain finite model-feature values"
        )
    if not finite[availability_array].all():
        row_relative, column = np.argwhere(~finite[availability_array])[0]
        row = np.flatnonzero(availability_array)[int(row_relative)]
        raise AssemblyError(
            f"Available overflow row {row} contains a non-finite value for "
            f"{all_features[int(column)]!r}"
        )
    values = work[
        [
            "zone_id",
            "benchmark_tract_index",
            "context_period_month",
            "overflow_source_period_month",
            "overflow_row_available",
            *all_features,
        ]
    ].copy()
    mask = values[["zone_id", "context_period_month"]].copy()
    for index, column in enumerate(all_features):
        mask[column] = availability_array & finite[:, index]
    metadata = work[
        [
            "zone_id",
            "context_period_month",
            "overflow_source_period_month",
            "overflow_row_available",
            *qc_columns,
        ]
    ].copy()
    metadata = metadata.rename(
        columns={column: f"overflow_qc__{column}" for column in qc_columns}
    )
    return values, mask, output_features, metadata


def build_history_context(
    *,
    base_history: pd.DataFrame,
    base_history_mask: pd.DataFrame,
    base_history_features: Sequence[str],
    era5: pd.DataFrame,
    overflow: pd.DataFrame,
    nodes: pd.DataFrame,
    schemas: Mapping[str, Any],
    target_months: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    overflow_source_months = normalize_month_series(
        overflow["period_month"], "overflow source calendar"
    ).unique()
    grid, context_months = build_context_grid(nodes, overflow_source_months)

    base_values, base_mask, base_output_features = prepare_base_311_history(
        base_history,
        base_history_mask,
        base_history_features,
        nodes,
    )
    era5_values, era5_mask, era5_output_features = prepare_era5_history(
        era5, schemas["era5_features"]
    )
    overflow_values, overflow_mask, overflow_output_features, overflow_metadata = (
        prepare_overflow_history(overflow, schemas)
    )

    value_output = grid.copy()
    metadata_output = grid.copy()
    mask_output = grid.copy()

    base_merge_columns = [
        "zone_id",
        "context_period_month",
        "base_311_source_period_month",
        "base_311_available_from_period_month",
        "base_311_row_available",
        *base_output_features,
    ]
    value_output = value_output.merge(
        base_values[base_merge_columns],
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    metadata_output = metadata_output.merge(
        base_values[
            [
                "zone_id",
                "context_period_month",
                "base_311_source_period_month",
                "base_311_available_from_period_month",
                "base_311_row_available",
            ]
        ],
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    mask_output = mask_output.merge(
        base_mask,
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    era5_merge_columns = [
        "zone_id",
        "context_period_month",
        "era5_source_period_month",
        "era5_row_available",
        *era5_output_features,
    ]
    value_output = value_output.merge(
        era5_values[era5_merge_columns],
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    metadata_output = metadata_output.merge(
        era5_values[
            [
                "zone_id",
                "context_period_month",
                "era5_source_period_month",
                "era5_row_available",
            ]
        ],
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    mask_output = mask_output.merge(
        era5_mask,
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    overflow_merge_columns = [
        "zone_id",
        "context_period_month",
        "overflow_source_period_month",
        "overflow_row_available",
        *overflow_output_features,
    ]
    value_output = value_output.merge(
        overflow_values[overflow_merge_columns],
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    metadata_output = metadata_output.merge(
        overflow_metadata,
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    mask_output = mask_output.merge(
        overflow_mask,
        on=["zone_id", "context_period_month"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    history_all_features = (
        base_output_features + era5_output_features + overflow_output_features
    )
    for column in history_all_features:
        mask_output[column] = mask_output[column].astype("boolean").fillna(False).astype(bool)
    for column in (
        "base_311_row_available",
        "era5_row_available",
        "overflow_row_available",
    ):
        if column in value_output.columns:
            value_output[column] = value_output[column].astype("boolean").fillna(False).astype(bool)
        if column in metadata_output.columns:
            metadata_output[column] = metadata_output[column].astype("boolean").fillna(False).astype(bool)

    value_metadata_columns = {
        "base_311_source_period_month",
        "base_311_available_from_period_month",
        "base_311_row_available",
        "era5_source_period_month",
        "era5_row_available",
        "overflow_source_period_month",
        "overflow_row_available",
    }
    value_output = value_output.drop(
        columns=[column for column in value_metadata_columns if column in value_output.columns]
    )

    if len(history_all_features) != EXPECTED_HISTORY_ALL_FEATURES:
        raise AssemblyError(
            f"History all-candidate width is {len(history_all_features)}, expected "
            f"{EXPECTED_HISTORY_ALL_FEATURES}"
        )
    history_default_features = (
        base_output_features
        + era5_output_features
        + list(schemas["overflow_default"])
    )
    if len(history_default_features) != EXPECTED_HISTORY_DEFAULT_FEATURES:
        raise AssemblyError(
            f"History default width is {len(history_default_features)}, expected "
            f"{EXPECTED_HISTORY_DEFAULT_FEATURES}"
        )
    if len(set(history_all_features)) != len(history_all_features):
        raise AssemblyError("History feature names are not unique")
    require_columns(value_output, history_all_features, "assembled history values")
    require_columns(mask_output, history_all_features, "assembled history mask")
    validate_value_mask(
        value_output, mask_output, history_all_features, "assembled history"
    )
    if TARGET_NAME in value_output.columns:
        raise AssemblyError("Target leaked into assembled history table")

    for target_month in target_months:
        if target_month not in context_months:
            raise AssemblyError(
                f"Target month {target_month} is absent from the history context calendar"
            )

    # Every available family row must be based on a strictly earlier source month.
    family_pairs = (
        ("base_311_row_available", "base_311_source_period_month"),
        ("era5_row_available", "era5_source_period_month"),
        ("overflow_row_available", "overflow_source_period_month"),
    )
    for availability_column, source_column in family_pairs:
        available = metadata_output[availability_column].fillna(False).astype(bool)
        if not available.any():
            raise AssemblyError(f"No available rows were found for {availability_column}")
        source_ord = metadata_output.loc[available, source_column].map(
            lambda value: pd.Period(str(value), freq="M").ordinal
        )
        context_ord = metadata_output.loc[available, "context_period_month"].map(
            lambda value: pd.Period(str(value), freq="M").ordinal
        )
        if bool((source_ord >= context_ord).any()):
            raise AssemblyError(
                f"{source_column} is not strictly earlier than context period"
            )

    history_feature_groups = {
        "base_311": base_output_features,
        "era5": era5_output_features,
        "overflow_all": overflow_output_features,
        "overflow_raw": list(schemas["overflow_raw"]),
        "overflow_transformed": list(schemas["overflow_transformed"]),
        "overflow_default": list(schemas["overflow_default"]),
    }
    return value_output, mask_output, metadata_output, history_feature_groups


# ---------------------------------------------------------------------------
# Relation normalization
# ---------------------------------------------------------------------------


def choose_column(frame: pd.DataFrame, candidates: Sequence[str], label: str) -> str:
    matches = [column for column in candidates if column in frame.columns]
    if len(matches) != 1:
        raise AssemblyError(
            f"{label} expected exactly one of {tuple(candidates)}, observed {matches}"
        )
    return matches[0]


def normalize_relation(
    frame: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    relation_name: str,
    stable_relation_id: int,
    relation_index: int,
    semantic_weight_candidates: Sequence[str],
) -> pd.DataFrame:
    source_column = choose_column(
        frame,
        ("source_node_index", "source_benchmark_tract_index"),
        f"{relation_name} source index",
    )
    target_column = choose_column(
        frame,
        ("target_node_index", "target_benchmark_tract_index"),
        f"{relation_name} target index",
    )
    work = frame.copy()
    work["source_node_index"] = pd.to_numeric(
        work[source_column], errors="raise"
    ).astype("int64")
    work["target_node_index"] = pd.to_numeric(
        work[target_column], errors="raise"
    ).astype("int64")
    if bool(
        (
            (work["source_node_index"] < 0)
            | (work["source_node_index"] >= EXPECTED_TRACTS)
            | (work["target_node_index"] < 0)
            | (work["target_node_index"] >= EXPECTED_TRACTS)
        ).any()
    ):
        raise AssemblyError(f"{relation_name} contains an endpoint outside 0..483")
    if bool((work["source_node_index"] == work["target_node_index"]).any()):
        raise AssemblyError(f"{relation_name} contains self-edges")
    require_unique(
        work,
        ("source_node_index", "target_node_index"),
        relation_name,
    )

    zone_ids = nodes["zone_id"].astype(str).to_numpy()
    work["source_zone_id"] = zone_ids[work["source_node_index"].to_numpy()]
    work["target_zone_id"] = zone_ids[work["target_node_index"].to_numpy()]
    work["relation_name"] = relation_name
    work["stable_relation_id"] = int(stable_relation_id)
    work["relation_index"] = int(relation_index)

    weight_column = next(
        (column for column in semantic_weight_candidates if column in work.columns),
        None,
    )
    if weight_column is None:
        work["semantic_edge_weight"] = 1.0
        weight_column = "unit_weight"
    else:
        work["semantic_edge_weight"] = pd.to_numeric(
            work[weight_column], errors="coerce"
        )
    if not np.isfinite(
        work["semantic_edge_weight"].to_numpy(dtype=np.float64, na_value=np.nan)
    ).all():
        raise AssemblyError(f"{relation_name} semantic edge weights are non-finite")

    standard_columns = [
        "source_node_index",
        "target_node_index",
        "source_zone_id",
        "target_zone_id",
        "relation_name",
        "stable_relation_id",
        "relation_index",
        "semantic_edge_weight",
    ]
    excluded_original = {
        source_column,
        target_column,
        "source_node_index",
        "target_node_index",
        "source_zone_id",
        "target_zone_id",
        "relation_name",
        "relation_type",
        "stable_relation_id",
        "relation_index",
        "semantic_edge_weight",
    }
    extras = [column for column in frame.columns if column not in excluded_original]
    result = work[[*standard_columns, *extras]].copy()
    result = result.sort_values(
        ["target_node_index", "source_node_index"], kind="stable"
    ).reset_index(drop=True)
    return result


def relation_statistics(frame: pd.DataFrame) -> dict[str, Any]:
    source = frame["source_node_index"].to_numpy(dtype=np.int64)
    target = frame["target_node_index"].to_numpy(dtype=np.int64)
    in_degree = np.bincount(target, minlength=EXPECTED_TRACTS)
    out_degree = np.bincount(source, minlength=EXPECTED_TRACTS)
    pair_set = set(zip(source.tolist(), target.tolist()))
    reciprocal = sum((target_value, source_value) in pair_set for source_value, target_value in pair_set)
    return {
        "edge_count": int(len(frame)),
        "source_node_count": int(np.unique(source).size),
        "target_node_count": int(np.unique(target).size),
        "self_loop_count": int(np.sum(source == target)),
        "in_degree_min": int(in_degree.min()),
        "in_degree_max": int(in_degree.max()),
        "out_degree_min": int(out_degree.min()),
        "out_degree_max": int(out_degree.max()),
        "reciprocal_directed_edge_count": int(reciprocal),
        "reciprocal_directed_edge_fraction": float(reciprocal / len(frame)),
    }


def build_relations(
    *,
    spatial: pd.DataFrame,
    d8: pd.DataFrame,
    shared_cuvette: pd.DataFrame,
    nodes: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    spatial_out = normalize_relation(
        spatial,
        nodes,
        relation_name="spatial_adjacency",
        stable_relation_id=200,
        relation_index=0,
        semantic_weight_candidates=("semantic_edge_weight", "shared_boundary_m"),
    )
    d8_out = normalize_relation(
        d8,
        nodes,
        relation_name="d8_surface_flow",
        stable_relation_id=210,
        relation_index=1,
        semantic_weight_candidates=(
            "share_of_source_frozen_outgoing_crossings",
            "fraction_of_source_routed_cells",
            "crossing_cell_count",
        ),
    )
    cuvette_out = normalize_relation(
        shared_cuvette,
        nodes,
        relation_name="shared_cuvette",
        stable_relation_id=220,
        relation_index=2,
        semantic_weight_candidates=(
            "shared_geometric_mean_fraction_sum",
            "shared_min_fraction_sum",
            "shared_physical_cuvette_count",
        ),
    )
    relation_tables = {
        "spatial_adjacency": spatial_out,
        "d8_surface_flow": d8_out,
        "shared_cuvette": cuvette_out,
    }
    stats = {name: relation_statistics(frame) for name, frame in relation_tables.items()}
    if stats["d8_surface_flow"]["edge_count"] != 2138:
        raise AssemblyError("D8 edge count changed from the sealed hydrology release")
    if stats["shared_cuvette"]["edge_count"] != 2540:
        raise AssemblyError(
            "Shared-cuvette edge count changed from the sealed hydrology release"
        )
    if stats["shared_cuvette"]["reciprocal_directed_edge_fraction"] != 1.0:
        raise AssemblyError("Shared-cuvette relation is not fully symmetric")
    return relation_tables, stats


# ---------------------------------------------------------------------------
# Feature manifests and views
# ---------------------------------------------------------------------------


def feature_stats(
    values: pd.DataFrame, mask: pd.DataFrame, feature_name: str
) -> dict[str, Any]:
    numeric = pd.to_numeric(values[feature_name], errors="coerce")
    observed = mask[feature_name].fillna(False).astype(bool)
    valid = observed & numeric.notna() & np.isfinite(
        numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    )
    finite_values = numeric.loc[valid]
    return {
        "row_count": int(len(values)),
        "observed_count": int(valid.sum()),
        "missing_count": int((~valid).sum()),
        "missing_fraction": float((~valid).mean()),
        "unique_observed_count": int(finite_values.nunique()),
        "minimum": float(finite_values.min()) if len(finite_values) else None,
        "maximum": float(finite_values.max()) if len(finite_values) else None,
        "mean": float(finite_values.mean()) if len(finite_values) else None,
        "constant_when_observed": bool(finite_values.nunique() <= 1),
    }


def base_dictionary_lookup(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if "source_column" not in frame.columns:
        return {}
    result: dict[str, dict[str, Any]] = {}
    for row in frame.to_dict("records"):
        source_column = row.get("source_column")
        if source_column is not None:
            result[str(source_column)] = row
    return result


def build_feature_manifest(
    *,
    current_values: pd.DataFrame,
    current_mask: pd.DataFrame,
    history_values: pd.DataFrame,
    history_mask: pd.DataFrame,
    current_groups: Mapping[str, list[str]],
    history_groups: Mapping[str, list[str]],
    axes: Mapping[str, Sequence[str]],
    schemas: Mapping[str, Any],
    feature_dictionary: pd.DataFrame,
) -> pd.DataFrame:
    base_lookup = base_dictionary_lookup(feature_dictionary)
    rows: list[dict[str, Any]] = []

    current_default = set(
        current_groups["base_static"]
        + current_groups["base_snapshot"]
        + current_groups["longitudinal_default"]
        + current_groups["hydrology_default"]
    )
    history_default = set(
        history_groups["base_311"]
        + history_groups["era5"]
        + history_groups["overflow_default"]
    )

    hydrology_meta = {
        str(entry["name"]): entry for entry in schemas["hydrology"].get("features", [])
    }
    era5_meta = {
        str(entry["name"]): entry for entry in schemas["era5"].get("features", [])
    }
    overflow_entries = schemas["overflow"].get("feature_entries", [])
    overflow_meta: dict[str, dict[str, Any]] = {}
    for entry in overflow_entries:
        if isinstance(entry, Mapping):
            if entry.get("source_column"):
                overflow_meta[str(entry["source_column"])] = dict(entry)
            if entry.get("transformed_column"):
                overflow_meta[str(entry["transformed_column"])] = dict(entry)

    def add_row(
        *,
        output_name: str,
        axis: str,
        family: str,
        source_column: str,
        default_enabled: bool,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        table_values = current_values if axis == "current" else history_values
        table_mask = current_mask if axis == "current" else history_mask
        statistics = feature_stats(table_values, table_mask, output_name)
        metadata = metadata or {}
        rows.append(
            {
                "output_feature_name": output_name,
                "axis": axis,
                "source_family": family,
                "source_column": source_column,
                "default_model_input": bool(default_enabled),
                "description": metadata.get("description")
                or metadata.get("definition")
                or metadata.get("canonical_name")
                or metadata.get("feature_description"),
                "unit": metadata.get("unit") or metadata.get("source_unit"),
                "transformation": metadata.get("transformation") or "none",
                **statistics,
            }
        )

    for source_column, output_name in zip(
        axes["static"], current_groups["base_static"], strict=True
    ):
        add_row(
            output_name=output_name,
            axis="current",
            family="base_static",
            source_column=str(source_column),
            default_enabled=output_name in current_default,
            metadata=base_lookup.get(str(source_column)),
        )
    for source_column, output_name in zip(
        axes["snapshot"], current_groups["base_snapshot"], strict=True
    ):
        add_row(
            output_name=output_name,
            axis="current",
            family="base_snapshot",
            source_column=str(source_column),
            default_enabled=output_name in current_default,
            metadata=base_lookup.get(str(source_column)),
        )
    for output_name in current_groups["longitudinal_all"]:
        add_row(
            output_name=output_name,
            axis="current",
            family="longitudinal",
            source_column=output_name,
            default_enabled=output_name in current_default,
            metadata={
                "description": "Causally selected longitudinal level or trend feature",
                "transformation": output_name.rsplit("__", 1)[-1],
            },
        )
    for source_column, output_name in zip(
        schemas["hydrology_all"], current_groups["hydrology_all"], strict=True
    ):
        add_row(
            output_name=output_name,
            axis="current",
            family="hydrology",
            source_column=str(source_column),
            default_enabled=output_name in current_default,
            metadata=hydrology_meta.get(str(source_column)),
        )

    for source_column, output_name in zip(
        axes["history"], history_groups["base_311"], strict=True
    ):
        add_row(
            output_name=output_name,
            axis="history",
            family="base_311",
            source_column=str(source_column),
            default_enabled=output_name in history_default,
            metadata=base_lookup.get(str(source_column)),
        )
    for output_name in history_groups["era5"]:
        add_row(
            output_name=output_name,
            axis="history",
            family="era5",
            source_column=output_name,
            default_enabled=output_name in history_default,
            metadata=era5_meta.get(output_name),
        )
    for output_name in history_groups["overflow_all"]:
        add_row(
            output_name=output_name,
            axis="history",
            family="overflow",
            source_column=output_name,
            default_enabled=output_name in history_default,
            metadata=overflow_meta.get(output_name),
        )

    manifest = pd.DataFrame(rows)
    if len(manifest) != EXPECTED_CURRENT_ALL_FEATURES + EXPECTED_HISTORY_ALL_FEATURES:
        raise AssemblyError(
            f"Feature manifest has {len(manifest)} rows, expected "
            f"{EXPECTED_CURRENT_ALL_FEATURES + EXPECTED_HISTORY_ALL_FEATURES}"
        )
    require_unique(manifest, ("output_feature_name",), "feature manifest")
    if int(manifest["default_model_input"].sum()) != (
        EXPECTED_CURRENT_DEFAULT_FEATURES + EXPECTED_HISTORY_DEFAULT_FEATURES
    ):
        raise AssemblyError("Feature manifest default count is incorrect")
    return manifest


def build_view_manifest(
    current_groups: Mapping[str, list[str]],
    history_groups: Mapping[str, list[str]],
) -> dict[str, Any]:
    base_current = current_groups["base_static"] + current_groups["base_snapshot"]
    full_current = (
        base_current
        + current_groups["longitudinal_default"]
        + current_groups["hydrology_default"]
    )
    all_current = (
        base_current
        + current_groups["longitudinal_all"]
        + current_groups["hydrology_all"]
    )
    base_history = history_groups["base_311"]
    era5_history = base_history + history_groups["era5"]
    overflow_history = base_history + history_groups["overflow_default"]
    full_history = (
        base_history + history_groups["era5"] + history_groups["overflow_default"]
    )
    all_history = (
        base_history + history_groups["era5"] + history_groups["overflow_all"]
    )

    current_views = {
        "g21_baseline_current": base_current,
        "g22_current_without_hydrology": base_current
        + current_groups["longitudinal_default"],
        "g22_current_without_longitudinal": base_current
        + current_groups["hydrology_default"],
        "g22_current_full": full_current,
        "g22_current_all_candidates": all_current,
    }
    history_views = {
        "baseline_311": base_history,
        "baseline_311_plus_era5": era5_history,
        "baseline_311_plus_overflow": overflow_history,
        "full_311_era5_overflow": full_history,
        "all_history_candidates": all_history,
    }
    relation_views = {
        "spatial_only": ["spatial_adjacency"],
        "spatial_plus_d8": ["spatial_adjacency", "d8_surface_flow"],
        "spatial_plus_shared_cuvette": [
            "spatial_adjacency",
            "shared_cuvette",
        ],
        "full_multi_relation": [
            "spatial_adjacency",
            "d8_surface_flow",
            "shared_cuvette",
        ],
    }
    experiments = {
        "g21_information_profile": {
            "current_view": "g21_baseline_current",
            "history_view": "baseline_311",
            "relation_view": "spatial_only",
            "note": (
                "Baseline-compatible information profile. The frozen G2.1 package "
                "remains the authoritative hash-identical reproduction baseline."
            ),
        },
        "g22_full": {
            "current_view": "g22_current_full",
            "history_view": "full_311_era5_overflow",
            "relation_view": "full_multi_relation",
        },
        "g22_without_era5": {
            "current_view": "g22_current_full",
            "history_view": "baseline_311_plus_overflow",
            "relation_view": "full_multi_relation",
        },
        "g22_without_overflow": {
            "current_view": "g22_current_full",
            "history_view": "baseline_311_plus_era5",
            "relation_view": "full_multi_relation",
        },
        "g22_without_longitudinal": {
            "current_view": "g22_current_without_longitudinal",
            "history_view": "full_311_era5_overflow",
            "relation_view": "full_multi_relation",
        },
        "g22_without_hydrology_features": {
            "current_view": "g22_current_without_hydrology",
            "history_view": "full_311_era5_overflow",
            "relation_view": "full_multi_relation",
        },
        "g22_without_d8_relation": {
            "current_view": "g22_current_full",
            "history_view": "full_311_era5_overflow",
            "relation_view": "spatial_plus_shared_cuvette",
        },
        "g22_without_shared_cuvette_relation": {
            "current_view": "g22_current_full",
            "history_view": "full_311_era5_overflow",
            "relation_view": "spatial_plus_d8",
        },
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "current_views": {
            name: {"feature_count": len(features), "features": features}
            for name, features in current_views.items()
        },
        "history_views": {
            name: {"feature_count": len(features), "features": features}
            for name, features in history_views.items()
        },
        "relation_views": relation_views,
        "experiments": experiments,
        "selection_policy": {
            "primary_validation_metric": "within_month_spearman",
            "supporting_metrics": ["mae", "ndcg", "calibration", "seed_stability"],
            "test_split_policy": "untouched_until_validation_configuration_is_frozen",
        },
    }


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--release-root", type=Path, default=DEFAULT_RELEASE_ROOT)
    parser.add_argument("--base-stage2-root", type=Path, default=DEFAULT_BASE_STAGE2_ROOT)
    parser.add_argument(
        "--base-model-input-root",
        type=Path,
        default=DEFAULT_BASE_MODEL_INPUT_ROOT,
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--skip-fixed-hash-checks",
        action="store_true",
        help="Debugging only. Base audit hashes remain enforced.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run lightweight in-memory contract tests and exit.",
    )
    return parser.parse_args(argv)


def run_self_test() -> None:
    values = pd.DataFrame(
        {
            "zone_id": ["4620002.00", "4620003.00"],
            "feature": [1.0, np.nan],
        }
    )
    mask = pd.DataFrame(
        {
            "zone_id": ["4620002.00", "4620003.00"],
            "feature": [True, False],
        }
    )
    validate_value_mask(values, mask, ["feature"], "self-test")
    assert add_months_value("2026-04", 1) == "2026-05"
    assert add_months_value("2016-01", 1) == "2016-02"
    nodes = pd.DataFrame(
        {
            "zone_id": ["a", "b", "c"],
            "CTUID": ["a", "b", "c"],
            "CTNAME": ["a", "b", "c"],
            "DGUID": ["a", "b", "c"],
            "benchmark_tract_index": [0, 1, 2],
        }
    )
    relation = pd.DataFrame(
        {
            "source_benchmark_tract_index": [0, 1],
            "target_benchmark_tract_index": [1, 2],
            "crossing_cell_count": [2, 3],
        }
    )
    normalized = normalize_relation(
        relation,
        nodes,
        relation_name="d8_surface_flow",
        stable_relation_id=210,
        relation_index=1,
        semantic_weight_candidates=("crossing_cell_count",),
    )
    assert normalized["source_zone_id"].tolist() == ["a", "b"]
    assert normalized["target_zone_id"].tolist() == ["b", "c"]
    print("Self-test: PASS")


def run(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    started_at = utc_now_iso()
    repo_root = args.repo_root.resolve()
    release_root = resolve_path(repo_root, args.release_root)
    stage2_root = resolve_path(repo_root, args.base_stage2_root)
    model_input_root = resolve_path(repo_root, args.base_model_input_root)
    output_root = resolve_path(repo_root, args.output_root)

    print("Verifying frozen G2.1 materialization and source hashes", flush=True)
    stage2_paths, stage2_contracts, source_records = verify_base_stage2(
        repo_root, stage2_root
    )
    sealed_paths, sealed_records = verify_sealed_files(
        repo_root, args.skip_fixed_hash_checks
    )
    source_records.extend(sealed_records)

    print("Validating sealed ERA5, overflow, longitudinal, and hydrology contracts", flush=True)
    branch_audits = validate_branch_audits(sealed_paths)
    schemas = load_prepared_schemas(sealed_paths)

    print("Loading frozen 484-node supervision and base feature tables", flush=True)
    tables = read_base_tables(stage2_paths)
    axes = infer_base_feature_axes(tables)
    nodes = canonical_nodes(tables["nodes"])
    supervision, target_months = canonical_supervision(tables["supervision"], nodes)

    target = tables["target"].copy()
    require_columns(target, ("zone_id", "period_month", TARGET_NAME), "target")
    require_unique(target, ("zone_id", "period_month"), "target")
    if len(target) != EXPECTED_TARGET_ROWS:
        raise AssemblyError("Target table row count changed")

    print("Loading sealed enrichment artifacts", flush=True)
    longitudinal_state = pd.read_parquet(sealed_paths["longitudinal_state"])
    longitudinal_mask = pd.read_parquet(sealed_paths["longitudinal_mask"])
    hydrology_features = pd.read_parquet(sealed_paths["hydrology_features"])
    hydrology_mask = pd.read_parquet(sealed_paths["hydrology_mask"])
    era5 = pd.read_parquet(sealed_paths["era5_tract_month"])
    overflow = pd.read_parquet(sealed_paths["overflow_extended"])
    d8 = pd.read_parquet(sealed_paths["d8_relation"])
    shared_cuvette = pd.read_parquet(sealed_paths["shared_cuvette_relation"])

    print("Assembling 53 target-month current-state examples", flush=True)
    current_values, current_mask, current_metadata, current_groups = build_current_state(
        tables=tables,
        axes=axes,
        nodes=nodes,
        supervision=supervision,
        longitudinal_state=longitudinal_state,
        longitudinal_mask=longitudinal_mask,
        hydrology_features=hydrology_features,
        hydrology_mask=hydrology_mask,
        schemas=schemas,
    )

    print("Assembling the 124-month causal history-context calendar", flush=True)
    history_values, history_mask, history_metadata, history_groups = build_history_context(
        base_history=tables["history"],
        base_history_mask=tables["history_mask"],
        base_history_features=axes["history"],
        era5=era5,
        overflow=overflow,
        nodes=nodes,
        schemas=schemas,
        target_months=target_months,
    )

    print("Verifying and normalizing spatial, D8, and shared-cuvette relations", flush=True)
    spatial_path, spatial_audit, spatial_records = locate_and_verify_spatial_adjacency(
        repo_root, model_input_root
    )
    source_records.extend(spatial_records)
    spatial = pd.read_parquet(spatial_path)
    relations, relation_stats = build_relations(
        spatial=spatial,
        d8=d8,
        shared_cuvette=shared_cuvette,
        nodes=nodes,
    )

    print("Building feature and ablation manifests", flush=True)
    feature_manifest = build_feature_manifest(
        current_values=current_values,
        current_mask=current_mask,
        history_values=history_values,
        history_mask=history_mask,
        current_groups=current_groups,
        history_groups=history_groups,
        axes=axes,
        schemas=schemas,
        feature_dictionary=tables["feature_dictionary"],
    )
    view_manifest = build_view_manifest(current_groups, history_groups)

    staging_root = output_root.parent / f".{output_root.name}.building-{os.getpid()}"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=False)

    try:
        paths = {
            "nodes": staging_root / "nodes/tract_nodes.parquet",
            "supervision": staging_root / "supervision/tract_month_supervision_index.parquet",
            "target": staging_root / "targets/water_drainage_target.parquet",
            "splits": staging_root / "splits/split_assignments.parquet",
            "current_values": staging_root / "current/tract_month_current_state_all_candidates.parquet",
            "current_mask": staging_root / "current/tract_month_current_observed_mask.parquet",
            "current_metadata": staging_root / "current/tract_month_current_metadata.parquet",
            "history_values": staging_root / "history/tract_month_history_context_all_candidates.parquet",
            "history_mask": staging_root / "history/tract_month_history_context_observed_mask.parquet",
            "history_metadata": staging_root / "history/tract_month_history_context_metadata.parquet",
            "spatial": staging_root / "relations/spatial_adjacency.parquet",
            "d8": staging_root / "relations/d8_surface_flow.parquet",
            "shared_cuvette": staging_root / "relations/shared_cuvette.parquet",
            "feature_manifest": staging_root / "metadata/feature_manifest.csv",
            "view_manifest": staging_root / "metadata/feature_and_ablation_views.json",
            "relation_manifest": staging_root / "metadata/relation_manifest.json",
            "source_inventory": staging_root / "metadata/source_inventory.csv",
            "schema": staging_root / "metadata/information_enrichment_schema.json",
            "report": staging_root / "metadata/information_enrichment_report.md",
            "audit": staging_root / "metadata/information_enrichment_audit.json",
        }

        print("Writing assembled Parquet tables", flush=True)
        write_parquet(nodes, paths["nodes"])
        supervision_output = supervision.drop(
            columns=[
                column
                for column in ("target_period_obj", "origin_period_obj", "cutoff_period_obj")
                if column in supervision.columns
            ]
        )
        write_parquet(supervision_output, paths["supervision"])
        write_parquet(target, paths["target"])
        write_parquet(tables["splits"], paths["splits"])
        write_parquet(current_values, paths["current_values"])
        write_parquet(current_mask, paths["current_mask"])
        write_parquet(current_metadata, paths["current_metadata"])
        write_parquet(history_values, paths["history_values"])
        write_parquet(history_mask, paths["history_mask"])
        write_parquet(history_metadata, paths["history_metadata"])
        write_parquet(relations["spatial_adjacency"], paths["spatial"])
        write_parquet(relations["d8_surface_flow"], paths["d8"])
        write_parquet(relations["shared_cuvette"], paths["shared_cuvette"])
        write_csv(feature_manifest, paths["feature_manifest"])
        write_csv(
            pd.DataFrame([record.as_dict() for record in source_records]),
            paths["source_inventory"],
        )
        write_json(paths["view_manifest"], view_manifest)

        relation_manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "node_count": EXPECTED_TRACTS,
            "relations": [
                {
                    "relation_name": name,
                    "stable_relation_id": int(frame["stable_relation_id"].iloc[0]),
                    "relation_index": int(frame["relation_index"].iloc[0]),
                    "path": paths[
                        {
                            "spatial_adjacency": "spatial",
                            "d8_surface_flow": "d8",
                            "shared_cuvette": "shared_cuvette",
                        }[name]
                    ].relative_to(staging_root).as_posix(),
                    "directed": True,
                    "symmetric": name in {"spatial_adjacency", "shared_cuvette"},
                    "default_enabled": True,
                    "edge_attribute_columns": [
                        column
                        for column in frame.columns
                        if column
                        not in {
                            "source_node_index",
                            "target_node_index",
                            "source_zone_id",
                            "target_zone_id",
                            "relation_name",
                            "stable_relation_id",
                            "relation_index",
                        }
                    ],
                    "statistics": relation_stats[name],
                }
                for name, frame in relations.items()
            ],
        }
        write_json(paths["relation_manifest"], relation_manifest)

        schema_payload = {
            "schema_version": SCHEMA_VERSION,
            "stage": STAGE_NAME,
            "profile_name": PROFILE_NAME,
            "script_version": SCRIPT_VERSION,
            "grain": {
                "current": "one row per frozen tract and target month",
                "history": "one row per frozen tract and causal context month",
                "relations": "one row per directed typed edge",
            },
            "dimensions": {
                "tract_count": EXPECTED_TRACTS,
                "target_month_count": EXPECTED_TARGET_MONTHS,
                "target_row_count": EXPECTED_TARGET_ROWS,
                "history_context_month_count": EXPECTED_HISTORY_CONTEXT_MONTHS,
                "history_context_row_count": EXPECTED_HISTORY_CONTEXT_ROWS,
                "current_all_candidate_feature_count": EXPECTED_CURRENT_ALL_FEATURES,
                "current_default_feature_count": EXPECTED_CURRENT_DEFAULT_FEATURES,
                "history_all_candidate_feature_count": EXPECTED_HISTORY_ALL_FEATURES,
                "history_default_feature_count": EXPECTED_HISTORY_DEFAULT_FEATURES,
            },
            "temporal_contract": {
                "context_period_meaning": (
                    "Prediction-origin month. Every family value in a context row "
                    "comes from a strictly earlier source month."
                ),
                "history_window_policy_for_stage04": (
                    "Select trailing context months no later than the prediction origin. "
                    "The final context step uses only source information through the "
                    "immediately preceding month."
                ),
                "same_target_month_source_values_exposed": False,
                "future_source_values_exposed": False,
            },
            "preprocessing_contract": {
                "imputation": "none",
                "scaling": "none",
                "train_dependent_processing": "none",
                "stage04_requirement": (
                    "Fit all learned preprocessing on training examples only."
                ),
            },
            "outputs": {
                name: path.relative_to(staging_root).as_posix()
                for name, path in paths.items()
            },
        }
        write_json(paths["schema"], schema_payload)

        report_lines = [
            f"# {STAGE_NAME}",
            "",
            "## Status",
            "",
            "PASS",
            "",
            "## Dimensions",
            "",
            f"- Current state: {len(current_values):,} rows × {EXPECTED_CURRENT_ALL_FEATURES} candidates",
            f"- Current default view: {EXPECTED_CURRENT_DEFAULT_FEATURES} features",
            f"- History context: {len(history_values):,} rows × {EXPECTED_HISTORY_ALL_FEATURES} candidates",
            f"- History default view: {EXPECTED_HISTORY_DEFAULT_FEATURES} features",
            f"- Spatial adjacency: {len(relations['spatial_adjacency']):,} directed edges",
            f"- D8 surface flow: {len(relations['d8_surface_flow']):,} directed edges",
            f"- Shared cuvette: {len(relations['shared_cuvette']):,} directed edges",
            "",
            "## Scientific boundary",
            "",
            "This stage assembles source information only. It does not fit an imputer, "
            "scaler, model, threshold, or feature selector. The target remains in its "
            "own table and is absent from every feature axis.",
            "",
            "## Temporal boundary",
            "",
            "History rows are indexed by prediction-origin context month. Every available "
            "311, ERA5, and overflow value is backed by a strictly earlier source month. "
            "Unavailable overflow months remain null with false feature masks.",
            "",
            "## Next stage",
            "",
            "Stage 04 compiles selected feature and relation views into NumPy tensors, "
            "fits preprocessing on training data only, and emits the model-input package.",
            "",
        ]
        paths["report"].parent.mkdir(parents=True, exist_ok=True)
        paths["report"].write_text("\n".join(report_lines), encoding="utf-8")

        data_paths = sorted(
            path
            for path in staging_root.rglob("*")
            if path.is_file() and path != paths["audit"]
        )
        output_records = {
            path.relative_to(staging_root).as_posix(): output_record(staging_root, path)
            for path in data_paths
        }

        finished_at = utc_now_iso()
        audit_payload = {
            "schema_version": SCHEMA_VERSION,
            "status": "PASS",
            "stage": STAGE_NAME,
            "profile_name": PROFILE_NAME,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            "generated_at_utc": finished_at,
            "script": {
                "name": SCRIPT_NAME,
                "version": SCRIPT_VERSION,
                "path": relative_to_repo(Path(__file__).resolve(), repo_root),
                "sha256": sha256_file(Path(__file__).resolve()),
                "python_version": platform.python_version(),
                "pandas_version": pd.__version__,
                "numpy_version": np.__version__,
            },
            "parameters": {
                "strict_fixed_hash_verification": not args.skip_fixed_hash_checks,
                "base_stage2_root": relative_to_repo(stage2_root, repo_root),
                "base_model_input_root": relative_to_repo(model_input_root, repo_root),
                "release_root": relative_to_repo(release_root, repo_root),
                "output_root": relative_to_repo(output_root, repo_root),
            },
            "dimensions": schema_payload["dimensions"],
            "relations": relation_stats,
            "validation": {
                "base_stage2_audit_pass": stage2_contracts["audit"].get("status") == "PASS",
                "sealed_branch_audits_pass": True,
                "fixed_sealed_hashes_verified": not args.skip_fixed_hash_checks,
                "exact_484_node_order": True,
                "exact_53_target_month_panel": True,
                "exact_124_month_history_context_calendar": True,
                "current_value_mask_contract_pass": True,
                "history_value_mask_contract_pass": True,
                "source_month_strictly_before_context_for_all_available_rows": True,
                "target_absent_from_feature_axes": True,
                "no_imputation_or_scaling": True,
                "d8_relation_has_no_self_edges": True,
                "shared_cuvette_relation_symmetric": True,
                "ready_for_v22_model_input_compilation": True,
                "ready_for_feature_ablation_views": True,
                "ready_for_multi_relation_adapter": True,
            },
            "source_branch_status": {
                "longitudinal": branch_audits["longitudinal"].get("status"),
                "hydrology": branch_audits["hydrology"].get("status"),
                "overflow": branch_audits["overflow"].get("status"),
                "era5": branch_audits["era5"].get("status"),
                "frozen_spatial_adjacency": spatial_audit.get("status"),
            },
            "readiness": {
                "ready_for_04_build_v22_model_inputs": True,
                "ready_for_full_g22_view": True,
                "ready_for_g21_information_profile": True,
                "ready_for_era5_ablation": True,
                "ready_for_overflow_ablation": True,
                "ready_for_longitudinal_ablation": True,
                "ready_for_hydrology_feature_ablation": True,
                "ready_for_d8_relation_ablation": True,
                "ready_for_shared_cuvette_relation_ablation": True,
            },
            "outputs": output_records,
        }
        write_json(paths["audit"], audit_payload)

        for relpath, record in output_records.items():
            path = staging_root / relpath
            if sha256_file(path) != record["sha256"]:
                raise AssemblyError(f"Output changed before finalize: {relpath}")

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

        final_audit = read_json(output_root / "metadata/information_enrichment_audit.json")
        for relpath, record in final_audit["outputs"].items():
            path = output_root / relpath
            if not path.is_file():
                raise AssemblyError(f"Finalized output is missing: {path}")
            if sha256_file(path) != record["sha256"]:
                raise AssemblyError(f"Finalized output hash mismatch: {path}")
        return output_root, final_audit
    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    try:
        output_root, audit = run(args)
    except Exception as exc:
        print("Status: FAIL", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 1

    dimensions = audit["dimensions"]
    relations = audit["relations"]
    print("Status: PASS")
    print(
        "Current state: "
        f"{dimensions['target_row_count']:,} rows × "
        f"{dimensions['current_all_candidate_feature_count']} candidates; "
        f"{dimensions['current_default_feature_count']} default features"
    )
    print(
        "History context: "
        f"{dimensions['history_context_row_count']:,} rows × "
        f"{dimensions['history_all_candidate_feature_count']} candidates; "
        f"{dimensions['history_default_feature_count']} default features"
    )
    print(
        "Relations: "
        f"spatial={relations['spatial_adjacency']['edge_count']:,}, "
        f"d8={relations['d8_surface_flow']['edge_count']:,}, "
        f"shared_cuvette={relations['shared_cuvette']['edge_count']:,}"
    )
    print(f"Assembled release: {output_root}")
    print(
        "Next stage readiness: "
        f"{audit['readiness']['ready_for_04_build_v22_model_inputs']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
