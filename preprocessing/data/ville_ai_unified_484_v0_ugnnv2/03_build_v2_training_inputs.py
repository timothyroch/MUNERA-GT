#!/usr/bin/env python3
"""
Stage 03 — Build neutral, audited V2 UGNN training-input artifacts.

This stage consumes the frozen Stage 02 ``present_prediction_v0`` release and
materializes a tract-only, one-month-ahead graph-learning pack for the V2
hazard-conditioned functional UGNN.

The output is deliberately model-neutral. It contains NumPy tensors, Parquet
indices, relation tables, preprocessing contracts, and provenance. A runtime
adapter can then construct the repository's live ``UrbanGraphBatch``,
``HistoricalSequenceInputs``, ``HazardQueryEncoding``, and
``CompleteModelInputs`` objects without serializing Python schema instances.

Scientific scope
----------------
- prediction unit: 484 City of Montréal census tracts;
- target: next-month ``water_drainage_count``;
- hazard interpretation: pluvial-flood proxy / municipal drainage burden;
- current features: 98 static + 5 origin-time-resolved heat snapshots;
- history: configurable trailing monthly window over 20 Stage 02 history fields;
- controls/relations: no-edge execution mode, random placebo, centroid kNN,
  and real rook polygon adjacency;
- preprocessing: median imputation and z-score scaling fitted on training data
  only, with explicit pre-imputation observation masks.

The script does not modify the V2 model package or claim that repository
relation capabilities are enabled. It emits a precise runtime compatibility
manifest for the subsequent adapter/capability stage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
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

try:
    import shapely  # type: ignore
    from shapely import wkb as shapely_wkb  # type: ignore
except Exception as exc:  # pragma: no cover - dependency diagnostic only
    raise RuntimeError(
        "Stage 03 requires shapely to build polygon adjacency from Stage 02 "
        "tract geometries."
    ) from exc


SCRIPT_VERSION = "1.0.2"
SCHEMA_VERSION = "1.0"
PROFILE_NAME = "v2_pluvial_drainage_graph_v0"
SOURCE_PROFILE_NAME = "present_prediction_v0"
EXPECTED_TRACTS = 484
EXPECTED_STATIC_FEATURES = 98
EXPECTED_SNAPSHOT_FEATURES = 5
EXPECTED_HISTORY_FEATURES = 20
TARGET_NAME = "water_drainage_count"
TARGET_HORIZON = "next_1_month"
HAZARD_NAME = "pluvial_flood"
STABLE_HAZARD_ID = 120
NODE_TYPE = "census_tract"
NODE_TYPE_ID = 0

RELATION_IDENTITIES: dict[str, dict[str, Any]] = {
    "random_placebo": {
        "stable_relation_id": 100,
        "description": "Degree-preserving synthetic topology placebo.",
    },
    "centroid_knn": {
        "stable_relation_id": 110,
        "description": "Directed centroid-nearest-neighbour control graph.",
    },
    "spatial_adjacency": {
        "stable_relation_id": 200,
        "description": "Bidirectional rook adjacency from shared tract boundaries.",
    },
}

IDENTITY_COLUMNS = (
    "zone_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
)

STATIC_INPUT = "features/tract_static_features.parquet"
STATIC_MASK_INPUT = "quality/static_feature_availability_mask.parquet"
SNAPSHOT_INPUT = "features/tract_month_snapshot_features_asof.parquet"
SNAPSHOT_MASK_INPUT = "quality/snapshot_asof_feature_availability_mask.parquet"
HISTORY_INPUT = "history/tract_month_history.parquet"
HISTORY_MASK_INPUT = "quality/history_feature_availability_mask.parquet"
TARGET_INPUT = "targets/water_drainage_target.parquet"
SUPERVISION_INPUT = "supervision/tract_month_supervision_index.parquet"
NODE_INPUT = "nodes/tract_nodes.parquet"
GEOMETRY_INPUT = "nodes/tract_geometries.parquet"
AUDIT_INPUT = "metadata/materialization_audit.json"
SCHEMA_INPUT = "metadata/materialization_schema.json"
FEATURE_DICTIONARY_INPUT = "metadata/feature_dictionary.csv"


class Stage03Error(RuntimeError):
    """Raised when a Stage 03 scientific or reproducibility invariant fails."""


@dataclass(frozen=True)
class FittedTransform:
    feature_names: tuple[str, ...]
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    observed_count: np.ndarray
    scale_was_replaced: np.ndarray

    def transform(
        self,
        values: np.ndarray,
        observed_mask: np.ndarray,
        *,
        zero_where_unavailable: bool = False,
    ) -> np.ndarray:
        if values.shape != observed_mask.shape:
            raise Stage03Error(
                "Transform values and observed mask must have identical shapes."
            )
        if values.shape[-1] != len(self.feature_names):
            raise Stage03Error(
                "Transform feature width does not match fitted feature axis."
            )
        result = np.asarray(values, dtype=np.float64).copy()
        mask = np.asarray(observed_mask, dtype=bool)
        for index in range(result.shape[-1]):
            channel = result[..., index]
            valid = mask[..., index] & np.isfinite(channel)
            channel[~valid] = self.median[index]
            channel -= self.mean[index]
            channel /= self.scale[index]
            if zero_where_unavailable:
                channel[~valid] = 0.0
            result[..., index] = channel
        if not np.isfinite(result).all():
            raise Stage03Error("Preprocessing produced non-finite model values.")
        return result.astype(np.float32, copy=False)


# =============================================================================
# Generic utilities
# =============================================================================


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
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


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(array), allow_pickle=False)


def require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise Stage03Error(f"{label} is missing required columns: {missing}")


def require_unique(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    duplicates = frame.duplicated(list(columns), keep=False)
    if bool(duplicates.any()):
        examples = frame.loc[duplicates, list(columns)].head(20).to_dict("records")
        raise Stage03Error(
            f"{label} contains duplicate keys {tuple(columns)}. Examples: {examples}"
        )


def require_exact_order(
    observed: Sequence[Any], expected: Sequence[Any], label: str
) -> None:
    if list(observed) != list(expected):
        mismatch = next(
            (
                index,
                observed[index] if index < len(observed) else None,
                expected[index] if index < len(expected) else None,
            )
            for index in range(max(len(observed), len(expected)))
            if index >= len(observed)
            or index >= len(expected)
            or observed[index] != expected[index]
        )
        raise Stage03Error(
            f"{label} order mismatch at index {mismatch[0]}: "
            f"observed={mismatch[1]!r}, expected={mismatch[2]!r}."
        )


def period(value: Any, *, label: str) -> pd.Period:
    try:
        return pd.Period(str(value), freq="M")
    except Exception as exc:
        raise Stage03Error(f"Invalid monthly period in {label}: {value!r}") from exc


def period_start_iso(value: pd.Period) -> str:
    return value.start_time.to_pydatetime().replace(tzinfo=timezone.utc).isoformat()


def period_end_iso(value: pd.Period) -> str:
    timestamp = value.to_timestamp(how="end").floor("us").to_pydatetime()
    return timestamp.replace(tzinfo=timezone.utc).isoformat()


def target_start_iso(value: pd.Period) -> str:
    # V2 requires target_start_time > origin_time. The model origin is the first
    # instant of the target month, so use one microsecond after that instant.
    timestamp = value.start_time.to_pydatetime().replace(tzinfo=timezone.utc)
    return timestamp.replace(microsecond=1).isoformat()


def output_record(root: Path, path: Path, *, row_count: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }
    if row_count is not None:
        record["row_count"] = int(row_count)
    return record


def safe_float_list(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.asarray(values).tolist()]


def safe_int_list(values: np.ndarray) -> list[int]:
    return [int(value) for value in np.asarray(values).tolist()]


# =============================================================================
# Stage 02 verification and loading
# =============================================================================


def resolve_stage2_path(repo_root: Path, stage2_arg: Path) -> Path:
    candidate = stage2_arg if stage2_arg.is_absolute() else repo_root / stage2_arg
    candidate = candidate.resolve()
    if not candidate.is_dir():
        raise Stage03Error(f"Stage 02 directory does not exist: {candidate}")
    return candidate


def verify_stage2_outputs(stage2_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    audit_path = stage2_root / AUDIT_INPUT
    schema_path = stage2_root / SCHEMA_INPUT
    if not audit_path.is_file():
        raise Stage03Error(f"Missing Stage 02 audit: {audit_path}")
    if not schema_path.is_file():
        raise Stage03Error(f"Missing Stage 02 schema: {schema_path}")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    if audit.get("status") != "PASS":
        raise Stage03Error(
            f"Stage 02 audit status must be PASS, observed {audit.get('status')!r}."
        )
    profile_name = audit.get("profile", {}).get("name")
    if profile_name != SOURCE_PROFILE_NAME:
        raise Stage03Error(
            f"Expected Stage 02 profile {SOURCE_PROFILE_NAME!r}, observed "
            f"{profile_name!r}."
        )

    required_relpaths = {
        NODE_INPUT,
        GEOMETRY_INPUT,
        STATIC_INPUT,
        STATIC_MASK_INPUT,
        SNAPSHOT_INPUT,
        SNAPSHOT_MASK_INPUT,
        HISTORY_INPUT,
        HISTORY_MASK_INPUT,
        TARGET_INPUT,
        SUPERVISION_INPUT,
        FEATURE_DICTIONARY_INPUT,
    }

    output_entries = audit.get("outputs")
    if not isinstance(output_entries, dict):
        raise Stage03Error("Stage 02 audit.outputs must be an object.")

    records_by_relpath: dict[str, Mapping[str, Any]] = {}
    for record in output_entries.values():
        if not isinstance(record, Mapping):
            continue
        raw_path = record.get("path")
        if not isinstance(raw_path, str):
            continue
        marker = f"/{SOURCE_PROFILE_NAME}/"
        normalized = raw_path.replace("\\", "/")
        if marker in normalized:
            relpath = normalized.split(marker, 1)[1]
        else:
            path_obj = Path(normalized)
            try:
                relpath = path_obj.relative_to(stage2_root).as_posix()
            except Exception:
                continue
        records_by_relpath[relpath] = record

    missing_records = sorted(required_relpaths - set(records_by_relpath))
    if missing_records:
        raise Stage03Error(
            "Stage 02 audit does not record required outputs: "
            f"{missing_records}"
        )

    for relpath in sorted(required_relpaths):
        path = stage2_root / relpath
        if not path.is_file():
            raise Stage03Error(f"Missing Stage 02 output: {path}")
        expected_hash = records_by_relpath[relpath].get("sha256")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise Stage03Error(
                f"Stage 02 audit has invalid SHA-256 for {relpath}."
            )
        observed_hash = sha256_file(path)
        if observed_hash != expected_hash:
            raise Stage03Error(
                f"Stage 02 hash mismatch for {relpath}: observed "
                f"{observed_hash}, expected {expected_hash}."
            )

    return audit, schema


def read_stage2_tables(stage2_root: Path) -> dict[str, pd.DataFrame]:
    return {
        "nodes": pd.read_parquet(stage2_root / NODE_INPUT),
        "geometries": pd.read_parquet(stage2_root / GEOMETRY_INPUT),
        "static": pd.read_parquet(stage2_root / STATIC_INPUT),
        "static_mask": pd.read_parquet(stage2_root / STATIC_MASK_INPUT),
        "snapshot": pd.read_parquet(stage2_root / SNAPSHOT_INPUT),
        "snapshot_mask": pd.read_parquet(stage2_root / SNAPSHOT_MASK_INPUT),
        "history": pd.read_parquet(stage2_root / HISTORY_INPUT),
        "history_mask": pd.read_parquet(stage2_root / HISTORY_MASK_INPUT),
        "target": pd.read_parquet(stage2_root / TARGET_INPUT),
        "supervision": pd.read_parquet(stage2_root / SUPERVISION_INPUT),
        "feature_dictionary": pd.read_csv(stage2_root / FEATURE_DICTIONARY_INPUT),
    }


# =============================================================================
# Axis and table validation
# =============================================================================


def infer_feature_axes(tables: Mapping[str, pd.DataFrame]) -> dict[str, tuple[str, ...]]:
    static_excluded = set(IDENTITY_COLUMNS)
    static_features = tuple(
        column for column in tables["static"].columns if column not in static_excluded
    )

    snapshot_metadata = {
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

    if len(static_features) != EXPECTED_STATIC_FEATURES:
        raise Stage03Error(
            f"Expected {EXPECTED_STATIC_FEATURES} static features, observed "
            f"{len(static_features)}."
        )
    if len(snapshot_features) != EXPECTED_SNAPSHOT_FEATURES:
        raise Stage03Error(
            f"Expected {EXPECTED_SNAPSHOT_FEATURES} snapshot features, observed "
            f"{len(snapshot_features)}."
        )
    if len(history_features) != EXPECTED_HISTORY_FEATURES:
        raise Stage03Error(
            f"Expected {EXPECTED_HISTORY_FEATURES} history features, observed "
            f"{len(history_features)}."
        )

    if TARGET_NAME in set(static_features) | set(snapshot_features) | set(history_features):
        raise Stage03Error("The target name appears on a model input feature axis.")

    return {
        "static": static_features,
        "snapshot": snapshot_features,
        "current_raw": static_features + snapshot_features,
        "history": history_features,
    }


def canonicalize_node_order(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    nodes = tables["nodes"].copy()
    require_columns(nodes, IDENTITY_COLUMNS, "tract_nodes")
    require_unique(nodes, ("zone_id",), "tract_nodes")
    nodes["benchmark_tract_index"] = pd.to_numeric(
        nodes["benchmark_tract_index"], errors="raise"
    ).astype(int)
    nodes = nodes.sort_values("benchmark_tract_index", kind="stable").reset_index(drop=True)

    if len(nodes) != EXPECTED_TRACTS:
        raise Stage03Error(
            f"Expected {EXPECTED_TRACTS} tract nodes, observed {len(nodes)}."
        )
    require_exact_order(
        nodes["benchmark_tract_index"].tolist(),
        list(range(EXPECTED_TRACTS)),
        "benchmark_tract_index",
    )
    if nodes["zone_id"].astype(str).nunique() != EXPECTED_TRACTS:
        raise Stage03Error("Node zone_id values are not unique.")

    return nodes


def align_tract_table(
    frame: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    label: str,
) -> pd.DataFrame:
    require_columns(frame, ("zone_id", "benchmark_tract_index"), label)
    require_unique(frame, ("zone_id",), label)
    aligned = frame.copy()
    aligned["zone_id"] = aligned["zone_id"].astype(str)
    aligned = aligned.set_index("zone_id").loc[nodes["zone_id"].astype(str)].reset_index()
    observed_indices = pd.to_numeric(
        aligned["benchmark_tract_index"], errors="raise"
    ).astype(int)
    require_exact_order(
        observed_indices.tolist(),
        nodes["benchmark_tract_index"].tolist(),
        f"{label}.benchmark_tract_index",
    )
    return aligned


def canonicalize_supervision(
    supervision: pd.DataFrame, nodes: pd.DataFrame
) -> tuple[pd.DataFrame, tuple[pd.Period, ...]]:
    origin_column = (
        "prediction_origin_period_month"
        if "prediction_origin_period_month" in supervision.columns
        else "origin_period_month"
    )
    cutoff_column = (
        "history_cutoff_period_month"
        if "history_cutoff_period_month" in supervision.columns
        else origin_column
    )
    required = {
        "example_id",
        "zone_id",
        "benchmark_tract_index",
        origin_column,
        cutoff_column,
        "target_period_month",
        "forecast_horizon_months",
        "temporal_split",
    }
    require_columns(supervision, required, "supervision")
    require_unique(supervision, ("example_id",), "supervision")
    require_unique(supervision, ("zone_id", "target_period_month"), "supervision")

    result = supervision.copy()
    if origin_column != "prediction_origin_period_month":
        result = result.rename(columns={origin_column: "prediction_origin_period_month"})
    if cutoff_column != "history_cutoff_period_month":
        result = result.rename(columns={cutoff_column: "history_cutoff_period_month"})

    result["zone_id"] = result["zone_id"].astype(str)
    result["target_period_obj"] = result["target_period_month"].map(
        lambda value: period(value, label="supervision.target_period_month")
    )
    result["origin_period_obj"] = result["prediction_origin_period_month"].map(
        lambda value: period(value, label="supervision.prediction_origin_period_month")
    )
    result["cutoff_period_obj"] = result["history_cutoff_period_month"].map(
        lambda value: period(value, label="supervision.history_cutoff_period_month")
    )

    months = tuple(sorted(result["target_period_obj"].unique()))
    if not months:
        raise Stage03Error("Supervision contains no target months.")

    ordered_parts: list[pd.DataFrame] = []
    node_ids = nodes["zone_id"].astype(str).tolist()
    for graph_index, target_month in enumerate(months):
        part = result.loc[result["target_period_obj"] == target_month].copy()
        if len(part) != EXPECTED_TRACTS:
            raise Stage03Error(
                f"Target month {target_month} has {len(part)} rows; expected "
                f"{EXPECTED_TRACTS}."
            )
        part = part.set_index("zone_id").loc[node_ids].reset_index()
        require_exact_order(
            pd.to_numeric(part["benchmark_tract_index"], errors="raise")
            .astype(int)
            .tolist(),
            list(range(EXPECTED_TRACTS)),
            f"supervision[{target_month}].benchmark_tract_index",
        )
        if part["temporal_split"].nunique() != 1:
            raise Stage03Error(
                f"Target month {target_month} spans multiple temporal splits."
            )
        if part["origin_period_obj"].nunique() != 1:
            raise Stage03Error(
                f"Target month {target_month} spans multiple prediction origins."
            )
        if part["cutoff_period_obj"].nunique() != 1:
            raise Stage03Error(
                f"Target month {target_month} spans multiple history cutoffs."
            )
        part["graph_index"] = graph_index
        part["node_index"] = np.arange(EXPECTED_TRACTS, dtype=np.int64)
        ordered_parts.append(part)

    ordered = pd.concat(ordered_parts, ignore_index=True)
    return ordered, months


def align_example_table(
    frame: pd.DataFrame,
    ordered_supervision: pd.DataFrame,
    *,
    label: str,
) -> pd.DataFrame:
    require_columns(frame, ("example_id",), label)
    require_unique(frame, ("example_id",), label)
    indexed = frame.copy().set_index("example_id")
    expected_ids = ordered_supervision["example_id"].astype(str).tolist()
    missing = sorted(set(expected_ids) - set(indexed.index.astype(str)))
    extra = sorted(set(indexed.index.astype(str)) - set(expected_ids))
    if missing or extra:
        raise Stage03Error(
            f"{label} example_id mismatch. Missing={missing[:20]}, "
            f"extra={extra[:20]}."
        )
    indexed.index = indexed.index.astype(str)
    aligned = indexed.loc[expected_ids].reset_index()
    require_exact_order(
        aligned["zone_id"].astype(str).tolist(),
        ordered_supervision["zone_id"].astype(str).tolist(),
        f"{label}.zone_id",
    )
    return aligned


# =============================================================================
# Preprocessing
# =============================================================================


def fit_transform_parameters(
    values: np.ndarray,
    observed_mask: np.ndarray,
    feature_names: Sequence[str],
    *,
    label: str,
) -> FittedTransform:
    values = np.asarray(values, dtype=np.float64)
    observed_mask = np.asarray(observed_mask, dtype=bool)
    if values.shape != observed_mask.shape:
        raise Stage03Error(f"{label}: values/mask shape mismatch.")
    if values.shape[-1] != len(feature_names):
        raise Stage03Error(f"{label}: feature-name width mismatch.")

    flat_values = values.reshape(-1, values.shape[-1])
    flat_mask = observed_mask.reshape(-1, observed_mask.shape[-1])

    median = np.empty(values.shape[-1], dtype=np.float64)
    mean = np.empty(values.shape[-1], dtype=np.float64)
    scale = np.empty(values.shape[-1], dtype=np.float64)
    observed_count = np.empty(values.shape[-1], dtype=np.int64)
    scale_was_replaced = np.zeros(values.shape[-1], dtype=bool)

    for index, feature_name in enumerate(feature_names):
        valid = flat_mask[:, index] & np.isfinite(flat_values[:, index])
        count = int(valid.sum())
        if count <= 0:
            raise Stage03Error(
                f"{label}: feature {feature_name!r} has no observed training values."
            )
        observed = flat_values[valid, index]
        feature_median = float(np.median(observed))
        imputed = flat_values[:, index].copy()
        imputed[~valid] = feature_median
        feature_mean = float(np.mean(imputed))
        feature_scale = float(np.std(imputed, ddof=0))
        if not math.isfinite(feature_scale) or feature_scale <= 1e-12:
            feature_scale = 1.0
            scale_was_replaced[index] = True

        median[index] = feature_median
        mean[index] = feature_mean
        scale[index] = feature_scale
        observed_count[index] = count

    return FittedTransform(
        feature_names=tuple(feature_names),
        median=median,
        mean=mean,
        scale=scale,
        observed_count=observed_count,
        scale_was_replaced=scale_was_replaced,
    )


def transform_rows(transform: FittedTransform, *, family: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, feature_name in enumerate(transform.feature_names):
        rows.append(
            {
                "feature_family": family,
                "feature_index": index,
                "feature_name": feature_name,
                "training_observed_count": int(transform.observed_count[index]),
                "imputation_median": float(transform.median[index]),
                "scaling_mean_after_imputation": float(transform.mean[index]),
                "scaling_std_after_imputation": float(transform.scale[index]),
                "std_replaced_with_one": bool(transform.scale_was_replaced[index]),
            }
        )
    return rows


# =============================================================================
# History construction
# =============================================================================


def build_history_arrays(
    *,
    history: pd.DataFrame,
    history_mask: pd.DataFrame,
    nodes: pd.DataFrame,
    graph_index: pd.DataFrame,
    history_features: Sequence[str],
    history_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    require_columns(
        history,
        ("zone_id", "period_month", "available_from_period_month", *history_features),
        "history",
    )
    require_columns(
        history_mask,
        ("zone_id", "period_month", *history_features),
        "history_mask",
    )
    require_unique(history, ("zone_id", "period_month"), "history")
    require_unique(history_mask, ("zone_id", "period_month"), "history_mask")

    node_ids = nodes["zone_id"].astype(str).tolist()
    history_work = history.copy()
    history_work["zone_id"] = history_work["zone_id"].astype(str)
    history_work["period_obj"] = history_work["period_month"].map(
        lambda value: period(value, label="history.period_month")
    )
    history_work["available_obj"] = history_work["available_from_period_month"].map(
        lambda value: period(value, label="history.available_from_period_month")
    )

    history_mask_work = history_mask.copy()
    history_mask_work["zone_id"] = history_mask_work["zone_id"].astype(str)
    history_mask_work["period_obj"] = history_mask_work["period_month"].map(
        lambda value: period(value, label="history_mask.period_month")
    )

    # Verify that mask keys exactly match history keys.
    history_keys = set(zip(history_work["zone_id"], history_work["period_obj"]))
    mask_keys = set(zip(history_mask_work["zone_id"], history_mask_work["period_obj"]))
    if history_keys != mask_keys:
        raise Stage03Error(
            "History and history-availability-mask keys do not match exactly."
        )

    history_lookup: dict[pd.Period, pd.DataFrame] = {}
    mask_lookup: dict[pd.Period, pd.DataFrame] = {}
    availability_by_period: dict[pd.Period, pd.Period] = {}

    for source_period, part in history_work.groupby("period_obj", sort=True):
        if len(part) != EXPECTED_TRACTS:
            raise Stage03Error(
                f"History source month {source_period} has {len(part)} rows; "
                f"expected {EXPECTED_TRACTS}."
            )
        aligned = part.set_index("zone_id").loc[node_ids]
        history_lookup[source_period] = aligned
        available_values = aligned["available_obj"].unique()
        if len(available_values) != 1:
            raise Stage03Error(
                f"History source month {source_period} has inconsistent "
                "availability months."
            )
        availability_by_period[source_period] = available_values[0]

    for source_period, part in history_mask_work.groupby("period_obj", sort=True):
        aligned = part.set_index("zone_id").loc[node_ids]
        mask_lookup[source_period] = aligned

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
    source_periods = tuple(sorted(history_lookup))

    for graph_row in graph_index.itertuples(index=False):
        graph_id = int(graph_row.graph_index)
        cutoff = period(graph_row.history_cutoff_period_month, label="graph cutoff")
        origin = period(
            graph_row.prediction_origin_period_month,
            label="graph prediction origin",
        )
        eligible_periods = [
            source_period
            for source_period in source_periods
            if source_period <= cutoff
            and availability_by_period[source_period] <= origin
        ]
        selected_periods = eligible_periods[-history_length:]
        left_padding = history_length - len(selected_periods)

        for position in range(history_length):
            selected_index = position - left_padding
            if selected_index < 0:
                time_rows.append(
                    {
                        "graph_index": graph_id,
                        "history_position": position,
                        "period_month": None,
                        "period_ordinal": -1,
                        "timestep_available": False,
                    }
                )
                continue

            source_period = selected_periods[selected_index]
            value_part = history_lookup[source_period]
            mask_part = mask_lookup[source_period]
            values = value_part[list(history_features)].apply(
                pd.to_numeric, errors="coerce"
            ).to_numpy(dtype=np.float64)
            masks = mask_part[list(history_features)].astype(bool).to_numpy(copy=True)
            masks &= np.isfinite(values)

            raw_values[graph_id, :, position, :] = values
            feature_mask[graph_id, :, position, :] = masks
            timestep_mask[graph_id, :, position] = True
            time_rows.append(
                {
                    "graph_index": graph_id,
                    "history_position": position,
                    "period_month": str(source_period),
                    "period_ordinal": int(source_period.ordinal),
                    "timestep_available": True,
                }
            )

        valid_lengths = timestep_mask[graph_id].sum(axis=1)
        if not np.all(valid_lengths == valid_lengths[0]):
            raise Stage03Error(
                f"Graph {graph_id} has node-specific history lengths; this "
                "tract-month release is expected to have a shared time axis."
            )
        history_count = int(valid_lengths[0])
        eligibility_rows.append(
            {
                "graph_index": graph_id,
                "history_timestep_count": history_count,
                "has_nonempty_history": history_count > 0,
                "history_window_fully_populated": history_count == history_length,
                "history_start_period_month": (
                    str(selected_periods[0]) if selected_periods else None
                ),
                "history_end_period_month": (
                    str(selected_periods[-1]) if selected_periods else None
                ),
                "history_start_time_utc": (
                    period_start_iso(selected_periods[0])
                    if selected_periods
                    else None
                ),
                "history_end_time_utc_actual": (
                    period_end_iso(selected_periods[-1])
                    if selected_periods
                    else None
                ),
            }
        )

    time_index = pd.DataFrame(time_rows)
    eligibility = pd.DataFrame(eligibility_rows)
    return raw_values, timestep_mask, feature_mask, time_index, eligibility


# =============================================================================
# Relation construction
# =============================================================================


def load_geometries(geometries: pd.DataFrame, nodes: pd.DataFrame) -> list[Any]:
    require_columns(geometries, ("zone_id", "benchmark_tract_index", "geometry"), "geometries")
    aligned = align_tract_table(geometries, nodes, label="geometries")
    result: list[Any] = []
    for index, raw in enumerate(aligned["geometry"]):
        try:
            geometry = shapely_wkb.loads(bytes(raw))
        except Exception as exc:
            raise Stage03Error(f"Unable to decode WKB geometry at node {index}.") from exc
        if geometry.is_empty:
            raise Stage03Error(f"Geometry at node {index} is empty.")
        if not geometry.is_valid:
            repaired = geometry.buffer(0)
            if repaired.is_empty or not repaired.is_valid:
                raise Stage03Error(f"Geometry at node {index} is invalid and unrepaired.")
            geometry = repaired
        result.append(geometry)
    return result


def build_spatial_adjacency(
    geometries: Sequence[Any], nodes: pd.DataFrame, *, minimum_shared_boundary_m: float
) -> pd.DataFrame:
    bounds = [geometry.bounds for geometry in geometries]
    undirected_rows: list[dict[str, Any]] = []

    for first in range(len(geometries)):
        minx1, miny1, maxx1, maxy1 = bounds[first]
        boundary1 = geometries[first].boundary
        for second in range(first + 1, len(geometries)):
            minx2, miny2, maxx2, maxy2 = bounds[second]
            if maxx1 < minx2 or maxx2 < minx1 or maxy1 < miny2 or maxy2 < miny1:
                continue
            try:
                shared = boundary1.intersection(geometries[second].boundary)
                shared_length = float(shared.length)
            except Exception as exc:
                raise Stage03Error(
                    f"Boundary intersection failed for nodes {first} and {second}."
                ) from exc
            if shared_length <= minimum_shared_boundary_m:
                continue
            dx = float(nodes.iloc[first]["centroid_x"]) - float(
                nodes.iloc[second]["centroid_x"]
            )
            dy = float(nodes.iloc[first]["centroid_y"]) - float(
                nodes.iloc[second]["centroid_y"]
            )
            centroid_distance = math.hypot(dx, dy)
            undirected_rows.append(
                {
                    "first_node_index": first,
                    "second_node_index": second,
                    "shared_boundary_m": shared_length,
                    "centroid_distance_m": centroid_distance,
                }
            )

    if not undirected_rows:
        raise Stage03Error("Polygon adjacency construction produced no edges.")

    directed_rows: list[dict[str, Any]] = []
    zone_ids = nodes["zone_id"].astype(str).tolist()
    for row in undirected_rows:
        for source, target in (
            (row["first_node_index"], row["second_node_index"]),
            (row["second_node_index"], row["first_node_index"]),
        ):
            directed_rows.append(
                {
                    "source_node_index": source,
                    "target_node_index": target,
                    "source_zone_id": zone_ids[source],
                    "target_zone_id": zone_ids[target],
                    "relation_name": "spatial_adjacency",
                    "stable_relation_id": 200,
                    "relation_index": 0,
                    "shared_boundary_m": row["shared_boundary_m"],
                    "centroid_distance_m": row["centroid_distance_m"],
                    "semantic_edge_weight": row["shared_boundary_m"],
                }
            )

    result = pd.DataFrame(directed_rows).sort_values(
        ["target_node_index", "source_node_index"], kind="stable"
    ).reset_index(drop=True)
    require_unique(
        result,
        ("source_node_index", "target_node_index"),
        "spatial_adjacency",
    )
    if bool((result["source_node_index"] == result["target_node_index"]).any()):
        raise Stage03Error("Spatial adjacency contains a self-loop.")
    return result


def build_centroid_knn(nodes: pd.DataFrame, *, k: int) -> pd.DataFrame:
    if k <= 0 or k >= len(nodes):
        raise Stage03Error(f"kNN k must be in [1, {len(nodes) - 1}], observed {k}.")
    coordinates = nodes[["centroid_x", "centroid_y"]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise Stage03Error("Node centroids contain non-finite values.")

    differences = coordinates[:, None, :] - coordinates[None, :, :]
    distances = np.sqrt(np.sum(differences * differences, axis=2))
    np.fill_diagonal(distances, np.inf)
    zone_ids = nodes["zone_id"].astype(str).tolist()

    rows: list[dict[str, Any]] = []
    # For each target, create incoming edges from its k closest source tracts.
    for target in range(len(nodes)):
        source_candidates = np.argsort(distances[target], kind="stable")[:k]
        for rank, source_value in enumerate(source_candidates, start=1):
            source = int(source_value)
            distance_m = float(distances[target, source])
            distance_km = distance_m / 1000.0
            rows.append(
                {
                    "source_node_index": source,
                    "target_node_index": target,
                    "source_zone_id": zone_ids[source],
                    "target_zone_id": zone_ids[target],
                    "relation_name": "centroid_knn",
                    "stable_relation_id": 110,
                    "relation_index": 0,
                    "neighbor_rank": rank,
                    "centroid_distance_m": distance_m,
                    "inverse_distance_weight": 1.0 / (1.0 + distance_km),
                    "semantic_edge_weight": 1.0 / (1.0 + distance_km),
                }
            )

    result = pd.DataFrame(rows).sort_values(
        ["target_node_index", "neighbor_rank", "source_node_index"],
        kind="stable",
    ).reset_index(drop=True)
    require_unique(result, ("source_node_index", "target_node_index"), "centroid_knn")
    incoming = result.groupby("target_node_index").size()
    if not bool((incoming == k).all()) or len(incoming) != len(nodes):
        raise Stage03Error("kNN graph does not provide exactly k incoming edges per node.")
    return result


def degree_preserving_randomize(
    base_edges: pd.DataFrame,
    *,
    node_zone_ids: Sequence[str],
    seed: int,
    swap_multiplier: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Randomize a reciprocal tract-adjacency graph without changing its degree
    sequence or directed representation.

    The real rook graph is an undirected topology serialized as two reciprocal
    directed edges. Randomizing the directed arcs independently would destroy
    reciprocity and confound topology with edge directionality. We therefore
    swap unique undirected edges and only then emit both directed orientations.
    """
    required = ("source_node_index", "target_node_index")
    require_columns(base_edges, required, "random placebo base edges")
    edge_array = base_edges[list(required)].to_numpy(dtype=np.int64).copy()
    directed_edge_count = len(edge_array)
    if directed_edge_count < 8:
        raise Stage03Error("Not enough adjacency edges to construct a placebo graph.")

    directed_pairs = {
        (int(source), int(target))
        for source, target in edge_array
    }
    if len(directed_pairs) != directed_edge_count:
        raise Stage03Error("Placebo base graph contains duplicate directed edges.")
    if any(source == target for source, target in directed_pairs):
        raise Stage03Error("Placebo base graph contains a self-loop.")

    undirected_pairs = {
        (min(source, target), max(source, target))
        for source, target in directed_pairs
    }
    if directed_edge_count != 2 * len(undirected_pairs):
        raise Stage03Error(
            "Placebo base graph must serialize every undirected edge as exactly "
            "two reciprocal directed edges."
        )
    for source, target in undirected_pairs:
        if (
            (source, target) not in directed_pairs
            or (target, source) not in directed_pairs
        ):
            raise Stage03Error(
                "Placebo base graph is not fully reciprocal."
            )

    rng = random.Random(seed)
    edges = sorted(undirected_pairs)
    edge_set = set(edges)
    undirected_edge_count = len(edges)
    requested_swaps = max(
        undirected_edge_count,
        swap_multiplier * undirected_edge_count,
    )
    maximum_attempts = max(10_000, requested_swaps * 100)
    achieved = 0
    attempts = 0

    while achieved < requested_swaps and attempts < maximum_attempts:
        attempts += 1
        first_index, second_index = rng.sample(
            range(undirected_edge_count),
            2,
        )
        first = edges[first_index]
        second = edges[second_index]
        a, b = first
        c, d = second

        # Standard simple-graph double-edge swaps require four distinct nodes.
        if len({a, b, c, d}) != 4:
            continue

        if rng.random() < 0.5:
            proposed = (
                tuple(sorted((a, c))),
                tuple(sorted((b, d))),
            )
        else:
            proposed = (
                tuple(sorted((a, d))),
                tuple(sorted((b, c))),
            )
        proposed_first, proposed_second = proposed

        if (
            proposed_first[0] == proposed_first[1]
            or proposed_second[0] == proposed_second[1]
            or proposed_first == proposed_second
        ):
            continue

        edge_set.remove(first)
        edge_set.remove(second)
        if (
            proposed_first in edge_set
            or proposed_second in edge_set
        ):
            edge_set.add(first)
            edge_set.add(second)
            continue

        edges[first_index] = proposed_first
        edges[second_index] = proposed_second
        edge_set.add(proposed_first)
        edge_set.add(proposed_second)
        achieved += 1

    minimum_acceptable = max(1, undirected_edge_count // 2)
    if achieved < minimum_acceptable:
        raise Stage03Error(
            f"Placebo randomization achieved only {achieved} valid "
            f"undirected swaps; minimum acceptable is {minimum_acceptable}."
        )

    zone_ids = [str(value) for value in node_zone_ids]
    if len(zone_ids) <= max(max(source, target) for source, target in edges):
        raise Stage03Error("Placebo node identity axis is shorter than edge indices.")

    rows: list[dict[str, Any]] = []
    for first, second in edges:
        for source, target in ((first, second), (second, first)):
            rows.append(
                {
                    "source_node_index": source,
                    "target_node_index": target,
                    "source_zone_id": zone_ids[source],
                    "target_zone_id": zone_ids[target],
                    "relation_name": "random_placebo",
                    "stable_relation_id": 100,
                    "relation_index": 0,
                    "semantic_edge_weight": 1.0,
                }
            )

    result = pd.DataFrame(rows).sort_values(
        ["target_node_index", "source_node_index"],
        kind="stable",
    ).reset_index(drop=True)
    require_unique(result, required, "random_placebo")
    if bool((result["source_node_index"] == result["target_node_index"]).any()):
        raise Stage03Error("Random placebo contains a self-loop.")

    randomized_pairs = set(
        zip(
            result["source_node_index"].astype(int),
            result["target_node_index"].astype(int),
        )
    )
    reciprocal_count = sum(
        (target, source) in randomized_pairs
        for source, target in randomized_pairs
    )
    if reciprocal_count != len(randomized_pairs):
        raise Stage03Error(
            "Random placebo lost reciprocal directed-edge representation."
        )

    original_pairs = set(directed_pairs)
    overlap = len(original_pairs & randomized_pairs)

    original_out = base_edges.groupby("source_node_index").size().sort_index()
    random_out = result.groupby("source_node_index").size().sort_index()
    original_in = base_edges.groupby("target_node_index").size().sort_index()
    random_in = result.groupby("target_node_index").size().sort_index()
    if not original_out.equals(random_out) or not original_in.equals(random_in):
        raise Stage03Error(
            "Placebo randomization did not preserve the reciprocal graph degree "
            "sequence."
        )

    diagnostics = {
        "seed": seed,
        "requested_swaps": requested_swaps,
        "achieved_swaps": achieved,
        "attempts": attempts,
        "edge_count": len(result),
        "undirected_edge_count": undirected_edge_count,
        "original_edge_overlap_count": overlap,
        "original_edge_overlap_fraction": overlap / len(result),
        "reciprocal_directed_edge_count": reciprocal_count,
        "reciprocal_directed_edge_fraction": reciprocal_count / len(result),
        "undirected_degree_preserved": True,
        "in_degree_preserved": True,
        "out_degree_preserved": True,
    }
    return result, diagnostics


def relation_stats(frame: pd.DataFrame, *, node_count: int) -> dict[str, Any]:
    source = frame["source_node_index"].to_numpy(dtype=np.int64)
    target = frame["target_node_index"].to_numpy(dtype=np.int64)
    in_degree = np.bincount(target, minlength=node_count)
    out_degree = np.bincount(source, minlength=node_count)
    return {
        "edge_count_directed": int(len(frame)),
        "self_loop_count": int(np.sum(source == target)),
        "unique_pair_count": int(len(set(zip(source.tolist(), target.tolist())))),
        "nodes_with_zero_in_degree": int(np.sum(in_degree == 0)),
        "nodes_with_zero_out_degree": int(np.sum(out_degree == 0)),
        "in_degree_min": int(in_degree.min()),
        "in_degree_mean": float(in_degree.mean()),
        "in_degree_max": int(in_degree.max()),
        "out_degree_min": int(out_degree.min()),
        "out_degree_mean": float(out_degree.mean()),
        "out_degree_max": int(out_degree.max()),
    }


# =============================================================================
# Main build
# =============================================================================


def build_graph_index(
    ordered_supervision: pd.DataFrame,
    months: Sequence[pd.Period],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for graph_index, target_month in enumerate(months):
        part = ordered_supervision.loc[
            ordered_supervision["graph_index"] == graph_index
        ]
        first = part.iloc[0]
        origin = first["origin_period_obj"]
        cutoff = first["cutoff_period_obj"]
        if cutoff > origin:
            raise Stage03Error(
                f"Graph {graph_index}: history cutoff occurs after origin."
            )
        if target_month < origin:
            raise Stage03Error(
                f"Graph {graph_index}: target month precedes prediction origin."
            )
        rows.append(
            {
                "graph_index": graph_index,
                "target_period_month": str(target_month),
                "prediction_origin_period_month": str(origin),
                "history_cutoff_period_month": str(cutoff),
                "forecast_horizon_months": int(first["forecast_horizon_months"]),
                "temporal_split": str(first["temporal_split"]),
                "origin_time_utc": period_start_iso(origin),
                "feature_availability_cutoff_utc": period_start_iso(origin),
                "history_end_time_utc": period_end_iso(cutoff),
                "target_start_time_utc": target_start_iso(target_month),
                "target_end_time_utc": period_end_iso(target_month),
                "hazard_name": HAZARD_NAME,
                "stable_hazard_id": STABLE_HAZARD_ID,
                "target_name": TARGET_NAME,
                "target_horizon": TARGET_HORIZON,
                "node_count": EXPECTED_TRACTS,
                "packed_node_offset": graph_index * EXPECTED_TRACTS,
            }
        )
    return pd.DataFrame(rows)


def create_feature_contract(
    axes: Mapping[str, tuple[str, ...]],
    current_transform: FittedTransform,
    history_transform: FittedTransform,
    history_training_constant_features: Sequence[str],
) -> dict[str, Any]:
    raw_current = axes["current_raw"]
    model_current = tuple(f"value__{name}" for name in raw_current) + tuple(
        f"observed__{name}" for name in raw_current
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "current_node_features": {
            "static_feature_count": len(axes["static"]),
            "snapshot_feature_count": len(axes["snapshot"]),
            "raw_value_feature_count": len(raw_current),
            "observation_indicator_count": len(raw_current),
            "model_feature_count": len(model_current),
            "raw_feature_names": list(raw_current),
            "model_feature_names": list(model_current),
            "layout": "standardized_values_then_float_observation_indicators",
            "missing_value_policy": "training_median_then_zscore_with_indicator",
            "training_fit_fingerprint": json_fingerprint(
                {
                    "names": list(current_transform.feature_names),
                    "median": safe_float_list(current_transform.median),
                    "mean": safe_float_list(current_transform.mean),
                    "scale": safe_float_list(current_transform.scale),
                }
            ),
        },
        "history_features": {
            "feature_count": len(axes["history"]),
            "feature_names": list(axes["history"]),
            "missing_value_policy": "training_median_then_zscore_with_explicit_feature_mask",
            "padding_policy": "left_padding_with_exact_zero_values_and_false_masks",
            "training_constant_feature_policy": (
                "channels with zero or near-zero variance in training are "
                "neutralized to exactly zero for every split"
            ),
            "training_constant_features": list(
                history_training_constant_features
            ),
            "training_fit_fingerprint": json_fingerprint(
                {
                    "names": list(history_transform.feature_names),
                    "median": safe_float_list(history_transform.median),
                    "mean": safe_float_list(history_transform.mean),
                    "scale": safe_float_list(history_transform.scale),
                }
            ),
        },
        "target": {
            "target_names": [TARGET_NAME],
            "target_horizons": [TARGET_HORIZON],
            "stored_transform": "none",
            "dtype": "float32",
        },
        "scientific_scope": {
            "hazard_name": HAZARD_NAME,
            "stable_hazard_id": STABLE_HAZARD_ID,
            "interpretation": (
                "proxy supervised task for next-month municipal water/drainage "
                "reporting burden; not direct physical flood occurrence"
            ),
        },
    }


def build_stage03(args: argparse.Namespace) -> tuple[Path, Path, dict[str, Any]]:
    repo_root = args.repo_root.resolve()
    stage2_root = resolve_stage2_path(repo_root, args.stage2_dir)
    output_root = (
        args.output_dir
        if args.output_dir.is_absolute()
        else repo_root / args.output_dir
    ).resolve()
    archive_path = output_root.parent / f"{output_root.name}_bundle.tar.gz"

    stage2_audit, stage2_schema = verify_stage2_outputs(stage2_root)
    tables = read_stage2_tables(stage2_root)
    axes = infer_feature_axes(tables)
    nodes = canonicalize_node_order(tables)
    supervision, months = canonicalize_supervision(tables["supervision"], nodes)
    graph_index = build_graph_index(supervision, months)

    # Align static and snapshot tables to canonical graph-major/node-major order.
    static = align_tract_table(tables["static"], nodes, label="static")
    static_mask = align_tract_table(
        tables["static_mask"], nodes, label="static_mask"
    )
    snapshot = align_example_table(
        tables["snapshot"], supervision, label="snapshot_asof"
    )
    snapshot_mask = align_example_table(
        tables["snapshot_mask"], supervision, label="snapshot_asof_mask"
    )

    graph_count = len(months)
    raw_static = static[list(axes["static"])].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    mask_static = static_mask[list(axes["static"])].astype(bool).to_numpy(copy=True)
    mask_static &= np.isfinite(raw_static)

    raw_snapshot_flat = snapshot[list(axes["snapshot"])].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    mask_snapshot_flat = snapshot_mask[list(axes["snapshot"])].astype(bool).to_numpy(copy=True)
    mask_snapshot_flat &= np.isfinite(raw_snapshot_flat)
    raw_snapshot = raw_snapshot_flat.reshape(
        graph_count, EXPECTED_TRACTS, len(axes["snapshot"])
    )
    mask_snapshot = mask_snapshot_flat.reshape(raw_snapshot.shape)

    repeated_static = np.broadcast_to(
        raw_static[None, :, :],
        (graph_count, EXPECTED_TRACTS, len(axes["static"])),
    )
    repeated_static_mask = np.broadcast_to(
        mask_static[None, :, :], repeated_static.shape
    )
    raw_current = np.concatenate((repeated_static, raw_snapshot), axis=-1)
    current_observed_mask = np.concatenate(
        (repeated_static_mask, mask_snapshot), axis=-1
    )

    # History arrays retain all 53 graph months. The cold-start month is marked
    # in graph_sample_index and excluded from the default model-eligible subset.
    history_raw, history_timestep_mask, history_feature_mask, history_time_index, history_eligibility = build_history_arrays(
        history=tables["history"],
        history_mask=tables["history_mask"],
        nodes=nodes,
        graph_index=graph_index,
        history_features=axes["history"],
        history_length=args.history_length,
    )
    graph_index = graph_index.merge(
        history_eligibility, on="graph_index", how="left", validate="one_to_one"
    )
    graph_index["history_end_time_utc"] = graph_index[
        "history_end_time_utc_actual"
    ]
    graph_index = graph_index.drop(columns=["history_end_time_utc_actual"])
    graph_index["model_eligible"] = graph_index["has_nonempty_history"].astype(bool)
    graph_index["default_training_eligible"] = (
        graph_index["model_eligible"]
        & graph_index["temporal_split"].eq("train")
    )

    if not bool(graph_index["default_training_eligible"].any()):
        raise Stage03Error("No model-eligible training graphs remain.")

    train_graph_mask = graph_index["default_training_eligible"].to_numpy(dtype=bool)
    current_transform = fit_transform_parameters(
        raw_current[train_graph_mask],
        current_observed_mask[train_graph_mask],
        axes["current_raw"],
        label="current node preprocessing",
    )
    current_values_standardized = current_transform.transform(
        raw_current, current_observed_mask
    )
    current_model_values = np.concatenate(
        (
            current_values_standardized,
            current_observed_mask.astype(np.float32),
        ),
        axis=-1,
    ).astype(np.float32, copy=False)

    # Fit history preprocessing on unique source rows that were available by the
    # latest training origin/cutoff, rather than on duplicated sliding-window
    # occurrences.
    latest_train_origin = max(
        period(value, label="latest train origin")
        for value in graph_index.loc[
            graph_index["default_training_eligible"],
            "prediction_origin_period_month",
        ]
    )
    latest_train_cutoff = max(
        period(value, label="latest train cutoff")
        for value in graph_index.loc[
            graph_index["default_training_eligible"],
            "history_cutoff_period_month",
        ]
    )
    history_unique = tables["history"].copy()
    history_unique_mask = tables["history_mask"].copy()
    history_unique["period_obj"] = history_unique["period_month"].map(
        lambda value: period(value, label="history fit period")
    )
    history_unique["available_obj"] = history_unique[
        "available_from_period_month"
    ].map(lambda value: period(value, label="history fit availability"))
    fit_key_mask = (
        history_unique["period_obj"].le(latest_train_cutoff)
        & history_unique["available_obj"].le(latest_train_origin)
    )
    history_fit_rows = history_unique.loc[fit_key_mask].copy()
    fit_keys = set(
        zip(
            history_fit_rows["zone_id"].astype(str),
            history_fit_rows["period_month"].astype(str),
        )
    )
    history_unique_mask["fit_key"] = list(
        zip(
            history_unique_mask["zone_id"].astype(str),
            history_unique_mask["period_month"].astype(str),
        )
    )
    history_fit_mask_rows = history_unique_mask.loc[
        history_unique_mask["fit_key"].isin(fit_keys)
    ]
    history_fit_mask_rows = history_fit_mask_rows.set_index(
        [history_fit_mask_rows["zone_id"].astype(str), history_fit_mask_rows["period_month"].astype(str)]
    )
    history_fit_rows = history_fit_rows.set_index(
        [history_fit_rows["zone_id"].astype(str), history_fit_rows["period_month"].astype(str)]
    )
    history_fit_mask_rows = history_fit_mask_rows.loc[history_fit_rows.index]

    history_fit_values = history_fit_rows[list(axes["history"])].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    history_fit_observed = history_fit_mask_rows[list(axes["history"])].astype(bool).to_numpy(copy=True)
    history_fit_observed &= np.isfinite(history_fit_values)
    history_transform = fit_transform_parameters(
        history_fit_values,
        history_fit_observed,
        axes["history"],
        label="history preprocessing",
    )
    history_model_values = history_transform.transform(
        history_raw,
        history_feature_mask,
    )
    history_training_constant_indices = np.flatnonzero(
        history_transform.scale_was_replaced
    )
    history_training_constant_features = tuple(
        axes["history"][int(index)]
        for index in history_training_constant_indices
    )
    if history_training_constant_indices.size:
        # A channel that is constant throughout training has no learnable input
        # response. Allowing later nonzero values through would activate random,
        # never-trained input weights. Keep the source feature in the audited
        # axis, but neutralize its model-facing value in every split.
        history_model_values[
            ...,
            history_training_constant_indices,
        ] = 0.0

    # Canonical padding must remain exactly zero after transformation.
    padding_mask = ~history_timestep_mask[..., None]
    history_model_values[np.broadcast_to(padding_mask, history_model_values.shape)] = 0.0
    history_feature_mask[np.broadcast_to(padding_mask, history_feature_mask.shape)] = False

    # Targets and masks.
    target = tables["target"].copy()
    require_columns(target, ("zone_id", "period_month", TARGET_NAME), "target")
    require_unique(target, ("zone_id", "period_month"), "target")
    target_lookup = target.set_index(
        [target["zone_id"].astype(str), target["period_month"].astype(str)]
    )
    target_keys = list(
        zip(
            supervision["zone_id"].astype(str),
            supervision["target_period_month"].astype(str),
        )
    )
    missing_target_keys = [key for key in target_keys if key not in target_lookup.index]
    if missing_target_keys:
        raise Stage03Error(f"Missing target keys: {missing_target_keys[:20]}")
    target_aligned = target_lookup.loc[target_keys]
    target_values_flat = pd.to_numeric(
        target_aligned[TARGET_NAME], errors="coerce"
    ).to_numpy(dtype=np.float64)
    target_mask_flat = np.isfinite(target_values_flat)
    if not bool(target_mask_flat.all()):
        raise Stage03Error("Stage 02 target contains missing or non-finite values.")
    if bool((target_values_flat < 0).any()):
        raise Stage03Error("Target contains negative counts.")
    targets = target_values_flat.reshape(graph_count, EXPECTED_TRACTS, 1).astype(np.float32)
    target_mask = target_mask_flat.reshape(graph_count, EXPECTED_TRACTS, 1)

    # Node and relation artifacts.
    geometry_values = load_geometries(tables["geometries"], nodes)
    spatial_adjacency = build_spatial_adjacency(
        geometry_values,
        nodes,
        minimum_shared_boundary_m=args.minimum_shared_boundary_m,
    )
    centroid_knn = build_centroid_knn(nodes, k=args.knn_k)
    random_placebo, random_diagnostics = degree_preserving_randomize(
        spatial_adjacency,
        node_zone_ids=nodes["zone_id"].astype(str).tolist(),
        seed=args.random_seed,
        swap_multiplier=args.random_swap_multiplier,
    )

    relation_frames = {
        "random_placebo": random_placebo,
        "centroid_knn": centroid_knn,
        "spatial_adjacency": spatial_adjacency,
    }
    relation_statistics = {
        name: relation_stats(frame, node_count=EXPECTED_TRACTS)
        for name, frame in relation_frames.items()
    }

    # Build in a temporary sibling and atomically replace the final directory.
    output_root.parent.mkdir(parents=True, exist_ok=True)
    build_root = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.stage03-building-",
            dir=output_root.parent,
        )
    )

    try:
        # Graph/node indices.
        node_index = nodes[list(IDENTITY_COLUMNS)].copy()
        node_index["internal_node_index"] = np.arange(EXPECTED_TRACTS, dtype=np.int64)
        node_index["node_type"] = NODE_TYPE
        node_index["node_type_id"] = NODE_TYPE_ID
        node_index = node_index[
            [
                "internal_node_index",
                *IDENTITY_COLUMNS,
                "node_type",
                "node_type_id",
            ]
        ]
        node_index_path = build_root / "indices/node_index.parquet"
        node_index_path.parent.mkdir(parents=True, exist_ok=True)
        node_index.to_parquet(node_index_path, index=False)

        graph_index_path = build_root / "indices/graph_sample_index.parquet"
        graph_index.to_parquet(graph_index_path, index=False)
        history_time_path = build_root / "indices/history_time_index.parquet"
        history_time_index.to_parquet(history_time_path, index=False)

        # Tensor arrays.
        save_npy(build_root / "features/current_node_values.npy", current_model_values)
        save_npy(
            build_root / "features/current_node_observed_mask.npy",
            current_observed_mask.astype(bool),
        )
        save_npy(build_root / "history/history_values.npy", history_model_values)
        save_npy(
            build_root / "history/history_timestep_mask.npy",
            history_timestep_mask.astype(bool),
        )
        save_npy(
            build_root / "history/history_feature_observed_mask.npy",
            history_feature_mask.astype(bool),
        )
        save_npy(build_root / "targets/targets.npy", targets)
        save_npy(build_root / "targets/target_mask.npy", target_mask.astype(bool))

        # Relations.
        for name, frame in relation_frames.items():
            relation_path = build_root / f"relations/{name}.parquet"
            relation_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(relation_path, index=False)

        relation_variants = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "node_count_per_graph": EXPECTED_TRACTS,
            "packing_rule": (
                "For graph b, add b * node_count_per_graph to source and target "
                "base-node indices."
            ),
            "variants": {
                "no_edge": {
                    "message_passing_enabled": False,
                    "edge_table": None,
                    "compiled_relation_names": ["spatial_adjacency"],
                    "note": (
                        "No-edge is an execution/topology mode, not a registered "
                        "edge relation. A non-empty matched compiled registry is "
                        "retained for CompleteModelInputs compatibility."
                    ),
                },
                **{
                    name: {
                        "message_passing_enabled": True,
                        "edge_table": f"relations/{name}.parquet",
                        "compiled_relation_names": [name],
                        "relation_index": 0,
                        **RELATION_IDENTITIES[name],
                        "statistics": relation_statistics[name],
                    }
                    for name in relation_frames
                },
            },
            "random_placebo_diagnostics": random_diagnostics,
        }
        write_json(build_root / "relations/relation_variants.json", relation_variants)

        # Preprocessing contracts.
        preprocessing_rows = transform_rows(
            current_transform, family="current_node"
        ) + transform_rows(history_transform, family="history")
        preprocessing_stats_path = build_root / "preprocessing/training_statistics.csv"
        write_csv(
            preprocessing_stats_path,
            preprocessing_rows,
            (
                "feature_family",
                "feature_index",
                "feature_name",
                "training_observed_count",
                "imputation_median",
                "scaling_mean_after_imputation",
                "scaling_std_after_imputation",
                "std_replaced_with_one",
            ),
        )

        feature_contract = create_feature_contract(
            axes,
            current_transform,
            history_transform,
            history_training_constant_features,
        )
        write_json(build_root / "metadata/feature_contract.json", feature_contract)

        preprocessing_contract = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "fit_scope": {
                "current_node": (
                    "all node rows from model-eligible temporal training graphs"
                ),
                "history": (
                    "unique raw history rows whose period and availability are "
                    "within the latest model-eligible training origin/cutoff"
                ),
                "latest_training_origin_month": str(latest_train_origin),
                "latest_training_history_cutoff_month": str(latest_train_cutoff),
            },
            "imputation": "per-feature median fitted on observed training values",
            "scaling": (
                "per-feature population standard deviation after median imputation; "
                "nonpositive/near-zero standard deviations replaced by 1"
            ),
            "current_missingness": (
                "observation indicators appended after standardized value channels"
            ),
            "history_missingness": (
                "feature_observed_mask preserves pre-imputation status"
            ),
            "history_training_constant_policy": (
                "zero/near-zero-variance training channels are neutralized to "
                "exactly zero for every split so validation/test values cannot "
                "activate never-trained input weights"
            ),
            "history_training_constant_features": list(
                history_training_constant_features
            ),
            "history_padding": (
                "left padded; padded values exactly 0; timestep and feature masks false"
            ),
            "statistics_table": "preprocessing/training_statistics.csv",
        }
        write_json(
            build_root / "preprocessing/preprocessing_contract.json",
            preprocessing_contract,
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
                "node_features_source": "features/current_node_values.npy",
                "node_feature_shape": [
                    graph_count,
                    EXPECTED_TRACTS,
                    current_model_values.shape[-1],
                ],
                "node_type": NODE_TYPE,
                "node_type_id": NODE_TYPE_ID,
            },
            "history_contract": {
                "values_source": "history/history_values.npy",
                "timestep_mask_source": "history/history_timestep_mask.npy",
                "feature_mask_source": (
                    "history/history_feature_observed_mask.npy"
                ),
                "shape": [
                    graph_count,
                    EXPECTED_TRACTS,
                    args.history_length,
                    len(axes["history"]),
                ],
                "padding_direction": "left",
                "missing_value_policy": "finite_placeholder_with_mask",
                "training_constant_features_neutralized": list(
                    history_training_constant_features
                ),
                "zero_history_policy": (
                    "exclude graphs where model_eligible is false by default; "
                    "an explicit cold-start adapter policy may retain them"
                ),
            },
            "hazard_contract": {
                "hazard_name": HAZARD_NAME,
                "stable_hazard_id": STABLE_HAZARD_ID,
                "scope": "graph",
                "query_alignment": "node aligned through node_batch_index",
                "month_context_source": "prediction_origin_period_month",
                "forecast_horizon_steps": 1,
            },
            "target_contract": {
                "values_source": "targets/targets.npy",
                "mask_source": "targets/target_mask.npy",
                "target_names": [TARGET_NAME],
                "target_horizons": [TARGET_HORIZON],
            },
            "relation_capability_note": (
                "The current V2 package may still declare candidate relations "
                "unimplemented. Enable a relation only after the runtime adapter, "
                "endpoint validation, and forward/backward integration tests pass."
            ),
        }
        write_json(build_root / "metadata/runtime_adapter_contract.json", runtime_contract)

        source_provenance = {
            "stage02_root": str(stage2_root),
            "stage02_audit_relative_path": AUDIT_INPUT,
            "stage02_audit_sha256": sha256_file(stage2_root / AUDIT_INPUT),
            "stage02_schema_sha256": sha256_file(stage2_root / SCHEMA_INPUT),
            "stage02_script": stage2_audit.get("script"),
            "stage02_profile": stage2_audit.get("profile"),
            "stage02_parameters": stage2_audit.get("parameters"),
        }
        write_json(build_root / "metadata/source_provenance.json", source_provenance)

        # Preliminary manifest records. Audit/report/manifest are written after
        # data artifacts so their hashes describe finalized bytes.
        data_paths = sorted(
            path
            for path in build_root.rglob("*")
            if path.is_file()
            and path.name
            not in {
                "dataset_manifest.json",
                "training_input_audit.json",
                "training_input_report.md",
            }
        )
        artifact_records = [output_record(build_root, path) for path in data_paths]

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "source_profile_name": SOURCE_PROFILE_NAME,
            "generated_at_utc": utc_now_iso(),
            "dimensions": {
                "graph_count_all": graph_count,
                "graph_count_model_eligible": int(graph_index["model_eligible"].sum()),
                "graph_count_train_eligible": int(
                    graph_index["default_training_eligible"].sum()
                ),
                "node_count_per_graph": EXPECTED_TRACTS,
                "current_raw_feature_count": len(axes["current_raw"]),
                "current_model_feature_count": int(current_model_values.shape[-1]),
                "history_length": args.history_length,
                "history_feature_count": len(axes["history"]),
                "target_count": 1,
            },
            "tensor_shapes": {
                "current_node_values": list(current_model_values.shape),
                "current_node_observed_mask": list(current_observed_mask.shape),
                "history_values": list(history_model_values.shape),
                "history_timestep_mask": list(history_timestep_mask.shape),
                "history_feature_observed_mask": list(history_feature_mask.shape),
                "targets": list(targets.shape),
                "target_mask": list(target_mask.shape),
            },
            "relations": relation_variants,
            "artifacts": artifact_records,
        }
        manifest_path = build_root / "metadata/dataset_manifest.json"
        write_json(manifest_path, manifest)

        report_lines = [
            f"# Stage 03 — {PROFILE_NAME}",
            "",
            "## Status",
            "",
            "PASS",
            "",
            "## Scope",
            "",
            f"- Source release: `{SOURCE_PROFILE_NAME}`",
            f"- Graph months preserved: {graph_count}",
            f"- Model-eligible graph months: {int(graph_index['model_eligible'].sum())}",
            f"- Default train-eligible graph months: {int(graph_index['default_training_eligible'].sum())}",
            f"- Nodes per graph: {EXPECTED_TRACTS}",
            f"- Current raw features: {len(axes['current_raw'])}",
            f"- Current model channels: {current_model_values.shape[-1]}",
            f"- History: {args.history_length} × {len(axes['history'])}",
            f"- Target: `{TARGET_NAME}` / `{TARGET_HORIZON}`",
            f"- Hazard interpretation: `{HAZARD_NAME}` (stable ID {STABLE_HAZARD_ID})",
            "",
            "## Relations",
            "",
        ]
        for relation_name in ("random_placebo", "centroid_knn", "spatial_adjacency"):
            stats = relation_statistics[relation_name]
            report_lines.append(
                f"- `{relation_name}`: {stats['edge_count_directed']} directed edges; "
                f"in-degree {stats['in_degree_min']}–{stats['in_degree_max']}"
                + (
                    "; reciprocal by construction"
                    if relation_name == "random_placebo"
                    else ""
                )
            )
        report_lines.extend(
            [
                "",
                "## Temporal policy",
                "",
                "The first source month has no prior observable history and is preserved "
                "with `model_eligible = false`. All other graph months use only history "
                "whose source and availability dates are no later than the prediction origin.",
                "",
                "## Preprocessing policy",
                "",
                "Current and historical numerical transforms are fitted on training-only "
                "information. Missingness is retained through current observation indicators "
                "and the historical feature mask. Padded history values are exactly zero. "
                "Training-constant history channels are neutralized across every split: "
                f"{list(history_training_constant_features)}.",
                "",
                "## Runtime boundary",
                "",
                "This release is a neutral graph pack. It does not serialize live V2 schema "
                "objects or modify model capability declarations. The next adapter stage must "
                "construct and validate `CompleteModelInputs` and execute a real forward/backward "
                "smoke test before relation names are marked implemented for training.",
                "",
            ]
        )
        report_path = build_root / "metadata/training_input_report.md"
        report_path.write_text("\n".join(report_lines), encoding="utf-8")

        audit_payload = {
            "schema_version": SCHEMA_VERSION,
            "status": "PASS",
            "generated_at_utc": utc_now_iso(),
            "script": {
                "name": Path(__file__).name,
                "version": SCRIPT_VERSION,
                "sha256": sha256_file(Path(__file__).resolve()),
                "python_version": platform.python_version(),
                "pandas_version": pd.__version__,
                "numpy_version": np.__version__,
                "pyarrow_version": getattr(pyarrow, "__version__", None),
                "shapely_version": getattr(shapely, "__version__", None),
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
                "knn_k": args.knn_k,
                "random_seed": args.random_seed,
                "random_swap_multiplier": args.random_swap_multiplier,
                "minimum_shared_boundary_m": args.minimum_shared_boundary_m,
            },
            "validation": {
                "stage02_hashes_verified": True,
                "exact_484_node_order": True,
                "graph_major_node_major_alignment": True,
                "target_separate_from_features": True,
                "training_only_preprocessing": True,
                "finite_current_values": bool(np.isfinite(current_model_values).all()),
                "finite_history_values": bool(np.isfinite(history_model_values).all()),
                "canonical_zero_history_padding": bool(
                    np.all(
                        history_model_values[
                            np.broadcast_to(
                                (~history_timestep_mask)[..., None],
                                history_model_values.shape,
                            )
                        ]
                        == 0.0
                    )
                ),
                "relation_self_loop_counts": {
                    name: stats["self_loop_count"]
                    for name, stats in relation_statistics.items()
                },
                "placebo_degree_preserved": True,
                "placebo_reciprocal_representation_preserved": bool(
                    random_diagnostics[
                        "reciprocal_directed_edge_fraction"
                    ]
                    == 1.0
                ),
                "history_training_constant_features_neutralized": list(
                    history_training_constant_features
                ),
                "cold_start_graph_count": int((~graph_index["model_eligible"]).sum()),
            },
            "counts": manifest["dimensions"],
            "relation_statistics": relation_statistics,
            "random_placebo_diagnostics": random_diagnostics,
            "source_provenance": source_provenance,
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
        audit_path = build_root / "metadata/training_input_audit.json"
        write_json(audit_path, audit_payload)

        # Internal final verification before atomic replacement.
        for relpath, record in audit_payload["outputs"].items():
            path = build_root / relpath
            if not path.is_file():
                raise Stage03Error(f"Audit output is missing before finalize: {relpath}")
            if sha256_file(path) != record["sha256"]:
                raise Stage03Error(f"Audit output hash changed before finalize: {relpath}")

        previous_root: Path | None = None
        if output_root.exists():
            previous_root = output_root.parent / f".{output_root.name}.previous-{os.getpid()}"
            if previous_root.exists():
                shutil.rmtree(previous_root)
            output_root.rename(previous_root)
        try:
            build_root.rename(output_root)
        except Exception:
            if previous_root is not None and previous_root.exists() and not output_root.exists():
                previous_root.rename(output_root)
            raise
        if previous_root is not None and previous_root.exists():
            shutil.rmtree(previous_root)

        # Verify durable paths after rename.
        final_audit = json.loads(
            (output_root / "metadata/training_input_audit.json").read_text(
                encoding="utf-8"
            )
        )
        for relpath, record in final_audit["outputs"].items():
            path = output_root / relpath
            if not path.is_file():
                raise Stage03Error(f"Finalized output is missing: {path}")
            if sha256_file(path) != record["sha256"]:
                raise Stage03Error(f"Finalized output hash mismatch: {path}")

        if archive_path.exists():
            archive_path.unlink()
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output_root, arcname=output_root.name)

        return output_root, archive_path, final_audit
    except Exception:
        if build_root.exists():
            shutil.rmtree(build_root, ignore_errors=True)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the audited tract-only V2 UGNN training-input pack from the "
            "frozen Stage 02 present_prediction_v0 release."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root. Defaults to the current working directory.",
    )
    parser.add_argument(
        "--stage2-dir",
        type=Path,
        default=Path(
            "data/ville_ai_unified_484_v0_ugnnv2/materialized/present_prediction_v0"
        ),
        help="Stage 02 release directory, absolute or relative to --repo-root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
            "v2_pluvial_drainage_graph_v0"
        ),
        help="Stage 03 output directory, absolute or relative to --repo-root.",
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=12,
        help="Trailing monthly history length. Default: 12.",
    )
    parser.add_argument(
        "--knn-k",
        type=int,
        default=8,
        help="Incoming centroid-neighbour count per tract. Default: 8.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=20260710,
        help="Deterministic random-placebo seed.",
    )
    parser.add_argument(
        "--random-swap-multiplier",
        type=int,
        default=20,
        help="Requested degree-preserving swaps per adjacency edge. Default: 20.",
    )
    parser.add_argument(
        "--minimum-shared-boundary-m",
        type=float,
        default=0.01,
        help="Minimum boundary length for rook adjacency. Default: 0.01 m.",
    )
    args = parser.parse_args(argv)

    if args.history_length <= 0:
        parser.error("--history-length must be positive.")
    if args.knn_k <= 0:
        parser.error("--knn-k must be positive.")
    if args.random_seed < 0:
        parser.error("--random-seed must be nonnegative.")
    if args.random_swap_multiplier <= 0:
        parser.error("--random-swap-multiplier must be positive.")
    if args.minimum_shared_boundary_m < 0:
        parser.error("--minimum-shared-boundary-m must be nonnegative.")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        output_root, archive_path, audit = build_stage03(args)
    except Stage03Error as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"FAIL: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        raise

    counts = audit["counts"]
    print(
        "PASS: built v2_pluvial_drainage_graph_v0 with "
        f"{counts['graph_count_all']} graph months, "
        f"{counts['graph_count_model_eligible']} model-eligible months, and "
        f"{counts['node_count_per_graph']} tracts per graph."
    )
    print(
        "Current features: "
        f"{counts['current_raw_feature_count']} raw -> "
        f"{counts['current_model_feature_count']} model channels"
    )
    print(
        "History:         "
        f"{counts['history_length']} months x "
        f"{counts['history_feature_count']} features"
    )
    print(f"Audit:   {output_root / 'metadata/training_input_audit.json'}")
    print(f"Archive: {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
