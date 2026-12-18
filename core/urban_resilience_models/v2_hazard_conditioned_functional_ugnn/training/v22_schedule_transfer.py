"""Frozen G2.2 five-seed paired schedule-transfer experiment utilities.

This module extends only the control flow already validated by Stage 05c. It
never constructs a test loader, evaluates test data, selects a final policy,
or launches later experiments.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from . import v22_schedule_smoke as smoke

ARCHITECTURE_CONFIG_HASH = smoke.ARCHITECTURE_CONFIG_HASH
E007B_POLICY_CORE_SHA256 = smoke.E007B_POLICY_CORE_SHA256
SEEDS = (42, 43, 44, 45, 46)
ARMS = smoke.SMOKE_ARMS
EPOCHS = tuple(range(10))
PREFIX_EPOCHS = (0, 1, 2)
BRANCH_EPOCH = 3
TRAIN_GRAPH_COUNT = 36
VALIDATION_GRAPH_COUNT = 8
EXPECTED_BATCHES_PER_EPOCH = 18
GRAPH_BATCH_SIZE = 2
TIER2_LANDMARK_EPOCHS = (2, 3, 6, 9)
OBJECTIVES = smoke.OBJECTIVES
OBJECTIVE_WEIGHTS = smoke.OBJECTIVE_WEIGHTS


@dataclass(frozen=True, slots=True)
class ScheduleTransferExperimentConfig:
    schema_version: str = "1.0.0"
    experiment_name: str = "g22_schedule_transfer_v0"
    architecture_config_hash: str = ARCHITECTURE_CONFIG_HASH
    e007b_policy_core_sha256: str = E007B_POLICY_CORE_SHA256
    seeds: tuple[int, ...] = SEEDS
    arms: tuple[str, ...] = ARMS
    epochs: tuple[int, ...] = EPOCHS
    shared_prefix_epochs: tuple[int, ...] = PREFIX_EPOCHS
    branch_epoch: int = BRANCH_EPOCH
    batches_per_epoch: int = EXPECTED_BATCHES_PER_EPOCH
    graph_batch_size: int = GRAPH_BATCH_SIZE
    current_view: str = "g22_current_full"
    history_view: str = "full_311_era5_overflow"
    relation_view: str = "full_multi_relation"
    relation_names: tuple[str, ...] = (
        "spatial_adjacency",
        "d8_surface_flow",
        "shared_cuvette",
    )
    stable_relation_ids: tuple[int, ...] = (200, 210, 220)
    optimizer_name: str = "adamw"
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1.0e-8
    gradient_clip_norm: float = 1.0
    tier1_every_epoch: bool = True
    tier2_landmark_epochs: tuple[int, ...] = TIER2_LANDMARK_EPOCHS
    validation_batch_size_graphs: int = 2

    def validate(self) -> None:
        if self.architecture_config_hash != ARCHITECTURE_CONFIG_HASH:
            raise ValueError("Frozen Stage 05a architecture hash changed.")
        if self.e007b_policy_core_sha256 != E007B_POLICY_CORE_SHA256:
            raise ValueError("Frozen E007B policy-core hash changed.")
        if self.seeds != SEEDS or self.arms != ARMS:
            raise ValueError("Frozen seed or arm registry changed.")
        if self.epochs != EPOCHS:
            raise ValueError("The full experiment is frozen to epochs 0 through 9.")
        if self.shared_prefix_epochs != PREFIX_EPOCHS or self.branch_epoch != 3:
            raise ValueError("The shared-prefix boundary changed.")
        if self.batches_per_epoch != EXPECTED_BATCHES_PER_EPOCH:
            raise ValueError("The full experiment requires 18 batches per epoch.")
        if self.graph_batch_size != 2 or self.validation_batch_size_graphs != 2:
            raise ValueError("Training and validation graph batch size are frozen at two.")
        if self.current_view != "g22_current_full":
            raise ValueError("Unexpected current view.")
        if self.history_view != "full_311_era5_overflow":
            raise ValueError("Unexpected history view.")
        if self.relation_view != "full_multi_relation":
            raise ValueError("Unexpected relation view.")
        if self.relation_names != (
            "spatial_adjacency", "d8_surface_flow", "shared_cuvette"
        ) or self.stable_relation_ids != (200, 210, 220):
            raise ValueError("Unexpected relation identity.")
        if self.optimizer_name != "adamw":
            raise ValueError("Each run requires one shared AdamW state.")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.epsilon <= 0:
            raise ValueError("Invalid optimizer configuration.")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive.")
        if self.tier2_landmark_epochs != TIER2_LANDMARK_EPOCHS:
            raise ValueError("Tier 2 landmarks changed.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RunKey:
    seed: int
    arm: str

    def validate(self) -> None:
        if self.seed not in SEEDS:
            raise ValueError(f"Unknown seed {self.seed}.")
        if self.arm not in ARMS:
            raise ValueError(f"Unknown arm {self.arm!r}.")

    @property
    def relative_directory(self) -> Path:
        self.validate()
        return Path("runs") / f"seed_{self.seed}" / self.arm


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    )


def canonical_hash(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import csv

    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(str(key))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def split_graph_indices(adapter: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    table = adapter.graph_index
    required = {"graph_index", "temporal_split"}
    if not required.issubset(set(table.columns)):
        raise RuntimeError("Graph index lacks graph_index or temporal_split.")
    normalized = table[["graph_index", "temporal_split"]].copy()
    normalized["temporal_split"] = normalized["temporal_split"].astype(str).str.lower()
    train_labels = {"train", "training"}
    validation_labels = {"validation", "val"}
    train = tuple(
        normalized.loc[normalized["temporal_split"].isin(train_labels), "graph_index"]
        .astype(int)
        .tolist()
    )
    validation = tuple(
        normalized.loc[
            normalized["temporal_split"].isin(validation_labels), "graph_index"
        ]
        .astype(int)
        .tolist()
    )
    if len(train) != TRAIN_GRAPH_COUNT:
        raise RuntimeError(f"Expected 36 training graphs, observed {len(train)}.")
    if len(validation) != VALIDATION_GRAPH_COUNT:
        raise RuntimeError(f"Expected 8 validation graphs, observed {len(validation)}.")
    if train != tuple(adapter.default_training_eligible_graph_indices):
        raise RuntimeError("Temporal train split differs from the selected history-view eligibility.")
    if set(train) & set(validation):
        raise RuntimeError("Training and validation graph indices overlap.")
    eligible = set(adapter.model_eligible_graph_indices)
    if not set(validation).issubset(eligible):
        raise RuntimeError("A validation graph is not model eligible.")
    return train, validation


def deterministic_full_schedule(
    training_graph_indices: Sequence[int], *, seed: int
) -> dict[str, Any]:
    schedule = smoke.deterministic_batch_schedule(
        training_graph_indices,
        seed=int(seed),
        epoch_count=10,
        batches_per_epoch=18,
        graph_batch_size=2,
    )
    for epoch in schedule["epochs"]:
        batches = epoch["observed_batches"]
        flattened = [int(value) for batch in batches for value in batch]
        if len(batches) != 18 or len(flattened) != 36:
            raise RuntimeError("A full-training epoch does not contain 18 two-graph batches.")
        if len(set(flattened)) != 36 or set(flattened) != set(training_graph_indices):
            raise RuntimeError("A full-training epoch does not expose every train graph exactly once.")
    return schedule


def chunked(values: Sequence[int], size: int) -> tuple[tuple[int, ...], ...]:
    if size <= 0:
        raise ValueError("size must be positive.")
    return tuple(
        tuple(int(value) for value in values[offset : offset + size])
        for offset in range(0, len(values), size)
    )


def initial_run_state(key: RunKey, protocol_hash: str) -> dict[str, Any]:
    key.validate()
    return {
        "schema_version": "1.0.0",
        "seed": key.seed,
        "arm": key.arm,
        "protocol_sha256": protocol_hash,
        "status": "pending",
        "last_completed_epoch": -1,
        "next_epoch": 0,
        "latest_checkpoint": None,
        "latest_checkpoint_sha256": None,
        "completed_epochs": [],
        "epoch_durations_seconds": [],
        "failure_history": [],
        "test_loader_constructed": False,
        "test_evaluation_performed": False,
    }


def validate_run_state(
    state: Mapping[str, Any], key: RunKey, protocol_hash: str
) -> None:
    key.validate()
    if int(state.get("seed", -1)) != key.seed or state.get("arm") != key.arm:
        raise RuntimeError("Run-state identity changed.")
    if state.get("protocol_sha256") != protocol_hash:
        raise RuntimeError("Run-state protocol identity changed.")
    completed = [int(value) for value in state.get("completed_epochs", [])]
    expected = list(range(int(state.get("last_completed_epoch", -1)) + 1))
    if completed != expected:
        raise RuntimeError("Run-state completed epochs are not contiguous.")
    if int(state.get("next_epoch", 0)) != int(state.get("last_completed_epoch", -1)) + 1:
        raise RuntimeError("Run-state next_epoch is inconsistent.")


def mark_epoch_complete(
    state: Mapping[str, Any], *, epoch: int, checkpoint: Path, checkpoint_sha256: str,
    duration_seconds: float,
) -> dict[str, Any]:
    updated = dict(state)
    expected = int(updated.get("last_completed_epoch", -1)) + 1
    if int(epoch) != expected:
        raise RuntimeError(f"Cannot commit epoch {epoch}; expected {expected}.")
    durations = list(updated.get("epoch_durations_seconds", []))
    durations.append(float(duration_seconds))
    completed = list(updated.get("completed_epochs", []))
    completed.append(int(epoch))
    updated.update(
        {
            "status": "complete" if epoch == 9 else "running",
            "last_completed_epoch": int(epoch),
            "next_epoch": int(epoch) + 1,
            "latest_checkpoint": str(checkpoint),
            "latest_checkpoint_sha256": str(checkpoint_sha256),
            "completed_epochs": completed,
            "epoch_durations_seconds": durations,
            "updated_unix_seconds": time.time(),
        }
    )
    return updated


def mark_failure(state: Mapping[str, Any], *, epoch: int, error: BaseException) -> dict[str, Any]:
    updated = dict(state)
    failures = list(updated.get("failure_history", []))
    failures.append(
        {
            "epoch": int(epoch),
            "exception_type": type(error).__name__,
            "exception": str(error),
            "unix_seconds": time.time(),
        }
    )
    updated["failure_history"] = failures
    updated["status"] = "failed"
    updated["updated_unix_seconds"] = time.time()
    return updated


def progress_record(
    run_states: Sequence[Mapping[str, Any]], *, started_unix_seconds: float,
    now_unix_seconds: float | None = None,
) -> dict[str, Any]:
    now = time.time() if now_unix_seconds is None else float(now_unix_seconds)
    completed = sum(len(state.get("completed_epochs", [])) for state in run_states)
    total = len(SEEDS) * len(ARMS) * len(EPOCHS)
    durations = [
        float(value)
        for state in run_states
        for value in state.get("epoch_durations_seconds", [])
        if float(value) >= 0
    ]
    mean_epoch = None if not durations else float(sum(durations) / len(durations))
    remaining = total - completed
    projected_remaining = None if mean_epoch is None else mean_epoch * remaining
    failed = [
        {"seed": state.get("seed"), "arm": state.get("arm"), "status": state.get("status")}
        for state in run_states
        if state.get("status") == "failed"
    ]
    return {
        "schema_version": "1.0.0",
        "started_unix_seconds": float(started_unix_seconds),
        "updated_unix_seconds": now,
        "elapsed_seconds": max(0.0, now - float(started_unix_seconds)),
        "completed_arm_epochs": completed,
        "total_arm_epochs": total,
        "completion_fraction": completed / total,
        "mean_completed_epoch_seconds": mean_epoch,
        "projected_remaining_seconds": projected_remaining,
        "projected_completion_unix_seconds": (
            None if projected_remaining is None else now + projected_remaining
        ),
        "failed_runs": failed,
        "complete_runs": sum(state.get("status") == "complete" for state in run_states),
        "total_runs": len(SEEDS) * len(ARMS),
    }


def paired_analysis_rows(metric_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    index: dict[tuple[int, int, str], float] = {}
    metrics: set[str] = set()
    for row in metric_rows:
        seed = int(row["seed"])
        epoch = int(row["epoch"])
        arm = str(row["arm"])
        for key, value in row.items():
            if key in {"seed", "epoch", "arm"}:
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                index[(seed, epoch, arm, key)] = float(value)
                metrics.add(key)
    output: list[dict[str, Any]] = []
    for seed in SEEDS:
        for epoch in EPOCHS:
            for metric in sorted(metrics):
                left = index.get((seed, epoch, ARMS[0], metric))
                right = index.get((seed, epoch, ARMS[1], metric))
                if left is None or right is None:
                    continue
                output.append(
                    {
                        "seed": seed,
                        "epoch": epoch,
                        "metric": metric,
                        "full_composite_control": left,
                        "exposure_restored_shared_alternation": right,
                        "paired_delta_alternation_minus_control": right - left,
                    }
                )
    return output


def aggregate_paired_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str], list[float]] = {}
    for row in rows:
        key = (int(row["epoch"]), str(row["metric"]))
        groups.setdefault(key, []).append(
            float(row["paired_delta_alternation_minus_control"])
        )
    output: list[dict[str, Any]] = []
    for (epoch, metric), values in sorted(groups.items()):
        array = np.asarray(values, dtype=np.float64)
        output.append(
            {
                "epoch": epoch,
                "metric": metric,
                "paired_seed_count": int(array.size),
                "mean_delta": float(array.mean()),
                "median_delta": float(np.median(array)),
                "sample_std_delta": float(array.std(ddof=1)) if array.size > 1 else 0.0,
                "min_delta": float(array.min()),
                "max_delta": float(array.max()),
                "positive_seed_count": int((array > 0).sum()),
                "negative_seed_count": int((array < 0).sum()),
                "zero_seed_count": int((array == 0).sum()),
            }
        )
    return output


__all__ = (
    "ARCHITECTURE_CONFIG_HASH",
    "ARMS",
    "BRANCH_EPOCH",
    "E007B_POLICY_CORE_SHA256",
    "EPOCHS",
    "PREFIX_EPOCHS",
    "SEEDS",
    "ScheduleTransferExperimentConfig",
    "RunKey",
    "aggregate_paired_rows",
    "atomic_write_csv",
    "atomic_write_json",
    "canonical_hash",
    "chunked",
    "deterministic_full_schedule",
    "initial_run_state",
    "mark_epoch_complete",
    "mark_failure",
    "paired_analysis_rows",
    "progress_record",
    "sha256_file",
    "split_graph_indices",
    "validate_run_state",
)
