"""Exact first-benchmark spatial-block controls for the V2 curiosity experiment.

Frozen Stage03 artifacts are never rewritten.  The runtime view applies a
spatial-train-only normalization, an explicit aggregation population, and an
optional partition-induced edge mask.  Realized target values remain present
in the typed batch for the external loss, but model code never consumes them.
Lagged target history is intentionally available through the causal history
tensor and is reported as part of the protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.present_prediction_v0_dataset import (
    PresentPredictionV0Collator,
    PresentPredictionV0GraphMonthDataset,
)


SPATIAL_PARTITIONS = ("train", "validation", "test")


def _sha256_arrays(*values: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in values:
        contiguous = np.ascontiguousarray(value)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _sha256_strings(values: Sequence[str]) -> str:
    """Hash a length-delimited ordered string sequence without ambiguity."""

    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _fit_train_only_transform(
    values: np.ndarray,
    observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent median/impute/standardize fit using supplied rows only."""

    if values.shape != observed.shape or values.ndim != 2:
        raise ValueError("values and observed must share shape [rows, features].")
    width = int(values.shape[1])
    median = np.zeros(width, dtype=np.float64)
    mean = np.zeros(width, dtype=np.float64)
    scale = np.ones(width, dtype=np.float64)
    neutralized = np.zeros(width, dtype=bool)
    for feature in range(width):
        valid = observed[:, feature] & np.isfinite(values[:, feature])
        if not bool(valid.any()):
            neutralized[feature] = True
            continue
        median[feature] = float(np.median(values[valid, feature]))
        imputed = np.where(valid, values[:, feature], median[feature])
        mean[feature] = float(imputed.mean())
        std = float(imputed.std(ddof=0))
        if not np.isfinite(std) or std <= 1.0e-12:
            neutralized[feature] = True
        else:
            scale[feature] = std
    return median, mean, scale, neutralized


def _apply_transform(
    values: np.ndarray,
    observed: np.ndarray,
    *,
    median: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    neutralized: np.ndarray,
) -> np.ndarray:
    imputed = np.where(observed & np.isfinite(values), values, median)
    transformed = (imputed - mean) / scale
    transformed[..., neutralized] = 0.0
    if not bool(np.isfinite(transformed).all()):
        raise FloatingPointError("Runtime train-only normalization is nonfinite.")
    return transformed.astype(np.float32, copy=False)


@dataclass(frozen=True, slots=True)
class FirstBenchmarkSpatialAssignment:
    """A V2-node-aligned projection of the frozen G1 spatial split."""

    zone_ids: tuple[str, ...]
    labels: tuple[str, ...]
    source_path: str
    fingerprint: str

    def mask(self, partition: str, *, device: torch.device | str | None = None) -> torch.Tensor:
        if partition not in SPATIAL_PARTITIONS:
            raise ValueError(f"Unknown spatial partition {partition!r}.")
        return torch.tensor(
            [label == partition for label in self.labels],
            dtype=torch.bool,
            device=device,
        )

    @property
    def counts(self) -> dict[str, int]:
        return {
            partition: sum(label == partition for label in self.labels)
            for partition in SPATIAL_PARTITIONS
        }

    def audit(self, *, eligible_graph_months: int) -> dict[str, Any]:
        return {
            "scheme": "first_benchmark_spatial_block_projected_to_v2_cohort",
            "source_path": self.source_path,
            "fingerprint": self.fingerprint,
            "v2_node_count": len(self.zone_ids),
            "eligible_graph_months": int(eligible_graph_months),
            "tract_counts": self.counts,
            "eligible_row_counts": {
                key: value * int(eligible_graph_months)
                for key, value in self.counts.items()
            },
            "same_months_in_every_partition": True,
            "future_forecasting_claim_permitted": False,
            "same_month_realized_target_is_model_input": False,
            "lagged_target_history_policy": (
                "rolling_causal_per_tract_through_target_month_minus_1"
            ),
            "strict_never_observe_heldout_tract_outcomes": False,
        }


def build_spatial_observation_population_audit(
    assignment: FirstBenchmarkSpatialAssignment,
    graph_index: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Describe and hash every ordered tract-month observation in each split.

    The ordering is the exact packed-model order: chronological graph order,
    then the frozen V2 node axis.  The two returned tables provide counts and
    hashes by month and by tract so later runs can prove population identity.
    """

    required = {"graph_index", "target_period_month", "model_eligible"}
    missing = sorted(required - set(graph_index.columns))
    if missing:
        raise ValueError(f"graph_index is missing population columns: {missing}.")
    eligible = graph_index.loc[
        graph_index["model_eligible"].astype(bool),
        ["graph_index", "target_period_month"],
    ].copy()
    eligible["period"] = pd.PeriodIndex(
        eligible["target_period_month"].astype(str), freq="M"
    )
    eligible = eligible.sort_values(["period", "graph_index"], kind="stable")
    if eligible["period"].duplicated().any():
        raise ValueError("Eligible graph_index contains duplicate target months.")
    if not eligible["period"].is_monotonic_increasing:
        raise ValueError("Eligible target months are not chronological.")

    month_records: list[dict[str, Any]] = []
    tract_records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "observation_id_format": "target_period_month::zone_id",
        "observation_order": "chronological_graph_then_frozen_v2_node_axis",
        "partitions": {},
    }
    months = eligible["target_period_month"].astype(str).tolist()
    for partition in SPATIAL_PARTITIONS:
        zones = [
            zone_id
            for zone_id, label in zip(
                assignment.zone_ids, assignment.labels, strict=True
            )
            if label == partition
        ]
        ordered_ids = [f"{month}::{zone_id}" for month in months for zone_id in zones]
        summary["partitions"][partition] = {
            "tract_count": len(zones),
            "month_count": len(months),
            "observation_count": len(ordered_ids),
            "ordered_observation_ids_sha256": _sha256_strings(ordered_ids),
        }
        for month in months:
            month_ids = [f"{month}::{zone_id}" for zone_id in zones]
            month_records.append(
                {
                    "partition": partition,
                    "target_period_month": month,
                    "tract_count": len(zones),
                    "observation_count": len(month_ids),
                    "ordered_observation_ids_sha256": _sha256_strings(month_ids),
                }
            )
        for zone_id in zones:
            tract_ids = [f"{month}::{zone_id}" for month in months]
            tract_records.append(
                {
                    "partition": partition,
                    "zone_id": zone_id,
                    "month_count": len(months),
                    "observation_count": len(tract_ids),
                    "ordered_observation_ids_sha256": _sha256_strings(tract_ids),
                }
            )
    return summary, pd.DataFrame(month_records), pd.DataFrame(tract_records)


def apply_spatial_train_only_normalization(
    adapter: Any,
    assignment: FirstBenchmarkSpatialAssignment,
) -> dict[str, Any]:
    """Refit model-facing normalization on spatial-training tracts only.

    Frozen Stage03 arrays remain untouched on disk.  Their standardized values
    are first inverted with the frozen temporal-training statistics, then a new
    runtime-only transform is fitted without validation/test tract rows.
    """

    statistics = pd.read_csv(adapter.root / "preprocessing/training_statistics.csv")
    current_rows = statistics.loc[
        statistics["feature_family"].astype(str) == "current_node"
    ].sort_values("feature_index", kind="stable")
    history_rows = statistics.loc[
        statistics["feature_family"].astype(str) == "history"
    ].sort_values("feature_index", kind="stable")
    raw_current_width = int(
        adapter.feature_contract["current_node_features"]["raw_value_feature_count"]
    )
    if len(current_rows) != raw_current_width:
        raise ValueError("Frozen current statistics do not match the raw feature axis.")
    if len(history_rows) != int(adapter.history_values.shape[-1]):
        raise ValueError("Frozen history statistics do not match the feature axis.")

    train_nodes = assignment.mask("train").cpu().numpy()
    eligible_graphs = adapter.graph_index.loc[
        adapter.graph_index["model_eligible"].astype(bool), "graph_index"
    ].to_numpy(dtype=np.int64, copy=True)
    if not bool(train_nodes.any()) or eligible_graphs.size == 0:
        raise ValueError("Spatial normalization has no training observations.")

    current = np.asarray(adapter.current_node_values, dtype=np.float64)
    current_observed = current[..., raw_current_width:].astype(bool, copy=True)
    old_current_mean = current_rows["scaling_mean_after_imputation"].to_numpy(
        dtype=np.float64, copy=True
    )
    old_current_std = current_rows["scaling_std_after_imputation"].to_numpy(
        dtype=np.float64, copy=True
    )
    current_raw = (
        current[..., :raw_current_width] * old_current_std + old_current_mean
    )
    train_current = current_raw[eligible_graphs][:, train_nodes, :].reshape(
        -1, raw_current_width
    )
    train_current_observed = current_observed[eligible_graphs][
        :, train_nodes, :
    ].reshape(-1, raw_current_width)
    current_fit = _fit_train_only_transform(
        train_current, train_current_observed
    )
    current_scaled = _apply_transform(
        current_raw,
        current_observed,
        median=current_fit[0],
        mean=current_fit[1],
        scale=current_fit[2],
        neutralized=current_fit[3],
    )
    adapter.current_node_values = np.concatenate(
        (current_scaled, current_observed.astype(np.float32)), axis=-1
    )

    history = np.asarray(adapter.history_values, dtype=np.float64)
    history_observed = np.asarray(
        adapter.history_feature_observed_mask, dtype=bool
    ).copy()
    old_history_mean = history_rows["scaling_mean_after_imputation"].to_numpy(
        dtype=np.float64, copy=True
    )
    old_history_std = history_rows["scaling_std_after_imputation"].to_numpy(
        dtype=np.float64, copy=True
    )
    history_raw = history * old_history_std + old_history_mean

    # Each raw source month occurs in many sliding windows.  Fit once per unique
    # source month and spatial-training tract, matching Stage03's deduplication.
    time_index = adapter.history_time_index.loc[
        adapter.history_time_index["timestep_available"].astype(bool)
    ].sort_values(["period_ordinal", "graph_index", "history_position"])
    unique_period_slots = time_index.drop_duplicates(
        "period_ordinal", keep="first"
    )[["graph_index", "history_position"]]
    history_fit_values: list[np.ndarray] = []
    history_fit_observed: list[np.ndarray] = []
    for graph_index, history_position in unique_period_slots.itertuples(index=False):
        history_fit_values.append(
            history_raw[int(graph_index), train_nodes, int(history_position), :]
        )
        history_fit_observed.append(
            history_observed[int(graph_index), train_nodes, int(history_position), :]
        )
    fit_history_values = np.concatenate(history_fit_values, axis=0)
    fit_history_observed = np.concatenate(history_fit_observed, axis=0)
    history_fit = _fit_train_only_transform(
        fit_history_values, fit_history_observed
    )
    history_scaled = _apply_transform(
        history_raw,
        history_observed,
        median=history_fit[0],
        mean=history_fit[1],
        scale=history_fit[2],
        neutralized=history_fit[3],
    )
    timestep_mask = np.asarray(adapter.history_timestep_mask, dtype=bool)
    history_scaled[~np.broadcast_to(timestep_mask[..., None], history_scaled.shape)] = 0.0
    adapter.history_values = history_scaled
    # The autoregressive builder must invert the runtime transform, not the
    # original frozen temporal-split transform.
    adapter.runtime_history_mean = history_fit[1].astype(np.float32)
    adapter.runtime_history_std = history_fit[2].astype(np.float32)

    return {
        "policy": "runtime_refit_on_spatial_train_tracts_only",
        "frozen_stage03_files_modified": False,
        "train_tract_count": int(train_nodes.sum()),
        "eligible_graph_month_count": int(eligible_graphs.size),
        "current_fit_row_count": int(train_current.shape[0]),
        "history_unique_source_month_count": int(len(unique_period_slots)),
        "history_fit_row_count": int(fit_history_values.shape[0]),
        "current_neutralized_feature_count": int(current_fit[3].sum()),
        "history_neutralized_feature_count": int(history_fit[3].sum()),
        "current_statistics_sha256": _sha256_arrays(*current_fit),
        "history_statistics_sha256": _sha256_arrays(*history_fit),
    }


def load_first_benchmark_spatial_assignment(
    node_table_path: str | Path,
    v2_node_index: pd.DataFrame,
) -> FirstBenchmarkSpatialAssignment:
    """Load G1 labels and align them exactly to the frozen V2 node axis."""

    path = Path(node_table_path).resolve()
    table = pd.read_parquet(path, columns=["zone_id", "spatial_block_split"])
    table["zone_id"] = table["zone_id"].astype(str)
    table["spatial_block_split"] = table["spatial_block_split"].astype(str)

    inconsistent = (
        table.groupby("zone_id", sort=False)["spatial_block_split"].nunique()
    )
    if (inconsistent != 1).any():
        bad = inconsistent[inconsistent != 1].index.astype(str).tolist()[:10]
        raise ValueError(f"G1 spatial labels change across months for zones: {bad}.")

    by_zone = table.drop_duplicates("zone_id").set_index("zone_id")["spatial_block_split"]
    unknown = sorted(set(by_zone.astype(str)) - set(SPATIAL_PARTITIONS))
    if unknown:
        raise ValueError(f"Unknown G1 spatial labels: {unknown}.")

    ordered_zone_ids = tuple(v2_node_index["zone_id"].astype(str).tolist())
    if len(set(ordered_zone_ids)) != len(ordered_zone_ids):
        raise ValueError("The V2 node axis contains duplicate zone_id values.")
    missing = [zone_id for zone_id in ordered_zone_ids if zone_id not in by_zone.index]
    if missing:
        raise ValueError(f"V2 zones are absent from the G1 spatial split: {missing[:10]}.")

    labels = tuple(str(by_zone.loc[zone_id]) for zone_id in ordered_zone_ids)
    payload = json.dumps(
        list(zip(ordered_zone_ids, labels)), separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return FirstBenchmarkSpatialAssignment(
        zone_ids=ordered_zone_ids,
        labels=labels,
        source_path=str(path),
        fingerprint=hashlib.sha256(payload).hexdigest(),
    )


@dataclass(slots=True)
class SpatialBlockTargetMaskCollator:
    """Wrap the ordinary V2 collator and replace only its supervision mask."""

    base_collator: PresentPredictionV0Collator
    assignment: FirstBenchmarkSpatialAssignment
    partition: str
    inductive_edges: bool = True

    def __call__(self, graph_indices: Sequence[int]) -> Any:
        inputs = self.base_collator(graph_indices)
        graph = inputs.source_graph
        if graph.target_mask is None or graph.targets is None:
            raise ValueError("Spatial side-test collation requires frozen targets and masks.")

        node_count = len(self.assignment.zone_ids)
        expected_nodes = int(graph.batch_size) * node_count
        if graph.num_nodes != expected_nodes:
            raise ValueError(
                f"Expected {expected_nodes} packed nodes, observed {graph.num_nodes}."
            )
        expected_batch = torch.arange(
            graph.batch_size, device=graph.node_batch_index.device
        ).repeat_interleave(node_count)
        if not torch.equal(graph.node_batch_index, expected_batch):
            raise ValueError("Packed graph order does not match the frozen V2 node axis.")

        node_mask = self.assignment.mask(
            self.partition, device=graph.target_mask.device
        ).repeat(graph.batch_size)
        spatial_target_mask = graph.target_mask & node_mask[:, None]
        graph_metadata = replace(
            graph.metadata,
            extra_metadata={
                **dict(graph.metadata.extra_metadata),
                # This is deliberately separate from target availability: the
                # model population must not change when a target is missing.
                "v21_aggregation_mask": node_mask,
                "v21_spatial_partition": self.partition,
                "v21_spatial_edge_policy": (
                    "partition_induced" if self.inductive_edges else "all_edges"
                ),
            },
        )
        graph_changes: dict[str, Any] = {
            "target_mask": spatial_target_mask,
            "metadata": graph_metadata,
        }
        if self.inductive_edges and graph.num_edges:
            keep = node_mask[graph.edge_index[0]] & node_mask[graph.edge_index[1]]
            graph_changes.update(
                {
                    "edge_index": graph.edge_index[:, keep],
                    "edge_relation_type": graph.edge_relation_type[keep],
                    "edge_batch_index": (
                        None
                        if graph.edge_batch_index is None
                        else graph.edge_batch_index[keep]
                    ),
                    "edge_attributes": (
                        None
                        if graph.edge_attributes is None
                        else graph.edge_attributes[keep]
                    ),
                    "semantic_edge_weight": (
                        None
                        if graph.semantic_edge_weight is None
                        else graph.semantic_edge_weight[keep]
                    ),
                    "external_edge_ids": (
                        None
                        if graph.external_edge_ids is None
                        else tuple(
                            edge_id
                            for edge_id, selected in zip(
                                graph.external_edge_ids,
                                keep.detach().cpu().tolist(),
                                strict=True,
                            )
                            if selected
                        )
                    ),
                }
            )
        return replace(
            inputs,
            source_graph=replace(graph, **graph_changes),
        )


def build_spatial_block_dataloader(
    adapter: Any,
    *,
    assignment: FirstBenchmarkSpatialAssignment,
    partition: str,
    relation_variant: str,
    hazard_embedding: torch.nn.Module,
    hazard_query_encoder: torch.nn.Module,
    graph_months_per_batch: int,
    shuffle: bool,
    random_seed: int,
    pin_memory: bool = False,
    inductive_edges: bool = True,
    causal_temporal_context: bool = False,
    temporal_context_depth: int = 1,
) -> Any:
    """Use every eligible month and supervise only one G1 tract partition."""

    if graph_months_per_batch <= 0:
        raise ValueError("graph_months_per_batch must be strictly positive.")
    dataset = PresentPredictionV0GraphMonthDataset(
        adapter, split=None, model_eligible_only=True
    )
    if causal_temporal_context:
        from .causal_temporal_graph import build_causal_temporal_graph_loader

        def postprocess(base: Any) -> SpatialBlockTargetMaskCollator:
            return SpatialBlockTargetMaskCollator(
                base, assignment, partition, inductive_edges
            )

        return build_causal_temporal_graph_loader(
            adapter,
            relation_variant=relation_variant,
            hazard_embedding=hazard_embedding,
            hazard_query_encoder=hazard_query_encoder,
            target_graph_indices=dataset.graph_indices,
            eligible_graph_indices=dataset.graph_indices,
            graph_months_per_batch=graph_months_per_batch,
            shuffle=shuffle,
            random_seed=random_seed,
            context_depth=temporal_context_depth,
            postprocess_collator=postprocess,
        )
    generator = torch.Generator().manual_seed(int(random_seed))
    base = PresentPredictionV0Collator(
        adapter=adapter,
        relation_variant=relation_variant,
        hazard_embedding=hazard_embedding,
        hazard_query_encoder=hazard_query_encoder,
    )
    return DataLoader(
        dataset,
        batch_size=graph_months_per_batch,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=SpatialBlockTargetMaskCollator(
            base, assignment, partition, inductive_edges
        ),
        generator=generator,
        drop_last=False,
    )


__all__ = (
    "SPATIAL_PARTITIONS",
    "FirstBenchmarkSpatialAssignment",
    "SpatialBlockTargetMaskCollator",
    "apply_spatial_train_only_normalization",
    "build_spatial_observation_population_audit",
    "load_first_benchmark_spatial_assignment",
    "build_spatial_block_dataloader",
)
