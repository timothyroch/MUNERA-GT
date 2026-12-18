"""Causal typed lag-1 residual relation for the Stage04 graph extension.

This module is intentionally separate from the frozen bounded FMP stack.  The
frozen stack continues to receive independent same-month graphs; this branch
consumes only explicitly typed ``temporal_memory`` edges and applies a
relation-specific transform, learnable sigmoid edge attention,
hazard-conditioned relation gate, and exact-zero residual mixer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import math
from typing import Any

import torch
from torch import nn

from ..constants import REL_SPATIAL_ADJACENCY, REL_TEMPORAL_MEMORY
from ..relations.relation_registry import (
    CompiledRelationRegistry,
    DEFAULT_RELATION_REGISTRY,
    HierarchyCompilationPolicy,
)
from ..relations.relation_types import (
    RelationDirection,
    RelationTemporalMode,
    TEMPORAL_FIELD_EDGE_LAG,
)


def _month_ordinal(value: Any) -> int:
    observed = (
        value
        if isinstance(value, datetime)
        else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    )
    return observed.year * 12 + observed.month - 1


def _compiled_v0_registry(relation_name: str) -> CompiledRelationRegistry:
    entry = DEFAULT_RELATION_REGISTRY.get_entry_by_name(relation_name)
    registry = DEFAULT_RELATION_REGISTRY
    return CompiledRelationRegistry(
        entries=(entry,),
        source_registry_name=registry.registry_name,
        source_registry_version=registry.registry_version,
        source_semantic_fingerprint=registry.semantic_fingerprint(),
        source_operational_fingerprint=registry.operational_fingerprint(),
        hierarchy_policy=HierarchyCompilationPolicy.REJECT_OVERLAP,
    )


def build_same_month_base_inputs(
    source_inputs: Any,
    *,
    base_relation_variant: str,
) -> Any:
    """Remove temporal edges before invoking the frozen same-month model."""

    if base_relation_variant not in (
        "no_edge",
        "spatial_adjacency",
        "random_placebo",
    ):
        raise ValueError(
            f"Unsupported temporal-extension base variant {base_relation_variant!r}."
        )
    graph = source_inputs.source_graph
    registry = source_inputs.compiled_relation_registry
    temporal_index = registry.index_for_name(REL_TEMPORAL_MEMORY)
    keep = graph.edge_relation_type != temporal_index
    expected_base_name = (
        REL_SPATIAL_ADJACENCY
        if base_relation_variant == "no_edge"
        else base_relation_variant
    )
    compiled = _compiled_v0_registry(expected_base_name)

    if base_relation_variant == "no_edge":
        if bool(keep.any().item()):
            raise ValueError("Temporal-only inputs unexpectedly contain base edges.")
        edge_index = graph.edge_index[:, :0]
        edge_types = graph.edge_relation_type[:0]
        edge_batch = (
            None
            if graph.edge_batch_index is None
            else graph.edge_batch_index[:0]
        )
        edge_attributes = None
        edge_names: tuple[str, ...] = ()
        semantic_weights = None
        edge_ids = None
    else:
        if not bool(keep.any().item()):
            raise ValueError("Combined temporal inputs contain no base edges.")
        edge_index = graph.edge_index[:, keep]
        edge_types = torch.zeros(
            int(keep.sum().item()),
            dtype=torch.long,
            device=graph.edge_relation_type.device,
        )
        edge_batch = (
            None
            if graph.edge_batch_index is None
            else graph.edge_batch_index[keep]
        )
        if graph.edge_attributes is None:
            edge_attributes = None
            edge_names = ()
        else:
            lag_column = graph.edge_attribute_names.index(
                TEMPORAL_FIELD_EDGE_LAG
            )
            columns = [
                index
                for index in range(len(graph.edge_attribute_names))
                if index != lag_column
            ]
            edge_attributes = graph.edge_attributes[keep][:, columns]
            edge_names = tuple(
                name
                for index, name in enumerate(graph.edge_attribute_names)
                if index != lag_column
            )
        semantic_weights = (
            None
            if graph.semantic_edge_weight is None
            else graph.semantic_edge_weight[keep]
        )
        edge_ids = (
            None
            if graph.external_edge_ids is None
            else tuple(
                value
                for value, selected in zip(
                    graph.external_edge_ids,
                    keep.detach().cpu().tolist(),
                    strict=True,
                )
                if selected
            )
        )
    metadata = replace(
        graph.metadata,
        extra_metadata={
            **dict(graph.metadata.extra_metadata),
            "relation_variant": base_relation_variant,
            "temporal_edges_removed_before_frozen_fmp": True,
        },
    )
    base_graph = replace(
        graph,
        edge_index=edge_index,
        edge_relation_type=edge_types,
        edge_batch_index=edge_batch,
        edge_attributes=edge_attributes,
        edge_attribute_names=edge_names,
        semantic_edge_weight=semantic_weights,
        external_edge_ids=edge_ids,
        metadata=metadata,
        allow_cross_graph_edges=False,
    )
    return replace(
        source_inputs,
        source_graph=base_graph,
        compiled_relation_registry=compiled,
    )


class ExactZeroTemporalResidualMixer(nn.Module):
    def __init__(self, initial_alpha: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= initial_alpha < 1.0:
            raise ValueError("initial_alpha must lie in [0, 1).")
        self.alpha = nn.Parameter(torch.tensor(math.atanh(float(initial_alpha))))

    @property
    def effective_alpha(self) -> torch.Tensor:
        return torch.tanh(self.alpha)

    def forward(
        self, node_state: torch.Tensor, temporal_residual: torch.Tensor
    ) -> torch.Tensor:
        if node_state.shape != temporal_residual.shape:
            raise ValueError("node_state and temporal_residual must share shape.")
        return node_state + self.effective_alpha.to(
            device=node_state.device, dtype=node_state.dtype
        ) * temporal_residual


@dataclass(slots=True)
class CausalTemporalRelationRun:
    updated_node_state: torch.Tensor
    temporal_residual: torch.Tensor
    transformed_messages: torch.Tensor
    relation_gate: torch.Tensor
    edge_attention: torch.Tensor
    temporal_edge_index: torch.Tensor
    temporal_edge_count: int
    effective_alpha: torch.Tensor


class CausalLag1TemporalRelation(nn.Module):
    """One-layer same-tract past-to-present temporal residual specialist."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        hazard_query_dim: int,
        conditioning_hidden_dim: int = 64,
        initial_alpha: float = 0.0,
        base_relation_variant: str = "no_edge",
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or hazard_query_dim <= 0 or conditioning_hidden_dim <= 0:
            raise ValueError("Temporal relation dimensions must be positive.")
        self.hidden_dim = int(hidden_dim)
        self.hazard_query_dim = int(hazard_query_dim)
        self.base_relation_variant = str(base_relation_variant)
        self.relation_transform = nn.Linear(hidden_dim, hidden_dim)
        self.relation_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim + hazard_query_dim),
            nn.Linear(hidden_dim + hazard_query_dim, conditioning_hidden_dim),
            nn.GELU(),
            nn.Linear(conditioning_hidden_dim, 1),
        )
        self.edge_attention = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2 + hazard_query_dim + 1),
            nn.Linear(
                hidden_dim * 2 + hazard_query_dim + 1,
                conditioning_hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(conditioning_hidden_dim, 1),
        )
        self.delta_mixer = ExactZeroTemporalResidualMixer(initial_alpha)

    def base_model_inputs(self, source_inputs: Any) -> Any:
        return build_same_month_base_inputs(
            source_inputs, base_relation_variant=self.base_relation_variant
        )

    def _temporal_edge_mask(self, source_inputs: Any) -> torch.Tensor:
        registry = source_inputs.compiled_relation_registry
        index = registry.index_for_name(REL_TEMPORAL_MEMORY)
        specification = registry.spec_for_index(index)
        if (
            specification.direction != RelationDirection.DIRECTED
            or specification.temporal_mode != RelationTemporalMode.LAGGED
        ):
            raise ValueError("temporal_memory registry semantics are not causal lagged.")
        return source_inputs.source_graph.edge_relation_type == index

    def _validate_temporal_edges(
        self, source_inputs: Any, edge_index: torch.Tensor
    ) -> torch.Tensor:
        graph = source_inputs.source_graph
        if TEMPORAL_FIELD_EDGE_LAG not in graph.edge_attribute_names:
            raise ValueError("Lag-1 temporal edges require edge_lag attributes.")
        if graph.edge_attributes is None:
            raise ValueError("Lag-1 temporal edges require numeric attributes.")
        mask = self._temporal_edge_mask(source_inputs)
        lag_column = graph.edge_attribute_names.index(TEMPORAL_FIELD_EDGE_LAG)
        lag = graph.edge_attributes[mask, lag_column]
        if not torch.equal(lag, torch.ones_like(lag)):
            raise ValueError("The v1 temporal relation accepts only edge_lag == 1.")
        source, target = edge_index
        source_batch = graph.node_batch_index[source]
        target_batch = graph.node_batch_index[target]
        if bool((target_batch <= source_batch).any().item()):
            raise ValueError("Temporal edges must point strictly past-to-present.")
        if not torch.equal(target_batch, source_batch + 1):
            raise ValueError("Temporal packed endpoints must be adjacent graph months.")
        for source_graph, target_graph in zip(
            source_batch.detach().cpu().tolist(),
            target_batch.detach().cpu().tolist(),
            strict=True,
        ):
            if (
                _month_ordinal(graph.temporal.origin_time[target_graph])
                - _month_ordinal(graph.temporal.origin_time[source_graph])
                != 1
            ):
                raise ValueError("Temporal endpoints are not consecutive calendar months.")
        source_ids = [graph.external_node_ids[int(value)] for value in source.tolist()]
        target_ids = [graph.external_node_ids[int(value)] for value in target.tolist()]
        source_zones = [value.split("::", 1)[1] for value in source_ids]
        target_zones = [value.split("::", 1)[1] for value in target_ids]
        if source_zones != target_zones:
            raise ValueError("Temporal relation connects different tract identities.")
        if torch.unique(target).numel() != target.numel():
            raise ValueError("Lag-1 relation contains duplicate target endpoints.")
        return lag

    def forward(
        self,
        *,
        source_inputs: Any,
        source_node_state: torch.Tensor,
        target_node_state: torch.Tensor,
        node_hazard_query: torch.Tensor,
    ) -> CausalTemporalRelationRun:
        graph = source_inputs.source_graph
        if source_node_state.shape != target_node_state.shape:
            raise ValueError("Source and target node states must share shape.")
        if tuple(source_node_state.shape) != (graph.num_nodes, self.hidden_dim):
            raise ValueError("Temporal node state shape differs from construction.")
        if tuple(node_hazard_query.shape) != (
            graph.num_nodes,
            self.hazard_query_dim,
        ):
            raise ValueError("Temporal hazard query shape differs from construction.")
        mask = self._temporal_edge_mask(source_inputs)
        edge_index = graph.edge_index[:, mask]
        lag = self._validate_temporal_edges(source_inputs, edge_index)
        residual = target_node_state.new_zeros(target_node_state.shape)
        if edge_index.numel() == 0:
            empty = target_node_state.new_empty((0, self.hidden_dim))
            empty_scalar = target_node_state.new_empty((0,))
            updated = self.delta_mixer(target_node_state, residual)
            return CausalTemporalRelationRun(
                updated_node_state=updated,
                temporal_residual=residual,
                transformed_messages=empty,
                relation_gate=empty_scalar,
                edge_attention=empty_scalar,
                temporal_edge_index=edge_index,
                temporal_edge_count=0,
                effective_alpha=self.delta_mixer.effective_alpha,
            )
        source, target = edge_index
        transformed = self.relation_transform(source_node_state[source])
        gate = torch.sigmoid(
            self.relation_gate(
                torch.cat(
                    (target_node_state[target], node_hazard_query[target]), dim=-1
                )
            ).squeeze(-1)
        )
        attention = torch.sigmoid(
            self.edge_attention(
                torch.cat(
                    (
                        transformed,
                        target_node_state[target],
                        node_hazard_query[target],
                        lag.unsqueeze(-1),
                    ),
                    dim=-1,
                )
            ).squeeze(-1)
        )
        weights = (
            graph.semantic_edge_weight[mask]
            if graph.semantic_edge_weight is not None
            else torch.ones_like(gate)
        )
        messages = transformed * (gate * attention * weights).unsqueeze(-1)
        residual.index_add_(0, target, messages)
        updated = self.delta_mixer(target_node_state, residual)
        return CausalTemporalRelationRun(
            updated_node_state=updated,
            temporal_residual=residual,
            transformed_messages=messages,
            relation_gate=gate,
            edge_attention=attention,
            temporal_edge_index=edge_index,
            temporal_edge_count=int(edge_index.shape[1]),
            effective_alpha=self.delta_mixer.effective_alpha,
        )


__all__ = (
    "CausalLag1TemporalRelation",
    "CausalTemporalRelationRun",
    "ExactZeroTemporalResidualMixer",
    "build_same_month_base_inputs",
)
