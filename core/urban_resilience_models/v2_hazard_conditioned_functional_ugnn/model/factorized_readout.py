"""V2.1 factorized month-demand and tract-ranking specialist readout."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Any, Iterable

import torch
from torch import nn

from ..schemas import PredictionOutput
from .autoregressive_features import (
    AutoregressiveFeatureEncoder,
    CausalAutoregressiveFeatureBuilder,
)
from .ordered_temporal_encoder import OrderedTemporalEncoder
from .temporal_relation import (
    CausalLag1TemporalRelation,
    CausalTemporalRelationRun,
)


def _graph_mean(
    values: torch.Tensor,
    node_batch_index: torch.Tensor,
    graph_count: int,
    aggregation_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if aggregation_mask is not None:
        if aggregation_mask.shape != (int(values.shape[0]),):
            raise ValueError("aggregation_mask must have shape [N].")
        if aggregation_mask.dtype != torch.bool:
            raise ValueError("aggregation_mask must use torch.bool.")
        included = aggregation_mask.to(dtype=values.dtype)
    else:
        included = values.new_ones(int(values.shape[0]))
    totals = values.new_zeros((graph_count, int(values.shape[-1])))
    totals.index_add_(0, node_batch_index, values * included.unsqueeze(-1))
    counts = values.new_zeros(graph_count)
    counts.index_add_(0, node_batch_index, included)
    if bool((counts == 0).any().item()):
        raise ValueError("Every graph must contain an aggregation node.")
    return totals / counts.clamp_min(1.0).unsqueeze(-1)


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    text = str(value).replace("Z", "+00:00")
    return datetime.fromisoformat(text)


def target_calendar_tensors(source_inputs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Return target month and a fixed-origin linear trend per graph.

    Only declared target-window metadata is used.  No realized target value or
    split statistic enters this transformation.
    """

    temporal = source_inputs.source_graph.temporal
    if temporal.target_start_time_by_graph_target is not None:
        values = tuple(row[0] for row in temporal.target_start_time_by_graph_target)
    else:
        values = temporal.origin_time
    dates = tuple(_as_datetime(value) for value in values)
    month = torch.tensor(
        [value.month for value in dates],
        device=source_inputs.device,
        dtype=source_inputs.source_history.history.dtype,
    )
    # Fixed January-2000 origin and decade scale: not fitted on any split.
    trend = torch.tensor(
        [((value.year - 2000) * 12 + value.month - 1) / 120.0 for value in dates],
        device=source_inputs.device,
        dtype=source_inputs.source_history.history.dtype,
    )
    return month, trend


def model_aggregation_mask(source_inputs: Any) -> torch.Tensor | None:
    """Return an optional model-input population mask, never a target mask.

    Ordinary temporal experiments aggregate over every graph node.  The
    spatial-block side test injects an explicit partition population through
    batch metadata so missing or perturbed target availability cannot change a
    prediction.
    """

    value = source_inputs.source_graph.metadata.extra_metadata.get(
        "v21_aggregation_mask"
    )
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("v21_aggregation_mask metadata must be a tensor.")
    if value.shape != (source_inputs.node_count,):
        raise ValueError("v21_aggregation_mask must have shape [N].")
    if value.dtype != torch.bool:
        raise ValueError("v21_aggregation_mask must use torch.bool.")
    if value.device != source_inputs.device:
        raise ValueError("v21_aggregation_mask must share the input device.")
    return value


class ExactZeroGraphResidualMixer(nn.Module):
    """Mix a graph candidate into the no-edge state with an exact-zero anchor."""

    def __init__(self, initial_alpha: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= initial_alpha < 1.0:
            raise ValueError("initial_alpha must be in [0, 1).")
        self.alpha = nn.Parameter(
            torch.tensor(math.atanh(float(initial_alpha)))
        )

    @property
    def effective_alpha(self) -> torch.Tensor:
        # A signed, bounded residual coefficient has an exact zero with a
        # nonzero derivative.  Unlike clamp-at-zero, it cannot become stuck
        # after one optimizer step in the negative direction.
        return torch.tanh(self.alpha)

    def forward(
        self,
        no_edge_state: torch.Tensor,
        graph_state: torch.Tensor,
    ) -> torch.Tensor:
        if no_edge_state.shape != graph_state.shape:
            raise ValueError("no_edge_state and graph_state must share one shape.")
        return no_edge_state + self.effective_alpha.to(
            dtype=no_edge_state.dtype,
            device=no_edge_state.device,
        ) * (graph_state - no_edge_state)


@dataclass(slots=True)
class FactorizedReadoutResult:
    prediction: torch.Tensor
    ranking_score: torch.Tensor
    predicted_month_level: torch.Tensor
    predicted_tract_score: torch.Tensor
    fused_node_state: torch.Tensor
    graph_delta_alpha: torch.Tensor


class FactorizedTemporalSpatialReadout(nn.Module):
    """Correct a warm-started log-count prediction in two identifiable parts."""

    def __init__(
        self,
        *,
        graph_state_dim: int,
        ordered_dim: int,
        autoregressive_dim: int,
        hazard_query_dim: int,
        hidden_dim: int = 128,
        factorized: bool = True,
    ) -> None:
        super().__init__()
        self.factorized = bool(factorized)
        self.node_input_dim = (
            graph_state_dim + ordered_dim + autoregressive_dim + hazard_query_dim
        )
        self.month_input_dim = ordered_dim + autoregressive_dim + hazard_query_dim
        self.tract_ranking_branch = nn.Sequential(
            nn.LayerNorm(self.node_input_dim),
            nn.Linear(self.node_input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.month_level_branch = nn.Sequential(
            nn.LayerNorm(self.month_input_dim),
            nn.Linear(self.month_input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Start as an exact residual identity around the checkpoint prediction.
        nn.init.zeros_(self.tract_ranking_branch[-1].weight)
        nn.init.zeros_(self.tract_ranking_branch[-1].bias)
        nn.init.zeros_(self.month_level_branch[-1].weight)
        nn.init.zeros_(self.month_level_branch[-1].bias)

    def forward(
        self,
        *,
        base_prediction: torch.Tensor,
        graph_state: torch.Tensor,
        ordered_state: torch.Tensor,
        autoregressive_state: torch.Tensor,
        hazard_query_state: torch.Tensor,
        node_batch_index: torch.Tensor,
        graph_count: int,
        graph_delta_alpha: torch.Tensor,
        aggregation_mask: torch.Tensor | None = None,
    ) -> FactorizedReadoutResult:
        if base_prediction.ndim != 2 or int(base_prediction.shape[1]) != 1:
            raise ValueError("V2.1 currently requires one node-level target.")
        fused_node = torch.cat(
            [graph_state, ordered_state, autoregressive_state, hazard_query_state],
            dim=-1,
        )
        month_node = torch.cat(
            [ordered_state, autoregressive_state, hazard_query_state], dim=-1
        )
        base_log = torch.log1p(base_prediction.clamp_min(0.0))
        tract_delta = self.tract_ranking_branch(fused_node)

        if self.factorized:
            base_month = _graph_mean(
                base_log, node_batch_index, graph_count, aggregation_mask
            )
            base_tract = base_log - base_month[node_batch_index]
            tract_delta = tract_delta - _graph_mean(
                tract_delta, node_batch_index, graph_count, aggregation_mask
            )[node_batch_index]
            pooled_month = _graph_mean(
                month_node, node_batch_index, graph_count, aggregation_mask
            )
            month_level = base_month + self.month_level_branch(pooled_month)
            tract_score = base_tract + tract_delta
            log_prediction = month_level[node_batch_index] + tract_score
        else:
            month_level = _graph_mean(
                base_log, node_batch_index, graph_count, aggregation_mask
            )
            tract_score = base_log + tract_delta
            log_prediction = tract_score

        # Counts are finite/nonnegative while rankings use the unclipped latent.
        prediction = torch.expm1(log_prediction.clamp(min=0.0, max=12.0))
        return FactorizedReadoutResult(
            prediction=prediction,
            ranking_score=tract_score,
            predicted_month_level=month_level,
            predicted_tract_score=tract_score,
            fused_node_state=fused_node,
            graph_delta_alpha=graph_delta_alpha,
        )


@dataclass(slots=True)
class V21SpecialistRun:
    base_run: Any
    public_output: PredictionOutput
    ordered_state: torch.Tensor
    autoregressive_features: torch.Tensor
    autoregressive_state: torch.Tensor
    mixed_graph_state: torch.Tensor
    factorized_result: FactorizedReadoutResult
    temporal_relation_run: CausalTemporalRelationRun | None = None


class V21PluvialTemporalRankingSpecialist(nn.Module):
    """Additive specialist that executes the complete original UGNN first."""

    def __init__(
        self,
        *,
        base_model: nn.Module,
        ordered_temporal_encoder: OrderedTemporalEncoder,
        autoregressive_feature_builder: CausalAutoregressiveFeatureBuilder,
        autoregressive_encoder: AutoregressiveFeatureEncoder,
        factorized_readout: FactorizedTemporalSpatialReadout,
        graph_delta_initial_alpha: float = 0.0,
        temporal_relation: CausalLag1TemporalRelation | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.ordered_temporal_encoder = ordered_temporal_encoder
        self.autoregressive_feature_builder = autoregressive_feature_builder
        self.autoregressive_encoder = autoregressive_encoder
        self.factorized_readout = factorized_readout
        self.temporal_relation = temporal_relation
        self.graph_delta_mixer = ExactZeroGraphResidualMixer(
            graph_delta_initial_alpha
        )

    @property
    def message_passing_enabled(self) -> bool:
        return bool(
            self.base_model.message_passing_enabled
            or self.temporal_relation is not None
        )

    @property
    def execution_path(self) -> Any:
        return self.base_model.execution_path

    def _expanded_query(self, source_inputs: Any) -> torch.Tensor:
        query = source_inputs.source_hazard_query.query
        node_batch = source_inputs.source_graph.node_batch_index
        if int(query.shape[0]) == source_inputs.graph_count:
            return query[node_batch]
        if int(query.shape[0]) == source_inputs.node_count:
            return query
        raise ValueError("Hazard query is neither graph- nor node-aligned.")

    def forward_with_run(
        self,
        source_inputs: Any,
        *,
        run_metadata: Any,
        **kwargs: Any,
    ) -> V21SpecialistRun:
        base_inputs = (
            self.temporal_relation.base_model_inputs(source_inputs)
            if self.temporal_relation is not None
            else source_inputs
        )
        base_run = self.base_model.forward_with_run(
            base_inputs,
            run_metadata=run_metadata,
            **kwargs,
        )
        history = source_inputs.source_history
        aggregation_mask = model_aggregation_mask(source_inputs)
        ordered = self.ordered_temporal_encoder(
            history.history,
            history.timestep_mask,
            history.feature_observed_mask,
        )
        month, linear_time = target_calendar_tensors(source_inputs)
        autoregressive = self.autoregressive_feature_builder(
            history.history,
            history.timestep_mask,
            source_inputs.source_graph.node_batch_index,
            target_month=month,
            linear_time=linear_time,
            feature_observed_mask=history.feature_observed_mask,
            aggregation_mask=aggregation_mask,
            graph_count=source_inputs.graph_count,
        )
        autoregressive_state = self.autoregressive_encoder(autoregressive.values)

        no_edge_state = base_run.node_state_run.final_node_state
        graph_candidate = base_run.message_passing_run.final_node_state
        mixed_graph_state = self.graph_delta_mixer(no_edge_state, graph_candidate)
        temporal_relation_run = None
        if self.temporal_relation is not None:
            temporal_relation_run = self.temporal_relation(
                source_inputs=source_inputs,
                source_node_state=no_edge_state,
                target_node_state=mixed_graph_state,
                node_hazard_query=self._expanded_query(source_inputs),
            )
            mixed_graph_state = temporal_relation_run.updated_node_state
        # Reuse the mature readout weights on the mixed state.  At alpha=0 this
        # is exactly the no-edge readout, even when the graph candidate is random.
        base_prediction = self.base_model.readout.predict_tensor(mixed_graph_state)
        result = self.factorized_readout(
            base_prediction=base_prediction,
            graph_state=mixed_graph_state,
            ordered_state=ordered.last_valid_state,
            autoregressive_state=autoregressive_state,
            hazard_query_state=self._expanded_query(source_inputs),
            node_batch_index=source_inputs.source_graph.node_batch_index,
            graph_count=source_inputs.graph_count,
            graph_delta_alpha=self.graph_delta_mixer.effective_alpha,
            aggregation_mask=aggregation_mask,
        )
        base_output = base_run.public_output
        output = PredictionOutput(
            prediction_mean=result.prediction,
            alignment=base_output.alignment,
            count_rate=None,
            ranking_score=result.ranking_score,
            output_transformation="v2.1_log_month_plus_centered_tract",
            higher_is_riskier=True,
            metadata={
                **dict(base_output.metadata),
                "v2_1_temporal_ranking_specialist": True,
                "factorized_predictor": self.factorized_readout.factorized,
                "graph_delta_alpha": float(
                    self.graph_delta_mixer.effective_alpha.detach().cpu().item()
                ),
                "causal_history_only": True,
                "temporal_graph_relation_enabled": (
                    temporal_relation_run is not None
                ),
                "temporal_graph_edge_count": (
                    0
                    if temporal_relation_run is None
                    else temporal_relation_run.temporal_edge_count
                ),
                "temporal_graph_delta_alpha": (
                    None
                    if temporal_relation_run is None
                    else float(
                        temporal_relation_run.effective_alpha.detach().cpu().item()
                    )
                ),
            },
        )
        return V21SpecialistRun(
            base_run=base_run,
            public_output=output,
            ordered_state=ordered.last_valid_state,
            autoregressive_features=autoregressive.values,
            autoregressive_state=autoregressive_state,
            mixed_graph_state=mixed_graph_state,
            factorized_result=result,
            temporal_relation_run=temporal_relation_run,
        )

    def forward(
        self,
        source_inputs: Any,
        *,
        run_metadata: Any,
        **kwargs: Any,
    ) -> PredictionOutput:
        return self.forward_with_run(
            source_inputs, run_metadata=run_metadata, **kwargs
        ).public_output


@dataclass(slots=True)
class V21RuntimeBundle:
    hazard_embedding: nn.Module
    hazard_query_encoder: nn.Module
    complete_model: V21PluvialTemporalRankingSpecialist
    relation_variant: str
    prediction_head_type: str
    random_seed: int

    def train(self, mode: bool = True) -> "V21RuntimeBundle":
        self.hazard_embedding.train(mode)
        self.hazard_query_encoder.train(mode)
        self.complete_model.train(mode)
        return self

    def parameters(self) -> Iterable[nn.Parameter]:
        seen: set[int] = set()
        for module in self.state_modules().values():
            for parameter in module.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield parameter

    def state_modules(self) -> dict[str, nn.Module]:
        return {
            "hazard_embedding": self.hazard_embedding,
            "hazard_query_encoder": self.hazard_query_encoder,
            "complete_model": self.complete_model,
        }


__all__ = (
    "ExactZeroGraphResidualMixer",
    "FactorizedReadoutResult",
    "FactorizedTemporalSpatialReadout",
    "V21PluvialTemporalRankingSpecialist",
    "V21RuntimeBundle",
    "V21SpecialistRun",
    "target_calendar_tensors",
    "model_aggregation_mask",
)
