"""Training-ready V2 model assembly for present_prediction_v0."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any, Iterable

import torch
from torch import nn

from ..config import PredictionHeadConfig
from .message_passing_factory import build_message_passing_pipeline_for_inputs
from .model import build_complete_model
from .readout import NodeRegressionReadout


@dataclass(slots=True)
class TrainingReadyRuntimeBundle:
    hazard_embedding: nn.Module
    hazard_query_encoder: nn.Module
    complete_model: nn.Module
    relation_variant: str
    prediction_head_type: str
    random_seed: int

    def train(self, mode: bool = True) -> "TrainingReadyRuntimeBundle":
        self.hazard_embedding.train(mode)
        self.hazard_query_encoder.train(mode)
        self.complete_model.train(mode)
        return self

    def parameters(self) -> Iterable[nn.Parameter]:
        seen: set[int] = set()
        for module in (
            self.hazard_embedding,
            self.hazard_query_encoder,
            self.complete_model,
        ):
            for parameter in module.parameters():
                if id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                yield parameter

    def state_modules(self) -> dict[str, nn.Module]:
        return {
            "hazard_embedding": self.hazard_embedding,
            "hazard_query_encoder": self.hazard_query_encoder,
            "complete_model": self.complete_model,
        }


def build_training_ready_runtime(
    *,
    adapter: Any,
    graph_indices: tuple[int, ...],
    relation_variant: str,
    prediction_head_type: str,
    random_seed: int,
    num_message_passing_layers: int = 1,
    message_passing_dropout: float = 0.0,
) -> tuple[TrainingReadyRuntimeBundle, Any]:
    """Build aligned hazard modules, complete inputs, and a complete V2 model."""

    stage03b = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "data.present_prediction_v0_adapter"
    )
    common = stage03b.build_runtime_modules(
        device=adapter.device,
        dtype=adapter.dtype,
        random_seed=random_seed,
    )
    source_inputs = adapter.build_complete_model_inputs(
        graph_indices,
        relation_variant=relation_variant,
        hazard_embedding=common.hazard_embedding,
        hazard_query_encoder=common.hazard_query_encoder,
        require_model_eligible=True,
        include_targets=True,
    )
    node_state_pipeline = common.complete_model.node_state_pipeline
    message_passing_pipeline = build_message_passing_pipeline_for_inputs(
        node_state_pipeline=node_state_pipeline,
        source_inputs=source_inputs,
        num_layers=num_message_passing_layers,
        sharing_policy="independent",
        relation_transform_type="shared",
        dropout=message_passing_dropout,
    )
    prediction_config = PredictionHeadConfig(
        head_type=prediction_head_type,
        num_targets=1,
        target_names=(stage03b.TARGET_NAME,),
        target_horizons=(stage03b.TARGET_HORIZON,),
        hidden_dims=(64,),
        dropout=0.0,
        output_bias=True,
        higher_is_riskier=True,
    )
    prediction_config.validate()
    prediction_config.assert_implemented()
    readout = NodeRegressionReadout(
        input_dim=node_state_pipeline.output_dim,
        config=prediction_config,
    ).to(device=adapter.device, dtype=adapter.dtype)
    complete_model = build_complete_model(
        node_state_pipeline=node_state_pipeline,
        message_passing_pipeline=message_passing_pipeline,
        readout=readout,
    )
    bundle = TrainingReadyRuntimeBundle(
        hazard_embedding=common.hazard_embedding,
        hazard_query_encoder=common.hazard_query_encoder,
        complete_model=complete_model,
        relation_variant=relation_variant,
        prediction_head_type=prediction_head_type,
        random_seed=random_seed,
    )
    bundle.train(True)
    return bundle, source_inputs


__all__ = (
    "TrainingReadyRuntimeBundle",
    "build_training_ready_runtime",
)
