"""Production builder for the tract-level functional message-passing path."""

from __future__ import annotations

from typing import Any

from ..config import FunctionalMessagePassingConfig, RelationConfig
from ..functional_message_passing.layer.layer import FunctionalMessagePassingLayer
from ..functional_message_passing.stack.stack import (
    build_functional_message_passing_stack,
)
from .message_passing_pipeline import (
    MessagePassingPipeline,
    build_functional_message_passing_inputs,
)


def build_message_passing_pipeline_for_inputs(
    *,
    node_state_pipeline: Any,
    source_inputs: Any,
    num_layers: int = 1,
    sharing_policy: str = "independent",
    relation_transform_type: str = "shared",
    dropout: float = 0.0,
) -> MessagePassingPipeline:
    """Build a disabled control or a real relation-aligned FMP stack."""

    if num_layers <= 0:
        raise ValueError("num_layers must be strictly positive.")
    if int(source_inputs.source_graph.num_edges) == 0:
        return MessagePassingPipeline(stack=None)

    node_state_run = node_state_pipeline.forward_with_run(
        source_inputs,
        require_current_contract_versions=False,
    )
    functional_inputs = build_functional_message_passing_inputs(node_state_run)
    relation_names = tuple(
        source_inputs.compiled_relation_registry.relation_names
    )
    if not relation_names:
        raise ValueError("Enabled message passing requires a nonempty registry.")

    message_config = FunctionalMessagePassingConfig(
        enabled=True,
        num_layers=num_layers,
        relation_transform_type=relation_transform_type,
        aggregation_type="mean",
        edge_normalization_type="none",
        attention_enabled=False,
        attention_mode="uniform",
        attention_normalization="target_node_and_relation",
        attention_heads=1,
        attention_head_reduction="mean",
        residual=True,
        layer_norm=True,
        dropout=dropout,
        capture_intermediate_messages=False,
    )
    relation_config = RelationConfig(
        active_relation_names=relation_names,
        gate_enabled=False,
        gate_scope="target_node",
        gate_activation="sigmoid",
        gate_hidden_dim=functional_inputs.hidden_dim,
        use_relation_priors=False,
        relation_prior_strength=0.0,
        allow_control_relations=True,
        allow_control_relations_in_explanations=False,
    )
    message_config.validate()
    message_config.assert_implemented()
    relation_config.validate()
    relation_config.assert_implemented()

    layers = tuple(
        FunctionalMessagePassingLayer.from_config(
            config=message_config,
            relation_config=relation_config,
            source_inputs=functional_inputs,
            diagnostics_enabled=False,
        )
        for _ in range(num_layers)
    )
    stack = build_functional_message_passing_stack(
        layers,
        num_layers=num_layers,
        sharing_policy=sharing_policy,
        default_trace_policy=None,
        diagnostics=None,
        require_uniform_training_mode=True,
    )
    pipeline = MessagePassingPipeline(stack=stack)
    pipeline.validate_source_node_state_run(node_state_run)
    return pipeline


__all__ = ("build_message_passing_pipeline_for_inputs",)
