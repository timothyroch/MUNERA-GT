"""Stage 04 edge-aware message passing and counterfactual diagnostics.

This module is additive.  It does not modify the frozen Stage 03c model,
message-passing, readout, adapter, or loss implementations.  Instead it builds
an opt-in Stage 04 runtime that activates the existing relation gate and
semantic edge-weight path while replacing the bounded attribute-blind attention
scorer with an attribute-aware scorer.

The current present_prediction_v0 graph exposes edge attributes such as
``shared_boundary_m`` and ``centroid_distance_m``.  The scorer uses a stable
construction-time normalization, adds an edge-attribute compatibility term to
hazard-conditioned attention, and learns a positive edge-strength multiplier.
The multiplier is normalized to mean one within each target-node/relation group
so that it changes relative edge strength without introducing an uncontrolled
batch-scale shift.

The standard bounded stack performs grouped-softmax attention followed by mean
aggregation.  To avoid accidental double normalization, the edge-aware layer
multiplies transformed messages by the target in-degree before the existing
mean aggregator.  With one active relation this makes the resulting update an
attention-weighted sum while preserving all existing schemas and audit traces.
"""

from __future__ import annotations

from dataclasses import dataclass, replace as dataclass_replace
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..config import FunctionalMessagePassingConfig, PredictionHeadConfig, RelationConfig
from ..constants import (
    AGGREGATION_MEAN,
    ATTENTION_HEAD_REDUCTION_MEAN,
    ATTENTION_MODE_HAZARD_CONDITIONED,
    ATTENTION_NORMALIZATION_TARGET_NODE_RELATION,
    EDGE_NORMALIZATION_NONE,
    RELATION_GATE_ACTIVATION_SIGMOID,
    RELATION_GATE_SCOPE_TARGET_NODE,
    RELATION_TRANSFORM_PER_RELATION,
)
from ..functional_message_passing.edge_attention.attention_normalization import (
    build_attention_normalizer,
)
from ..functional_message_passing.edge_attention.edge_attention import EdgeAttention
from ..functional_message_passing.edge_attention.multihead import (
    build_attention_head_reducer,
)
from ..functional_message_passing.edge_attention.schemas import (
    EDGE_ATTENTION_SCORE_FUNCTION_ADDITIVE,
    EdgeAttentionScoreOutput,
)
from ..functional_message_passing.edge_attention.score_functions import (
    AdditiveEdgeAttentionScoreFunction,
)
from ..functional_message_passing.layer.layer import (
    FunctionalMessagePassingLayer,
    FunctionalMessagePassingLayerEdgeStages,
)
from ..functional_message_passing.message_builders.schemas import (
    MESSAGE_SEMANTIC_EDGE_POLICY_USE_SOURCE_GRAPH,
)
from ..functional_message_passing.schemas import (
    FunctionalMessagePassingInputs,
    RelationTransformOutput,
)
from ..functional_message_passing.stack.stack import (
    build_functional_message_passing_stack,
)
from ..model.message_passing_pipeline import (
    MessagePassingPipeline,
    build_functional_message_passing_inputs,
)
from ..model.model import build_complete_model
from ..model.model_factory import (
    TrainingReadyRuntimeBundle,
    build_training_ready_runtime,
)
from ..model.readout import NodeRegressionReadout
from .engine import evaluate_epoch
from .metrics import stage04_epoch_metrics
from .step import build_run_metadata


EDGE_AWARE_IMPLEMENTATION_VERSION = "1.1.1"
EDGE_AWARE_COUNTERFACTUAL_MODES = (
    "normal",
    "zero_edges",
    "rewired_sources",
    "zero_edge_attributes",
    "unit_semantic_weights",
)


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(value: Mapping[str, Any]) -> str:
    return sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _signed_log1p(value: torch.Tensor) -> torch.Tensor:
    return torch.sign(value) * torch.log1p(torch.abs(value))


def _probability_logit(value: float) -> float:
    numeric = float(value)
    if not 0.0 < numeric < 1.0:
        raise ValueError("graph delta alpha must lie strictly between 0 and 1.")
    return math.log(numeric / (1.0 - numeric))


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_stats(value: torch.Tensor) -> dict[str, Any]:
    detached = value.detach().double()
    if detached.numel() == 0:
        return {
            "count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "std": None,
        }
    return {
        "count": int(detached.numel()),
        "minimum": float(detached.min().item()),
        "maximum": float(detached.max().item()),
        "mean": float(detached.mean().item()),
        "std": float(detached.std(unbiased=False).item()),
    }


class EdgeAttributeAwareAttentionScoreFunction(
    AdditiveEdgeAttentionScoreFunction
):
    """Hazard-conditioned additive attention with explicit edge attributes."""

    def __init__(
        self,
        *,
        source_inputs: FunctionalMessagePassingInputs,
        hidden_dim: int,
    ) -> None:
        graph = source_inputs.source_graph
        attributes = graph.edge_attributes
        names = tuple(graph.edge_attribute_names)

        if attributes is None:
            raise ValueError(
                "Stage 04 edge-aware attention requires edge_attributes."
            )
        if attributes.ndim != 2 or int(attributes.shape[1]) <= 0:
            raise ValueError(
                "edge_attributes must have shape [E, F] with F > 0."
            )
        if len(names) != int(attributes.shape[1]):
            raise ValueError(
                "edge_attribute_names must exactly match edge attribute width."
            )

        hazard_query = source_inputs.node_hazard_query
        if hazard_query is None or hazard_query.ndim != 2:
            raise ValueError(
                "Stage 04 edge-aware attention requires node_hazard_query."
            )

        super().__init__(
            node_state_dim=source_inputs.hidden_dim,
            hazard_query_dim=int(hazard_query.shape[1]),
            relation_names=source_inputs.relation_names,
            stable_relation_ids=source_inputs.stable_relation_ids,
            hidden_dim=hidden_dim,
            mode=ATTENTION_MODE_HAZARD_CONDITIONED,
            num_heads=1,
        )

        self.edge_attribute_names = names
        self.edge_attribute_dim = int(attributes.shape[1])

        transformed = _signed_log1p(attributes.detach())
        if int(transformed.shape[0]) == 0:
            mean = torch.zeros(
                self.edge_attribute_dim,
                dtype=source_inputs.dtype,
                device=source_inputs.device,
            )
            std = torch.ones_like(mean)
        else:
            mean = transformed.mean(dim=0)
            std = transformed.std(dim=0, unbiased=False).clamp_min(1e-6)

        self.register_buffer("edge_attribute_mean", mean)
        self.register_buffer("edge_attribute_std", std)

        self.edge_attribute_projection = nn.Linear(
            self.edge_attribute_dim,
            self.projection_width,
            bias=False,
        )
        self.edge_strength_head = nn.Sequential(
            nn.Linear(self.edge_attribute_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Start edge attributes as a neutral perturbation. They can learn, but
        # they do not distort a warm-started no-edge solution at step zero.
        nn.init.zeros_(self.edge_attribute_projection.weight)
        linear_modules = [
            module
            for module in self.edge_strength_head.modules()
            if isinstance(module, nn.Linear)
        ]
        for module in linear_modules:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.zeros_(linear_modules[-1].weight)
        if linear_modules[-1].bias is not None:
            nn.init.zeros_(linear_modules[-1].bias)

        self.to(device=source_inputs.device, dtype=source_inputs.dtype)

    @property
    def uses_edge_attributes(self) -> bool:
        return True

    @property
    def input_feature_names(self) -> tuple[str, ...]:
        # EdgeAttentionScoreOutput has a frozen, mode-specific schema for
        # input_feature_names. Edge attributes are genuinely consumed by this
        # scorer, but must be recorded through uses_edge_attributes and
        # architecture_dict rather than appended to that canonical tuple.
        return tuple(super().input_feature_names)

    def _validate_runtime_inputs(
        self,
        source_inputs: FunctionalMessagePassingInputs,
    ) -> None:
        super()._validate_runtime_inputs(source_inputs)
        graph = source_inputs.source_graph
        attributes = graph.edge_attributes
        if attributes is None:
            raise ValueError(
                "The trained edge-aware scorer requires edge_attributes."
            )
        if tuple(graph.edge_attribute_names) != self.edge_attribute_names:
            raise ValueError(
                "Runtime edge_attribute_names differ from the trained scorer."
            )
        if tuple(attributes.shape) != (
            source_inputs.num_edges,
            self.edge_attribute_dim,
        ):
            raise ValueError(
                "Runtime edge_attributes have an incompatible shape."
            )
        if attributes.dtype != source_inputs.dtype:
            raise ValueError("edge_attributes and node state must share dtype.")
        if attributes.device != source_inputs.device:
            raise ValueError("edge_attributes and node state must share device.")
        if not bool(torch.isfinite(attributes).all().item()):
            raise FloatingPointError("edge_attributes contain NaN or infinity.")

    def normalized_edge_attributes(
        self,
        source_inputs: FunctionalMessagePassingInputs,
    ) -> torch.Tensor:
        self._validate_runtime_inputs(source_inputs)
        attributes = source_inputs.source_graph.edge_attributes
        assert attributes is not None
        transformed = _signed_log1p(attributes)
        return (
            transformed - self.edge_attribute_mean
        ) / self.edge_attribute_std

    def projected_edge_attributes(
        self,
        source_inputs: FunctionalMessagePassingInputs,
    ) -> torch.Tensor:
        normalized = self.normalized_edge_attributes(source_inputs)
        projected = self.edge_attribute_projection(normalized)
        return projected.reshape(
            source_inputs.num_edges,
            self.num_heads,
            self.hidden_dim,
        )

    def compatibility_preactivations(
        self,
        source_inputs: FunctionalMessagePassingInputs,
    ) -> torch.Tensor:
        base = super().compatibility_preactivations(source_inputs)
        return base + self.projected_edge_attributes(source_inputs)

    def normalized_edge_strength(
        self,
        source_inputs: FunctionalMessagePassingInputs,
    ) -> torch.Tensor:
        """Return positive edge strength with group-wise mean equal to one."""

        normalized = self.normalized_edge_attributes(source_inputs)
        if source_inputs.num_edges == 0:
            return torch.empty(
                (0,),
                dtype=source_inputs.dtype,
                device=source_inputs.device,
            )

        raw = F.softplus(self.edge_strength_head(normalized).squeeze(-1))
        raw = raw + torch.finfo(raw.dtype).eps

        group_ids = source_inputs.attention_group_id
        num_groups = source_inputs.attention_num_groups
        sums = torch.zeros(
            num_groups,
            dtype=raw.dtype,
            device=raw.device,
        )
        counts = torch.zeros_like(sums)
        sums.index_add_(0, group_ids, raw)
        counts.index_add_(0, group_ids, torch.ones_like(raw))
        means = sums / counts.clamp_min(1.0)
        return raw / means[group_ids].clamp_min(torch.finfo(raw.dtype).eps)

    def architecture_dict(self) -> dict[str, Any]:
        payload = dict(super().architecture_dict())
        payload.update(
            {
                "stage04_edge_aware_version": EDGE_AWARE_IMPLEMENTATION_VERSION,
                "uses_edge_attributes": True,
                "edge_attribute_names": list(self.edge_attribute_names),
                "edge_attribute_dim": self.edge_attribute_dim,
                "edge_attribute_preprocessing": "signed_log1p_then_fixed_standardization",
                "edge_attribute_attention_term": (
                    "W_edge normalized_edge_attributes"
                ),
                "edge_strength_policy": (
                    "softplus_mlp_then_target_relation_group_mean_one"
                ),
            }
        )
        return payload

    def forward(
        self,
        source_inputs: FunctionalMessagePassingInputs,
    ) -> EdgeAttentionScoreOutput:
        self.assert_finite_parameters()
        self._validate_runtime_inputs(source_inputs)
        raw_scores = self.score_tensor(source_inputs)
        return EdgeAttentionScoreOutput(
            raw_scores_by_head=raw_scores,
            source_inputs=source_inputs,
            relation_names=self.relation_names,
            stable_relation_ids=self.stable_relation_ids,
            compiled_relation_registry_fingerprint=(
                source_inputs.compiled_relation_registry.fingerprint()
            ),
            attention_mode=self.mode,
            score_function=EDGE_ATTENTION_SCORE_FUNCTION_ADDITIVE,
            input_feature_names=self.input_feature_names,
            encoder_architecture_fingerprint=self.architecture_fingerprint(),
            parameter_fingerprint=self.parameter_fingerprint(),
        )


class Stage04EdgeAwareAttention(EdgeAttention):
    """EdgeAttention provenance that explicitly records attribute use."""

    def architecture_dict(self) -> dict[str, Any]:
        payload = dict(super().architecture_dict())
        payload["edge_attributes_used"] = True
        payload["stage04_edge_aware_version"] = EDGE_AWARE_IMPLEMENTATION_VERSION
        return payload


class Stage04EdgeAwareFunctionalMessagePassingLayer(
    FunctionalMessagePassingLayer
):
    """Edge-aware graph delta with conservative learned residual mixing."""

    def __init__(
        self,
        *,
        initial_graph_delta_alpha: float = 0.01,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.initial_graph_delta_alpha = float(initial_graph_delta_alpha)
        self.graph_delta_logit = nn.Parameter(
            torch.tensor(
                [
                    _probability_logit(self.initial_graph_delta_alpha),
                ],
                dtype=torch.float32,
            )
        )

    @property
    def graph_delta_alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.graph_delta_logit)

    def numerical_architecture_dict(self) -> dict[str, Any]:
        payload = dict(super().numerical_architecture_dict())
        payload.update(
            {
                "stage04_edge_aware_version": EDGE_AWARE_IMPLEMENTATION_VERSION,
                "edge_attribute_strength_enabled": True,
                "attention_mean_aggregation_compensation": (
                    "multiply_edge_messages_by_target_in_degree"
                ),
                "root_neighbor_mixing": (
                    "source_state_plus_sigmoid_alpha_times_graph_delta"
                ),
                "initial_graph_delta_alpha": self.initial_graph_delta_alpha,
                "graph_delta_alpha_constraint": "sigmoid_logit_in_open_unit_interval",
                "post_residual_layer_normalization": False,
            }
        )
        return payload

    def compute_edge_stages(
        self,
        source_inputs: FunctionalMessagePassingInputs,
    ) -> FunctionalMessagePassingLayerEdgeStages:
        self._validate_source_inputs(source_inputs)

        relation_transform = self.relation_transforms(source_inputs)
        edge_normalization = self.edge_normalization(source_inputs)
        relation_gate = (
            self.relation_gate(source_inputs)
            if self.relation_gate is not None
            else None
        )
        edge_attention = (
            self.edge_attention(source_inputs)
            if self.edge_attention is not None
            else None
        )

        scorer = None
        if self.edge_attention is not None:
            scorer = self.edge_attention.score_function
        if not isinstance(scorer, EdgeAttributeAwareAttentionScoreFunction):
            raise TypeError(
                "Stage04EdgeAwareFunctionalMessagePassingLayer requires an "
                "EdgeAttributeAwareAttentionScoreFunction."
            )

        edge_strength = scorer.normalized_edge_strength(source_inputs)
        if source_inputs.num_edges == 0:
            target_in_degree = edge_strength
        else:
            incoming = torch.bincount(
                source_inputs.target_index,
                minlength=source_inputs.num_nodes,
            ).to(dtype=source_inputs.dtype)
            target_in_degree = incoming[source_inputs.target_index]

        combined_scale = (
            edge_strength
            * target_in_degree
            * self.graph_delta_alpha.to(
                dtype=edge_strength.dtype,
                device=edge_strength.device,
            )
        )
        transformed = relation_transform.transformed_source_state * (
            combined_scale.unsqueeze(-1)
        )
        relation_transform = RelationTransformOutput(
            transformed_source_state=transformed,
            source_inputs=source_inputs,
            transform_mode=(
                relation_transform.transform_mode
                + "+stage04_edge_attribute_strength_and_attention_mean_compensation"
            ),
            encoder_architecture_fingerprint=_fingerprint(
                {
                    "base": relation_transform.encoder_architecture_fingerprint,
                    "edge_attention": scorer.architecture_fingerprint(),
                    "target_in_degree_compensation": True,
                }
            ),
            parameter_fingerprint=_fingerprint(
                {
                    "base_relation_transform": (
                        relation_transform.parameter_fingerprint
                    ),
                    "edge_aware_attention": scorer.parameter_fingerprint(),
                }
            ),
            relation_parameter_fingerprints=(
                relation_transform.relation_parameter_fingerprints
            ),
        )

        message_builder_run = self.message_builder.run_complete(
            relation_transform=relation_transform,
            edge_normalization=edge_normalization,
            relation_gate=relation_gate,
            edge_attention=edge_attention,
            source_inputs=source_inputs,
        )
        stages = FunctionalMessagePassingLayerEdgeStages(
            relation_transform=relation_transform,
            edge_normalization=edge_normalization,
            relation_gate=relation_gate,
            edge_attention=edge_attention,
            message_builder_run=message_builder_run,
        )
        self._validate_edge_stages(stages, source_inputs=source_inputs)
        return stages


@dataclass(frozen=True, slots=True)
class Stage04EdgeAwareOptions:
    attention_hidden_dim: int = 64
    relation_gate_hidden_dim: int = 64
    consume_semantic_edge_weights: bool = True
    initial_graph_delta_alpha: float = 0.01

    def validate(self) -> None:
        if self.attention_hidden_dim <= 0:
            raise ValueError("attention_hidden_dim must be positive.")
        if self.relation_gate_hidden_dim <= 0:
            raise ValueError("relation_gate_hidden_dim must be positive.")
        _probability_logit(self.initial_graph_delta_alpha)


def _build_edge_aware_layer(
    *,
    message_config: FunctionalMessagePassingConfig,
    relation_config: RelationConfig,
    functional_inputs: FunctionalMessagePassingInputs,
    options: Stage04EdgeAwareOptions,
) -> Stage04EdgeAwareFunctionalMessagePassingLayer:
    # Build all frozen Stage 03c components except attention.  A configuration
    # with disabled attention is used only as a component factory; the returned
    # Stage 04 layer receives its explicit attribute-aware attention module.
    component_config = FunctionalMessagePassingConfig(
        enabled=True,
        num_layers=message_config.num_layers,
        relation_transform_type=message_config.relation_transform_type,
        aggregation_type=message_config.aggregation_type,
        edge_normalization_type=message_config.edge_normalization_type,
        attention_enabled=False,
        attention_mode="uniform",
        attention_normalization=message_config.attention_normalization,
        attention_heads=1,
        attention_head_reduction=message_config.attention_head_reduction,
        residual=message_config.residual,
        layer_norm=message_config.layer_norm,
        dropout=message_config.dropout,
        capture_intermediate_messages=message_config.capture_intermediate_messages,
    )
    base = FunctionalMessagePassingLayer.from_config(
        config=component_config,
        relation_config=relation_config,
        source_inputs=functional_inputs,
        semantic_edge_policy=(
            MESSAGE_SEMANTIC_EDGE_POLICY_USE_SOURCE_GRAPH
            if options.consume_semantic_edge_weights
            else "ignore"
        ),
        diagnostics_enabled=False,
    )

    scorer = EdgeAttributeAwareAttentionScoreFunction(
        source_inputs=functional_inputs,
        hidden_dim=options.attention_hidden_dim,
    )
    attention = Stage04EdgeAwareAttention(
        score_function=scorer,
        normalizer=build_attention_normalizer(config=message_config),
        head_reducer=build_attention_head_reducer(config=message_config),
    )

    layer = Stage04EdgeAwareFunctionalMessagePassingLayer(
        initial_graph_delta_alpha=options.initial_graph_delta_alpha,
        relation_transforms=base.relation_transforms,
        edge_normalization=base.edge_normalization,
        relation_gate=base.relation_gate,
        edge_attention=attention,
        message_builder=base.message_builder,
        aggregator=base.aggregator,
        residual_updater=base.residual_updater,
        normalizer=base.normalizer,
        default_trace_policy=base.default_trace_policy,
        diagnostics=base.diagnostics,
    )
    return layer.to(
        device=functional_inputs.device,
        dtype=functional_inputs.dtype,
    )


def build_stage04_runtime(
    *,
    adapter: Any,
    graph_indices: tuple[int, ...],
    relation_variant: str,
    prediction_head_type: str,
    random_seed: int,
    num_message_passing_layers: int = 1,
    message_passing_dropout: float = 0.0,
    edge_aware: bool = False,
    edge_attention_hidden_dim: int = 64,
    relation_gate_hidden_dim: int = 64,
    consume_semantic_edge_weights: bool = True,
    initial_graph_delta_alpha: float = 0.01,
) -> tuple[TrainingReadyRuntimeBundle, Any]:
    """Build the unchanged Stage 03c runtime or the opt-in Stage 04 edge path."""

    if not edge_aware or relation_variant == "no_edge":
        return build_training_ready_runtime(
            adapter=adapter,
            graph_indices=graph_indices,
            relation_variant=relation_variant,
            prediction_head_type=prediction_head_type,
            random_seed=random_seed,
            num_message_passing_layers=num_message_passing_layers,
            message_passing_dropout=message_passing_dropout,
        )

    options = Stage04EdgeAwareOptions(
        attention_hidden_dim=edge_attention_hidden_dim,
        relation_gate_hidden_dim=relation_gate_hidden_dim,
        consume_semantic_edge_weights=consume_semantic_edge_weights,
        initial_graph_delta_alpha=initial_graph_delta_alpha,
    )
    options.validate()

    from ..data import present_prediction_v0_adapter as stage03b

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
    if source_inputs.source_graph.num_edges <= 0:
        raise ValueError("Edge-aware runtime requires a nonempty graph.")
    if source_inputs.source_graph.edge_attributes is None:
        raise ValueError(
            "Edge-aware runtime requires a relation variant with edge attributes."
        )

    node_state_pipeline = common.complete_model.node_state_pipeline
    node_state_run = node_state_pipeline.forward_with_run(
        source_inputs,
        require_current_contract_versions=False,
    )
    functional_inputs = build_functional_message_passing_inputs(node_state_run)
    relation_names = tuple(
        source_inputs.compiled_relation_registry.relation_names
    )

    message_config = FunctionalMessagePassingConfig(
        enabled=True,
        num_layers=num_message_passing_layers,
        relation_transform_type=RELATION_TRANSFORM_PER_RELATION,
        aggregation_type=AGGREGATION_MEAN,
        edge_normalization_type=EDGE_NORMALIZATION_NONE,
        attention_enabled=True,
        attention_mode=ATTENTION_MODE_HAZARD_CONDITIONED,
        attention_normalization=ATTENTION_NORMALIZATION_TARGET_NODE_RELATION,
        attention_heads=1,
        attention_head_reduction=ATTENTION_HEAD_REDUCTION_MEAN,
        residual=True,
        # Exact no-edge anchoring requires alpha -> 0 to return the source
        # node state itself, not LayerNorm(source node state).
        layer_norm=False,
        dropout=message_passing_dropout,
        capture_intermediate_messages=False,
    )
    relation_config = RelationConfig(
        active_relation_names=relation_names,
        gate_enabled=True,
        gate_scope=RELATION_GATE_SCOPE_TARGET_NODE,
        gate_activation=RELATION_GATE_ACTIVATION_SIGMOID,
        gate_hidden_dim=relation_gate_hidden_dim,
        use_relation_priors=False,
        relation_prior_strength=0.0,
        allow_control_relations=True,
        allow_control_relations_in_explanations=False,
    )

    layers = tuple(
        _build_edge_aware_layer(
            message_config=message_config,
            relation_config=relation_config,
            functional_inputs=functional_inputs,
            options=options,
        )
        for _ in range(num_message_passing_layers)
    )
    stack = build_functional_message_passing_stack(
        layers,
        num_layers=num_message_passing_layers,
        sharing_policy="independent",
        default_trace_policy=None,
        diagnostics=None,
        require_uniform_training_mode=True,
    )
    message_passing_pipeline = MessagePassingPipeline(stack=stack)
    message_passing_pipeline.validate_source_node_state_run(node_state_run)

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




def warm_start_stage04_from_checkpoint(
    runtime_bundle: Any,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Load the proven no-edge encoder/readout while preserving graph modules."""

    source = Path(checkpoint_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint does not exist: {source}")

    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(source, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError("Warm-start checkpoint root must be a mapping.")
    model_states = payload.get("model_states")
    if not isinstance(model_states, Mapping):
        raise ValueError("Warm-start checkpoint has no model_states mapping.")

    modules = runtime_bundle.state_modules()
    loaded: dict[str, list[str]] = {}

    for module_name in ("hazard_embedding", "hazard_query_encoder"):
        source_state = model_states.get(module_name)
        if not isinstance(source_state, Mapping):
            raise ValueError(
                f"Warm-start checkpoint lacks {module_name!r} state."
            )
        modules[module_name].load_state_dict(dict(source_state), strict=True)
        loaded[module_name] = sorted(str(name) for name in source_state)

    source_complete = model_states.get("complete_model")
    if not isinstance(source_complete, Mapping):
        raise ValueError("Warm-start checkpoint lacks complete_model state.")
    target_complete = modules["complete_model"].state_dict()
    prefixes = ("node_state_pipeline.", "readout.")
    copied: list[str] = []
    for name, value in source_complete.items():
        if not str(name).startswith(prefixes):
            continue
        if name not in target_complete:
            raise ValueError(
                f"Warm-start parameter {name!r} is absent from target model."
            )
        if tuple(target_complete[name].shape) != tuple(value.shape):
            raise ValueError(
                f"Warm-start shape mismatch for {name!r}: "
                f"{tuple(value.shape)} != {tuple(target_complete[name].shape)}."
            )
        target_complete[name] = value
        copied.append(str(name))
    if not copied:
        raise ValueError("Warm start copied no complete-model parameters.")
    modules["complete_model"].load_state_dict(target_complete, strict=True)
    loaded["complete_model"] = sorted(copied)

    graph_parameter_names = sorted(
        name
        for name, _ in modules["complete_model"].named_parameters()
        if name.startswith("message_passing_pipeline.")
    )
    return {
        "schema_version": "1.0",
        "checkpoint_path": str(source),
        "checkpoint_sha256": _sha256_file(source),
        "checkpoint_epoch": payload.get("epoch"),
        "loaded_parameter_names": loaded,
        "loaded_parameter_count": sum(len(names) for names in loaded.values()),
        "preserved_random_graph_parameter_names": graph_parameter_names,
        "preserved_random_graph_parameter_count": len(graph_parameter_names),
        "policy": (
            "strict_hazard_modules_plus_node_state_and_readout_only;"
            "graph_message_parameters_remain_new"
        ),
    }


def _replace_graph(source_inputs: Any, **changes: Any) -> Any:
    graph = dataclass_replace(source_inputs.source_graph, **changes)
    if hasattr(source_inputs, "replace"):
        return source_inputs.replace(source_graph=graph)
    return dataclass_replace(source_inputs, source_graph=graph)


def _degree_preserving_simple_rewire(
    edge_index: torch.Tensor,
    edge_batch_index: torch.Tensor,
    edge_relation_type: torch.Tensor,
    *,
    seed: int,
    batch_index: int,
) -> torch.Tensor:
    """Deterministic directed double-edge swaps without loops or duplicates.

    Swaps are confined to one packed graph and relation type, preserving every
    node's in/out degree within each typed relation.  Starting from a simple
    graph and accepting only simple proposals guarantees a valid control.
    """

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E].")
    edge_count = int(edge_index.shape[1])
    if edge_batch_index.shape != (edge_count,):
        raise ValueError("edge_batch_index must align with edges.")
    if edge_relation_type.shape != (edge_count,):
        raise ValueError("edge_relation_type must align with edges.")
    rewired = edge_index.detach().cpu().clone()
    graph_ids = edge_batch_index.detach().cpu()
    relation_ids = edge_relation_type.detach().cpu()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 1_000_003 * int(batch_index))

    groups = sorted(
        {
            (int(graph_id), int(relation_id))
            for graph_id, relation_id in zip(
                graph_ids.tolist(), relation_ids.tolist(), strict=True
            )
        }
    )
    for graph_id, relation_id in groups:
        selector = torch.nonzero(
            (graph_ids == graph_id) & (relation_ids == relation_id),
            as_tuple=False,
        ).flatten()
        group_edge_count = int(selector.numel())
        if group_edge_count < 2:
            continue
        pairs = [
            (int(rewired[0, position]), int(rewired[1, position]))
            for position in selector.tolist()
        ]
        occupied = set(pairs)
        if len(occupied) != len(pairs):
            raise ValueError("Simple rewiring requires duplicate-free input edges.")
        if any(source == target for source, target in pairs):
            raise ValueError("Simple rewiring requires loop-free input edges.")

        target_swaps = 2 * group_edge_count
        maximum_attempts = 12 * group_edge_count
        accepted = 0
        for _ in range(maximum_attempts):
            if accepted >= target_swaps:
                break
            choices = torch.randint(
                group_edge_count, (2,), generator=generator
            ).tolist()
            if choices[0] == choices[1]:
                continue
            left_position = int(selector[choices[0]])
            right_position = int(selector[choices[1]])
            source_left, target_left = (
                int(rewired[0, left_position]),
                int(rewired[1, left_position]),
            )
            source_right, target_right = (
                int(rewired[0, right_position]),
                int(rewired[1, right_position]),
            )
            if source_left == source_right or target_left == target_right:
                continue
            proposed_left = (source_right, target_left)
            proposed_right = (source_left, target_right)
            if (
                proposed_left[0] == proposed_left[1]
                or proposed_right[0] == proposed_right[1]
                or proposed_left == proposed_right
            ):
                continue
            original_left = (source_left, target_left)
            original_right = (source_right, target_right)
            occupied.remove(original_left)
            occupied.remove(original_right)
            valid = (
                proposed_left not in occupied and proposed_right not in occupied
            )
            if valid:
                rewired[:, left_position] = torch.tensor(proposed_left)
                rewired[:, right_position] = torch.tensor(proposed_right)
                occupied.add(proposed_left)
                occupied.add(proposed_right)
                accepted += 1
            else:
                occupied.add(original_left)
                occupied.add(original_right)

    return rewired.to(device=edge_index.device)


def _counterfactual_source_inputs(
    source_inputs: Any,
    *,
    mode: str,
    seed: int,
    batch_index: int,
) -> Any:
    graph = source_inputs.source_graph
    if mode == "normal":
        return source_inputs
    if mode == "zero_edge_attributes":
        attributes = graph.edge_attributes
        if attributes is None:
            return source_inputs
        return _replace_graph(
            source_inputs,
            edge_attributes=torch.zeros_like(attributes),
        )
    if mode == "unit_semantic_weights":
        weights = graph.semantic_edge_weight
        if weights is None:
            return source_inputs
        return _replace_graph(
            source_inputs,
            semantic_edge_weight=torch.ones_like(weights),
        )
    if mode == "zero_edges":
        attributes = graph.edge_attributes
        if attributes is None:
            raise ValueError(
                "zero_edges requires the edge-aware graph attributes."
            )
        weights = graph.semantic_edge_weight
        empty_weights = (
            weights.new_empty((0,))
            if weights is not None
            else attributes.new_empty((0,))
        )
        return _replace_graph(
            source_inputs,
            edge_index=torch.empty(
                (2, 0), dtype=torch.long, device=graph.edge_index.device
            ),
            edge_relation_type=torch.empty(
                (0,), dtype=torch.long, device=graph.edge_relation_type.device
            ),
            edge_batch_index=torch.empty(
                (0,), dtype=torch.long, device=graph.edge_batch_index.device
            ),
            edge_attributes=attributes.new_empty((0, attributes.shape[1])),
            semantic_edge_weight=empty_weights,
            external_edge_ids=(),
        )
    if mode == "rewired_sources":
        edge_batch = graph.edge_batch_index
        if edge_batch is None:
            raise ValueError("rewired_sources requires edge_batch_index.")
        edge_index = _degree_preserving_simple_rewire(
            graph.edge_index,
            edge_batch,
            graph.edge_relation_type,
            seed=seed,
            batch_index=batch_index,
        )
        external_edge_ids = tuple(
            f"rewired:{batch_index}:{position}:{int(source)}->{int(target)}"
            for position, (source, target) in enumerate(
                edge_index.detach().cpu().T.tolist()
            )
        )
        return _replace_graph(
            source_inputs,
            edge_index=edge_index,
            external_edge_ids=external_edge_ids,
        )
    raise ValueError(f"Unknown edge counterfactual mode {mode!r}.")


def _counterfactual_loader(
    data_loader: Iterable[Any],
    *,
    mode: str,
    seed: int,
) -> Iterable[Any]:
    for batch_index, source_inputs in enumerate(data_loader):
        yield _counterfactual_source_inputs(
            source_inputs,
            mode=mode,
            seed=seed,
            batch_index=batch_index,
        )


def evaluate_edge_counterfactuals(
    runtime_bundle: Any,
    data_loader: Iterable[Any],
    *,
    epoch: int,
    split: str,
    loss_name: str,
    experiment_name: str,
    run_id_prefix: str,
    random_seed: int,
    run_configuration: Mapping[str, Any],
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate normal, rewired, no-edge, and edge-coefficient ablations."""

    results: dict[str, Any] = {}
    for mode in EDGE_AWARE_COUNTERFACTUAL_MODES:
        result = evaluate_epoch(
            runtime_bundle,
            _counterfactual_loader(
                data_loader,
                mode=mode,
                seed=random_seed,
            ),
            epoch=epoch,
            split=f"{split}:{mode}",
            loss_name=loss_name,
            experiment_name=experiment_name,
            run_id_prefix=f"{run_id_prefix}:edge-counterfactual:{mode}",
            random_seed=random_seed,
            run_configuration=run_configuration,
            metric_fn=stage04_epoch_metrics,
            max_batches=max_batches,
            require_current_contract_versions=False,
        )
        results[mode] = {
            "loss": float(result.loss),
            **{name: float(value) for name, value in result.metrics.items()},
            "batch_count": int(result.batch_count),
            "graph_count": int(result.graph_count),
            "node_count": int(result.node_count),
            "supervised_count": int(result.supervised_count),
        }

    normal = results["normal"]
    for mode, values in results.items():
        values["delta_vs_normal"] = {
            name: float(values[name]) - float(normal[name])
            for name in (
                "loss",
                "mae",
                "rmse",
                "spearman",
                "ndcg_at_100",
                "global_ndcg_at_100",
                "top_10_percent_overlap",
                "global_top_10_percent_overlap",
            )
            if name in values and name in normal
        }
    return {
        "schema_version": "1.0",
        "edge_aware_implementation_version": EDGE_AWARE_IMPLEMENTATION_VERSION,
        "split": split,
        "rewired_sources_policy": (
            "deterministic_typed_directed_double_edge_swap;"
            "exact_in_out_degree;no_self_loops;no_duplicate_arcs"
        ),
        "modes": results,
    }


def _normalized_attention_entropy(edge_attention_output: Any) -> dict[str, Any]:
    weights = edge_attention_output.normalized_weights_by_head
    group_ids = edge_attention_output.group_ids
    counts = edge_attention_output.group_counts
    if weights.numel() == 0:
        return _tensor_stats(torch.empty(0, dtype=torch.float64))

    per_edge_entropy = -(weights.clamp_min(torch.finfo(weights.dtype).eps).log() * weights)
    entropy = torch.zeros(
        (int(counts.shape[0]), int(weights.shape[1])),
        dtype=weights.dtype,
        device=weights.device,
    )
    entropy.index_add_(0, group_ids, per_edge_entropy)

    nonempty = counts > 0
    normalizer = counts.to(weights.dtype).clamp_min(1.0).log().unsqueeze(-1)
    normalized = torch.zeros_like(entropy)
    multi = counts > 1
    normalized[multi] = entropy[multi] / normalizer[multi]
    selected = normalized[nonempty]
    return _tensor_stats(selected)


def capture_edge_aware_diagnostics(
    runtime_bundle: Any,
    source_inputs: Any,
    *,
    experiment_name: str,
    run_id: str,
    random_seed: int,
    run_configuration: Mapping[str, Any],
) -> dict[str, Any]:
    """Capture target-node gate, edge attention, and attribute-strength stats."""

    runtime_bundle.train(False)
    metadata = build_run_metadata(
        source_inputs,
        experiment_name=experiment_name,
        run_id=run_id,
        random_seed=random_seed,
        configuration=dict(run_configuration),
    )
    with torch.no_grad():
        complete_run = runtime_bundle.complete_model.forward_with_run(
            source_inputs,
            run_metadata=metadata,
            require_current_contract_versions=False,
            message_passing_audit_mode=True,
        )

    stack_run = complete_run.message_passing_run.stack_run
    if stack_run is None or stack_run.internal_output.audit_trace is None:
        raise RuntimeError("Edge-aware diagnostic trace was not produced.")

    stack = runtime_bundle.complete_model.message_passing_pipeline.stack
    assert stack is not None
    layers: list[dict[str, Any]] = []
    for depth, layer_run in enumerate(
        stack_run.internal_output.audit_trace.layer_runs
    ):
        layer = stack.layer_for_depth(depth)
        scorer = layer.edge_attention.score_function
        if not isinstance(scorer, EdgeAttributeAwareAttentionScoreFunction):
            raise TypeError("Unexpected edge-aware scorer type.")

        gate_output = layer_run.edge_stages.relation_gate
        attention_output = layer_run.edge_stages.edge_attention
        if gate_output is None or attention_output is None:
            raise RuntimeError("Edge-aware layer omitted gate or attention output.")

        strength = scorer.normalized_edge_strength(layer_run.source_inputs)
        layers.append(
            {
                "depth": depth,
                "relation_gate": _tensor_stats(gate_output.edge_gate_values),
                "attention_edge_weights": _tensor_stats(
                    attention_output.edge_weights
                ),
                "attention_normalized_entropy": (
                    _normalized_attention_entropy(attention_output)
                ),
                "edge_attribute_strength": _tensor_stats(strength),
                "graph_delta_alpha": float(
                    layer.graph_delta_alpha.detach().cpu().item()
                ),
                "graph_delta_logit": float(
                    layer.graph_delta_logit.detach().cpu().item()
                ),
                "initial_graph_delta_alpha": (
                    layer.initial_graph_delta_alpha
                ),
                "edge_attribute_names": list(scorer.edge_attribute_names),
                "semantic_edge_policy": layer.semantic_edge_policy,
            }
        )

    return {
        "schema_version": "1.0",
        "edge_aware_implementation_version": EDGE_AWARE_IMPLEMENTATION_VERSION,
        "layers": layers,
    }


__all__ = (
    "EDGE_AWARE_COUNTERFACTUAL_MODES",
    "EDGE_AWARE_IMPLEMENTATION_VERSION",
    "EdgeAttributeAwareAttentionScoreFunction",
    "Stage04EdgeAwareAttention",
    "Stage04EdgeAwareFunctionalMessagePassingLayer",
    "Stage04EdgeAwareOptions",
    "build_stage04_runtime",
    "capture_edge_aware_diagnostics",
    "evaluate_edge_counterfactuals",
    "warm_start_stage04_from_checkpoint",
)
