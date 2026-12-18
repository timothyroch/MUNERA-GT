"""Explicit first-experiment G2.2 architecture factory.

This module is additive and uses the existing UGNN modules and schemas.  It
contains no data loading, training loop, hook export, or test evaluation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable
import importlib

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class G22FirstExperimentArchitectureConfig:
    schema_version: str = "1.0.3"
    current_view: str = "g22_current_full"
    current_raw_feature_count: int = 445
    current_model_channel_count: int = 890
    history_view: str = "full_311_era5_overflow"
    history_feature_count: int = 137
    history_length: int = 12
    relation_view: str = "full_multi_relation"
    relation_names: tuple[str, ...] = (
        "spatial_adjacency",
        "d8_surface_flow",
        "shared_cuvette",
    )
    stable_relation_ids: tuple[int, ...] = (200, 210, 220)
    relation_edge_counts_per_graph: tuple[int, ...] = (2300, 2138, 2540)
    relation_edge_attribute_dims: tuple[int, ...] = (3, 12, 9)
    relation_symmetric: tuple[bool, ...] = (True, False, True)
    hazard_name: str = "pluvial_flood"
    stable_hazard_id: int = 120
    hazard_embedding_dim: int = 32
    hazard_query_dim: int = 64
    base_sequence_encoder_type: str = "temporal_mlp"
    base_sequence_hidden_dim: int = 64
    base_sequence_output_dim: int = 64
    base_sequence_num_hidden_layers: int = 1
    base_sequence_dropout: float = 0.0
    base_pooling: str = "masked_mean"
    base_pooling_output_dim: int = 64
    ordered_encoder_type: str = "gru"
    ordered_hidden_dim: int = 128
    ordered_num_layers: int = 1
    ordered_dropout: float = 0.05
    ordered_pooling: str = "last_valid_hidden_state"
    ordered_mask_handling: str = "compact_valid_positions_in_chronological_order"
    padding_direction: str = "left"
    message_passing_layers: int = 1
    relation_transform_type: str = "relation_specific"
    message_aggregation: str = "mean"
    message_attention_enabled: bool = False
    message_gate_enabled: bool = False
    message_residual: bool = True
    message_layer_norm: bool = True
    message_dropout: float = 0.0
    autoregressive_hidden_dim: int = 64
    factorized_hidden_dim: int = 128
    graph_delta_initial_alpha: float = 0.0
    prediction_head_type: str = "regression"
    prediction_hidden_dim: int = 64
    frozen_parameter_prefixes: tuple[str, ...] = (
        "hazard_embedding.",
    )

    def validate(self) -> None:
        if self.current_view != "g22_current_full":
            raise ValueError("Stage 05a requires g22_current_full.")
        if self.current_model_channel_count != 890:
            raise ValueError("Current model width must be 890.")
        if self.history_view != "full_311_era5_overflow":
            raise ValueError("Stage 05a requires full_311_era5_overflow.")
        if self.history_feature_count != 137 or self.history_length != 12:
            raise ValueError("History contract must be 12 x 137.")
        if self.ordered_encoder_type != "gru":
            raise ValueError("The first G2.2 experiment explicitly uses GRU.")
        if self.padding_direction != "left":
            raise ValueError("The sealed history uses left padding.")
        if self.relation_names != (
            "spatial_adjacency", "d8_surface_flow", "shared_cuvette"
        ):
            raise ValueError("Unexpected first-experiment relations.")
        if self.stable_relation_ids != (200, 210, 220):
            raise ValueError("Unexpected stable relation IDs.")
        if self.relation_edge_counts_per_graph != (2300, 2138, 2540):
            raise ValueError("Unexpected per-graph relation edge counts.")
        if self.relation_edge_attribute_dims != (3, 12, 9):
            raise ValueError("Unexpected relation edge-attribute dimensions.")
        if self.relation_symmetric != (True, False, True):
            raise ValueError("Unexpected relation directionality contract.")
        if self.relation_transform_type != "relation_specific":
            raise ValueError(
                "The first G2.2 experiment requires the canonical "
                "relation_specific transform mode."
            )
        if self.message_aggregation != "mean":
            raise ValueError("The first G2.2 experiment requires mean aggregation.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(slots=True)
class G22ArchitectureRuntimeBundle:
    hazard_embedding: nn.Module
    hazard_query_encoder: nn.Module
    complete_model: nn.Module
    config: G22FirstExperimentArchitectureConfig

    def state_modules(self) -> dict[str, nn.Module]:
        return {
            "hazard_embedding": self.hazard_embedding,
            "hazard_query_encoder": self.hazard_query_encoder,
            "complete_model": self.complete_model,
        }

    def parameters(self) -> Iterable[nn.Parameter]:
        seen: set[int] = set()
        for module in self.state_modules().values():
            for parameter in module.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield parameter

    def train(self, mode: bool = True) -> "G22ArchitectureRuntimeBundle":
        for module in self.state_modules().values():
            module.train(mode)
        return self


def build_g22_hazard_modules(
    config: G22FirstExperimentArchitectureConfig,
    *,
    random_seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[nn.Module, nn.Module]:
    config.validate()
    torch.manual_seed(int(random_seed))
    embeddings = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "hazard.hazard_embeddings"
    )
    query_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "hazard.hazard_query_encoder"
    )
    registry_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "hazard.hazard_registry"
    )
    embedding = embeddings.HazardEmbeddingLayer.from_hazard_registry(
        embedding_dim=config.hazard_embedding_dim,
        hazard_registry=registry_module.DEFAULT_HAZARD_REGISTRY,
        mode="learned",
        unknown_policy="error",
        include_fallback_hazard=False,
        initialization="normal",
        initialization_std=0.02,
        initialization_seed=int(random_seed),
        require_training_supported_hazards=False,
        allow_partially_data_backed_for_training=True,
    ).to(device=device, dtype=dtype)
    query = query_module.HazardQueryEncoder(
        hazard_embedding_dim=config.hazard_embedding_dim,
        output_dim=config.hazard_query_dim,
        component_dim=16,
        use_month_context=True,
        use_forecast_horizon=True,
        dropout=0.0,
    ).to(device=device, dtype=dtype)
    return embedding, query


def _move_module_to_runtime(
    module: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    module_name: str,
) -> nn.Module:
    """Move one complete module tree to a single floating runtime.

    The G2.2 message-passing stack combines relation transforms and a learned
    layer normalizer.  Those submodules are constructed independently, so
    moving only the relation transforms can leave the stack split across CPU
    and CUDA.  This helper moves the complete registered module tree and then
    verifies all floating parameters and buffers share the requested device
    and dtype before the model constructor validates its configuration.
    """

    if not isinstance(module, nn.Module):
        raise TypeError(f"{module_name} must be an nn.Module.")

    resolved_device = torch.device(device)
    moved = module.to(device=resolved_device, dtype=dtype)
    floating_tensors = tuple(
        tensor
        for tensor in (*tuple(moved.parameters()), *tuple(moved.buffers()))
        if tensor.dtype.is_floating_point
    )
    observed_devices = {tensor.device for tensor in floating_tensors}
    observed_dtypes = {tensor.dtype for tensor in floating_tensors}

    if observed_devices and observed_devices != {resolved_device}:
        raise RuntimeError(
            f"{module_name} did not reach one requested device: "
            f"requested={resolved_device}, observed={sorted(map(str, observed_devices))}."
        )
    if observed_dtypes and observed_dtypes != {dtype}:
        raise RuntimeError(
            f"{module_name} did not reach one requested dtype: "
            f"requested={dtype}, observed={sorted(map(str, observed_dtypes))}."
        )
    return moved


def _build_base_model(
    config: G22FirstExperimentArchitectureConfig,
    *,
    source_inputs: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    memory_config_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config"
    )
    temporal_pooling_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.schemas.temporal_pooling"
    )
    urban_schema_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.schemas.urban_memory"
    )
    urban_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.urban_memory_encoder.urban_memory_encoder"
    )
    hazard_orch_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.hazard_queried_memory.hazard_queried_memory"
    )
    hazard_fusion_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.hazard_queried_memory.memory_fusion"
    )
    hazard_schema_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.hazard_queried_memory.schemas"
    )
    fusion_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "fusion.node_state_fusion"
    )
    node_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.node_state_pipeline"
    )
    model_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.model"
    )
    readout_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.readout"
    )
    config_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.config"
    )

    memory_config = memory_config_module.UrbanMemoryConfig(
        history_inputs=memory_config_module.HistoryInputConfig(
            padding_direction=config.padding_direction,
            missing_value_policy="finite_placeholder_with_mask",
            zero_length_policy="error",
        ),
        sequence_encoder=memory_config_module.TemporalSequenceEncoderConfig.temporal_mlp(
            input_dim=config.history_feature_count,
            hidden_dim=config.base_sequence_hidden_dim,
            output_dim=config.base_sequence_output_dim,
            num_hidden_layers=config.base_sequence_num_hidden_layers,
            dropout=config.base_sequence_dropout,
        ),
        assembly_policy=urban_schema_module.UrbanMemoryAssemblyPolicy.SEQUENCE_WITH_GENERIC_POOLING,
        temporal_pooling=memory_config_module.TemporalPoolingConfig(
            kind=temporal_pooling_module.TemporalPoolingKind.MASKED_MEAN,
            output_dim=config.base_pooling_output_dim,
            project_output=False,
            num_heads=1,
            dropout=0.0,
            zero_history_policy="error",
        ),
    )
    urban_memory_encoder = urban_module.build_urban_memory_encoder(memory_config)
    cross_attention_config = memory_config_module.TemporalCrossAttentionConfig(
        query_dim=config.hazard_query_dim,
        output_dim=64,
        num_heads=4,
        head_reduction="concat_projection",
        score_kind="scaled_dot_product",
        attention_dropout=0.0,
        output_dropout=0.0,
        zero_history_policy="error",
    )
    query_fusion_config = memory_config_module.HazardMemoryFusionConfig(
        policy="projected_sum",
        output_dim=64,
        include_retrieved_context=True,
        include_generic_pooled_memory=False,
        include_hazard_query=True,
        include_current_node_state=False,
        current_node_dim=None,
        projection_hidden_dim=None,
        dropout=0.0,
    )
    memory_fusion_config = hazard_fusion_module.HazardQueriedMemoryFusionConfig(
        policy=hazard_schema_module.HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        output_dim=64,
        preserve_components_for_diagnostics=True,
    )
    hazard_memory = hazard_orch_module.build_hazard_queried_memory_orchestrator_from_configs(
        cross_attention_config=cross_attention_config,
        query_fusion_config=query_fusion_config,
        memory_fusion_config=memory_fusion_config,
        sequence_dim=64,
        base_dim=64,
    )
    node_fusion = fusion_module.NodeStateFusion(
        mode="concat_projection",
        output_dim=64,
        include_static_state=True,
        static_input_dim=config.current_model_channel_count,
        include_memory_state=True,
        memory_input_dim=64,
        include_hazard_memory_state=True,
        hazard_memory_input_dim=64,
        include_hazard_context=True,
        hazard_context_input_dim=config.hazard_query_dim,
        include_node_type_embedding=False,
        node_type_count=None,
        dropout=0.0,
        layer_norm=True,
    )
    node_pipeline = node_module.NodeStatePipeline(
        urban_memory_encoder=urban_memory_encoder,
        hazard_memory_orchestrator=hazard_memory,
        node_state_fusion=node_fusion,
    ).to(device=device, dtype=dtype)

    # G2.2 source-scoped relation construction.  It deliberately uses the
    # existing FMP components but does not force the G2.2 IDs into the legacy
    # repository-wide relation ontology.
    node_run = node_pipeline.forward_with_run(
        source_inputs, require_current_contract_versions=False
    )
    input_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.message_passing_pipeline"
    )
    fmp_inputs = input_module.build_functional_message_passing_inputs(node_run)
    layer_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "functional_message_passing.layer.layer"
    )
    transforms_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "functional_message_passing.relation_transforms"
    )
    edge_norm_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "functional_message_passing.edge_normalization"
    )
    messages_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "functional_message_passing.message_builders"
    )
    aggregation_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "functional_message_passing.aggregators"
    )
    stack_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "functional_message_passing.stack.stack"
    )
    message_pipeline_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.message_passing_pipeline"
    )
    message_config = config_module.FunctionalMessagePassingConfig(
        enabled=True,
        num_layers=config.message_passing_layers,
        relation_transform_type=config.relation_transform_type,
        aggregation_type=config.message_aggregation,
        edge_normalization_type="none",
        attention_enabled=False,
        attention_mode="uniform",
        attention_normalization="target_node_and_relation",
        attention_heads=1,
        attention_head_reduction="mean",
        residual=config.message_residual,
        layer_norm=config.message_layer_norm,
        dropout=config.message_dropout,
        capture_intermediate_messages=True,
    )
    layers = []
    for _ in range(config.message_passing_layers):
        relation_transforms = transforms_module.RelationTransforms(
            mode=config.relation_transform_type,
            hidden_dim=fmp_inputs.hidden_dim,
            compiled_relation_registry=fmp_inputs.compiled_relation_registry,
            bias=True,
        ).to(device=device, dtype=dtype)
        edge_normalization = edge_norm_module.EdgeNormalization.from_config(
            config=message_config
        )
        message_builder = messages_module.build_edge_message_builder(
            semantic_edge_policy=messages_module.MESSAGE_SEMANTIC_EDGE_POLICY_IGNORE,
            diagnostics_enabled=False,
        )
        aggregator = aggregation_module.MessageAggregator.from_config(
            config=message_config
        )
        residual = layer_module.build_layer_residual_updater_from_flags(
            residual_enabled=config.message_residual,
            dropout_probability=config.message_dropout,
        )
        normalizer = layer_module.build_layer_normalizer_from_flag(
            fmp_inputs.hidden_dim,
            layer_norm_enabled=config.message_layer_norm,
        )
        layers.append(layer_module.FunctionalMessagePassingLayer(
            relation_transforms=relation_transforms,
            edge_normalization=edge_normalization,
            relation_gate=None,
            edge_attention=None,
            message_builder=message_builder,
            aggregator=aggregator,
            residual_updater=residual,
            normalizer=normalizer,
        ))
    stack = _move_module_to_runtime(
        stack_module.build_functional_message_passing_stack(
            tuple(layers),
            num_layers=config.message_passing_layers,
            sharing_policy="independent",
            default_trace_policy=None,
            diagnostics=None,
            require_uniform_training_mode=True,
        ),
        device=device,
        dtype=dtype,
        module_name="functional_message_passing_stack",
    )
    message_pipeline = _move_module_to_runtime(
        message_pipeline_module.MessagePassingPipeline(stack=stack),
        device=device,
        dtype=dtype,
        module_name="message_passing_pipeline",
    )
    prediction_config = config_module.PredictionHeadConfig(
        head_type=config.prediction_head_type,
        num_targets=1,
        target_names=("water_drainage_count",),
        target_horizons=("next_1_month",),
        hidden_dims=(config.prediction_hidden_dim,),
        dropout=0.0,
        output_bias=True,
        higher_is_riskier=True,
    )
    readout = readout_module.NodeRegressionReadout(
        input_dim=node_pipeline.output_dim,
        config=prediction_config,
    ).to(device=device, dtype=dtype)
    return model_module.build_complete_model(
        node_state_pipeline=node_pipeline,
        message_passing_pipeline=message_pipeline,
        readout=readout,
    )


AUTOREGRESSIVE_REQUIRED_HISTORY_FEATURES: tuple[str, ...] = (
    "water_drainage_requests",
    "requests_total",
)


def resolve_g22_autoregressive_feature_names(
    history_feature_names: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
    """Resolve legacy autoregressive names without changing tensor order.

    Stage 04 v1.1 preserves G2.2 family-qualified names such as
    ``history311__water_drainage_requests``. The inherited autoregressive
    builder predates those namespaces and resolves two semantic names by exact
    string identity. This helper creates an internal alias registry only for
    that builder. It never changes the source history axis, tensor order,
    preprocessing statistics, or runtime schemas.
    """

    names = tuple(str(name) for name in history_feature_names)
    aliases = list(names)
    records: list[dict[str, Any]] = []

    for required_name in AUTOREGRESSIVE_REQUIRED_HISTORY_FEATURES:
        matches = tuple(
            index
            for index, observed_name in enumerate(names)
            if observed_name == required_name
            or observed_name.endswith(f"__{required_name}")
        )
        if len(matches) != 1:
            observed_matches = tuple(names[index] for index in matches)
            raise ValueError(
                "Required autoregressive history feature must resolve exactly "
                f"once: required={required_name!r}, matches={observed_matches!r}."
            )
        feature_index = matches[0]
        source_name = names[feature_index]
        aliases[feature_index] = required_name
        records.append(
            {
                "required_name": required_name,
                "source_name": source_name,
                "feature_index": feature_index,
                "resolution": (
                    "exact" if source_name == required_name else "unique_suffix_alias"
                ),
            }
        )

    if len(set(aliases)) != len(aliases):
        raise ValueError(
            "Autoregressive feature aliasing produced duplicate names; "
            "the source feature registry is ambiguous."
        )

    return tuple(aliases), tuple(records)


def build_g22_first_experiment_runtime(
    *,
    config: G22FirstExperimentArchitectureConfig,
    source_inputs: Any,
    history_feature_names: tuple[str, ...],
    history_mean: torch.Tensor,
    history_std: torch.Tensor,
    random_seed: int,
    device: torch.device,
    dtype: torch.dtype,
    hazard_embedding: nn.Module,
    hazard_query_encoder: nn.Module,
) -> G22ArchitectureRuntimeBundle:
    config.validate()
    if tuple(source_inputs.compiled_relation_registry.relation_names) != config.relation_names:
        raise ValueError("Runtime relation ordering differs from frozen config.")
    if tuple(source_inputs.compiled_relation_registry.stable_relation_ids) != config.stable_relation_ids:
        raise ValueError("Runtime relation IDs differ from frozen config.")
    torch.manual_seed(int(random_seed))
    base_model = _build_base_model(
        config, source_inputs=source_inputs, device=device, dtype=dtype
    )
    ordered_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.ordered_temporal_encoder"
    )
    ar_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.autoregressive_features"
    )
    specialist_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.factorized_readout"
    )
    ordered = ordered_module.OrderedTemporalEncoder(
        ordered_module.OrderedTemporalEncoderConfig(
            input_dim=config.history_feature_count,
            hidden_dim=config.ordered_hidden_dim,
            encoder_type=config.ordered_encoder_type,
            num_layers=config.ordered_num_layers,
            dropout=config.ordered_dropout,
            max_sequence_length=config.history_length,
            transformer_num_heads=4,
        )
    ).to(device=device, dtype=dtype)
    autoregressive_feature_names, _ = resolve_g22_autoregressive_feature_names(
        history_feature_names
    )
    ar_builder = ar_module.CausalAutoregressiveFeatureBuilder(
        feature_names=autoregressive_feature_names,
        history_mean=history_mean.to(device=device, dtype=dtype),
        history_std=history_std.to(device=device, dtype=dtype),
    ).to(device=device, dtype=dtype)
    ar_encoder = ar_module.AutoregressiveFeatureEncoder(
        ar_builder.output_dim, config.autoregressive_hidden_dim
    ).to(device=device, dtype=dtype)
    factorized = specialist_module.FactorizedTemporalSpatialReadout(
        graph_state_dim=64,
        ordered_dim=config.ordered_hidden_dim,
        autoregressive_dim=config.autoregressive_hidden_dim,
        hazard_query_dim=config.hazard_query_dim,
        hidden_dim=config.factorized_hidden_dim,
        factorized=True,
    ).to(device=device, dtype=dtype)
    complete = specialist_module.V21PluvialTemporalRankingSpecialist(
        base_model=base_model,
        ordered_temporal_encoder=ordered,
        autoregressive_feature_builder=ar_builder,
        autoregressive_encoder=ar_encoder,
        factorized_readout=factorized,
        graph_delta_initial_alpha=config.graph_delta_initial_alpha,
        temporal_relation=None,
    ).to(device=device, dtype=dtype)
    bundle = G22ArchitectureRuntimeBundle(
        hazard_embedding=hazard_embedding,
        hazard_query_encoder=hazard_query_encoder,
        complete_model=complete,
        config=config,
    )
    for name, parameter in bundle.state_modules()["hazard_embedding"].named_parameters():
        parameter.requires_grad_(False)
    bundle.train(True)
    return bundle


__all__ = (
    "G22ArchitectureRuntimeBundle",
    "G22FirstExperimentArchitectureConfig",
    "build_g22_first_experiment_runtime",
    "build_g22_hazard_modules",
    "resolve_g22_autoregressive_feature_names",
)
