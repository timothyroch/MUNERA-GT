"""
End-to-end tests for Phase 10 hazard-conditioned temporal retrieval and fusion.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                hazard/
                    cross_attention/
                        test_hazard_cross_attention.py

Modules under test:
    hazard/cross_attention/cross_attention.py
    hazard/cross_attention/output_fusion.py

This suite begins where the lower-level contract and numerical-kernel suites
stop. It verifies the complete public Phase 10 workflow:

    UrbanMemory + HazardQueryEncoding
        -> HazardCrossAttention
        -> TemporalQueryRetrievalOutput / HazardCrossAttentionRun
        -> HazardMemoryFusion
        -> HazardQueriedMemory / HazardMemoryFusionRun

The tests freeze:

- graph-scoped and node-scoped query behavior;
- exact source-object retention;
- standard and all-zero execution routes;
- snapshot validation before route selection or fusion arithmetic;
- no numerical recomputation when public and rich outputs are assembled;
- complete separation between retrieval and fusion;
- ``retrieved_only`` exact tensor identity;
- ``projected_sum`` explicit Q->R projection and residual addition;
- optional fusion-component retention;
- generic pooled-memory irrelevance;
- train/eval behavior with dropout disabled;
- gradients through retrieval and fusion;
- state-dict round trips;
- float32, float64, CPU, and optional CUDA behavior;
- controlled exports and public helper aliases.

Attention weights and fused states remain internal model representations. The
tests do not interpret them as causal attribution or calibrated uncertainty.
"""

from __future__ import annotations

import inspect
from types import MappingProxyType
from typing import Any

import pytest
import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.hazard_embeddings import (
    HazardEmbeddingLookup,
    HazardEmbeddingMode,
    HazardIndexBatch,
    NodeAlignedHazardEmbeddingLookup,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.hazard_query_encoder import (
    HazardQueryEncoding,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    HazardMemoryFusionConfig,
    TemporalAttentionScoreKind,
    TemporalCrossAttentionConfig,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.hazard_queried_memory import (
    HazardMemoryFusionPolicy,
    HazardQueriedMemory,
    HazardQueryAlignmentScope,
    TemporalQueryRetrievalHeadReduction,
    TemporalQueryRetrievalKind,
    TemporalQueryRetrievalOutput,
    TemporalQueryRetrievalZeroHistoryPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.history_inputs import (
    HistoricalSequenceInputs,
    HistoryZeroLengthPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.provenance import (
    MemoryArchitectureProvenance,
    MemoryComputationProvenance,
    MemoryExecutionLineage,
    MemoryParameterSnapshotProvenance,
    MemorySourceProvenance,
    TemporalFeatureAxis,
    TemporalNodeAxis,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.sequence_encoding import (
    TemporalSequenceEncoderKind,
    TemporalSequenceEncoding,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_coordinates import (
    RelativeTemporalCoordinates,
    TemporalPaddingDirection,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_pooling import (
    TemporalPoolingHeadReduction,
    TemporalPoolingKind,
    TemporalPoolingOutput,
    TemporalPoolingZeroHistoryPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.urban_memory import (
    UrbanMemory,
    UrbanMemoryAssemblyPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.masked_normalization import (
    masked_temporal_softmax,
)

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.cross_attention as cross_attention_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.output_fusion as output_fusion_module

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.cross_attention import (
    HAZARD_CROSS_ATTENTION_ALL_ZERO_PATH_POLICY,
    HAZARD_CROSS_ATTENTION_EXECUTION_COUNT_POLICY,
    HAZARD_CROSS_ATTENTION_EXECUTION_PIPELINE,
    HAZARD_CROSS_ATTENTION_FUSION_POLICY,
    HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY,
    HAZARD_CROSS_ATTENTION_IMPLEMENTATION_VERSION,
    HAZARD_CROSS_ATTENTION_PUBLIC_FORWARD_POLICY,
    HAZARD_CROSS_ATTENTION_QUERY_ALIGNMENT_POLICY,
    HAZARD_CROSS_ATTENTION_RICH_RUN_POLICY,
    HAZARD_CROSS_ATTENTION_SNAPSHOT_POLICY,
    HAZARD_CROSS_ATTENTION_SOURCE_SEQUENCE_POLICY,
    HAZARD_CROSS_ATTENTION_STANDARD_PATH_POLICY,
    HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY,
    HazardCrossAttention,
    HazardMemoryCrossAttention,
    HazardTemporalCrossAttention,
    TemporalHazardMemoryRetriever,
    build_hazard_cross_attention,
    build_hazard_memory_cross_attention,
    build_hazard_temporal_cross_attention,
    is_hazard_cross_attention,
    retrieve_hazard_conditioned_temporal_memory,
    retrieve_hazard_conditioned_temporal_memory_with_run,
    run_hazard_cross_attention,
    run_hazard_cross_attention_with_run,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.multihead import (
    HazardCrossAttentionMultiheadKernel,
    build_hazard_cross_attention_multihead_kernel,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.output_fusion import (
    HAZARD_MEMORY_FUSION_COMPONENT_RETENTION_POLICY,
    HAZARD_MEMORY_FUSION_DROPOUT_POLICY,
    HAZARD_MEMORY_FUSION_EXECUTION_COUNT_POLICY,
    HAZARD_MEMORY_FUSION_EXECUTION_PIPELINE,
    HAZARD_MEMORY_FUSION_GENERIC_POOLING_POLICY,
    HAZARD_MEMORY_FUSION_IMPLEMENTATION_VERSION,
    HAZARD_MEMORY_FUSION_INITIAL_POLICY_SET,
    HAZARD_MEMORY_FUSION_PARAMETER_POLICY,
    HAZARD_MEMORY_FUSION_PROJECTED_SUM_POLICY,
    HAZARD_MEMORY_FUSION_PUBLIC_FORWARD_POLICY,
    HAZARD_MEMORY_FUSION_QUERY_PROJECTION_POLICY,
    HAZARD_MEMORY_FUSION_RETRIEVED_ONLY_POLICY,
    HAZARD_MEMORY_FUSION_RICH_RUN_POLICY,
    HAZARD_MEMORY_FUSION_SNAPSHOT_POLICY,
    HAZARD_MEMORY_FUSION_SOURCE_POLICY,
    HAZARD_MEMORY_FUSION_ZERO_HISTORY_POLICY,
    HazardMemoryFusion,
    HazardQueriedMemoryFusion,
    HazardRetrievalOutputFusion,
    PostRetrievalHazardFusion,
    build_hazard_memory_fusion,
    build_hazard_queried_memory_fusion,
    build_post_retrieval_hazard_fusion,
    fuse_hazard_queried_memory,
    fuse_hazard_queried_memory_with_run,
    is_hazard_memory_fusion,
    projected_sum_hazard_memory,
    run_hazard_memory_fusion,
    run_hazard_memory_fusion_with_run,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.schemas import (
    HazardCrossAttentionExecutionPath,
    HazardCrossAttentionRun,
    HazardMemoryFusionExecutionPath,
    HazardMemoryFusionRun,
)

# =============================================================================
# Shared dimensions
# =============================================================================


N = 3
G = 2
T = 4
D = 3
H = 6
Q = 4
A = 2
KEY_DIM = 8
VALUE_DIM = 6
R = 8


# =============================================================================
# Shared factories
# =============================================================================


def _mask(
    *,
    include_zero_history: bool = True,
    all_zero: bool = False,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    if all_zero:
        return torch.zeros(
            N,
            T,
            dtype=torch.bool,
            device=device,
        )

    right = torch.tensor(
        [
            [True, True, True, False],
            (
                [False, False, False, False]
                if include_zero_history
                else [True, True, False, False]
            ),
            [True, True, True, True],
        ],
        dtype=torch.bool,
        device=device,
    )

    if padding_direction == TemporalPaddingDirection.RIGHT:
        return right

    if padding_direction == TemporalPaddingDirection.LEFT:
        left = torch.zeros_like(right)
        for node_index, length in enumerate(
            right.sum(dim=-1).tolist()
        ):
            if length > 0:
                left[node_index, T - length :] = True
        return left

    if not bool(right.all().item()):
        raise ValueError(
            "padding_direction='none' requires fully valid histories."
        )

    return right


def _history(
    *,
    include_zero_history: bool = True,
    all_zero: bool = False,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> HistoricalSequenceInputs:
    mask = _mask(
        include_zero_history=include_zero_history,
        all_zero=all_zero,
        padding_direction=padding_direction,
        device=device,
    )

    history = torch.zeros(
        N,
        T,
        D,
        dtype=dtype,
        device=device,
    )
    coordinates = torch.zeros(
        N,
        T,
        dtype=dtype,
        device=device,
    )

    for node_index in range(N):
        valid_slots = torch.nonzero(
            mask[node_index],
            as_tuple=False,
        ).flatten()

        for logical_index, storage_index in enumerate(
            valid_slots.tolist()
        ):
            history[node_index, storage_index] = torch.tensor(
                [
                    100.0 * node_index + 10.0 * logical_index + 1.0,
                    100.0 * node_index + 10.0 * logical_index + 2.0,
                    100.0 * node_index + 10.0 * logical_index + 3.0,
                ],
                dtype=dtype,
                device=device,
            )
            coordinates[node_index, storage_index] = float(
                logical_index - len(valid_slots)
            )

    zero_length_policy = (
        HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
        if include_zero_history or all_zero
        else HistoryZeroLengthPolicy.ERROR
    )

    return HistoricalSequenceInputs(
        history=history,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=("node-0", "node-1", "node-2"),
            node_batch_index=torch.tensor(
                [0, 0, 1],
                dtype=torch.long,
                device=device,
            ),
            graph_count=G,
            graph_ids=("graph-0", "graph-1"),
            source_fingerprint="phase10-contract-node-axis",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=(
                "feature-0",
                "feature-1",
                "feature-2",
            ),
            source_fingerprint="phase10-contract-feature-axis",
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="phase10-contract-history",
            source_kind="node-time-panel",
            source_fingerprint="phase10-contract-source",
            preprocessing_fingerprint="phase10-contract-preprocessing",
        ),
        padding_direction=padding_direction,
        zero_length_policy=zero_length_policy,
    )


def _base_computation(
    *,
    source_fingerprints: tuple[str, ...],
    architecture_name: str,
    architecture_kind: str,
    architecture_fingerprint: str,
    source_history: HistoricalSequenceInputs,
) -> MemoryComputationProvenance:
    architecture = MemoryArchitectureProvenance(
        component_name=architecture_name,
        component_kind=architecture_kind,
        architecture_fingerprint=architecture_fingerprint,
        configuration_fingerprint=(
            f"{architecture_fingerprint}-configuration"
        ),
        implementation_version="0.1",
    )
    lineage = MemoryExecutionLineage(
        operation_name=architecture_name,
        source_lineage_fingerprints=source_fingerprints,
        architecture_fingerprint=architecture.architecture_fingerprint,
        configuration_fingerprint=(
            architecture.configuration_fingerprint
        ),
        node_axis_fingerprint=(
            source_history.node_axis.fingerprint()
        ),
        temporal_axis_fingerprint=(
            source_history.temporal_alignment_fingerprint()
        ),
        feature_axis_fingerprint=(
            source_history.feature_axis.fingerprint()
        ),
    )
    return MemoryComputationProvenance(
        architecture=architecture,
        lineage=lineage,
    )


def _encoding(
    *,
    include_zero_history: bool = True,
    all_zero: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> TemporalSequenceEncoding:
    history = _history(
        include_zero_history=include_zero_history,
        all_zero=all_zero,
        dtype=dtype,
        device=device,
    )

    values = torch.zeros(
        N,
        T,
        H,
        dtype=dtype,
        device=device,
    )
    mask = history.timestep_mask

    for node_index in range(N):
        for storage_index in torch.nonzero(
            mask[node_index],
            as_tuple=False,
        ).flatten().tolist():
            base = (
                100.0 * node_index
                + 10.0 * storage_index
            )
            values[node_index, storage_index] = (
                torch.arange(
                    1,
                    H + 1,
                    dtype=dtype,
                    device=device,
                )
                + base
            )

    computation = _base_computation(
        source_fingerprints=(
            history.lineage_fingerprint(),
        ),
        architecture_name="phase10_contract_sequence_encoding",
        architecture_kind="identity_sequence",
        architecture_fingerprint=(
            "phase10-contract-sequence-architecture"
        ),
        source_history=history,
    )

    return TemporalSequenceEncoding(
        encoded_sequence=values,
        source_history=history,
        encoder_kind=(
            TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
        ),
        computation_provenance=computation,
    )


def _uniform_temporal_weights(
    source: TemporalSequenceEncoding,
    *,
    num_heads: int,
) -> torch.Tensor:
    scores = torch.zeros(
        source.node_count,
        num_heads,
        source.sequence_length,
        dtype=source.dtype,
        device=source.device,
    )
    return masked_temporal_softmax(
        scores,
        source.timestep_mask,
    )


def _pooling(
    source: TemporalSequenceEncoding,
) -> TemporalPoolingOutput:
    weights = _uniform_temporal_weights(
        source,
        num_heads=1,
    )
    pooled = torch.einsum(
        "nat,nth->nah",
        weights,
        source.encoded_sequence,
    )[:, 0, :]

    computation = _base_computation(
        source_fingerprints=(
            source.lineage_fingerprint(),
        ),
        architecture_name="phase10_contract_generic_pooling",
        architecture_kind="masked_mean",
        architecture_fingerprint=(
            "phase10-contract-pooling-architecture"
        ),
        source_history=source.source_history,
    )

    return TemporalPoolingOutput(
        pooled_memory=pooled,
        pooling_weights=weights,
        source_encoding=source,
        pooling_kind=TemporalPoolingKind.MASKED_MEAN,
        head_reduction=TemporalPoolingHeadReduction.SINGLE_HEAD,
        zero_history_policy=(
            TemporalPoolingZeroHistoryPolicy.ZERO
            if source.has_zero_history
            else TemporalPoolingZeroHistoryPolicy.ERROR
        ),
        computation_provenance=computation,
    )


def _urban_memory(
    *,
    include_zero_history: bool = True,
    all_zero: bool = False,
    with_generic_pooling: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> UrbanMemory:
    sequence = _encoding(
        include_zero_history=include_zero_history,
        all_zero=all_zero,
        dtype=dtype,
        device=device,
    )
    pooling = (
        _pooling(sequence)
        if with_generic_pooling
        else None
    )

    sources = [sequence.lineage_fingerprint()]
    if pooling is not None:
        sources.append(pooling.lineage_fingerprint())

    computation = _base_computation(
        source_fingerprints=tuple(sources),
        architecture_name="phase10_contract_urban_memory",
        architecture_kind=(
            "sequence_with_generic_pooling"
            if pooling is not None
            else "sequence_only"
        ),
        architecture_fingerprint=(
            "phase10-contract-urban-memory-architecture"
            + ("-pooled" if pooling is not None else "-sequence")
        ),
        source_history=sequence.source_history,
    )

    return UrbanMemory(
        sequence_encoding=sequence,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy.SEQUENCE_WITH_GENERIC_POOLING
            if pooling is not None
            else UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        ),
        computation_provenance=computation,
        temporal_pooling=pooling,
        memory_name="phase10_contract_urban_memory",
    )


def _hazard_indices(
    *,
    device: torch.device | str,
) -> HazardIndexBatch:
    return HazardIndexBatch(
        dense_indices=torch.tensor(
            [0, 1],
            dtype=torch.long,
            device=device,
        ),
        stable_hazard_ids=torch.tensor(
            [100, 200],
            dtype=torch.long,
            device=device,
        ),
        hazard_names=("flood", "heat"),
        unknown_mask=torch.tensor(
            [False, False],
            dtype=torch.bool,
            device=device,
        ),
        vocabulary_fingerprint=(
            "phase10-contract-hazard-vocabulary"
        ),
    )


def _graph_hazard_query(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    query_values: torch.Tensor | None = None,
    lineage: str = "phase10-contract-graph-query-lineage",
) -> HazardQueryEncoding:
    if query_values is None:
        query_values = torch.tensor(
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
            ],
            dtype=dtype,
            device=device,
        )

    source_lookup = HazardEmbeddingLookup(
        embeddings=query_values.clone(),
        indices=_hazard_indices(device=device),
        embedding_mode=HazardEmbeddingMode.LEARNED,
        architecture_fingerprint=(
            "phase10-contract-hazard-embedding-architecture"
        ),
    )

    return HazardQueryEncoding(
        query=query_values,
        source_embedding=source_lookup,
        projected_hazard_embedding=query_values.clone(),
        hazard_feature_state=None,
        scenario_state=None,
        month_state=None,
        forecast_horizon_state=None,
        weather_state=None,
        event_state=None,
        query_encoder_architecture_fingerprint=(
            "phase10-contract-query-architecture"
        ),
        lineage_fingerprint=lineage,
    )


def _node_hazard_query(
    memory: UrbanMemory,
    *,
    node_batch_index: torch.Tensor | None = None,
    lineage: str = "phase10-contract-node-query-lineage",
) -> HazardQueryEncoding:
    graph_query = _graph_hazard_query(
        dtype=memory.dtype,
        device=memory.device,
    )
    membership = (
        memory.node_batch_index
        if node_batch_index is None
        else node_batch_index
    )
    node_values = graph_query.query[membership]

    source_lookup = NodeAlignedHazardEmbeddingLookup(
        node_embeddings=(
            graph_query
            .source_embedding
            .embeddings[membership]
        ),
        graph_lookup=graph_query.source_embedding,
        node_batch_index=membership,
    )

    return HazardQueryEncoding(
        query=node_values,
        source_embedding=source_lookup,
        projected_hazard_embedding=node_values.clone(),
        hazard_feature_state=None,
        scenario_state=None,
        month_state=None,
        forecast_horizon_state=None,
        weather_state=None,
        event_state=None,
        query_encoder_architecture_fingerprint=(
            "phase10-contract-node-query-architecture"
        ),
        lineage_fingerprint=lineage,
    )


def _cross_config(
    *,
    zero_history_policy: (
        TemporalQueryRetrievalZeroHistoryPolicy
        | str
    ) = TemporalQueryRetrievalZeroHistoryPolicy.ZERO,
    use_bias: bool = True,
    key_dim: int | None = KEY_DIM,
    value_dim: int | None = VALUE_DIM,
    output_dim: int = R,
    score_kind: TemporalAttentionScoreKind | str = (
        TemporalAttentionScoreKind.SCALED_DOT_PRODUCT
    ),
    attention_dropout: float = 0.0,
    output_dropout: float = 0.0,
) -> TemporalCrossAttentionConfig:
    return TemporalCrossAttentionConfig(
        retrieval_kind=(
            TemporalQueryRetrievalKind.MULTIHEAD_CROSS_ATTENTION
        ),
        query_dim=Q,
        output_dim=output_dim,
        num_heads=A,
        head_reduction=(
            TemporalQueryRetrievalHeadReduction.CONCAT_PROJECTION
        ),
        score_kind=score_kind,
        key_dim=key_dim,
        value_dim=value_dim,
        attention_dropout=attention_dropout,
        output_dropout=output_dropout,
        use_bias=use_bias,
        zero_history_policy=zero_history_policy,
    )



def _fusion_config(
    policy: HazardMemoryFusionPolicy,
    *,
    use_bias: bool = True,
) -> HazardMemoryFusionConfig:
    if policy == HazardMemoryFusionPolicy.RETRIEVED_ONLY:
        return HazardMemoryFusionConfig(
            policy=policy,
            output_dim=R,
            include_retrieved_context=True,
            include_generic_pooled_memory=False,
            include_hazard_query=False,
            include_current_node_state=False,
            current_node_dim=None,
            projection_hidden_dim=None,
            dropout=0.0,
            use_bias=use_bias,
            preserve_components_for_diagnostics=True,
        )

    if policy == HazardMemoryFusionPolicy.PROJECTED_SUM:
        return HazardMemoryFusionConfig(
            policy=policy,
            output_dim=R,
            include_retrieved_context=True,
            include_generic_pooled_memory=False,
            include_hazard_query=True,
            include_current_node_state=False,
            current_node_dim=None,
            projection_hidden_dim=None,
            dropout=0.0,
            use_bias=use_bias,
            preserve_components_for_diagnostics=True,
        )

    raise ValueError("Unsupported test fusion policy.")




# =============================================================================
# End-to-end module factories
# =============================================================================


def _retriever(
    memory: UrbanMemory,
    *,
    config: TemporalCrossAttentionConfig | None = None,
    kernel: HazardCrossAttentionMultiheadKernel | None = None,
) -> HazardCrossAttention:
    if config is None:
        config = _cross_config()

    module = build_hazard_cross_attention(
        config,
        sequence_dim=memory.sequence_hidden_dim,
        kernel=kernel,
    )
    return module.to(
        device=memory.device,
        dtype=memory.dtype,
    )


def _retrieval_run(
    *,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
    config: TemporalCrossAttentionConfig | None = None,
    training: bool = False,
) -> tuple[
    HazardCrossAttentionRun,
    HazardCrossAttention,
    TemporalCrossAttentionConfig,
]:
    if memory is None:
        memory = _urban_memory()
    if hazard_query is None:
        hazard_query = _graph_hazard_query(
            dtype=memory.dtype,
            device=memory.device,
        )
    if config is None:
        config = _cross_config()

    module = _retriever(
        memory,
        config=config,
    )
    module.train(training)

    return (
        module.retrieve_with_run(
            memory,
            hazard_query,
        ),
        module,
        config,
    )


def _fusion_module(
    run: HazardCrossAttentionRun,
    policy: HazardMemoryFusionPolicy,
    *,
    preserve_components: bool = True,
    use_bias: bool = True,
) -> tuple[
    HazardMemoryFusion,
    HazardMemoryFusionConfig,
]:
    config = _fusion_config(
        policy,
        use_bias=use_bias,
    ).replace(
        preserve_components_for_diagnostics=preserve_components
    )

    module = build_hazard_memory_fusion(
        config,
        query_dim=run.query_dim,
        retrieval_dim=run.output_dim,
    )
    return (
        module.to(
            device=run.device,
            dtype=run.dtype,
        ),
        config,
    )


def _complete_fusion_run(
    policy: HazardMemoryFusionPolicy,
    *,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
    preserve_components: bool = True,
    use_bias: bool = True,
) -> tuple[
    HazardMemoryFusionRun,
    HazardMemoryFusion,
    HazardCrossAttentionRun,
]:
    cross_run, _, _ = _retrieval_run(
        memory=memory,
        hazard_query=hazard_query,
    )
    fusion, _ = _fusion_module(
        cross_run,
        policy,
        preserve_components=preserve_components,
        use_bias=use_bias,
    )
    return (
        fusion.fuse_with_run(
            cross_run
        ),
        fusion,
        cross_run,
    )


def _enable_source_gradients(
    memory: UrbanMemory,
    hazard_query: HazardQueryEncoding,
) -> None:
    memory.sequence_encoding.encoded_sequence.requires_grad_()
    hazard_query.query.requires_grad_()


# =============================================================================
# Public identity, aliases, and execution boundaries
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        HAZARD_CROSS_ATTENTION_IMPLEMENTATION_VERSION,
        HAZARD_CROSS_ATTENTION_PUBLIC_FORWARD_POLICY,
        HAZARD_CROSS_ATTENTION_RICH_RUN_POLICY,
        HAZARD_CROSS_ATTENTION_EXECUTION_COUNT_POLICY,
        HAZARD_CROSS_ATTENTION_SOURCE_SEQUENCE_POLICY,
        HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY,
        HAZARD_CROSS_ATTENTION_QUERY_ALIGNMENT_POLICY,
        HAZARD_CROSS_ATTENTION_SNAPSHOT_POLICY,
        HAZARD_CROSS_ATTENTION_STANDARD_PATH_POLICY,
        HAZARD_CROSS_ATTENTION_ALL_ZERO_PATH_POLICY,
        HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY,
        HAZARD_CROSS_ATTENTION_FUSION_POLICY,
        HAZARD_MEMORY_FUSION_IMPLEMENTATION_VERSION,
        HAZARD_MEMORY_FUSION_PUBLIC_FORWARD_POLICY,
        HAZARD_MEMORY_FUSION_RICH_RUN_POLICY,
        HAZARD_MEMORY_FUSION_RETRIEVED_ONLY_POLICY,
        HAZARD_MEMORY_FUSION_PROJECTED_SUM_POLICY,
        HAZARD_MEMORY_FUSION_QUERY_PROJECTION_POLICY,
        HAZARD_MEMORY_FUSION_PARAMETER_POLICY,
        HAZARD_MEMORY_FUSION_SOURCE_POLICY,
        HAZARD_MEMORY_FUSION_GENERIC_POOLING_POLICY,
        HAZARD_MEMORY_FUSION_DROPOUT_POLICY,
        HAZARD_MEMORY_FUSION_COMPONENT_RETENTION_POLICY,
        HAZARD_MEMORY_FUSION_ZERO_HISTORY_POLICY,
        HAZARD_MEMORY_FUSION_SNAPSHOT_POLICY,
        HAZARD_MEMORY_FUSION_EXECUTION_COUNT_POLICY,
    ),
)
def test_public_policy_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(value, str)
    assert value.strip()


def test_cross_attention_execution_pipeline_is_frozen() -> None:
    assert HAZARD_CROSS_ATTENTION_EXECUTION_PIPELINE == (
        "validate_facade_configuration",
        "validate_source_contracts",
        "explicitly_align_hazard_query_to_nodes",
        "extract_and_partition_temporal_validity",
        "validate_module_source_compatibility",
        "validate_optional_parameter_snapshot",
        "validate_zero_history_policy",
        "select_standard_or_all_zero_path",
        "execute_kernel_at_most_once",
        "construct_computation_provenance",
        "construct_temporal_query_retrieval_output",
        "construct_optional_rich_run",
    )


def test_fusion_execution_pipeline_is_frozen() -> None:
    assert HAZARD_MEMORY_FUSION_EXECUTION_PIPELINE == (
        "validate_fusion_configuration",
        "validate_completed_cross_attention_run",
        "validate_module_source_compatibility",
        "validate_optional_parameter_snapshot",
        "execute_retrieved_only_or_projected_sum_once",
        "construct_fusion_execution_metadata",
        "construct_fusion_computation_provenance",
        "construct_hazard_queried_memory",
        "construct_optional_rich_run",
    )


def test_fusion_initial_policy_set_is_exact() -> None:
    assert HAZARD_MEMORY_FUSION_INITIAL_POLICY_SET == (
        "retrieved_only",
        "projected_sum",
    )


def test_cross_attention_aliases_are_exact() -> None:
    assert HazardTemporalCrossAttention is HazardCrossAttention
    assert HazardMemoryCrossAttention is HazardCrossAttention
    assert TemporalHazardMemoryRetriever is HazardCrossAttention
    assert build_hazard_temporal_cross_attention is build_hazard_cross_attention
    assert build_hazard_memory_cross_attention is build_hazard_cross_attention
    assert run_hazard_cross_attention is (
        retrieve_hazard_conditioned_temporal_memory
    )
    assert run_hazard_cross_attention_with_run is (
        retrieve_hazard_conditioned_temporal_memory_with_run
    )


def test_fusion_aliases_are_exact() -> None:
    assert HazardQueriedMemoryFusion is HazardMemoryFusion
    assert PostRetrievalHazardFusion is HazardMemoryFusion
    assert HazardRetrievalOutputFusion is HazardMemoryFusion
    assert build_hazard_queried_memory_fusion is build_hazard_memory_fusion
    assert build_post_retrieval_hazard_fusion is build_hazard_memory_fusion
    assert run_hazard_memory_fusion is fuse_hazard_queried_memory
    assert run_hazard_memory_fusion_with_run is (
        fuse_hazard_queried_memory_with_run
    )


@pytest.mark.parametrize(
    "module",
    (
        cross_attention_module,
        output_fusion_module,
    ),
)
def test_public_exports_are_valid_duplicate_free_and_public(
    module: Any,
) -> None:
    exports = module.__all__

    assert isinstance(exports, tuple)
    assert exports
    assert len(exports) == len(set(exports))

    for name in exports:
        assert isinstance(name, str)
        assert name
        assert not name.startswith("_")
        assert hasattr(module, name)


def test_cross_attention_forward_boundary_uses_semantic_sources() -> None:
    signature = inspect.signature(
        HazardCrossAttention.forward
    )

    assert tuple(signature.parameters) == (
        "self",
        "source_urban_memory",
        "source_hazard_query",
        "parameter_snapshot",
        "extra_architecture_metadata",
        "extra_lineage_metadata",
    )


def test_fusion_forward_consumes_only_completed_retrieval_run() -> None:
    signature = inspect.signature(
        HazardMemoryFusion.forward
    )

    assert tuple(signature.parameters) == (
        "self",
        "source_cross_attention_run",
        "parameter_snapshot",
        "extra_architecture_metadata",
        "extra_lineage_metadata",
    )


def test_builders_and_predicates() -> None:
    memory = _urban_memory()
    retrieval = _retriever(memory)
    run = retrieval.retrieve_with_run(
        memory,
        _graph_hazard_query(),
    )
    fusion, _ = _fusion_module(
        run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )

    assert is_hazard_cross_attention(retrieval)
    assert not is_hazard_cross_attention(nn.Identity())
    assert is_hazard_memory_fusion(fusion)
    assert not is_hazard_memory_fusion(nn.Identity())


# =============================================================================
# Standard retrieval path and exact source identities
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_forward_returns_shared_retrieval_output(
    dtype: torch.dtype,
) -> None:
    memory = _urban_memory(
        dtype=dtype
    )
    query = _graph_hazard_query(
        dtype=dtype
    )
    module = _retriever(memory)

    output = module(
        memory,
        query,
    )

    assert isinstance(
        output,
        TemporalQueryRetrievalOutput,
    )
    assert output.source_sequence is memory.sequence_encoding
    assert output.retrieved_context.shape == (
        N,
        R,
    )
    assert output.attention_weights.shape == (
        N,
        A,
        T,
    )
    assert output.dtype == dtype
    assert output.device == memory.device


def test_retrieve_with_run_retains_exact_graph_scoped_sources() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)

    run = module.retrieve_with_run(
        memory,
        query,
    )

    assert isinstance(
        run,
        HazardCrossAttentionRun,
    )
    assert run.source_urban_memory is memory
    assert run.source_hazard_query is query
    assert run.public_output.source_sequence is memory.sequence_encoding
    assert run.node_hazard_query is not query.query
    assert torch.equal(
        run.node_hazard_query,
        query.query[memory.node_batch_index],
    )
    assert run.query_alignment_scope == (
        HazardQueryAlignmentScope.GRAPH_BROADCAST
    )


def test_retrieve_with_run_preserves_exact_node_scoped_query_tensor() -> None:
    memory = _urban_memory()
    query = _node_hazard_query(memory)
    module = _retriever(memory)

    run = module.retrieve_with_run(
        memory,
        query,
    )

    assert run.source_hazard_query is query
    assert run.node_hazard_query is query.query
    assert run.query_alignment_scope == (
        HazardQueryAlignmentScope.NODE
    )


def test_standard_execution_metadata_reports_every_stage() -> None:
    run, module, _ = _retrieval_run()

    metadata = run.execution_metadata

    assert metadata.execution_path == (
        HazardCrossAttentionExecutionPath.STANDARD
    )
    assert metadata.training == module.training
    assert metadata.nonempty_node_count == 2
    assert metadata.zero_history_node_count == 1
    assert all(
        (
            metadata.query_projection_executed,
            metadata.key_projection_executed,
            metadata.value_projection_executed,
            metadata.scoring_executed,
            metadata.normalization_executed,
            metadata.aggregation_executed,
            metadata.output_projection_executed,
        )
    )


def test_standard_path_has_exact_zero_padding_and_empty_rows() -> None:
    run, _, _ = _retrieval_run()
    mask = run.source_sequence.timestep_mask
    expanded = mask.unsqueeze(1).expand_as(
        run.attention_weights
    )

    assert torch.equal(
        run.attention_weights[~expanded],
        torch.zeros_like(
            run.attention_weights[~expanded]
        ),
    )
    assert torch.equal(
        run.attention_weights[1],
        torch.zeros_like(
            run.attention_weights[1]
        ),
    )
    assert torch.equal(
        run.retrieved_context[1],
        torch.zeros_like(
            run.retrieved_context[1]
        ),
    )
    assert torch.allclose(
        run.attention_weights[[0, 2]].sum(dim=-1),
        torch.ones_like(
            run.attention_weights[[0, 2]].sum(dim=-1)
        ),
    )


def test_standard_forward_executes_kernel_once() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)

    calls = 0

    def hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        _output: Any,
    ) -> None:
        nonlocal calls
        calls += 1

    handle = module.kernel.register_forward_hook(
        hook
    )
    try:
        module(
            memory,
            query,
        )
    finally:
        handle.remove()

    assert calls == 1


def test_standard_retrieve_with_run_executes_each_numerical_child_once() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)

    calls = {
        "query": 0,
        "key": 0,
        "value": 0,
        "output": 0,
        "normalizer": 0,
    }
    handles = []

    def hook_for(
        name: str,
    ):
        def hook(
            _module: nn.Module,
            _inputs: tuple[Any, ...],
            _output: Any,
        ) -> None:
            calls[name] += 1

        return hook

    for name, child in (
        ("query", module.query_projection),
        ("key", module.key_projection),
        ("value", module.value_projection),
        ("output", module.output_projection),
        ("normalizer", module.normalizer),
    ):
        handles.append(
            child.register_forward_hook(
                hook_for(name)
            )
        )

    try:
        module.retrieve_with_run(
            memory,
            query,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert calls == {
        "query": 1,
        "key": 1,
        "value": 1,
        "output": 1,
        "normalizer": 1,
    }


def test_functional_retrieval_wrappers_match_direct_calls() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)

    direct_output = module(
        memory,
        query,
    )
    wrapped_output = (
        retrieve_hazard_conditioned_temporal_memory(
            module,
            memory,
            query,
        )
    )
    wrapped_run = (
        retrieve_hazard_conditioned_temporal_memory_with_run(
            module,
            memory,
            query,
        )
    )

    assert torch.equal(
        wrapped_output.retrieved_context,
        direct_output.retrieved_context,
    )
    assert torch.equal(
        wrapped_output.attention_weights,
        direct_output.attention_weights,
    )
    assert isinstance(
        wrapped_run,
        HazardCrossAttentionRun,
    )


def test_functional_retrieval_wrappers_reject_wrong_module() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()

    with pytest.raises(
        TypeError,
        match="HazardCrossAttention",
    ):
        retrieve_hazard_conditioned_temporal_memory(
            nn.Identity(),  # type: ignore[arg-type]
            memory,
            query,
        )


def test_retrieval_lineage_uses_exact_sequence_and_query() -> None:
    run, _, _ = _retrieval_run()

    assert (
        run
        .public_output
        .computation_provenance
        .lineage
        .source_lineage_fingerprints
    ) == (
        run.source_urban_memory.sequence_encoding.lineage_fingerprint(),
        run.source_hazard_query.lineage_fingerprint,
    )


def test_generic_pooling_does_not_change_numerical_retrieval() -> None:
    sequence_only = _urban_memory(
        with_generic_pooling=False
    )
    with_pooling = _urban_memory(
        with_generic_pooling=True
    )
    query = _graph_hazard_query()
    module = _retriever(sequence_only)

    first = module(
        sequence_only,
        query,
    )
    second = module(
        with_pooling,
        query,
    )

    assert torch.equal(
        first.retrieved_context,
        second.retrieved_context,
    )
    assert torch.equal(
        first.attention_weights,
        second.attention_weights,
    )
    assert (
        sequence_only.temporal_pooling is None
    )
    assert (
        with_pooling.temporal_pooling is not None
    )


def test_changing_one_graph_query_does_not_change_other_graph_nodes() -> None:
    memory = _urban_memory(
        include_zero_history=False
    )
    base_query = _graph_hazard_query()
    changed_values = base_query.query.detach().clone()
    changed_values[0] += 1000.0
    changed_query = _graph_hazard_query(
        query_values=changed_values,
        lineage="changed-graph-query",
    )
    module = _retriever(memory)

    baseline = module(
        memory,
        base_query,
    )
    changed = module(
        memory,
        changed_query,
    )

    graph_one_nodes = torch.nonzero(
        memory.node_batch_index == 1,
        as_tuple=False,
    ).flatten()

    assert torch.equal(
        changed.retrieved_context[graph_one_nodes],
        baseline.retrieved_context[graph_one_nodes],
    )
    assert torch.equal(
        changed.attention_weights[graph_one_nodes],
        baseline.attention_weights[graph_one_nodes],
    )


# =============================================================================
# All-zero shortcut and validation order
# =============================================================================


def test_all_zero_shortcut_returns_exact_zero_public_output() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    query = _graph_hazard_query()
    module = _retriever(memory)

    run = module.retrieve_with_run(
        memory,
        query,
    )

    assert run.execution_metadata.execution_path == (
        HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert run.execution_metadata.all_zero_short_circuit
    assert run.execution_metadata.nonempty_node_count == 0
    assert run.execution_metadata.zero_history_node_count == N
    assert torch.equal(
        run.retrieved_context,
        torch.zeros_like(
            run.retrieved_context
        ),
    )
    assert torch.equal(
        run.attention_weights,
        torch.zeros_like(
            run.attention_weights
        ),
    )


def test_all_zero_shortcut_reports_every_stage_skipped() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    query = _graph_hazard_query()
    module = _retriever(memory)

    metadata = module.retrieve_with_run(
        memory,
        query,
    ).execution_metadata

    assert not any(
        (
            metadata.query_projection_executed,
            metadata.key_projection_executed,
            metadata.value_projection_executed,
            metadata.scoring_executed,
            metadata.normalization_executed,
            metadata.aggregation_executed,
            metadata.output_projection_executed,
        )
    )


def test_all_zero_shortcut_does_not_call_kernel_or_children() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    query = _graph_hazard_query()
    module = _retriever(memory)

    calls = {
        "kernel": 0,
        "query": 0,
        "key": 0,
        "value": 0,
        "output": 0,
        "normalizer": 0,
    }
    handles = []

    def hook_for(
        name: str,
    ):
        def hook(
            _module: nn.Module,
            _inputs: tuple[Any, ...],
            _output: Any,
        ) -> None:
            calls[name] += 1

        return hook

    for name, child in (
        ("kernel", module.kernel),
        ("query", module.query_projection),
        ("key", module.key_projection),
        ("value", module.value_projection),
        ("output", module.output_projection),
        ("normalizer", module.normalizer),
    ):
        handles.append(
            child.register_forward_hook(
                hook_for(name)
            )
        )

    try:
        module.retrieve_with_run(
            memory,
            query,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert calls == {
        "kernel": 0,
        "query": 0,
        "key": 0,
        "value": 0,
        "output": 0,
        "normalizer": 0,
    }


def test_stale_retrieval_snapshot_is_rejected_before_all_zero_shortcut() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    query = _graph_hazard_query()
    module = _retriever(memory)
    snapshot = module.build_parameter_snapshot()

    with torch.no_grad():
        module.query_projection.weight[0, 0] += 1.0

    calls = 0

    def hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        _output: Any,
    ) -> None:
        nonlocal calls
        calls += 1

    handle = module.kernel.register_forward_hook(
        hook
    )
    try:
        with pytest.raises(
            ValueError,
            match="stale",
        ):
            module.retrieve_with_run(
                memory,
                query,
                parameter_snapshot=snapshot,
            )
    finally:
        handle.remove()

    assert calls == 0


def test_valid_retrieval_snapshot_is_retained_on_all_zero_output() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    query = _graph_hazard_query()
    module = _retriever(memory)
    snapshot = module.build_parameter_snapshot(
        checkpoint_id="all-zero-checkpoint",
        training_step=9,
    )

    run = module.retrieve_with_run(
        memory,
        query,
        parameter_snapshot=snapshot,
    )

    assert run.parameter_snapshot_fingerprint == (
        snapshot.parameter_snapshot_fingerprint
    )


def test_error_policy_rejects_zero_history_before_kernel_execution() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    query = _graph_hazard_query()
    module = _retriever(
        memory,
        config=_cross_config(
            zero_history_policy=(
                TemporalQueryRetrievalZeroHistoryPolicy.ERROR
            )
        ),
    )

    calls = 0

    def hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        _output: Any,
    ) -> None:
        nonlocal calls
        calls += 1

    handle = module.kernel.register_forward_hook(
        hook
    )
    try:
        with pytest.raises(
            ValueError,
            match="zero_history_policy='error'",
        ):
            module(
                memory,
                query,
            )
    finally:
        handle.remove()

    assert calls == 0


def test_all_zero_shortcut_outputs_are_not_graph_connected() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    query = _graph_hazard_query()
    _enable_source_gradients(
        memory,
        query,
    )
    module = _retriever(memory)

    output = module(
        memory,
        query,
    )

    assert not output.retrieved_context.requires_grad
    assert not output.attention_weights.requires_grad


# =============================================================================
# Retrieval snapshots, train/eval, state dicts, and compatibility
# =============================================================================


def test_retrieval_snapshot_round_trip() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)
    snapshot = module.build_parameter_snapshot(
        checkpoint_id="retrieval-checkpoint",
        checkpoint_fingerprint="retrieval-checkpoint-fingerprint",
        training_step=17,
    )

    module.validate_parameter_snapshot(
        snapshot
    )
    run = module.retrieve_with_run(
        memory,
        query,
        parameter_snapshot=snapshot,
    )

    assert isinstance(
        snapshot,
        MemoryParameterSnapshotProvenance,
    )
    assert snapshot.parameter_count == module.parameter_count
    assert snapshot.trainable_parameter_count == (
        module.trainable_parameter_count
    )
    assert run.parameter_snapshot_fingerprint == (
        snapshot.parameter_snapshot_fingerprint
    )


def test_stale_retrieval_snapshot_is_rejected_before_standard_kernel() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)
    snapshot = module.build_parameter_snapshot()

    with torch.no_grad():
        module.key_projection.weight[0, 0] += 1.0

    calls = 0

    def hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        _output: Any,
    ) -> None:
        nonlocal calls
        calls += 1

    handle = module.kernel.register_forward_hook(
        hook
    )
    try:
        with pytest.raises(
            ValueError,
            match="stale",
        ):
            module(
                memory,
                query,
                parameter_snapshot=snapshot,
            )
    finally:
        handle.remove()

    assert calls == 0


def test_ordinary_retrieval_does_not_build_parameter_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "ordinary retrieval must not build a parameter snapshot"
        )

    monkeypatch.setattr(
        cross_attention_module,
        "build_hazard_cross_attention_parameter_snapshot_provenance",
        forbidden,
    )

    output = module(
        memory,
        query,
    )
    assert isinstance(
        output,
        TemporalQueryRetrievalOutput,
    )


def test_train_eval_retrieval_values_match_and_metadata_changes() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)

    module.train()
    train_run = module.retrieve_with_run(
        memory,
        query,
    )

    module.eval()
    eval_run = module.retrieve_with_run(
        memory,
        query,
    )

    assert torch.equal(
        train_run.retrieved_context,
        eval_run.retrieved_context,
    )
    assert torch.equal(
        train_run.attention_weights,
        eval_run.attention_weights,
    )
    assert train_run.execution_metadata.training is True
    assert eval_run.execution_metadata.training is False


def test_retrieval_state_dict_round_trip_preserves_outputs() -> None:
    torch.manual_seed(41)
    memory = _urban_memory()
    query = _graph_hazard_query()
    first = _retriever(memory)
    expected = first(
        memory,
        query,
    )

    second = _retriever(memory)
    second.load_state_dict(
        first.state_dict()
    )
    observed = second(
        memory,
        query,
    )

    assert torch.equal(
        observed.retrieved_context,
        expected.retrieved_context,
    )
    assert torch.equal(
        observed.attention_weights,
        expected.attention_weights,
    )


def test_custom_kernel_is_preserved_exactly() -> None:
    memory = _urban_memory()
    config = _cross_config()
    kernel = (
        build_hazard_cross_attention_multihead_kernel(
            config,
            sequence_dim=memory.sequence_hidden_dim,
        )
        .to(
            device=memory.device,
            dtype=memory.dtype,
        )
    )

    module = build_hazard_cross_attention(
        config,
        sequence_dim=memory.sequence_hidden_dim,
        kernel=kernel,
    )

    assert module.kernel is kernel


def test_mismatched_kernel_config_is_rejected() -> None:
    memory = _urban_memory()
    facade_config = _cross_config(
        use_bias=True
    )
    kernel = build_hazard_cross_attention_multihead_kernel(
        _cross_config(
            use_bias=False
        ),
        sequence_dim=memory.sequence_hidden_dim,
    )

    with pytest.raises(
        ValueError,
        match=r"kernel\.config",
    ):
        build_hazard_cross_attention(
            facade_config,
            sequence_dim=memory.sequence_hidden_dim,
            kernel=kernel,
        )


def test_retrieval_rejects_sequence_width_mismatch() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = build_hazard_cross_attention(
        _cross_config(),
        sequence_dim=memory.sequence_hidden_dim + 2,
    ).to(
        dtype=memory.dtype,
        device=memory.device,
    )

    with pytest.raises(
        ValueError,
        match="sequence width",
    ):
        module(
            memory,
            query,
        )


def test_retrieval_rejects_query_width_mismatch() -> None:
    memory = _urban_memory()
    wrong_values = torch.zeros(
        G,
        Q + 1,
        dtype=memory.dtype,
        device=memory.device,
    )
    query = _graph_hazard_query(
        query_values=wrong_values,
        lineage="wrong-query-width",
    )
    module = _retriever(memory)

    with pytest.raises(
        ValueError,
        match="query",
    ):
        module(
            memory,
            query,
        )


def test_retrieval_rejects_module_source_dtype_mismatch() -> None:
    memory = _urban_memory(
        dtype=torch.float64
    )
    query = _graph_hazard_query(
        dtype=torch.float64
    )
    module = build_hazard_cross_attention(
        _cross_config(),
        sequence_dim=memory.sequence_hidden_dim,
    ).to(dtype=torch.float32)

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        module(
            memory,
            query,
        )


def test_node_scoped_membership_mismatch_is_rejected() -> None:
    memory = _urban_memory()
    query = _node_hazard_query(
        memory,
        node_batch_index=torch.tensor(
            [0, 1, 1],
            dtype=torch.long,
        ),
    )
    module = _retriever(memory)

    with pytest.raises(
        ValueError,
        match="node_batch_index",
    ):
        module(
            memory,
            query,
        )


# =============================================================================
# Retrieval gradients
# =============================================================================


def test_retrieval_gradients_reach_sources_and_all_projection_layers() -> None:
    memory = _urban_memory(
        include_zero_history=False
    )
    query = _node_hazard_query(memory)
    _enable_source_gradients(
        memory,
        query,
    )
    module = _retriever(memory)

    output = module(
        memory,
        query,
    )
    coefficient = torch.arange(
        1,
        T + 1,
        dtype=output.dtype,
        device=output.device,
    ).reshape(1, 1, T)

    loss = (
        output.retrieved_context.square().mean()
        + (
            output.attention_weights
            * coefficient
        ).sum()
    )
    loss.backward()

    assert memory.sequence_encoding.encoded_sequence.grad is not None
    assert query.query.grad is not None
    assert bool(
        torch.isfinite(
            memory.sequence_encoding.encoded_sequence.grad
        ).all().item()
    )
    assert bool(
        torch.isfinite(
            query.query.grad
        ).all().item()
    )

    for parameter in module.parameters():
        assert parameter.grad is not None
        assert bool(
            torch.isfinite(
                parameter.grad
            ).all().item()
        )


def test_retrieval_padding_and_node_zero_history_gradients_are_zero() -> None:
    memory = _urban_memory()
    query = _node_hazard_query(memory)
    _enable_source_gradients(
        memory,
        query,
    )
    module = _retriever(memory)

    output = module(
        memory,
        query,
    )
    coefficient = torch.arange(
        1,
        T + 1,
        dtype=output.dtype,
        device=output.device,
    ).reshape(1, 1, T)
    loss = (
        output.retrieved_context.square().sum()
        + (
            output.attention_weights
            * coefficient
        ).sum()
    )
    loss.backward()

    sequence_grad = (
        memory.sequence_encoding.encoded_sequence.grad
    )
    query_grad = query.query.grad

    assert sequence_grad is not None
    assert query_grad is not None
    assert torch.equal(
        sequence_grad[~memory.sequence_encoding.timestep_mask],
        torch.zeros_like(
            sequence_grad[~memory.sequence_encoding.timestep_mask]
        ),
    )
    assert torch.equal(
        sequence_grad[1],
        torch.zeros_like(
            sequence_grad[1]
        ),
    )
    assert torch.equal(
        query_grad[1],
        torch.zeros_like(
            query_grad[1]
        ),
    )


# =============================================================================
# Retrieved-only fusion
# =============================================================================


def test_retrieved_only_forward_preserves_exact_retrieval_tensor() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )

    output = fusion(
        cross_run
    )

    assert isinstance(
        output,
        HazardQueriedMemory,
    )
    assert output.source_urban_memory is cross_run.source_urban_memory
    assert output.source_hazard_query is cross_run.source_hazard_query
    assert output.node_hazard_query is cross_run.node_hazard_query
    assert output.retrieval is cross_run.public_output
    assert output.fused_memory is cross_run.retrieved_context


def test_retrieved_only_fusion_has_zero_parameters_and_no_children() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )

    assert fusion.parameter_count == 0
    assert fusion.trainable_parameter_count == 0
    assert fusion.query_projection is None
    assert tuple(fusion.named_children()) == ()


def test_retrieved_only_rich_run_metadata_reports_identity_path() -> None:
    run, fusion, cross_run = _complete_fusion_run(
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    )

    assert isinstance(
        run,
        HazardMemoryFusionRun,
    )
    assert run.source_cross_attention_run is cross_run
    assert run.execution_metadata.execution_path == (
        HazardMemoryFusionExecutionPath.RETRIEVED_ONLY
    )
    assert run.execution_metadata.fusion_executed is False
    assert run.execution_metadata.query_projection_executed is False
    assert run.execution_metadata.residual_addition_executed is False
    assert run.fused_memory is run.retrieved_context
    assert fusion.parameter_count == 0


def test_retrieved_only_fusion_does_not_call_any_projection() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )

    output = fusion(
        cross_run
    )

    assert output.fused_memory is cross_run.retrieved_context


# =============================================================================
# Projected-sum fusion
# =============================================================================


def test_projected_sum_matches_explicit_linear_residual_equation() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    assert fusion.query_projection is not None

    with torch.no_grad():
        fusion.query_projection.weight.copy_(
            torch.arange(
                R * Q,
                dtype=cross_run.dtype,
                device=cross_run.device,
            ).reshape(R, Q)
            / 100.0
        )
        assert fusion.query_projection.bias is not None
        fusion.query_projection.bias.copy_(
            torch.arange(
                R,
                dtype=cross_run.dtype,
                device=cross_run.device,
            )
            / 10.0
        )

    expected_projected = fusion.query_projection(
        cross_run.node_hazard_query
    )
    expected_fused = projected_sum_hazard_memory(
        cross_run.retrieved_context,
        expected_projected,
    )

    output = fusion(
        cross_run
    )

    assert torch.equal(
        output.fused_memory,
        expected_fused,
    )


def test_projected_sum_preserves_exact_sources_and_retrieval() -> None:
    run, _, cross_run = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )

    assert run.public_output.source_urban_memory is (
        cross_run.source_urban_memory
    )
    assert run.public_output.source_hazard_query is (
        cross_run.source_hazard_query
    )
    assert run.public_output.node_hazard_query is (
        cross_run.node_hazard_query
    )
    assert run.public_output.retrieval is (
        cross_run.public_output
    )


def test_projected_sum_retains_projected_query_when_requested() -> None:
    run, _, _ = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM,
        preserve_components=True,
    )

    components = run.public_output.fusion_components

    assert isinstance(
        components,
        MappingProxyType,
    )
    assert tuple(components) == (
        "projected_hazard_query",
    )
    assert torch.equal(
        run.fused_memory,
        (
            run.retrieved_context
            + components["projected_hazard_query"]
        ),
    )


def test_projected_sum_omits_components_when_not_requested() -> None:
    run, _, _ = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM,
        preserve_components=False,
    )

    assert isinstance(
        run.public_output.fusion_components,
        MappingProxyType,
    )
    assert not run.public_output.fusion_components


def test_projected_sum_executes_query_projection_once() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    assert fusion.query_projection is not None

    calls = 0

    def hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        _output: Any,
    ) -> None:
        nonlocal calls
        calls += 1

    handle = fusion.query_projection.register_forward_hook(
        hook
    )
    try:
        fusion.fuse_with_run(
            cross_run
        )
    finally:
        handle.remove()

    assert calls == 1


def test_projected_sum_can_create_nonzero_zero_history_fused_state() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    assert fusion.query_projection is not None

    with torch.no_grad():
        fusion.query_projection.weight.zero_()
        assert fusion.query_projection.bias is not None
        fusion.query_projection.bias.fill_(
            2.0
        )

    output = fusion(
        cross_run
    )

    assert torch.equal(
        cross_run.retrieved_context[1],
        torch.zeros_like(
            cross_run.retrieved_context[1]
        ),
    )
    assert torch.equal(
        output.fused_memory[1],
        torch.full_like(
            output.fused_memory[1],
            2.0,
        ),
    )


def test_projected_sum_module_owns_exactly_one_linear_child() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )

    assert tuple(
        name
        for name, _ in fusion.named_children()
    ) == (
        "query_projection",
    )
    assert isinstance(
        fusion.query_projection,
        nn.Linear,
    )
    assert fusion.query_projection.in_features == Q
    assert fusion.query_projection.out_features == R


# =============================================================================
# Fusion wrappers, provenance, snapshots, train/eval, and state dicts
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    ),
)
def test_functional_fusion_wrappers_match_direct_calls(
    policy: HazardMemoryFusionPolicy,
) -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        policy,
    )

    direct = fusion(
        cross_run
    )
    wrapped = fuse_hazard_queried_memory(
        fusion,
        cross_run,
    )
    rich = fuse_hazard_queried_memory_with_run(
        fusion,
        cross_run,
    )

    assert torch.equal(
        wrapped.fused_memory,
        direct.fused_memory,
    )
    assert isinstance(
        rich,
        HazardMemoryFusionRun,
    )


def test_functional_fusion_wrapper_rejects_wrong_module() -> None:
    cross_run, _, _ = _retrieval_run()

    with pytest.raises(
        TypeError,
        match="HazardMemoryFusion",
    ):
        fuse_hazard_queried_memory(
            nn.Identity(),  # type: ignore[arg-type]
            cross_run,
        )


@pytest.mark.parametrize(
    "policy",
    (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    ),
)
def test_fusion_lineage_preserves_memory_query_and_retrieval_sources(
    policy: HazardMemoryFusionPolicy,
) -> None:
    run, _, cross_run = _complete_fusion_run(
        policy
    )

    assert (
        run
        .public_output
        .computation_provenance
        .lineage
        .source_lineage_fingerprints
    ) == (
        cross_run.source_urban_memory.lineage_fingerprint(),
        cross_run.source_hazard_query.lineage_fingerprint,
        cross_run.public_output.lineage_fingerprint(),
    )


@pytest.mark.parametrize(
    "policy",
    (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    ),
)
def test_fusion_snapshot_round_trip(
    policy: HazardMemoryFusionPolicy,
) -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        policy,
    )
    snapshot = fusion.build_parameter_snapshot(
        checkpoint_id="fusion-checkpoint",
        training_step=23,
    )

    fusion.validate_parameter_snapshot(
        snapshot
    )
    run = fusion.fuse_with_run(
        cross_run,
        parameter_snapshot=snapshot,
    )

    assert run.parameter_snapshot_fingerprint == (
        snapshot.parameter_snapshot_fingerprint
    )


def test_stale_projected_sum_snapshot_fails_before_projection() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    assert fusion.query_projection is not None
    snapshot = fusion.build_parameter_snapshot()

    with torch.no_grad():
        fusion.query_projection.weight[0, 0] += 1.0

    calls = 0

    def hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        _output: Any,
    ) -> None:
        nonlocal calls
        calls += 1

    handle = fusion.query_projection.register_forward_hook(
        hook
    )
    try:
        with pytest.raises(
            ValueError,
            match="stale",
        ):
            fusion(
                cross_run,
                parameter_snapshot=snapshot,
            )
    finally:
        handle.remove()

    assert calls == 0


def test_ordinary_fusion_does_not_build_parameter_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "ordinary fusion must not build a parameter snapshot"
        )

    monkeypatch.setattr(
        output_fusion_module,
        "build_hazard_memory_fusion_parameter_snapshot_provenance",
        forbidden,
    )

    output = fusion(
        cross_run
    )
    assert isinstance(
        output,
        HazardQueriedMemory,
    )


@pytest.mark.parametrize(
    "policy",
    (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    ),
)
def test_train_eval_fusion_values_match_and_metadata_changes(
    policy: HazardMemoryFusionPolicy,
) -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        policy,
    )

    fusion.train()
    train_run = fusion.fuse_with_run(
        cross_run
    )

    fusion.eval()
    eval_run = fusion.fuse_with_run(
        cross_run
    )

    assert torch.equal(
        train_run.fused_memory,
        eval_run.fused_memory,
    )
    assert train_run.execution_metadata.training is True
    assert eval_run.execution_metadata.training is False


def test_projected_sum_state_dict_round_trip() -> None:
    torch.manual_seed(53)
    cross_run, _, _ = _retrieval_run()
    first, config = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    expected = first(
        cross_run
    )

    second = (
        build_hazard_memory_fusion(
            config,
            query_dim=cross_run.query_dim,
            retrieval_dim=cross_run.output_dim,
        )
        .to(
            device=cross_run.device,
            dtype=cross_run.dtype,
        )
    )
    second.load_state_dict(
        first.state_dict()
    )
    observed = second(
        cross_run
    )

    assert torch.equal(
        observed.fused_memory,
        expected.fused_memory,
    )


def test_retrieved_only_state_dict_is_empty() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )

    assert not fusion.state_dict()


def test_fusion_rejects_query_dimension_mismatch() -> None:
    cross_run, _, _ = _retrieval_run()

    fusion = build_hazard_memory_fusion(
        _fusion_config(
            HazardMemoryFusionPolicy.PROJECTED_SUM
        ),
        query_dim=cross_run.query_dim + 1,
        retrieval_dim=cross_run.output_dim,
    ).to(
        dtype=cross_run.dtype,
        device=cross_run.device,
    )

    with pytest.raises(
        ValueError,
        match="query width",
    ):
        fusion(
            cross_run
        )


def test_fusion_rejects_source_dtype_mismatch() -> None:
    cross_run, _, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    fusion = fusion.to(dtype=torch.float32)

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        fusion(
            cross_run
        )


def test_unsupported_fusion_policy_is_rejected() -> None:
    config = HazardMemoryFusionConfig(
        policy=HazardMemoryFusionPolicy.CONCAT_PROJECTION,
        output_dim=R,
        include_retrieved_context=True,
        include_generic_pooled_memory=False,
        include_hazard_query=True,
        include_current_node_state=False,
        current_node_dim=None,
        projection_hidden_dim=None,
        dropout=0.0,
        use_bias=True,
        preserve_components_for_diagnostics=True,
    )

    with pytest.raises(
        NotImplementedError,
        match="retrieved_only.*projected_sum",
    ):
        build_hazard_memory_fusion(
            config,
            query_dim=Q,
            retrieval_dim=R,
        )


# =============================================================================
# End-to-end retrieval + fusion gradients and no recomputation
# =============================================================================


def test_projected_sum_gradients_flow_through_retrieval_and_fusion() -> None:
    memory = _urban_memory(
        include_zero_history=False
    )
    query = _node_hazard_query(memory)
    _enable_source_gradients(
        memory,
        query,
    )

    retriever = _retriever(memory)
    cross_run = retriever.retrieve_with_run(
        memory,
        query,
    )
    cross_run.retrieved_context.retain_grad()

    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    fusion_run = fusion.fuse_with_run(
        cross_run
    )

    loss = (
        fusion_run.fused_memory.square().mean()
        + cross_run.attention_weights.square().sum()
    )
    loss.backward()

    assert cross_run.retrieved_context.grad is not None
    assert memory.sequence_encoding.encoded_sequence.grad is not None
    assert query.query.grad is not None

    for parameter in retriever.parameters():
        assert parameter.grad is not None
    for parameter in fusion.parameters():
        assert parameter.grad is not None


def test_fusion_never_reexecutes_cross_attention() -> None:
    cross_run, retriever, _ = _retrieval_run()
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "fusion must not reexecute the retrieval kernel"
        )

    retriever.kernel.forward = forbidden  # type: ignore[method-assign]

    output = fusion(
        cross_run
    )

    assert isinstance(
        output,
        HazardQueriedMemory,
    )


def test_complete_workflow_preserves_exact_source_chain() -> None:
    memory = _urban_memory(
        with_generic_pooling=True
    )
    query = _graph_hazard_query()
    retriever = _retriever(memory)
    cross_run = retriever.retrieve_with_run(
        memory,
        query,
    )
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    fusion_run = fusion.fuse_with_run(
        cross_run
    )

    assert fusion_run.source_cross_attention_run is cross_run
    assert fusion_run.source_urban_memory is memory
    assert fusion_run.source_hazard_query is query
    assert fusion_run.retrieval is cross_run.public_output
    assert (
        fusion_run
        .public_output
        .source_urban_memory
        .temporal_pooling
        is memory.temporal_pooling
    )


# =============================================================================
# Optional CUDA end-to-end coverage
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_retrieved_only_run_to_cuda_preserves_exact_tensor_identity() -> None:
    fusion_run, _, source_cross_attention_run = (
        _complete_fusion_run(
            HazardMemoryFusionPolicy.RETRIEVED_ONLY
        )
    )

    assert fusion_run.device.type == "cpu"
    assert (
        fusion_run.fused_memory
        is fusion_run.retrieved_context
    )

    moved_run = fusion_run.to(
        "cuda"
    )

    assert moved_run.device.type == "cuda"
    assert moved_run.dtype == fusion_run.dtype

    assert moved_run is not fusion_run
    assert (
        moved_run.source_cross_attention_run
        is not source_cross_attention_run
    )

    assert (
        moved_run.fused_memory
        is moved_run.retrieved_context
    )

    assert (
        moved_run.public_output.retrieval
        is moved_run
        .source_cross_attention_run
        .public_output
    )

    assert (
        moved_run.public_output.source_urban_memory
        is moved_run
        .source_cross_attention_run
        .source_urban_memory
    )

    assert (
        moved_run.public_output.source_hazard_query
        is moved_run
        .source_cross_attention_run
        .source_hazard_query
    )

    assert (
        moved_run.public_output.node_hazard_query
        is moved_run
        .source_cross_attention_run
        .node_hazard_query
    )

    assert torch.equal(
        moved_run.fused_memory.cpu(),
        fusion_run.fused_memory,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
@pytest.mark.parametrize(
    "policy",
    (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    ),
)
def test_complete_retrieval_and_fusion_on_cuda(
    dtype: torch.dtype,
    policy: HazardMemoryFusionPolicy,
) -> None:
    device = torch.device("cuda")
    memory = _urban_memory(
        dtype=dtype,
        device=device,
    )
    query = _graph_hazard_query(
        dtype=dtype,
        device=device,
    )

    retriever = _retriever(memory)
    cross_run = retriever.retrieve_with_run(
        memory,
        query,
    )
    fusion, _ = _fusion_module(
        cross_run,
        policy,
    )
    fused_run = fusion.fuse_with_run(
        cross_run
    )

    assert cross_run.device == memory.device
    assert cross_run.dtype == dtype
    assert fused_run.device == memory.device
    assert fused_run.dtype == dtype
    assert torch.equal(
        cross_run.retrieved_context[1],
        torch.zeros_like(
            cross_run.retrieved_context[1]
        ),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_cuda_projected_sum_gradients_reach_both_modules() -> None:
    device = torch.device("cuda")
    memory = _urban_memory(
        include_zero_history=False,
        dtype=torch.float64,
        device=device,
    )
    query = _node_hazard_query(memory)
    _enable_source_gradients(
        memory,
        query,
    )

    retriever = _retriever(memory)
    cross_run = retriever.retrieve_with_run(
        memory,
        query,
    )
    fusion, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )

    output = fusion(
        cross_run
    )
    output.fused_memory.square().mean().backward()

    assert memory.sequence_encoding.encoded_sequence.grad is not None
    assert query.query.grad is not None
    assert all(
        parameter.grad is not None
        for parameter in retriever.parameters()
    )
    assert all(
        parameter.grad is not None
        for parameter in fusion.parameters()
    )
