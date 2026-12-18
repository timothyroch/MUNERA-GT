"""
Diagnostics and package-export tests for Phase 10 hazard cross-attention.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                hazard/
                    cross_attention/
                        test_cross_attention_diagnostics_exports.py

Modules under test:
    hazard/cross_attention/diagnostics.py
    hazard/cross_attention/__init__.py

The suite freezes the final Phase 10 observability and package boundaries:

- diagnostics consume completed retrieval and fusion runs only;
- diagnostics never re-execute retrieval, fusion, projections, or normalization;
- diagnostic records are frozen, tensor-free, serializable, and fingerprinted;
- retrieval summaries match retained masks, weights, context, and provenance;
- fusion summaries match exact identity or projected residual semantics;
- combined summaries require the exact retrieval run retained by fusion;
- graph-scoped, node-scoped, mixed-history, and all-zero runs are covered;
- explicit parameter-snapshot availability is reported without implicit hashing;
- package exports are duplicate-free, public, defined, and collision-resolved;
- the private ``_provenance`` module does not leak through ``__all__``.

The diagnostic quantities describe internal model behavior. They are not
causal attribution, calibrated uncertainty, or raw-feature importance.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import math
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
    HazardQueryAlignmentScope,
    TemporalQueryRetrievalHeadReduction,
    TemporalQueryRetrievalKind,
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

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention as cross_attention_package
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.diagnostics as diagnostics_module

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.cross_attention import (
    HazardCrossAttention,
    build_hazard_cross_attention,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.diagnostics import (
    HAZARD_CONDITIONED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_GENERIC_POOLING_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCORE_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_TENSOR_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY,
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ZERO_HISTORY_POLICY,
    HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPONENT_POLICY,
    HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
    HAZARD_MEMORY_FUSION_DIAGNOSTICS_DELTA_POLICY,
    HAZARD_MEMORY_FUSION_DIAGNOSTICS_RETRIEVED_ONLY_POLICY,
    HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION,
    HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    HazardConditionedMemoryDiagnosticReport,
    HazardConditionedMemoryDiagnostics,
    HazardCrossAttentionDiagnosticReport,
    HazardCrossAttentionDiagnostics,
    HazardMemoryFusionDiagnosticReport,
    HazardMemoryFusionDiagnostics,
    collect_hazard_conditioned_memory_diagnostics,
    collect_hazard_cross_attention_diagnostics,
    collect_hazard_memory_fusion_diagnostics,
    compute_hazard_conditioned_memory_diagnostics,
    compute_hazard_cross_attention_diagnostics,
    compute_hazard_memory_fusion_diagnostics,
    diagnose_hazard_conditioned_memory,
    diagnose_hazard_cross_attention,
    diagnose_hazard_cross_attention_run,
    diagnose_hazard_memory_fusion,
    diagnose_hazard_memory_fusion_run,
    validate_diagnostics_compatibility,
    validate_fusion_diagnostics_compatibility,
    validate_hazard_conditioned_memory_diagnostics_compatibility,
    validate_hazard_cross_attention_diagnostics_compatibility,
    validate_hazard_memory_fusion_diagnostics_compatibility,
    validate_retrieval_diagnostics_compatibility,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.multihead import (
    HazardCrossAttentionMultiheadKernel,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.output_fusion import (
    HazardMemoryFusion,
    build_hazard_memory_fusion,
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
# Local inspection helpers
# =============================================================================


def _assert_no_tensors(value: Any) -> None:
    if isinstance(value, torch.Tensor):
        raise AssertionError("Diagnostic payload unexpectedly retained a tensor.")
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_no_tensors(key)
            _assert_no_tensors(child)
    elif isinstance(value, (tuple, list, set, frozenset)):
        for child in value:
            _assert_no_tensors(child)


def _uniform_attention_run(
    *,
    all_zero: bool = False,
    with_generic_pooling: bool = False,
) -> tuple[HazardCrossAttentionRun, HazardCrossAttention]:
    memory = _urban_memory(
        all_zero=all_zero,
        with_generic_pooling=with_generic_pooling,
    )
    query = _graph_hazard_query(
        dtype=memory.dtype,
        device=memory.device,
    )
    module = _retriever(memory)

    with torch.no_grad():
        module.query_projection.weight.zero_()
        module.key_projection.weight.zero_()
        if module.query_projection.bias is not None:
            module.query_projection.bias.zero_()
        if module.key_projection.bias is not None:
            module.key_projection.bias.zero_()

    return (
        module.retrieve_with_run(memory, query),
        module,
    )


# =============================================================================
# Stable identities, aliases, and serialization contracts
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION,
        HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION,
        HAZARD_CONDITIONED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
        HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_TENSOR_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCORE_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_GENERIC_POOLING_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ZERO_HISTORY_POLICY,
        HAZARD_MEMORY_FUSION_DIAGNOSTICS_DELTA_POLICY,
        HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPONENT_POLICY,
        HAZARD_MEMORY_FUSION_DIAGNOSTICS_RETRIEVED_ONLY_POLICY,
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
        HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    ),
)
def test_diagnostic_identity_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(value, str)
    assert value.strip()


def test_default_near_one_hot_threshold_is_bounded() -> None:
    assert HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD == 0.99
    assert 0.0 < HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD <= 1.0


def test_diagnostic_record_aliases_are_exact() -> None:
    assert HazardCrossAttentionDiagnosticReport is HazardCrossAttentionDiagnostics
    assert HazardMemoryFusionDiagnosticReport is HazardMemoryFusionDiagnostics
    assert HazardConditionedMemoryDiagnosticReport is HazardConditionedMemoryDiagnostics


def test_computation_aliases_are_exact() -> None:
    assert collect_hazard_cross_attention_diagnostics is compute_hazard_cross_attention_diagnostics
    assert diagnose_hazard_cross_attention is compute_hazard_cross_attention_diagnostics
    assert diagnose_hazard_cross_attention_run is compute_hazard_cross_attention_diagnostics
    assert collect_hazard_memory_fusion_diagnostics is compute_hazard_memory_fusion_diagnostics
    assert diagnose_hazard_memory_fusion is compute_hazard_memory_fusion_diagnostics
    assert diagnose_hazard_memory_fusion_run is compute_hazard_memory_fusion_diagnostics
    assert collect_hazard_conditioned_memory_diagnostics is compute_hazard_conditioned_memory_diagnostics
    assert diagnose_hazard_conditioned_memory is compute_hazard_conditioned_memory_diagnostics


def test_compatibility_aliases_are_exact() -> None:
    assert validate_retrieval_diagnostics_compatibility is (
        validate_hazard_cross_attention_diagnostics_compatibility
    )
    assert validate_fusion_diagnostics_compatibility is (
        validate_hazard_memory_fusion_diagnostics_compatibility
    )
    assert validate_diagnostics_compatibility is (
        validate_hazard_cross_attention_diagnostics_compatibility
    )


@pytest.mark.parametrize(
    "kind",
    ("retrieval", "fusion", "combined"),
)
def test_diagnostic_records_are_tensor_free_json_serializable_and_deterministic(
    kind: str,
) -> None:
    cross_run, retrieval_module, _ = _retrieval_run()
    fusion_module, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    fusion_run = fusion_module.fuse_with_run(cross_run)

    if kind == "retrieval":
        record: Any = compute_hazard_cross_attention_diagnostics(
            retrieval_module,
            cross_run,
        )
    elif kind == "fusion":
        record = compute_hazard_memory_fusion_diagnostics(
            fusion_module,
            fusion_run,
        )
    else:
        record = compute_hazard_conditioned_memory_diagnostics(
            retrieval_module,
            cross_run,
            fusion_module=fusion_module,
            fusion_run=fusion_run,
        )

    payload = record.semantic_dict()
    _assert_no_tensors(payload)
    serialized = json.dumps(
        payload,
        sort_keys=True,
        allow_nan=False,
    )

    assert serialized
    assert record.fingerprint() == record.fingerprint()


def test_retrieval_diagnostic_is_frozen_and_replace_revalidates() -> None:
    run, module, _ = _retrieval_run()
    record = compute_hazard_cross_attention_diagnostics(module, run)

    with pytest.raises(FrozenInstanceError):
        record.training = True  # type: ignore[misc]

    changed = record.replace(
        near_one_hot_threshold=0.5
    )
    assert changed.near_one_hot_threshold == 0.5
    assert changed.fingerprint() != record.fingerprint()

    with pytest.raises(
        ValueError,
        match="generic pooling",
    ):
        record.replace(
            generic_pooling_consumed=True
        )

    with pytest.raises(
        ValueError,
        match="do not retain score",
    ):
        record.replace(
            scores_retained=True
        )


def test_fusion_diagnostic_is_frozen_and_replace_revalidates() -> None:
    fusion_run, fusion_module, _ = _complete_fusion_run(
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    )
    record = compute_hazard_memory_fusion_diagnostics(
        fusion_module,
        fusion_run,
    )

    with pytest.raises(FrozenInstanceError):
        record.training = True  # type: ignore[misc]

    with pytest.raises(
        ValueError,
        match="exact retrieval tensor identity",
    ):
        record.replace(
            retrieved_context_identity_reused=False
        )

    with pytest.raises(
        ValueError,
        match="exact-zero fusion delta",
    ):
        record.replace(
            maximum_fusion_delta_norm=1.0
        )


# =============================================================================
# Retrieval diagnostics from completed runs
# =============================================================================


def test_standard_retrieval_diagnostics_match_execution_contract() -> None:
    run, module, _ = _retrieval_run()

    record = compute_hazard_cross_attention_diagnostics(
        module,
        run,
    )

    assert isinstance(record, HazardCrossAttentionDiagnostics)
    assert record.execution_path == HazardCrossAttentionExecutionPath.STANDARD
    assert record.training == module.training
    assert record.node_count == N
    assert record.graph_count == G
    assert record.storage_sequence_length == T
    assert record.query_dim == Q
    assert record.sequence_dim == H
    assert record.key_dim == KEY_DIM
    assert record.value_dim == VALUE_DIM
    assert record.key_head_dim == KEY_DIM // A
    assert record.value_head_dim == VALUE_DIM // A
    assert record.num_heads == A
    assert record.output_dim == R
    assert record.nonempty_node_count == 2
    assert record.zero_history_node_count == 1
    assert record.minimum_valid_length == 0
    assert record.mean_valid_length == pytest.approx(7.0 / 3.0)
    assert record.maximum_valid_length == 4
    assert record.valid_timestep_count == 7
    assert record.valid_node_head_row_count == 4
    assert all(
        (
            record.query_projection_executed,
            record.key_projection_executed,
            record.value_projection_executed,
            record.scoring_executed,
            record.normalization_executed,
            record.aggregation_executed,
            record.output_projection_executed,
        )
    )


def test_standard_retrieval_diagnostics_report_exact_mask_integrity() -> None:
    run, module, _ = _retrieval_run()
    record = compute_hazard_cross_attention_diagnostics(module, run)

    assert record.nonfinite_score_count == 0
    assert record.nonfinite_weight_count == 0
    assert record.nonfinite_retrieved_context_count == 0
    assert record.maximum_invalid_timestep_mass == 0.0
    assert record.maximum_row_normalization_error <= 1e-6
    assert record.maximum_zero_history_weight_magnitude == 0.0
    assert record.maximum_zero_history_retrieved_context_magnitude == 0.0
    assert record.scores_retained is False


def test_retrieval_norm_diagnostics_match_retained_tensors() -> None:
    run, module, _ = _retrieval_run()
    record = compute_hazard_cross_attention_diagnostics(module, run)

    retrieved_norms = torch.linalg.vector_norm(
        run.retrieved_context.detach(),
        dim=-1,
    )
    query_norms = torch.linalg.vector_norm(
        run.node_hazard_query.detach(),
        dim=-1,
    )
    valid_states = run.source_sequence.encoded_sequence.detach()[
        run.source_sequence.timestep_mask
    ]
    valid_norms = torch.linalg.vector_norm(valid_states, dim=-1)

    assert record.mean_retrieved_context_norm == pytest.approx(
        float(retrieved_norms.mean().item())
    )
    assert record.maximum_retrieved_context_norm == pytest.approx(
        float(retrieved_norms.max().item())
    )
    assert record.mean_nonempty_retrieved_context_norm == pytest.approx(
        float(retrieved_norms[[0, 2]].mean().item())
    )
    assert record.mean_node_hazard_query_norm == pytest.approx(
        float(query_norms.mean().item())
    )
    assert record.maximum_node_hazard_query_norm == pytest.approx(
        float(query_norms.max().item())
    )
    assert record.mean_valid_encoded_state_norm == pytest.approx(
        float(valid_norms.mean().item())
    )
    assert record.maximum_valid_encoded_state_norm == pytest.approx(
        float(valid_norms.max().item())
    )


def test_uniform_attention_entropy_and_concentration_are_exact() -> None:
    run, module = _uniform_attention_run()
    record = compute_hazard_cross_attention_diagnostics(module, run)

    expected_entropy = (
        math.log(3.0) + math.log(4.0)
    ) / 2.0
    expected_maximum = (
        (1.0 / 3.0) + (1.0 / 4.0)
    ) / 2.0

    assert record.mean_attention_entropy == pytest.approx(expected_entropy)
    assert record.mean_normalized_attention_entropy == pytest.approx(1.0)
    assert record.mean_maximum_attention_weight == pytest.approx(expected_maximum)
    assert record.near_one_hot_fraction == 0.0
    assert record.mean_attention_entropy_by_head == pytest.approx(
        (expected_entropy, expected_entropy)
    )
    assert record.mean_maximum_attention_weight_by_head == pytest.approx(
        (expected_maximum, expected_maximum)
    )


def test_custom_near_one_hot_threshold_changes_only_concentration_thresholding() -> None:
    run, module = _uniform_attention_run()

    low = compute_hazard_cross_attention_diagnostics(
        module,
        run,
        near_one_hot_threshold=0.2,
    )
    high = compute_hazard_cross_attention_diagnostics(
        module,
        run,
        near_one_hot_threshold=0.9,
    )

    assert low.near_one_hot_fraction == 1.0
    assert high.near_one_hot_fraction == 0.0
    assert low.mean_attention_entropy == pytest.approx(high.mean_attention_entropy)
    assert low.mean_maximum_attention_weight == pytest.approx(
        high.mean_maximum_attention_weight
    )


@pytest.mark.parametrize(
    "threshold",
    (0.0, -0.1, 1.1, float("nan"), float("inf")),
)
def test_invalid_near_one_hot_threshold_is_rejected(
    threshold: float,
) -> None:
    run, module, _ = _retrieval_run()

    with pytest.raises(
        (TypeError, ValueError),
        match="threshold",
    ):
        compute_hazard_cross_attention_diagnostics(
            module,
            run,
            near_one_hot_threshold=threshold,
        )


def test_all_zero_retrieval_diagnostics_have_no_concentration_means() -> None:
    run, module = _uniform_attention_run(all_zero=True)

    record = compute_hazard_cross_attention_diagnostics(module, run)

    assert record.execution_path == (
        HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert record.nonempty_node_count == 0
    assert record.zero_history_node_count == N
    assert record.valid_timestep_count == 0
    assert record.valid_node_head_row_count == 0
    assert record.mean_attention_entropy is None
    assert record.mean_normalized_attention_entropy is None
    assert record.mean_maximum_attention_weight is None
    assert record.near_one_hot_fraction is None
    assert record.mean_attention_entropy_by_head == (None, None)
    assert record.mean_maximum_attention_weight_by_head == (None, None)
    assert record.mean_nonempty_retrieved_context_norm is None
    assert record.mean_valid_encoded_state_norm is None
    assert record.maximum_valid_encoded_state_norm == 0.0
    assert not any(
        (
            record.query_projection_executed,
            record.key_projection_executed,
            record.value_projection_executed,
            record.scoring_executed,
            record.normalization_executed,
            record.aggregation_executed,
            record.output_projection_executed,
        )
    )


def test_diagnostics_report_generic_pooling_presence_without_consumption() -> None:
    run, module = _uniform_attention_run(
        with_generic_pooling=True
    )
    record = compute_hazard_cross_attention_diagnostics(module, run)

    assert run.source_urban_memory.temporal_pooling is not None
    assert record.generic_pooling_present is True
    assert record.generic_pooling_consumed is False


def test_retrieval_diagnostics_report_graph_and_node_alignment_scopes() -> None:
    memory = _urban_memory()
    module = _retriever(memory)

    graph_query = _graph_hazard_query()
    graph_run = module.retrieve_with_run(memory, graph_query)
    graph_record = compute_hazard_cross_attention_diagnostics(module, graph_run)

    node_query = _node_hazard_query(memory)
    node_run = module.retrieve_with_run(memory, node_query)
    node_record = compute_hazard_cross_attention_diagnostics(module, node_run)

    assert graph_record.query_alignment_scope == (
        HazardQueryAlignmentScope.GRAPH_BROADCAST.value
    )
    assert node_record.query_alignment_scope == HazardQueryAlignmentScope.NODE.value
    assert graph_record.query_alignment_fingerprint == (
        graph_run.public_output.query_alignment_fingerprint
    )
    assert node_record.query_alignment_fingerprint == (
        node_run.public_output.query_alignment_fingerprint
    )


def test_retrieval_diagnostics_preserve_provenance_identities() -> None:
    run, module, _ = _retrieval_run()
    record = compute_hazard_cross_attention_diagnostics(module, run)

    assert record.architecture_fingerprint == run.architecture_fingerprint
    assert record.computation_lineage_fingerprint == (
        run.computation_lineage_fingerprint
    )
    assert record.run_lineage_fingerprint == run.lineage_fingerprint()
    assert record.source_sequence_lineage_fingerprint == (
        run.source_sequence.lineage_fingerprint()
    )
    assert record.query_lineage_fingerprint == (
        run.source_hazard_query.lineage_fingerprint
    )


def test_retrieval_diagnostics_report_explicit_snapshot_availability() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    module = _retriever(memory)

    without = module.retrieve_with_run(memory, query)
    snapshot = module.build_parameter_snapshot()
    with_snapshot = module.retrieve_with_run(
        memory,
        query,
        parameter_snapshot=snapshot,
    )

    assert compute_hazard_cross_attention_diagnostics(
        module,
        without,
    ).parameter_snapshot_available is False
    assert compute_hazard_cross_attention_diagnostics(
        module,
        with_snapshot,
    ).parameter_snapshot_available is True


def test_retrieval_diagnostics_do_not_reexecute_any_numerical_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, module, _ = _retrieval_run()

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("diagnostics must not execute retrieval")

    monkeypatch.setattr(module, "forward", forbidden)
    monkeypatch.setattr(module, "retrieve_with_run", forbidden)
    monkeypatch.setattr(module.kernel, "forward", forbidden)
    monkeypatch.setattr(module.projections, "forward", forbidden)
    monkeypatch.setattr(module.normalizer, "forward", forbidden)

    record = compute_hazard_cross_attention_diagnostics(module, run)
    assert isinstance(record, HazardCrossAttentionDiagnostics)


def test_retrieval_diagnostics_do_not_mutate_completed_tensors() -> None:
    run, module, _ = _retrieval_run()
    before_weights = run.attention_weights.clone()
    before_context = run.retrieved_context.clone()
    before_query = run.node_hazard_query.clone()

    compute_hazard_cross_attention_diagnostics(module, run)

    assert torch.equal(run.attention_weights, before_weights)
    assert torch.equal(run.retrieved_context, before_context)
    assert torch.equal(run.node_hazard_query, before_query)


# =============================================================================
# Retrieval compatibility rejection
# =============================================================================


def test_retrieval_compatibility_rejects_wrong_types() -> None:
    run, module, _ = _retrieval_run()

    with pytest.raises(TypeError, match="HazardCrossAttention"):
        validate_hazard_cross_attention_diagnostics_compatibility(
            nn.Identity(),  # type: ignore[arg-type]
            run,
        )
    with pytest.raises(TypeError, match="HazardCrossAttentionRun"):
        validate_hazard_cross_attention_diagnostics_compatibility(
            module,
            object(),  # type: ignore[arg-type]
        )


def test_retrieval_compatibility_rejects_training_state_mismatch() -> None:
    run, module, _ = _retrieval_run(training=False)
    module.train()

    with pytest.raises(ValueError, match="training state"):
        compute_hazard_cross_attention_diagnostics(module, run)


def test_retrieval_compatibility_rejects_architecture_mismatch() -> None:
    run, _, _ = _retrieval_run()
    incompatible = build_hazard_cross_attention(
        _cross_config(use_bias=False),
        sequence_dim=H,
    ).to(dtype=run.dtype, device=run.device)

    with pytest.raises(ValueError, match="architecture"):
        compute_hazard_cross_attention_diagnostics(
            incompatible,
            run,
        )


# =============================================================================
# Fusion diagnostics from completed runs
# =============================================================================


def test_retrieved_only_fusion_diagnostics_report_exact_identity() -> None:
    run, module, cross_run = _complete_fusion_run(
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    )

    record = compute_hazard_memory_fusion_diagnostics(module, run)

    assert record.execution_path == HazardMemoryFusionExecutionPath.RETRIEVED_ONLY
    assert record.fusion_policy == HazardMemoryFusionPolicy.RETRIEVED_ONLY.value
    assert record.fusion_executed is False
    assert record.query_projection_executed is False
    assert record.residual_addition_executed is False
    assert record.parameter_count == 0
    assert record.trainable_parameter_count == 0
    assert record.retained_component_count == 0
    assert record.retained_component_names == ()
    assert record.projected_hazard_query_component_available is False
    assert record.retrieved_context_identity_reused is True
    assert record.source_cross_attention_run_identity_preserved is True
    assert run.fused_memory is cross_run.retrieved_context
    assert record.mean_fusion_delta_norm == 0.0
    assert record.maximum_fusion_delta_norm == 0.0


def test_projected_sum_fusion_diagnostics_match_completed_delta() -> None:
    run, module, _ = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM,
        preserve_components=True,
    )

    record = compute_hazard_memory_fusion_diagnostics(module, run)
    delta = run.fused_memory.detach() - run.retrieved_context.detach()
    delta_norms = torch.linalg.vector_norm(delta, dim=-1)
    component = run.public_output.fusion_components[
        "projected_hazard_query"
    ].detach()
    component_norms = torch.linalg.vector_norm(component, dim=-1)

    assert record.execution_path == HazardMemoryFusionExecutionPath.PROJECTED_SUM
    assert record.fusion_policy == HazardMemoryFusionPolicy.PROJECTED_SUM.value
    assert record.fusion_executed is True
    assert record.query_projection_executed is True
    assert record.residual_addition_executed is True
    assert record.retrieved_context_identity_reused is False
    assert record.retained_component_names == ("projected_hazard_query",)
    assert record.projected_hazard_query_component_available is True
    assert record.mean_fusion_delta_norm == pytest.approx(
        float(delta_norms.mean().item())
    )
    assert record.maximum_fusion_delta_norm == pytest.approx(
        float(delta_norms.max().item())
    )
    assert record.mean_projected_hazard_query_component_norm == pytest.approx(
        float(component_norms.mean().item())
    )
    assert record.maximum_projected_hazard_query_component_norm == pytest.approx(
        float(component_norms.max().item())
    )


def test_projected_sum_without_retained_components_still_reports_delta() -> None:
    run, module, _ = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM,
        preserve_components=False,
    )

    record = compute_hazard_memory_fusion_diagnostics(module, run)

    assert record.retained_component_count == 0
    assert record.retained_component_names == ()
    assert record.projected_hazard_query_component_available is False
    assert record.nonfinite_projected_hazard_query_component_count is None
    assert record.mean_projected_hazard_query_component_norm is None
    assert record.maximum_projected_hazard_query_component_norm is None
    assert record.mean_fusion_delta_norm >= 0.0


def test_fusion_zero_history_diagnostics_distinguish_retrieval_and_fused_state() -> None:
    cross_run, _, _ = _retrieval_run()
    module, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    assert module.query_projection is not None

    with torch.no_grad():
        module.query_projection.weight.zero_()
        assert module.query_projection.bias is not None
        module.query_projection.bias.fill_(2.0)

    run = module.fuse_with_run(cross_run)
    record = compute_hazard_memory_fusion_diagnostics(module, run)

    assert record.maximum_zero_history_retrieved_context_magnitude == 0.0
    assert record.maximum_zero_history_fused_memory_magnitude == 2.0
    assert record.maximum_zero_history_fusion_delta_magnitude == 2.0


def test_fusion_diagnostics_preserve_source_and_provenance_identities() -> None:
    run, module, cross_run = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )
    record = compute_hazard_memory_fusion_diagnostics(module, run)

    assert record.retrieval_architecture_fingerprint == (
        cross_run.architecture_fingerprint
    )
    assert record.retrieval_run_lineage_fingerprint == (
        cross_run.lineage_fingerprint()
    )
    assert record.architecture_fingerprint == run.architecture_fingerprint
    assert record.computation_lineage_fingerprint == (
        run.computation_lineage_fingerprint
    )
    assert record.run_lineage_fingerprint == run.lineage_fingerprint()


def test_fusion_diagnostics_report_explicit_snapshot_availability() -> None:
    cross_run, _, _ = _retrieval_run()
    module, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )

    without = module.fuse_with_run(cross_run)
    snapshot = module.build_parameter_snapshot()
    with_snapshot = module.fuse_with_run(
        cross_run,
        parameter_snapshot=snapshot,
    )

    assert compute_hazard_memory_fusion_diagnostics(
        module,
        without,
    ).parameter_snapshot_available is False
    assert compute_hazard_memory_fusion_diagnostics(
        module,
        with_snapshot,
    ).parameter_snapshot_available is True


def test_fusion_diagnostics_do_not_reexecute_fusion_or_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, module, cross_run = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )
    assert module.query_projection is not None

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("diagnostics must not execute fusion or retrieval")

    monkeypatch.setattr(module, "forward", forbidden)
    monkeypatch.setattr(module, "fuse_with_run", forbidden)
    monkeypatch.setattr(module.query_projection, "forward", forbidden)

    record = compute_hazard_memory_fusion_diagnostics(module, run)
    assert isinstance(record, HazardMemoryFusionDiagnostics)
    assert record.retrieval_run_lineage_fingerprint == cross_run.lineage_fingerprint()


def test_fusion_compatibility_rejects_wrong_types() -> None:
    run, module, _ = _complete_fusion_run(
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    )

    with pytest.raises(TypeError, match="HazardMemoryFusion"):
        validate_hazard_memory_fusion_diagnostics_compatibility(
            nn.Identity(),  # type: ignore[arg-type]
            run,
        )
    with pytest.raises(TypeError, match="HazardMemoryFusionRun"):
        validate_hazard_memory_fusion_diagnostics_compatibility(
            module,
            object(),  # type: ignore[arg-type]
        )


def test_fusion_compatibility_rejects_training_state_mismatch() -> None:
    run, module, _ = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )

    assert run.execution_metadata.training is True
    module.eval()
    assert module.training is False

    with pytest.raises(ValueError, match="training state"):
        compute_hazard_memory_fusion_diagnostics(module, run)


def test_fusion_compatibility_rejects_architecture_mismatch() -> None:
    run, _, cross_run = _complete_fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )
    incompatible, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )

    with pytest.raises(ValueError, match="architecture"):
        compute_hazard_memory_fusion_diagnostics(
            incompatible,
            run,
        )


# =============================================================================
# Combined diagnostics
# =============================================================================


def test_combined_diagnostics_without_fusion() -> None:
    run, module, _ = _retrieval_run()

    record = compute_hazard_conditioned_memory_diagnostics(
        module,
        run,
    )

    assert isinstance(record, HazardConditionedMemoryDiagnostics)
    assert record.includes_fusion is False
    assert record.fusion is None
    assert record.retrieval.run_lineage_fingerprint == run.lineage_fingerprint()


def test_combined_diagnostics_with_matching_fusion() -> None:
    cross_run, retrieval_module, _ = _retrieval_run()
    fusion_module, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    fusion_run = fusion_module.fuse_with_run(cross_run)

    record = compute_hazard_conditioned_memory_diagnostics(
        retrieval_module,
        cross_run,
        fusion_module=fusion_module,
        fusion_run=fusion_run,
    )

    assert record.includes_fusion is True
    assert record.fusion is not None
    assert record.fusion.retrieval_run_lineage_fingerprint == (
        record.retrieval.run_lineage_fingerprint
    )
    assert record.fusion.retrieval_architecture_fingerprint == (
        record.retrieval.architecture_fingerprint
    )


def test_combined_diagnostics_require_paired_fusion_arguments() -> None:
    cross_run, retrieval_module, _ = _retrieval_run()
    fusion_module, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )
    fusion_run = fusion_module.fuse_with_run(cross_run)

    with pytest.raises(ValueError, match="both be supplied"):
        compute_hazard_conditioned_memory_diagnostics(
            retrieval_module,
            cross_run,
            fusion_module=fusion_module,
        )
    with pytest.raises(ValueError, match="both be supplied"):
        compute_hazard_conditioned_memory_diagnostics(
            retrieval_module,
            cross_run,
            fusion_run=fusion_run,
        )


def test_combined_compatibility_requires_exact_retrieval_run_identity() -> None:
    first_run, retrieval_module, _ = _retrieval_run()
    second_run = retrieval_module.retrieve_with_run(
        first_run.source_urban_memory,
        first_run.source_hazard_query,
    )
    fusion_module, _ = _fusion_module(
        first_run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )
    fusion_run = fusion_module.fuse_with_run(first_run)

    with pytest.raises(ValueError, match="exact supplied retrieval_run"):
        validate_hazard_conditioned_memory_diagnostics_compatibility(
            second_run,
            fusion_run,
        )


def test_combined_record_replace_revalidates_cross_stage_identity() -> None:
    cross_run, retrieval_module, _ = _retrieval_run()
    fusion_module, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    )
    fusion_run = fusion_module.fuse_with_run(cross_run)
    record = compute_hazard_conditioned_memory_diagnostics(
        retrieval_module,
        cross_run,
        fusion_module=fusion_module,
        fusion_run=fusion_run,
    )
    assert record.fusion is not None

    incompatible_fusion = record.fusion.replace(
        retrieval_run_lineage_fingerprint="different-retrieval-run"
    )

    with pytest.raises(ValueError, match="same completed retrieval run"):
        record.replace(
            fusion=incompatible_fusion
        )


# =============================================================================
# Package export surface
# =============================================================================


def test_diagnostics_module_exports_are_unique_public_and_defined() -> None:
    exports = diagnostics_module.__all__

    assert isinstance(exports, tuple)
    assert exports
    assert len(exports) == len(set(exports))

    for name in exports:
        assert isinstance(name, str)
        assert name
        assert not name.startswith("_")
        assert hasattr(diagnostics_module, name)


def test_package_reexports_every_diagnostics_name_by_exact_identity() -> None:
    for name in diagnostics_module.__all__:
        assert name in cross_attention_package.__all__
        assert getattr(cross_attention_package, name) is getattr(
            diagnostics_module,
            name,
        )


def test_package_all_is_unique_public_and_fully_defined() -> None:
    exports = cross_attention_package.__all__

    assert isinstance(exports, tuple)
    assert len(exports) == len(set(exports))
    assert all(name and not name.startswith("_") for name in exports)
    assert all(hasattr(cross_attention_package, name) for name in exports)


def test_package_exposes_public_submodule_namespaces() -> None:
    assert cross_attention_package.schemas.__name__.endswith(".schemas")
    assert cross_attention_package.projections.__name__.endswith(".projections")
    assert cross_attention_package.masking.__name__.endswith(".masking")
    assert cross_attention_package.normalization.__name__.endswith(".normalization")
    assert cross_attention_package.multihead.__name__.endswith(".multihead")
    assert cross_attention_package.cross_attention.__name__.endswith(".cross_attention")
    assert cross_attention_package.output_fusion.__name__.endswith(".output_fusion")
    assert cross_attention_package.diagnostics is diagnostics_module


def test_private_provenance_does_not_leak_through_package_all() -> None:
    assert "_provenance" not in cross_attention_package.__all__
    assert not any(
        name.startswith("_")
        for name in cross_attention_package.__all__
    )


def test_documented_collision_resolution_uses_intended_authorities() -> None:
    assert cross_attention_package.HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY is (
        cross_attention_package.masking.HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY
    )
    assert cross_attention_package.HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY is (
        cross_attention_package.multihead.HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY
    )
    assert cross_attention_package.HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY is (
        cross_attention_package.cross_attention.HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY
    )
    assert cross_attention_package.HAZARD_CROSS_ATTENTION_PARAMETER_POLICY is (
        cross_attention_package.cross_attention.HAZARD_CROSS_ATTENTION_PARAMETER_POLICY
    )
    assert cross_attention_package.HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY is (
        cross_attention_package.cross_attention.HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY
    )


def test_package_diagnostic_compute_functions_work_from_root_surface() -> None:
    cross_run, retrieval_module, _ = _retrieval_run()
    fusion_module, _ = _fusion_module(
        cross_run,
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
    )
    fusion_run = fusion_module.fuse_with_run(cross_run)

    retrieval_record = cross_attention_package.compute_hazard_cross_attention_diagnostics(
        retrieval_module,
        cross_run,
    )
    fusion_record = cross_attention_package.compute_hazard_memory_fusion_diagnostics(
        fusion_module,
        fusion_run,
    )
    combined = cross_attention_package.compute_hazard_conditioned_memory_diagnostics(
        retrieval_module,
        cross_run,
        fusion_module=fusion_module,
        fusion_run=fusion_run,
    )

    assert isinstance(retrieval_record, HazardCrossAttentionDiagnostics)
    assert isinstance(fusion_record, HazardMemoryFusionDiagnostics)
    assert isinstance(combined, HazardConditionedMemoryDiagnostics)
