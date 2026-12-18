"""
Consolidated Phase 10 contract tests for hazard-to-memory cross-attention.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                hazard/
                    cross_attention/
                        test_cross_attention_contracts.py

Modules under test:
    hazard/cross_attention/schemas.py
    hazard/cross_attention/_provenance.py
    hazard/cross_attention/projections.py
    hazard/cross_attention/masking.py
    hazard/cross_attention/normalization.py

The suite freezes the Phase 10 contracts established before the numerical
multihead kernel is introduced:

- immutable retrieval and fusion execution metadata;
- exact source-object retention in rich run schemas;
- explicit graph-to-node and node-preserving hazard-query alignment;
- deterministic Q/K/V/output projection dimensions and parameter counts;
- head-major reshaping and concatenation;
- exact-zero projected padding;
- exact-zero post-projection zero-history rows;
- reuse of the Phase 8 masked temporal softmax;
- exact-zero invalid and all-masked attention mass;
- retrieval and fusion architecture fingerprints;
- explicit parameter snapshots and stale-snapshot rejection;
- retrieval lineage over the exact sequence and hazard query;
- separate fusion lineage over urban memory, hazard query, and retrieval;
- float32, float64, CPU, and optional CUDA behavior;
- controlled implementation-module exports.

The tests intentionally stop before score computation, value aggregation, and
the complete ``HazardCrossAttention`` facade. Those behaviors belong to the
subsequent kernel and end-to-end suites.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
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
    hazard_query_alignment_fingerprint,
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
    MaskedTemporalSoftmax,
    masked_temporal_softmax,
)

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention._provenance as provenance_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.masking as masking_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.normalization as normalization_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.projections as projections_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.schemas as schemas_module

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention._provenance import (
    HAZARD_CROSS_ATTENTION_COMPONENT_KIND,
    HAZARD_CROSS_ATTENTION_COMPONENT_NAME,
    HAZARD_CROSS_ATTENTION_OPERATION_NAME,
    HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION,
    HAZARD_MEMORY_FUSION_COMPONENT_KIND,
    HAZARD_MEMORY_FUSION_COMPONENT_NAME,
    HAZARD_MEMORY_FUSION_OPERATION_NAME,
    build_hazard_cross_attention_architecture_provenance,
    build_hazard_cross_attention_computation_provenance,
    build_hazard_cross_attention_parameter_snapshot_provenance,
    build_hazard_memory_fusion_architecture_provenance,
    build_hazard_memory_fusion_computation_provenance,
    build_hazard_memory_fusion_parameter_snapshot_provenance,
    count_module_parameters,
    expected_hazard_cross_attention_parameter_count,
    expected_hazard_memory_fusion_parameter_count,
    hazard_cross_attention_architecture_fingerprint,
    hazard_cross_attention_architecture_metadata,
    hazard_cross_attention_execution_lineage_metadata,
    hazard_cross_attention_module_parameter_snapshot_fingerprint,
    hazard_memory_fusion_architecture_fingerprint,
    hazard_memory_fusion_architecture_metadata,
    hazard_memory_fusion_execution_lineage_metadata,
    resolved_hazard_cross_attention_dimensions,
    validate_hazard_cross_attention_config_against_execution_metadata,
    validate_hazard_cross_attention_module_source_compatibility,
    validate_hazard_cross_attention_parameter_snapshot_provenance,
    validate_hazard_memory_fusion_config_against_execution_metadata,
    validate_hazard_memory_fusion_dimensions,
    validate_hazard_memory_fusion_module_source_compatibility,
    validate_hazard_memory_fusion_parameter_snapshot_provenance,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.masking import (
    HAZARD_CROSS_ATTENTION_MASKING_SUPPORTED_DTYPES,
    align_hazard_query_to_nodes,
    batch_has_temporal_history,
    batch_is_all_zero_history,
    expand_temporal_validity_mask,
    extract_temporal_validity_mask,
    hazard_query_node_alignment_fingerprint,
    mask_projected_keys_and_values,
    mask_projected_temporal_state,
    maximum_projected_padding_magnitude,
    maximum_zero_history_row_magnitude,
    prepare_hazard_cross_attention_masking_inputs,
    resolve_hazard_query_alignment_scope,
    temporal_history_lengths,
    temporal_history_partition,
    temporal_zero_history_mask,
    validate_aligned_node_hazard_query,
    validate_projected_padding_is_zero,
    validate_temporal_validity_mask,
    validate_zero_history_rows_are_zero,
    zero_zero_history_rows,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.normalization import (
    HAZARD_CROSS_ATTENTION_NORMALIZATION_SUPPORTED_DTYPES,
    HazardCrossAttentionNormalizer,
    build_hazard_cross_attention_normalizer,
    hazard_cross_attention_masked_softmax,
    hazard_cross_attention_weight_row_mass,
    is_hazard_cross_attention_normalizer,
    maximum_hazard_cross_attention_padding_mass,
    maximum_hazard_cross_attention_row_normalization_error,
    normalize_hazard_cross_attention_scores,
    validate_hazard_cross_attention_normalization_inputs,
    validate_hazard_cross_attention_weights,
    validate_hazard_cross_attention_zero_history_policy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.projections import (
    HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER,
    HAZARD_CROSS_ATTENTION_PROJECTION_SUPPORTED_DTYPES,
    HazardCrossAttentionProjections,
    build_hazard_cross_attention_projections,
    concatenate_projected_value_heads,
    is_hazard_cross_attention_projections,
    project_hazard_cross_attention_inputs,
    project_hazard_cross_attention_output,
    reshape_projected_query_heads,
    reshape_projected_temporal_heads,
    validate_projection_source_alignment,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.schemas import (
    CANONICAL_HAZARD_CROSS_ATTENTION_EXECUTION_PATHS,
    CANONICAL_HAZARD_MEMORY_FUSION_EXECUTION_PATHS,
    HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY,
    HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY,
    HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY,
    HazardCrossAttentionExecutionMetadata,
    HazardCrossAttentionExecutionPath,
    HazardCrossAttentionRun,
    HazardMemoryFusionExecutionMetadata,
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


def _cross_metadata(
    memory: UrbanMemory,
    hazard_query: HazardQueryEncoding,
    config: TemporalCrossAttentionConfig,
    *,
    training: bool = False,
) -> HazardCrossAttentionExecutionMetadata:
    (
        history_lengths,
        nonempty_indices,
        zero_indices,
    ) = temporal_history_partition(
        memory.sequence_encoding.timestep_mask
    )

    standard = nonempty_indices.numel() > 0
    execution_path = (
        HazardCrossAttentionExecutionPath.STANDARD
        if standard
        else HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )

    key_dim = (
        memory.sequence_hidden_dim
        if config.key_dim is None
        else config.key_dim
    )
    value_dim = (
        memory.sequence_hidden_dim
        if config.value_dim is None
        else config.value_dim
    )

    return HazardCrossAttentionExecutionMetadata(
        history_lengths=history_lengths,
        nonempty_node_indices=nonempty_indices,
        zero_history_node_indices=zero_indices,
        query_alignment_scope=(
            resolve_hazard_query_alignment_scope(
                hazard_query
            )
        ),
        source_padding_direction=(
            memory
            .sequence_encoding
            .source_history
            .padding_direction
        ),
        retrieval_kind=config.retrieval_kind,
        score_kind=config.score_kind,
        head_reduction=config.head_reduction,
        zero_history_policy=config.zero_history_policy,
        execution_path=execution_path,
        training=training,
        query_projection_executed=standard,
        key_projection_executed=standard,
        value_projection_executed=standard,
        scoring_executed=standard,
        normalization_executed=standard,
        aggregation_executed=standard,
        output_projection_executed=standard,
        storage_sequence_length=memory.sequence_length,
        query_dim=config.query_dim,
        sequence_dim=memory.sequence_hidden_dim,
        key_dim=key_dim,
        value_dim=value_dim,
        num_heads=config.num_heads,
        output_dim=config.output_dim,
    )


def _retrieval_output(
    memory: UrbanMemory,
    hazard_query: HazardQueryEncoding,
    config: TemporalCrossAttentionConfig,
    *,
    projections: HazardCrossAttentionProjections | None = None,
    metadata: HazardCrossAttentionExecutionMetadata | None = None,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None = None,
) -> tuple[
    TemporalQueryRetrievalOutput,
    torch.Tensor,
    HazardCrossAttentionExecutionMetadata,
    HazardCrossAttentionProjections,
]:
    if projections is None:
        projections = (
            build_hazard_cross_attention_projections(
                config,
                sequence_dim=memory.sequence_hidden_dim,
            )
            .to(
                dtype=memory.dtype,
                device=memory.device,
            )
        )

    node_query = align_hazard_query_to_nodes(
        memory,
        hazard_query,
        expected_query_dim=config.query_dim,
    )
    if metadata is None:
        metadata = _cross_metadata(
            memory,
            hazard_query,
            config,
        )

    weights = hazard_cross_attention_masked_softmax(
        torch.zeros(
            memory.node_count,
            config.num_heads,
            memory.sequence_length,
            dtype=memory.dtype,
            device=memory.device,
        ),
        memory.sequence_encoding.timestep_mask,
        expected_num_heads=config.num_heads,
        zero_history_policy=config.zero_history_policy,
    )

    retrieved_context = torch.zeros(
        memory.node_count,
        config.output_dim,
        dtype=memory.dtype,
        device=memory.device,
    )

    computation = build_hazard_cross_attention_computation_provenance(
        source_urban_memory=memory,
        source_hazard_query=hazard_query,
        node_hazard_query=node_query,
        config=config,
        execution_metadata=metadata,
        parameter_snapshot=parameter_snapshot,
    )

    output = TemporalQueryRetrievalOutput(
        retrieved_context=retrieved_context,
        attention_weights=weights,
        source_sequence=memory.sequence_encoding,
        query_alignment_fingerprint=(
            hazard_query_alignment_fingerprint(
                source_urban_memory=memory,
                source_hazard_query=hazard_query,
                node_hazard_query=node_query,
            )
        ),
        query_lineage_fingerprint=(
            hazard_query.lineage_fingerprint
        ),
        retrieval_kind=config.retrieval_kind,
        head_reduction=config.head_reduction,
        zero_history_policy=config.zero_history_policy,
        computation_provenance=computation,
    )

    return output, node_query, metadata, projections


def _cross_run(
    *,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
    config: TemporalCrossAttentionConfig | None = None,
) -> tuple[
    HazardCrossAttentionRun,
    HazardCrossAttentionProjections,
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

    (
        output,
        node_query,
        metadata,
        projections,
    ) = _retrieval_output(
        memory,
        hazard_query,
        config,
    )

    return (
        HazardCrossAttentionRun(
            public_output=output,
            source_urban_memory=memory,
            source_hazard_query=hazard_query,
            node_hazard_query=node_query,
            execution_metadata=metadata,
        ),
        projections,
        config,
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


def _fusion_metadata(
    run: HazardCrossAttentionRun,
    config: HazardMemoryFusionConfig,
    *,
    training: bool = False,
) -> HazardMemoryFusionExecutionMetadata:
    projected_sum = (
        config.policy
        == HazardMemoryFusionPolicy.PROJECTED_SUM
    )
    return HazardMemoryFusionExecutionMetadata(
        execution_path=(
            HazardMemoryFusionExecutionPath.PROJECTED_SUM
            if projected_sum
            else HazardMemoryFusionExecutionPath.RETRIEVED_ONLY
        ),
        fusion_policy=config.policy,
        training=training,
        fusion_executed=projected_sum,
        query_projection_executed=projected_sum,
        residual_addition_executed=projected_sum,
        node_count=run.node_count,
        zero_history_node_count=(
            run
            .execution_metadata
            .zero_history_node_count
        ),
        query_dim=run.query_dim,
        retrieval_dim=run.output_dim,
        output_dim=config.output_dim,
        preserve_components_for_diagnostics=(
            config.preserve_components_for_diagnostics
        ),
    )


def _fusion_module(
    run: HazardCrossAttentionRun,
    config: HazardMemoryFusionConfig,
) -> nn.Module:
    if config.policy == HazardMemoryFusionPolicy.RETRIEVED_ONLY:
        return nn.Identity()

    return nn.Linear(
        run.query_dim,
        config.output_dim,
        bias=config.use_bias,
        dtype=run.dtype,
        device=run.device,
    )


def _fusion_run(
    policy: HazardMemoryFusionPolicy,
) -> tuple[
    HazardMemoryFusionRun,
    nn.Module,
    HazardMemoryFusionConfig,
]:
    cross_run, _, _ = _cross_run()
    config = _fusion_config(policy)
    metadata = _fusion_metadata(
        cross_run,
        config,
    )
    module = _fusion_module(
        cross_run,
        config,
    )

    if policy == HazardMemoryFusionPolicy.RETRIEVED_ONLY:
        fused = cross_run.retrieved_context
        components: dict[str, torch.Tensor] = {}
    else:
        assert isinstance(module, nn.Linear)
        projected_query = module(
            cross_run.node_hazard_query
        )
        fused = (
            cross_run.retrieved_context
            + projected_query
        )
        components = {
            "projected_hazard_query": projected_query,
        }

    computation = build_hazard_memory_fusion_computation_provenance(
        source_cross_attention_run=cross_run,
        config=config,
        execution_metadata=metadata,
    )

    public_output = HazardQueriedMemory(
        source_urban_memory=cross_run.source_urban_memory,
        source_hazard_query=cross_run.source_hazard_query,
        node_hazard_query=cross_run.node_hazard_query,
        retrieval=cross_run.public_output,
        fused_memory=fused,
        fusion_policy=config.policy,
        computation_provenance=computation,
        fusion_components=components,
    )

    return (
        HazardMemoryFusionRun(
            public_output=public_output,
            source_cross_attention_run=cross_run,
            execution_metadata=metadata,
        ),
        module,
        config,
    )


# =============================================================================
# Schema identity, vocabularies, and immutability
# =============================================================================


def test_execution_path_vocabularies_match_enums() -> None:
    assert CANONICAL_HAZARD_CROSS_ATTENTION_EXECUTION_PATHS == tuple(
        member.value
        for member in HazardCrossAttentionExecutionPath
    )
    assert CANONICAL_HAZARD_MEMORY_FUSION_EXECUTION_PATHS == tuple(
        member.value
        for member in HazardMemoryFusionExecutionPath
    )


@pytest.mark.parametrize(
    "value",
    (
        HAZARD_CROSS_ATTENTION_COMPONENT_NAME,
        HAZARD_CROSS_ATTENTION_COMPONENT_KIND,
        HAZARD_CROSS_ATTENTION_OPERATION_NAME,
        HAZARD_MEMORY_FUSION_COMPONENT_NAME,
        HAZARD_MEMORY_FUSION_COMPONENT_KIND,
        HAZARD_MEMORY_FUSION_OPERATION_NAME,
        HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY,
        HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY,
        HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY,
        HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER,
        HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION,
    ),
)
def test_identity_and_policy_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(value, str)
    assert value.strip()


def test_cross_attention_execution_metadata_standard_contract() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    config = _cross_config()

    metadata = _cross_metadata(
        memory,
        query,
        config,
        training=True,
    )

    assert metadata.execution_path == (
        HazardCrossAttentionExecutionPath.STANDARD
    )
    assert metadata.training is True
    assert metadata.node_count == N
    assert metadata.nonempty_node_count == 2
    assert metadata.zero_history_node_count == 1
    assert metadata.key_head_dim == KEY_DIM // A
    assert metadata.value_head_dim == VALUE_DIM // A
    assert metadata.query_alignment_scope == (
        HazardQueryAlignmentScope.GRAPH_BROADCAST
    )
    assert metadata.device == memory.device
    assert not metadata.all_zero_short_circuit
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


def test_cross_attention_execution_metadata_all_zero_contract() -> None:
    memory = _urban_memory(
        all_zero=True,
    )
    query = _graph_hazard_query()
    config = _cross_config()

    metadata = _cross_metadata(
        memory,
        query,
        config,
    )

    assert metadata.execution_path == (
        HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert metadata.nonempty_node_count == 0
    assert metadata.zero_history_node_count == N
    assert metadata.all_zero_short_circuit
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


def test_cross_attention_execution_metadata_rejects_invalid_stage_flags() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    config = _cross_config()
    metadata = _cross_metadata(
        memory,
        query,
        config,
    )

    with pytest.raises(
        ValueError,
        match="every attention stage",
    ):
        metadata.replace(
            scoring_executed=False
        )


def test_all_zero_metadata_requires_zero_policy() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    query = _graph_hazard_query()
    zero_config = _cross_config()
    metadata = _cross_metadata(
        memory,
        query,
        zero_config,
    )

    with pytest.raises(
        ValueError,
        match="zero_history_policy",
    ):
        metadata.replace(
            zero_history_policy=(
                TemporalQueryRetrievalZeroHistoryPolicy.ERROR
            )
        )


def test_execution_metadata_is_frozen_and_fingerprinted() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    config = _cross_config()
    first = _cross_metadata(
        memory,
        query,
        config,
    )
    second = _cross_metadata(
        memory,
        query,
        config,
    )

    assert first.semantic_dict() == second.semantic_dict()
    assert first.value_fingerprint() == second.value_fingerprint()
    assert first.fingerprint() == second.fingerprint()

    changed = second.replace(
        training=True
    )
    assert changed.fingerprint() != first.fingerprint()

    with pytest.raises(FrozenInstanceError):
        first.training = True  # type: ignore[misc]


def test_execution_metadata_to_reconstructs_index_tensors() -> None:
    memory = _urban_memory()
    metadata = _cross_metadata(
        memory,
        _graph_hazard_query(),
        _cross_config(),
    )

    moved = metadata.to("cpu")

    assert moved is not metadata
    assert moved.semantic_dict() == metadata.semantic_dict()
    assert moved.fingerprint() == metadata.fingerprint()
    assert moved.history_lengths is not metadata.history_lengths
    assert torch.equal(
        moved.history_lengths,
        metadata.history_lengths,
    )


def test_fusion_execution_metadata_retrieved_only_contract() -> None:
    run, _, _ = _cross_run()
    config = _fusion_config(
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    )
    metadata = _fusion_metadata(
        run,
        config,
    )

    assert metadata.execution_path == (
        HazardMemoryFusionExecutionPath.RETRIEVED_ONLY
    )
    assert metadata.fusion_executed is False
    assert metadata.query_projection_executed is False
    assert metadata.residual_addition_executed is False
    assert metadata.output_dim == metadata.retrieval_dim


def test_fusion_execution_metadata_projected_sum_contract() -> None:
    run, _, _ = _cross_run()
    config = _fusion_config(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )
    metadata = _fusion_metadata(
        run,
        config,
        training=True,
    )

    assert metadata.execution_path == (
        HazardMemoryFusionExecutionPath.PROJECTED_SUM
    )
    assert metadata.training
    assert metadata.fusion_executed
    assert metadata.query_projection_executed
    assert metadata.residual_addition_executed


def test_fusion_execution_metadata_rejects_inconsistent_flags() -> None:
    run, _, _ = _cross_run()
    config = _fusion_config(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )
    metadata = _fusion_metadata(
        run,
        config,
    )

    with pytest.raises(
        ValueError,
        match="query projection",
    ):
        metadata.replace(
            query_projection_executed=False
        )


# =============================================================================
# Effective dimensions, architecture identity, and parameter counts
# =============================================================================


def test_resolved_cross_attention_dimensions_are_explicit() -> None:
    config = _cross_config()

    dimensions = resolved_hazard_cross_attention_dimensions(
        config,
        sequence_dim=H,
    )

    assert dimensions == {
        "query_dim": Q,
        "sequence_dim": H,
        "key_dim": KEY_DIM,
        "value_dim": VALUE_DIM,
        "num_heads": A,
        "key_head_dim": KEY_DIM // A,
        "value_head_dim": VALUE_DIM // A,
        "output_dim": R,
    }


@pytest.mark.parametrize(
    ("use_bias", "expected"),
    (
        (
            True,
            (
                Q * KEY_DIM
                + KEY_DIM
                + H * KEY_DIM
                + KEY_DIM
                + H * VALUE_DIM
                + VALUE_DIM
                + VALUE_DIM * R
                + R
            ),
        ),
        (
            False,
            (
                Q * KEY_DIM
                + H * KEY_DIM
                + H * VALUE_DIM
                + VALUE_DIM * R
            ),
        ),
    ),
)
def test_cross_attention_expected_parameter_count(
    use_bias: bool,
    expected: int,
) -> None:
    config = _cross_config(
        use_bias=use_bias
    )

    assert expected_hazard_cross_attention_parameter_count(
        config,
        sequence_dim=H,
    ) == expected


@pytest.mark.parametrize(
    ("policy", "use_bias", "expected"),
    (
        (
            HazardMemoryFusionPolicy.RETRIEVED_ONLY,
            True,
            0,
        ),
        (
            HazardMemoryFusionPolicy.PROJECTED_SUM,
            True,
            Q * R + R,
        ),
        (
            HazardMemoryFusionPolicy.PROJECTED_SUM,
            False,
            Q * R,
        ),
    ),
)
def test_fusion_expected_parameter_count(
    policy: HazardMemoryFusionPolicy,
    use_bias: bool,
    expected: int,
) -> None:
    config = _fusion_config(
        policy,
        use_bias=use_bias,
    )

    assert expected_hazard_memory_fusion_parameter_count(
        config,
        retrieval_dim=R,
        query_dim=Q,
    ) == expected


def test_cross_attention_architecture_metadata_is_deterministic() -> None:
    config = _cross_config()

    first = hazard_cross_attention_architecture_metadata(
        config,
        sequence_dim=H,
    )
    second = hazard_cross_attention_architecture_metadata(
        config,
        sequence_dim=H,
    )

    assert first == second
    assert first["query_dim"] == Q
    assert first["sequence_dim"] == H
    assert first["key_head_dim"] == KEY_DIM // A
    assert first["value_head_dim"] == VALUE_DIM // A
    assert first["generic_pooling_consumed"] is False
    assert first["cross_node_mixing"] is False
    assert first["expected_parameter_count"] == (
        expected_hazard_cross_attention_parameter_count(
            config,
            sequence_dim=H,
        )
    )

    assert hazard_cross_attention_architecture_fingerprint(
        config,
        sequence_dim=H,
    ) == hazard_cross_attention_architecture_fingerprint(
        config,
        sequence_dim=H,
    )


def test_cross_attention_architecture_fingerprint_changes_with_bias() -> None:
    biased = _cross_config(
        use_bias=True
    )
    bias_free = _cross_config(
        use_bias=False
    )

    assert hazard_cross_attention_architecture_fingerprint(
        biased,
        sequence_dim=H,
    ) != hazard_cross_attention_architecture_fingerprint(
        bias_free,
        sequence_dim=H,
    )


def test_architecture_extra_metadata_cannot_override_frozen_keys() -> None:
    with pytest.raises(
        ValueError,
        match="cannot override frozen keys",
    ):
        hazard_cross_attention_architecture_fingerprint(
            _cross_config(),
            sequence_dim=H,
            extra_architecture_metadata={
                "query_dim": 999,
            },
        )


def test_cross_attention_architecture_provenance_uses_shared_contract() -> None:
    config = _cross_config()
    provenance = build_hazard_cross_attention_architecture_provenance(
        config,
        sequence_dim=H,
    )

    assert isinstance(
        provenance,
        MemoryArchitectureProvenance,
    )
    assert provenance.component_name == (
        HAZARD_CROSS_ATTENTION_COMPONENT_NAME
    )
    assert provenance.component_kind == (
        HAZARD_CROSS_ATTENTION_COMPONENT_KIND
    )
    assert provenance.architecture_fingerprint == (
        hazard_cross_attention_architecture_fingerprint(
            config,
            sequence_dim=H,
        )
    )


def test_fusion_architecture_metadata_is_bounded() -> None:
    retrieved = _fusion_config(
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    )
    projected = _fusion_config(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )

    retrieved_metadata = hazard_memory_fusion_architecture_metadata(
        retrieved,
        retrieval_dim=R,
        query_dim=Q,
    )
    projected_metadata = hazard_memory_fusion_architecture_metadata(
        projected,
        retrieval_dim=R,
        query_dim=Q,
    )

    assert retrieved_metadata["query_projection"] == "none"
    assert retrieved_metadata["expected_parameter_count"] == 0
    assert projected_metadata["query_projection"] == (
        "linear_query_dim_to_retrieval_dim"
    )
    assert projected_metadata["residual_addition"] is True
    assert projected_metadata["generic_pooled_memory_consumed"] is False
    assert hazard_memory_fusion_architecture_fingerprint(
        retrieved,
        retrieval_dim=R,
        query_dim=Q,
    ) != hazard_memory_fusion_architecture_fingerprint(
        projected,
        retrieval_dim=R,
        query_dim=Q,
    )


def test_fusion_dimension_validation_requires_retrieval_width() -> None:
    config = _fusion_config(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    ).replace(
        output_dim=R + 2
    )

    with pytest.raises(
        ValueError,
        match="output_dim == retrieval_dim",
    ):
        validate_hazard_memory_fusion_dimensions(
            config,
            retrieval_dim=R,
            query_dim=Q,
        )


def test_recognized_but_unsupported_retrieval_options_are_rejected() -> None:
    dot_product = _cross_config(
        score_kind=TemporalAttentionScoreKind.DOT_PRODUCT
    )
    with pytest.raises(
        NotImplementedError,
        match="scaled_dot_product",
    ):
        resolved_hazard_cross_attention_dimensions(
            dot_product,
            sequence_dim=H,
        )

    dropout = _cross_config(
        attention_dropout=0.1
    )
    with pytest.raises(
        NotImplementedError,
        match="attention_dropout=0",
    ):
        resolved_hazard_cross_attention_dimensions(
            dropout,
            sequence_dim=H,
        )


def test_recognized_but_unsupported_fusion_policy_is_rejected() -> None:
    config = HazardMemoryFusionConfig(
        policy=HazardMemoryFusionPolicy.CONCAT_PROJECTION,
        output_dim=R,
        include_retrieved_context=True,
        include_generic_pooled_memory=False,
        include_hazard_query=True,
        include_current_node_state=False,
        projection_hidden_dim=None,
        dropout=0.0,
    )

    with pytest.raises(
        NotImplementedError,
        match="retrieved_only.*projected_sum",
    ):
        hazard_memory_fusion_architecture_metadata(
            config,
            retrieval_dim=R,
            query_dim=Q,
        )


# =============================================================================
# Projection contracts
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
@pytest.mark.parametrize(
    "use_bias",
    (
        True,
        False,
    ),
)
def test_projection_module_shapes_and_parameter_count(
    dtype: torch.dtype,
    use_bias: bool,
) -> None:
    config = _cross_config(
        use_bias=use_bias
    )
    module = build_hazard_cross_attention_projections(
        config,
        sequence_dim=H,
    ).to(dtype=dtype)

    assert isinstance(
        module,
        HazardCrossAttentionProjections,
    )
    assert is_hazard_cross_attention_projections(
        module
    )
    assert module.query_projection.weight.shape == (
        KEY_DIM,
        Q,
    )
    assert module.key_projection.weight.shape == (
        KEY_DIM,
        H,
    )
    assert module.value_projection.weight.shape == (
        VALUE_DIM,
        H,
    )
    assert module.output_projection.weight.shape == (
        R,
        VALUE_DIM,
    )
    assert module.key_head_dim == KEY_DIM // A
    assert module.value_head_dim == VALUE_DIM // A
    assert module.parameter_count == (
        expected_hazard_cross_attention_parameter_count(
            config,
            sequence_dim=H,
        )
    )
    assert module.trainable_parameter_count == module.parameter_count


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_complete_projection_path_shapes(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(11)
    config = _cross_config()
    module = build_hazard_cross_attention_projections(
        config,
        sequence_dim=H,
    ).to(dtype=dtype)

    query = torch.randn(
        N,
        Q,
        dtype=dtype,
    )
    sequence = torch.randn(
        N,
        T,
        H,
        dtype=dtype,
    )

    projected_query, keys, values = (
        project_hazard_cross_attention_inputs(
            module,
            query,
            sequence,
        )
    )

    assert projected_query.shape == (
        N,
        A,
        KEY_DIM // A,
    )
    assert keys.shape == (
        N,
        A,
        T,
        KEY_DIM // A,
    )
    assert values.shape == (
        N,
        A,
        T,
        VALUE_DIM // A,
    )

    per_head = torch.randn(
        N,
        A,
        VALUE_DIM // A,
        dtype=dtype,
    )
    output = project_hazard_cross_attention_output(
        module,
        per_head,
    )
    assert output.shape == (
        N,
        R,
    )
    assert output.dtype == dtype


def test_query_head_reshape_is_head_major() -> None:
    flat = torch.tensor(
        [
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
            ]
        ],
        dtype=torch.float64,
    )

    reshaped = reshape_projected_query_heads(
        flat,
        num_heads=2,
        key_head_dim=4,
    )

    assert reshaped.tolist() == [
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
        ]
    ]


def test_temporal_head_reshape_is_head_major() -> None:
    flat = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
            ]
        ],
        dtype=torch.float64,
    )

    reshaped = reshape_projected_temporal_heads(
        flat,
        num_heads=2,
        head_dim=2,
    )

    assert reshaped.shape == (
        1,
        2,
        2,
        2,
    )
    assert reshaped[0, 0].tolist() == [
        [1.0, 2.0],
        [5.0, 6.0],
    ]
    assert reshaped[0, 1].tolist() == [
        [3.0, 4.0],
        [7.0, 8.0],
    ]


def test_head_concatenation_is_exact_head_major_order() -> None:
    per_head = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ]
        ],
        dtype=torch.float64,
    )

    concatenated = concatenate_projected_value_heads(
        per_head,
        num_heads=2,
        value_head_dim=3,
    )

    assert HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER == "head_major"
    assert concatenated.tolist() == [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ]


def test_project_output_uses_head_major_concatenation_before_wo() -> None:
    config = _cross_config(
        output_dim=VALUE_DIM
    )
    module = build_hazard_cross_attention_projections(
        config,
        sequence_dim=H,
    ).to(dtype=torch.float64)

    with torch.no_grad():
        module.output_projection.weight.copy_(
            torch.eye(
                VALUE_DIM,
                dtype=torch.float64,
            )
        )
        assert module.output_projection.bias is not None
        module.output_projection.bias.zero_()

    per_head = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ]
        ],
        dtype=torch.float64,
    )

    output = module.project_output(
        per_head
    )

    assert output.tolist() == [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ]


def test_projection_source_alignment_rejects_node_count_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="share dimension N",
    ):
        validate_projection_source_alignment(
            torch.zeros(
                N + 1,
                Q,
                dtype=torch.float64,
            ),
            torch.zeros(
                N,
                T,
                H,
                dtype=torch.float64,
            ),
            query_dim=Q,
            sequence_dim=H,
        )


def test_projection_source_alignment_rejects_dtype_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        validate_projection_source_alignment(
            torch.zeros(
                N,
                Q,
                dtype=torch.float32,
            ),
            torch.zeros(
                N,
                T,
                H,
                dtype=torch.float64,
            ),
            query_dim=Q,
            sequence_dim=H,
        )


def test_projection_rejects_nonfinite_input() -> None:
    module = build_hazard_cross_attention_projections(
        _cross_config(),
        sequence_dim=H,
    ).to(dtype=torch.float64)

    query = torch.zeros(
        N,
        Q,
        dtype=torch.float64,
    )
    query[0, 0] = float("nan")

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        module(
            query,
            torch.zeros(
                N,
                T,
                H,
                dtype=torch.float64,
            ),
        )


def test_projection_gradients_reach_inputs_and_all_four_layers() -> None:
    torch.manual_seed(17)
    module = build_hazard_cross_attention_projections(
        _cross_config(),
        sequence_dim=H,
    ).to(dtype=torch.float64)

    query = torch.randn(
        N,
        Q,
        dtype=torch.float64,
        requires_grad=True,
    )
    sequence = torch.randn(
        N,
        T,
        H,
        dtype=torch.float64,
        requires_grad=True,
    )

    projected_query, keys, values = module(
        query,
        sequence,
    )
    per_head = values.mean(dim=2)
    output = module.project_output(
        per_head
    )

    loss = (
        projected_query.square().sum()
        + keys.square().sum()
        + output.square().sum()
    )
    loss.backward()

    assert query.grad is not None
    assert sequence.grad is not None
    assert bool(torch.isfinite(query.grad).all().item())
    assert bool(torch.isfinite(sequence.grad).all().item())

    for parameter in module.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all().item())


# =============================================================================
# Query alignment and masking
# =============================================================================


def test_graph_scoped_query_is_explicitly_gathered_to_nodes() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()

    aligned = align_hazard_query_to_nodes(
        memory,
        query,
        expected_query_dim=Q,
    )

    assert resolve_hazard_query_alignment_scope(
        query
    ) == HazardQueryAlignmentScope.GRAPH_BROADCAST
    assert aligned.shape == (
        N,
        Q,
    )
    assert torch.equal(
        aligned,
        query.query[
            memory.node_batch_index
        ],
    )
    assert aligned is not query.query


def test_node_scoped_query_preserves_exact_tensor_identity() -> None:
    memory = _urban_memory()
    query = _node_hazard_query(
        memory
    )

    aligned = align_hazard_query_to_nodes(
        memory,
        query,
        expected_query_dim=Q,
    )

    assert resolve_hazard_query_alignment_scope(
        query
    ) == HazardQueryAlignmentScope.NODE
    assert aligned is query.query


def test_node_scoped_query_rejects_reordered_membership() -> None:
    memory = _urban_memory()
    wrong_membership = torch.tensor(
        [0, 1, 1],
        dtype=torch.long,
        device=memory.device,
    )
    query = _node_hazard_query(
        memory,
        node_batch_index=wrong_membership,
    )

    with pytest.raises(
        ValueError,
        match="node_batch_index",
    ):
        align_hazard_query_to_nodes(
            memory,
            query,
            expected_query_dim=Q,
        )


def test_alignment_fingerprint_reuses_shared_schema_authority() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    aligned = align_hazard_query_to_nodes(
        memory,
        query,
    )

    assert hazard_query_node_alignment_fingerprint(
        memory,
        query,
        aligned,
    ) == hazard_query_alignment_fingerprint(
        source_urban_memory=memory,
        source_hazard_query=query,
        node_hazard_query=aligned,
    )

    assert validate_aligned_node_hazard_query(
        memory,
        query,
        aligned,
    ) == HazardQueryAlignmentScope.GRAPH_BROADCAST


def test_prepare_masking_inputs_returns_exact_source_mask_and_partition() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()

    (
        node_query,
        mask,
        lengths,
        nonempty,
        zero,
    ) = prepare_hazard_cross_attention_masking_inputs(
        memory,
        query,
        expected_query_dim=Q,
    )

    assert mask is memory.sequence_encoding.timestep_mask
    assert torch.equal(
        node_query,
        query.query[
            memory.node_batch_index
        ],
    )
    assert lengths.tolist() == [3, 0, 4]
    assert nonempty.tolist() == [0, 2]
    assert zero.tolist() == [1]


def test_history_partition_and_batch_predicates() -> None:
    mixed = _mask()
    all_zero = _mask(
        all_zero=True
    )

    assert temporal_history_lengths(
        mixed
    ).tolist() == [3, 0, 4]
    lengths, nonempty, zero = temporal_history_partition(
        mixed
    )
    assert lengths.tolist() == [3, 0, 4]
    assert nonempty.tolist() == [0, 2]
    assert zero.tolist() == [1]
    assert temporal_zero_history_mask(
        mixed
    ).tolist() == [False, True, False]
    assert batch_has_temporal_history(
        mixed
    )
    assert not batch_is_all_zero_history(
        mixed
    )
    assert not batch_has_temporal_history(
        all_zero
    )
    assert batch_is_all_zero_history(
        all_zero
    )


def test_extract_mask_validates_urban_memory_alignment() -> None:
    memory = _urban_memory()

    mask = extract_temporal_validity_mask(
        memory
    )

    assert mask is memory.sequence_encoding.timestep_mask
    validate_temporal_validity_mask(
        mask,
        node_count=N,
        sequence_length=T,
        expected_device=memory.device,
    )


def test_expand_temporal_mask_shapes() -> None:
    mask = _mask()

    head_mask = expand_temporal_validity_mask(
        mask,
        num_heads=A,
    )
    feature_mask = expand_temporal_validity_mask(
        mask,
        num_heads=A,
        include_feature_axis=True,
    )

    assert head_mask.shape == (
        N,
        A,
        T,
    )
    assert feature_mask.shape == (
        N,
        A,
        T,
        1,
    )
    assert torch.equal(
        head_mask[:, 0],
        mask,
    )


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_projected_key_value_masking_is_exact_and_nonmutating(
    dtype: torch.dtype,
) -> None:
    mask = _mask()
    keys = torch.randn(
        N,
        A,
        T,
        KEY_DIM // A,
        dtype=dtype,
    )
    values = torch.randn(
        N,
        A,
        T,
        VALUE_DIM // A,
        dtype=dtype,
    )
    original_keys = keys.clone()
    original_values = values.clone()

    masked_keys, masked_values = mask_projected_keys_and_values(
        keys,
        values,
        mask,
    )

    expanded_key_mask = expand_temporal_validity_mask(
        mask,
        num_heads=A,
        include_feature_axis=True,
    ).expand_as(masked_keys)
    expanded_value_mask = expand_temporal_validity_mask(
        mask,
        num_heads=A,
        include_feature_axis=True,
    ).expand_as(masked_values)

    assert torch.equal(
        masked_keys[~expanded_key_mask],
        torch.zeros_like(
            masked_keys[~expanded_key_mask]
        ),
    )
    assert torch.equal(
        masked_values[~expanded_value_mask],
        torch.zeros_like(
            masked_values[~expanded_value_mask]
        ),
    )
    assert torch.equal(keys, original_keys)
    assert torch.equal(values, original_values)
    assert maximum_projected_padding_magnitude(
        masked_keys,
        mask,
    ) == 0.0
    validate_projected_padding_is_zero(
        masked_values,
        mask,
    )


def test_projected_padding_mask_blocks_invalid_gradients() -> None:
    mask = _mask()
    projected = torch.randn(
        N,
        A,
        T,
        3,
        dtype=torch.float64,
        requires_grad=True,
    )

    masked = mask_projected_temporal_state(
        projected,
        mask,
    )
    masked.sum().backward()

    assert projected.grad is not None
    expanded = expand_temporal_validity_mask(
        mask,
        num_heads=A,
        include_feature_axis=True,
    ).expand_as(projected)

    assert torch.equal(
        projected.grad[~expanded],
        torch.zeros_like(
            projected.grad[~expanded]
        ),
    )
    assert bool(
        torch.all(
            projected.grad[expanded] == 1
        ).item()
    )


def test_zero_history_output_restoration_is_exact() -> None:
    mask = _mask()
    output = torch.tensor(
        [
            [1.0, 2.0],
            [9.0, 9.0],
            [3.0, 4.0],
        ],
        dtype=torch.float64,
    )

    zeroed = zero_zero_history_rows(
        output,
        mask,
        tensor_name="retrieved_context",
    )

    assert zeroed.tolist() == [
        [1.0, 2.0],
        [0.0, 0.0],
        [3.0, 4.0],
    ]
    assert maximum_zero_history_row_magnitude(
        zeroed,
        mask,
    ) == 0.0
    validate_zero_history_rows_are_zero(
        zeroed,
        mask,
    )


def test_zero_history_output_restoration_blocks_empty_row_gradient() -> None:
    mask = _mask()
    output = torch.randn(
        N,
        R,
        dtype=torch.float64,
        requires_grad=True,
    )

    zeroed = zero_zero_history_rows(
        output,
        mask,
    )
    zeroed.sum().backward()

    assert output.grad is not None
    assert torch.equal(
        output.grad[1],
        torch.zeros_like(
            output.grad[1]
        ),
    )
    assert bool(
        torch.all(
            output.grad[[0, 2]] == 1
        ).item()
    )


# =============================================================================
# Masked normalization reuse and numerical contract
# =============================================================================


def test_supported_dtype_vocabularies_are_consistent() -> None:
    assert HAZARD_CROSS_ATTENTION_PROJECTION_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )
    assert HAZARD_CROSS_ATTENTION_MASKING_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )
    assert HAZARD_CROSS_ATTENTION_NORMALIZATION_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_cross_attention_normalization_matches_phase8_exactly(
    dtype: torch.dtype,
) -> None:
    scores = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [4.0, 3.0, 2.0, 1.0],
            ],
            [
                [9.0, 8.0, 7.0, 6.0],
                [1.0, 2.0, 3.0, 4.0],
            ],
            [
                [0.0, 1.0, 2.0, 3.0],
                [3.0, 2.0, 1.0, 0.0],
            ],
        ],
        dtype=dtype,
    )
    mask = _mask()

    phase10 = hazard_cross_attention_masked_softmax(
        scores,
        mask,
        expected_num_heads=A,
        zero_history_policy=(
            TemporalQueryRetrievalZeroHistoryPolicy.ZERO
        ),
    )
    phase8 = masked_temporal_softmax(
        scores,
        mask,
    )

    assert torch.equal(
        phase10,
        phase8,
    )


def test_functional_normalization_delegates_once_to_phase8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original = normalization_module.masked_temporal_softmax

    def wrapped(
        scores: torch.Tensor,
        timestep_mask: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original(
            scores,
            timestep_mask,
            **kwargs,
        )

    monkeypatch.setattr(
        normalization_module,
        "masked_temporal_softmax",
        wrapped,
    )

    hazard_cross_attention_masked_softmax(
        torch.zeros(
            N,
            A,
            T,
            dtype=torch.float64,
        ),
        _mask(),
        expected_num_heads=A,
    )

    assert calls == 1


def test_normalized_weights_have_exact_padding_and_zero_history_mass() -> None:
    mask = _mask()
    weights = hazard_cross_attention_masked_softmax(
        torch.randn(
            N,
            A,
            T,
            dtype=torch.float64,
        ),
        mask,
        expected_num_heads=A,
    )

    expanded = mask.unsqueeze(1).expand_as(
        weights
    )
    assert torch.equal(
        weights[~expanded],
        torch.zeros_like(
            weights[~expanded]
        ),
    )

    row_mass = hazard_cross_attention_weight_row_mass(
        weights
    )
    assert torch.allclose(
        row_mass[[0, 2]],
        torch.ones_like(
            row_mass[[0, 2]]
        ),
    )
    assert torch.equal(
        row_mass[1],
        torch.zeros_like(
            row_mass[1]
        ),
    )
    assert maximum_hazard_cross_attention_padding_mass(
        weights,
        mask,
    ) == 0.0
    assert maximum_hazard_cross_attention_row_normalization_error(
        weights,
        mask,
    ) <= 1e-6
    validate_hazard_cross_attention_weights(
        weights,
        mask,
        expected_num_heads=A,
    )


def test_normalization_error_policy_rejects_zero_history() -> None:
    with pytest.raises(
        ValueError,
        match="zero_history_policy='error'",
    ):
        hazard_cross_attention_masked_softmax(
            torch.zeros(
                N,
                A,
                T,
                dtype=torch.float64,
            ),
            _mask(),
            expected_num_heads=A,
            zero_history_policy=(
                TemporalQueryRetrievalZeroHistoryPolicy.ERROR
            ),
        )


def test_normalization_error_policy_accepts_nonempty_batch() -> None:
    mask = _mask(
        include_zero_history=False
    )

    policy = validate_hazard_cross_attention_zero_history_policy(
        mask,
        TemporalQueryRetrievalZeroHistoryPolicy.ERROR,
    )

    assert policy == (
        TemporalQueryRetrievalZeroHistoryPolicy.ERROR
    )


def test_normalization_rejects_nonfinite_padded_logits() -> None:
    scores = torch.zeros(
        N,
        A,
        T,
        dtype=torch.float64,
    )
    scores[0, 0, 3] = float("nan")

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        hazard_cross_attention_masked_softmax(
            scores,
            _mask(),
            expected_num_heads=A,
        )


def test_normalization_rejects_wrong_head_count() -> None:
    with pytest.raises(
        ValueError,
        match="head count",
    ):
        validate_hazard_cross_attention_normalization_inputs(
            torch.zeros(
                N,
                A + 1,
                T,
                dtype=torch.float64,
            ),
            _mask(),
            expected_num_heads=A,
        )


def test_normalization_gradients_exist_only_at_valid_nonempty_positions() -> None:
    mask = _mask()
    scores = torch.randn(
        N,
        A,
        T,
        dtype=torch.float64,
        requires_grad=True,
    )

    weights = hazard_cross_attention_masked_softmax(
        scores,
        mask,
        expected_num_heads=A,
    )
    coefficient = torch.arange(
        1,
        T + 1,
        dtype=torch.float64,
    ).reshape(1, 1, T)
    loss = (
        weights
        * coefficient
    ).sum()
    loss.backward()

    assert scores.grad is not None
    expanded = mask.unsqueeze(1).expand_as(
        scores
    )
    assert torch.equal(
        scores.grad[~expanded],
        torch.zeros_like(
            scores.grad[~expanded]
        ),
    )
    assert torch.equal(
        scores.grad[1],
        torch.zeros_like(
            scores.grad[1]
        ),
    )
    assert bool(
        torch.isfinite(
            scores.grad[expanded]
        ).all().item()
    )


def test_configured_normalizer_is_parameter_free_and_matches_function() -> None:
    config = _cross_config()
    module = build_hazard_cross_attention_normalizer(
        config
    )
    scores = torch.randn(
        N,
        A,
        T,
        dtype=torch.float64,
    )
    mask = _mask()

    assert isinstance(
        module,
        HazardCrossAttentionNormalizer,
    )
    assert isinstance(
        module.normalizer,
        MaskedTemporalSoftmax,
    )
    assert is_hazard_cross_attention_normalizer(
        module
    )
    assert count_module_parameters(
        module
    ) == (0, 0)

    expected = hazard_cross_attention_masked_softmax(
        scores,
        mask,
        expected_num_heads=A,
        zero_history_policy=config.zero_history_policy,
    )
    observed = normalize_hazard_cross_attention_scores(
        module,
        scores,
        mask,
    )

    assert torch.equal(
        observed,
        expected,
    )


# =============================================================================
# Parameter snapshots and module/source compatibility
# =============================================================================


def test_projection_module_matches_source_contracts() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    config = _cross_config()
    node_query = align_hazard_query_to_nodes(
        memory,
        query,
    )
    module = (
        build_hazard_cross_attention_projections(
            config,
            sequence_dim=H,
        )
        .to(
            dtype=memory.dtype,
            device=memory.device,
        )
    )

    validate_hazard_cross_attention_module_source_compatibility(
        module,
        source_urban_memory=memory,
        source_hazard_query=query,
        node_hazard_query=node_query,
        config=config,
    )


def test_module_source_compatibility_rejects_dtype_mismatch() -> None:
    memory = _urban_memory(
        dtype=torch.float64
    )
    query = _graph_hazard_query(
        dtype=torch.float64
    )
    config = _cross_config()
    node_query = align_hazard_query_to_nodes(
        memory,
        query,
    )
    module = build_hazard_cross_attention_projections(
        config,
        sequence_dim=H,
    ).to(dtype=torch.float32)

    with pytest.raises(
        ValueError,
        match="one dtype",
    ):
        validate_hazard_cross_attention_module_source_compatibility(
            module,
            source_urban_memory=memory,
            source_hazard_query=query,
            node_hazard_query=node_query,
            config=config,
        )


def test_cross_attention_parameter_snapshot_round_trip() -> None:
    module = build_hazard_cross_attention_projections(
        _cross_config(),
        sequence_dim=H,
    ).to(dtype=torch.float64)

    snapshot = build_hazard_cross_attention_parameter_snapshot_provenance(
        module,
        checkpoint_id="phase10-contract-checkpoint",
        checkpoint_fingerprint="phase10-contract-checkpoint-fingerprint",
        training_step=17,
    )

    assert isinstance(
        snapshot,
        MemoryParameterSnapshotProvenance,
    )
    assert snapshot.parameter_count == module.parameter_count
    assert snapshot.trainable_parameter_count == (
        module.trainable_parameter_count
    )
    assert snapshot.parameter_snapshot_fingerprint == (
        hazard_cross_attention_module_parameter_snapshot_fingerprint(
            module
        )
    )

    validate_hazard_cross_attention_parameter_snapshot_provenance(
        module,
        snapshot,
    )


def test_cross_attention_parameter_snapshot_detects_mutation() -> None:
    module = build_hazard_cross_attention_projections(
        _cross_config(),
        sequence_dim=H,
    ).to(dtype=torch.float64)
    snapshot = build_hazard_cross_attention_parameter_snapshot_provenance(
        module
    )

    with torch.no_grad():
        module.query_projection.weight[0, 0] += 1.0

    with pytest.raises(
        ValueError,
        match="stale",
    ):
        validate_hazard_cross_attention_parameter_snapshot_provenance(
            module,
            snapshot,
        )


@pytest.mark.parametrize(
    "policy",
    (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    ),
)
def test_fusion_module_matches_source_and_snapshot_contracts(
    policy: HazardMemoryFusionPolicy,
) -> None:
    run, _, _ = _cross_run()
    config = _fusion_config(
        policy
    )
    module = _fusion_module(
        run,
        config,
    )

    validate_hazard_memory_fusion_module_source_compatibility(
        module,
        source_cross_attention_run=run,
        config=config,
    )

    snapshot = build_hazard_memory_fusion_parameter_snapshot_provenance(
        module
    )
    validate_hazard_memory_fusion_parameter_snapshot_provenance(
        module,
        snapshot,
    )

    assert snapshot.parameter_count == (
        expected_hazard_memory_fusion_parameter_count(
            config,
            retrieval_dim=R,
            query_dim=Q,
        )
    )


def test_projected_sum_snapshot_detects_mutation() -> None:
    run, _, _ = _cross_run()
    config = _fusion_config(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )
    module = _fusion_module(
        run,
        config,
    )
    assert isinstance(module, nn.Linear)

    snapshot = build_hazard_memory_fusion_parameter_snapshot_provenance(
        module
    )

    with torch.no_grad():
        module.weight[0, 0] += 1.0

    with pytest.raises(
        ValueError,
        match="stale",
    ):
        validate_hazard_memory_fusion_parameter_snapshot_provenance(
            module,
            snapshot,
        )


# =============================================================================
# Retrieval provenance, lineage, and run identity
# =============================================================================


def test_cross_attention_config_matches_execution_metadata() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query()
    config = _cross_config()
    metadata = _cross_metadata(
        memory,
        query,
        config,
    )

    validate_hazard_cross_attention_config_against_execution_metadata(
        config,
        metadata,
        sequence_dim=H,
    )

    with pytest.raises(
        ValueError,
        match="output_dim",
    ):
        validate_hazard_cross_attention_config_against_execution_metadata(
            config,
            metadata.replace(
                output_dim=R + 2
            ),
            sequence_dim=H,
        )


def test_cross_attention_execution_lineage_records_alignment_not_pooling_use() -> None:
    memory = _urban_memory(
        with_generic_pooling=True
    )
    query = _graph_hazard_query()
    config = _cross_config()
    metadata = _cross_metadata(
        memory,
        query,
        config,
    )
    node_query = align_hazard_query_to_nodes(
        memory,
        query,
    )

    lineage = hazard_cross_attention_execution_lineage_metadata(
        config,
        metadata,
        source_urban_memory=memory,
        source_hazard_query=query,
        node_hazard_query=node_query,
    )

    assert lineage["generic_pooling_present"] is True
    assert lineage["generic_pooling_consumed"] is False
    assert lineage["query_alignment_fingerprint"] == (
        hazard_query_alignment_fingerprint(
            source_urban_memory=memory,
            source_hazard_query=query,
            node_hazard_query=node_query,
        )
    )
    assert lineage["source_sequence_lineage_fingerprint"] == (
        memory.sequence_encoding.lineage_fingerprint()
    )


def test_retrieval_computation_lineage_uses_sequence_and_query_sources_only() -> None:
    memory = _urban_memory(
        with_generic_pooling=True
    )
    query = _graph_hazard_query()
    config = _cross_config()
    metadata = _cross_metadata(
        memory,
        query,
        config,
    )
    node_query = align_hazard_query_to_nodes(
        memory,
        query,
    )

    computation = build_hazard_cross_attention_computation_provenance(
        source_urban_memory=memory,
        source_hazard_query=query,
        node_hazard_query=node_query,
        config=config,
        execution_metadata=metadata,
    )

    assert computation.lineage.source_lineage_fingerprints == (
        memory.sequence_encoding.lineage_fingerprint(),
        query.lineage_fingerprint,
    )
    assert memory.lineage_fingerprint() not in (
        computation
        .lineage
        .source_lineage_fingerprints
    )
    assert (
        memory.temporal_pooling is not None
    )
    assert (
        memory
        .temporal_pooling
        .lineage_fingerprint()
        not in computation.lineage.source_lineage_fingerprints
    )


def test_cross_attention_run_preserves_exact_source_objects() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query(
        dtype=memory.dtype,
        device=memory.device,
    )
    run, _, _ = _cross_run(
        memory=memory,
        hazard_query=query,
    )

    assert run.public_output.source_sequence is (
        memory.sequence_encoding
    )
    assert run.source_urban_memory is memory
    assert run.source_hazard_query is query
    assert run.node_hazard_query.shape == (
        N,
        Q,
    )
    assert run.retrieved_context is (
        run.public_output.retrieved_context
    )
    assert run.attention_weights is (
        run.public_output.attention_weights
    )
    assert run.architecture_fingerprint == (
        run
        .public_output
        .computation_provenance
        .architecture_fingerprint
    )
    assert run.lineage_fingerprint() == run.fingerprint()


def test_cross_attention_run_rejects_wrong_node_query() -> None:
    run, _, _ = _cross_run()
    changed = run.node_hazard_query.clone()
    changed[0, 0] += 1.0

    with pytest.raises(
        ValueError,
        match="explicitly aligned",
    ):
        run.replace(
            node_hazard_query=changed
        )


def test_cross_attention_run_accepts_node_scoped_query_identity() -> None:
    memory = _urban_memory()
    query = _node_hazard_query(
        memory
    )
    run, _, _ = _cross_run(
        memory=memory,
        hazard_query=query,
    )

    assert run.query_alignment_scope == (
        HazardQueryAlignmentScope.NODE
    )
    assert run.node_hazard_query is query.query


def test_cross_attention_run_to_reconstructs_consistent_sources() -> None:
    run, _, _ = _cross_run()

    moved = run.to("cpu")

    assert moved is not run
    assert moved.source_urban_memory is not (
        run.source_urban_memory
    )
    assert moved.source_hazard_query is not (
        run.source_hazard_query
    )
    assert moved.public_output.source_sequence is (
        moved.source_urban_memory.sequence_encoding
    )
    assert moved.public_output.query_lineage_fingerprint == (
        moved.source_hazard_query.lineage_fingerprint
    )


# =============================================================================
# Fusion provenance and run identity
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    ),
)
def test_fusion_config_matches_execution_metadata(
    policy: HazardMemoryFusionPolicy,
) -> None:
    run, _, _ = _cross_run()
    config = _fusion_config(
        policy
    )
    metadata = _fusion_metadata(
        run,
        config,
    )

    validate_hazard_memory_fusion_config_against_execution_metadata(
        config,
        metadata,
        retrieval_dim=run.output_dim,
        query_dim=run.query_dim,
    )


@pytest.mark.parametrize(
    "policy",
    (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    ),
)
def test_fusion_computation_lineage_preserves_three_sources(
    policy: HazardMemoryFusionPolicy,
) -> None:
    run, _, config = _fusion_run(
        policy
    )
    cross_run = run.source_cross_attention_run
    metadata = run.execution_metadata

    lineage_metadata = hazard_memory_fusion_execution_lineage_metadata(
        config,
        metadata,
        source_cross_attention_run=cross_run,
    )
    assert lineage_metadata["cross_attention_rerun"] is False
    assert lineage_metadata["generic_pooling_consumed"] is False
    assert lineage_metadata["hazard_query_consumed"] == (
        policy
        == HazardMemoryFusionPolicy.PROJECTED_SUM
    )

    sources = (
        run
        .public_output
        .computation_provenance
        .lineage
        .source_lineage_fingerprints
    )
    assert sources == (
        cross_run.source_urban_memory.lineage_fingerprint(),
        cross_run.source_hazard_query.lineage_fingerprint,
        cross_run.public_output.lineage_fingerprint(),
    )


def test_retrieved_only_fusion_run_preserves_exact_retrieval_tensor() -> None:
    run, _, _ = _fusion_run(
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    )

    assert run.public_output.source_urban_memory is (
        run
        .source_cross_attention_run
        .source_urban_memory
    )
    assert run.public_output.source_hazard_query is (
        run
        .source_cross_attention_run
        .source_hazard_query
    )
    assert run.public_output.node_hazard_query is (
        run
        .source_cross_attention_run
        .node_hazard_query
    )
    assert run.public_output.retrieval is (
        run
        .source_cross_attention_run
        .public_output
    )
    assert run.fused_memory is run.retrieved_context


def test_projected_sum_fusion_run_preserves_components() -> None:
    run, _, _ = _fusion_run(
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )

    assert run.output_dim == R
    assert run.public_output.fusion_policy == (
        HazardMemoryFusionPolicy.PROJECTED_SUM
    )
    assert isinstance(
        run.public_output.fusion_components,
        MappingProxyType,
    )
    assert "projected_hazard_query" in (
        run.public_output.fusion_components
    )
    assert torch.equal(
        run.fused_memory,
        (
            run.retrieved_context
            + run
            .public_output
            .fusion_components[
                "projected_hazard_query"
            ]
        ),
    )


def test_fusion_run_rejects_different_cross_attention_source() -> None:
    first, _, _ = _fusion_run(
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    )
    other_cross_run, _, _ = _cross_run()

    with pytest.raises(
        ValueError,
        match="exact UrbanMemory",
    ):
        first.replace(
            source_cross_attention_run=other_cross_run
        )


# =============================================================================
# Export and private-boundary contracts
# =============================================================================


@pytest.mark.parametrize(
    "module",
    (
        schemas_module,
        projections_module,
        masking_module,
        normalization_module,
    ),
)
def test_public_module_exports_are_valid_and_duplicate_free(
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


def test_private_provenance_module_declares_no_public_exports() -> None:
    assert provenance_module.__all__ == ()


def test_public_modules_do_not_export_private_helpers() -> None:
    for module in (
        projections_module,
        masking_module,
        normalization_module,
    ):
        assert all(
            not name.startswith("_")
            for name in module.__all__
        )


# =============================================================================
# Optional CUDA integration for the completed contract primitives
# =============================================================================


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
def test_projection_masking_and_normalization_on_cuda(
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda")
    config = _cross_config()
    module = build_hazard_cross_attention_projections(
        config,
        sequence_dim=H,
    ).to(
        device=device,
        dtype=dtype,
    )
    normalizer = build_hazard_cross_attention_normalizer(
        config
    ).to(device=device)

    query = torch.randn(
        N,
        Q,
        dtype=dtype,
        device=device,
    )
    sequence = torch.randn(
        N,
        T,
        H,
        dtype=dtype,
        device=device,
    )
    mask = _mask(
        device=device
    )

    projected_query, keys, values = module(
        query,
        sequence,
    )
    masked_keys, masked_values = mask_projected_keys_and_values(
        keys,
        values,
        mask,
    )
    scores = torch.einsum(
        "nad,natd->nat",
        projected_query,
        masked_keys,
    )
    weights = normalizer(
        scores,
        mask,
    )

    assert projected_query.device == query.device
    assert masked_values.device == sequence.device
    assert weights.device == mask.device
    assert weights.dtype == dtype
    assert maximum_hazard_cross_attention_padding_mass(
        weights,
        mask,
    ) == 0.0
