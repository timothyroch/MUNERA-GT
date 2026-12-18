"""
Combined Phase 11 schema and query-alignment contract tests.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    hazard_queried_memory/
                        test_hazard_queried_contracts.py

Modules under test:
    memory/hazard_queried_memory/schemas.py
    memory/hazard_queried_memory/query_alignment.py

The suite deliberately combines the two tightly coupled contract boundaries:

1. immutable Phase 11 orchestration schemas;
2. validation-only reuse of the completed Phase 10 query alignment.

It creates genuine Phase 8/9 memory contracts and genuine completed Phase 10
retrieval/fusion runs. Phase 11 fixtures therefore retain the same exact source
objects that production orchestration will consume.

The tests freeze:

- the bounded Phase 11 policy vocabulary;
- rejection of the unfrozen learned sigmoid blend;
- exact ``queried_only`` identity;
- dimension-exact ``residual_add``;
- base-then-queried ``concatenate_project`` ordering;
- generic pooled-memory availability versus consumption;
- immutable named fusion components;
- source, axis, architecture, snapshot, and execution lineage;
- exact Phase 10 run retention;
- graph-scoped and node-scoped query validation;
- reuse of the authoritative Phase 10 alignment fingerprint;
- rejection of copied, reordered, or incompatible sources;
- absence of a second graph-to-node gather;
- absence of retrieval or fusion re-execution;
- validated reconstruction through ``replace`` and ``to``;
- local module export integrity.

These tests establish software contracts only. They do not interpret attention
weights or memory components as causal effects, calibrated uncertainty, or
faithful explanations.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import inspect
from types import MappingProxyType, ModuleType
from typing import Any

import pytest
import torch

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

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.cross_attention import (
    HazardCrossAttention,
    build_hazard_cross_attention,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.output_fusion import (
    HazardMemoryFusion,
    build_hazard_memory_fusion,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.schemas import (
    HazardCrossAttentionExecutionPath,
    HazardMemoryFusionRun,
)

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.masking as phase10_masking_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.query_alignment as query_alignment_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.schemas as phase11_schemas_module

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.query_alignment import (
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_DELEGATION_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_EXECUTION_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_FINGERPRINT_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_GRAPH_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IDENTITY_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IMPLEMENTATION_VERSION,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NODE_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NO_RERUN_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCIENTIFIC_INTERPRETATION,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SOURCE_POLICY,
    HazardQueriedMemoryAlignment,
    HazardQueriedMemoryQueryAlignment,
    Phase11QueryAlignment,
    authoritative_query_alignment_fingerprint,
    build_hazard_queried_memory_query_alignment,
    build_query_alignment,
    completed_query_alignment_fingerprint,
    extract_alignment_sources,
    extract_cross_attention_run,
    extract_phase10_queried_memory,
    query_alignment_fingerprint_from_completed_run,
    validate_completed_phase10_query_alignment,
    validate_completed_phase10_source_chain,
    validate_existing_node_hazard_query,
    validate_output_query_alignment,
    validate_phase11_output_query_alignment,
    validate_phase11_run_query_alignment,
    validate_query_alignment,
    validate_run_query_alignment,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.schemas import (
    CANONICAL_HAZARD_QUERIED_MEMORY_BASE_SOURCES,
    CANONICAL_HAZARD_QUERIED_MEMORY_EXECUTION_PATHS,
    CANONICAL_HAZARD_QUERIED_MEMORY_FUSION_POLICIES,
    HAZARD_QUERIED_MEMORY_BASE_AVAILABILITY_POLICY,
    HAZARD_QUERIED_MEMORY_BASE_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_BLEND_POLICY,
    HAZARD_QUERIED_MEMORY_COMPONENT_RETENTION_POLICY,
    HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER,
    HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY,
    HAZARD_QUERIED_MEMORY_EXECUTION_COUNT_POLICY,
    HAZARD_QUERIED_MEMORY_EXECUTION_METADATA_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_INITIAL_FUSION_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCHEMAS_VERSION,
    HAZARD_QUERIED_MEMORY_OUTPUT_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_PARAMETER_POLICY,
    HAZARD_QUERIED_MEMORY_QUERIED_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_RESIDUAL_POLICY,
    HAZARD_QUERIED_MEMORY_RUN_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION,
    HAZARD_QUERIED_MEMORY_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES,
    IMPLEMENTED_HAZARD_QUERIED_MEMORY_FUSION_POLICIES,
    FinalHazardQueriedMemory,
    HazardConditionedMemoryOutput,
    HazardConditionedMemoryRun,
    HazardQueriedMemoryBaseSource,
    HazardQueriedMemoryExecutionMetadata,
    HazardQueriedMemoryExecutionPath,
    HazardQueriedMemoryFusionPolicy,
    HazardQueriedMemoryMetadata,
    HazardQueriedMemoryOutput,
    HazardQueriedMemoryResult,
    HazardQueriedMemoryRun,
    Phase11HazardMemoryFusionPolicy,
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
DEFAULT_RETRIEVAL_DIM = 8
CONCAT_OUTPUT_DIM = 5


# =============================================================================
# Phase 8/9 memory factories
# =============================================================================


def _mask(
    *,
    include_zero_history: bool = True,
    all_zero: bool = False,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    if all_zero:
        return torch.zeros(
            N,
            T,
            dtype=torch.bool,
            device=device,
        )

    return torch.tensor(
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


def _history(
    *,
    include_zero_history: bool = True,
    all_zero: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> HistoricalSequenceInputs:
    mask = _mask(
        include_zero_history=include_zero_history,
        all_zero=all_zero,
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
                (
                    100.0 * node_index + 10.0 * logical_index + 1.0,
                    100.0 * node_index + 10.0 * logical_index + 2.0,
                    100.0 * node_index + 10.0 * logical_index + 3.0,
                ),
                dtype=dtype,
                device=device,
            )
            coordinates[node_index, storage_index] = float(
                logical_index - len(valid_slots)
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
            source_fingerprint="phase11-contract-node-axis",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=(
                "feature-0",
                "feature-1",
                "feature-2",
            ),
            source_fingerprint="phase11-contract-feature-axis",
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="phase11-contract-history",
            source_kind="node-time-panel",
            source_fingerprint="phase11-contract-source",
            preprocessing_fingerprint=(
                "phase11-contract-preprocessing"
            ),
        ),
        padding_direction=TemporalPaddingDirection.RIGHT,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            if include_zero_history or all_zero
            else HistoryZeroLengthPolicy.ERROR
        ),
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
        architecture_fingerprint=(
            architecture.architecture_fingerprint
        ),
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

    for node_index in range(N):
        valid_slots = torch.nonzero(
            history.timestep_mask[node_index],
            as_tuple=False,
        ).flatten()

        for storage_index in valid_slots.tolist():
            values[node_index, storage_index] = (
                torch.arange(
                    1,
                    H + 1,
                    dtype=dtype,
                    device=device,
                )
                + 100.0 * node_index
                + 10.0 * storage_index
            )

    return TemporalSequenceEncoding(
        encoded_sequence=values,
        source_history=history,
        encoder_kind=(
            TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
        ),
        computation_provenance=_base_computation(
            source_fingerprints=(
                history.lineage_fingerprint(),
            ),
            architecture_name=(
                "phase11_contract_sequence_encoding"
            ),
            architecture_kind="identity_sequence",
            architecture_fingerprint=(
                "phase11-contract-sequence-architecture"
            ),
            source_history=history,
        ),
    )


def _pooling(
    source: TemporalSequenceEncoding,
) -> TemporalPoolingOutput:
    scores = torch.zeros(
        source.node_count,
        1,
        source.sequence_length,
        dtype=source.dtype,
        device=source.device,
    )
    weights = masked_temporal_softmax(
        scores,
        source.timestep_mask,
    )
    pooled = torch.einsum(
        "nat,nth->nah",
        weights,
        source.encoded_sequence,
    )[:, 0, :]

    return TemporalPoolingOutput(
        pooled_memory=pooled,
        pooling_weights=weights,
        source_encoding=source,
        pooling_kind=TemporalPoolingKind.MASKED_MEAN,
        head_reduction=(
            TemporalPoolingHeadReduction.SINGLE_HEAD
        ),
        zero_history_policy=(
            TemporalPoolingZeroHistoryPolicy.ZERO
            if source.has_zero_history
            else TemporalPoolingZeroHistoryPolicy.ERROR
        ),
        computation_provenance=_base_computation(
            source_fingerprints=(
                source.lineage_fingerprint(),
            ),
            architecture_name=(
                "phase11_contract_generic_pooling"
            ),
            architecture_kind="masked_mean",
            architecture_fingerprint=(
                "phase11-contract-pooling-architecture"
            ),
            source_history=source.source_history,
        ),
    )


def _urban_memory(
    *,
    include_zero_history: bool = True,
    all_zero: bool = False,
    with_generic_pooling: bool = True,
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
        sources.append(
            pooling.lineage_fingerprint()
        )

    return UrbanMemory(
        sequence_encoding=sequence,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy.SEQUENCE_WITH_GENERIC_POOLING
            if pooling is not None
            else UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        ),
        computation_provenance=_base_computation(
            source_fingerprints=tuple(sources),
            architecture_name=(
                "phase11_contract_urban_memory"
            ),
            architecture_kind=(
                "sequence_with_generic_pooling"
                if pooling is not None
                else "sequence_only"
            ),
            architecture_fingerprint=(
                "phase11-contract-urban-memory-architecture"
                + (
                    "-pooled"
                    if pooling is not None
                    else "-sequence"
                )
            ),
            source_history=sequence.source_history,
        ),
        temporal_pooling=pooling,
        memory_name="phase11_contract_urban_memory",
    )


# =============================================================================
# Hazard-query factories
# =============================================================================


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
            "phase11-contract-hazard-vocabulary"
        ),
    )


def _graph_hazard_query(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    query_values: torch.Tensor | None = None,
    lineage: str = "phase11-contract-graph-query-lineage",
) -> HazardQueryEncoding:
    if query_values is None:
        query_values = torch.tensor(
            (
                (1.0, 2.0, 3.0, 4.0),
                (5.0, 6.0, 7.0, 8.0),
            ),
            dtype=dtype,
            device=device,
        )

    source_lookup = HazardEmbeddingLookup(
        embeddings=query_values.clone(),
        indices=_hazard_indices(
            device=device
        ),
        embedding_mode=HazardEmbeddingMode.LEARNED,
        architecture_fingerprint=(
            "phase11-contract-hazard-embedding-architecture"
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
            "phase11-contract-query-architecture"
        ),
        lineage_fingerprint=lineage,
    )


def _node_hazard_query(
    memory: UrbanMemory,
    *,
    node_batch_index: torch.Tensor | None = None,
    lineage: str = "phase11-contract-node-query-lineage",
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
    node_values = graph_query.query[
        membership
    ]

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
            "phase11-contract-node-query-architecture"
        ),
        lineage_fingerprint=lineage,
    )


# =============================================================================
# Completed Phase 10 run factories
# =============================================================================


def _cross_config(
    *,
    output_dim: int = DEFAULT_RETRIEVAL_DIM,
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
        score_kind=(
            TemporalAttentionScoreKind.SCALED_DOT_PRODUCT
        ),
        key_dim=KEY_DIM,
        value_dim=VALUE_DIM,
        attention_dropout=0.0,
        output_dropout=0.0,
        use_bias=True,
        zero_history_policy=(
            TemporalQueryRetrievalZeroHistoryPolicy.ZERO
        ),
    )


def _phase10_fusion_config(
    *,
    output_dim: int,
) -> HazardMemoryFusionConfig:
    return HazardMemoryFusionConfig(
        policy=HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        output_dim=output_dim,
        include_retrieved_context=True,
        include_generic_pooled_memory=False,
        include_hazard_query=False,
        include_current_node_state=False,
        current_node_dim=None,
        projection_hidden_dim=None,
        dropout=0.0,
        use_bias=True,
        preserve_components_for_diagnostics=True,
    )


def _completed_phase10_run(
    *,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
    retrieval_dim: int = DEFAULT_RETRIEVAL_DIM,
    training: bool = False,
) -> tuple[
    HazardMemoryFusionRun,
    HazardMemoryFusion,
    HazardCrossAttention,
]:
    if memory is None:
        memory = _urban_memory()

    if hazard_query is None:
        hazard_query = _graph_hazard_query(
            dtype=memory.dtype,
            device=memory.device,
        )

    retriever = build_hazard_cross_attention(
        _cross_config(
            output_dim=retrieval_dim
        ),
        sequence_dim=memory.sequence_hidden_dim,
    ).to(
        device=memory.device,
        dtype=memory.dtype,
    )
    retriever.train(
        training
    )

    retrieval_run = retriever.retrieve_with_run(
        memory,
        hazard_query,
    )

    fusion = build_hazard_memory_fusion(
        _phase10_fusion_config(
            output_dim=retrieval_dim
        ),
        query_dim=retrieval_run.query_dim,
        retrieval_dim=retrieval_run.output_dim,
    ).to(
        device=memory.device,
        dtype=memory.dtype,
    )
    fusion.train(
        training
    )

    return (
        fusion.fuse_with_run(
            retrieval_run
        ),
        fusion,
        retriever,
    )


# =============================================================================
# Phase 11 fixture factories
# =============================================================================


def _phase11_computation(
    source_query_fusion_run: HazardMemoryFusionRun,
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    with_snapshot: bool = True,
    bad_source_lineages: tuple[str, ...] | None = None,
    bad_node_axis_fingerprint: str | None = None,
) -> MemoryComputationProvenance:
    source_memory = (
        source_query_fusion_run
        .source_urban_memory
    )

    source_lineages = [
        source_query_fusion_run
        .public_output
        .lineage_fingerprint()
    ]
    if policy in {
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    }:
        assert source_memory.temporal_pooling is not None
        source_lineages.append(
            source_memory
            .temporal_pooling
            .lineage_fingerprint()
        )

    if bad_source_lineages is not None:
        source_lineages = list(
            bad_source_lineages
        )

    architecture_fingerprint = (
        f"phase11-contract-{policy.value}-architecture"
    )
    configuration_fingerprint = (
        f"phase11-contract-{policy.value}-configuration"
    )

    snapshot = (
        MemoryParameterSnapshotProvenance(
            parameter_snapshot_fingerprint=(
                f"phase11-contract-{policy.value}-snapshot"
            ),
            parameter_count=(
                0
                if policy
                in {
                    HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
                    HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
                }
                else 70
            ),
            trainable_parameter_count=(
                0
                if policy
                in {
                    HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
                    HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
                }
                else 70
            ),
        )
        if with_snapshot
        else None
    )

    architecture = MemoryArchitectureProvenance(
        component_name=(
            "phase11_hazard_queried_memory"
        ),
        component_kind=policy.value,
        architecture_fingerprint=(
            architecture_fingerprint
        ),
        configuration_fingerprint=(
            configuration_fingerprint
        ),
        implementation_version="0.1",
        architecture_metadata={
            "fusion_policy": policy.value,
        },
    )

    lineage = MemoryExecutionLineage(
        operation_name=(
            "phase11_hazard_queried_memory"
        ),
        source_lineage_fingerprints=tuple(
            source_lineages
        ),
        architecture_fingerprint=(
            architecture_fingerprint
        ),
        parameter_snapshot_fingerprint=(
            snapshot.parameter_snapshot_fingerprint
            if snapshot is not None
            else None
        ),
        configuration_fingerprint=(
            configuration_fingerprint
        ),
        node_axis_fingerprint=(
            bad_node_axis_fingerprint
            if bad_node_axis_fingerprint is not None
            else source_memory.alignment_fingerprint()
        ),
        temporal_axis_fingerprint=(
            source_memory
            .temporal_alignment_fingerprint()
        ),
        feature_axis_fingerprint=(
            source_memory
            .feature_axis
            .fingerprint()
        ),
        lineage_metadata={
            "fusion_policy": policy.value,
        },
    )

    return MemoryComputationProvenance(
        architecture=architecture,
        lineage=lineage,
        parameter_snapshot=snapshot,
    )


def _phase11_final_and_components(
    source_query_fusion_run: HazardMemoryFusionRun,
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    output_dim: int | None = None,
    preserve_components: bool = True,
) -> tuple[
    torch.Tensor,
    dict[str, torch.Tensor],
]:
    queried = (
        source_query_fusion_run
        .public_output
        .fused_memory
    )
    base = (
        source_query_fusion_run
        .source_urban_memory
        .generic_pooled_memory
    )

    if policy == HazardQueriedMemoryFusionPolicy.QUERIED_ONLY:
        return (
            queried,
            {},
        )

    assert base is not None

    if policy == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD:
        return (
            base + queried,
            (
                {
                    "base_memory": base,
                    "queried_memory": queried,
                }
                if preserve_components
                else {}
            ),
        )

    if policy == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT:
        if output_dim is None:
            output_dim = CONCAT_OUTPUT_DIM

        concatenated = torch.cat(
            (
                base,
                queried,
            ),
            dim=-1,
        )
        weight = torch.arange(
            1,
            int(concatenated.shape[1]) * output_dim + 1,
            dtype=queried.dtype,
            device=queried.device,
        ).reshape(
            int(concatenated.shape[1]),
            output_dim,
        )
        weight = weight / float(
            weight.numel()
        )
        final = concatenated @ weight

        return (
            final,
            (
                {
                    "concatenated_memory": concatenated,
                    "projected_memory": final,
                }
                if preserve_components
                else {}
            ),
        )

    raise NotImplementedError(
        policy.value
    )


def _phase11_output(
    source_query_fusion_run: HazardMemoryFusionRun,
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    output_dim: int | None = None,
    preserve_components: bool = True,
    with_snapshot: bool = True,
    computation: MemoryComputationProvenance | None = None,
) -> HazardQueriedMemoryOutput:
    final, components = _phase11_final_and_components(
        source_query_fusion_run,
        policy,
        output_dim=output_dim,
        preserve_components=preserve_components,
    )

    if computation is None:
        computation = _phase11_computation(
            source_query_fusion_run,
            policy,
            with_snapshot=with_snapshot,
        )

    return HazardQueriedMemoryOutput(
        source_queried_memory=(
            source_query_fusion_run
            .public_output
        ),
        base_memory=(
            source_query_fusion_run
            .source_urban_memory
            .generic_pooled_memory
        ),
        final_memory=final,
        fusion_policy=policy,
        computation_provenance=computation,
        fusion_components=components,
    )


def _phase11_metadata(
    source_query_fusion_run: HazardMemoryFusionRun,
    public_output: HazardQueriedMemoryOutput,
    *,
    preserve_components: bool = True,
) -> HazardQueriedMemoryExecutionMetadata:
    retrieval_run = (
        source_query_fusion_run
        .source_cross_attention_run
    )
    policy = public_output.fusion_policy

    return HazardQueriedMemoryExecutionMetadata(
        query_alignment_scope=(
            retrieval_run
            .execution_metadata
            .query_alignment_scope
        ),
        sequence_encoder_kind=(
            public_output
            .sequence_encoder_kind
        ),
        cross_attention_execution_path=(
            retrieval_run
            .execution_metadata
            .execution_path
        ),
        query_fusion_execution_path=(
            source_query_fusion_run
            .execution_metadata
            .execution_path
        ),
        fusion_policy=policy,
        execution_path=(
            HazardQueriedMemoryExecutionPath(
                policy.value
            )
        ),
        base_memory_source=(
            HazardQueriedMemoryBaseSource.GENERIC_POOLED_MEMORY
            if public_output.has_base_memory
            else HazardQueriedMemoryBaseSource.NONE
        ),
        training=(
            retrieval_run
            .execution_metadata
            .training
        ),
        query_alignment_executed=True,
        cross_attention_invoked=True,
        attention_core_executed=(
            retrieval_run
            .execution_metadata
            .execution_path
            == HazardCrossAttentionExecutionPath.STANDARD
        ),
        query_fusion_invoked=True,
        memory_fusion_executed=(
            policy
            != HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        ),
        base_memory_consumed=(
            policy
            != HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        ),
        concatenation_executed=(
            policy
            == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        ),
        projection_executed=(
            policy
            == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        ),
        residual_addition_executed=(
            policy
            == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
        ),
        gate_executed=False,
        preserve_components_for_diagnostics=(
            preserve_components
        ),
        generic_pooling_present=(
            public_output.has_base_memory
        ),
        node_count=public_output.node_count,
        graph_count=public_output.graph_count,
        zero_history_node_count=(
            retrieval_run
            .execution_metadata
            .zero_history_node_count
        ),
        query_dim=public_output.query_dim,
        sequence_dim=(
            public_output
            .source_urban_memory
            .sequence_hidden_dim
        ),
        retrieval_dim=public_output.retrieval_dim,
        queried_dim=public_output.queried_dim,
        base_dim=public_output.base_dim,
        concatenated_dim=(
            (
                int(public_output.base_dim)
                + public_output.queried_dim
            )
            if policy
            == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
            else None
        ),
        output_dim=public_output.output_dim,
    )


def _phase11_run(
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
    preserve_components: bool = True,
    with_snapshot: bool = True,
) -> tuple[
    HazardQueriedMemoryRun,
    HazardMemoryFusionRun,
]:
    retrieval_dim = (
        H
        if policy == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
        else DEFAULT_RETRIEVAL_DIM
    )

    source_run, _, _ = _completed_phase10_run(
        memory=memory,
        hazard_query=hazard_query,
        retrieval_dim=retrieval_dim,
    )
    public_output = _phase11_output(
        source_run,
        policy,
        preserve_components=preserve_components,
        with_snapshot=with_snapshot,
    )
    metadata = _phase11_metadata(
        source_run,
        public_output,
        preserve_components=preserve_components,
    )

    return (
        HazardQueriedMemoryRun(
            public_output=public_output,
            source_query_fusion_run=source_run,
            execution_metadata=metadata,
        ),
        source_run,
    )


# =============================================================================
# Public constants, policy vocabularies, and aliases
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCHEMAS_VERSION,
        HAZARD_QUERIED_MEMORY_EXECUTION_METADATA_SCHEMA_VERSION,
        HAZARD_QUERIED_MEMORY_OUTPUT_SCHEMA_VERSION,
        HAZARD_QUERIED_MEMORY_RUN_SCHEMA_VERSION,
        HAZARD_QUERIED_MEMORY_SOURCE_POLICY,
        HAZARD_QUERIED_MEMORY_QUERIED_SOURCE_POLICY,
        HAZARD_QUERIED_MEMORY_BASE_SOURCE_POLICY,
        HAZARD_QUERIED_MEMORY_BASE_AVAILABILITY_POLICY,
        HAZARD_QUERIED_MEMORY_INITIAL_FUSION_POLICY,
        HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER,
        HAZARD_QUERIED_MEMORY_RESIDUAL_POLICY,
        HAZARD_QUERIED_MEMORY_BLEND_POLICY,
        HAZARD_QUERIED_MEMORY_PARAMETER_POLICY,
        HAZARD_QUERIED_MEMORY_EXECUTION_COUNT_POLICY,
        HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY,
        HAZARD_QUERIED_MEMORY_COMPONENT_RETENTION_POLICY,
        HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IMPLEMENTATION_VERSION,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCHEMA_VERSION,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_DELEGATION_POLICY,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_EXECUTION_POLICY,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SOURCE_POLICY,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IDENTITY_POLICY,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_FINGERPRINT_POLICY,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NODE_POLICY,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_GRAPH_POLICY,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NO_RERUN_POLICY,
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCIENTIFIC_INTERPRETATION,
    ),
)
def test_public_policy_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(
        value,
        str,
    )
    assert value.strip()


def test_supported_dtypes_are_exactly_float32_and_float64() -> None:
    assert HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )


def test_fusion_policy_vocabulary_is_frozen() -> None:
    assert CANONICAL_HAZARD_QUERIED_MEMORY_FUSION_POLICIES == (
        "queried_only",
        "residual_add",
        "concatenate_project",
        "learned_sigmoid_blend",
    )
    assert IMPLEMENTED_HAZARD_QUERIED_MEMORY_FUSION_POLICIES == (
        "queried_only",
        "residual_add",
        "concatenate_project",
    )


def test_execution_and_base_source_vocabularies_are_frozen() -> None:
    assert CANONICAL_HAZARD_QUERIED_MEMORY_EXECUTION_PATHS == (
        "queried_only",
        "residual_add",
        "concatenate_project",
        "learned_sigmoid_blend",
    )
    assert CANONICAL_HAZARD_QUERIED_MEMORY_BASE_SOURCES == (
        "none",
        "generic_pooled_memory",
    )


def test_schema_aliases_preserve_exact_identity() -> None:
    assert HazardConditionedMemoryOutput is (
        HazardQueriedMemoryOutput
    )
    assert FinalHazardQueriedMemory is (
        HazardQueriedMemoryOutput
    )
    assert HazardQueriedMemoryMetadata is (
        HazardQueriedMemoryExecutionMetadata
    )
    assert HazardQueriedMemoryResult is (
        HazardQueriedMemoryRun
    )
    assert HazardConditionedMemoryRun is (
        HazardQueriedMemoryRun
    )
    assert Phase11HazardMemoryFusionPolicy is (
        HazardQueriedMemoryFusionPolicy
    )


def test_query_alignment_aliases_preserve_exact_identity() -> None:
    assert HazardQueriedMemoryAlignment is (
        HazardQueriedMemoryQueryAlignment
    )
    assert Phase11QueryAlignment is (
        HazardQueriedMemoryQueryAlignment
    )
    assert build_query_alignment is (
        build_hazard_queried_memory_query_alignment
    )
    assert validate_query_alignment is (
        validate_completed_phase10_query_alignment
    )
    assert validate_output_query_alignment is (
        validate_phase11_output_query_alignment
    )
    assert validate_run_query_alignment is (
        validate_phase11_run_query_alignment
    )
    assert completed_query_alignment_fingerprint is (
        query_alignment_fingerprint_from_completed_run
    )


# =============================================================================
# Execution metadata contracts
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_execution_metadata_accepts_each_implemented_policy(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    run, _ = _phase11_run(
        policy
    )
    metadata = run.execution_metadata

    assert metadata.fusion_policy is policy
    assert metadata.execution_path.value == (
        policy.value
    )
    assert metadata.node_count == N
    assert metadata.graph_count == G
    assert metadata.query_dim == Q
    assert metadata.sequence_dim == H


def test_execution_metadata_normalizes_string_enums() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )
    metadata = run.execution_metadata

    rebuilt = metadata.replace(
        query_alignment_scope=(
            metadata.query_alignment_scope.value
        ),
        sequence_encoder_kind=(
            metadata.sequence_encoder_kind.value
        ),
        cross_attention_execution_path=(
            metadata
            .cross_attention_execution_path
            .value
        ),
        query_fusion_execution_path=(
            metadata
            .query_fusion_execution_path
            .value
        ),
        fusion_policy=metadata.fusion_policy.value,
        execution_path=metadata.execution_path.value,
        base_memory_source=(
            metadata.base_memory_source.value
        ),
    )

    assert isinstance(
        rebuilt.query_alignment_scope,
        HazardQueryAlignmentScope,
    )
    assert isinstance(
        rebuilt.fusion_policy,
        HazardQueriedMemoryFusionPolicy,
    )


def test_execution_metadata_distinguishes_base_availability_from_consumption() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )
    metadata = run.execution_metadata

    assert metadata.generic_pooling_present
    assert metadata.base_memory_available
    assert not metadata.base_memory_consumed
    assert not metadata.memory_fusion_executed


def test_execution_metadata_reports_all_zero_attention_shortcut() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        memory=memory,
    )

    assert (
        run.execution_metadata
        .cross_attention_execution_path
        is HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert (
        run.execution_metadata
        .all_zero_attention_shortcut
    )
    assert not (
        run.execution_metadata
        .attention_core_executed
    )


def test_execution_metadata_rejects_unfrozen_blend() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    with pytest.raises(
        NotImplementedError,
        match="learned_sigmoid_blend",
    ):
        run.execution_metadata.replace(
            fusion_policy=(
                HazardQueriedMemoryFusionPolicy.LEARNED_SIGMOID_BLEND
            ),
            execution_path=(
                HazardQueriedMemoryExecutionPath.LEARNED_SIGMOID_BLEND
            ),
        )


def test_execution_metadata_rejects_policy_path_mismatch() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    with pytest.raises(
        ValueError,
        match="same Phase 11 route",
    ):
        run.execution_metadata.replace(
            execution_path=(
                HazardQueriedMemoryExecutionPath.RESIDUAL_ADD
            ),
        )


def test_queried_only_metadata_rejects_any_fusion_arithmetic() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    with pytest.raises(
        ValueError,
        match="must not execute memory-fusion arithmetic",
    ):
        run.execution_metadata.replace(
            memory_fusion_executed=True,
        )


def test_residual_metadata_rejects_dimension_mismatch() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
    )

    with pytest.raises(
        ValueError,
        match="base_dim == queried_dim == output_dim",
    ):
        run.execution_metadata.replace(
            output_dim=run.output_dim + 1,
        )


def test_concatenate_metadata_rejects_wrong_combined_width() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    with pytest.raises(
        ValueError,
        match="base_dim \\+ queried_dim",
    ):
        run.execution_metadata.replace(
            concatenated_dim=1,
        )


def test_metadata_rejects_inconsistent_attention_stage_flag() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    with pytest.raises(
        ValueError,
        match="attention_core_executed",
    ):
        run.execution_metadata.replace(
            attention_core_executed=False,
        )


# =============================================================================
# Public output contracts
# =============================================================================


def test_queried_only_preserves_exact_tensor_identity() -> None:
    run, source_run = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )
    output = run.public_output

    assert output.final_memory is (
        source_run.public_output.fused_memory
    )
    assert output.queried_memory is (
        source_run.public_output.fused_memory
    )
    assert output.base_memory is (
        source_run
        .source_urban_memory
        .generic_pooled_memory
    )
    assert output.has_base_memory
    assert not output.base_memory_consumed


def test_queried_only_rejects_equal_but_copied_final_tensor() -> None:
    source_run, _, _ = _completed_phase10_run()

    with pytest.raises(
        ValueError,
        match="exact queried-memory tensor identity",
    ):
        HazardQueriedMemoryOutput(
            source_queried_memory=source_run.public_output,
            base_memory=(
                source_run
                .source_urban_memory
                .generic_pooled_memory
            ),
            final_memory=(
                source_run
                .public_output
                .fused_memory
                .clone()
            ),
            fusion_policy=(
                HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
            ),
            computation_provenance=(
                _phase11_computation(
                    source_run,
                    HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
                )
            ),
        )


def test_output_rejects_equal_but_copied_base_memory() -> None:
    source_run, _, _ = _completed_phase10_run()

    with pytest.raises(
        ValueError,
        match="exact generic_pooled_memory tensor",
    ):
        HazardQueriedMemoryOutput(
            source_queried_memory=source_run.public_output,
            base_memory=(
                source_run
                .source_urban_memory
                .generic_pooled_memory
                .clone()
            ),
            final_memory=(
                source_run
                .public_output
                .fused_memory
            ),
            fusion_policy=(
                HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
            ),
            computation_provenance=(
                _phase11_computation(
                    source_run,
                    HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
                )
            ),
        )


def test_output_requires_absent_base_when_generic_pooling_is_absent() -> None:
    memory = _urban_memory(
        with_generic_pooling=False
    )
    source_run, _, _ = _completed_phase10_run(
        memory=memory
    )
    output = _phase11_output(
        source_run,
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
    )

    assert output.base_memory is None
    assert output.base_dim is None
    assert not output.has_base_memory


def test_residual_output_requires_exact_sum() -> None:
    source_run, _, _ = _completed_phase10_run(
        retrieval_dim=H
    )
    base = (
        source_run
        .source_urban_memory
        .generic_pooled_memory
    )
    queried = source_run.public_output.fused_memory
    assert base is not None

    with pytest.raises(
        ValueError,
        match="must equal base_memory \\+ queried_memory exactly",
    ):
        HazardQueriedMemoryOutput(
            source_queried_memory=source_run.public_output,
            base_memory=base,
            final_memory=base + queried + 1.0,
            fusion_policy=(
                HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
            ),
            computation_provenance=(
                _phase11_computation(
                    source_run,
                    HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
                )
            ),
        )


def test_residual_output_has_exact_dimension_contract() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
    )
    output = run.public_output

    assert output.base_dim == H
    assert output.queried_dim == H
    assert output.output_dim == H
    assert torch.equal(
        output.final_memory,
        output.base_memory + output.queried_memory,
    )


def test_concatenate_output_preserves_base_then_queried_order() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    output = run.public_output

    expected = torch.cat(
        (
            output.base_memory,
            output.queried_memory,
        ),
        dim=-1,
    )

    assert torch.equal(
        output.fusion_components["concatenated_memory"],
        expected,
    )
    assert (
        output.fusion_components["projected_memory"]
        is output.final_memory
    )
    assert output.output_dim == CONCAT_OUTPUT_DIM


def test_concatenate_output_rejects_reversed_component_order() -> None:
    source_run, _, _ = _completed_phase10_run()
    final, components = _phase11_final_and_components(
        source_run,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    )
    base = (
        source_run
        .source_urban_memory
        .generic_pooled_memory
    )
    queried = source_run.public_output.fused_memory
    assert base is not None

    components["concatenated_memory"] = torch.cat(
        (
            queried,
            base,
        ),
        dim=-1,
    )

    with pytest.raises(
        ValueError,
        match="base-then-queried",
    ):
        HazardQueriedMemoryOutput(
            source_queried_memory=source_run.public_output,
            base_memory=base,
            final_memory=final,
            fusion_policy=(
                HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
            ),
            computation_provenance=(
                _phase11_computation(
                    source_run,
                    HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
                )
            ),
            fusion_components=components,
        )


def test_fusion_components_are_immutable() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    components = run.public_output.fusion_components

    assert isinstance(
        components,
        MappingProxyType,
    )

    with pytest.raises(
        TypeError,
    ):
        components["new"] = run.final_memory


def test_public_output_properties_preserve_exact_phase10_sources() -> None:
    run, source_run = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    output = run.public_output

    assert output.source_queried_memory is (
        source_run.public_output
    )
    assert output.source_urban_memory is (
        source_run.source_urban_memory
    )
    assert output.source_hazard_query is (
        source_run.source_hazard_query
    )
    assert output.node_hazard_query is (
        source_run.node_hazard_query
    )
    assert output.retrieval is (
        source_run.retrieval
    )


def test_public_output_fingerprints_are_deterministic() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    output = run.public_output

    assert output.semantic_fingerprint() == (
        output.semantic_fingerprint()
    )
    assert output.value_fingerprint() == (
        output.value_fingerprint()
    )
    assert output.lineage_fingerprint() == (
        output.lineage_fingerprint()
    )
    assert output.fingerprint() == (
        output.lineage_fingerprint()
    )


def test_public_output_rejects_wrong_direct_source_lineage() -> None:
    source_run, _, _ = _completed_phase10_run()
    bad_computation = _phase11_computation(
        source_run,
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        bad_source_lineages=("wrong-source-lineage",),
    )

    with pytest.raises(
        ValueError,
        match="exact direct source lineages",
    ):
        _phase11_output(
            source_run,
            HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
            computation=bad_computation,
        )


def test_public_output_rejects_wrong_node_axis_lineage() -> None:
    source_run, _, _ = _completed_phase10_run()
    bad_computation = _phase11_computation(
        source_run,
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        bad_node_axis_fingerprint="wrong-node-axis",
    )

    with pytest.raises(
        ValueError,
        match="node_axis_fingerprint",
    ):
        _phase11_output(
            source_run,
            HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
            computation=bad_computation,
        )


def test_public_output_exposes_snapshot_when_present() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        with_snapshot=True,
    )

    assert (
        run.parameter_snapshot_fingerprint
        == "phase11-contract-concatenate_project-snapshot"
    )


def test_public_output_allows_absent_snapshot() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        with_snapshot=False,
    )

    assert run.parameter_snapshot_fingerprint is None


def test_output_and_metadata_are_frozen_dataclasses() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    with pytest.raises(
        FrozenInstanceError,
    ):
        run.public_output.memory_name = "changed"

    with pytest.raises(
        FrozenInstanceError,
    ):
        run.execution_metadata.training = True


# =============================================================================
# Rich run contracts
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_rich_run_preserves_exact_completed_phase10_chain(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    run, source_run = _phase11_run(
        policy
    )

    assert run.source_query_fusion_run is source_run
    assert run.source_cross_attention_run is (
        source_run.source_cross_attention_run
    )
    assert run.source_queried_memory is (
        source_run.public_output
    )
    assert run.source_urban_memory is (
        source_run.source_urban_memory
    )
    assert run.source_hazard_query is (
        source_run.source_hazard_query
    )
    assert run.node_hazard_query is (
        source_run.node_hazard_query
    )


def test_rich_run_rejects_different_phase10_public_output() -> None:
    first_source, _, _ = _completed_phase10_run()
    second_source, _, _ = _completed_phase10_run()

    output = _phase11_output(
        first_source,
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
    )
    metadata = _phase11_metadata(
        first_source,
        output,
    )

    with pytest.raises(
        ValueError,
        match="exact public output",
    ):
        HazardQueriedMemoryRun(
            public_output=output,
            source_query_fusion_run=second_source,
            execution_metadata=metadata,
        )


def test_rich_run_rejects_metadata_policy_mismatch() -> None:
    source_run, _, _ = _completed_phase10_run(
        retrieval_dim=H
    )
    output = _phase11_output(
        source_run,
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
    )
    valid_metadata = _phase11_metadata(
        source_run,
        output,
    )

    with pytest.raises(
        ValueError,
        match="fusion policy must match",
    ):
        HazardQueriedMemoryRun(
            public_output=output,
            source_query_fusion_run=source_run,
            execution_metadata=(
                valid_metadata.replace(
                    fusion_policy=(
                        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
                    ),
                    execution_path=(
                        HazardQueriedMemoryExecutionPath.RESIDUAL_ADD
                    ),
                    memory_fusion_executed=True,
                    base_memory_consumed=True,
                    residual_addition_executed=True,
                    output_dim=valid_metadata.queried_dim,
                )
            ),
        )


def test_rich_run_fingerprints_are_deterministic() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    assert run.semantic_fingerprint() == (
        run.semantic_fingerprint()
    )
    assert run.value_fingerprint() == (
        run.public_output.value_fingerprint()
    )
    assert run.lineage_fingerprint() == (
        run.lineage_fingerprint()
    )
    assert run.fingerprint() == (
        run.lineage_fingerprint()
    )


def test_rich_run_to_cpu_reconstructs_consistent_exact_sources() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    moved = run.to(
        "cpu"
    )

    assert moved is not run
    assert moved.device == torch.device("cpu")
    assert (
        moved.public_output.source_queried_memory
        is moved.source_query_fusion_run.public_output
    )
    assert (
        moved.public_output.base_memory
        is moved.source_urban_memory.generic_pooled_memory
    )
    assert (
        moved.public_output.fusion_components["projected_memory"]
        is moved.final_memory
    )


# =============================================================================
# Completed Phase 10 extraction and authoritative alignment
# =============================================================================


def test_source_extractors_return_exact_completed_objects() -> None:
    source_run, _, _ = _completed_phase10_run()

    assert extract_cross_attention_run(
        source_run
    ) is source_run.source_cross_attention_run

    assert extract_phase10_queried_memory(
        source_run
    ) is source_run.public_output

    memory, query, node_query = extract_alignment_sources(
        source_run
    )

    assert memory is source_run.source_urban_memory
    assert query is source_run.source_hazard_query
    assert node_query is source_run.node_hazard_query


@pytest.mark.parametrize(
    "query_scope",
    (
        HazardQueryAlignmentScope.GRAPH_BROADCAST,
        HazardQueryAlignmentScope.NODE,
    ),
)
def test_completed_alignment_supports_graph_and_node_scopes(
    query_scope: HazardQueryAlignmentScope,
) -> None:
    memory = _urban_memory()
    query = (
        _graph_hazard_query(
            dtype=memory.dtype,
            device=memory.device,
        )
        if query_scope
        == HazardQueryAlignmentScope.GRAPH_BROADCAST
        else _node_hazard_query(
            memory
        )
    )
    source_run, _, _ = _completed_phase10_run(
        memory=memory,
        hazard_query=query,
    )

    alignment = (
        build_hazard_queried_memory_query_alignment(
            source_run,
            expected_urban_memory=memory,
            expected_hazard_query=query,
        )
    )

    assert alignment.alignment_scope is query_scope
    assert alignment.source_query_fusion_run is source_run
    assert alignment.source_urban_memory is memory
    assert alignment.source_hazard_query is query
    assert alignment.node_hazard_query is (
        source_run.node_hazard_query
    )
    assert alignment.validation_only


def test_alignment_reuses_authoritative_phase10_fingerprint() -> None:
    source_run, _, _ = _completed_phase10_run()
    alignment = (
        build_hazard_queried_memory_query_alignment(
            source_run
        )
    )

    expected = (
        source_run
        .public_output
        .query_alignment_fingerprint()
    )

    assert alignment.alignment_fingerprint == expected
    assert (
        query_alignment_fingerprint_from_completed_run(
            source_run
        )
        == expected
    )
    assert (
        authoritative_query_alignment_fingerprint(
            alignment.source_urban_memory,
            alignment.source_hazard_query,
            alignment.node_hazard_query,
        )
        == expected
    )


def test_alignment_record_fingerprint_is_distinct_from_authoritative_alignment() -> None:
    source_run, _, _ = _completed_phase10_run()
    alignment = (
        build_hazard_queried_memory_query_alignment(
            source_run
        )
    )

    assert alignment.fingerprint() != (
        alignment.alignment_fingerprint
    )
    assert alignment.semantic_dict()[
        "alignment_fingerprint"
    ] == alignment.alignment_fingerprint


def test_alignment_rejects_equal_but_different_expected_memory() -> None:
    source_run, _, _ = _completed_phase10_run()
    other_memory = _urban_memory()

    with pytest.raises(
        ValueError,
        match="exact expected source object",
    ):
        build_hazard_queried_memory_query_alignment(
            source_run,
            expected_urban_memory=other_memory,
        )


def test_alignment_rejects_equal_but_different_expected_query() -> None:
    source_run, _, _ = _completed_phase10_run()
    other_query = _graph_hazard_query()

    with pytest.raises(
        ValueError,
        match="exact expected source object",
    ):
        build_hazard_queried_memory_query_alignment(
            source_run,
            expected_hazard_query=other_query,
        )


def test_existing_graph_query_validation_rejects_wrong_node_values() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query(
        dtype=memory.dtype,
        device=memory.device,
    )
    wrong = query.query[
        memory.node_batch_index
    ].clone()
    wrong[0, 0] += 1.0

    with pytest.raises(
        ValueError,
        match="explicitly aligned",
    ):
        validate_existing_node_hazard_query(
            memory,
            query,
            wrong,
        )


def test_existing_node_query_validation_rejects_wrong_membership() -> None:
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
        validate_existing_node_hazard_query(
            memory,
            query,
            query.query,
        )


def test_existing_alignment_rejects_wrong_expected_query_width() -> None:
    source_run, _, _ = _completed_phase10_run()

    with pytest.raises(
        ValueError,
        match="width",
    ):
        validate_completed_phase10_source_chain(
            source_run,
            expected_query_dim=Q + 1,
        )


def test_alignment_record_rejects_wrong_fingerprint() -> None:
    source_run, _, _ = _completed_phase10_run()
    scope, _ = validate_completed_phase10_source_chain(
        source_run
    )

    with pytest.raises(
        ValueError,
        match="authoritative",
    ):
        HazardQueriedMemoryQueryAlignment(
            source_query_fusion_run=source_run,
            alignment_scope=scope,
            alignment_fingerprint="wrong-fingerprint",
        )


def test_alignment_record_rejects_non_validation_mode() -> None:
    source_run, _, _ = _completed_phase10_run()
    scope, fingerprint = (
        validate_completed_phase10_source_chain(
            source_run
        )
    )

    with pytest.raises(
        ValueError,
        match="validation-only",
    ):
        HazardQueriedMemoryQueryAlignment(
            source_query_fusion_run=source_run,
            alignment_scope=scope,
            alignment_fingerprint=fingerprint,
            validation_only=False,
        )


def test_alignment_record_is_frozen() -> None:
    source_run, _, _ = _completed_phase10_run()
    alignment = (
        build_hazard_queried_memory_query_alignment(
            source_run
        )
    )

    with pytest.raises(
        FrozenInstanceError,
    ):
        alignment.validation_only = False


def test_phase11_output_alignment_validator_preserves_exact_chain() -> None:
    run, source_run = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    alignment = validate_phase11_output_query_alignment(
        run.public_output,
        source_run,
    )

    assert alignment.source_queried_memory is (
        run.public_output.source_queried_memory
    )
    assert alignment.node_hazard_query is (
        run.public_output.node_hazard_query
    )


def test_phase11_run_alignment_validator_preserves_exact_chain() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    alignment = validate_phase11_run_query_alignment(
        run
    )

    assert alignment.source_cross_attention_run is (
        run.source_cross_attention_run
    )
    assert alignment.alignment_scope is (
        run.execution_metadata.query_alignment_scope
    )


def test_alignment_validation_does_not_rerun_any_model_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_run, _, _ = _completed_phase10_run()

    def fail(
        *_: Any,
        **__: Any,
    ) -> None:
        raise AssertionError(
            "an executable model stage was rerun"
        )

    monkeypatch.setattr(
        HazardCrossAttention,
        "retrieve_with_run",
        fail,
    )
    monkeypatch.setattr(
        HazardMemoryFusion,
        "fuse_with_run",
        fail,
    )
    monkeypatch.setattr(
        phase10_masking_module,
        "align_hazard_query_to_nodes",
        fail,
    )

    alignment = (
        build_hazard_queried_memory_query_alignment(
            source_run
        )
    )

    assert alignment.source_query_fusion_run is (
        source_run
    )


def test_alignment_to_cpu_reconstructs_valid_moved_record() -> None:
    source_run, _, _ = _completed_phase10_run()
    alignment = (
        build_hazard_queried_memory_query_alignment(
            source_run
        )
    )

    moved = alignment.to(
        "cpu"
    )

    assert moved is not alignment
    assert moved.device == torch.device("cpu")
    assert moved.alignment_scope is (
        alignment.alignment_scope
    )
    assert moved.source_query_fusion_run is not (
        source_run
    )


# =============================================================================
# Optional CUDA reconstruction
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_run_and_alignment_move_to_cuda() -> None:
    run, _ = _phase11_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    moved_run = run.to(
        "cuda"
    )
    moved_alignment = (
        build_hazard_queried_memory_query_alignment(
            moved_run.source_query_fusion_run
        )
    )

    assert moved_run.device.type == "cuda"
    assert moved_alignment.device.type == "cuda"
    assert (
        moved_run.public_output.base_memory
        is moved_run.source_urban_memory.generic_pooled_memory
    )


# =============================================================================
# Local module export integrity
# =============================================================================


@pytest.mark.parametrize(
    "module",
    (
        phase11_schemas_module,
        query_alignment_module,
    ),
)
def test_local_module_all_is_tuple_unique_and_public(
    module: ModuleType,
) -> None:
    assert isinstance(
        module.__all__,
        tuple,
    )
    assert module.__all__
    assert len(module.__all__) == len(
        set(module.__all__)
    )
    assert all(
        isinstance(name, str)
        and bool(name)
        and not name.startswith("_")
        for name in module.__all__
    )


@pytest.mark.parametrize(
    "module",
    (
        phase11_schemas_module,
        query_alignment_module,
    ),
)
def test_every_local_public_export_exists(
    module: ModuleType,
) -> None:
    missing = tuple(
        name
        for name in module.__all__
        if not hasattr(
            module,
            name,
        )
    )

    assert missing == ()


def test_query_alignment_module_does_not_export_phase10_gather() -> None:
    assert "align_hazard_query_to_nodes" not in (
        query_alignment_module.__all__
    )


def test_public_schema_classes_are_dataclasses_with_slots() -> None:
    for cls in (
        HazardQueriedMemoryExecutionMetadata,
        HazardQueriedMemoryOutput,
        HazardQueriedMemoryRun,
        HazardQueriedMemoryQueryAlignment,
    ):
        assert inspect.isclass(
            cls
        )
        assert hasattr(
            cls,
            "__dataclass_fields__",
        )
        assert hasattr(
            cls,
            "__slots__",
        )
