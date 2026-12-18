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
# Phase 11 numerical fusion and orchestration imports
# =============================================================================


from torch import nn

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.hazard_queried_memory as orchestrator_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.memory_fusion as memory_fusion_module

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.hazard_queried_memory import (
    EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA,
    EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOTS,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_ALIGNMENT_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_DEVICE_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_COUNT_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_PIPELINE,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_PARAMETER_OWNERSHIP_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_RUN_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOT_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_TRAINING_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_KIND,
    HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_NAME,
    HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION,
    HazardConditionedMemoryOrchestrator,
    HazardQueriedMemoryAssembler,
    HazardQueriedMemoryMetadataOverrides,
    HazardQueriedMemoryOrchestrationMetadata,
    HazardQueriedMemoryOrchestrationSnapshots,
    HazardQueriedMemoryOrchestrator,
    HazardQueriedMemoryPipeline,
    HazardQueriedMemorySnapshots,
    build_hazard_conditioned_memory_orchestrator,
    build_hazard_queried_memory_orchestrator,
    build_hazard_queried_memory_orchestrator_for_sources,
    build_hazard_queried_memory_orchestrator_from_configs,
    build_hazard_queried_memory_pipeline,
    expected_hazard_queried_memory_orchestrator_parameter_count,
    hazard_queried_memory_orchestrator_architecture_fingerprint,
    hazard_queried_memory_orchestrator_architecture_metadata,
    is_hazard_queried_memory_orchestrator,
    orchestrate_hazard_queried_memory,
    orchestrate_hazard_queried_memory_with_run,
    run_hazard_queried_memory_pipeline,
    run_hazard_queried_memory_pipeline_with_run,
    validate_hazard_queried_memory_module_interfaces,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.memory_fusion import (
    HAZARD_QUERIED_MEMORY_FUSION_ALIGNMENT_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_BASE_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_BLEND_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_KIND,
    HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME,
    HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_RETENTION_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_CONCATENATE_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_DROPOUT_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_COUNT_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_PIPELINE,
    HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION,
    HAZARD_QUERIED_MEMORY_FUSION_INITIAL_POLICY_SET,
    HAZARD_QUERIED_MEMORY_FUSION_PARAMETER_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_QUERIED_ONLY_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_RESIDUAL_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_SNAPSHOT_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_TRAINING_STATE_POLICY,
    FinalHazardMemoryFusion,
    GenericAndQueriedMemoryFusion,
    HazardQueriedMemoryFusion,
    HazardQueriedMemoryFusionConfig,
    Phase11HazardQueriedMemoryFusion,
    Phase11HazardQueriedMemoryFusionConfig,
    build_final_hazard_memory_fusion,
    build_hazard_queried_memory_fusion,
    build_hazard_queried_memory_fusion_for_run,
    build_phase11_hazard_queried_memory_fusion,
    concatenate_hazard_queried_memory_inputs,
    expected_hazard_queried_memory_fusion_parameter_count,
    fuse_hazard_queried_memory,
    fuse_hazard_queried_memory_with_run,
    hazard_queried_memory_fusion_architecture_fingerprint,
    hazard_queried_memory_fusion_architecture_metadata,
    is_hazard_queried_memory_fusion,
    residual_add_hazard_queried_memory,
    run_hazard_queried_memory_fusion,
    run_hazard_queried_memory_fusion_with_run,
    validate_concatenate_inputs,
    validate_hazard_queried_memory_fusion_dimensions,
    validate_projected_memory,
    validate_residual_add_inputs,
)


# =============================================================================
# Numerical and orchestration factories
# =============================================================================


def _phase10_query_fusion_config(
    policy: HazardMemoryFusionPolicy,
    *,
    output_dim: int,
    preserve_components: bool = True,
    use_bias: bool = True,
) -> HazardMemoryFusionConfig:
    if policy == HazardMemoryFusionPolicy.RETRIEVED_ONLY:
        return HazardMemoryFusionConfig(
            policy=policy,
            output_dim=output_dim,
            include_retrieved_context=True,
            include_generic_pooled_memory=False,
            include_hazard_query=False,
            include_current_node_state=False,
            current_node_dim=None,
            projection_hidden_dim=None,
            dropout=0.0,
            use_bias=use_bias,
            preserve_components_for_diagnostics=preserve_components,
        )

    if policy == HazardMemoryFusionPolicy.PROJECTED_SUM:
        return HazardMemoryFusionConfig(
            policy=policy,
            output_dim=output_dim,
            include_retrieved_context=True,
            include_generic_pooled_memory=False,
            include_hazard_query=True,
            include_current_node_state=False,
            current_node_dim=None,
            projection_hidden_dim=None,
            dropout=0.0,
            use_bias=use_bias,
            preserve_components_for_diagnostics=preserve_components,
        )

    raise ValueError(
        f"Unsupported Phase 10 fusion policy {policy!r}."
    )


def _phase11_fusion_config(
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    queried_dim: int,
    output_dim: int | None = None,
    preserve_components: bool = True,
    use_bias: bool = True,
) -> HazardQueriedMemoryFusionConfig:
    if output_dim is None:
        output_dim = (
            CONCAT_OUTPUT_DIM
            if policy
            == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
            else queried_dim
        )

    return HazardQueriedMemoryFusionConfig(
        policy=policy,
        output_dim=output_dim,
        preserve_components_for_diagnostics=preserve_components,
        use_bias=use_bias,
    )


def _completed_phase10_run_for_policy(
    *,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
    query_fusion_policy: HazardMemoryFusionPolicy = (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    ),
    queried_dim: int = DEFAULT_RETRIEVAL_DIM,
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
            output_dim=queried_dim,
        ),
        sequence_dim=memory.sequence_hidden_dim,
    ).to(
        device=memory.device,
        dtype=memory.dtype,
    )
    retriever.train(
        training
    )

    cross_run = retriever.retrieve_with_run(
        memory,
        hazard_query,
    )

    query_fusion = build_hazard_memory_fusion(
        _phase10_query_fusion_config(
            query_fusion_policy,
            output_dim=queried_dim,
        ),
        query_dim=cross_run.query_dim,
        retrieval_dim=cross_run.output_dim,
    ).to(
        device=memory.device,
        dtype=memory.dtype,
    )
    query_fusion.train(
        training
    )

    return (
        query_fusion.fuse_with_run(
            cross_run
        ),
        query_fusion,
        retriever,
    )


def _phase11_fusion_module_for_run(
    source_run: HazardMemoryFusionRun,
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    output_dim: int | None = None,
    preserve_components: bool = True,
    use_bias: bool = True,
) -> HazardQueriedMemoryFusion:
    config = _phase11_fusion_config(
        policy,
        queried_dim=source_run.output_dim,
        output_dim=output_dim,
        preserve_components=preserve_components,
        use_bias=use_bias,
    )

    return build_hazard_queried_memory_fusion_for_run(
        config,
        source_run,
    )


def _complete_phase11_fusion_run(
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
    query_fusion_policy: HazardMemoryFusionPolicy = (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    ),
    preserve_components: bool = True,
    use_bias: bool = True,
    training: bool = False,
) -> tuple[
    HazardQueriedMemoryRun,
    HazardQueriedMemoryFusion,
    HazardMemoryFusionRun,
]:
    queried_dim = (
        H
        if policy == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
        else DEFAULT_RETRIEVAL_DIM
    )

    source_run, _, _ = _completed_phase10_run_for_policy(
        memory=memory,
        hazard_query=hazard_query,
        query_fusion_policy=query_fusion_policy,
        queried_dim=queried_dim,
        training=training,
    )

    module = _phase11_fusion_module_for_run(
        source_run,
        policy,
        preserve_components=preserve_components,
        use_bias=use_bias,
    )

    return (
        module.fuse_with_run(
            source_run
        ),
        module,
        source_run,
    )


def _orchestrator_for_sources(
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
    query_fusion_policy: HazardMemoryFusionPolicy = (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    ),
    preserve_components: bool = True,
    phase10_use_bias: bool = True,
    phase11_use_bias: bool = True,
    training: bool = False,
) -> tuple[
    HazardQueriedMemoryOrchestrator,
    UrbanMemory,
    HazardQueryEncoding,
]:
    if memory is None:
        memory = _urban_memory()

    if hazard_query is None:
        hazard_query = _graph_hazard_query(
            dtype=memory.dtype,
            device=memory.device,
        )

    queried_dim = (
        H
        if policy == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
        else DEFAULT_RETRIEVAL_DIM
    )

    orchestrator = (
        build_hazard_queried_memory_orchestrator_for_sources(
            cross_attention_config=_cross_config(
                output_dim=queried_dim,
            ),
            query_fusion_config=(
                _phase10_query_fusion_config(
                    query_fusion_policy,
                    output_dim=queried_dim,
                    preserve_components=preserve_components,
                    use_bias=phase10_use_bias,
                )
            ),
            memory_fusion_config=(
                _phase11_fusion_config(
                    policy,
                    queried_dim=queried_dim,
                    preserve_components=preserve_components,
                    use_bias=phase11_use_bias,
                )
            ),
            source_urban_memory=memory,
            source_hazard_query=hazard_query,
            training=training,
        )
    )

    return (
        orchestrator,
        memory,
        hazard_query,
    )


def _enable_phase11_source_gradients(
    memory: UrbanMemory,
    hazard_query: HazardQueryEncoding,
) -> None:
    memory.sequence_encoding.encoded_sequence.requires_grad_()
    hazard_query.query.requires_grad_()

    if memory.generic_pooled_memory is not None:
        memory.generic_pooled_memory.requires_grad_()


# =============================================================================
# Frozen numerical identities and aliases
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION,
        HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME,
        HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_KIND,
        HAZARD_QUERIED_MEMORY_FUSION_QUERIED_ONLY_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_RESIDUAL_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_CONCATENATE_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_BLEND_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_PARAMETER_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_SOURCE_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_ALIGNMENT_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_BASE_SOURCE_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_RETENTION_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_SNAPSHOT_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_COUNT_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_TRAINING_STATE_POLICY,
        HAZARD_QUERIED_MEMORY_FUSION_DROPOUT_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION,
        HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_NAME,
        HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_KIND,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_SOURCE_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_RUN_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_COUNT_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_ALIGNMENT_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOT_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_TRAINING_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_DEVICE_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_PARAMETER_OWNERSHIP_POLICY,
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA_POLICY,
    ),
)
def test_numerical_policy_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(
        value,
        str,
    )
    assert value.strip()


def test_stage_order_and_initial_policy_set_are_frozen() -> None:
    assert HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER == (
        "cross_attention",
        "query_fusion",
        "memory_fusion",
    )
    assert HAZARD_QUERIED_MEMORY_FUSION_INITIAL_POLICY_SET == (
        "queried_only",
        "residual_add",
        "concatenate_project",
    )
    assert (
        HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_PIPELINE
    )
    assert (
        HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_PIPELINE
    )


def test_memory_fusion_aliases_preserve_exact_identity() -> None:
    assert Phase11HazardQueriedMemoryFusion is (
        HazardQueriedMemoryFusion
    )
    assert GenericAndQueriedMemoryFusion is (
        HazardQueriedMemoryFusion
    )
    assert FinalHazardMemoryFusion is (
        HazardQueriedMemoryFusion
    )
    assert Phase11HazardQueriedMemoryFusionConfig is (
        HazardQueriedMemoryFusionConfig
    )
    assert build_phase11_hazard_queried_memory_fusion is (
        build_hazard_queried_memory_fusion
    )
    assert build_final_hazard_memory_fusion is (
        build_hazard_queried_memory_fusion
    )
    assert run_hazard_queried_memory_fusion is (
        fuse_hazard_queried_memory
    )
    assert run_hazard_queried_memory_fusion_with_run is (
        fuse_hazard_queried_memory_with_run
    )


def test_orchestrator_aliases_preserve_exact_identity() -> None:
    assert HazardQueriedMemoryPipeline is (
        HazardQueriedMemoryOrchestrator
    )
    assert HazardQueriedMemoryAssembler is (
        HazardQueriedMemoryOrchestrator
    )
    assert HazardConditionedMemoryOrchestrator is (
        HazardQueriedMemoryOrchestrator
    )
    assert HazardQueriedMemorySnapshots is (
        HazardQueriedMemoryOrchestrationSnapshots
    )
    assert HazardQueriedMemoryMetadataOverrides is (
        HazardQueriedMemoryOrchestrationMetadata
    )
    assert build_hazard_queried_memory_pipeline is (
        build_hazard_queried_memory_orchestrator
    )
    assert build_hazard_conditioned_memory_orchestrator is (
        build_hazard_queried_memory_orchestrator
    )
    assert run_hazard_queried_memory_pipeline is (
        orchestrate_hazard_queried_memory
    )
    assert run_hazard_queried_memory_pipeline_with_run is (
        orchestrate_hazard_queried_memory_with_run
    )


# =============================================================================
# Tensor-level policy helpers
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_residual_helper_matches_exact_tensor_addition(
    dtype: torch.dtype,
) -> None:
    base = torch.tensor(
        (
            (1.0, 2.0, 3.0),
            (4.0, 5.0, 6.0),
        ),
        dtype=dtype,
    )
    queried = torch.tensor(
        (
            (10.0, 20.0, 30.0),
            (40.0, 50.0, 60.0),
        ),
        dtype=dtype,
    )

    observed = residual_add_hazard_queried_memory(
        base,
        queried,
    )

    assert torch.equal(
        observed,
        base + queried,
    )


def test_residual_helper_rejects_width_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="shape",
    ):
        validate_residual_add_inputs(
            torch.zeros(2, 3),
            torch.zeros(2, 4),
        )


def test_concatenation_helper_uses_base_then_queried_order() -> None:
    base = torch.tensor(
        (
            (1.0, 2.0),
            (3.0, 4.0),
        ),
        dtype=torch.float64,
    )
    queried = torch.tensor(
        (
            (10.0, 20.0, 30.0),
            (40.0, 50.0, 60.0),
        ),
        dtype=torch.float64,
    )

    observed = concatenate_hazard_queried_memory_inputs(
        base,
        queried,
    )

    expected = torch.tensor(
        (
            (1.0, 2.0, 10.0, 20.0, 30.0),
            (3.0, 4.0, 40.0, 50.0, 60.0),
        ),
        dtype=torch.float64,
    )

    assert torch.equal(
        observed,
        expected,
    )


def test_concatenation_helper_rejects_dtype_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        validate_concatenate_inputs(
            torch.zeros(
                2,
                3,
                dtype=torch.float32,
            ),
            torch.zeros(
                2,
                4,
                dtype=torch.float64,
            ),
        )


def test_projected_memory_validator_accepts_exact_contract() -> None:
    projected = torch.zeros(
        N,
        CONCAT_OUTPUT_DIM,
        dtype=torch.float64,
    )

    validate_projected_memory(
        projected,
        node_count=N,
        output_dim=CONCAT_OUTPUT_DIM,
        expected_device=projected.device,
        expected_dtype=projected.dtype,
    )


# =============================================================================
# Phase 11 fusion configuration and architecture
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_dimension_validator_accepts_frozen_policy_contracts(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    queried_dim = (
        H
        if policy
        == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
        else DEFAULT_RETRIEVAL_DIM
    )
    base_dim = (
        None
        if policy
        == HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        else H
    )

    config = _phase11_fusion_config(
        policy,
        queried_dim=queried_dim,
    )

    validate_hazard_queried_memory_fusion_dimensions(
        config,
        queried_dim=queried_dim,
        base_dim=base_dim,
    )


def test_concatenate_project_parameter_count_is_exact() -> None:
    config = _phase11_fusion_config(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        queried_dim=DEFAULT_RETRIEVAL_DIM,
        output_dim=CONCAT_OUTPUT_DIM,
        use_bias=True,
    )

    expected = (
        CONCAT_OUTPUT_DIM
        * (H + DEFAULT_RETRIEVAL_DIM)
        + CONCAT_OUTPUT_DIM
    )

    assert (
        expected_hazard_queried_memory_fusion_parameter_count(
            config,
            queried_dim=DEFAULT_RETRIEVAL_DIM,
            base_dim=H,
        )
        == expected
    )


def test_zero_parameter_policies_have_zero_parameters() -> None:
    queried_config = _phase11_fusion_config(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        queried_dim=DEFAULT_RETRIEVAL_DIM,
    )
    residual_config = _phase11_fusion_config(
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        queried_dim=H,
    )

    assert (
        expected_hazard_queried_memory_fusion_parameter_count(
            queried_config,
            queried_dim=DEFAULT_RETRIEVAL_DIM,
            base_dim=None,
        )
        == 0
    )
    assert (
        expected_hazard_queried_memory_fusion_parameter_count(
            residual_config,
            queried_dim=H,
            base_dim=H,
        )
        == 0
    )


def test_architecture_metadata_and_fingerprint_are_deterministic() -> None:
    config = _phase11_fusion_config(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        queried_dim=DEFAULT_RETRIEVAL_DIM,
    )

    first_metadata = (
        hazard_queried_memory_fusion_architecture_metadata(
            config,
            queried_dim=DEFAULT_RETRIEVAL_DIM,
            base_dim=H,
        )
    )
    second_metadata = (
        hazard_queried_memory_fusion_architecture_metadata(
            config,
            queried_dim=DEFAULT_RETRIEVAL_DIM,
            base_dim=H,
        )
    )

    assert first_metadata == second_metadata
    assert (
        hazard_queried_memory_fusion_architecture_fingerprint(
            config,
            queried_dim=DEFAULT_RETRIEVAL_DIM,
            base_dim=H,
        )
        == hazard_queried_memory_fusion_architecture_fingerprint(
            config,
            queried_dim=DEFAULT_RETRIEVAL_DIM,
            base_dim=H,
        )
    )


# =============================================================================
# Direct Phase 11 fusion module behavior
# =============================================================================


def test_queried_only_module_has_zero_parameters_and_exact_identity() -> None:
    run, module, source_run = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    assert module.parameter_count == 0
    assert module.trainable_parameter_count == 0
    assert module.projection is None
    assert run.final_memory is (
        source_run.public_output.fused_memory
    )
    assert run.public_output.fusion_components == {}


def test_residual_module_has_zero_parameters_and_exact_sum() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
    )

    assert module.parameter_count == 0
    assert module.projection is None
    assert torch.equal(
        run.final_memory,
        run.base_memory + run.queried_memory,
    )


def test_concatenate_projection_matches_manual_linear_equation() -> None:
    source_run, _, _ = _completed_phase10_run_for_policy()

    projection = nn.Linear(
        H + DEFAULT_RETRIEVAL_DIM,
        CONCAT_OUTPUT_DIM,
        bias=True,
        dtype=source_run.dtype,
        device=source_run.device,
    )
    with torch.no_grad():
        projection.weight.copy_(
            torch.arange(
                1,
                projection.weight.numel() + 1,
                dtype=source_run.dtype,
                device=source_run.device,
            ).reshape_as(
                projection.weight
            )
            / float(
                projection.weight.numel()
            )
        )
        projection.bias.copy_(
            torch.linspace(
                -0.2,
                0.2,
                CONCAT_OUTPUT_DIM,
                dtype=source_run.dtype,
                device=source_run.device,
            )
        )

    config = _phase11_fusion_config(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        queried_dim=source_run.output_dim,
        output_dim=CONCAT_OUTPUT_DIM,
    )
    module = build_hazard_queried_memory_fusion(
        config,
        queried_dim=source_run.output_dim,
        base_dim=H,
        projection=projection,
    )
    module.eval()

    run = module.fuse_with_run(
        source_run
    )

    concatenated = torch.cat(
        (
            run.base_memory,
            run.queried_memory,
        ),
        dim=-1,
    )
    expected = torch.nn.functional.linear(
        concatenated,
        projection.weight,
        projection.bias,
    )

    assert torch.equal(
        run.public_output.fusion_components[
            "concatenated_memory"
        ],
        concatenated,
    )
    assert torch.allclose(
        run.final_memory,
        expected,
    )


def test_component_retention_can_be_disabled() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        preserve_components=False,
    )

    assert not module.preserves_components
    assert run.public_output.fusion_components == {}


def test_forward_returns_public_output_from_rich_execution() -> None:
    source_run, _, _ = _completed_phase10_run_for_policy()
    module = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    )

    output = module(
        source_run
    )

    assert isinstance(
        output,
        HazardQueriedMemoryOutput,
    )
    assert output.source_queried_memory is (
        source_run.public_output
    )


def test_functional_wrappers_match_module_methods() -> None:
    source_run, _, _ = _completed_phase10_run_for_policy()
    module = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
    )

    output = fuse_hazard_queried_memory(
        module,
        source_run,
    )
    run = fuse_hazard_queried_memory_with_run(
        module,
        source_run,
    )

    assert output.final_memory is (
        source_run.public_output.fused_memory
    )
    assert run.final_memory is (
        source_run.public_output.fused_memory
    )


def test_run_specific_builder_matches_source_runtime_and_training_state() -> None:
    source_run, _, _ = _completed_phase10_run_for_policy(
        training=True,
    )

    module = build_hazard_queried_memory_fusion_for_run(
        _phase11_fusion_config(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
            queried_dim=source_run.output_dim,
        ),
        source_run,
    )

    assert module.training
    assert module.parameter_device == source_run.device
    assert module.parameter_dtype == source_run.dtype


def test_module_rejects_source_training_state_mismatch() -> None:
    source_run, _, _ = _completed_phase10_run_for_policy(
        training=False,
    )
    module = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
    )
    module.train()

    with pytest.raises(
        ValueError,
        match="training state",
    ):
        module.fuse_with_run(
            source_run
        )


def test_module_rejects_wrong_source_queried_width() -> None:
    source_run, _, _ = _completed_phase10_run_for_policy(
        queried_dim=DEFAULT_RETRIEVAL_DIM,
    )
    module = build_hazard_queried_memory_fusion(
        _phase11_fusion_config(
            HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
            queried_dim=DEFAULT_RETRIEVAL_DIM + 1,
        ),
        queried_dim=DEFAULT_RETRIEVAL_DIM + 1,
        base_dim=H,
    )
    module.eval()

    with pytest.raises(
        ValueError,
        match="shape",
    ):
        module.fuse_with_run(
            source_run
        )


def test_concatenate_project_state_dict_round_trip() -> None:
    source_run, _, _ = _completed_phase10_run_for_policy()

    first = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    )
    second = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    )

    second.load_state_dict(
        first.state_dict()
    )

    first_output = first(
        source_run
    )
    second_output = second(
        source_run
    )

    assert torch.equal(
        first_output.final_memory,
        second_output.final_memory,
    )


def test_concatenate_project_gradients_reach_projection_and_phase10_sources() -> None:
    memory = _urban_memory(
        include_zero_history=False
    )
    query = _node_hazard_query(
        memory
    )
    _enable_phase11_source_gradients(
        memory,
        query,
    )

    source_run, _, retriever = _completed_phase10_run_for_policy(
        memory=memory,
        hazard_query=query,
        query_fusion_policy=(
            HazardMemoryFusionPolicy.PROJECTED_SUM
        ),
    )
    module = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    )

    output = module(
        source_run
    )
    output.final_memory.square().mean().backward()

    assert module.projection is not None
    assert module.projection.weight.grad is not None
    assert memory.sequence_encoding.encoded_sequence.grad is not None
    assert query.query.grad is not None
    assert all(
        parameter.grad is not None
        for parameter in retriever.parameters()
    )


def test_residual_add_gradients_reach_both_explicit_inputs() -> None:
    memory = _urban_memory(
        include_zero_history=False
    )
    query = _graph_hazard_query(
        dtype=memory.dtype,
        device=memory.device,
    )
    _enable_phase11_source_gradients(
        memory,
        query,
    )

    source_run, _, _ = _completed_phase10_run_for_policy(
        memory=memory,
        hazard_query=query,
        queried_dim=H,
    )
    module = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
    )

    output = module(
        source_run
    )
    output.final_memory.sum().backward()

    assert memory.generic_pooled_memory is not None
    assert memory.generic_pooled_memory.grad is not None
    assert memory.sequence_encoding.encoded_sequence.grad is not None


# =============================================================================
# Explicit Phase 11 fusion parameter snapshots
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_parameter_snapshot_matches_exact_module_counts(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    _, module, _ = _complete_phase11_fusion_run(
        policy
    )

    snapshot = module.build_parameter_snapshot(
        checkpoint_id="phase11-test",
        checkpoint_fingerprint="phase11-test-checkpoint",
        training_step=17,
    )

    assert snapshot.parameter_count == (
        module.parameter_count
    )
    assert snapshot.trainable_parameter_count == (
        module.trainable_parameter_count
    )
    assert snapshot.training_step == 17


def test_valid_phase11_snapshot_is_retained_in_output_provenance() -> None:
    source_run, _, _ = _completed_phase10_run_for_policy()
    module = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    )
    snapshot = module.build_parameter_snapshot()

    run = module.fuse_with_run(
        source_run,
        parameter_snapshot=snapshot,
    )

    assert run.parameter_snapshot_fingerprint == (
        snapshot.parameter_snapshot_fingerprint
    )


def test_stale_phase11_snapshot_is_rejected_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_run, _, _ = _completed_phase10_run_for_policy()
    module = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    )
    snapshot = module.build_parameter_snapshot()

    assert module.projection is not None
    with torch.no_grad():
        module.projection.weight.add_(
            1.0
        )

    called = False

    def fail_projection(
        *_: Any,
        **__: Any,
    ) -> torch.Tensor:
        nonlocal called
        called = True
        raise AssertionError(
            "projection executed before snapshot validation"
        )

    monkeypatch.setattr(
        module,
        "project_concatenated_memory",
        fail_projection,
    )

    with pytest.raises(
        ValueError,
        match="stale",
    ):
        module.fuse_with_run(
            source_run,
            parameter_snapshot=snapshot,
        )

    assert not called


# =============================================================================
# Orchestration argument records
# =============================================================================


def test_empty_orchestration_records_are_stable_singletons() -> None:
    assert (
        EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOTS
        .supplied_count
        == 0
    )
    assert not (
        EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOTS
        .has_any
    )
    assert (
        EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA
        .is_empty
    )


def test_orchestration_snapshots_report_partial_and_complete_supply() -> None:
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    all_snapshots = (
        orchestrator.build_parameter_snapshots()
    )
    partial = (
        HazardQueriedMemoryOrchestrationSnapshots(
            memory_fusion=(
                all_snapshots.memory_fusion
            )
        )
    )

    assert all_snapshots.has_all
    assert all_snapshots.supplied_count == 3
    assert partial.has_any
    assert not partial.has_all
    assert partial.supplied_count == 1


def test_orchestration_metadata_is_immutable_and_deterministic() -> None:
    metadata = HazardQueriedMemoryOrchestrationMetadata(
        cross_attention_architecture={
            "experiment": "phase11",
        },
        query_fusion_lineage={
            "fold": 2,
        },
        memory_fusion_architecture={
            "tag": "final-memory",
        },
    )

    with pytest.raises(
        TypeError,
    ):
        metadata.cross_attention_architecture[
            "new"
        ] = "value"

    assert metadata.fingerprint() == (
        metadata.fingerprint()
    )


# =============================================================================
# Orchestrator construction and interface validation
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_source_aware_builder_constructs_valid_orchestrator(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            policy
        )
    )

    assert isinstance(
        orchestrator,
        HazardQueriedMemoryOrchestrator,
    )
    assert orchestrator.device == memory.device
    assert orchestrator.dtype == memory.dtype
    assert orchestrator.query_dim == query.query_dim
    assert orchestrator.output_dim == (
        orchestrator.memory_fusion.output_dim
    )


def test_orchestrator_owns_only_three_canonical_children_and_no_direct_parameters() -> None:
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    assert tuple(
        orchestrator._modules
    ) == (
        "cross_attention",
        "query_fusion",
        "memory_fusion",
    )
    assert tuple(
        orchestrator._parameters
    ) == ()
    assert orchestrator.parameter_count == (
        orchestrator.expected_parameter_count
    )


def test_orchestrator_parameter_count_is_exact_child_sum() -> None:
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        query_fusion_policy=(
            HazardMemoryFusionPolicy.PROJECTED_SUM
        ),
    )

    expected = (
        orchestrator.cross_attention.parameter_count
        + orchestrator.query_fusion.parameter_count
        + orchestrator.memory_fusion.parameter_count
    )

    assert (
        expected_hazard_queried_memory_orchestrator_parameter_count(
            cross_attention=orchestrator.cross_attention,
            query_fusion=orchestrator.query_fusion,
            memory_fusion=orchestrator.memory_fusion,
        )
        == expected
    )
    assert orchestrator.parameter_count == expected


def test_composite_architecture_metadata_and_fingerprint_are_deterministic() -> None:
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    metadata = (
        hazard_queried_memory_orchestrator_architecture_metadata(
            cross_attention=orchestrator.cross_attention,
            query_fusion=orchestrator.query_fusion,
            memory_fusion=orchestrator.memory_fusion,
        )
    )

    assert metadata["stage_order"] == [
        "cross_attention",
        "query_fusion",
        "memory_fusion",
    ]
    assert orchestrator.architecture_metadata() == metadata
    assert orchestrator.architecture_fingerprint == (
        hazard_queried_memory_orchestrator_architecture_fingerprint(
            cross_attention=orchestrator.cross_attention,
            query_fusion=orchestrator.query_fusion,
            memory_fusion=orchestrator.memory_fusion,
        )
    )


def test_interface_validator_rejects_cross_to_query_fusion_width_mismatch() -> None:
    memory = _urban_memory()
    query = _graph_hazard_query(
        dtype=memory.dtype,
        device=memory.device,
    )

    cross = build_hazard_cross_attention(
        _cross_config(
            output_dim=DEFAULT_RETRIEVAL_DIM,
        ),
        sequence_dim=H,
    ).to(
        dtype=memory.dtype
    )
    cross.eval()

    query_fusion = build_hazard_memory_fusion(
        _phase10_query_fusion_config(
            HazardMemoryFusionPolicy.RETRIEVED_ONLY,
            output_dim=DEFAULT_RETRIEVAL_DIM - 1,
        ),
        query_dim=Q,
        retrieval_dim=DEFAULT_RETRIEVAL_DIM - 1,
    ).to(
        dtype=memory.dtype
    )
    query_fusion.eval()

    memory_fusion = build_hazard_queried_memory_fusion(
        _phase11_fusion_config(
            HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
            queried_dim=DEFAULT_RETRIEVAL_DIM - 1,
        ),
        queried_dim=DEFAULT_RETRIEVAL_DIM - 1,
        base_dim=H,
    )
    memory_fusion.eval()

    with pytest.raises(
        ValueError,
        match="retrieval_dim",
    ):
        validate_hazard_queried_memory_module_interfaces(
            cross_attention=cross,
            query_fusion=query_fusion,
            memory_fusion=memory_fusion,
        )


def test_orchestrator_rejects_child_training_state_mismatch() -> None:
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    orchestrator.query_fusion.train()

    with pytest.raises(
        ValueError,
        match="train/eval",
    ):
        orchestrator.validate_configuration()


def test_recursive_eval_keeps_all_children_synchronized() -> None:
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        training=True,
    )

    orchestrator.eval()

    assert not orchestrator.training
    assert not orchestrator.cross_attention.training
    assert not orchestrator.query_fusion.training
    assert not orchestrator.memory_fusion.training


def test_source_validation_rejects_wrong_query_width() -> None:
    memory = _urban_memory()
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        memory=memory,
    )
    wrong_query = _graph_hazard_query(
        dtype=memory.dtype,
        device=memory.device,
        query_values=torch.zeros(
            G,
            Q + 1,
            dtype=memory.dtype,
            device=memory.device,
        ),
    )

    with pytest.raises(
        ValueError,
        match="query_dim",
    ):
        orchestrator.validate_sources(
            memory,
            wrong_query,
        )


def test_source_validation_rejects_wrong_memory_dtype() -> None:
    float64_memory = _urban_memory(
        dtype=torch.float64
    )
    float64_query = _graph_hazard_query(
        dtype=torch.float64
    )
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        memory=float64_memory,
        hazard_query=float64_query,
    )

    float32_memory = _urban_memory(
        dtype=torch.float32
    )
    float32_query = _graph_hazard_query(
        dtype=torch.float32
    )

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        orchestrator.validate_sources(
            float32_memory,
            float32_query,
        )


# =============================================================================
# Complete orchestration behavior and exact source retention
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
@pytest.mark.parametrize(
    "query_scope",
    (
        HazardQueryAlignmentScope.GRAPH_BROADCAST,
        HazardQueryAlignmentScope.NODE,
    ),
)
def test_complete_orchestration_supports_all_frozen_policies_and_query_scopes(
    policy: HazardQueriedMemoryFusionPolicy,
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
    orchestrator, _, _ = _orchestrator_for_sources(
        policy,
        memory=memory,
        hazard_query=query,
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )

    assert run.source_urban_memory is memory
    assert run.source_hazard_query is query
    assert (
        run.execution_metadata.query_alignment_scope
        is query_scope
    )
    assert run.output_dim == orchestrator.output_dim


def test_orchestrator_executes_each_stage_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        )
    )

    counts = {
        "cross_attention": 0,
        "query_fusion": 0,
        "memory_fusion": 0,
    }

    original_cross = (
        orchestrator.cross_attention.retrieve_with_run
    )
    original_query_fusion = (
        orchestrator.query_fusion.fuse_with_run
    )
    original_memory_fusion = (
        orchestrator.memory_fusion.fuse_with_run
    )

    def counted_cross(
        *args: Any,
        **kwargs: Any,
    ) -> HazardCrossAttentionRun:
        counts["cross_attention"] += 1
        return original_cross(
            *args,
            **kwargs,
        )

    def counted_query_fusion(
        *args: Any,
        **kwargs: Any,
    ) -> HazardMemoryFusionRun:
        counts["query_fusion"] += 1
        return original_query_fusion(
            *args,
            **kwargs,
        )

    def counted_memory_fusion(
        *args: Any,
        **kwargs: Any,
    ) -> HazardQueriedMemoryRun:
        counts["memory_fusion"] += 1
        return original_memory_fusion(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        orchestrator.cross_attention,
        "retrieve_with_run",
        counted_cross,
    )
    monkeypatch.setattr(
        orchestrator.query_fusion,
        "fuse_with_run",
        counted_query_fusion,
    )
    monkeypatch.setattr(
        orchestrator.memory_fusion,
        "fuse_with_run",
        counted_memory_fusion,
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )

    assert counts == {
        "cross_attention": 1,
        "query_fusion": 1,
        "memory_fusion": 1,
    }
    assert run.source_urban_memory is memory


def test_forward_returns_public_output_and_retains_exact_source_chain() -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        )
    )

    output = orchestrator(
        memory,
        query,
    )

    assert isinstance(
        output,
        HazardQueriedMemoryOutput,
    )
    assert output.source_urban_memory is memory
    assert output.source_hazard_query is query
    assert output.final_memory is (
        output.source_queried_memory.fused_memory
    )


def test_orchestration_functional_wrappers_match_public_methods() -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        )
    )

    output = orchestrate_hazard_queried_memory(
        orchestrator,
        memory,
        query,
    )
    run = orchestrate_hazard_queried_memory_with_run(
        orchestrator,
        memory,
        query,
    )

    assert output.source_urban_memory is memory
    assert run.source_urban_memory is memory
    assert run.final_memory is (
        run.queried_memory
    )


def test_custom_metadata_reaches_each_stage_provenance() -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        )
    )
    metadata = HazardQueriedMemoryOrchestrationMetadata(
        cross_attention_architecture={
            "cross_tag": "retrieval",
        },
        query_fusion_architecture={
            "query_tag": "phase10",
        },
        memory_fusion_architecture={
            "memory_tag": "phase11",
        },
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
        metadata=metadata,
    )

    cross_architecture = (
        run.source_cross_attention_run
        .public_output
        .computation_provenance
        .architecture
        .architecture_metadata
    )
    query_architecture = (
        run.source_query_fusion_run
        .public_output
        .computation_provenance
        .architecture
        .architecture_metadata
    )
    memory_architecture = (
        run.public_output
        .computation_provenance
        .architecture
        .architecture_metadata
    )

    assert cross_architecture["cross_tag"] == "retrieval"
    assert query_architecture["query_tag"] == "phase10"
    assert memory_architecture["memory_tag"] == "phase11"


def test_complete_orchestration_all_zero_queried_only_is_exact_zero() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    orchestrator, _, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
            memory=memory,
        )
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )

    assert (
        run.source_cross_attention_run
        .execution_metadata
        .execution_path
        is HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert torch.equal(
        run.final_memory,
        torch.zeros_like(
            run.final_memory
        ),
    )


def test_complete_orchestration_all_zero_residual_is_exact_zero() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    orchestrator, _, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
            memory=memory,
        )
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )

    assert torch.equal(
        run.base_memory,
        torch.zeros_like(
            run.base_memory
        ),
    )
    assert torch.equal(
        run.queried_memory,
        torch.zeros_like(
            run.queried_memory
        ),
    )
    assert torch.equal(
        run.final_memory,
        torch.zeros_like(
            run.final_memory
        ),
    )


def test_all_zero_concatenate_projection_exposes_explicit_bias_effect() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    orchestrator, _, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
            memory=memory,
        )
    )

    projection = (
        orchestrator.memory_fusion.projection
    )
    assert projection is not None

    with torch.no_grad():
        projection.weight.zero_()
        projection.bias.fill_(
            0.25
        )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )

    assert torch.equal(
        run.final_memory,
        torch.full_like(
            run.final_memory,
            0.25,
        ),
    )


def test_queried_only_supports_sequence_only_urban_memory() -> None:
    memory = _urban_memory(
        with_generic_pooling=False
    )
    query = _graph_hazard_query(
        dtype=memory.dtype,
        device=memory.device,
    )
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        memory=memory,
        hazard_query=query,
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )

    assert run.base_memory is None
    assert run.base_dim is None
    assert run.final_memory is run.queried_memory


def test_orchestrator_state_dict_round_trip_preserves_outputs() -> None:
    first, memory, query = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        query_fusion_policy=(
            HazardMemoryFusionPolicy.PROJECTED_SUM
        ),
    )
    second, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        memory=memory,
        hazard_query=query,
        query_fusion_policy=(
            HazardMemoryFusionPolicy.PROJECTED_SUM
        ),
    )

    second.load_state_dict(
        first.state_dict()
    )

    first_output = first(
        memory,
        query,
    )
    second_output = second(
        memory,
        query,
    )

    assert torch.equal(
        first_output.final_memory,
        second_output.final_memory,
    )


def test_end_to_end_gradients_reach_all_parameterized_stages_and_sources() -> None:
    memory = _urban_memory(
        include_zero_history=False
    )
    query = _node_hazard_query(
        memory
    )
    _enable_phase11_source_gradients(
        memory,
        query,
    )

    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        memory=memory,
        hazard_query=query,
        query_fusion_policy=(
            HazardMemoryFusionPolicy.PROJECTED_SUM
        ),
    )

    output = orchestrator(
        memory,
        query,
    )
    output.final_memory.square().mean().backward()

    assert memory.sequence_encoding.encoded_sequence.grad is not None
    assert query.query.grad is not None
    assert all(
        parameter.grad is not None
        for parameter in orchestrator.cross_attention.parameters()
    )
    assert all(
        parameter.grad is not None
        for parameter in orchestrator.query_fusion.parameters()
    )
    assert all(
        parameter.grad is not None
        for parameter in orchestrator.memory_fusion.parameters()
    )


# =============================================================================
# Orchestration snapshots and validation-before-execution
# =============================================================================


def test_complete_snapshot_bundle_is_retained_by_all_three_runs() -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
            query_fusion_policy=(
                HazardMemoryFusionPolicy.PROJECTED_SUM
            ),
        )
    )
    snapshots = (
        orchestrator.build_parameter_snapshots(
            checkpoint_id="phase11-orchestrator",
            checkpoint_fingerprint="phase11-orchestrator-checkpoint",
            training_step=21,
        )
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
        snapshots=snapshots,
    )

    assert run.parameter_snapshot_fingerprint == (
        snapshots.memory_fusion
        .parameter_snapshot_fingerprint
    )
    assert (
        run.source_query_fusion_run
        .parameter_snapshot_fingerprint
        == snapshots.query_fusion
        .parameter_snapshot_fingerprint
    )
    assert (
        run.source_cross_attention_run
        .parameter_snapshot_fingerprint
        == snapshots.cross_attention
        .parameter_snapshot_fingerprint
    )


def test_stale_memory_fusion_snapshot_rejects_before_cross_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        )
    )
    snapshots = (
        orchestrator.build_parameter_snapshots()
    )

    projection = orchestrator.memory_fusion.projection
    assert projection is not None
    with torch.no_grad():
        projection.weight.add_(
            1.0
        )

    called = False

    def fail_cross_attention(
        *_: Any,
        **__: Any,
    ) -> HazardCrossAttentionRun:
        nonlocal called
        called = True
        raise AssertionError(
            "cross-attention executed before all snapshots were validated"
        )

    monkeypatch.setattr(
        orchestrator.cross_attention,
        "retrieve_with_run",
        fail_cross_attention,
    )

    with pytest.raises(
        ValueError,
        match="stale",
    ):
        orchestrator.orchestrate_with_run(
            memory,
            query,
            snapshots=snapshots,
        )

    assert not called


def test_partial_snapshot_bundle_is_allowed() -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        )
    )
    full = orchestrator.build_parameter_snapshots()
    partial = HazardQueriedMemoryOrchestrationSnapshots(
        memory_fusion=full.memory_fusion,
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
        snapshots=partial,
    )

    assert run.parameter_snapshot_fingerprint == (
        partial.memory_fusion
        .parameter_snapshot_fingerprint
    )
    assert (
        run.source_cross_attention_run
        .parameter_snapshot_fingerprint
        is None
    )


# =============================================================================
# CPU dtype coverage and optional CUDA end-to-end coverage
# =============================================================================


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
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_complete_orchestration_cpu_dtype_contract(
    dtype: torch.dtype,
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    memory = _urban_memory(
        dtype=dtype
    )
    query = _graph_hazard_query(
        dtype=dtype
    )
    orchestrator, _, _ = _orchestrator_for_sources(
        policy,
        memory=memory,
        hazard_query=query,
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )

    assert run.device.type == "cpu"
    assert run.dtype == dtype
    assert run.final_memory.dtype == dtype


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
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_complete_orchestration_on_cuda(
    dtype: torch.dtype,
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    memory = _urban_memory(
        dtype=dtype,
        device="cuda",
    )
    query = _graph_hazard_query(
        dtype=dtype,
        device="cuda",
    )
    orchestrator, _, _ = _orchestrator_for_sources(
        policy,
        memory=memory,
        hazard_query=query,
    )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )

    assert run.device.type == "cuda"
    assert run.dtype == dtype
    assert run.final_memory.device == memory.device


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_cuda_end_to_end_gradients_reach_all_parameterized_stages() -> None:
    memory = _urban_memory(
        include_zero_history=False,
        dtype=torch.float64,
        device="cuda",
    )
    query = _node_hazard_query(
        memory
    )
    _enable_phase11_source_gradients(
        memory,
        query,
    )

    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        memory=memory,
        hazard_query=query,
        query_fusion_policy=(
            HazardMemoryFusionPolicy.PROJECTED_SUM
        ),
    )

    output = orchestrator(
        memory,
        query,
    )
    output.final_memory.square().mean().backward()

    assert memory.sequence_encoding.encoded_sequence.grad is not None
    assert query.query.grad is not None
    assert all(
        parameter.grad is not None
        for parameter in orchestrator.parameters()
    )


# =============================================================================
# Local module surface sanity
# =============================================================================


@pytest.mark.parametrize(
    "module",
    (
        memory_fusion_module,
        orchestrator_module,
    ),
)
def test_numerical_modules_have_unique_public_exports(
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
        hasattr(
            module,
            name,
        )
        for name in module.__all__
    )


def test_public_numerical_predicates_identify_canonical_modules() -> None:
    orchestrator, _, _ = _orchestrator_for_sources(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    assert is_hazard_queried_memory_orchestrator(
        orchestrator
    )
    assert is_hazard_queried_memory_fusion(
        orchestrator.memory_fusion
    )
