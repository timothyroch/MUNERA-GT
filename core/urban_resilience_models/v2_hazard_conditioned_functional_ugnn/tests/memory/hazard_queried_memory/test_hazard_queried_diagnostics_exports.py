"""
Combined Phase 11 diagnostics and package-export tests.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    hazard_queried_memory/
                        test_hazard_queried_diagnostics_exports.py

Modules and package surfaces under test:
    memory/hazard_queried_memory/diagnostics.py
    memory/hazard_queried_memory/__init__.py
    memory/__init__.py

The suite consumes genuine completed Phase 10 and Phase 11 runs. It verifies:

- detached, tensor-free, deterministic diagnostic records;
- policy-specific Phase 11 arithmetic diagnostics;
- exact completed source-chain and lineage references;
- zero-history, retained-component, norm, and non-finite summaries;
- explicit snapshot availability without implicit parameter hashing;
- complete three-stage retrieval/query-fusion/memory-fusion bundles;
- incompatibility rejection for wrong modules, states, and architectures;
- absence of retrieval, fusion, projection, alignment, and orchestrator reruns;
- Phase 11 package re-exports by exact object identity;
- the complete root ``memory`` façade and its collision-authority audit;
- CPU float32/float64 and optional CUDA diagnostic execution.

Diagnostics are descriptive model-internal summaries. These tests do not treat
attention weights, norms, or memory deltas as causal effects, calibrated
uncertainty, or faithful raw-feature explanations.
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
# Phase 11 diagnostics and package-surface imports
# =============================================================================


import json

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory as memory_package
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory as phase11_package
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.diagnostics as phase11_diagnostics_module

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.diagnostics import (
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ALIGNMENT_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPLETED_RUN_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPONENT_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_CONCATENATION_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_DELTA_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PARAMETER_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PROJECTION_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_QUERIED_ONLY_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_RESIDUAL_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SNAPSHOT_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SOURCE_CHAIN_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_TENSOR_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ZERO_HISTORY_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION,
    HazardQueriedMemoryDiagnosticReport,
    HazardQueriedMemoryDiagnostics,
    HazardQueriedMemoryFusionDiagnosticReport,
    HazardQueriedMemoryFusionDiagnostics,
    Phase11HazardMemoryDiagnostics,
    collect_hazard_queried_memory_diagnostics,
    collect_hazard_queried_memory_fusion_diagnostics,
    compute_hazard_queried_memory_diagnostics,
    compute_hazard_queried_memory_fusion_diagnostics,
    diagnose_hazard_queried_memory,
    diagnose_hazard_queried_memory_fusion,
    diagnose_hazard_queried_memory_fusion_run,
    diagnose_hazard_queried_memory_run,
    validate_hazard_queried_memory_diagnostics_compatibility,
    validate_hazard_queried_memory_fusion_diagnostics_compatibility,
    validate_phase11_diagnostics_compatibility,
    validate_phase11_fusion_diagnostics_compatibility,
)


# =============================================================================
# Local diagnostic inspection helpers
# =============================================================================


def _assert_no_tensors(
    value: Any,
) -> None:
    if isinstance(
        value,
        torch.Tensor,
    ):
        raise AssertionError(
            "Diagnostic payload unexpectedly retained a tensor."
        )

    if isinstance(
        value,
        dict,
    ):
        for key, child in value.items():
            _assert_no_tensors(
                key
            )
            _assert_no_tensors(
                child
            )
    elif isinstance(
        value,
        (
            tuple,
            list,
            set,
            frozenset,
        ),
    ):
        for child in value:
            _assert_no_tensors(
                child
            )


def _complete_diagnostic_fixture(
    policy: HazardQueriedMemoryFusionPolicy,
    *,
    preserve_components: bool = True,
    query_fusion_policy: HazardMemoryFusionPolicy = (
        HazardMemoryFusionPolicy.RETRIEVED_ONLY
    ),
    training: bool = False,
    memory: UrbanMemory | None = None,
    hazard_query: HazardQueryEncoding | None = None,
) -> tuple[
    HazardQueriedMemoryDiagnostics,
    HazardQueriedMemoryOrchestrator,
    HazardQueriedMemoryRun,
    UrbanMemory,
    HazardQueryEncoding,
]:
    orchestrator, source_memory, source_query = (
        _orchestrator_for_sources(
            policy,
            memory=memory,
            hazard_query=hazard_query,
            query_fusion_policy=query_fusion_policy,
            preserve_components=preserve_components,
            training=training,
        )
    )
    run = orchestrator.orchestrate_with_run(
        source_memory,
        source_query,
    )
    diagnostics = (
        compute_hazard_queried_memory_diagnostics(
            orchestrator,
            run,
        )
    )

    return (
        diagnostics,
        orchestrator,
        run,
        source_memory,
        source_query,
    )


# =============================================================================
# Frozen identities, aliases, and serialization
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION,
        HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION,
        HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPLETED_RUN_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_TENSOR_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ALIGNMENT_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPONENT_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_QUERIED_ONLY_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_RESIDUAL_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_CONCATENATION_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PROJECTION_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_DELTA_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ZERO_HISTORY_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PARAMETER_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SOURCE_CHAIN_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SNAPSHOT_POLICY,
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    ),
)
def test_phase11_diagnostic_identity_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(
        value,
        str,
    )
    assert value.strip()


def test_phase11_diagnostic_record_aliases_are_exact() -> None:
    assert HazardQueriedMemoryFusionDiagnosticReport is (
        HazardQueriedMemoryFusionDiagnostics
    )
    assert HazardQueriedMemoryDiagnosticReport is (
        HazardQueriedMemoryDiagnostics
    )
    assert Phase11HazardMemoryDiagnostics is (
        HazardQueriedMemoryDiagnostics
    )


def test_phase11_diagnostic_computation_aliases_are_exact() -> None:
    assert collect_hazard_queried_memory_fusion_diagnostics is (
        compute_hazard_queried_memory_fusion_diagnostics
    )
    assert diagnose_hazard_queried_memory_fusion is (
        compute_hazard_queried_memory_fusion_diagnostics
    )
    assert diagnose_hazard_queried_memory_fusion_run is (
        compute_hazard_queried_memory_fusion_diagnostics
    )
    assert collect_hazard_queried_memory_diagnostics is (
        compute_hazard_queried_memory_diagnostics
    )
    assert diagnose_hazard_queried_memory is (
        compute_hazard_queried_memory_diagnostics
    )
    assert diagnose_hazard_queried_memory_run is (
        compute_hazard_queried_memory_diagnostics
    )


def test_phase11_diagnostic_compatibility_aliases_are_exact() -> None:
    assert validate_phase11_fusion_diagnostics_compatibility is (
        validate_hazard_queried_memory_fusion_diagnostics_compatibility
    )
    assert validate_phase11_diagnostics_compatibility is (
        validate_hazard_queried_memory_diagnostics_compatibility
    )


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_phase11_fusion_diagnostics_are_tensor_free_serializable_and_deterministic(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    run, module, _ = _complete_phase11_fusion_run(
        policy
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )
    payload = record.semantic_dict()

    _assert_no_tensors(
        payload
    )
    serialized = json.dumps(
        payload,
        sort_keys=True,
        allow_nan=False,
    )

    assert serialized
    assert record.fingerprint() == (
        record.fingerprint()
    )


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_complete_phase11_diagnostics_are_tensor_free_serializable_and_deterministic(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    (
        record,
        _,
        _,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        policy
    )

    payload = record.semantic_dict()
    _assert_no_tensors(
        payload
    )

    assert json.dumps(
        payload,
        sort_keys=True,
        allow_nan=False,
    )
    assert record.fingerprint() == (
        record.fingerprint()
    )


def test_phase11_fusion_diagnostic_is_frozen_and_replace_revalidates() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )
    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    with pytest.raises(
        FrozenInstanceError,
    ):
        record.training = True  # type: ignore[misc]

    with pytest.raises(
        ValueError,
        match="exact queried-memory",
    ):
        record.replace(
            queried_only_identity_reused=False
        )

    with pytest.raises(
        ValueError,
        match="exact-zero comparable delta",
    ):
        record.replace(
            maximum_comparable_delta_norm=1.0
        )


def test_complete_phase11_diagnostic_is_frozen_and_replace_revalidates() -> None:
    (
        record,
        _,
        _,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    with pytest.raises(
        FrozenInstanceError,
    ):
        record.parameter_snapshot_count = 2  # type: ignore[misc]

    with pytest.raises(
        ValueError,
        match="exact completed source chain",
    ):
        record.replace(
            exact_source_chain_preserved=False
        )

    with pytest.raises(
        ValueError,
        match="stage_order",
    ):
        record.replace(
            stage_order=(
                "memory_fusion",
                "query_fusion",
                "cross_attention",
            )
        )


# =============================================================================
# Policy-specific Phase 11 fusion diagnostics
# =============================================================================


def test_queried_only_diagnostics_report_exact_identity_and_zero_delta() -> None:
    run, module, source_run = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert record.fusion_policy is (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )
    assert record.execution_path is (
        HazardQueriedMemoryExecutionPath.QUERIED_ONLY
    )
    assert not record.memory_fusion_executed
    assert not record.base_memory_consumed
    assert record.queried_only_identity_reused
    assert run.final_memory is (
        source_run.public_output.fused_memory
    )
    assert record.comparable_delta_available
    assert record.maximum_comparable_delta_norm == 0.0
    assert (
        record.maximum_zero_history_comparable_delta_magnitude
        == 0.0
    )
    assert record.retained_component_count == 0


def test_queried_only_diagnostics_report_present_but_unconsumed_base_memory() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert record.generic_pooling_present
    assert record.includes_base_memory
    assert not record.base_memory_consumed
    assert record.base_dim == H
    assert record.mean_base_memory_norm is not None


def test_queried_only_diagnostics_support_sequence_only_memory() -> None:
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

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            orchestrator.memory_fusion,
            run,
        )
    )

    assert not record.generic_pooling_present
    assert not record.includes_base_memory
    assert record.base_memory_source is (
        HazardQueriedMemoryBaseSource.NONE
    )
    assert record.base_dim is None
    assert record.nonfinite_base_memory_count is None
    assert (
        record.maximum_zero_history_base_memory_magnitude
        is None
    )


def test_residual_diagnostics_verify_exact_equation_and_delta_equals_base() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert record.fusion_policy is (
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
    )
    assert record.memory_fusion_executed
    assert record.base_memory_consumed
    assert record.residual_addition_executed
    assert record.residual_equation_exact is True
    assert record.comparable_delta_available
    assert run.base_memory is not None

    # The forward residual equation is the authoritative exact operation:
    #
    #     final_memory = queried_memory + base_memory
    #
    # Recomputing the same addition is deterministic and should preserve exact
    # tensor equality.
    reconstructed_final = (
        run.queried_memory
        + run.base_memory
    )
    assert torch.equal(
        run.final_memory,
        reconstructed_final,
    )

    # Recovering the base through subtraction is mathematically equivalent,
    # but floating-point subtraction is not guaranteed to invert addition
    # bit-for-bit. Use a strict machine-precision-scaled tolerance rather than
    # torch.equal().
    expected_delta = (
        run.final_memory
        - run.queried_memory
    )
    floating_point = torch.finfo(
        expected_delta.dtype
    )
    scale = max(
        1.0,
        float(
            run.base_memory
            .detach()
            .abs()
            .max()
            .item()
        ),
    )
    absolute_tolerance = (
        8.0
        * floating_point.eps
        * scale
    )

    torch.testing.assert_close(
        expected_delta,
        run.base_memory,
        rtol=8.0 * floating_point.eps,
        atol=absolute_tolerance,
    )

    # Diagnostics summarize the actually computed comparable delta, so their
    # expected norms should be derived from that tensor rather than from the
    # mathematically equivalent base tensor.
    expected_norms = torch.linalg.vector_norm(
        expected_delta.detach(),
        dim=-1,
    )
    assert record.mean_comparable_delta_norm == pytest.approx(
        float(
            expected_norms.mean().item()
        )
    )
    assert record.maximum_comparable_delta_norm == pytest.approx(
        float(
            expected_norms.max().item()
        )
    )


def test_residual_diagnostics_report_retained_input_components() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        preserve_components=True,
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert record.retained_component_names == (
        "base_memory",
        "queried_memory",
    )
    assert record.base_memory_component_available
    assert record.queried_memory_component_available
    assert not record.concatenated_memory_component_available
    assert not record.projected_memory_component_available


def test_concat_diagnostics_verify_order_and_projected_identity() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        preserve_components=True,
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert record.fusion_policy is (
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    assert record.memory_fusion_executed
    assert record.base_memory_consumed
    assert record.concatenation_executed
    assert record.projection_executed
    assert record.concatenation_order_exact is True
    assert record.projected_memory_identity_reused is True
    assert record.retained_component_names == (
        "concatenated_memory",
        "projected_memory",
    )
    assert record.concatenated_dim == (
        H + DEFAULT_RETRIEVAL_DIM
    )


def test_concat_diagnostics_do_not_claim_comparable_delta_when_widths_differ() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    assert run.output_dim != run.queried_dim

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert not record.comparable_delta_available
    assert record.nonfinite_comparable_delta_count is None
    assert record.mean_comparable_delta_norm is None
    assert record.maximum_comparable_delta_norm is None


def test_concat_diagnostics_allow_missing_retained_components_without_reconstruction() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        preserve_components=False,
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert record.retained_component_count == 0
    assert record.retained_component_names == ()
    assert not record.concatenated_memory_component_available
    assert not record.projected_memory_component_available
    assert record.concatenation_order_exact is None
    assert record.projected_memory_identity_reused is None


# =============================================================================
# Norm, non-finite, zero-history, and provenance summaries
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_phase11_diagnostics_match_completed_tensor_norms(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    run, module, _ = _complete_phase11_fusion_run(
        policy
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    queried_norms = torch.linalg.vector_norm(
        run.queried_memory.detach(),
        dim=-1,
    )
    final_norms = torch.linalg.vector_norm(
        run.final_memory.detach(),
        dim=-1,
    )

    assert record.mean_queried_memory_norm == pytest.approx(
        float(
            queried_norms.mean().item()
        )
    )
    assert record.maximum_queried_memory_norm == pytest.approx(
        float(
            queried_norms.max().item()
        )
    )
    assert record.mean_final_memory_norm == pytest.approx(
        float(
            final_norms.mean().item()
        )
    )
    assert record.maximum_final_memory_norm == pytest.approx(
        float(
            final_norms.max().item()
        )
    )


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_phase11_diagnostics_report_no_nonfinite_values_for_valid_runs(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    run, module, _ = _complete_phase11_fusion_run(
        policy
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert record.nonfinite_queried_memory_count == 0
    assert record.nonfinite_final_memory_count == 0
    if record.generic_pooling_present:
        assert record.nonfinite_base_memory_count == 0


def test_zero_history_queried_only_diagnostics_report_exact_zero_final_rows() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    (
        record,
        _,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        memory=memory,
    )

    assert torch.equal(
        run.final_memory,
        torch.zeros_like(
            run.final_memory
        ),
    )
    assert (
        record.memory_fusion
        .maximum_zero_history_queried_memory_magnitude
        == 0.0
    )
    assert (
        record.memory_fusion
        .maximum_zero_history_final_memory_magnitude
        == 0.0
    )


def test_zero_history_concat_diagnostics_expose_projection_bias_effect() -> None:
    memory = _urban_memory(
        all_zero=True
    )
    orchestrator, _, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
            memory=memory,
        )
    )

    projection = orchestrator.memory_fusion.projection
    assert projection is not None

    with torch.no_grad():
        projection.weight.zero_()
        assert projection.bias is not None
        projection.bias.fill_(
            0.375
        )

    run = orchestrator.orchestrate_with_run(
        memory,
        query,
    )
    record = compute_hazard_queried_memory_diagnostics(
        orchestrator,
        run,
    )

    assert (
        record.memory_fusion
        .maximum_zero_history_queried_memory_magnitude
        == 0.0
    )
    assert (
        record.memory_fusion
        .maximum_zero_history_final_memory_magnitude
        == pytest.approx(
            0.375
        )
    )


def test_phase11_fusion_diagnostics_preserve_alignment_and_lineage_fingerprints() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert record.query_alignment_fingerprint == (
        query_alignment_fingerprint_from_completed_run(
            run.source_query_fusion_run
        )
    )
    assert record.retrieval_architecture_fingerprint == (
        run.source_cross_attention_run
        .architecture_fingerprint
    )
    assert record.retrieval_run_lineage_fingerprint == (
        run.source_cross_attention_run
        .lineage_fingerprint()
    )
    assert record.query_fusion_architecture_fingerprint == (
        run.source_query_fusion_run
        .architecture_fingerprint
    )
    assert record.query_fusion_run_lineage_fingerprint == (
        run.source_query_fusion_run
        .lineage_fingerprint()
    )
    assert record.architecture_fingerprint == (
        run.architecture_fingerprint
    )
    assert record.computation_lineage_fingerprint == (
        run.computation_lineage_fingerprint
    )
    assert record.run_lineage_fingerprint == (
        run.lineage_fingerprint()
    )


# =============================================================================
# Complete three-stage diagnostic bundles
# =============================================================================


@pytest.mark.parametrize(
    "policy",
    (
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    ),
)
def test_complete_diagnostics_link_all_three_stages(
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    (
        record,
        orchestrator,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        policy
    )

    assert record.stage_order == (
        "cross_attention",
        "query_fusion",
        "memory_fusion",
    )
    assert record.retrieval.node_count == (
        run.node_count
    )
    assert record.query_fusion.node_count == (
        run.node_count
    )
    assert record.memory_fusion.node_count == (
        run.node_count
    )
    assert record.memory_fusion.queried_dim == (
        record.query_fusion.output_dim
    )
    assert record.query_fusion.retrieval_dim == (
        record.retrieval.output_dim
    )
    assert record.orchestrator_parameter_count == (
        orchestrator.parameter_count
    )
    assert record.final_run_lineage_fingerprint == (
        run.lineage_fingerprint()
    )
    assert record.exact_source_chain_preserved


def test_complete_diagnostics_without_snapshots_report_zero_snapshot_count() -> None:
    (
        record,
        _,
        _,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    assert record.parameter_snapshot_count == 0
    assert not record.any_parameter_snapshot_available
    assert not record.all_parameter_snapshots_available
    assert not record.includes_any_snapshot
    assert not record.includes_all_snapshots


def test_complete_diagnostics_report_all_explicit_snapshots() -> None:
    orchestrator, memory, query = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
            query_fusion_policy=(
                HazardMemoryFusionPolicy.PROJECTED_SUM
            ),
        )
    )
    snapshots = orchestrator.build_parameter_snapshots(
        checkpoint_id="phase11-diagnostics",
        checkpoint_fingerprint="phase11-diagnostics-checkpoint",
        training_step=31,
    )
    run = orchestrator.orchestrate_with_run(
        memory,
        query,
        snapshots=snapshots,
    )

    record = compute_hazard_queried_memory_diagnostics(
        orchestrator,
        run,
    )

    assert record.parameter_snapshot_count == 3
    assert record.any_parameter_snapshot_available
    assert record.all_parameter_snapshots_available
    assert record.includes_any_snapshot
    assert record.includes_all_snapshots
    assert record.retrieval.parameter_snapshot_available
    assert record.query_fusion.parameter_snapshot_available
    assert record.memory_fusion.parameter_snapshot_available


def test_complete_diagnostics_report_partial_snapshot_bundle() -> None:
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

    record = compute_hazard_queried_memory_diagnostics(
        orchestrator,
        run,
    )

    assert record.parameter_snapshot_count == 1
    assert record.any_parameter_snapshot_available
    assert not record.all_parameter_snapshots_available
    assert not record.retrieval.parameter_snapshot_available
    assert not record.query_fusion.parameter_snapshot_available
    assert record.memory_fusion.parameter_snapshot_available


# =============================================================================
# Compatibility rejection
# =============================================================================


def test_fusion_diagnostics_reject_wrong_phase11_policy_module() -> None:
    run, _, source_run = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )
    wrong_module = _phase11_fusion_module_for_run(
        source_run,
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
    )

    with pytest.raises(
        ValueError,
        match="architecture",
    ):
        compute_hazard_queried_memory_fusion_diagnostics(
            wrong_module,
            run,
        )


def test_fusion_diagnostics_reject_training_state_mismatch() -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        training=False,
    )
    module.train()

    with pytest.raises(
        ValueError,
        match="training state",
    ):
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )


def test_complete_diagnostics_reject_wrong_orchestrator_architecture() -> None:
    (
        _,
        _,
        run,
        memory,
        query,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    )
    wrong_orchestrator, _, _ = (
        _orchestrator_for_sources(
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
            memory=memory,
            hazard_query=query,
        )
    )

    with pytest.raises(
        ValueError,
    ):
        compute_hazard_queried_memory_diagnostics(
            wrong_orchestrator,
            run,
        )


def test_complete_diagnostics_reject_orchestrator_training_state_mismatch() -> None:
    (
        _,
        orchestrator,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        training=False,
    )
    orchestrator.train()

    with pytest.raises(
        ValueError,
        match="training",
    ):
        compute_hazard_queried_memory_diagnostics(
            orchestrator,
            run,
        )


# =============================================================================
# Strict no-reexecution and no-mutation guarantees
# =============================================================================


def test_phase11_fusion_diagnostics_do_not_reexecute_numerical_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, module, _ = _complete_phase11_fusion_run(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    def fail(
        *_: Any,
        **__: Any,
    ) -> Any:
        raise AssertionError(
            "A numerical Phase 11 stage was reexecuted."
        )

    monkeypatch.setattr(
        module,
        "forward",
        fail,
    )
    monkeypatch.setattr(
        module,
        "fuse_with_run",
        fail,
    )
    monkeypatch.setattr(
        module,
        "project_concatenated_memory",
        fail,
    )

    record = (
        compute_hazard_queried_memory_fusion_diagnostics(
            module,
            run,
        )
    )

    assert isinstance(
        record,
        HazardQueriedMemoryFusionDiagnostics,
    )


def test_complete_diagnostics_do_not_reexecute_any_pipeline_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        _,
        orchestrator,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    def fail(
        *_: Any,
        **__: Any,
    ) -> Any:
        raise AssertionError(
            "A completed pipeline stage was reexecuted."
        )

    monkeypatch.setattr(
        orchestrator,
        "forward",
        fail,
    )
    monkeypatch.setattr(
        orchestrator,
        "orchestrate_with_run",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.cross_attention,
        "forward",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.cross_attention,
        "retrieve_with_run",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.query_fusion,
        "forward",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.query_fusion,
        "fuse_with_run",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.memory_fusion,
        "forward",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.memory_fusion,
        "fuse_with_run",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.memory_fusion,
        "project_concatenated_memory",
        fail,
    )

    record = compute_hazard_queried_memory_diagnostics(
        orchestrator,
        run,
    )

    assert isinstance(
        record,
        HazardQueriedMemoryDiagnostics,
    )


def test_phase11_diagnostics_do_not_mutate_completed_tensors() -> None:
    (
        _,
        orchestrator,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    queried_before = run.queried_memory.detach().clone()
    final_before = run.final_memory.detach().clone()
    base_before = (
        None
        if run.base_memory is None
        else run.base_memory.detach().clone()
    )

    compute_hazard_queried_memory_diagnostics(
        orchestrator,
        run,
    )

    assert torch.equal(
        run.queried_memory,
        queried_before,
    )
    assert torch.equal(
        run.final_memory,
        final_before,
    )
    if base_before is not None:
        assert run.base_memory is not None
        assert torch.equal(
            run.base_memory,
            base_before,
        )


def test_phase11_diagnostics_do_not_create_parameter_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        _,
        orchestrator,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    def fail(
        *_: Any,
        **__: Any,
    ) -> Any:
        raise AssertionError(
            "Diagnostics attempted to create or hash a snapshot."
        )

    monkeypatch.setattr(
        orchestrator.cross_attention,
        "build_parameter_snapshot",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.query_fusion,
        "build_parameter_snapshot",
        fail,
    )
    monkeypatch.setattr(
        orchestrator.memory_fusion,
        "build_parameter_snapshot",
        fail,
    )
    monkeypatch.setattr(
        orchestrator,
        "build_parameter_snapshots",
        fail,
    )

    record = compute_hazard_queried_memory_diagnostics(
        orchestrator,
        run,
    )

    assert record.parameter_snapshot_count == 0


# =============================================================================
# Phase 11 package export surface
# =============================================================================


def test_phase11_diagnostics_module_exports_are_unique_public_and_defined() -> None:
    assert isinstance(
        phase11_diagnostics_module.__all__,
        tuple,
    )
    assert phase11_diagnostics_module.__all__
    assert len(
        phase11_diagnostics_module.__all__
    ) == len(
        set(
            phase11_diagnostics_module.__all__
        )
    )
    assert all(
        not name.startswith(
            "_"
        )
        for name in phase11_diagnostics_module.__all__
    )
    assert all(
        hasattr(
            phase11_diagnostics_module,
            name,
        )
        for name in phase11_diagnostics_module.__all__
    )


def test_phase11_package_reexports_every_diagnostics_name_by_exact_identity() -> None:
    for name in phase11_diagnostics_module.__all__:
        assert hasattr(
            phase11_package,
            name,
        )
        assert getattr(
            phase11_package,
            name,
        ) is getattr(
            phase11_diagnostics_module,
            name,
        )


def test_phase11_package_exports_all_five_submodule_namespaces() -> None:
    for name in (
        "schemas",
        "query_alignment",
        "memory_fusion",
        "hazard_queried_memory",
        "diagnostics",
    ):
        assert name in phase11_package.__all__
        assert hasattr(
            phase11_package,
            name,
        )


def test_phase11_package_all_is_unique_public_and_defined() -> None:
    assert isinstance(
        phase11_package.__all__,
        tuple,
    )
    assert len(
        phase11_package.__all__
    ) == len(
        set(
            phase11_package.__all__
        )
    )
    assert all(
        not name.startswith(
            "_"
        )
        for name in phase11_package.__all__
    )
    assert all(
        hasattr(
            phase11_package,
            name,
        )
        for name in phase11_package.__all__
    )


def test_phase11_package_diagnostic_functions_execute_from_root_surface() -> None:
    (
        _,
        orchestrator,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )

    fusion_record = (
        phase11_package
        .compute_hazard_queried_memory_fusion_diagnostics(
            orchestrator.memory_fusion,
            run,
        )
    )
    complete_record = (
        phase11_package
        .compute_hazard_queried_memory_diagnostics(
            orchestrator,
            run,
        )
    )

    assert isinstance(
        fusion_record,
        HazardQueriedMemoryFusionDiagnostics,
    )
    assert isinstance(
        complete_record,
        HazardQueriedMemoryDiagnostics,
    )


# =============================================================================
# Complete root memory façade and collision audit
# =============================================================================


def test_memory_root_exports_all_eight_public_child_namespaces() -> None:
    assert tuple(
        memory_package.MEMORY_PUBLIC_CHILDREN
    ) == (
        "config",
        "schemas",
        "baseline_encoders",
        "recurrent_memory_encoder",
        "transformer_encoder",
        "temporal_attention",
        "urban_memory_encoder",
        "hazard_queried_memory",
    )

    for child_name in (
        memory_package.MEMORY_PUBLIC_CHILDREN
    ):
        assert child_name in memory_package.__all__
        assert hasattr(
            memory_package,
            child_name,
        )


def test_memory_root_all_is_unique_public_and_defined() -> None:
    assert isinstance(
        memory_package.__all__,
        tuple,
    )
    assert memory_package.__all__
    assert len(
        memory_package.__all__
    ) == len(
        set(
            memory_package.__all__
        )
    )
    assert all(
        not name.startswith(
            "_"
        )
        for name in memory_package.__all__
    )
    assert all(
        hasattr(
            memory_package,
            name,
        )
        for name in memory_package.__all__
    )


def test_memory_root_collision_audit_is_immutable() -> None:
    with pytest.raises(
        TypeError,
    ):
        memory_package.MEMORY_PUBLIC_SHORT_NAME_AUTHORITIES[
            "new_name"
        ] = "schemas"

    with pytest.raises(
        TypeError,
    ):
        memory_package.MEMORY_PUBLIC_COLLISION_ALIASES[
            "new_name"
        ] = ()


def test_memory_root_collision_audit_is_self_consistent() -> None:
    collision_names = set(
        memory_package.MEMORY_PUBLIC_COLLISION_NAMES
    )
    distinct_names = set(
        memory_package.MEMORY_PUBLIC_DISTINCT_COLLISION_NAMES
    )
    shared_names = set(
        memory_package
        .MEMORY_PUBLIC_SHARED_OBJECT_COLLISION_NAMES
    )

    assert distinct_names.isdisjoint(
        shared_names
    )
    assert distinct_names | shared_names == (
        collision_names
    )

    for name in collision_names:
        owners = (
            memory_package
            .MEMORY_PUBLIC_COLLISION_OWNERS[
                name
            ]
        )
        aliases = (
            memory_package
            .MEMORY_PUBLIC_COLLISION_ALIASES[
                name
            ]
        )
        authority = (
            memory_package
            .MEMORY_PUBLIC_SHORT_NAME_AUTHORITIES[
                name
            ]
        )

        assert len(
            owners
        ) >= 2
        assert (
            authority == "<memory-root>"
            or authority in owners
        )
        assert all(
            alias in memory_package.__all__
            for alias in aliases
        )
        assert all(
            hasattr(
                memory_package,
                alias,
            )
            for alias in aliases
        )


def test_memory_root_exposes_every_phase11_object_by_short_name_or_alias() -> None:
    for name in phase11_package.__all__:
        child_object = getattr(
            phase11_package,
            name,
        )

        short_name_matches = (
            hasattr(
                memory_package,
                name,
            )
            and getattr(
                memory_package,
                name,
            )
            is child_object
        )

        alias = (
            "hazard_queried_memory__"
            f"{name}"
        )
        alias_matches = (
            hasattr(
                memory_package,
                alias,
            )
            and getattr(
                memory_package,
                alias,
            )
            is child_object
        )

        assert (
            short_name_matches
            or alias_matches
        )


def test_memory_root_reexports_phase11_diagnostic_compute_functions() -> None:
    assert (
        memory_package
        .compute_hazard_queried_memory_diagnostics
        is compute_hazard_queried_memory_diagnostics
    )
    assert (
        memory_package
        .compute_hazard_queried_memory_fusion_diagnostics
        is compute_hazard_queried_memory_fusion_diagnostics
    )


def test_memory_root_preserves_distinct_builder_collision_objects() -> None:
    baseline_builder = (
        memory_package
        .baseline_encoders
        .build_sequence_encoder
    )
    recurrent_builder = (
        memory_package
        .recurrent_memory_encoder
        .build_sequence_encoder
    )

    assert baseline_builder is not recurrent_builder

    baseline_short_or_alias = (
        getattr(
            memory_package,
            "build_sequence_encoder",
            None,
        )
        is baseline_builder
        or getattr(
            memory_package,
            "baseline_encoders__build_sequence_encoder",
            None,
        )
        is baseline_builder
    )
    recurrent_short_or_alias = (
        getattr(
            memory_package,
            "build_sequence_encoder",
            None,
        )
        is recurrent_builder
        or getattr(
            memory_package,
            "recurrent_memory_encoder__build_sequence_encoder",
            None,
        )
        is recurrent_builder
    )

    assert baseline_short_or_alias
    assert recurrent_short_or_alias


# =============================================================================
# CPU dtype and optional CUDA diagnostics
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
def test_complete_diagnostics_support_cpu_float_dtypes(
    dtype: torch.dtype,
    policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    memory = _urban_memory(
        dtype=dtype
    )
    query = _graph_hazard_query(
        dtype=dtype
    )
    (
        record,
        _,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        policy,
        memory=memory,
        hazard_query=query,
    )

    assert run.device.type == "cpu"
    assert run.dtype == dtype
    assert record.memory_fusion.nonfinite_final_memory_count == 0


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
def test_complete_diagnostics_support_cuda(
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
    (
        record,
        _,
        run,
        _,
        _,
    ) = _complete_diagnostic_fixture(
        policy,
        memory=memory,
        hazard_query=query,
    )

    assert run.device.type == "cuda"
    assert run.dtype == dtype
    assert record.memory_fusion.nonfinite_final_memory_count == 0
    _assert_no_tensors(
        record.semantic_dict()
    )
