"""
Consolidated Phase 8 tests for contracts, configuration, and provenance.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    temporal_attention/
                        test_temporal_attention_contracts_provenance.py

Modules under test:
    memory/config.py
    memory/temporal_attention/schemas.py
    memory/temporal_attention/_provenance.py

The suite freezes:

- Phase 8 configuration vocabulary and validation;
- execution-path vocabulary;
- immutable execution metadata;
- exact history-length partitions;
- standard versus all-zero execution semantics;
- shared ``TemporalPoolingOutput`` reuse;
- complete ``TemporalAttentionRun`` alignment;
- architecture metadata and deterministic fingerprints;
- query-mode-specific parameterization;
- explicit parameter snapshots;
- stale-snapshot rejection;
- module/source dtype and device compatibility;
- configuration/execution compatibility;
- execution lineage and complete computation provenance;
- private provenance-module export boundaries.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib
import inspect
import sys
from typing import Any
import subprocess
import pytest
import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    CANONICAL_TEMPORAL_ATTENTION_SCORE_MODES,
    TemporalAttentionConfig,
    TemporalAttentionScoreKind,
    TemporalAttentionScoreMode,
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
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention._provenance as provenance_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.schemas as schemas_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention._provenance import (
    TEMPORAL_ATTENTION_ARCHITECTURE_PAYLOAD_VERSION,
    TEMPORAL_ATTENTION_COMPONENT_KIND,
    TEMPORAL_ATTENTION_COMPONENT_NAME,
    TEMPORAL_ATTENTION_CONDITIONED_QUERY_BIAS,
    TEMPORAL_ATTENTION_CONDITIONED_QUERY_PARAMETERIZATION,
    TEMPORAL_ATTENTION_CONDITIONED_QUERY_SOURCE,
    TEMPORAL_ATTENTION_CROSS_NODE_MIXING,
    TEMPORAL_ATTENTION_DROPOUT_POLICY,
    TEMPORAL_ATTENTION_EXECUTION_PAYLOAD_VERSION,
    TEMPORAL_ATTENTION_EXTERNAL_NODE_CONTEXT_CONSUMED,
    TEMPORAL_ATTENTION_FEATURE_OBSERVATION_MASK_CONSUMED,
    TEMPORAL_ATTENTION_GLOBAL_QUERY_PARAMETERIZATION,
    TEMPORAL_ATTENTION_HAZARD_CONDITIONED,
    TEMPORAL_ATTENTION_HEAD_REDUCTION_PARAMETERIZATION,
    TEMPORAL_ATTENTION_INVALID_WEIGHT_POLICY,
    TEMPORAL_ATTENTION_KEY_PROJECTION,
    TEMPORAL_ATTENTION_NEW_TEMPORAL_INTERACTIONS_ENCODED,
    TEMPORAL_ATTENTION_NONEMPTY_NORMALIZATION_POLICY,
    TEMPORAL_ATTENTION_OPERATION_NAME,
    TEMPORAL_ATTENTION_OUTPUT_PROJECTION,
    TEMPORAL_ATTENTION_PARAMETER_SNAPSHOT_FORMAT_VERSION,
    TEMPORAL_ATTENTION_PER_HEAD_STATES_PUBLIC,
    TEMPORAL_ATTENTION_POOLING_WEIGHTS_PUBLIC,
    TEMPORAL_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION,
    TEMPORAL_ATTENTION_PROVENANCE_SCOPE,
    TEMPORAL_ATTENTION_SCORE_SCALE_POLICY,
    TEMPORAL_ATTENTION_SUPPORTED_FLOATING_DTYPES,
    TEMPORAL_ATTENTION_TEMPORAL_COORDINATES_CONSUMED,
    TEMPORAL_ATTENTION_UNIFORM_QUERY_PARAMETERIZATION,
    TEMPORAL_ATTENTION_VALUE_PROJECTION,
    TEMPORAL_ATTENTION_ZERO_HISTORY_POLICY,
    build_parameter_snapshot_provenance,
    build_temporal_attention_architecture_provenance,
    build_temporal_attention_computation_provenance,
    canonical_temporal_attention_component_kind,
    canonical_temporal_attention_component_name,
    canonical_temporal_attention_operation_name,
    count_module_parameters,
    module_parameter_snapshot_fingerprint,
    temporal_attention_architecture_configuration_fingerprint,
    temporal_attention_architecture_fingerprint,
    temporal_attention_architecture_metadata,
    temporal_attention_execution_lineage_metadata,
    temporal_attention_query_metadata,
    validate_config_against_execution_metadata,
    validate_parameter_snapshot_provenance,
    validate_temporal_attention_module_source_compatibility,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.schemas import (
    CANONICAL_TEMPORAL_ATTENTION_EXECUTION_PATHS,
    TEMPORAL_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION,
    TEMPORAL_ATTENTION_EXECUTION_METADATA_SCIENTIFIC_INTERPRETATION,
    TEMPORAL_ATTENTION_HEAD_CONCAT_ORDER,
    TEMPORAL_ATTENTION_KEY_POLICY,
    TEMPORAL_ATTENTION_QUERY_POLICY,
    TEMPORAL_ATTENTION_RUN_SCHEMA_VERSION,
    TEMPORAL_ATTENTION_RUN_SCIENTIFIC_INTERPRETATION,
    TEMPORAL_ATTENTION_SCHEMAS_VERSION,
    TEMPORAL_ATTENTION_SCORE_FAMILY,
    TEMPORAL_ATTENTION_VALUE_POLICY,
    TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER,
    TEMPORAL_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY,
    TEMPORAL_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY,
    GenericTemporalAttentionRun,
    TemporalAttentionExecutionMetadata,
    TemporalAttentionExecutionPath,
    TemporalAttentionMetadata,
    TemporalAttentionResult,
    TemporalAttentionRun,
)


N = 3
T = 4
H = 4
DTYPE = torch.float64


# =============================================================================
# Shared factories
# =============================================================================


def _mask(
    *,
    all_zero: bool = False,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
) -> torch.Tensor:
    if all_zero:
        return torch.zeros(
            N,
            T,
            dtype=torch.bool,
        )

    right = torch.tensor(
        [
            [True, True, True, False],
            [False, False, False, False],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )

    if padding_direction == TemporalPaddingDirection.RIGHT:
        return right

    if padding_direction == TemporalPaddingDirection.LEFT:
        left = torch.zeros_like(
            right
        )
        for row_index, length in enumerate(
            right.sum(
                dim=-1
            ).tolist()
        ):
            if length > 0:
                left[
                    row_index,
                    T - length :,
                ] = True
        return left

    if bool(
        torch.any(
            right.sum(
                dim=-1
            )
            != T
        ).item()
    ):
        raise ValueError(
            "NONE padding requires full-length histories."
        )

    return right


def _history(
    *,
    all_zero: bool = False,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    dtype: torch.dtype = DTYPE,
    device: torch.device | str = "cpu",
) -> HistoricalSequenceInputs:
    mask = _mask(
        all_zero=all_zero,
        padding_direction=padding_direction,
    ).to(
        device=device
    )

    values = torch.zeros(
        N,
        T,
        H,
        dtype=dtype,
        device=device,
    )
    coordinates = torch.zeros(
        N,
        T,
        dtype=dtype,
        device=device,
    )

    for node_index in range(
        N
    ):
        valid_slots = torch.nonzero(
            mask[
                node_index
            ],
            as_tuple=False,
        ).flatten()

        for logical_index, source_slot in enumerate(
            valid_slots.tolist()
        ):
            values[
                node_index,
                source_slot,
            ] = torch.tensor(
                [
                    100.0 * node_index + 10.0 * logical_index + 1.0,
                    100.0 * node_index + 10.0 * logical_index + 2.0,
                    100.0 * node_index + 10.0 * logical_index + 3.0,
                    100.0 * node_index + 10.0 * logical_index + 4.0,
                ],
                dtype=dtype,
                device=device,
            )
            coordinates[
                node_index,
                source_slot,
            ] = float(
                logical_index - len(
                    valid_slots
                )
            )

    return HistoricalSequenceInputs(
        history=values,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=(
                "node-0",
                "node-1",
                "node-2",
            ),
            node_batch_index=torch.tensor(
                [0, 0, 1],
                dtype=torch.long,
                device=device,
            ),
            graph_count=2,
            graph_ids=(
                "graph-0",
                "graph-1",
            ),
            source_fingerprint="temporal-attention-node-axis",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=(
                "feature-0",
                "feature-1",
                "feature-2",
                "feature-3",
            ),
            source_fingerprint="temporal-attention-feature-axis",
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="temporal-attention-panel",
            source_kind="historical-node-sequence",
            source_fingerprint="temporal-attention-source",
            preprocessing_fingerprint=(
                "temporal-attention-preprocessing"
            ),
        ),
        padding_direction=padding_direction,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            if all_zero or bool(
                torch.any(
                    ~mask.any(
                        dim=-1
                    )
                ).item()
            )
            else HistoryZeroLengthPolicy.ERROR
        ),
    )


def _computation(
    source_history: HistoricalSequenceInputs,
) -> MemoryComputationProvenance:
    architecture = MemoryArchitectureProvenance(
        component_name="identity_sequence_encoder",
        component_kind="identity_sequence",
        architecture_fingerprint="identity-architecture-v1",
        configuration_fingerprint="identity-config-v1",
        implementation_version="0.1",
    )
    lineage = MemoryExecutionLineage(
        operation_name="encode_identity_sequence",
        source_lineage_fingerprints=(
            source_history.lineage_fingerprint(),
        ),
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
    all_zero: bool = False,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    dtype: torch.dtype = DTYPE,
    device: torch.device | str = "cpu",
) -> TemporalSequenceEncoding:
    history = _history(
        all_zero=all_zero,
        padding_direction=padding_direction,
        dtype=dtype,
        device=device,
    )
    return TemporalSequenceEncoding(
        encoded_sequence=history.history,
        source_history=history,
        encoder_kind=TemporalSequenceEncoderKind.IDENTITY_SEQUENCE,
        computation_provenance=_computation(
            history
        ),
    )


def _config(
    score_mode: TemporalAttentionScoreMode | str = (
        TemporalAttentionScoreMode.UNIFORM
    ),
    *,
    num_heads: int = 1,
    head_reduction: TemporalPoolingHeadReduction | str = (
        TemporalPoolingHeadReduction.SINGLE_HEAD
    ),
    zero_history_policy: TemporalPoolingZeroHistoryPolicy | str = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalAttentionConfig:
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=score_mode,
        num_heads=num_heads,
        head_reduction=head_reduction,
        zero_history_policy=zero_history_policy,
    )


def _global_config(
    *,
    num_heads: int = 2,
    head_reduction: TemporalPoolingHeadReduction | str = (
        TemporalPoolingHeadReduction.MEAN
    ),
) -> TemporalAttentionConfig:
    return _config(
        TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY,
        num_heads=num_heads,
        head_reduction=head_reduction,
    )


def _conditioned_config(
    *,
    num_heads: int = 2,
    head_reduction: TemporalPoolingHeadReduction | str = (
        TemporalPoolingHeadReduction.CONCAT
    ),
) -> TemporalAttentionConfig:
    return _config(
        TemporalAttentionScoreMode.MASKED_MEAN_CONDITIONED_QUERY,
        num_heads=num_heads,
        head_reduction=head_reduction,
    )


def _metadata(
    config: TemporalAttentionConfig,
    source_encoding: TemporalSequenceEncoding,
    *,
    execution_path: TemporalAttentionExecutionPath | str | None = None,
    training: bool = False,
) -> TemporalAttentionExecutionMetadata:
    lengths = source_encoding.valid_lengths
    nonempty = torch.nonzero(
        lengths > 0,
        as_tuple=False,
    ).flatten()
    zero = torch.nonzero(
        lengths == 0,
        as_tuple=False,
    ).flatten()

    if execution_path is None:
        execution_path = (
            TemporalAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
            if nonempty.numel() == 0
            else TemporalAttentionExecutionPath.STANDARD
        )

    standard = (
        TemporalAttentionExecutionPath(
            execution_path
        )
        == TemporalAttentionExecutionPath.STANDARD
    )

    return TemporalAttentionExecutionMetadata(
        history_lengths=lengths,
        nonempty_node_indices=nonempty,
        zero_history_node_indices=zero,
        source_padding_direction=(
            source_encoding.source_history.padding_direction
        ),
        score_mode=config.score_mode,
        pooling_kind=config.schema_pooling_kind,
        head_reduction=config.head_reduction,
        zero_history_policy=config.zero_history_policy,
        execution_path=execution_path,
        training=training,
        scoring_executed=standard,
        normalization_executed=standard,
        pooling_executed=standard,
        head_reduction_executed=standard,
        storage_sequence_length=source_encoding.sequence_length,
        sequence_dim=source_encoding.hidden_dim,
        num_heads=config.num_heads,
        output_dim=config.output_dim,
    )


def _uniform_weights(
    source_encoding: TemporalSequenceEncoding,
    *,
    num_heads: int,
) -> torch.Tensor:
    weights = torch.zeros(
        source_encoding.node_count,
        num_heads,
        source_encoding.sequence_length,
        dtype=source_encoding.dtype,
        device=source_encoding.device,
    )
    mask = source_encoding.timestep_mask
    lengths = source_encoding.valid_lengths

    for node_index in range(
        source_encoding.node_count
    ):
        length = int(
            lengths[
                node_index
            ].item()
        )
        if length <= 0:
            continue

        valid_slots = torch.nonzero(
            mask[
                node_index
            ],
            as_tuple=False,
        ).flatten()
        weights[
            node_index,
            :,
            valid_slots,
        ] = 1.0 / float(
            length
        )

    return weights


def _per_head_pool(
    source_encoding: TemporalSequenceEncoding,
    weights: torch.Tensor,
) -> torch.Tensor:
    return torch.einsum(
        "nat,nth->nah",
        weights,
        source_encoding.encoded_sequence,
    )


def _reduced_pool(
    config: TemporalAttentionConfig,
    per_head: torch.Tensor,
) -> torch.Tensor:
    if (
        config.head_reduction
        == TemporalPoolingHeadReduction.SINGLE_HEAD
    ):
        return per_head[
            :,
            0,
            :,
        ]

    if (
        config.head_reduction
        == TemporalPoolingHeadReduction.MEAN
    ):
        return per_head.mean(
            dim=1
        )

    if (
        config.head_reduction
        == TemporalPoolingHeadReduction.CONCAT
    ):
        return per_head.reshape(
            per_head.shape[
                0
            ],
            -1,
        )

    raise AssertionError(
        "Unsupported test reduction."
    )


def _pooling_output(
    config: TemporalAttentionConfig,
    source_encoding: TemporalSequenceEncoding,
    metadata: TemporalAttentionExecutionMetadata,
    *,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None = None,
) -> TemporalPoolingOutput:
    weights = _uniform_weights(
        source_encoding,
        num_heads=config.num_heads,
    )
    per_head = _per_head_pool(
        source_encoding,
        weights,
    )
    pooled = _reduced_pool(
        config,
        per_head,
    )

    computation = build_temporal_attention_computation_provenance(
        source_encoding=source_encoding,
        config=config,
        execution_metadata=metadata,
        parameter_snapshot=parameter_snapshot,
    )

    return TemporalPoolingOutput(
        pooled_memory=pooled,
        pooling_weights=weights,
        source_encoding=source_encoding,
        pooling_kind=config.schema_pooling_kind,
        head_reduction=config.head_reduction,
        zero_history_policy=config.zero_history_policy,
        computation_provenance=computation,
    )


def _run(
    config: TemporalAttentionConfig,
    source_encoding: TemporalSequenceEncoding,
    *,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None = None,
) -> TemporalAttentionRun:
    metadata = _metadata(
        config,
        source_encoding,
    )
    output = _pooling_output(
        config,
        source_encoding,
        metadata,
        parameter_snapshot=parameter_snapshot,
    )
    return TemporalAttentionRun(
        public_output=output,
        execution_metadata=metadata,
    )


class UniformModule(nn.Module):
    pass


class GlobalModule(nn.Module):
    def __init__(
        self,
        *,
        num_heads: int = 2,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.global_queries = nn.Parameter(
            torch.arange(
                num_heads * H,
                dtype=dtype,
                device=device,
            ).reshape(
                num_heads,
                H,
            )
        )


class ConditionedModule(nn.Module):
    def __init__(
        self,
        *,
        num_heads: int = 2,
        dtype: torch.dtype = DTYPE,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.query_projection = nn.Linear(
            H,
            num_heads * H,
            bias=True,
            dtype=dtype,
            device=device,
        )


# =============================================================================
# Published identity, vocabularies, and aliases
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        TEMPORAL_ATTENTION_SCHEMAS_VERSION,
        TEMPORAL_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION,
        TEMPORAL_ATTENTION_RUN_SCHEMA_VERSION,
        TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER,
        TEMPORAL_ATTENTION_SCORE_FAMILY,
        TEMPORAL_ATTENTION_KEY_POLICY,
        TEMPORAL_ATTENTION_VALUE_POLICY,
        TEMPORAL_ATTENTION_QUERY_POLICY,
        TEMPORAL_ATTENTION_HEAD_CONCAT_ORDER,
        TEMPORAL_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY,
        TEMPORAL_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY,
        TEMPORAL_ATTENTION_EXECUTION_METADATA_SCIENTIFIC_INTERPRETATION,
        TEMPORAL_ATTENTION_RUN_SCIENTIFIC_INTERPRETATION,
        TEMPORAL_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION,
        TEMPORAL_ATTENTION_PROVENANCE_SCOPE,
        TEMPORAL_ATTENTION_ARCHITECTURE_PAYLOAD_VERSION,
        TEMPORAL_ATTENTION_EXECUTION_PAYLOAD_VERSION,
        TEMPORAL_ATTENTION_PARAMETER_SNAPSHOT_FORMAT_VERSION,
        TEMPORAL_ATTENTION_COMPONENT_NAME,
        TEMPORAL_ATTENTION_COMPONENT_KIND,
        TEMPORAL_ATTENTION_OPERATION_NAME,
        TEMPORAL_ATTENTION_SCORE_SCALE_POLICY,
        TEMPORAL_ATTENTION_GLOBAL_QUERY_PARAMETERIZATION,
        TEMPORAL_ATTENTION_CONDITIONED_QUERY_SOURCE,
        TEMPORAL_ATTENTION_CONDITIONED_QUERY_PARAMETERIZATION,
        TEMPORAL_ATTENTION_UNIFORM_QUERY_PARAMETERIZATION,
        TEMPORAL_ATTENTION_INVALID_WEIGHT_POLICY,
        TEMPORAL_ATTENTION_NONEMPTY_NORMALIZATION_POLICY,
        TEMPORAL_ATTENTION_ZERO_HISTORY_POLICY,
        TEMPORAL_ATTENTION_HEAD_REDUCTION_PARAMETERIZATION,
        TEMPORAL_ATTENTION_DROPOUT_POLICY,
        TEMPORAL_ATTENTION_KEY_PROJECTION,
        TEMPORAL_ATTENTION_VALUE_PROJECTION,
        TEMPORAL_ATTENTION_OUTPUT_PROJECTION,
    ),
)
def test_identity_and_policy_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(
        value,
        str,
    )
    assert value.strip()


def test_boolean_scientific_boundaries_are_frozen() -> None:
    assert TEMPORAL_ATTENTION_CONDITIONED_QUERY_BIAS
    assert not TEMPORAL_ATTENTION_HAZARD_CONDITIONED
    assert not TEMPORAL_ATTENTION_EXTERNAL_NODE_CONTEXT_CONSUMED
    assert not TEMPORAL_ATTENTION_TEMPORAL_COORDINATES_CONSUMED
    assert not TEMPORAL_ATTENTION_FEATURE_OBSERVATION_MASK_CONSUMED
    assert not TEMPORAL_ATTENTION_CROSS_NODE_MIXING
    assert not TEMPORAL_ATTENTION_NEW_TEMPORAL_INTERACTIONS_ENCODED
    assert TEMPORAL_ATTENTION_POOLING_WEIGHTS_PUBLIC
    assert not TEMPORAL_ATTENTION_PER_HEAD_STATES_PUBLIC


def test_supported_dtypes_are_exact() -> None:
    assert TEMPORAL_ATTENTION_SUPPORTED_FLOATING_DTYPES == (
        "torch.float32",
        "torch.float64",
    )


def test_config_score_mode_vocabulary_is_exact() -> None:
    assert CANONICAL_TEMPORAL_ATTENTION_SCORE_MODES == (
        "uniform",
        "learned_global_query",
        "masked_mean_conditioned_query",
    )


def test_execution_path_vocabulary_is_exact() -> None:
    assert CANONICAL_TEMPORAL_ATTENTION_EXECUTION_PATHS == (
        "standard",
        "all_zero_short_circuit",
    )


def test_schema_aliases_are_exact() -> None:
    assert TemporalAttentionMetadata is (
        TemporalAttentionExecutionMetadata
    )
    assert TemporalAttentionResult is TemporalAttentionRun
    assert GenericTemporalAttentionRun is TemporalAttentionRun


def test_canonical_component_helpers_are_exact() -> None:
    assert canonical_temporal_attention_component_name() == (
        TEMPORAL_ATTENTION_COMPONENT_NAME
    )
    assert canonical_temporal_attention_component_kind() == (
        TEMPORAL_ATTENTION_COMPONENT_KIND
    )
    assert canonical_temporal_attention_operation_name() == (
        TEMPORAL_ATTENTION_OPERATION_NAME
    )


def test_schema_module_all_is_duplicate_free_and_resolves() -> None:
    exported = schemas_module.__all__

    assert len(
        exported
    ) == len(
        set(
            exported
        )
    )

    for name in exported:
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            schemas_module,
            name,
        )


def test_private_provenance_module_has_empty_public_surface() -> None:
    assert provenance_module.__all__ == ()


# =============================================================================
# Configuration contracts
# =============================================================================


@pytest.mark.parametrize(
    (
        "config",
        "expected_kind",
        "expected_output_dim",
        "expected_score_kind",
        "expected_trainable",
    ),
    (
        (
            _config(),
            TemporalPoolingKind.MASKED_MEAN,
            H,
            TemporalAttentionScoreKind.SCALED_DOT_PRODUCT,
            False,
        ),
        (
            _global_config(),
            TemporalPoolingKind.MULTIHEAD_ATTENTION,
            H,
            TemporalAttentionScoreKind.SCALED_DOT_PRODUCT,
            True,
        ),
        (
            _conditioned_config(),
            TemporalPoolingKind.MULTIHEAD_ATTENTION,
            2 * H,
            TemporalAttentionScoreKind.SCALED_DOT_PRODUCT,
            True,
        ),
        (
            _global_config(
                num_heads=1,
                head_reduction=(
                    TemporalPoolingHeadReduction.SINGLE_HEAD
                ),
            ),
            TemporalPoolingKind.LEARNED_ATTENTION,
            H,
            TemporalAttentionScoreKind.SCALED_DOT_PRODUCT,
            True,
        ),
    ),
)
def test_config_derived_properties(
    config: TemporalAttentionConfig,
    expected_kind: TemporalPoolingKind,
    expected_output_dim: int,
    expected_score_kind: TemporalAttentionScoreKind,
    expected_trainable: bool,
) -> None:
    assert config.schema_pooling_kind == expected_kind
    assert config.output_dim == expected_output_dim
    assert config.score_kind == expected_score_kind
    assert config.has_trainable_score_parameters is expected_trainable


@pytest.mark.parametrize(
    "bad_kwargs",
    (
        {
            "sequence_dim": 0,
        },
        {
            "num_heads": 0,
        },
        {
            "score_mode": TemporalAttentionScoreMode.UNIFORM,
            "num_heads": 2,
            "head_reduction": TemporalPoolingHeadReduction.MEAN,
        },
        {
            "score_mode": TemporalAttentionScoreMode.UNIFORM,
            "head_reduction": TemporalPoolingHeadReduction.MEAN,
        },
        {
            "score_mode": (
                TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
            ),
            "num_heads": 1,
            "head_reduction": TemporalPoolingHeadReduction.MEAN,
        },
        {
            "score_mode": (
                TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
            ),
            "num_heads": 2,
            "head_reduction": (
                TemporalPoolingHeadReduction.SINGLE_HEAD
            ),
        },
        {
            "score_mode": (
                TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
            ),
            "num_heads": 2,
            "head_reduction": (
                TemporalPoolingHeadReduction.WEIGHTED_MEAN
            ),
        },
        {
            "zero_history_policy": (
                TemporalPoolingZeroHistoryPolicy.LEARNED_FALLBACK
            ),
        },
    ),
)
def test_config_rejects_unsupported_combinations(
    bad_kwargs: dict[str, Any],
) -> None:
    with pytest.raises(
        (
            TypeError,
            ValueError,
            NotImplementedError,
        )
    ):
        TemporalAttentionConfig(
            sequence_dim=H,
            **bad_kwargs,
        )


def test_config_sequence_dimension_validation() -> None:
    config = _global_config()

    config.validate_against_sequence_dim(
        H
    )

    with pytest.raises(
        ValueError
    ):
        config.validate_against_sequence_dim(
            H + 1
        )


# =============================================================================
# Execution metadata
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_standard_metadata_shapes_and_counts(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding()
    metadata = _metadata(
        config,
        source,
    )

    assert metadata.node_count == N
    assert metadata.nonempty_node_count == 2
    assert metadata.zero_history_node_count == 1
    assert metadata.has_zero_history
    assert not metadata.all_zero_history
    assert not metadata.all_zero_history_short_circuit
    assert metadata.max_valid_length == 4
    assert metadata.total_valid_timestep_count == 7
    assert metadata.valid_node_head_row_count == (
        2
        * config.num_heads
    )
    assert metadata.expected_score_shape == (
        N,
        config.num_heads,
        T,
    )
    assert metadata.expected_weight_shape == (
        N,
        config.num_heads,
        T,
    )
    assert metadata.expected_per_head_pool_shape == (
        N,
        config.num_heads,
        H,
    )
    assert metadata.expected_output_shape == (
        N,
        config.output_dim,
    )
    assert metadata.execution_path == (
        TemporalAttentionExecutionPath.STANDARD
    )
    assert metadata.scoring_executed
    assert metadata.normalization_executed
    assert metadata.pooling_executed
    assert metadata.head_reduction_executed


def test_all_zero_metadata_reports_short_circuit() -> None:
    source = _encoding(
        all_zero=True
    )
    config = _config()
    metadata = _metadata(
        config,
        source,
    )

    assert metadata.all_zero_history
    assert metadata.all_zero_history_short_circuit
    assert metadata.execution_path == (
        TemporalAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert metadata.nonempty_node_count == 0
    assert metadata.zero_history_node_count == N
    assert metadata.max_valid_length == 0
    assert metadata.total_valid_timestep_count == 0
    assert metadata.valid_node_head_row_count == 0
    assert not metadata.scoring_executed
    assert not metadata.normalization_executed
    assert not metadata.pooling_executed
    assert not metadata.head_reduction_executed


def test_metadata_clones_index_tensors() -> None:
    source = _encoding()
    config = _config()
    lengths = source.valid_lengths
    nonempty = torch.tensor(
        [0, 2],
        dtype=torch.long,
    )
    zero = torch.tensor(
        [1],
        dtype=torch.long,
    )

    metadata = TemporalAttentionExecutionMetadata(
        history_lengths=lengths,
        nonempty_node_indices=nonempty,
        zero_history_node_indices=zero,
        source_padding_direction=TemporalPaddingDirection.RIGHT,
        score_mode=config.score_mode,
        pooling_kind=config.schema_pooling_kind,
        head_reduction=config.head_reduction,
        zero_history_policy=config.zero_history_policy,
        execution_path=TemporalAttentionExecutionPath.STANDARD,
        training=False,
        scoring_executed=True,
        normalization_executed=True,
        pooling_executed=True,
        head_reduction_executed=True,
        storage_sequence_length=T,
        sequence_dim=H,
        num_heads=1,
        output_dim=H,
    )

    assert metadata.history_lengths is not lengths
    assert metadata.nonempty_node_indices is not nonempty
    assert metadata.zero_history_node_indices is not zero

    lengths[
        0
    ] = 0
    nonempty[
        0
    ] = 99
    zero[
        0
    ] = 99

    assert metadata.history_lengths.tolist() == [
        3,
        0,
        4,
    ]
    assert metadata.nonempty_node_indices.tolist() == [
        0,
        2,
    ]
    assert metadata.zero_history_node_indices.tolist() == [
        1,
    ]


def test_metadata_is_frozen_and_replace_is_validated() -> None:
    metadata = _metadata(
        _config(),
        _encoding(),
    )

    with pytest.raises(
        FrozenInstanceError
    ):
        metadata.num_heads = 4  # type: ignore[misc]

    replacement = metadata.replace(
        training=True
    )
    assert replacement.training

    with pytest.raises(
        ValueError
    ):
        metadata.replace(
            output_dim=99
        )


@pytest.mark.parametrize(
    (
        "changes",
        "match",
    ),
    (
        (
            {
                "nonempty_node_indices": torch.tensor(
                    [2, 0],
                    dtype=torch.long,
                )
            },
            "nonempty_node_indices",
        ),
        (
            {
                "zero_history_node_indices": torch.tensor(
                    [0],
                    dtype=torch.long,
                )
            },
            "zero_history_node_indices",
        ),
        (
            {
                "pooling_kind": TemporalPoolingKind.LEARNED_ATTENTION,
            },
            "pooling_kind",
        ),
        (
            {
                "num_heads": 2,
            },
            "Uniform temporal attention",
        ),
        (
            {
                "output_dim": H + 1,
            },
            "output_dim",
        ),
        (
            {
                "execution_path": (
                    TemporalAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
                ),
                "scoring_executed": False,
                "normalization_executed": False,
                "pooling_executed": False,
                "head_reduction_executed": False,
            },
            "all-zero-history",
        ),
    ),
)
def test_standard_metadata_rejects_inconsistent_fields(
    changes: dict[str, Any],
    match: str,
) -> None:
    metadata = _metadata(
        _config(),
        _encoding(),
    )

    with pytest.raises(
        ValueError,
        match=match,
    ):
        metadata.replace(
            **changes
        )


def test_all_zero_metadata_rejects_executed_stage() -> None:
    metadata = _metadata(
        _config(),
        _encoding(
            all_zero=True
        ),
    )

    with pytest.raises(
        ValueError,
        match="skipped",
    ):
        metadata.replace(
            scoring_executed=True
        )


def test_metadata_semantic_and_value_fingerprints_are_stable() -> None:
    metadata = _metadata(
        _global_config(),
        _encoding(),
    )

    assert metadata.semantic_dict() == metadata.semantic_dict()
    assert metadata.value_fingerprint() == metadata.value_fingerprint()
    assert metadata.fingerprint() == metadata.fingerprint()


def test_metadata_value_fingerprint_changes_with_history_lengths() -> None:
    first = _metadata(
        _config(),
        _encoding(),
    )

    source = _encoding()
    second = first.replace(
        history_lengths=torch.tensor(
            [2, 0, 4],
            dtype=torch.long,
        ),
        nonempty_node_indices=torch.tensor(
            [0, 2],
            dtype=torch.long,
        ),
        zero_history_node_indices=torch.tensor(
            [1],
            dtype=torch.long,
        ),
    )

    assert first.value_fingerprint() != second.value_fingerprint()


def test_metadata_to_preserves_semantics() -> None:
    metadata = _metadata(
        _conditioned_config(),
        _encoding(),
    )
    moved = metadata.to(
        "cpu"
    )

    assert moved.semantic_dict() == metadata.semantic_dict()
    assert torch.equal(
        moved.history_lengths,
        metadata.history_lengths,
    )
    assert torch.equal(
        moved.nonempty_node_indices,
        metadata.nonempty_node_indices,
    )
    assert torch.equal(
        moved.zero_history_node_indices,
        metadata.zero_history_node_indices,
    )
    assert moved.device == torch.device(
        "cpu"
    )


# =============================================================================
# Temporal-attention run
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_run_reuses_shared_temporal_pooling_output(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding()
    run = _run(
        config,
        source,
    )

    assert isinstance(
        run.public_output,
        TemporalPoolingOutput,
    )
    assert run.source_encoding is source
    assert run.public_output.source_encoding is source
    assert run.pooled_memory is run.public_output.pooled_memory
    assert run.pooling_weights is run.public_output.pooling_weights
    assert run.node_count == N
    assert run.sequence_length == T
    assert run.sequence_dim == H
    assert run.num_heads == config.num_heads
    assert run.output_dim == config.output_dim
    assert run.score_mode == config.score_mode
    assert run.pooling_kind == config.schema_pooling_kind
    assert run.head_reduction == config.head_reduction
    assert run.zero_history_policy == config.zero_history_policy
    assert run.device == source.device
    assert run.dtype == source.dtype


def test_all_zero_run_requires_exact_zero_public_tensors() -> None:
    source = _encoding(
        all_zero=True
    )
    run = _run(
        _config(),
        source,
    )

    assert run.all_zero_history_short_circuit
    assert torch.equal(
        run.pooling_weights,
        torch.zeros_like(
            run.pooling_weights
        ),
    )
    assert torch.equal(
        run.pooled_memory,
        torch.zeros_like(
            run.pooled_memory
        ),
    )


def test_run_is_frozen_and_replace_is_validated() -> None:
    run = _run(
        _config(),
        _encoding(),
    )

    with pytest.raises(
        FrozenInstanceError
    ):
        run.run_name = "other"  # type: ignore[misc]

    replacement = run.replace(
        run_name="validated_replacement"
    )
    assert replacement.run_name == "validated_replacement"

    with pytest.raises(
        TypeError
    ):
        run.replace(
            public_output=object()
        )


def test_run_semantic_value_and_lineage_fingerprints_are_stable() -> None:
    run = _run(
        _global_config(),
        _encoding(),
    )

    assert run.semantic_dict() == run.semantic_dict()
    assert run.semantic_fingerprint() == run.semantic_fingerprint()
    assert run.value_fingerprint() == run.value_fingerprint()
    assert run.lineage_dict() == run.lineage_dict()
    assert run.lineage_fingerprint() == run.lineage_fingerprint()
    assert run.fingerprint() == run.lineage_fingerprint()


def test_run_to_preserves_alignment() -> None:
    run = _run(
        _config(),
        _encoding(),
    )
    moved = run.to(
        "cpu"
    )

    assert moved.device == torch.device(
        "cpu"
    )
    assert moved.execution_metadata.device == moved.device
    assert moved.source_encoding.device == moved.device


# =============================================================================
# Architecture metadata and fingerprints
# =============================================================================


@pytest.mark.parametrize(
    (
        "config",
        "expected_query_source",
        "expected_parameterization",
        "expected_shape",
        "shared",
        "varies",
    ),
    (
        (
            _config(),
            "none",
            TEMPORAL_ATTENTION_UNIFORM_QUERY_PARAMETERIZATION,
            None,
            True,
            False,
        ),
        (
            _global_config(),
            "learned_global_parameter",
            TEMPORAL_ATTENTION_GLOBAL_QUERY_PARAMETERIZATION,
            [2, H],
            True,
            False,
        ),
        (
            _conditioned_config(),
            TEMPORAL_ATTENTION_CONDITIONED_QUERY_SOURCE,
            TEMPORAL_ATTENTION_CONDITIONED_QUERY_PARAMETERIZATION,
            None,
            False,
            True,
        ),
    ),
)
def test_query_metadata_is_mode_specific(
    config: TemporalAttentionConfig,
    expected_query_source: str,
    expected_parameterization: str,
    expected_shape: list[int] | None,
    shared: bool,
    varies: bool,
) -> None:
    metadata = temporal_attention_query_metadata(
        config
    )

    assert metadata[
        "query_source"
    ] == expected_query_source
    assert metadata[
        "query_parameterization"
    ] == expected_parameterization
    assert metadata[
        "query_parameter_shape"
    ] == expected_shape
    assert metadata[
        "query_shared_across_nodes"
    ] is shared
    assert metadata[
        "query_varies_by_node"
    ] is varies
    assert metadata[
        "trainable_score_parameters"
    ] is config.has_trainable_score_parameters


def test_conditioned_query_metadata_freezes_projection_shape_and_bias() -> None:
    config = _conditioned_config()
    metadata = temporal_attention_query_metadata(
        config
    )

    assert metadata[
        "conditioned_query_projection_input_dim"
    ] == H
    assert metadata[
        "conditioned_query_projection_output_dim"
    ] == 2 * H
    assert metadata[
        "conditioned_query_projection_bias"
    ] is True


@pytest.mark.parametrize(
    "config",
    (
        _config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_architecture_metadata_freezes_phase_8_boundaries(
    config: TemporalAttentionConfig,
) -> None:
    metadata = temporal_attention_architecture_metadata(
        config
    )

    assert metadata[
        "sequence_dim"
    ] == H
    assert metadata[
        "score_mode"
    ] == config.score_mode.value
    assert metadata[
        "scoring_family"
    ] == "scaled_dot_product"
    assert metadata[
        "configured_score_kind"
    ] == "scaled_dot_product"
    assert metadata[
        "score_scale"
    ] == pytest.approx(
        1.0 / (H ** 0.5)
    )
    assert metadata[
        "num_heads"
    ] == config.num_heads
    assert metadata[
        "head_reduction"
    ] == config.head_reduction.value
    assert metadata[
        "output_dim"
    ] == config.output_dim
    assert metadata[
        "schema_pooling_kind"
    ] == config.schema_pooling_kind.value
    assert metadata[
        "key_projection"
    ] == "none"
    assert metadata[
        "value_projection"
    ] == "none"
    assert metadata[
        "output_projection"
    ] == "none"
    assert metadata[
        "dropout"
    ] == 0.0
    assert not metadata[
        "hazard_conditioned"
    ]
    assert not metadata[
        "external_node_context_consumed"
    ]
    assert not metadata[
        "temporal_coordinates_consumed"
    ]
    assert not metadata[
        "feature_observation_mask_consumed"
    ]
    assert not metadata[
        "cross_node_mixing"
    ]
    assert not metadata[
        "new_temporal_interactions_encoded"
    ]
    assert metadata[
        "pooling_weights_public_output"
    ]
    assert not metadata[
        "per_head_pooled_states_public"
    ]


def test_architecture_fingerprints_are_deterministic_and_mode_sensitive() -> None:
    uniform = _config()
    global_config = _global_config()
    conditioned = _conditioned_config()

    assert temporal_attention_architecture_fingerprint(
        uniform
    ) == temporal_attention_architecture_fingerprint(
        uniform
    )

    assert len(
        {
            temporal_attention_architecture_fingerprint(
                uniform
            ),
            temporal_attention_architecture_fingerprint(
                global_config
            ),
            temporal_attention_architecture_fingerprint(
                conditioned
            ),
        }
    ) == 3


def test_configuration_fingerprint_is_stable() -> None:
    config = _conditioned_config()

    assert (
        temporal_attention_architecture_configuration_fingerprint(
            config
        )
        == temporal_attention_architecture_configuration_fingerprint(
            config
        )
    )


def test_extra_architecture_metadata_extends_fingerprint() -> None:
    config = _global_config()
    base = temporal_attention_architecture_fingerprint(
        config
    )
    extended = temporal_attention_architecture_fingerprint(
        config,
        extra_architecture_metadata={
            "experiment_family": "phase8_control",
        },
    )

    assert base != extended


def test_extra_architecture_metadata_cannot_override_frozen_keys() -> None:
    with pytest.raises(
        ValueError,
        match="override",
    ):
        temporal_attention_architecture_fingerprint(
            _global_config(),
            extra_architecture_metadata={
                "num_heads": 99,
            },
        )


def test_architecture_provenance_uses_shared_contract() -> None:
    config = _global_config()
    provenance = build_temporal_attention_architecture_provenance(
        config
    )

    assert isinstance(
        provenance,
        MemoryArchitectureProvenance,
    )
    assert provenance.component_name == TEMPORAL_ATTENTION_COMPONENT_NAME
    assert provenance.component_kind == TEMPORAL_ATTENTION_COMPONENT_KIND
    assert provenance.architecture_fingerprint == (
        temporal_attention_architecture_fingerprint(
            config
        )
    )
    assert provenance.configuration_fingerprint == (
        temporal_attention_architecture_configuration_fingerprint(
            config
        )
    )


# =============================================================================
# Parameter counting and explicit snapshots
# =============================================================================


@pytest.mark.parametrize(
    (
        "module",
        "expected",
    ),
    (
        (
            UniformModule(),
            (
                0,
                0,
            ),
        ),
        (
            GlobalModule(),
            (
                2 * H,
                2 * H,
            ),
        ),
        (
            ConditionedModule(),
            (
                (2 * H * H) + (2 * H),
                (2 * H * H) + (2 * H),
            ),
        ),
    ),
)
def test_parameter_counts_are_exact(
    module: nn.Module,
    expected: tuple[int, int],
) -> None:
    assert count_module_parameters(
        module
    ) == expected


def test_parameter_fingerprint_is_stable_for_unchanged_module() -> None:
    module = GlobalModule()

    assert module_parameter_snapshot_fingerprint(
        module
    ) == module_parameter_snapshot_fingerprint(
        module
    )


def test_parameter_fingerprint_changes_after_mutation() -> None:
    module = GlobalModule()
    before = module_parameter_snapshot_fingerprint(
        module
    )

    with torch.no_grad():
        module.global_queries.add_(
            1.0
        )

    after = module_parameter_snapshot_fingerprint(
        module
    )
    assert before != after


def test_explicit_snapshot_records_counts_and_metadata() -> None:
    module = GlobalModule()
    snapshot = build_parameter_snapshot_provenance(
        module,
        checkpoint_id="phase8-checkpoint",
        checkpoint_fingerprint="checkpoint-fingerprint",
        training_step=17,
    )

    assert isinstance(
        snapshot,
        MemoryParameterSnapshotProvenance,
    )
    assert snapshot.parameter_count == 2 * H
    assert snapshot.trainable_parameter_count == 2 * H
    assert snapshot.checkpoint_id == "phase8-checkpoint"
    assert snapshot.checkpoint_fingerprint == "checkpoint-fingerprint"
    assert snapshot.training_step == 17
    assert snapshot.parameter_snapshot_fingerprint == (
        module_parameter_snapshot_fingerprint(
            module
        )
    )


def test_snapshot_validation_accepts_current_parameters() -> None:
    module = ConditionedModule()
    snapshot = build_parameter_snapshot_provenance(
        module
    )

    validate_parameter_snapshot_provenance(
        module,
        snapshot,
    )


def test_snapshot_validation_rejects_stale_parameters() -> None:
    module = ConditionedModule()
    snapshot = build_parameter_snapshot_provenance(
        module
    )

    with torch.no_grad():
        module.query_projection.bias.add_(
            0.5
        )

    with pytest.raises(
        ValueError,
        match="stale",
    ):
        validate_parameter_snapshot_provenance(
            module,
            snapshot,
        )


def test_snapshot_validation_accepts_none() -> None:
    validate_parameter_snapshot_provenance(
        UniformModule(),
        None,
    )


@pytest.mark.parametrize(
    "bad_step",
    (
        -1,
        1.5,
        True,
    ),
)
def test_snapshot_builder_rejects_invalid_training_step(
    bad_step: Any,
) -> None:
    with pytest.raises(
        (
            TypeError,
            ValueError,
        )
    ):
        build_parameter_snapshot_provenance(
            GlobalModule(),
            training_step=bad_step,
        )


# =============================================================================
# Module/source compatibility
# =============================================================================


@pytest.mark.parametrize(
    (
        "module",
        "config",
    ),
    (
        (
            UniformModule(),
            _config(),
        ),
        (
            GlobalModule(),
            _global_config(),
        ),
        (
            ConditionedModule(),
            _conditioned_config(),
        ),
    ),
)
def test_module_source_compatibility_accepts_valid_modes(
    module: nn.Module,
    config: TemporalAttentionConfig,
) -> None:
    validate_temporal_attention_module_source_compatibility(
        module,
        _encoding(),
        config,
    )


def test_uniform_mode_rejects_parameters() -> None:
    with pytest.raises(
        ValueError,
        match="must not contain",
    ):
        validate_temporal_attention_module_source_compatibility(
            GlobalModule(
                num_heads=1
            ),
            _encoding(),
            _config(),
        )


def test_learned_mode_rejects_parameterless_module() -> None:
    with pytest.raises(
        ValueError,
        match="require parameters",
    ):
        validate_temporal_attention_module_source_compatibility(
            UniformModule(),
            _encoding(),
            _global_config(),
        )


def test_module_source_rejects_sequence_dimension_mismatch() -> None:
    config = TemporalAttentionConfig(
        sequence_dim=H + 1,
        score_mode=TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY,
        num_heads=2,
        head_reduction=TemporalPoolingHeadReduction.MEAN,
        zero_history_policy=TemporalPoolingZeroHistoryPolicy.ZERO,
    )

    with pytest.raises(
        ValueError
    ):
        validate_temporal_attention_module_source_compatibility(
            GlobalModule(),
            _encoding(),
            config,
        )


def test_module_source_rejects_parameter_dtype_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        validate_temporal_attention_module_source_compatibility(
            GlobalModule(
                dtype=torch.float32
            ),
            _encoding(
                dtype=torch.float64
            ),
            _global_config(),
        )


def test_module_source_rejects_unsupported_source_dtype() -> None:
    source = _encoding(
        dtype=torch.float16
    )
    module = GlobalModule(
        dtype=torch.float16
    )

    with pytest.raises(
        ValueError,
        match="supports only",
    ):
        validate_temporal_attention_module_source_compatibility(
            module,
            source,
            _global_config(),
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_module_source_rejects_device_mismatch() -> None:
    source = _encoding(
        device="cuda",
    )
    module = GlobalModule(
        device="cpu",
    )

    with pytest.raises(
        ValueError,
        match="device",
    ):
        validate_temporal_attention_module_source_compatibility(
            module,
            source,
            _global_config(),
        )


# =============================================================================
# Configuration/execution compatibility and lineage
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_config_matches_execution_metadata(
    config: TemporalAttentionConfig,
) -> None:
    validate_config_against_execution_metadata(
        config,
        _metadata(
            config,
            _encoding(),
        ),
    )


@pytest.mark.parametrize(
    "replacement_config",
    (
        _config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_config_metadata_mismatch_is_rejected(
    replacement_config: TemporalAttentionConfig,
) -> None:
    source = _encoding()
    original = _global_config()
    metadata = _metadata(
        original,
        source,
    )

    if replacement_config == original:
        return

    with pytest.raises(
        ValueError
    ):
        validate_config_against_execution_metadata(
            replacement_config,
            metadata,
        )


def test_execution_lineage_metadata_records_source_and_stage_semantics() -> None:
    config = _global_config()
    source = _encoding()
    metadata = _metadata(
        config,
        source,
    )

    lineage = temporal_attention_execution_lineage_metadata(
        config,
        metadata,
        source_encoding=source,
    )

    assert lineage[
        "execution_path"
    ] == "standard"
    assert lineage[
        "source_node_count"
    ] == N
    assert lineage[
        "storage_sequence_length"
    ] == T
    assert lineage[
        "sequence_dim"
    ] == H
    assert lineage[
        "num_heads"
    ] == 2
    assert lineage[
        "nonempty_node_count"
    ] == 2
    assert lineage[
        "zero_history_node_count"
    ] == 1
    assert lineage[
        "source_dtype"
    ] == "torch.float64"
    assert lineage[
        "source_device"
    ] == "cpu"
    assert lineage[
        "pooling_weights_public_output"
    ]
    assert not lineage[
        "pooling_weights_detached"
    ]
    assert not lineage[
        "per_head_pooled_states_retained"
    ]
    assert not lineage[
        "hazard_context_consumed"
    ]
    assert not lineage[
        "external_node_context_consumed"
    ]
    assert not lineage[
        "temporal_coordinates_consumed"
    ]
    assert not lineage[
        "feature_observation_mask_consumed"
    ]
    assert not lineage[
        "cross_node_mixing"
    ]


def test_all_zero_lineage_reports_skipped_stages() -> None:
    config = _config()
    source = _encoding(
        all_zero=True
    )
    metadata = _metadata(
        config,
        source,
    )

    lineage = temporal_attention_execution_lineage_metadata(
        config,
        metadata,
        source_encoding=source,
    )

    assert lineage[
        "all_zero_history_short_circuit"
    ]
    assert not lineage[
        "scoring_executed"
    ]
    assert not lineage[
        "normalization_executed"
    ]
    assert not lineage[
        "pooling_executed"
    ]
    assert not lineage[
        "head_reduction_executed"
    ]


def test_extra_lineage_metadata_cannot_override_frozen_keys() -> None:
    config = _config()
    source = _encoding()
    metadata = _metadata(
        config,
        source,
    )

    with pytest.raises(
        ValueError,
        match="override",
    ):
        temporal_attention_execution_lineage_metadata(
            config,
            metadata,
            source_encoding=source,
            extra_lineage_metadata={
                "num_heads": 99,
            },
        )


@pytest.mark.parametrize(
    "config",
    (
        _config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_complete_computation_provenance(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding()
    metadata = _metadata(
        config,
        source,
    )
    snapshot = None

    if config.has_trainable_score_parameters:
        module = (
            GlobalModule(
                num_heads=config.num_heads
            )
            if config.score_mode
            == TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
            else ConditionedModule(
                num_heads=config.num_heads
            )
        )
        snapshot = build_parameter_snapshot_provenance(
            module
        )

    computation = build_temporal_attention_computation_provenance(
        source_encoding=source,
        config=config,
        execution_metadata=metadata,
        parameter_snapshot=snapshot,
    )

    assert isinstance(
        computation,
        MemoryComputationProvenance,
    )
    assert computation.architecture.component_kind == (
        TEMPORAL_ATTENTION_COMPONENT_KIND
    )
    assert computation.architecture.architecture_fingerprint == (
        temporal_attention_architecture_fingerprint(
            config
        )
    )
    assert computation.lineage.operation_name == (
        TEMPORAL_ATTENTION_OPERATION_NAME
    )
    assert computation.lineage.source_lineage_fingerprints == (
        source.lineage_fingerprint(),
    )
    assert computation.parameter_snapshot is snapshot


def test_custom_operation_name_is_preserved() -> None:
    config = _config()
    source = _encoding()
    metadata = _metadata(
        config,
        source,
    )

    computation = build_temporal_attention_computation_provenance(
        source_encoding=source,
        config=config,
        execution_metadata=metadata,
        operation_name="custom_temporal_pooling_operation",
    )

    assert computation.lineage.operation_name == (
        "custom_temporal_pooling_operation"
    )


def test_computation_provenance_rejects_wrong_snapshot_type() -> None:
    config = _config()
    source = _encoding()
    metadata = _metadata(
        config,
        source,
    )

    with pytest.raises(
        TypeError
    ):
        build_temporal_attention_computation_provenance(
            source_encoding=source,
            config=config,
            execution_metadata=metadata,
            parameter_snapshot=object(),  # type: ignore[arg-type]
        )


# =============================================================================
# Signatures and import boundaries
# =============================================================================


def test_primary_provenance_signatures_are_explicit() -> None:
    assert tuple(
        inspect.signature(
            temporal_attention_architecture_fingerprint
        ).parameters
    ) == (
        "config",
        "extra_architecture_metadata",
        "implementation_version",
    )

    assert tuple(
        inspect.signature(
            validate_temporal_attention_module_source_compatibility
        ).parameters
    ) == (
        "module",
        "source_encoding",
        "config",
    )

    assert tuple(
        inspect.signature(
            build_temporal_attention_computation_provenance
        ).parameters
    ) == (
        "source_encoding",
        "config",
        "execution_metadata",
        "parameter_snapshot",
        "extra_architecture_metadata",
        "extra_lineage_metadata",
        "operation_name",
        "implementation_version",
    )


def test_importing_schemas_does_not_import_deferred_memory_packages() -> None:
    package_prefix = (
        "urban_resilience_models."
        "v2_hazard_conditioned_functional_ugnn"
    )

    forbidden_memory_prefixes = (
        f"{package_prefix}.memory.baseline_encoders",
        f"{package_prefix}.memory.recurrent_memory_encoder",
        f"{package_prefix}.memory.transformer_encoder",
        f"{package_prefix}.memory.urban_memory_encoder",
        f"{package_prefix}.memory.hazard_queried_memory",
    )

    allowed_hazard_prefixes = (
        f"{package_prefix}.hazard.hazard_registry",
        f"{package_prefix}.hazard.hazard_embeddings",
        f"{package_prefix}.hazard.hazard_query_encoder",
    )

    probe = (
        "import importlib\n"
        "import sys\n"
        f"target_module = {schemas_module.__name__!r}\n"
        f"package_prefix = {package_prefix!r}\n"
        f"forbidden_memory_prefixes = "
        f"{forbidden_memory_prefixes!r}\n"
        f"allowed_hazard_prefixes = "
        f"{allowed_hazard_prefixes!r}\n"
        "before = set(sys.modules)\n"
        "importlib.import_module(target_module)\n"
        "newly_loaded = set(sys.modules) - before\n"
        "\n"
        "def is_module_or_child(module_name, prefix):\n"
        "    return (\n"
        "        module_name == prefix\n"
        "        or module_name.startswith(prefix + '.')\n"
        "    )\n"
        "\n"
        "violations = []\n"
        "for module_name in sorted(newly_loaded):\n"
        "    if any(\n"
        "        is_module_or_child(module_name, prefix)\n"
        "        for prefix in forbidden_memory_prefixes\n"
        "    ):\n"
        "        violations.append(module_name)\n"
        "        continue\n"
        "\n"
        "    hazard_prefix = package_prefix + '.hazard'\n"
        "    if module_name.startswith(hazard_prefix + '.'):\n"
        "        if not any(\n"
        "            is_module_or_child(module_name, prefix)\n"
        "            for prefix in allowed_hazard_prefixes\n"
        "        ):\n"
        "            violations.append(module_name)\n"
        "\n"
        "if violations:\n"
        "    print('\\n'.join(violations))\n"
        "    raise SystemExit(1)\n"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            probe,
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, (
        "Importing temporal_attention.schemas loaded deferred "
        "implementation packages in an isolated interpreter.\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


# =============================================================================
# CUDA reconstruction and compatibility
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
@pytest.mark.parametrize(
    (
        "module_factory",
        "config",
    ),
    (
        (
            lambda device: UniformModule().to(
                device=device
            ),
            _config(),
        ),
        (
            lambda device: GlobalModule(
                device=device
            ),
            _global_config(),
        ),
        (
            lambda device: ConditionedModule(
                device=device
            ),
            _conditioned_config(),
        ),
    ),
)
def test_cuda_module_source_and_metadata_compatibility(
    module_factory,
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding(
        device="cuda",
    )
    device = source.device
    module = module_factory(
        device
    )

    validate_temporal_attention_module_source_compatibility(
        module,
        source,
        config,
    )

    metadata = _metadata(
        config,
        source,
    )
    assert metadata.device == device

    computation = build_temporal_attention_computation_provenance(
        source_encoding=source,
        config=config,
        execution_metadata=metadata,
    )
    assert computation.lineage.lineage_metadata[
        "source_device"
    ] == str(
        device
    )
