"""
Consolidated tests for Phase 7 Transformer contracts and provenance.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    transformer_encoder/
                        test_transformer_contracts_provenance.py

Modules under test:
    memory/transformer_encoder/schemas.py
    memory/transformer_encoder/_provenance.py
    memory/config.py

The suite intentionally concentrates contract, lineage, trace, and snapshot
security tests in one file. Numerical attention, masking, and block execution
belong to later consolidated suites.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import inspect

import pytest
import torch
from torch import nn

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder._provenance as transformer_provenance_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.schemas as transformer_schemas_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    CANONICAL_TRANSFORMER_POSITIONAL_ENCODING_KINDS,
    MEMORY_CONFIG_SCHEMA_VERSION,
    MemoryActivation,
    TransformerPositionalEncodingKind,
    TransformerSequenceEncoderConfig,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.history_inputs import (
    HistoricalSequenceInputs,
    HistoryZeroLengthPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.provenance import (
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
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder._provenance import (
    TRANSFORMER_COMPONENT_KIND,
    TRANSFORMER_COMPONENT_NAME,
    TRANSFORMER_OPERATION_NAME,
    TRANSFORMER_PROVENANCE_IMPLEMENTATION_VERSION,
    build_parameter_snapshot_provenance,
    build_transformer_architecture_provenance,
    build_transformer_computation_provenance,
    canonical_transformer_component_kind,
    canonical_transformer_component_name,
    canonical_transformer_operation_name,
    count_module_parameters,
    module_parameter_snapshot_fingerprint,
    transformer_architecture_configuration_fingerprint,
    transformer_architecture_fingerprint,
    transformer_architecture_metadata,
    transformer_attention_direction,
    transformer_execution_lineage_metadata,
    transformer_normalization_order,
    transformer_position_policy_metadata,
    validate_config_against_execution_metadata,
    validate_parameter_snapshot_provenance,
    validate_transformer_module_source_compatibility,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.schemas import (
    CANONICAL_TRANSFORMER_ATTENTION_DIRECTIONS,
    CANONICAL_TRANSFORMER_ATTENTION_EXECUTION_PATHS,
    CANONICAL_TRANSFORMER_ATTENTION_PROBABILITY_SEMANTICS,
    CANONICAL_TRANSFORMER_PADDING_POLICIES,
    CANONICAL_TRANSFORMER_TRACE_POLICIES,
    TRANSFORMER_ATTENTION_MASK_POLARITY,
    TRANSFORMER_ATTENTION_PROBABILITY_ROW_POLICY,
    TRANSFORMER_ATTENTION_SUMMARY_SCHEMA_VERSION,
    TRANSFORMER_ATTENTION_TRACE_AXIS_ORDER,
    TRANSFORMER_ATTENTION_TRACE_SCHEMA_VERSION,
    TRANSFORMER_CANONICAL_PADDING_DIRECTION,
    TRANSFORMER_EXECUTION_METADATA_SCHEMA_VERSION,
    TRANSFORMER_LAYER_TRACE_SCHEMA_VERSION,
    TRANSFORMER_NEAR_ONE_HOT_THRESHOLD,
    TRANSFORMER_SCHEMAS_VERSION,
    TRANSFORMER_SEQUENCE_ENCODER_RUN_SCHEMA_VERSION,
    TRANSFORMER_ZERO_HISTORY_TRACE_POLICY,
    TransformerAttentionDirection,
    TransformerAttentionExecutionPath,
    TransformerAttentionProbabilitySemantics,
    TransformerAttentionSummary,
    TransformerAttentionTrace,
    TransformerCanonicalPaddingPolicy,
    TransformerEncoderRun,
    TransformerExecutionMetadata,
    TransformerLayerAttentionTrace,
    TransformerLayerTrace,
    TransformerRun,
    TransformerSequenceEncoderRun,
    TransformerTrace,
    TransformerTracePolicy,
    _CanonicalTransformerBatch,
)


N = 6
T = 4
D = 2
H = 4
LAYERS = 2
HEADS = 2
LENGTHS = (2, 0, 4, 1, 3, 2)


# =============================================================================
# Shared factories
# =============================================================================


def _length_tensor(
    lengths: tuple[int, ...] = LENGTHS,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    return torch.tensor(
        lengths,
        dtype=torch.long,
        device=device,
    )


def _mask_from_lengths(
    lengths: torch.Tensor,
    *,
    sequence_length: int = T,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
) -> torch.Tensor:
    mask = torch.zeros(
        int(lengths.numel()),
        sequence_length,
        dtype=torch.bool,
        device=lengths.device,
    )

    for node_index, length_value in enumerate(lengths.tolist()):
        length = int(length_value)
        if length == 0:
            continue
        if padding_direction == TemporalPaddingDirection.LEFT:
            mask[node_index, sequence_length - length :] = True
        else:
            mask[node_index, :length] = True

    return mask


def _history(
    *,
    lengths: tuple[int, ...] = LENGTHS,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    source_suffix: str = "base",
) -> HistoricalSequenceInputs:
    length_tensor = _length_tensor(lengths, device=device)
    node_count = int(length_tensor.numel())
    mask = _mask_from_lengths(
        length_tensor,
        padding_direction=padding_direction,
    )
    history = torch.zeros(
        node_count,
        T,
        D,
        dtype=dtype,
        device=device,
    )
    coordinates = torch.zeros(
        node_count,
        T,
        dtype=dtype,
        device=device,
    )

    next_value = 1.0
    for node_index in range(node_count):
        valid_positions = torch.nonzero(
            mask[node_index],
            as_tuple=False,
        ).flatten()
        logical_length = int(valid_positions.numel())
        for logical_index, temporal_index in enumerate(
            valid_positions.tolist()
        ):
            history[node_index, temporal_index] = torch.tensor(
                (next_value, next_value + 0.5),
                dtype=dtype,
                device=device,
            )
            coordinates[node_index, temporal_index] = float(
                logical_index - logical_length
            )
            next_value += 1.0

    return HistoricalSequenceInputs(
        history=history,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=tuple(f"node-{index}" for index in range(node_count)),
            node_batch_index=torch.zeros(
                node_count,
                dtype=torch.long,
                device=device,
            ),
            graph_count=1,
            graph_ids=("graph-0",),
            source_fingerprint=f"transformer-node-axis-{source_suffix}",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=("feature-0", "feature-1"),
            source_fingerprint=f"transformer-feature-axis-{source_suffix}",
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="transformer-contract-panel",
            source_kind="historical-node-sequence",
            source_fingerprint=f"transformer-source-{source_suffix}",
            preprocessing_fingerprint=(
                f"transformer-preprocessing-{source_suffix}"
            ),
        ),
        padding_direction=padding_direction,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            if any(length == 0 for length in lengths)
            else HistoryZeroLengthPolicy.ERROR
        ),
    )


def _all_zero_history(
    *,
    node_count: int = 3,
    dtype: torch.dtype = torch.float64,
) -> HistoricalSequenceInputs:
    return _history(
        lengths=tuple(0 for _ in range(node_count)),
        dtype=dtype,
        source_suffix="all-zero",
    )


def _config(
    *,
    positional_encoding: TransformerPositionalEncodingKind = (
        TransformerPositionalEncodingKind.SINUSOIDAL
    ),
    causal_attention: bool = True,
    num_layers: int = LAYERS,
    num_heads: int = HEADS,
    dropout: float = 0.1,
    attention_dropout: float = 0.0,
    norm_first: bool = True,
    max_sequence_length: int | None = None,
) -> TransformerSequenceEncoderConfig:
    if (
        positional_encoding
        in {
            TransformerPositionalEncodingKind.LEARNED,
            TransformerPositionalEncodingKind.LEARNED_RELATIVE,
        }
        and max_sequence_length is None
    ):
        max_sequence_length = 16

    return TransformerSequenceEncoderConfig(
        input_dim=D,
        model_dim=H,
        num_layers=num_layers,
        num_heads=num_heads,
        feed_forward_dim=8,
        dropout=dropout,
        attention_dropout=attention_dropout,
        activation=MemoryActivation.GELU,
        positional_encoding=positional_encoding,
        causal_attention=causal_attention,
        norm_first=norm_first,
        use_bias=True,
        max_sequence_length=max_sequence_length,
    )


def _execution_metadata(
    history: HistoricalSequenceInputs,
    *,
    config: TransformerSequenceEncoderConfig | None = None,
    trace_policy: TransformerTracePolicy = TransformerTracePolicy.FULL,
    training: bool = False,
    attention_execution_path: (
        TransformerAttentionExecutionPath | None
    ) = None,
    canonicalization_version: str = "right-padding-v1",
) -> TransformerExecutionMetadata:
    if config is None:
        config = _config()

    lengths = history.valid_lengths
    nonempty = torch.nonzero(lengths > 0, as_tuple=False).flatten()
    zero_history = torch.nonzero(lengths == 0, as_tuple=False).flatten()
    all_zero = int(nonempty.numel()) == 0

    if attention_execution_path is None:
        if all_zero:
            attention_execution_path = (
                TransformerAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
            )
        elif trace_policy == TransformerTracePolicy.NONE:
            attention_execution_path = (
                TransformerAttentionExecutionPath.SDPA_FAST
            )
        else:
            attention_execution_path = (
                TransformerAttentionExecutionPath.MANUAL_PROBABILITY
            )

    computed_probabilities = (
        not all_zero
        and trace_policy
        in {
            TransformerTracePolicy.SUMMARY,
            TransformerTracePolicy.FULL,
        }
    )

    return TransformerExecutionMetadata(
        history_lengths=lengths,
        nonempty_node_indices=nonempty,
        zero_history_node_indices=zero_history,
        original_padding_direction=history.padding_direction,
        canonical_padding_policy=(
            TransformerCanonicalPaddingPolicy.RIGHT_PADDED_VALID_PREFIX
        ),
        attention_direction=transformer_attention_direction(config),
        position_policy=config.positional_encoding,
        trace_policy=trace_policy,
        attention_execution_path=attention_execution_path,
        training=training,
        attention_dropout_active=(
            training and config.attention_dropout > 0.0
        ),
        feed_forward_dropout_active=(training and config.dropout > 0.0),
        residual_dropout_active=(training and config.dropout > 0.0),
        all_zero_history_short_circuit=all_zero,
        attention_kernel_executed=not all_zero,
        trace_contains_computed_probabilities=computed_probabilities,
        canonicalization_version=canonicalization_version,
        storage_sequence_length=history.sequence_length,
        max_valid_length=int(lengths.max().item()),
        num_layers=config.num_layers,
        num_heads=config.num_heads,
    )


def _summary(
    metadata: TransformerExecutionMetadata,
) -> TransformerAttentionSummary:
    valid_query_count = metadata.expected_attention_row_count

    if valid_query_count == 0:
        return TransformerAttentionSummary(
            valid_query_count=0,
            mean_entropy=None,
            mean_normalized_entropy=None,
            mean_max_probability=None,
            maximum_row_normalization_error=None,
            maximum_invalid_key_mass=None,
            maximum_padded_query_mass=None,
            maximum_future_mass=None,
            near_one_hot_fraction=None,
        )

    return TransformerAttentionSummary(
        valid_query_count=valid_query_count,
        mean_entropy=0.5,
        mean_normalized_entropy=0.4,
        mean_max_probability=0.7,
        maximum_row_normalization_error=0.0,
        maximum_invalid_key_mass=0.0,
        maximum_padded_query_mass=0.0,
        maximum_future_mass=(
            0.0
            if metadata.attention_direction
            == TransformerAttentionDirection.CAUSAL
            else None
        ),
        near_one_hot_fraction=0.0,
    )


def _source_aligned_probabilities(
    history: HistoricalSequenceInputs,
    *,
    num_heads: int = HEADS,
    attention_direction: TransformerAttentionDirection = (
        TransformerAttentionDirection.CAUSAL
    ),
) -> torch.Tensor:
    probabilities = torch.zeros(
        history.node_count,
        num_heads,
        history.sequence_length,
        history.sequence_length,
        dtype=history.dtype,
        device=history.device,
    )

    for node_index in range(history.node_count):
        valid = torch.nonzero(
            history.timestep_mask[node_index],
            as_tuple=False,
        ).flatten().tolist()

        for query_position in valid:
            keys = [
                key_position
                for key_position in valid
                if (
                    attention_direction
                    == TransformerAttentionDirection.BIDIRECTIONAL
                    or key_position <= query_position
                )
            ]
            probabilities[
                node_index,
                :,
                query_position,
                keys,
            ] = 1.0 / len(keys)

    return probabilities


def _attention_trace(
    history: HistoricalSequenceInputs,
    metadata: TransformerExecutionMetadata,
) -> TransformerAttentionTrace:
    summary = _summary(metadata)

    if metadata.trace_policy == TransformerTracePolicy.SUMMARY:
        return TransformerAttentionTrace(
            trace_policy=TransformerTracePolicy.SUMMARY,
            probabilities=None,
            summary=summary,
            probability_semantics=(
                TransformerAttentionProbabilitySemantics
                .PRE_DROPOUT_NORMALIZED
                if metadata.trace_contains_computed_probabilities
                else None
            ),
            contains_computed_probabilities=(
                metadata.trace_contains_computed_probabilities
            ),
        )

    assert metadata.trace_policy == TransformerTracePolicy.FULL

    if metadata.trace_contains_computed_probabilities:
        probabilities = _source_aligned_probabilities(
            history,
            num_heads=metadata.num_heads,
            attention_direction=metadata.attention_direction,
        )
    else:
        probabilities = torch.zeros(
            history.node_count,
            metadata.num_heads,
            history.sequence_length,
            history.sequence_length,
            dtype=history.dtype,
            device=history.device,
        )

    return TransformerAttentionTrace(
        trace_policy=TransformerTracePolicy.FULL,
        probabilities=probabilities,
        summary=summary,
        probability_semantics=(
            TransformerAttentionProbabilitySemantics.PRE_DROPOUT_NORMALIZED
            if metadata.trace_contains_computed_probabilities
            else None
        ),
        contains_computed_probabilities=(
            metadata.trace_contains_computed_probabilities
        ),
        all_zero_placeholder_used=(
            not metadata.trace_contains_computed_probabilities
        ),
    )


def _public_output(
    history: HistoricalSequenceInputs,
    metadata: TransformerExecutionMetadata,
    *,
    config: TransformerSequenceEncoderConfig | None = None,
) -> TemporalSequenceEncoding:
    if config is None:
        config = _config(
            causal_attention=(
                metadata.attention_direction
                == TransformerAttentionDirection.CAUSAL
            ),
            num_layers=metadata.num_layers,
            num_heads=metadata.num_heads,
        )

    all_zero = metadata.all_zero_history_short_circuit
    provenance = build_transformer_computation_provenance(
        source_history=history,
        config=config,
        execution_metadata=metadata,
        input_adapter_executed=not all_zero,
        positional_encoding_executed=not all_zero,
        transformer_blocks_executed=not all_zero,
        final_normalization_executed=not all_zero,
    )

    values = torch.zeros(
        history.node_count,
        history.sequence_length,
        config.output_dim,
        dtype=history.dtype,
        device=history.device,
    )
    values[history.timestep_mask] = 1.0

    return TemporalSequenceEncoding(
        encoded_sequence=values,
        source_history=history,
        encoder_kind=TemporalSequenceEncoderKind.TRANSFORMER,
        computation_provenance=provenance,
    )


def _run(
    *,
    history: HistoricalSequenceInputs | None = None,
    config: TransformerSequenceEncoderConfig | None = None,
    trace_policy: TransformerTracePolicy = TransformerTracePolicy.FULL,
    training: bool = False,
) -> TransformerEncoderRun:
    if history is None:
        history = _history()
    if config is None:
        config = _config()

    metadata = _execution_metadata(
        history,
        config=config,
        trace_policy=trace_policy,
        training=training,
    )
    output = _public_output(
        history,
        metadata,
        config=config,
    )

    layer_traces: tuple[TransformerLayerTrace, ...]
    if trace_policy == TransformerTracePolicy.NONE:
        layer_traces = ()
    else:
        layer_traces = tuple(
            TransformerLayerTrace(
                layer_index=layer_index,
                attention=_attention_trace(history, metadata),
            )
            for layer_index in range(config.num_layers)
        )

    return TransformerEncoderRun(
        public_output=output,
        execution_metadata=metadata,
        layer_traces=layer_traces,
    )


def _canonical_batch(
    *,
    requires_grad: bool = False,
) -> _CanonicalTransformerBatch:
    values = torch.tensor(
        [
            [[1.0, 1.5], [2.0, 2.5], [0.0, 0.0], [0.0, 0.0]],
            [[3.0, 3.5], [4.0, 4.5], [5.0, 5.5], [6.0, 6.5]],
            [[7.0, 7.5], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=torch.float64,
        requires_grad=requires_grad,
    )
    lengths = torch.tensor((2, 4, 1), dtype=torch.long)
    mask = _mask_from_lengths(lengths)
    source_positions = torch.tensor(
        [
            [2, 3, 0, 0],
            [0, 1, 2, 3],
            [3, 0, 0, 0],
        ],
        dtype=torch.long,
    )

    return _CanonicalTransformerBatch(
        values=values,
        timestep_mask=mask,
        lengths=lengths,
        nonempty_node_indices=torch.tensor((0, 2, 4), dtype=torch.long),
        canonical_to_source_positions=source_positions,
        source_node_count=N,
        original_padding_direction=TemporalPaddingDirection.LEFT,
    )


# =============================================================================
# Configuration, vocabulary, aliases, and import boundaries
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        MEMORY_CONFIG_SCHEMA_VERSION,
        TRANSFORMER_SCHEMAS_VERSION,
        TRANSFORMER_EXECUTION_METADATA_SCHEMA_VERSION,
        TRANSFORMER_ATTENTION_SUMMARY_SCHEMA_VERSION,
        TRANSFORMER_ATTENTION_TRACE_SCHEMA_VERSION,
        TRANSFORMER_LAYER_TRACE_SCHEMA_VERSION,
        TRANSFORMER_SEQUENCE_ENCODER_RUN_SCHEMA_VERSION,
        TRANSFORMER_ATTENTION_TRACE_AXIS_ORDER,
        TRANSFORMER_ATTENTION_MASK_POLARITY,
        TRANSFORMER_ATTENTION_PROBABILITY_ROW_POLICY,
        TRANSFORMER_ZERO_HISTORY_TRACE_POLICY,
        TRANSFORMER_COMPONENT_NAME,
        TRANSFORMER_COMPONENT_KIND,
        TRANSFORMER_OPERATION_NAME,
        TRANSFORMER_PROVENANCE_IMPLEMENTATION_VERSION,
    ),
)
def test_identity_and_policy_strings_are_nonempty(value: str) -> None:
    assert isinstance(value, str)
    assert value.strip()


def test_transformer_vocabularies_are_exact() -> None:
    assert CANONICAL_TRANSFORMER_POSITIONAL_ENCODING_KINDS == (
        "none",
        "sinusoidal",
        "learned",
        "learned_relative",
        "relative_time_mlp",
    )
    assert CANONICAL_TRANSFORMER_TRACE_POLICIES == (
        "none",
        "summary",
        "full",
    )
    assert CANONICAL_TRANSFORMER_ATTENTION_EXECUTION_PATHS == (
        "sdpa_fast",
        "manual_probability",
        "all_zero_short_circuit",
    )
    assert CANONICAL_TRANSFORMER_ATTENTION_PROBABILITY_SEMANTICS == (
        "pre_dropout_normalized_attention_probabilities",
    )
    assert CANONICAL_TRANSFORMER_PADDING_POLICIES == (
        "right_padded_valid_prefix",
    )
    assert CANONICAL_TRANSFORMER_ATTENTION_DIRECTIONS == (
        "bidirectional",
        "causal",
    )


def test_transformer_config_default_and_learned_relative_contract() -> None:
    default = TransformerSequenceEncoderConfig()
    assert default.positional_encoding == (
        TransformerPositionalEncodingKind.SINUSOIDAL
    )
    assert default.schema_encoder_kind == (
        TemporalSequenceEncoderKind.TRANSFORMER
    )
    assert default.output_dim == default.model_dim

    learned_relative = TransformerSequenceEncoderConfig(
        positional_encoding=(
            TransformerPositionalEncodingKind.LEARNED_RELATIVE
        ),
        max_sequence_length=16,
    )
    assert learned_relative.max_sequence_length == 16

    with pytest.raises(ValueError, match="max_sequence_length"):
        TransformerSequenceEncoderConfig(
            positional_encoding=(
                TransformerPositionalEncodingKind.LEARNED_RELATIVE
            )
        )


def test_schema_aliases_preserve_exact_classes() -> None:
    assert TransformerSequenceEncoderRun is TransformerEncoderRun
    assert TransformerRun is TransformerEncoderRun
    assert TransformerTrace is TransformerAttentionTrace
    assert TransformerLayerAttentionTrace is TransformerLayerTrace


def test_schema_public_exports_exclude_private_canonical_batch() -> None:
    assert "_CanonicalTransformerBatch" not in transformer_schemas_module.__all__
    assert "TransformerEncoderRun" in transformer_schemas_module.__all__
    assert transformer_provenance_module.__all__ == ()


def test_transformer_contract_modules_do_not_import_hazard_graph_or_fusion() -> None:
    for module in (
        transformer_schemas_module,
        transformer_provenance_module,
    ):
        source = inspect.getsource(module)
        assert ".hazard" not in source
        assert ".fusion" not in source
        assert "message_passing" not in source


# =============================================================================
# Architecture and position provenance
# =============================================================================


@pytest.mark.parametrize(
    ("causal", "expected"),
    (
        (True, TransformerAttentionDirection.CAUSAL),
        (False, TransformerAttentionDirection.BIDIRECTIONAL),
    ),
)
def test_attention_direction_translates_retained_boolean(
    causal: bool,
    expected: TransformerAttentionDirection,
) -> None:
    assert transformer_attention_direction(
        _config(causal_attention=causal)
    ) == expected


@pytest.mark.parametrize(
    ("norm_first", "expected"),
    ((True, "pre_norm"), (False, "post_norm")),
)
def test_normalization_order_is_explicit(
    norm_first: bool,
    expected: str,
) -> None:
    assert transformer_normalization_order(
        _config(norm_first=norm_first)
    ) == expected


@pytest.mark.parametrize(
    "policy",
    tuple(TransformerPositionalEncodingKind),
)
def test_position_policy_metadata_is_explicit_and_json_safe(
    policy: TransformerPositionalEncodingKind,
) -> None:
    metadata = transformer_position_policy_metadata(
        _config(positional_encoding=policy)
    )

    assert metadata["positional_encoding"] == policy.value
    assert isinstance(metadata["position_policy_version"], str)
    assert metadata["position_policy_version"]

    if policy == TransformerPositionalEncodingKind.LEARNED_RELATIVE:
        assert metadata["max_sequence_length"] == 16
        assert metadata["max_relative_distance"] == 15
        assert metadata["position_added_to_attention_logits"] is True
        assert metadata["position_added_to_inputs"] is False
    elif policy == TransformerPositionalEncodingKind.LEARNED:
        assert metadata["max_sequence_length"] == 16
        assert metadata["position_added_to_inputs"] is True
    elif policy == TransformerPositionalEncodingKind.RELATIVE_TIME_MLP:
        assert metadata["position_uses_temporal_coordinates"] is True
    elif policy == TransformerPositionalEncodingKind.SINUSOIDAL:
        assert metadata["position_uses_logical_sequence_index"] is True
        assert metadata["position_added_to_inputs"] is True
    else:
        assert metadata["position_added_to_inputs"] is False
        assert metadata["position_added_to_attention_logits"] is False


def test_architecture_metadata_uses_explicit_allowlist() -> None:
    metadata = transformer_architecture_metadata(_config())

    assert metadata["schema_encoder_kind"] == "transformer"
    assert metadata["head_dim"] == H // HEADS
    assert metadata["input_projection_always_learned"] is True
    assert metadata["final_encoder_normalization"] is True
    assert metadata["cross_node_attention"] is False
    assert metadata["hazard_conditioned"] is False
    assert "trace_policy" not in metadata
    assert "attention_execution_path" not in metadata
    assert "training" not in metadata


def test_architecture_fingerprint_is_deterministic_and_semantic() -> None:
    base = _config()
    assert transformer_architecture_fingerprint(base) == (
        transformer_architecture_fingerprint(base)
    )
    assert transformer_architecture_configuration_fingerprint(base) == (
        transformer_architecture_configuration_fingerprint(base)
    )

    variants = (
        _config(causal_attention=False),
        _config(dropout=0.2),
        _config(attention_dropout=0.2),
        _config(positional_encoding=TransformerPositionalEncodingKind.NONE),
        _config(norm_first=False),
    )
    base_fingerprint = transformer_architecture_fingerprint(base)
    assert all(
        transformer_architecture_fingerprint(variant) != base_fingerprint
        for variant in variants
    )


def test_architecture_provenance_matches_helpers() -> None:
    config = _config()
    provenance = build_transformer_architecture_provenance(config)

    assert provenance.component_name == canonical_transformer_component_name()
    assert provenance.component_kind == canonical_transformer_component_kind()
    assert canonical_transformer_operation_name() == TRANSFORMER_OPERATION_NAME
    assert provenance.architecture_fingerprint == (
        transformer_architecture_fingerprint(config)
    )
    assert provenance.configuration_fingerprint == (
        transformer_architecture_configuration_fingerprint(config)
    )
    assert provenance.implementation_version == (
        TRANSFORMER_PROVENANCE_IMPLEMENTATION_VERSION
    )


def test_extra_architecture_metadata_cannot_override_frozen_keys() -> None:
    with pytest.raises(ValueError, match="cannot override frozen keys"):
        transformer_architecture_fingerprint(
            _config(),
            extra_architecture_metadata={"model_dim": 999},
        )


# =============================================================================
# Execution metadata contracts
# =============================================================================


def test_execution_metadata_clones_and_detaches_index_tensors() -> None:
    history = _history()
    lengths = history.valid_lengths.clone().requires_grad_(False)
    nonempty = torch.tensor((0, 2, 3, 4, 5), dtype=torch.long)
    zero = torch.tensor((1,), dtype=torch.long)

    metadata = TransformerExecutionMetadata(
        history_lengths=lengths,
        nonempty_node_indices=nonempty,
        zero_history_node_indices=zero,
        original_padding_direction=history.padding_direction,
        canonical_padding_policy=(
            TransformerCanonicalPaddingPolicy.RIGHT_PADDED_VALID_PREFIX
        ),
        attention_direction=TransformerAttentionDirection.CAUSAL,
        position_policy=TransformerPositionalEncodingKind.SINUSOIDAL,
        trace_policy=TransformerTracePolicy.NONE,
        attention_execution_path=TransformerAttentionExecutionPath.SDPA_FAST,
        training=False,
        attention_dropout_active=False,
        feed_forward_dropout_active=False,
        residual_dropout_active=False,
        all_zero_history_short_circuit=False,
        attention_kernel_executed=True,
        trace_contains_computed_probabilities=False,
        canonicalization_version="v1",
        storage_sequence_length=T,
        max_valid_length=4,
        num_layers=LAYERS,
        num_heads=HEADS,
    )

    assert metadata.history_lengths is not lengths
    assert metadata.nonempty_node_indices is not nonempty
    assert metadata.zero_history_node_indices is not zero
    assert metadata.history_lengths.grad_fn is None

    lengths[0] = 0
    nonempty[0] = 5
    assert metadata.history_lengths.tolist() == list(LENGTHS)
    assert metadata.nonempty_node_indices.tolist() == [0, 2, 3, 4, 5]


def test_execution_metadata_properties_and_fingerprint_are_consistent() -> None:
    metadata = _execution_metadata(
        _history(),
        trace_policy=TransformerTracePolicy.FULL,
    )

    assert metadata.source_node_count == N
    assert metadata.nonempty_node_count == 5
    assert metadata.zero_history_count == 1
    assert metadata.has_zero_history is True
    assert metadata.all_zero_history is False
    assert metadata.total_valid_timestep_count == sum(LENGTHS)
    assert metadata.expected_attention_row_count == sum(LENGTHS) * HEADS
    assert metadata.canonical_padding_direction == (
        TemporalPaddingDirection.RIGHT
    )
    assert metadata.fingerprint() == metadata.fingerprint()
    assert metadata.value_fingerprint() != ""


@pytest.mark.parametrize(
    ("change", "message"),
    (
        (
            {"nonempty_node_indices": torch.tensor((0, 2, 3, 4))},
            "partition",
        ),
        (
            {"zero_history_node_indices": torch.tensor((1, 1))},
            "partition|strictly increasing|unique",
        ),
        ({"max_valid_length": 3}, r"max\(history_lengths\)"),
        ({"storage_sequence_length": 3}, "cannot exceed"),
        ({"all_zero_history_short_circuit": True}, "exactly match"),
    ),
)
def test_execution_metadata_rejects_invalid_source_partition(
    change: dict[str, object],
    message: str,
) -> None:
    metadata = _execution_metadata(_history())
    with pytest.raises(ValueError, match=message):
        metadata.replace(**change)


@pytest.mark.parametrize(
    ("change", "message"),
    (
        (
            {"trace_policy": TransformerTracePolicy.FULL},
            "sdpa_fast.*trace_policy",
        ),
        (
            {"attention_kernel_executed": False},
            "must report attention execution",
        ),
        (
            {"trace_contains_computed_probabilities": True},
            "does not retain probabilities",
        ),
    ),
)
def test_sdpa_execution_metadata_rejects_impossible_trace_claims(
    change: dict[str, object],
    message: str,
) -> None:
    metadata = _execution_metadata(
        _history(),
        trace_policy=TransformerTracePolicy.NONE,
    )
    with pytest.raises(ValueError, match=message):
        metadata.replace(**change)


def test_manual_execution_requires_summary_or_full_computed_trace() -> None:
    metadata = _execution_metadata(
        _history(),
        trace_policy=TransformerTracePolicy.FULL,
    )

    with pytest.raises(ValueError, match="requires summary or full"):
        metadata.replace(trace_policy=TransformerTracePolicy.NONE)

    with pytest.raises(ValueError, match="must report computed"):
        metadata.replace(trace_contains_computed_probabilities=False)


def test_dropout_activity_requires_training() -> None:
    metadata = _execution_metadata(_history())
    with pytest.raises(ValueError, match="requires training"):
        metadata.replace(attention_dropout_active=True)
    with pytest.raises(ValueError, match="requires training"):
        metadata.replace(feed_forward_dropout_active=True)
    with pytest.raises(ValueError, match="requires training"):
        metadata.replace(residual_dropout_active=True)


def test_all_zero_execution_metadata_requires_short_circuit_path() -> None:
    history = _all_zero_history()
    metadata = _execution_metadata(
        history,
        trace_policy=TransformerTracePolicy.FULL,
    )

    assert metadata.all_zero_history is True
    assert metadata.attention_execution_path == (
        TransformerAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert metadata.attention_kernel_executed is False
    assert metadata.trace_contains_computed_probabilities is False
    assert metadata.expected_attention_row_count == 0

    with pytest.raises(ValueError, match="sdpa_fast|all-zero-history"):
        metadata.replace(
            attention_execution_path=(
                TransformerAttentionExecutionPath.SDPA_FAST
            ),
            trace_policy=TransformerTracePolicy.NONE,
        )


# =============================================================================
# Attention summary, trace, and layer contracts
# =============================================================================


def test_zero_query_summary_requires_all_metrics_absent() -> None:
    summary = _summary(
        _execution_metadata(
            _all_zero_history(),
            trace_policy=TransformerTracePolicy.FULL,
        )
    )
    assert summary.has_probability_metrics is False

    with pytest.raises(ValueError, match="must be None"):
        summary.replace(mean_entropy=0.0)


def test_positive_summary_requires_metrics_and_valid_ranges() -> None:
    summary = _summary(_execution_metadata(_history()))
    assert summary.has_probability_metrics is True
    assert summary.near_one_hot_threshold == TRANSFORMER_NEAR_ONE_HOT_THRESHOLD

    with pytest.raises(ValueError, match="required"):
        summary.replace(mean_entropy=None)
    with pytest.raises(ValueError, match="nonnegative"):
        summary.replace(mean_entropy=-0.1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        summary.replace(mean_max_probability=1.5)


def test_summary_trace_retains_no_probability_tensor() -> None:
    history = _history()
    metadata = _execution_metadata(
        history,
        trace_policy=TransformerTracePolicy.SUMMARY,
    )
    trace = _attention_trace(history, metadata)

    assert trace.trace_policy == TransformerTracePolicy.SUMMARY
    assert trace.probabilities is None
    assert trace.contains_computed_probabilities is True
    assert trace.probability_semantics == (
        TransformerAttentionProbabilitySemantics.PRE_DROPOUT_NORMALIZED
    )

    with pytest.raises(ValueError, match="must not retain"):
        trace.replace(
            probabilities=torch.zeros(N, HEADS, T, T, dtype=torch.float64)
        )


def test_full_trace_clones_detaches_and_preserves_per_head_shape() -> None:
    history = _history()
    metadata = _execution_metadata(history)
    probabilities = _source_aligned_probabilities(history)

    with pytest.raises(ValueError, match="detached"):
        TransformerAttentionTrace(
            trace_policy=TransformerTracePolicy.FULL,
            probabilities=probabilities.clone().requires_grad_(),
            summary=_summary(metadata),
            probability_semantics=(
                TransformerAttentionProbabilitySemantics
                .PRE_DROPOUT_NORMALIZED
            ),
            contains_computed_probabilities=True,
        )

    trace = TransformerAttentionTrace(
        trace_policy=TransformerTracePolicy.FULL,
        probabilities=probabilities,
        summary=_summary(metadata),
        probability_semantics=(
            TransformerAttentionProbabilitySemantics.PRE_DROPOUT_NORMALIZED
        ),
        contains_computed_probabilities=True,
    )

    assert trace.probabilities is not probabilities
    assert trace.probabilities is not None
    assert trace.probabilities.requires_grad is False
    assert trace.probabilities.grad_fn is None
    assert trace.node_count == N
    assert trace.num_heads == HEADS
    assert trace.sequence_length == T
    assert trace.axis_order == "node_head_query_key"

    probabilities.zero_()
    assert bool(torch.any(trace.probabilities != 0.0).item())


def test_noncomputed_full_trace_requires_exact_zero_placeholder() -> None:
    history = _all_zero_history()
    metadata = _execution_metadata(history)
    trace = _attention_trace(history, metadata)

    assert trace.all_zero_placeholder_used is True
    assert trace.contains_computed_probabilities is False
    assert trace.probability_semantics is None
    assert trace.probabilities is not None
    assert torch.count_nonzero(trace.probabilities).item() == 0

    invalid = trace.probabilities.clone()
    invalid[0, 0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="exactly zero"):
        trace.replace(probabilities=invalid)


def test_trace_none_is_represented_by_object_absence() -> None:
    with pytest.raises(ValueError, match="represented by no trace object"):
        TransformerAttentionTrace(
            trace_policy=TransformerTracePolicy.NONE,
            probabilities=None,
            summary=_summary(
                _execution_metadata(
                    _all_zero_history(),
                    trace_policy=TransformerTracePolicy.NONE,
                )
            ),
            probability_semantics=None,
            contains_computed_probabilities=False,
        )


def test_public_trace_flags_are_frozen_to_source_aligned_detached_per_head() -> None:
    trace = _attention_trace(_history(), _execution_metadata(_history()))

    with pytest.raises(ValueError, match="source-aligned"):
        trace.replace(source_aligned=False)
    with pytest.raises(ValueError, match="detached"):
        trace.replace(detached=False)
    with pytest.raises(ValueError, match="per-head"):
        trace.replace(head_averaged=True)


def test_layer_trace_requires_nonnegative_index_and_trace_object() -> None:
    attention = _attention_trace(_history(), _execution_metadata(_history()))
    layer = TransformerLayerTrace(0, attention)
    assert layer.trace_policy == TransformerTracePolicy.FULL

    with pytest.raises(ValueError, match="nonnegative"):
        layer.replace(layer_index=-1)
    with pytest.raises(TypeError, match="TransformerAttentionTrace"):
        TransformerLayerTrace(0, object())  # type: ignore[arg-type]


# =============================================================================
# Canonical batch contracts
# =============================================================================


def test_canonical_batch_preserves_autograd_values_and_clones_layout_metadata() -> None:
    values = torch.tensor(
        [
            [[1.0, 1.5], [2.0, 2.5], [0.0, 0.0], [0.0, 0.0]],
            [[3.0, 3.5], [4.0, 4.5], [5.0, 5.5], [6.0, 6.5]],
            [[7.0, 7.5], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    lengths = torch.tensor((2, 4, 1), dtype=torch.long)
    nonempty = torch.tensor((0, 2, 4), dtype=torch.long)
    positions = torch.tensor(
        ((2, 3, 0, 0), (0, 1, 2, 3), (3, 0, 0, 0)),
        dtype=torch.long,
    )
    batch = _CanonicalTransformerBatch(
        values=values,
        timestep_mask=_mask_from_lengths(lengths),
        lengths=lengths,
        nonempty_node_indices=nonempty,
        canonical_to_source_positions=positions,
        source_node_count=N,
        original_padding_direction=TemporalPaddingDirection.LEFT,
    )

    assert batch.values is values
    assert batch.values.requires_grad is True
    assert batch.lengths is not lengths
    assert batch.nonempty_node_indices is not nonempty
    assert batch.canonical_to_source_positions is not positions
    assert batch.nonempty_node_count == 3
    assert batch.sequence_length == T
    assert batch.feature_dim == D
    assert batch.canonical_padding_direction == TemporalPaddingDirection.RIGHT
    assert batch.canonical_padding_policy == (
        TransformerCanonicalPaddingPolicy.RIGHT_PADDED_VALID_PREFIX
    )


def test_canonical_batch_rejects_nonprefix_mask_and_padding_leakage() -> None:
    batch = _canonical_batch()

    bad_mask = batch.timestep_mask.clone()
    bad_mask[0] = torch.tensor((True, False, True, False))
    with pytest.raises(ValueError, match="right-padded valid-prefix"):
        batch.replace(timestep_mask=bad_mask)

    bad_values = batch.values.clone()
    bad_values[0, 2, 0] = 1.0
    with pytest.raises(ValueError, match="exactly zero"):
        batch.replace(values=bad_values)


def test_canonical_batch_rejects_invalid_source_position_mapping() -> None:
    batch = _canonical_batch()
    mapping = batch.canonical_to_source_positions.clone()
    mapping[0, :2] = torch.tensor((3, 2))

    with pytest.raises(ValueError, match="strictly increasing"):
        batch.replace(canonical_to_source_positions=mapping)


# =============================================================================
# Parameter snapshots and module/source compatibility
# =============================================================================


class _TinyTransformerLikeModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_projection = nn.Linear(D, H)
        self.output_projection = nn.Linear(H, H, bias=False)


class _NoFloatingStateModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "indices",
            torch.arange(3, dtype=torch.long),
        )


def test_parameter_count_and_snapshot_are_deterministic() -> None:
    module = _TinyTransformerLikeModule().double()
    parameter_count, trainable_count = count_module_parameters(module)
    expected = sum(parameter.numel() for parameter in module.parameters())

    assert parameter_count == expected
    assert trainable_count == expected
    assert module_parameter_snapshot_fingerprint(module) == (
        module_parameter_snapshot_fingerprint(module)
    )

    snapshot = build_parameter_snapshot_provenance(
        module,
        checkpoint_id="checkpoint-7",
        checkpoint_fingerprint="checkpoint-fingerprint-7",
        training_step=42,
    )
    assert snapshot.parameter_count == expected
    assert snapshot.trainable_parameter_count == expected
    assert snapshot.checkpoint_id == "checkpoint-7"
    validate_parameter_snapshot_provenance(module, snapshot)


def test_parameter_snapshot_detects_parameter_mutation() -> None:
    module = _TinyTransformerLikeModule().double()
    snapshot = build_parameter_snapshot_provenance(module)

    with torch.no_grad():
        next(module.parameters()).add_(1.0)

    with pytest.raises(ValueError, match="stale|different"):
        validate_parameter_snapshot_provenance(module, snapshot)


def test_parameter_snapshot_rejects_wrong_counts_before_hash() -> None:
    module = _TinyTransformerLikeModule().double()
    snapshot = build_parameter_snapshot_provenance(module)
    wrong = MemoryParameterSnapshotProvenance(
        parameter_snapshot_fingerprint=(
            snapshot.parameter_snapshot_fingerprint
        ),
        parameter_count=(snapshot.parameter_count or 0) + 1,
        trainable_parameter_count=snapshot.trainable_parameter_count,
    )

    with pytest.raises(ValueError, match="parameter_count"):
        validate_parameter_snapshot_provenance(module, wrong)


def test_module_source_compatibility_checks_dimension_dtype_and_reference_state() -> None:
    history = _history(dtype=torch.float64)
    module = _TinyTransformerLikeModule().double()

    validate_transformer_module_source_compatibility(
        module,
        history,
        expected_input_dim=D,
    )

    with pytest.raises(ValueError, match="feature dimension"):
        validate_transformer_module_source_compatibility(
            module,
            history,
            expected_input_dim=D + 1,
        )

    with pytest.raises(ValueError, match="dtype mismatch"):
        validate_transformer_module_source_compatibility(
            module.float(),
            history,
            expected_input_dim=D,
        )

    no_state = _NoFloatingStateModule()
    with pytest.raises(ValueError, match="at least one floating"):
        validate_transformer_module_source_compatibility(
            no_state,
            history,
            expected_input_dim=D,
        )

    validate_transformer_module_source_compatibility(
        no_state,
        history,
        expected_input_dim=D,
        require_floating_parameter=False,
    )


def test_module_source_compatibility_rejects_unsupported_float16_source() -> None:
    history = _history(dtype=torch.float16)
    module = _TinyTransformerLikeModule().half()

    with pytest.raises(ValueError, match="supports only"):
        validate_transformer_module_source_compatibility(
            module,
            history,
            expected_input_dim=D,
        )


# =============================================================================
# Execution lineage and complete provenance
# =============================================================================


def test_config_execution_metadata_validation_accepts_exact_match() -> None:
    config = _config(
        dropout=0.2,
        attention_dropout=0.3,
    )
    metadata = _execution_metadata(
        _history(),
        config=config,
        training=True,
    )

    validate_config_against_execution_metadata(config, metadata)
    assert metadata.attention_dropout_active is True
    assert metadata.feed_forward_dropout_active is True
    assert metadata.residual_dropout_active is True


@pytest.mark.parametrize(
    "change",
    (
        {"attention_direction": TransformerAttentionDirection.BIDIRECTIONAL},
        {"position_policy": TransformerPositionalEncodingKind.NONE},
        {"num_layers": LAYERS + 1},
        {"num_heads": HEADS + 1},
    ),
)
def test_config_execution_metadata_validation_rejects_mismatch(
    change: dict[str, object],
) -> None:
    config = _config()
    metadata = _execution_metadata(_history(), config=config)

    with pytest.raises(ValueError, match="does not match config"):
        validate_config_against_execution_metadata(
            config,
            metadata.replace(**change),
        )


def test_execution_lineage_metadata_separates_trace_from_architecture() -> None:
    history = _history()
    config = _config()
    none = _execution_metadata(
        history,
        config=config,
        trace_policy=TransformerTracePolicy.NONE,
    )
    full = _execution_metadata(
        history,
        config=config,
        trace_policy=TransformerTracePolicy.FULL,
    )

    none_lineage = transformer_execution_lineage_metadata(
        config,
        none,
        source_history=history,
        input_adapter_executed=True,
        positional_encoding_executed=True,
        transformer_blocks_executed=True,
        final_normalization_executed=True,
    )
    full_lineage = transformer_execution_lineage_metadata(
        config,
        full,
        source_history=history,
        input_adapter_executed=True,
        positional_encoding_executed=True,
        transformer_blocks_executed=True,
        final_normalization_executed=True,
    )

    assert none_lineage["trace_policy"] == "none"
    assert full_lineage["trace_policy"] == "full"
    assert none_lineage["full_probability_tensor_retained"] is False
    assert full_lineage["full_probability_tensor_retained"] is True
    assert transformer_architecture_fingerprint(config) == (
        transformer_architecture_fingerprint(config)
    )


def test_all_zero_lineage_requires_every_trainable_stage_bypassed() -> None:
    history = _all_zero_history()
    config = _config()
    metadata = _execution_metadata(history, config=config)

    lineage = transformer_execution_lineage_metadata(
        config,
        metadata,
        source_history=history,
        input_adapter_executed=False,
        positional_encoding_executed=False,
        transformer_blocks_executed=False,
        final_normalization_executed=False,
    )
    assert lineage["all_zero_history_short_circuit"] is True
    assert lineage["all_zero_placeholder_used"] is True

    with pytest.raises(ValueError, match="every Transformer computation"):
        transformer_execution_lineage_metadata(
            config,
            metadata,
            source_history=history,
            input_adapter_executed=True,
            positional_encoding_executed=False,
            transformer_blocks_executed=False,
            final_normalization_executed=False,
        )


def test_nonempty_lineage_requires_every_transformer_stage() -> None:
    history = _history()
    config = _config()
    metadata = _execution_metadata(history, config=config)

    with pytest.raises(ValueError, match="input adapter"):
        transformer_execution_lineage_metadata(
            config,
            metadata,
            source_history=history,
            input_adapter_executed=False,
            positional_encoding_executed=True,
            transformer_blocks_executed=True,
            final_normalization_executed=True,
        )


def test_complete_computation_provenance_aligns_source_architecture_and_snapshot() -> None:
    history = _history()
    config = _config()
    metadata = _execution_metadata(history, config=config)
    module = _TinyTransformerLikeModule().double()
    snapshot = build_parameter_snapshot_provenance(module)

    provenance = build_transformer_computation_provenance(
        source_history=history,
        config=config,
        execution_metadata=metadata,
        parameter_snapshot=snapshot,
        input_adapter_executed=True,
        positional_encoding_executed=True,
        transformer_blocks_executed=True,
        final_normalization_executed=True,
    )

    assert provenance.architecture_fingerprint == (
        transformer_architecture_fingerprint(config)
    )
    assert provenance.parameter_snapshot_fingerprint == (
        snapshot.parameter_snapshot_fingerprint
    )
    assert history.lineage_fingerprint() in (
        provenance.lineage.source_lineage_fingerprints
    )
    assert provenance.lineage.node_axis_fingerprint == (
        history.node_axis.fingerprint()
    )
    assert provenance.lineage.temporal_axis_fingerprint == (
        history.temporal_alignment_fingerprint()
    )
    assert provenance.lineage.feature_axis_fingerprint == (
        history.feature_axis.fingerprint()
    )


def test_complete_provenance_rejects_history_metadata_shape_mismatch() -> None:
    history = _history()
    config = _config()
    other_history = _history(lengths=(1, 1, 1), source_suffix="other")
    metadata = _execution_metadata(other_history, config=config)

    with pytest.raises(ValueError, match="source-node count"):
        build_transformer_computation_provenance(
            source_history=history,
            config=config,
            execution_metadata=metadata,
            input_adapter_executed=True,
            positional_encoding_executed=True,
            transformer_blocks_executed=True,
            final_normalization_executed=True,
        )


def test_extra_lineage_metadata_cannot_override_frozen_keys() -> None:
    history = _history()
    config = _config()
    metadata = _execution_metadata(history, config=config)

    with pytest.raises(ValueError, match="cannot override frozen keys"):
        transformer_execution_lineage_metadata(
            config,
            metadata,
            source_history=history,
            input_adapter_executed=True,
            positional_encoding_executed=True,
            transformer_blocks_executed=True,
            final_normalization_executed=True,
            extra_lineage_metadata={"trace_policy": "forged"},
        )


# =============================================================================
# Complete Transformer run integration and leakage boundaries
# =============================================================================


@pytest.mark.parametrize(
    "padding_direction",
    (TemporalPaddingDirection.LEFT, TemporalPaddingDirection.RIGHT),
)
@pytest.mark.parametrize(
    "causal_attention",
    (True, False),
)
@pytest.mark.parametrize(
    "trace_policy",
    tuple(TransformerTracePolicy),
)
def test_valid_runs_cover_padding_direction_attention_direction_and_trace_policy(
    padding_direction: TemporalPaddingDirection,
    causal_attention: bool,
    trace_policy: TransformerTracePolicy,
) -> None:
    history = _history(padding_direction=padding_direction)
    config = _config(causal_attention=causal_attention)
    run = _run(
        history=history,
        config=config,
        trace_policy=trace_policy,
    )

    assert run.source_history is history
    assert run.encoder_kind == TemporalSequenceEncoderKind.TRANSFORMER
    assert run.node_count == history.node_count
    assert run.sequence_length == history.sequence_length
    assert run.hidden_dim == config.output_dim
    assert run.trace_policy == trace_policy
    assert run.has_attention_traces is (
        trace_policy != TransformerTracePolicy.NONE
    )
    assert run.fingerprint() == run.fingerprint()


def test_run_requires_exactly_one_ordered_trace_per_layer() -> None:
    run = _run(trace_policy=TransformerTracePolicy.FULL)

    with pytest.raises(ValueError, match="exactly one trace per"):
        run.replace(layer_traces=run.layer_traces[:-1])

    reversed_traces = tuple(reversed(run.layer_traces))
    with pytest.raises(ValueError, match="0..num_layers-1"):
        run.replace(layer_traces=reversed_traces)


def test_run_trace_policy_none_requires_empty_trace_tuple() -> None:
    no_trace = _run(trace_policy=TransformerTracePolicy.NONE)
    full = _run(trace_policy=TransformerTracePolicy.FULL)

    with pytest.raises(ValueError, match="empty layer_traces"):
        no_trace.replace(layer_traces=(full.layer_traces[0],))


def test_run_rejects_future_causal_probability_leakage() -> None:
    run = _run(trace_policy=TransformerTracePolicy.FULL)
    probabilities = run.layer_traces[0].attention.probabilities
    assert probabilities is not None
    forged = probabilities.clone()

    # Node 2 has a full valid sequence. Query 0 cannot attend to future key 1.
    forged[2, 0, 0, 1] = 0.1
    forged[2, 0, 0, 0] = 0.9
    forged_trace = run.layer_traces[0].attention.replace(
        probabilities=forged
    )
    forged_layer = run.layer_traces[0].replace(attention=forged_trace)

    with pytest.raises(ValueError, match="future causal"):
        run.replace(
            layer_traces=(forged_layer, run.layer_traces[1])
        )


def test_run_rejects_padded_query_and_key_probability_leakage() -> None:
    run = _run(trace_policy=TransformerTracePolicy.FULL)
    probabilities = run.layer_traces[0].attention.probabilities
    assert probabilities is not None

    padded_query = probabilities.clone()
    padded_query[0, 0, 3, 0] = 1.0
    query_trace = run.layer_traces[0].attention.replace(
        probabilities=padded_query
    )
    query_layer = run.layer_traces[0].replace(attention=query_trace)
    with pytest.raises(ValueError, match="padded query"):
        run.replace(layer_traces=(query_layer, run.layer_traces[1]))

    padded_key = probabilities.clone()
    padded_key[0, 0, 0, 3] = 0.1
    padded_key[0, 0, 0, 0] = 0.9
    key_trace = run.layer_traces[0].attention.replace(
        probabilities=padded_key
    )
    key_layer = run.layer_traces[0].replace(attention=key_trace)
    with pytest.raises(ValueError, match="padded key"):
        run.replace(layer_traces=(key_layer, run.layer_traces[1]))


def test_run_rejects_non_normalized_valid_attention_row() -> None:
    run = _run(trace_policy=TransformerTracePolicy.FULL)
    probabilities = run.layer_traces[0].attention.probabilities
    assert probabilities is not None
    forged = probabilities.clone()
    forged[2, 0, 2] *= 0.5

    trace = run.layer_traces[0].attention.replace(probabilities=forged)
    layer = run.layer_traces[0].replace(attention=trace)

    with pytest.raises(ValueError, match="sum to one"):
        run.replace(layer_traces=(layer, run.layer_traces[1]))


def test_all_zero_full_run_retains_only_zero_placeholders() -> None:
    run = _run(
        history=_all_zero_history(),
        trace_policy=TransformerTracePolicy.FULL,
    )

    assert run.execution_metadata.all_zero_history is True
    assert torch.count_nonzero(run.public_output.encoded_sequence).item() == 0
    for layer in run.layer_traces:
        assert layer.attention.all_zero_placeholder_used is True
        assert layer.attention.probabilities is not None
        assert torch.count_nonzero(layer.attention.probabilities).item() == 0


def test_run_rejects_non_transformer_public_output_kind() -> None:
    run = _run()
    wrong_output = run.public_output.replace(
        encoder_kind=TemporalSequenceEncoderKind.GRU
    )

    with pytest.raises(ValueError, match="encoder_kind='transformer'"):
        run.replace(public_output=wrong_output)


def test_frozen_contracts_require_validated_replace() -> None:
    run = _run()
    metadata = run.execution_metadata
    trace = run.layer_traces[0].attention

    for instance, field_name, value in (
        (metadata, "num_heads", 99),
        (trace, "source_aligned", False),
        (run, "run_name", "mutated"),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(instance, field_name, value)

    replaced = run.replace(run_name="replacement")
    assert replaced.run_name == "replacement"
    assert run.run_name == "transformer_sequence_encoder_run"
