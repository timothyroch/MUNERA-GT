"""
Consolidated Phase 7 tests for layout, input adaptation, positions, and masks.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    transformer_encoder/
                        test_transformer_layout_positions_masks.py

Modules under test:
    memory/transformer_encoder/sequence_layout.py
    memory/transformer_encoder/input_adapter.py
    memory/transformer_encoder/positional_encoding.py
    memory/transformer_encoder/masking.py

The suite deliberately combines the four tightly coupled boundaries while
preserving focused sections for failure localization. It validates:

- left/right/no-padding canonical equivalence;
- zero-history partitioning and restoration;
- differentiable source-layout restoration;
- always-learned input projection and exact-zero padding;
- logical-index sinusoidal and learned absolute positions;
- learned per-head relative displacement bias;
- causal versus bidirectional visibility;
- primitive versus semantic query masking;
- prevention of fully masked primitive rows;
- Boolean and additive attention-kernel masks;
- exact-zero forbidden probabilities and padded-query outputs;
- dtype, device, shape, finiteness, mutation, and gradient boundaries.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import inspect

import pytest
import torch

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.input_adapter as input_adapter_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.masking as masking_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.positional_encoding as positional_encoding_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.sequence_layout as sequence_layout_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    TransformerPositionalEncodingKind,
    TransformerSequenceEncoderConfig,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.history_inputs import (
    HistoricalSequenceInputs,
    HistoryZeroLengthPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.provenance import (
    MemorySourceProvenance,
    TemporalFeatureAxis,
    TemporalNodeAxis,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_coordinates import (
    RelativeTemporalCoordinates,
    TemporalPaddingDirection,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.input_adapter import (
    InputAdapter,
    TRANSFORMER_INPUT_ADAPTER_FINITE_CHECK_POLICY,
    TRANSFORMER_INPUT_ADAPTER_IMPLEMENTATION_VERSION,
    TRANSFORMER_INPUT_ADAPTER_INPUT_STAGE,
    TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE,
    TRANSFORMER_INPUT_ADAPTER_PADDING_POLICY,
    TRANSFORMER_INPUT_ADAPTER_SCIENTIFIC_INTERPRETATION,
    TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES,
    TRANSFORMER_INPUT_PROJECTION_POLICY,
    TransformerInputAdapter,
    adapt_transformer_input,
    build_transformer_input_adapter,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.masking import (
    TRANSFORMER_BIDIRECTIONAL_VISIBILITY_POLICY,
    TRANSFORMER_CAUSAL_VISIBILITY_POLICY,
    TRANSFORMER_FULLY_MASKED_PRIMITIVE_ROW_POLICY,
    TRANSFORMER_KERNEL_ADDITIVE_MASK_SHAPE,
    TRANSFORMER_KERNEL_BOOLEAN_MASK_SHAPE,
    TRANSFORMER_KERNEL_FORBIDDEN_LOGIT_VALUE,
    TRANSFORMER_MASKING_IMPLEMENTATION_VERSION,
    TRANSFORMER_MASKING_SCIENTIFIC_INTERPRETATION,
    TRANSFORMER_MASK_POLARITY,
    TRANSFORMER_PADDING_QUERY_OUTPUT_POLICY,
    TRANSFORMER_PRIMITIVE_MASK_POLICY,
    TRANSFORMER_SEMANTIC_MASK_POLICY,
    TransformerAttentionMasks,
    TransformerSelfAttentionMasks,
    apply_transformer_attention_probability_semantics,
    build_transformer_attention_kernel_mask,
    build_transformer_attention_masks,
    build_transformer_attention_masks_from_config,
    build_transformer_direction_visibility,
    mask_transformer_attention_logits,
    transformer_attention_direction_from_causality,
    zero_transformer_invalid_query_outputs,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.positional_encoding import (
    TRANSFORMER_LEARNED_ABSOLUTE_POSITION_POLICY,
    TRANSFORMER_LEARNED_RELATIVE_POSITION_POLICY,
    TRANSFORMER_POSITIONAL_ENCODING_IMPLEMENTATION_VERSION,
    TRANSFORMER_POSITIONAL_ENCODING_INDEX_POLICY,
    TRANSFORMER_POSITIONAL_ENCODING_INPUT_STAGE,
    TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE,
    TRANSFORMER_POSITIONAL_ENCODING_PADDING_POLICY,
    TRANSFORMER_POSITIONAL_ENCODING_SCIENTIFIC_INTERPRETATION,
    TRANSFORMER_RELATIVE_CLIPPING_POLICY,
    TRANSFORMER_RELATIVE_DISPLACEMENT_SIGN,
    TRANSFORMER_RELATIVE_PARAMETERIZATION,
    TRANSFORMER_SINUSOIDAL_BASE,
    TRANSFORMER_SINUSOIDAL_FORMULA_VERSION,
    LearnedAbsolutePositionEncoding,
    LearnedAbsoluteSequenceIndexEncoding,
    LearnedRelativePositionBias,
    LearnedRelativeSequenceDisplacementBias,
    NoPositionEncoding,
    NoTransformerPositionEncoding,
    SinusoidalAbsoluteSequenceIndexEncoding,
    SinusoidalPositionEncoding,
    TransformerPositionEncoding,
    TransformerPositionalEncoding,
    apply_transformer_position_encoding,
    build_transformer_attention_position_bias,
    build_transformer_position_encoding,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.schemas import (
    TRANSFORMER_ATTENTION_VALIDATION_ATOL,
    TransformerAttentionDirection,
    _CanonicalTransformerBatch,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.sequence_layout import (
    TRANSFORMER_ATTENTION_RESTORATION_POLICY,
    TRANSFORMER_LOGICAL_POSITION_POLICY,
    TRANSFORMER_SEQUENCE_LAYOUT_IMPLEMENTATION_VERSION,
    TRANSFORMER_SEQUENCE_LAYOUT_POLICY,
    TRANSFORMER_SEQUENCE_LAYOUT_SCIENTIFIC_INTERPRETATION,
    TRANSFORMER_SEQUENCE_RESTORATION_POLICY,
    canonical_transformer_logical_positions,
    canonicalize_transformer_history,
    derive_transformer_history_lengths,
    partition_transformer_history_nodes,
    restore_transformer_attention,
    restore_transformer_sequence,
)


N = 4
T = 5
D = 3
MODEL_DIM = 6
HEADS = 2
BASE_LENGTHS = (3, 0, 5, 2)


# =============================================================================
# Shared factories
# =============================================================================


def _mask_from_lengths(
    lengths: torch.Tensor,
    *,
    padding_direction: TemporalPaddingDirection,
    sequence_length: int = T,
) -> torch.Tensor:
    node_count = int(lengths.numel())
    slots = torch.arange(
        sequence_length,
        dtype=torch.long,
        device=lengths.device,
    ).unsqueeze(0)

    if padding_direction == TemporalPaddingDirection.RIGHT:
        return slots < lengths.unsqueeze(1)

    if padding_direction == TemporalPaddingDirection.LEFT:
        return slots >= (
            sequence_length - lengths
        ).unsqueeze(1)

    if bool(torch.any(lengths != sequence_length).item()):
        raise ValueError("NONE padding requires full lengths in the test factory.")

    return torch.ones(
        node_count,
        sequence_length,
        dtype=torch.bool,
        device=lengths.device,
    )


def _history(
    *,
    padding_direction: TemporalPaddingDirection = TemporalPaddingDirection.RIGHT,
    lengths: tuple[int, ...] = BASE_LENGTHS,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    feature_dim: int = D,
    requires_grad: bool = False,
    source_suffix: str = "base",
) -> HistoricalSequenceInputs:
    length_tensor = torch.tensor(
        lengths,
        dtype=torch.long,
        device=device,
    )
    node_count = int(length_tensor.numel())
    mask = _mask_from_lengths(
        length_tensor,
        padding_direction=padding_direction,
    )
    history = torch.zeros(
        node_count,
        T,
        feature_dim,
        dtype=dtype,
        device=device,
    )
    coordinates = torch.zeros(
        node_count,
        T,
        dtype=dtype,
        device=device,
    )

    for node_index in range(node_count):
        valid_slots = torch.nonzero(
            mask[node_index],
            as_tuple=False,
        ).flatten()
        logical_length = int(valid_slots.numel())

        for logical_index, source_slot in enumerate(valid_slots.tolist()):
            base = 100.0 * node_index + 10.0 * logical_index
            history[node_index, source_slot] = torch.arange(
                base + 1.0,
                base + 1.0 + feature_dim,
                dtype=dtype,
                device=device,
            )
            coordinates[node_index, source_slot] = float(
                logical_index - logical_length
            )

    if requires_grad:
        history.requires_grad_()

    zero_policy = (
        HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
        if any(length == 0 for length in lengths)
        else HistoryZeroLengthPolicy.ERROR
    )

    return HistoricalSequenceInputs(
        history=history,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=tuple(
                f"node-{source_suffix}-{index}"
                for index in range(node_count)
            ),
            node_batch_index=torch.zeros(
                node_count,
                dtype=torch.long,
                device=device,
            ),
            graph_count=1,
            graph_ids=(f"graph-{source_suffix}",),
            source_fingerprint=f"layout-node-axis-{source_suffix}",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=tuple(
                f"feature-{index}"
                for index in range(feature_dim)
            ),
            source_fingerprint=f"layout-feature-axis-{source_suffix}",
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="layout-position-mask-panel",
            source_kind="historical-node-sequence",
            source_fingerprint=f"layout-source-{source_suffix}",
            preprocessing_fingerprint=f"layout-preprocessing-{source_suffix}",
        ),
        padding_direction=padding_direction,
        zero_length_policy=zero_policy,
    )


def _all_zero_history(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> HistoricalSequenceInputs:
    return _history(
        lengths=(0, 0, 0),
        dtype=dtype,
        device=device,
        source_suffix="all-zero",
    )


def _config(
    *,
    input_dim: int = D,
    model_dim: int = MODEL_DIM,
    num_heads: int = HEADS,
    positional_encoding: TransformerPositionalEncodingKind = (
        TransformerPositionalEncodingKind.SINUSOIDAL
    ),
    causal_attention: bool = True,
    use_bias: bool = True,
    max_sequence_length: int | None = None,
) -> TransformerSequenceEncoderConfig:
    return TransformerSequenceEncoderConfig(
        input_dim=input_dim,
        model_dim=model_dim,
        num_layers=2,
        num_heads=num_heads,
        feed_forward_dim=max(4 * model_dim, model_dim),
        dropout=0.0,
        attention_dropout=0.0,
        positional_encoding=positional_encoding,
        causal_attention=causal_attention,
        use_bias=use_bias,
        max_sequence_length=max_sequence_length,
    )


def _canonical(
    *,
    padding_direction: TemporalPaddingDirection = TemporalPaddingDirection.RIGHT,
    lengths: tuple[int, ...] = BASE_LENGTHS,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
) -> _CanonicalTransformerBatch:
    return canonicalize_transformer_history(
        _history(
            padding_direction=padding_direction,
            lengths=lengths,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )
    )


def _adapted(
    *,
    padding_direction: TemporalPaddingDirection = TemporalPaddingDirection.RIGHT,
    lengths: tuple[int, ...] = BASE_LENGTHS,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    model_dim: int = MODEL_DIM,
    use_bias: bool = True,
) -> tuple[_CanonicalTransformerBatch, TransformerInputAdapter]:
    batch = _canonical(
        padding_direction=padding_direction,
        lengths=lengths,
        dtype=dtype,
        device=device,
    )
    adapter = TransformerInputAdapter(
        D,
        model_dim,
        use_bias=use_bias,
    ).to(
        device=device,
        dtype=dtype,
    )
    return adapter.adapt_batch(batch), adapter


def _causal_masks(
    *,
    dtype: torch.dtype = torch.float64,
) -> TransformerAttentionMasks:
    batch, _ = _adapted(dtype=dtype)
    return build_transformer_attention_masks(
        batch,
        attention_direction=TransformerAttentionDirection.CAUSAL,
    )


def _primitive_probabilities(
    masks: TransformerAttentionMasks,
    *,
    heads: int = HEADS,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    logits = torch.zeros(
        masks.nonempty_node_count,
        heads,
        masks.sequence_length,
        masks.sequence_length,
        dtype=dtype,
        device=masks.device,
    )
    masked_logits = mask_transformer_attention_logits(
        logits,
        masks,
    )
    return torch.softmax(
        masked_logits,
        dim=-1,
    )


# =============================================================================
# Module identities, aliases, and compact public boundaries
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        TRANSFORMER_SEQUENCE_LAYOUT_IMPLEMENTATION_VERSION,
        TRANSFORMER_SEQUENCE_LAYOUT_POLICY,
        TRANSFORMER_LOGICAL_POSITION_POLICY,
        TRANSFORMER_SEQUENCE_RESTORATION_POLICY,
        TRANSFORMER_ATTENTION_RESTORATION_POLICY,
        TRANSFORMER_SEQUENCE_LAYOUT_SCIENTIFIC_INTERPRETATION,
        TRANSFORMER_INPUT_ADAPTER_IMPLEMENTATION_VERSION,
        TRANSFORMER_INPUT_PROJECTION_POLICY,
        TRANSFORMER_INPUT_ADAPTER_INPUT_STAGE,
        TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE,
        TRANSFORMER_INPUT_ADAPTER_PADDING_POLICY,
        TRANSFORMER_INPUT_ADAPTER_FINITE_CHECK_POLICY,
        TRANSFORMER_INPUT_ADAPTER_SCIENTIFIC_INTERPRETATION,
        TRANSFORMER_POSITIONAL_ENCODING_IMPLEMENTATION_VERSION,
        TRANSFORMER_POSITIONAL_ENCODING_INPUT_STAGE,
        TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE,
        TRANSFORMER_POSITIONAL_ENCODING_PADDING_POLICY,
        TRANSFORMER_POSITIONAL_ENCODING_INDEX_POLICY,
        TRANSFORMER_SINUSOIDAL_FORMULA_VERSION,
        TRANSFORMER_LEARNED_ABSOLUTE_POSITION_POLICY,
        TRANSFORMER_LEARNED_RELATIVE_POSITION_POLICY,
        TRANSFORMER_RELATIVE_DISPLACEMENT_SIGN,
        TRANSFORMER_RELATIVE_CLIPPING_POLICY,
        TRANSFORMER_RELATIVE_PARAMETERIZATION,
        TRANSFORMER_POSITIONAL_ENCODING_SCIENTIFIC_INTERPRETATION,
        TRANSFORMER_MASKING_IMPLEMENTATION_VERSION,
        TRANSFORMER_MASK_POLARITY,
        TRANSFORMER_PRIMITIVE_MASK_POLICY,
        TRANSFORMER_SEMANTIC_MASK_POLICY,
        TRANSFORMER_CAUSAL_VISIBILITY_POLICY,
        TRANSFORMER_BIDIRECTIONAL_VISIBILITY_POLICY,
        TRANSFORMER_FULLY_MASKED_PRIMITIVE_ROW_POLICY,
        TRANSFORMER_KERNEL_BOOLEAN_MASK_SHAPE,
        TRANSFORMER_KERNEL_ADDITIVE_MASK_SHAPE,
        TRANSFORMER_PADDING_QUERY_OUTPUT_POLICY,
        TRANSFORMER_MASKING_SCIENTIFIC_INTERPRETATION,
    ),
)
def test_identity_strings_are_nonempty(value: str) -> None:
    assert isinstance(value, str)
    assert value.strip()


def test_fixed_numeric_and_dtype_policies_are_exact() -> None:
    assert TRANSFORMER_SINUSOIDAL_BASE == 10_000.0
    assert TRANSFORMER_KERNEL_FORBIDDEN_LOGIT_VALUE == float("-inf")
    assert TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )


def test_compact_aliases_preserve_exact_classes() -> None:
    assert InputAdapter is TransformerInputAdapter
    assert TransformerPositionalEncoding is TransformerPositionEncoding
    assert NoPositionEncoding is NoTransformerPositionEncoding
    assert SinusoidalPositionEncoding is SinusoidalAbsoluteSequenceIndexEncoding
    assert LearnedAbsolutePositionEncoding is LearnedAbsoluteSequenceIndexEncoding
    assert LearnedRelativePositionBias is LearnedRelativeSequenceDisplacementBias
    assert TransformerSelfAttentionMasks is TransformerAttentionMasks


@pytest.mark.parametrize(
    ("module", "private_name"),
    (
        (sequence_layout_module, "_validate_source_history_for_layout"),
        (input_adapter_module, "_validate_parameter_state"),
        (positional_encoding_module, "_validate_position_inputs"),
        (masking_module, "_validate_relative_position_bias"),
    ),
)
def test_private_helpers_are_not_exported(module: object, private_name: str) -> None:
    assert private_name not in module.__all__


# =============================================================================
# Sequence layout: lengths, partitioning, and canonicalization
# =============================================================================


def test_derive_history_lengths_is_exact_and_device_preserving() -> None:
    history = _history()
    lengths = derive_transformer_history_lengths(history.timestep_mask)

    assert lengths.dtype == torch.long
    assert lengths.device == history.device
    assert lengths.tolist() == list(BASE_LENGTHS)


@pytest.mark.parametrize(
    "bad_mask",
    (
        torch.ones(N, T, dtype=torch.float32),
        torch.ones(N, T, 1, dtype=torch.bool),
    ),
)
def test_derive_history_lengths_rejects_invalid_masks(
    bad_mask: torch.Tensor,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        derive_transformer_history_lengths(bad_mask)


def test_partition_history_nodes_is_stable_and_increasing() -> None:
    nonempty, zero = partition_transformer_history_nodes(
        torch.tensor(BASE_LENGTHS, dtype=torch.long)
    )

    assert nonempty.tolist() == [0, 2, 3]
    assert zero.tolist() == [1]


@pytest.mark.parametrize(
    "bad_lengths",
    (
        torch.tensor([], dtype=torch.long),
        torch.tensor([1.0, 0.0]),
        torch.tensor([2, -1], dtype=torch.long),
        torch.tensor([[1, 0]], dtype=torch.long),
    ),
)
def test_partition_history_nodes_rejects_invalid_lengths(
    bad_lengths: torch.Tensor,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        partition_transformer_history_nodes(bad_lengths)


def test_right_padded_history_canonicalizes_without_temporal_reordering() -> None:
    history = _history(
        padding_direction=TemporalPaddingDirection.RIGHT
    )
    batch = canonicalize_transformer_history(history)

    assert batch.values.shape == (3, T, D)
    assert batch.lengths.tolist() == [3, 5, 2]
    assert batch.nonempty_node_indices.tolist() == [0, 2, 3]
    assert batch.original_padding_direction == TemporalPaddingDirection.RIGHT
    assert batch.value_stage == TRANSFORMER_INPUT_ADAPTER_INPUT_STAGE
    assert torch.equal(batch.values[0, :3], history.history[0, :3])
    assert torch.equal(batch.values[1], history.history[2])
    assert torch.equal(batch.values[2, :2], history.history[3, :2])
    assert batch.canonical_to_source_positions.tolist() == [
        [0, 1, 2, 0, 0],
        [0, 1, 2, 3, 4],
        [0, 1, 0, 0, 0],
    ]


def test_left_and_right_padding_produce_identical_canonical_values() -> None:
    right = canonicalize_transformer_history(
        _history(padding_direction=TemporalPaddingDirection.RIGHT)
    )
    left = canonicalize_transformer_history(
        _history(padding_direction=TemporalPaddingDirection.LEFT)
    )

    assert torch.equal(left.values, right.values)
    assert torch.equal(left.timestep_mask, right.timestep_mask)
    assert torch.equal(left.lengths, right.lengths)
    assert torch.equal(left.nonempty_node_indices, right.nonempty_node_indices)
    assert left.canonical_to_source_positions.tolist() == [
        [2, 3, 4, 0, 0],
        [0, 1, 2, 3, 4],
        [3, 4, 0, 0, 0],
    ]


def test_no_padding_history_remains_full_and_identity_mapped() -> None:
    batch = canonicalize_transformer_history(
        _history(
            padding_direction=TemporalPaddingDirection.NONE,
            lengths=(T, T, T),
        )
    )

    assert batch.nonempty_node_count == 3
    assert batch.timestep_mask.all()
    assert batch.lengths.tolist() == [T, T, T]
    assert batch.canonical_to_source_positions.tolist() == [
        list(range(T)),
        list(range(T)),
        list(range(T)),
    ]


def test_all_zero_history_creates_empty_canonical_leading_axis() -> None:
    history = _all_zero_history()
    batch = canonicalize_transformer_history(history)

    assert batch.values.shape == (0, T, D)
    assert batch.timestep_mask.shape == (0, T)
    assert batch.lengths.shape == (0,)
    assert batch.nonempty_node_indices.shape == (0,)
    assert batch.canonical_to_source_positions.shape == (0, T)
    assert batch.source_node_count == history.node_count


def test_canonical_logical_positions_ignore_source_padding_offsets() -> None:
    left = _canonical(padding_direction=TemporalPaddingDirection.LEFT)
    right = _canonical(padding_direction=TemporalPaddingDirection.RIGHT)

    expected = torch.arange(T, dtype=torch.long)
    assert torch.equal(canonical_transformer_logical_positions(left), expected)
    assert torch.equal(canonical_transformer_logical_positions(right), expected)


def test_canonicalization_preserves_autograd_to_source_valid_values() -> None:
    history = _history(requires_grad=True)
    batch = canonicalize_transformer_history(history)

    batch.values.sum().backward()

    assert history.history.grad is not None
    valid_gradient = history.history.grad[history.timestep_mask]
    padded_gradient = history.history.grad[~history.timestep_mask]
    assert torch.equal(valid_gradient, torch.ones_like(valid_gradient))
    assert torch.equal(padded_gradient, torch.zeros_like(padded_gradient))


def test_canonicalization_rejects_hidden_values_mutated_into_padding() -> None:
    history = _history()
    with torch.no_grad():
        history.history[1, 0, 0] = 9.0

    with pytest.raises(ValueError):
        canonicalize_transformer_history(history)


def test_canonicalization_rejects_mask_mutation_inconsistent_with_direction() -> None:
    history = _history(
        padding_direction=TemporalPaddingDirection.RIGHT,
        lengths=(3, 5, 2),
    )
    history.timestep_mask[0] = torch.tensor(
        [True, False, True, False, False],
        dtype=torch.bool,
    )

    with pytest.raises(ValueError):
        canonicalize_transformer_history(history)


def test_canonicalization_revalidates_mutated_zero_history_policy() -> None:
    history = _history()
    object.__setattr__(
        history,
        "zero_length_policy",
        HistoryZeroLengthPolicy.ERROR,
    )

    with pytest.raises(ValueError):
        canonicalize_transformer_history(history)


def test_canonicalization_rejects_wrong_source_type() -> None:
    with pytest.raises(TypeError):
        canonicalize_transformer_history(object())  # type: ignore[arg-type]


# =============================================================================
# Sequence and attention restoration
# =============================================================================


@pytest.mark.parametrize(
    "padding_direction",
    (
        TemporalPaddingDirection.LEFT,
        TemporalPaddingDirection.RIGHT,
    ),
)
def test_sequence_restoration_returns_exact_source_layout(
    padding_direction: TemporalPaddingDirection,
) -> None:
    history = _history(padding_direction=padding_direction)
    layout = canonicalize_transformer_history(history)
    canonical_values = torch.zeros(
        layout.nonempty_node_count,
        T,
        2,
        dtype=history.dtype,
    )

    for row in range(layout.nonempty_node_count):
        length = int(layout.lengths[row].item())
        for logical_index in range(length):
            canonical_values[row, logical_index] = torch.tensor(
                [row + 1.0, logical_index + 0.25],
                dtype=history.dtype,
            )

    restored = restore_transformer_sequence(canonical_values, layout)

    assert restored.shape == (history.node_count, T, 2)
    assert torch.equal(restored[~history.timestep_mask], torch.zeros_like(restored[~history.timestep_mask]))
    assert torch.equal(restored[1], torch.zeros_like(restored[1]))

    for row, source_node in enumerate(layout.nonempty_node_indices.tolist()):
        length = int(layout.lengths[row].item())
        source_positions = layout.canonical_to_source_positions[row, :length]
        assert torch.equal(
            restored[source_node].index_select(0, source_positions),
            canonical_values[row, :length],
        )


def test_sequence_restoration_preserves_gradients_only_for_valid_values() -> None:
    layout = _canonical(padding_direction=TemporalPaddingDirection.LEFT)
    canonical = torch.zeros(
        layout.nonempty_node_count,
        T,
        4,
        dtype=torch.float64,
        requires_grad=True,
    )
    valid = layout.timestep_mask.unsqueeze(-1).expand_as(canonical)
    canonical_values = torch.where(valid, canonical + 1.0, canonical)

    restored = restore_transformer_sequence(canonical_values, layout)
    restored.sum().backward()

    assert canonical.grad is not None
    assert torch.equal(canonical.grad[valid], torch.ones_like(canonical.grad[valid]))
    assert torch.equal(canonical.grad[~valid], torch.zeros_like(canonical.grad[~valid]))


def test_all_zero_sequence_restoration_is_exact_zero() -> None:
    layout = canonicalize_transformer_history(_all_zero_history())
    canonical = torch.empty(0, T, 7, dtype=torch.float64)
    restored = restore_transformer_sequence(canonical, layout)

    assert restored.shape == (3, T, 7)
    assert torch.equal(restored, torch.zeros_like(restored))


def test_sequence_restoration_rejects_nonzero_canonical_padding() -> None:
    layout = _canonical()
    canonical = torch.zeros(layout.nonempty_node_count, T, 2, dtype=torch.float64)
    canonical[0, 4, 0] = 1.0

    with pytest.raises(ValueError):
        restore_transformer_sequence(canonical, layout)


def test_attention_restoration_maps_both_temporal_axes() -> None:
    layout = _canonical(padding_direction=TemporalPaddingDirection.LEFT)
    probabilities = torch.zeros(
        layout.nonempty_node_count,
        HEADS,
        T,
        T,
        dtype=torch.float64,
    )

    for row in range(layout.nonempty_node_count):
        length = int(layout.lengths[row].item())
        for head in range(HEADS):
            probabilities[row, head, :length, :length] = (
                100.0 * row
                + 10.0 * head
                + torch.arange(length * length, dtype=torch.float64).reshape(length, length)
            )

    restored = restore_transformer_attention(probabilities, layout)

    assert restored.shape == (layout.source_node_count, HEADS, T, T)
    assert torch.equal(restored[1], torch.zeros_like(restored[1]))

    for row, source_node in enumerate(layout.nonempty_node_indices.tolist()):
        length = int(layout.lengths[row].item())
        source_positions = layout.canonical_to_source_positions[row, :length]
        restored_valid = restored[source_node].index_select(1, source_positions).index_select(2, source_positions)
        assert torch.equal(restored_valid, probabilities[row, :, :length, :length])


def test_attention_restoration_preserves_gradient_through_both_axes() -> None:
    layout = _canonical()
    raw = torch.zeros(
        layout.nonempty_node_count,
        HEADS,
        T,
        T,
        dtype=torch.float64,
        requires_grad=True,
    )
    valid_pairs = (
        layout.timestep_mask.unsqueeze(2)
        & layout.timestep_mask.unsqueeze(1)
    ).unsqueeze(1)
    probabilities = torch.where(valid_pairs, raw + 1.0, raw)

    restore_transformer_attention(probabilities, layout).sum().backward()

    assert raw.grad is not None
    expanded = valid_pairs.expand_as(raw)
    assert torch.equal(raw.grad[expanded], torch.ones_like(raw.grad[expanded]))
    assert torch.equal(raw.grad[~expanded], torch.zeros_like(raw.grad[~expanded]))


def test_attention_restoration_rejects_padding_leakage() -> None:
    layout = _canonical()
    probabilities = torch.zeros(layout.nonempty_node_count, HEADS, T, T, dtype=torch.float64)
    probabilities[0, 0, 4, 0] = 0.2

    with pytest.raises(ValueError):
        restore_transformer_attention(probabilities, layout)


# =============================================================================
# Input adapter
# =============================================================================


@pytest.mark.parametrize(
    ("input_dim", "model_dim", "use_bias"),
    (
        (0, MODEL_DIM, True),
        (D, 0, True),
        (True, MODEL_DIM, True),
        (D, MODEL_DIM, 1),
    ),
)
def test_input_adapter_rejects_invalid_constructor_values(
    input_dim: int,
    model_dim: int,
    use_bias: bool,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        TransformerInputAdapter(input_dim, model_dim, use_bias=use_bias)


def test_input_adapter_always_owns_a_learned_linear_projection() -> None:
    adapter = TransformerInputAdapter(D, D)

    assert isinstance(adapter.projection, torch.nn.Linear)
    assert adapter.projection.in_features == D
    assert adapter.projection.out_features == D
    assert adapter.output_dim == D
    assert sum(parameter.numel() for parameter in adapter.parameters()) == D * D + D


def test_input_adapter_builder_uses_exact_config_dimensions_and_bias() -> None:
    config = _config(input_dim=D, model_dim=8, use_bias=False, num_heads=2)
    adapter = build_transformer_input_adapter(config)

    assert adapter.input_dim == D
    assert adapter.model_dim == 8
    assert adapter.use_bias is False
    assert adapter.projection.bias is None


def test_input_adapter_known_projection_and_bias_are_exact() -> None:
    batch = _canonical(lengths=(2, 1, 5, 3))
    adapter = TransformerInputAdapter(D, 2, use_bias=True).double()

    with torch.no_grad():
        adapter.projection.weight.copy_(
            torch.tensor(
                [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]],
                dtype=torch.float64,
            )
        )
        adapter.projection.bias.copy_(
            torch.tensor([4.0, -3.0], dtype=torch.float64)
        )

    adapted = adapter(batch.values, batch.timestep_mask)
    expected_valid = torch.nn.functional.linear(
        batch.values[batch.timestep_mask],
        adapter.projection.weight,
        adapter.projection.bias,
    )

    assert torch.equal(adapted[batch.timestep_mask], expected_valid)
    assert torch.equal(adapted[~batch.timestep_mask], torch.zeros_like(adapted[~batch.timestep_mask]))


def test_input_adapter_padding_remains_zero_even_with_nonzero_bias() -> None:
    batch = _canonical()
    adapter = TransformerInputAdapter(D, MODEL_DIM, use_bias=True).double()

    with torch.no_grad():
        adapter.projection.bias.fill_(17.0)

    adapted = adapter(batch.values, batch.timestep_mask)
    assert torch.equal(adapted[~batch.timestep_mask], torch.zeros_like(adapted[~batch.timestep_mask]))


def test_input_adapter_preserves_gradient_and_blocks_padding_gradient() -> None:
    history = _history(requires_grad=True)
    batch = canonicalize_transformer_history(history)
    adapter = TransformerInputAdapter(D, MODEL_DIM, use_bias=True).double()
    adapted = adapter(batch.values, batch.timestep_mask)
    adapted.sum().backward()

    assert history.history.grad is not None
    assert not torch.equal(
        history.history.grad[history.timestep_mask],
        torch.zeros_like(history.history.grad[history.timestep_mask]),
    )
    assert torch.equal(
        history.history.grad[~history.timestep_mask],
        torch.zeros_like(history.history.grad[~history.timestep_mask]),
    )
    assert adapter.projection.weight.grad is not None
    assert adapter.projection.bias is not None
    assert adapter.projection.bias.grad is not None


def test_input_adapter_accepts_empty_canonical_batch() -> None:
    batch = canonicalize_transformer_history(_all_zero_history())
    adapter = TransformerInputAdapter(D, MODEL_DIM).double()
    adapted = adapt_transformer_input(batch, adapter)

    assert adapted.values.shape == (0, T, MODEL_DIM)
    assert adapted.value_stage == TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE


def test_adapt_batch_preserves_layout_metadata_and_updates_stage() -> None:
    batch = _canonical(padding_direction=TemporalPaddingDirection.LEFT)
    adapter = TransformerInputAdapter(D, MODEL_DIM).double()
    adapted = adapter.adapt_batch(batch)

    assert adapted.value_stage == TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE
    assert torch.equal(adapted.lengths, batch.lengths)
    assert torch.equal(adapted.nonempty_node_indices, batch.nonempty_node_indices)
    assert torch.equal(adapted.canonical_to_source_positions, batch.canonical_to_source_positions)
    assert adapted.original_padding_direction == batch.original_padding_direction


def test_input_adapter_rejects_wrong_stage() -> None:
    batch = _canonical().replace(value_stage="already_adapted")
    adapter = TransformerInputAdapter(D, MODEL_DIM).double()

    with pytest.raises(ValueError):
        adapter.adapt_batch(batch)


@pytest.mark.parametrize(
    "bad_values",
    (
        torch.zeros(2, T, D, dtype=torch.float16),
        torch.zeros(2, T, D + 1, dtype=torch.float64),
    ),
)
def test_input_adapter_rejects_unsupported_or_wrong_width_values(
    bad_values: torch.Tensor,
) -> None:
    mask = torch.ones(2, T, dtype=torch.bool)
    adapter = TransformerInputAdapter(D, MODEL_DIM).to(dtype=bad_values.dtype)

    with pytest.raises((ValueError, RuntimeError)):
        adapter(bad_values, mask)


def test_input_adapter_rejects_dtype_mismatch_with_parameters() -> None:
    batch = _canonical(dtype=torch.float64)
    adapter = TransformerInputAdapter(D, MODEL_DIM).float()

    with pytest.raises(ValueError):
        adapter(batch.values, batch.timestep_mask)


def test_input_adapter_rejects_nonzero_input_padding() -> None:
    batch = _canonical()
    values = batch.values.clone()
    values[0, 4, 0] = 1.0
    adapter = TransformerInputAdapter(D, MODEL_DIM).double()

    with pytest.raises(ValueError):
        adapter(values, batch.timestep_mask)


def test_input_adapter_rejects_nonfinite_input_before_projection() -> None:
    batch = _canonical()
    values = batch.values.clone()
    values[0, 0, 0] = float("nan")
    adapter = TransformerInputAdapter(D, MODEL_DIM).double()

    with pytest.raises(ValueError):
        adapter(values, batch.timestep_mask)


def test_input_adapter_rejects_nonfinite_parameters_before_padding_can_hide_them() -> None:
    batch = _canonical()
    adapter = TransformerInputAdapter(D, MODEL_DIM).double()
    with torch.no_grad():
        adapter.projection.weight[0, 0] = float("inf")

    with pytest.raises((ValueError, FloatingPointError)):
        adapter(batch.values, batch.timestep_mask)


def test_input_adapter_is_train_eval_transparent() -> None:
    adapter = TransformerInputAdapter(D, MODEL_DIM)
    adapter.eval()
    assert adapter.training is False
    assert adapter.projection.training is False
    adapter.train()
    assert adapter.training is True
    assert adapter.projection.training is True


# =============================================================================
# Positional policies
# =============================================================================


@pytest.mark.parametrize(
    ("policy", "max_length", "expected_type"),
    (
        (TransformerPositionalEncodingKind.NONE, None, NoTransformerPositionEncoding),
        (TransformerPositionalEncodingKind.SINUSOIDAL, None, SinusoidalAbsoluteSequenceIndexEncoding),
        (TransformerPositionalEncodingKind.LEARNED, T, LearnedAbsoluteSequenceIndexEncoding),
        (TransformerPositionalEncodingKind.LEARNED_RELATIVE, T, LearnedRelativeSequenceDisplacementBias),
    ),
)
def test_position_builder_selects_exact_implemented_class(
    policy: TransformerPositionalEncodingKind,
    max_length: int | None,
    expected_type: type[TransformerPositionEncoding],
) -> None:
    module = build_transformer_position_encoding(
        _config(
            positional_encoding=policy,
            max_sequence_length=max_length,
        )
    )
    assert type(module) is expected_type


def test_position_builder_rejects_relative_time_mlp_for_phase_7() -> None:
    config = _config(
        positional_encoding=TransformerPositionalEncodingKind.RELATIVE_TIME_MLP
    )

    with pytest.raises(NotImplementedError):
        build_transformer_position_encoding(config)


def test_no_position_policy_is_identity_with_exact_zero_padding() -> None:
    batch, _ = _adapted()
    module = NoTransformerPositionEncoding(MODEL_DIM, HEADS)
    positioned = module.position_batch(batch)

    assert torch.equal(positioned.values, batch.values)
    assert positioned.value_stage == TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE
    assert module.build_attention_bias(T, device="cpu", dtype=torch.float64) is None


def test_sinusoidal_position_table_has_exact_zero_position_and_odd_width_support() -> None:
    module = SinusoidalAbsoluteSequenceIndexEncoding(5, HEADS)
    table = module.position_table(T, device="cpu", dtype=torch.float64)

    assert table.shape == (T, 5)
    assert torch.equal(table[0, 0::2], torch.zeros(3, dtype=torch.float64))
    assert torch.equal(table[0, 1::2], torch.ones(2, dtype=torch.float64))
    assert torch.isfinite(table).all()


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_sinusoidal_positions_are_deterministic_for_supported_dtypes(
    dtype: torch.dtype,
) -> None:
    module = SinusoidalAbsoluteSequenceIndexEncoding(MODEL_DIM, HEADS)
    first = module.position_table(T, device="cpu", dtype=dtype)
    second = module.position_table(T, device="cpu", dtype=dtype)

    assert first.dtype == dtype
    assert torch.equal(first, second)


def test_sinusoidal_positions_are_padding_direction_invariant_after_canonicalization() -> None:
    left, _ = _adapted(padding_direction=TemporalPaddingDirection.LEFT)
    right, _ = _adapted(padding_direction=TemporalPaddingDirection.RIGHT)

    # Use one shared adapter state so only source storage layout differs.
    shared_adapter = TransformerInputAdapter(D, MODEL_DIM).double()
    left_raw = _canonical(padding_direction=TemporalPaddingDirection.LEFT)
    right_raw = _canonical(padding_direction=TemporalPaddingDirection.RIGHT)
    left = shared_adapter.adapt_batch(left_raw)
    right = shared_adapter.adapt_batch(right_raw)

    module = SinusoidalAbsoluteSequenceIndexEncoding(MODEL_DIM, HEADS)
    left_positioned = module.position_batch(left)
    right_positioned = module.position_batch(right)

    assert torch.equal(left_positioned.values, right_positioned.values)


def test_learned_absolute_positions_use_logical_indices_and_zero_padding() -> None:
    batch, _ = _adapted(lengths=(3, 2, 1, 3), model_dim=4)
    module = LearnedAbsoluteSequenceIndexEncoding(
        4,
        HEADS,
        max_sequence_length=3,
    ).double()

    with torch.no_grad():
        module.embedding.weight.copy_(
            torch.tensor(
                [[1.0, 2.0, 3.0, 4.0],
                 [10.0, 20.0, 30.0, 40.0],
                 [100.0, 200.0, 300.0, 400.0]],
                dtype=torch.float64,
            )
        )

    positioned = module.apply_to_inputs(
        batch.values,
        batch.timestep_mask,
        batch.lengths,
    )

    for row in range(batch.nonempty_node_count):
        length = int(batch.lengths[row].item())
        expected = batch.values[row, :length] + module.embedding.weight[:length]
        assert torch.equal(positioned[row, :length], expected)
    assert torch.equal(positioned[~batch.timestep_mask], torch.zeros_like(positioned[~batch.timestep_mask]))


def test_learned_absolute_allows_storage_longer_than_capacity_when_valid_lengths_fit() -> None:
    batch, _ = _adapted(lengths=(3, 0, 2, 1))
    module = LearnedAbsoluteSequenceIndexEncoding(
        MODEL_DIM,
        HEADS,
        max_sequence_length=3,
    ).double()

    result = module.apply_to_inputs(batch.values, batch.timestep_mask, batch.lengths)
    assert result.shape == batch.values.shape


def test_learned_absolute_rejects_valid_length_beyond_capacity() -> None:
    batch, _ = _adapted(lengths=(4, 0, 2, 1))
    module = LearnedAbsoluteSequenceIndexEncoding(
        MODEL_DIM,
        HEADS,
        max_sequence_length=3,
    ).double()

    with pytest.raises(ValueError):
        module.apply_to_inputs(batch.values, batch.timestep_mask, batch.lengths)


def test_learned_absolute_position_gradients_flow_only_from_valid_slots() -> None:
    batch, _ = _adapted(lengths=(3, 0, 2, 1))
    module = LearnedAbsoluteSequenceIndexEncoding(
        MODEL_DIM,
        HEADS,
        max_sequence_length=3,
    ).double()

    result = module.apply_to_inputs(batch.values, batch.timestep_mask, batch.lengths)
    result.sum().backward()

    assert module.embedding.weight.grad is not None
    usage_counts = torch.tensor([3.0, 2.0, 1.0], dtype=torch.float64).unsqueeze(1)
    assert torch.equal(
        module.embedding.weight.grad,
        usage_counts.expand(3, MODEL_DIM),
    )


def test_learned_relative_policy_does_not_modify_input_values() -> None:
    batch, _ = _adapted(lengths=(3, 0, 2, 1))
    module = LearnedRelativeSequenceDisplacementBias(
        MODEL_DIM,
        HEADS,
        max_sequence_length=3,
    ).double()

    positioned = module.apply_to_inputs(batch.values, batch.timestep_mask, batch.lengths)
    assert torch.equal(positioned, batch.values)


def test_learned_relative_displacement_sign_and_symmetric_clipping_are_exact() -> None:
    module = LearnedRelativeSequenceDisplacementBias(
        MODEL_DIM,
        HEADS,
        max_sequence_length=3,
    )
    indices = module.displacement_indices(T, device="cpu")

    # radius=2; table index = clamp(q-k, -2, 2) + 2
    assert indices[2, 0].item() == 4
    assert indices[0, 2].item() == 0
    assert indices[0, 4].item() == 0
    assert indices[4, 0].item() == 4
    assert indices[3, 3].item() == 2


def test_learned_relative_bias_is_per_head_and_has_exact_shape() -> None:
    module = LearnedRelativeSequenceDisplacementBias(
        MODEL_DIM,
        HEADS,
        max_sequence_length=3,
    ).double()
    with torch.no_grad():
        module.relative_bias.copy_(
            torch.tensor(
                [[-2.0, -1.0, 0.0, 1.0, 2.0],
                 [20.0, 10.0, 0.0, -10.0, -20.0]],
                dtype=torch.float64,
            )
        )

    bias = module.build_attention_bias(T, device="cpu", dtype=torch.float64)

    assert bias.shape == (1, HEADS, T, T)
    assert bias[0, 0, 2, 0].item() == 2.0
    assert bias[0, 0, 0, 4].item() == -2.0
    assert bias[0, 1, 2, 0].item() == -20.0
    assert bias[0, 1, 0, 4].item() == 20.0


def test_learned_relative_bias_gradient_accumulates_for_all_displacements() -> None:
    module = LearnedRelativeSequenceDisplacementBias(
        MODEL_DIM,
        HEADS,
        max_sequence_length=3,
    ).double()
    bias = module.build_attention_bias(T, device="cpu", dtype=torch.float64)
    bias.sum().backward()

    assert module.relative_bias.grad is not None
    assert torch.all(module.relative_bias.grad > 0)


def test_learned_position_modules_reject_parameter_dtype_mismatch() -> None:
    batch, _ = _adapted(dtype=torch.float64)
    absolute = LearnedAbsoluteSequenceIndexEncoding(
        MODEL_DIM,
        HEADS,
        max_sequence_length=T,
    ).float()
    relative = LearnedRelativeSequenceDisplacementBias(
        MODEL_DIM,
        HEADS,
        max_sequence_length=T,
    ).float()

    with pytest.raises(ValueError):
        absolute.apply_to_inputs(batch.values, batch.timestep_mask, batch.lengths)
    with pytest.raises(ValueError):
        relative.build_attention_bias(T, device="cpu", dtype=torch.float64)


def test_learned_position_modules_reject_nonfinite_parameters() -> None:
    batch, _ = _adapted()
    absolute = LearnedAbsoluteSequenceIndexEncoding(
        MODEL_DIM,
        HEADS,
        max_sequence_length=T,
    ).double()
    relative = LearnedRelativeSequenceDisplacementBias(
        MODEL_DIM,
        HEADS,
        max_sequence_length=T,
    ).double()

    with torch.no_grad():
        absolute.embedding.weight[0, 0] = float("nan")
        relative.relative_bias[0, 0] = float("inf")

    with pytest.raises(FloatingPointError):
        absolute.apply_to_inputs(batch.values, batch.timestep_mask, batch.lengths)
    with pytest.raises(FloatingPointError):
        relative.build_attention_bias(T, device="cpu", dtype=torch.float64)


def test_position_batch_requires_input_adapter_output_stage() -> None:
    raw = _canonical()
    module = SinusoidalAbsoluteSequenceIndexEncoding(D, HEADS)

    with pytest.raises(ValueError):
        module.position_batch(raw)


def test_position_batch_preserves_layout_metadata() -> None:
    batch, _ = _adapted(padding_direction=TemporalPaddingDirection.LEFT)
    module = SinusoidalAbsoluteSequenceIndexEncoding(MODEL_DIM, HEADS)
    positioned = apply_transformer_position_encoding(batch, module)

    assert positioned.value_stage == TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE
    assert torch.equal(positioned.lengths, batch.lengths)
    assert torch.equal(positioned.nonempty_node_indices, batch.nonempty_node_indices)
    assert torch.equal(positioned.canonical_to_source_positions, batch.canonical_to_source_positions)
    assert positioned.original_padding_direction == batch.original_padding_direction


# =============================================================================
# Attention masks and numerical mask composition
# =============================================================================


@pytest.mark.parametrize(
    ("causal", "expected"),
    (
        (True, TransformerAttentionDirection.CAUSAL),
        (False, TransformerAttentionDirection.BIDIRECTIONAL),
    ),
)
def test_attention_direction_resolves_exactly_from_causality(
    causal: bool,
    expected: TransformerAttentionDirection,
) -> None:
    assert transformer_attention_direction_from_causality(causal) == expected


def test_attention_direction_rejects_non_boolean_causality() -> None:
    with pytest.raises(TypeError):
        transformer_attention_direction_from_causality(1)  # type: ignore[arg-type]


def test_causal_direction_visibility_uses_key_less_equal_query_orientation() -> None:
    visibility = build_transformer_direction_visibility(
        4,
        attention_direction=TransformerAttentionDirection.CAUSAL,
        device="cpu",
    )
    expected = torch.tensor(
        [[True, False, False, False],
         [True, True, False, False],
         [True, True, True, False],
         [True, True, True, True]],
        dtype=torch.bool,
    )
    assert torch.equal(visibility, expected)


def test_bidirectional_direction_visibility_is_all_true() -> None:
    visibility = build_transformer_direction_visibility(
        T,
        attention_direction="bidirectional",
        device="cpu",
    )
    assert visibility.all()


def test_causal_masks_separate_primitive_and_semantic_query_validity() -> None:
    masks = _causal_masks()

    expected_direction = torch.ones(T, T, dtype=torch.bool).tril()
    assert torch.equal(masks.direction_visibility, expected_direction)
    assert torch.equal(masks.key_validity, masks.query_validity)

    expected_primitive = (
        masks.key_validity.unsqueeze(1)
        & expected_direction.unsqueeze(0)
    )
    expected_semantic = expected_primitive & masks.query_validity.unsqueeze(2)

    assert torch.equal(masks.primitive_allowed, expected_primitive)
    assert torch.equal(masks.semantic_allowed, expected_semantic)
    assert masks.has_fully_masked_primitive_rows is False


def test_padded_queries_keep_safe_primitive_rows_but_are_semantically_absent() -> None:
    masks = _causal_masks()
    first_length = int(masks.query_validity[0].sum().item())

    for query_index in range(first_length, T):
        assert masks.primitive_allowed[0, query_index].any()
        assert not masks.semantic_allowed[0, query_index].any()


def test_bidirectional_masks_allow_all_valid_keys_for_every_primitive_query() -> None:
    batch, _ = _adapted()
    masks = build_transformer_attention_masks(
        batch,
        attention_direction=TransformerAttentionDirection.BIDIRECTIONAL,
    )

    for node_index in range(masks.nonempty_node_count):
        for query_index in range(T):
            assert torch.equal(
                masks.primitive_allowed[node_index, query_index],
                masks.key_validity[node_index],
            )


def test_mask_builder_from_config_preserves_direction_identity() -> None:
    batch, _ = _adapted()
    causal = build_transformer_attention_masks_from_config(
        batch,
        _config(causal_attention=True),
    )
    bidirectional = build_transformer_attention_masks_from_config(
        batch,
        _config(causal_attention=False),
    )

    assert causal.attention_direction == TransformerAttentionDirection.CAUSAL
    assert bidirectional.attention_direction == TransformerAttentionDirection.BIDIRECTIONAL


def test_mask_bundle_clones_constructor_inputs_and_is_frozen() -> None:
    base = _causal_masks()
    primitive_source = base.primitive_allowed.clone()
    masks = TransformerAttentionMasks(
        key_validity=base.key_validity,
        query_validity=base.query_validity,
        direction_visibility=base.direction_visibility,
        primitive_allowed=primitive_source,
        semantic_allowed=base.semantic_allowed,
        attention_direction=base.attention_direction,
    )
    expected = masks.primitive_allowed.clone()

    primitive_source[0, 0, 0] = False
    assert torch.equal(masks.primitive_allowed, expected)

    with pytest.raises(FrozenInstanceError):
        masks.attention_direction = TransformerAttentionDirection.BIDIRECTIONAL  # type: ignore[misc]


def test_mask_bundle_rejects_mutated_primitive_formula() -> None:
    masks = _causal_masks()
    primitive = masks.primitive_allowed.clone()
    primitive[0, 0, 0] = False

    with pytest.raises(ValueError):
        TransformerAttentionMasks(
            key_validity=masks.key_validity,
            query_validity=masks.query_validity,
            direction_visibility=masks.direction_visibility,
            primitive_allowed=primitive,
            semantic_allowed=masks.semantic_allowed,
            attention_direction=masks.attention_direction,
        )


def test_boolean_kernel_mask_has_singleton_head_and_true_means_allowed() -> None:
    masks = _causal_masks()
    kernel = build_transformer_attention_kernel_mask(
        masks,
        num_heads=HEADS,
        dtype=torch.float64,
    )

    assert kernel.dtype == torch.bool
    assert kernel.shape == (masks.nonempty_node_count, 1, T, T)
    assert torch.equal(kernel[:, 0], masks.primitive_allowed)


def test_additive_kernel_mask_combines_relative_bias_and_negative_infinity() -> None:
    masks = _causal_masks()
    relative = torch.arange(
        HEADS * T * T,
        dtype=torch.float64,
    ).reshape(1, HEADS, T, T)

    kernel = build_transformer_attention_kernel_mask(
        masks,
        num_heads=HEADS,
        dtype=torch.float64,
        relative_position_bias=relative,
    )

    allowed = masks.primitive_allowed.unsqueeze(1).expand_as(kernel)
    expected_relative = relative.expand_as(kernel)
    assert torch.equal(kernel[allowed], expected_relative[allowed])
    assert torch.isneginf(kernel[~allowed]).all()


@pytest.mark.parametrize(
    "bad_bias",
    (
        torch.zeros(HEADS, T, T, dtype=torch.float64),
        torch.zeros(1, HEADS + 1, T, T, dtype=torch.float64),
        torch.zeros(1, HEADS, T, T, dtype=torch.float32),
    ),
)
def test_additive_kernel_mask_rejects_incompatible_relative_bias(
    bad_bias: torch.Tensor,
) -> None:
    masks = _causal_masks()
    with pytest.raises((TypeError, ValueError)):
        build_transformer_attention_kernel_mask(
            masks,
            num_heads=HEADS,
            dtype=torch.float64,
            relative_position_bias=bad_bias,
        )


def test_additive_kernel_mask_rejects_nonfinite_allowed_bias() -> None:
    masks = _causal_masks()
    bias = torch.zeros(1, HEADS, T, T, dtype=torch.float64)
    bias[0, 0, 0, 0] = float("nan")

    with pytest.raises(FloatingPointError):
        build_transformer_attention_kernel_mask(
            masks,
            num_heads=HEADS,
            dtype=torch.float64,
            relative_position_bias=bias,
        )


def test_manual_logit_masking_never_creates_fully_masked_rows() -> None:
    masks = _causal_masks()
    logits = torch.randn(
        masks.nonempty_node_count,
        HEADS,
        T,
        T,
        dtype=torch.float64,
    )
    masked = mask_transformer_attention_logits(logits, masks)

    allowed = masks.primitive_allowed.unsqueeze(1).expand_as(masked)
    assert torch.equal(masked[allowed], logits[allowed])
    assert torch.isneginf(masked[~allowed]).all()
    assert not torch.isneginf(masked).all(dim=-1).any()


def test_manual_logit_masking_rejects_nonfinite_raw_logits() -> None:
    masks = _causal_masks()
    logits = torch.zeros(
        masks.nonempty_node_count,
        HEADS,
        T,
        T,
        dtype=torch.float64,
    )
    logits[0, 0, 0, 0] = float("inf")

    with pytest.raises(FloatingPointError):
        mask_transformer_attention_logits(logits, masks)


# =============================================================================
# Probability semantics and padded-query output restoration
# =============================================================================


def test_probability_semantics_preserve_valid_rows_and_zero_padded_queries() -> None:
    masks = _causal_masks()
    primitive = _primitive_probabilities(masks)
    semantic = apply_transformer_attention_probability_semantics(
        primitive,
        masks,
    )

    valid_rows = masks.query_validity.unsqueeze(1).expand(
        masks.nonempty_node_count,
        HEADS,
        T,
    )
    row_sums = semantic.sum(dim=-1)

    assert torch.allclose(
        row_sums[valid_rows],
        torch.ones_like(row_sums[valid_rows]),
        rtol=0.0,
        atol=TRANSFORMER_ATTENTION_VALIDATION_ATOL,
    )
    assert torch.equal(
        semantic[~valid_rows],
        torch.zeros_like(semantic[~valid_rows]),
    )


def test_probability_semantics_reject_primitive_forbidden_leakage() -> None:
    masks = _causal_masks()
    probabilities = _primitive_probabilities(masks)
    forbidden = torch.nonzero(
        ~masks.primitive_allowed,
        as_tuple=False,
    )[0]
    node, query, key = forbidden.tolist()
    probabilities[node, 0, query, key] = 0.1

    with pytest.raises(ValueError):
        apply_transformer_attention_probability_semantics(probabilities, masks)


def test_probability_semantics_reject_invalid_row_normalization() -> None:
    masks = _causal_masks()
    probabilities = _primitive_probabilities(masks)
    probabilities[0, 0, 0, 0] = 0.5

    with pytest.raises(ValueError):
        apply_transformer_attention_probability_semantics(probabilities, masks)


def test_probability_semantics_reject_negative_or_nonfinite_values() -> None:
    masks = _causal_masks()
    negative = _primitive_probabilities(masks)
    negative[0, 0, 0, 0] = -0.1
    nonfinite = _primitive_probabilities(masks)
    nonfinite[0, 0, 0, 0] = float("nan")

    with pytest.raises(ValueError):
        apply_transformer_attention_probability_semantics(negative, masks)
    with pytest.raises(ValueError):
        apply_transformer_attention_probability_semantics(nonfinite, masks)


def test_zero_invalid_query_outputs_is_exact_and_gradient_safe() -> None:
    masks = _causal_masks()
    outputs = torch.randn(
        masks.nonempty_node_count,
        T,
        MODEL_DIM,
        dtype=torch.float64,
        requires_grad=True,
    )
    zeroed = zero_transformer_invalid_query_outputs(outputs, masks)

    assert torch.equal(
        zeroed[~masks.query_validity],
        torch.zeros_like(zeroed[~masks.query_validity]),
    )
    zeroed.sum().backward()
    assert outputs.grad is not None
    assert torch.equal(
        outputs.grad[~masks.query_validity],
        torch.zeros_like(outputs.grad[~masks.query_validity]),
    )
    assert torch.equal(
        outputs.grad[masks.query_validity],
        torch.ones_like(outputs.grad[masks.query_validity]),
    )


def test_zero_invalid_query_outputs_rejects_nonfinite_values_before_masking() -> None:
    masks = _causal_masks()
    outputs = torch.zeros(
        masks.nonempty_node_count,
        T,
        MODEL_DIM,
        dtype=torch.float64,
    )
    outputs[0, 4, 0] = float("nan")

    with pytest.raises(ValueError):
        zero_transformer_invalid_query_outputs(outputs, masks)


def test_empty_canonical_batch_masks_and_outputs_are_supported() -> None:
    raw = canonicalize_transformer_history(_all_zero_history())
    adapter = TransformerInputAdapter(D, MODEL_DIM).double()
    adapted = adapter.adapt_batch(raw)
    masks = build_transformer_attention_masks(
        adapted,
        attention_direction=TransformerAttentionDirection.CAUSAL,
    )

    assert masks.nonempty_node_count == 0
    assert masks.primitive_allowed.shape == (0, T, T)
    assert masks.semantic_allowed.shape == (0, T, T)
    assert masks.has_fully_masked_primitive_rows is False

    outputs = torch.empty(0, T, MODEL_DIM, dtype=torch.float64)
    zeroed = zero_transformer_invalid_query_outputs(outputs, masks)
    assert zeroed.shape == outputs.shape


# =============================================================================
# Cross-module integration and optional CUDA coverage
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_layout_adapter_position_mask_pipeline_for_supported_dtypes(
    dtype: torch.dtype,
) -> None:
    history = _history(
        padding_direction=TemporalPaddingDirection.LEFT,
        dtype=dtype,
    )
    raw = canonicalize_transformer_history(history)
    adapter = TransformerInputAdapter(D, MODEL_DIM).to(dtype=dtype)
    adapted = adapter.adapt_batch(raw)
    position = SinusoidalAbsoluteSequenceIndexEncoding(MODEL_DIM, HEADS)
    positioned = position.position_batch(adapted)
    masks = build_transformer_attention_masks(
        positioned,
        attention_direction=TransformerAttentionDirection.CAUSAL,
    )

    assert positioned.dtype == dtype
    assert positioned.value_stage == TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE
    assert not masks.has_fully_masked_primitive_rows
    assert torch.equal(
        positioned.values[~positioned.timestep_mask],
        torch.zeros_like(positioned.values[~positioned.timestep_mask]),
    )


def test_learned_relative_bias_composes_with_masks_end_to_end() -> None:
    batch, _ = _adapted(lengths=(3, 0, 3, 2))
    position = LearnedRelativeSequenceDisplacementBias(
        MODEL_DIM,
        HEADS,
        max_sequence_length=3,
    ).double()
    positioned = position.position_batch(batch)
    masks = build_transformer_attention_masks(
        positioned,
        attention_direction=TransformerAttentionDirection.CAUSAL,
    )
    bias = build_transformer_attention_position_bias(
        position,
        T,
        device=positioned.device,
        dtype=positioned.dtype,
    )
    assert bias is not None

    logits = torch.zeros(
        positioned.nonempty_node_count,
        HEADS,
        T,
        T,
        dtype=positioned.dtype,
    )
    masked = mask_transformer_attention_logits(
        logits,
        masks,
        relative_position_bias=bias,
    )
    primitive = torch.softmax(masked, dim=-1)
    semantic = apply_transformer_attention_probability_semantics(
        primitive,
        masks,
    )

    assert torch.isfinite(semantic).all()
    assert torch.equal(
        semantic.masked_select(
            (~masks.semantic_allowed).unsqueeze(1).expand_as(semantic)
        ),
        torch.zeros_like(
            semantic.masked_select(
                (~masks.semantic_allowed).unsqueeze(1).expand_as(semantic)
            )
        ),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_core_pipeline_preserves_cuda_device() -> None:
    requested_device = torch.device("cuda")
    history = _history(
        device=requested_device,
        dtype=torch.float32,
    )
    device = history.device

    raw = canonicalize_transformer_history(history)
    adapter = TransformerInputAdapter(
        D,
        MODEL_DIM,
    ).to(
        device=device,
        dtype=torch.float32,
    )
    adapted = adapter.adapt_batch(raw)
    position = SinusoidalAbsoluteSequenceIndexEncoding(
        MODEL_DIM,
        HEADS,
    )
    positioned = position.position_batch(adapted)
    masks = build_transformer_attention_masks(
        positioned,
        attention_direction=(
            TransformerAttentionDirection.CAUSAL
        ),
    )

    assert raw.device == device


# =============================================================================
# Signature guards for the compact boundary
# =============================================================================


@pytest.mark.parametrize(
    ("function", "expected_parameters"),
    (
        (canonicalize_transformer_history, ("source_history",)),
        (restore_transformer_sequence, ("canonical_sequence", "layout")),
        (restore_transformer_attention, ("canonical_probabilities", "layout")),
        (adapt_transformer_input, ("batch", "adapter")),
        (apply_transformer_position_encoding, ("batch", "position_encoding")),
    ),
)
def test_core_function_signatures_remain_compact(
    function: object,
    expected_parameters: tuple[str, ...],
) -> None:
    signature = inspect.signature(function)
    assert tuple(signature.parameters) == expected_parameters
