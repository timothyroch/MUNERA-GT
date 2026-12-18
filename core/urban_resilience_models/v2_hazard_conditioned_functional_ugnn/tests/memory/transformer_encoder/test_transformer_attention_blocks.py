"""
Consolidated Phase 7 tests for self-attention, feed-forward, and blocks.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    transformer_encoder/
                        test_transformer_attention_blocks.py

Modules under test:
    memory/transformer_encoder/multihead_self_attention.py
    memory/transformer_encoder/feed_forward.py
    memory/transformer_encoder/transformer_block.py

The suite validates:

- separate Q/K/V/output projections;
- SDPA fast-path and manual probability-path parity;
- pre-dropout summary and source-aligned full traces;
- causal, bidirectional, padding, and zero-history semantics;
- learned relative-position bias propagation;
- position-wise GELU feed-forward behavior;
- independent attention and feed-forward residual branches;
- exact pre-norm block equations;
- exact-zero padded values and gradients;
- dtype, device, shape, stage, finiteness, and configuration boundaries.
"""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
import inspect
import math

import pytest
import torch
from torch import nn

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.feed_forward as feed_forward_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.multihead_self_attention as self_attention_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.transformer_block as transformer_block_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    MemoryActivation,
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
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.feed_forward import (
    TRANSFORMER_FEED_FORWARD_ACTIVATION,
    TRANSFORMER_FEED_FORWARD_ARCHITECTURE,
    TRANSFORMER_FEED_FORWARD_DROPOUT_POLICY,
    TRANSFORMER_FEED_FORWARD_GELU_APPROXIMATION,
    TRANSFORMER_FEED_FORWARD_IMPLEMENTATION_VERSION,
    TRANSFORMER_FEED_FORWARD_PADDING_POLICY,
    TRANSFORMER_FEED_FORWARD_SCIENTIFIC_INTERPRETATION,
    TRANSFORMER_FEED_FORWARD_TEMPORAL_POLICY,
    PositionWiseFeedForward,
    TransformerFeedForward,
    TransformerPositionWiseFeedForward,
    apply_position_wise_feed_forward,
    apply_transformer_feed_forward,
    build_position_wise_feed_forward,
    build_transformer_feed_forward,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.input_adapter import (
    TransformerInputAdapter,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.masking import (
    TransformerAttentionMasks,
    build_transformer_attention_masks,
    build_transformer_attention_masks_from_config,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.multihead_self_attention import (
    TRANSFORMER_ATTENTION_DROPOUT_POLICY,
    TRANSFORMER_ATTENTION_FAST_PATH_POLICY,
    TRANSFORMER_ATTENTION_KERNEL_CAUSAL_FLAG_POLICY,
    TRANSFORMER_ATTENTION_SCALING_POLICY,
    TRANSFORMER_ATTENTION_TRACE_PATH_POLICY,
    TRANSFORMER_ATTENTION_TRACE_PROBABILITY_POLICY,
    TRANSFORMER_QKV_PROJECTION_POLICY,
    TRANSFORMER_SELF_ATTENTION_EMPTY_BATCH_POLICY,
    TRANSFORMER_SELF_ATTENTION_IMPLEMENTATION_VERSION,
    TRANSFORMER_SELF_ATTENTION_INPUT_STAGE,
    TRANSFORMER_SELF_ATTENTION_OUTPUT_STAGE,
    TRANSFORMER_SELF_ATTENTION_PADDING_POLICY,
    TRANSFORMER_SELF_ATTENTION_SCIENTIFIC_INTERPRETATION,
    MultiheadSelfAttention,
    SelfAttentionResult,
    TemporalMultiheadSelfAttention,
    TransformerMultiheadSelfAttention,
    TransformerSelfAttentionResult,
    apply_multihead_self_attention,
    apply_transformer_multihead_self_attention,
    build_multihead_self_attention,
    build_transformer_attention_trace,
    build_transformer_multihead_self_attention,
    summarize_transformer_attention_probabilities,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.positional_encoding import (
    build_transformer_attention_position_bias,
    build_transformer_position_encoding,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.schemas import (
    TransformerAttentionDirection,
    TransformerAttentionExecutionPath,
    TransformerAttentionProbabilitySemantics,
    TransformerLayerTrace,
    TransformerTracePolicy,
    _CanonicalTransformerBatch,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.sequence_layout import (
    canonicalize_transformer_history,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.transformer_block import (
    TRANSFORMER_BLOCK_IMPLEMENTATION_VERSION,
    TRANSFORMER_BLOCK_INPUT_STAGES,
    TRANSFORMER_BLOCK_LAYER_NORM_EPS,
    TRANSFORMER_BLOCK_NORMALIZATION_POLICY,
    TRANSFORMER_BLOCK_OUTPUT_STAGE,
    TRANSFORMER_BLOCK_PADDING_POLICY,
    TRANSFORMER_BLOCK_RESIDUAL_DROPOUT_POLICY,
    TRANSFORMER_BLOCK_RESIDUAL_POLICY,
    TRANSFORMER_BLOCK_SCIENTIFIC_INTERPRETATION,
    TRANSFORMER_BLOCK_ZERO_HISTORY_POLICY,
    PreNormTransformerBlock,
    TemporalTransformerBlock,
    TransformerBlock,
    TransformerBlockOutput,
    TransformerBlockResult,
    apply_pre_norm_transformer_block,
    apply_transformer_block,
    build_pre_norm_transformer_block,
    build_transformer_block,
)


N = 4
T = 5
D = 3
MODEL_DIM = 8
HEADS = 2
FF_DIM = 24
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
        raise ValueError("NONE padding requires full lengths in this factory.")

    return torch.ones(
        int(lengths.numel()),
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
    values = torch.zeros(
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

    for node_index in range(node_count):
        valid_slots = torch.nonzero(
            mask[node_index],
            as_tuple=False,
        ).flatten()
        logical_length = int(valid_slots.numel())

        for logical_index, source_slot in enumerate(valid_slots.tolist()):
            base = 100.0 * node_index + 10.0 * logical_index
            values[node_index, source_slot] = torch.arange(
                base + 1.0,
                base + 1.0 + D,
                dtype=dtype,
                device=device,
            )
            coordinates[node_index, source_slot] = float(
                logical_index - logical_length
            )

    if requires_grad:
        values.requires_grad_()

    return HistoricalSequenceInputs(
        history=values,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=tuple(
                f"node-{index}"
                for index in range(node_count)
            ),
            node_batch_index=torch.zeros(
                node_count,
                dtype=torch.long,
                device=device,
            ),
            graph_count=1,
            graph_ids=("graph-0",),
            source_fingerprint=f"attention-block-node-axis-{source_suffix}",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=("feature-0", "feature-1", "feature-2"),
            source_fingerprint=(
                f"attention-block-feature-axis-{source_suffix}"
            ),
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="attention-block-panel",
            source_kind="historical-node-sequence",
            source_fingerprint=f"attention-block-source-{source_suffix}",
            preprocessing_fingerprint=(
                f"attention-block-preprocessing-{source_suffix}"
            ),
        ),
        padding_direction=padding_direction,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            if any(length == 0 for length in lengths)
            else HistoryZeroLengthPolicy.ERROR
        ),
    )


def _config(
    *,
    dropout: float = 0.0,
    attention_dropout: float = 0.0,
    causal_attention: bool = True,
    positional_encoding: TransformerPositionalEncodingKind = (
        TransformerPositionalEncodingKind.SINUSOIDAL
    ),
    max_sequence_length: int | None = None,
    activation: MemoryActivation = MemoryActivation.GELU,
    norm_first: bool = True,
    use_bias: bool = True,
    model_dim: int = MODEL_DIM,
    num_heads: int = HEADS,
    feed_forward_dim: int = FF_DIM,
) -> TransformerSequenceEncoderConfig:
    return TransformerSequenceEncoderConfig(
        input_dim=D,
        model_dim=model_dim,
        num_layers=2,
        num_heads=num_heads,
        feed_forward_dim=feed_forward_dim,
        dropout=dropout,
        attention_dropout=attention_dropout,
        activation=activation,
        positional_encoding=positional_encoding,
        causal_attention=causal_attention,
        norm_first=norm_first,
        use_bias=use_bias,
        max_sequence_length=max_sequence_length,
    )


def _positioned_batch(
    *,
    history: HistoricalSequenceInputs | None = None,
    config: TransformerSequenceEncoderConfig | None = None,
    adapter: TransformerInputAdapter | None = None,
) -> tuple[
    HistoricalSequenceInputs,
    TransformerSequenceEncoderConfig,
    TransformerInputAdapter,
    object,
    _CanonicalTransformerBatch,
    TransformerAttentionMasks,
    torch.Tensor | None,
]:
    if history is None:
        history = _history()

    if config is None:
        config = _config()

    raw = canonicalize_transformer_history(
        history
    )

    if adapter is None:
        adapter = TransformerInputAdapter.from_config(
            config
        ).to(
            device=history.device,
            dtype=history.dtype,
        )

    adapted = adapter.adapt_batch(
        raw
    )

    position = build_transformer_position_encoding(
        config
    ).to(
        device=history.device,
        dtype=history.dtype,
    )

    positioned = position.position_batch(
        adapted
    )

    masks = build_transformer_attention_masks_from_config(
        positioned,
        config,
    )

    relative_bias = (
        build_transformer_attention_position_bias(
            position,
            positioned.sequence_length,
            device=positioned.device,
            dtype=positioned.dtype,
        )
    )

    return (
        history,
        config,
        adapter,
        position,
        positioned,
        masks,
        relative_bias,
    )


def _attention(
    config: TransformerSequenceEncoderConfig,
    *,
    training: bool = False,
) -> TransformerMultiheadSelfAttention:
    module = build_transformer_multihead_self_attention(
        config
    ).to(
        dtype=torch.float64
    )
    module.train(
        training
    )
    return module


def _block(
    config: TransformerSequenceEncoderConfig,
    *,
    training: bool = False,
) -> TransformerBlock:
    module = build_transformer_block(
        config
    ).to(
        dtype=torch.float64
    )
    module.train(
        training
    )
    return module


def _batch_with_leaf_values(
    batch: _CanonicalTransformerBatch,
) -> tuple[_CanonicalTransformerBatch, torch.Tensor]:
    values = (
        batch
        .values
        .detach()
        .clone()
        .requires_grad_()
    )

    rebuilt = _CanonicalTransformerBatch(
        values=values,
        timestep_mask=batch.timestep_mask,
        lengths=batch.lengths,
        nonempty_node_indices=(
            batch.nonempty_node_indices
        ),
        canonical_to_source_positions=(
            batch.canonical_to_source_positions
        ),
        source_node_count=batch.source_node_count,
        original_padding_direction=(
            batch.original_padding_direction
        ),
        value_stage=batch.value_stage,
    )
    return rebuilt, values


def _uniform_primitive_probabilities(
    masks: TransformerAttentionMasks,
    *,
    num_heads: int = HEADS,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    allowed = (
        masks
        .primitive_allowed
        .unsqueeze(1)
        .expand(
            masks.nonempty_node_count,
            num_heads,
            masks.sequence_length,
            masks.sequence_length,
        )
    )
    counts = allowed.sum(
        dim=-1,
        keepdim=True,
    )
    return (
        allowed.to(dtype=dtype)
        / counts.to(dtype=dtype)
    )


def _one_hot_primitive_probabilities(
    masks: TransformerAttentionMasks,
    *,
    num_heads: int = HEADS,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    allowed = (
        masks
        .primitive_allowed
        .unsqueeze(1)
        .expand(
            masks.nonempty_node_count,
            num_heads,
            masks.sequence_length,
            masks.sequence_length,
        )
    )
    first_allowed = allowed.to(
        dtype=torch.long
    ).argmax(
        dim=-1
    )
    probabilities = torch.zeros(
        masks.nonempty_node_count,
        num_heads,
        masks.sequence_length,
        masks.sequence_length,
        dtype=dtype,
        device=masks.device,
    )
    probabilities.scatter_(
        -1,
        first_allowed.unsqueeze(-1),
        1.0,
    )
    return probabilities


# =============================================================================
# Module identities, public exports, aliases, and signatures
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        TRANSFORMER_SELF_ATTENTION_IMPLEMENTATION_VERSION,
        TRANSFORMER_SELF_ATTENTION_INPUT_STAGE,
        TRANSFORMER_SELF_ATTENTION_OUTPUT_STAGE,
        TRANSFORMER_QKV_PROJECTION_POLICY,
        TRANSFORMER_ATTENTION_SCALING_POLICY,
        TRANSFORMER_ATTENTION_FAST_PATH_POLICY,
        TRANSFORMER_ATTENTION_TRACE_PATH_POLICY,
        TRANSFORMER_ATTENTION_KERNEL_CAUSAL_FLAG_POLICY,
        TRANSFORMER_ATTENTION_DROPOUT_POLICY,
        TRANSFORMER_ATTENTION_TRACE_PROBABILITY_POLICY,
        TRANSFORMER_SELF_ATTENTION_PADDING_POLICY,
        TRANSFORMER_SELF_ATTENTION_EMPTY_BATCH_POLICY,
        TRANSFORMER_SELF_ATTENTION_SCIENTIFIC_INTERPRETATION,
        TRANSFORMER_FEED_FORWARD_IMPLEMENTATION_VERSION,
        TRANSFORMER_FEED_FORWARD_ARCHITECTURE,
        TRANSFORMER_FEED_FORWARD_ACTIVATION,
        TRANSFORMER_FEED_FORWARD_GELU_APPROXIMATION,
        TRANSFORMER_FEED_FORWARD_DROPOUT_POLICY,
        TRANSFORMER_FEED_FORWARD_PADDING_POLICY,
        TRANSFORMER_FEED_FORWARD_TEMPORAL_POLICY,
        TRANSFORMER_FEED_FORWARD_SCIENTIFIC_INTERPRETATION,
        TRANSFORMER_BLOCK_IMPLEMENTATION_VERSION,
        TRANSFORMER_BLOCK_OUTPUT_STAGE,
        TRANSFORMER_BLOCK_NORMALIZATION_POLICY,
        TRANSFORMER_BLOCK_RESIDUAL_POLICY,
        TRANSFORMER_BLOCK_RESIDUAL_DROPOUT_POLICY,
        TRANSFORMER_BLOCK_PADDING_POLICY,
        TRANSFORMER_BLOCK_ZERO_HISTORY_POLICY,
        TRANSFORMER_BLOCK_SCIENTIFIC_INTERPRETATION,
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


def test_fixed_architecture_policy_values_are_exact() -> None:
    assert TRANSFORMER_QKV_PROJECTION_POLICY == (
        "separate_query_key_value_linear_projections"
    )
    assert TRANSFORMER_ATTENTION_SCALING_POLICY == (
        "inverse_square_root_head_dimension"
    )
    assert TRANSFORMER_ATTENTION_KERNEL_CAUSAL_FLAG_POLICY == (
        "explicit_complete_mask_and_is_causal_false"
    )
    assert TRANSFORMER_FEED_FORWARD_ARCHITECTURE == (
        "linear_gelu_dropout_linear"
    )
    assert TRANSFORMER_FEED_FORWARD_ACTIVATION == "gelu"
    assert TRANSFORMER_FEED_FORWARD_GELU_APPROXIMATION == "none"
    assert TRANSFORMER_BLOCK_NORMALIZATION_POLICY == (
        "pre_norm_attention_then_pre_norm_feed_forward"
    )
    assert TRANSFORMER_BLOCK_LAYER_NORM_EPS == 1e-5


def test_block_input_stage_vocabulary_is_exact() -> None:
    assert TRANSFORMER_BLOCK_INPUT_STAGES == (
        "canonical_position_enriched",
        "canonical_transformer_block_output",
    )


def test_self_attention_aliases_preserve_exact_classes_and_functions() -> None:
    assert MultiheadSelfAttention is TransformerMultiheadSelfAttention
    assert TemporalMultiheadSelfAttention is TransformerMultiheadSelfAttention
    assert SelfAttentionResult is TransformerSelfAttentionResult
    assert build_multihead_self_attention is (
        build_transformer_multihead_self_attention
    )
    assert apply_multihead_self_attention is (
        apply_transformer_multihead_self_attention
    )


def test_feed_forward_aliases_preserve_exact_classes_and_functions() -> None:
    assert PositionWiseFeedForward is TransformerFeedForward
    assert TransformerPositionWiseFeedForward is TransformerFeedForward
    assert build_position_wise_feed_forward is build_transformer_feed_forward
    assert apply_position_wise_feed_forward is apply_transformer_feed_forward


def test_block_aliases_preserve_exact_classes_and_functions() -> None:
    assert TemporalTransformerBlock is TransformerBlock
    assert PreNormTransformerBlock is TransformerBlock
    assert TransformerBlockOutput is TransformerBlockResult
    assert build_pre_norm_transformer_block is build_transformer_block
    assert apply_pre_norm_transformer_block is apply_transformer_block


@pytest.mark.parametrize(
    ("module", "private_name"),
    (
        (self_attention_module, "_split_attention_heads"),
        (self_attention_module, "_merge_attention_heads"),
        (feed_forward_module, "_zero_padding"),
        (transformer_block_module, "_apply_residual_branch"),
    ),
)
def test_private_helpers_are_not_exported(
    module: object,
    private_name: str,
) -> None:
    assert private_name not in module.__all__


def test_self_attention_forward_signature_is_keyword_bounded() -> None:
    signature = inspect.signature(
        TransformerMultiheadSelfAttention.forward
    )
    assert tuple(signature.parameters) == (
        "self",
        "batch",
        "masks",
        "relative_position_bias",
        "trace_policy",
    )
    assert signature.parameters[
        "relative_position_bias"
    ].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters[
        "trace_policy"
    ].kind is inspect.Parameter.KEYWORD_ONLY


def test_feed_forward_forward_signature_is_compact() -> None:
    assert tuple(
        inspect.signature(
            TransformerFeedForward.forward
        ).parameters
    ) == (
        "self",
        "values",
        "timestep_mask",
    )


def test_block_forward_signature_is_keyword_bounded() -> None:
    signature = inspect.signature(
        TransformerBlock.forward
    )
    assert tuple(signature.parameters) == (
        "self",
        "batch",
        "masks",
        "layer_index",
        "relative_position_bias",
        "trace_policy",
    )
    assert signature.parameters[
        "layer_index"
    ].kind is inspect.Parameter.KEYWORD_ONLY


# =============================================================================
# Self-attention construction and static architecture
# =============================================================================


def test_self_attention_constructor_freezes_dimensions_and_scale() -> None:
    module = TransformerMultiheadSelfAttention(
        MODEL_DIM,
        HEADS,
        attention_dropout=0.25,
        use_bias=True,
        causal_attention=True,
    )
    assert module.model_dim == MODEL_DIM
    assert module.num_heads == HEADS
    assert module.head_dim == MODEL_DIM // HEADS
    assert module.scale == pytest.approx(
        1.0 / math.sqrt(MODEL_DIM // HEADS)
    )
    assert module.attention_dropout == 0.25
    assert module.attention_direction == TransformerAttentionDirection.CAUSAL


def test_self_attention_uses_four_separate_linear_projections() -> None:
    module = TransformerMultiheadSelfAttention(
        MODEL_DIM,
        HEADS,
    )
    projections = (
        module.query_projection,
        module.key_projection,
        module.value_projection,
        module.output_projection,
    )
    assert all(
        isinstance(layer, nn.Linear)
        for layer in projections
    )
    assert len(
        {
            id(layer.weight)
            for layer in projections
        }
    ) == 4
    assert all(
        layer.weight.shape == (
            MODEL_DIM,
            MODEL_DIM,
        )
        for layer in projections
    )


def test_self_attention_from_config_copies_exact_fields() -> None:
    config = _config(
        attention_dropout=0.2,
        causal_attention=False,
        use_bias=False,
    )
    module = TransformerMultiheadSelfAttention.from_config(
        config
    )
    assert module.model_dim == config.model_dim
    assert module.num_heads == config.num_heads
    assert module.attention_dropout == config.attention_dropout
    assert module.use_bias is False
    assert module.attention_direction == (
        TransformerAttentionDirection.BIDIRECTIONAL
    )
    assert module.query_projection.bias is None
    assert module.key_projection.bias is None
    assert module.value_projection.bias is None
    assert module.output_projection.bias is None


@pytest.mark.parametrize(
    ("args", "error_type"),
    (
        ((0, 2), ValueError),
        ((8, 0), ValueError),
        ((7, 2), ValueError),
    ),
)
def test_self_attention_rejects_invalid_dimensions(
    args: tuple[int, int],
    error_type: type[Exception],
) -> None:
    with pytest.raises(
        error_type
    ):
        TransformerMultiheadSelfAttention(
            *args
        )


@pytest.mark.parametrize(
    "dropout",
    (
        -0.1,
        1.0,
        float("nan"),
    ),
)
def test_self_attention_rejects_invalid_attention_dropout(
    dropout: float,
) -> None:
    with pytest.raises(
        ValueError
    ):
        TransformerMultiheadSelfAttention(
            MODEL_DIM,
            HEADS,
            attention_dropout=dropout,
        )


def test_self_attention_rejects_non_boolean_flags() -> None:
    with pytest.raises(
        TypeError
    ):
        TransformerMultiheadSelfAttention(
            MODEL_DIM,
            HEADS,
            use_bias=1,  # type: ignore[arg-type]
        )

    with pytest.raises(
        TypeError
    ):
        TransformerMultiheadSelfAttention(
            MODEL_DIM,
            HEADS,
            causal_attention=1,  # type: ignore[arg-type]
        )


def test_self_attention_dropout_active_reflects_training_state() -> None:
    module = TransformerMultiheadSelfAttention(
        MODEL_DIM,
        HEADS,
        attention_dropout=0.3,
    )
    module.train()
    assert module.attention_dropout_active
    module.eval()
    assert not module.attention_dropout_active


# =============================================================================
# Self-attention execution paths, traces, restoration, and gradients
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_self_attention_fast_path_preserves_shape_dtype_and_padding(
    dtype: torch.dtype,
) -> None:
    history = _history(
        dtype=dtype
    )
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        history=history
    )
    module = build_transformer_multihead_self_attention(
        config
    ).to(
        dtype=dtype
    )
    module.eval()

    result = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy=TransformerTracePolicy.NONE,
    )

    assert result.values.shape == positioned.values.shape
    assert result.dtype == dtype
    assert result.device == positioned.device
    assert result.batch.value_stage == (
        TRANSFORMER_SELF_ATTENTION_OUTPUT_STAGE
    )
    assert result.execution_path == (
        TransformerAttentionExecutionPath.SDPA_FAST
    )
    assert result.attention_trace is None
    assert torch.equal(
        result.values[
            ~positioned.timestep_mask
        ],
        torch.zeros_like(
            result.values[
                ~positioned.timestep_mask
            ]
        ),
    )


@pytest.mark.parametrize(
    "trace_policy",
    (
        TransformerTracePolicy.SUMMARY,
        TransformerTracePolicy.FULL,
    ),
)
def test_self_attention_trace_policies_use_manual_path(
    trace_policy: TransformerTracePolicy,
) -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch()
    module = _attention(
        config
    )

    result = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy=trace_policy,
    )

    assert result.execution_path == (
        TransformerAttentionExecutionPath.MANUAL_PROBABILITY
    )
    assert result.attention_trace is not None
    assert result.attention_trace.trace_policy == trace_policy
    assert result.attention_trace.probability_semantics == (
        TransformerAttentionProbabilitySemantics.PRE_DROPOUT_NORMALIZED
    )
    assert result.attention_trace.contains_computed_probabilities
    assert result.attention_trace.source_aligned
    assert result.attention_trace.detached
    assert not result.attention_trace.head_averaged


def test_summary_trace_retains_no_full_probability_tensor() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch()
    result = _attention(
        config
    )(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="summary",
    )

    assert result.attention_trace is not None
    assert result.attention_trace.probabilities is None
    assert result.attention_trace.summary.valid_query_count == (
        HEADS
        * int(
            positioned
            .timestep_mask
            .sum()
            .item()
        )
    )


@pytest.mark.parametrize(
    "padding_direction",
    (
        TemporalPaddingDirection.RIGHT,
        TemporalPaddingDirection.LEFT,
    ),
)
def test_full_trace_is_source_aligned_and_zero_on_source_padding(
    padding_direction: TemporalPaddingDirection,
) -> None:
    history = _history(
        padding_direction=padding_direction
    )
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        history=history
    )
    result = _attention(
        config
    )(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )

    probabilities = result.attention_trace.probabilities
    assert probabilities is not None
    assert probabilities.shape == (
        history.node_count,
        HEADS,
        history.sequence_length,
        history.sequence_length,
    )
    assert probabilities.device == history.device
    assert probabilities.dtype == history.dtype
    assert not probabilities.requires_grad

    query_padding = (
        ~history.timestep_mask
    ).unsqueeze(
        1
    ).unsqueeze(
        -1
    ).expand_as(
        probabilities
    )
    key_padding = (
        ~history.timestep_mask
    ).unsqueeze(
        1
    ).unsqueeze(
        2
    ).expand_as(
        probabilities
    )

    assert torch.equal(
        probabilities[
            query_padding
        ],
        torch.zeros_like(
            probabilities[
                query_padding
            ]
        ),
    )
    assert torch.equal(
        probabilities[
            key_padding
        ],
        torch.zeros_like(
            probabilities[
                key_padding
            ]
        ),
    )
    assert torch.equal(
        probabilities[1],
        torch.zeros_like(
            probabilities[1]
        ),
    )


def test_causal_full_trace_has_no_future_probability_mass() -> None:
    history, config, _, _, _, _, _ = _positioned_batch()
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        history=history,
        config=config,
    )
    result = _attention(
        config
    )(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )
    probabilities = result.attention_trace.probabilities
    assert probabilities is not None

    for node_index in range(history.node_count):
        valid_slots = torch.nonzero(
            history.timestep_mask[node_index],
            as_tuple=False,
        ).flatten()

        for logical_query, source_query in enumerate(
            valid_slots.tolist()
        ):
            future_slots = valid_slots[
                logical_query + 1 :
            ]
            if future_slots.numel() > 0:
                assert torch.equal(
                    probabilities[
                        node_index,
                        :,
                        source_query,
                        future_slots,
                    ],
                    torch.zeros_like(
                        probabilities[
                            node_index,
                            :,
                            source_query,
                            future_slots,
                        ]
                    ),
                )


def test_bidirectional_summary_marks_future_mass_not_applicable() -> None:
    config = _config(
        causal_attention=False
    )
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    result = _attention(
        config
    )(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="summary",
    )

    assert result.attention_trace is not None
    assert (
        result.attention_trace.summary.maximum_future_mass
        is None
    )


@pytest.mark.parametrize(
    "causal_attention",
    (
        True,
        False,
    ),
)
def test_fast_and_manual_attention_match_in_eval_without_dropout(
    causal_attention: bool,
) -> None:
    config = _config(
        causal_attention=causal_attention,
        attention_dropout=0.0,
    )
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    module = _attention(
        config
    )
    module.eval()

    fast = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="none",
    )
    manual = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="summary",
    )

    assert torch.allclose(
        fast.values,
        manual.values,
        rtol=1e-10,
        atol=1e-10,
    )


def test_fast_and_manual_attention_match_with_learned_relative_bias() -> None:
    config = _config(
        positional_encoding=(
            TransformerPositionalEncodingKind.LEARNED_RELATIVE
        ),
        max_sequence_length=T,
    )
    (
        _,
        _,
        _,
        position,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    assert relative_bias is not None

    with torch.no_grad():
        position.relative_bias.copy_(
            torch.linspace(
                -0.5,
                0.5,
                steps=position.relative_bias.numel(),
                dtype=position.relative_bias.dtype,
                device=position.relative_bias.device,
            ).reshape_as(
                position.relative_bias
            )
        )

    relative_bias = build_transformer_attention_position_bias(
        position,
        positioned.sequence_length,
        device=positioned.device,
        dtype=positioned.dtype,
    )

    module = _attention(
        config
    )
    module.eval()

    fast = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="none",
    )
    manual = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )

    assert torch.allclose(
        fast.values,
        manual.values,
        rtol=1e-10,
        atol=1e-10,
    )


def test_self_attention_gradients_reach_inputs_and_all_projections() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch()
    leaf_batch, leaf_values = _batch_with_leaf_values(
        positioned
    )
    module = _attention(
        config
    )

    result = module(
        leaf_batch,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )
    result.values.square().sum().backward()

    assert leaf_values.grad is not None
    assert torch.equal(
        leaf_values.grad[
            ~leaf_batch.timestep_mask
        ],
        torch.zeros_like(
            leaf_values.grad[
                ~leaf_batch.timestep_mask
            ]
        ),
    )
    assert module.query_projection.weight.grad is not None
    assert module.key_projection.weight.grad is not None
    assert module.value_projection.weight.grad is not None
    assert module.output_projection.weight.grad is not None


def test_learned_relative_bias_receives_gradient() -> None:
    config = _config(
        positional_encoding=(
            TransformerPositionalEncodingKind.LEARNED_RELATIVE
        ),
        max_sequence_length=T,
    )
    (
        _,
        _,
        _,
        position,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    assert relative_bias is not None

    module = _attention(
        config
    )
    result = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )
    result.values.sum().backward()

    assert position.relative_bias.grad is not None
    assert torch.isfinite(
        position.relative_bias.grad
    ).all()


def test_attention_dropout_changes_outputs_but_not_pre_dropout_trace() -> None:
    config = _config(
        attention_dropout=0.5
    )
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    module = _attention(
        config,
        training=True,
    )

    torch.manual_seed(3)
    first = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )
    torch.manual_seed(7)
    second = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )

    assert not torch.equal(
        first.values[
            positioned.timestep_mask
        ],
        second.values[
            positioned.timestep_mask
        ],
    )
    assert torch.equal(
        first.attention_trace.probabilities,
        second.attention_trace.probabilities,
    )


def test_attention_dropout_is_disabled_in_evaluation() -> None:
    config = _config(
        attention_dropout=0.5
    )
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    module = _attention(
        config,
        training=False,
    )

    torch.manual_seed(1)
    first = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="summary",
    )
    torch.manual_seed(2)
    second = module(
        positioned,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="summary",
    )

    assert torch.equal(
        first.values,
        second.values,
    )


# =============================================================================
# Attention summary and trace helper semantics
# =============================================================================


def test_uniform_attention_summary_has_expected_zero_leakage_metrics() -> None:
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    probabilities = _uniform_primitive_probabilities(
        masks
    )
    summary = summarize_transformer_attention_probabilities(
        probabilities,
        masks,
    )

    assert summary.valid_query_count == (
        HEADS
        * int(
            positioned.timestep_mask.sum().item()
        )
    )
    assert summary.mean_entropy is not None
    assert summary.mean_entropy > 0.0
    assert summary.mean_normalized_entropy is not None
    assert 0.0 <= summary.mean_normalized_entropy <= 1.0
    assert summary.maximum_row_normalization_error == pytest.approx(
        0.0,
        abs=1e-12,
    )
    assert summary.maximum_invalid_key_mass == 0.0
    assert summary.maximum_padded_query_mass == 0.0
    assert summary.maximum_future_mass == 0.0


def test_one_hot_attention_summary_detects_near_one_hot_rows() -> None:
    (
        _,
        _,
        _,
        _,
        _,
        masks,
        _,
    ) = _positioned_batch()
    probabilities = _one_hot_primitive_probabilities(
        masks
    )
    summary = summarize_transformer_attention_probabilities(
        probabilities,
        masks,
    )

    assert summary.mean_entropy == pytest.approx(
        0.0,
        abs=1e-12,
    )
    assert summary.mean_normalized_entropy == pytest.approx(
        0.0,
        abs=1e-12,
    )
    assert summary.mean_max_probability == 1.0
    assert summary.near_one_hot_fraction == 1.0


@pytest.mark.parametrize(
    "threshold",
    (
        -0.1,
        1.1,
        float("nan"),
    ),
)
def test_attention_summary_rejects_invalid_near_one_hot_threshold(
    threshold: float,
) -> None:
    (
        _,
        _,
        _,
        _,
        _,
        masks,
        _,
    ) = _positioned_batch()

    with pytest.raises(
        ValueError
    ):
        summarize_transformer_attention_probabilities(
            _uniform_primitive_probabilities(
                masks
            ),
            masks,
            near_one_hot_threshold=threshold,
        )


def test_trace_builder_returns_none_for_none_policy() -> None:
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()

    assert build_transformer_attention_trace(
        _uniform_primitive_probabilities(
            masks
        ),
        masks,
        positioned,
        trace_policy="none",
    ) is None


def test_trace_builder_full_restores_source_axis() -> None:
    history = _history(
        padding_direction=TemporalPaddingDirection.LEFT
    )
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch(
        history=history
    )
    trace = build_transformer_attention_trace(
        _uniform_primitive_probabilities(
            masks
        ),
        masks,
        positioned,
        trace_policy="full",
    )

    assert trace is not None
    assert trace.probabilities is not None
    assert trace.probabilities.shape == (
        history.node_count,
        HEADS,
        T,
        T,
    )


# =============================================================================
# Self-attention validation and failure boundaries
# =============================================================================


def test_self_attention_rejects_wrong_input_stage() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    wrong_stage = _CanonicalTransformerBatch(
        values=positioned.values,
        timestep_mask=positioned.timestep_mask,
        lengths=positioned.lengths,
        nonempty_node_indices=positioned.nonempty_node_indices,
        canonical_to_source_positions=(
            positioned.canonical_to_source_positions
        ),
        source_node_count=positioned.source_node_count,
        original_padding_direction=positioned.original_padding_direction,
        value_stage="canonical_transformer_block_output",
    )

    with pytest.raises(
        ValueError,
        match="value_stage",
    ):
        _attention(
            config
        )(
            wrong_stage,
            masks,
        )


def test_self_attention_rejects_direction_mismatch() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        _,
        _,
    ) = _positioned_batch()
    bidirectional_masks = build_transformer_attention_masks(
        positioned,
        attention_direction=TransformerAttentionDirection.BIDIRECTIONAL,
    )

    with pytest.raises(
        ValueError,
        match="direction",
    ):
        _attention(
            config
        )(
            positioned,
            bidirectional_masks,
        )


def test_self_attention_rejects_relative_bias_shape_mismatch() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    bad_bias = torch.zeros(
        1,
        HEADS,
        T,
        T - 1,
        dtype=positioned.dtype,
    )

    with pytest.raises(
        ValueError,
        match="relative_position_bias",
    ):
        _attention(
            config
        )(
            positioned,
            masks,
            relative_position_bias=bad_bias,
        )


def test_self_attention_rejects_parameter_dtype_mismatch() -> None:
    history = _history(
        dtype=torch.float64
    )
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch(
        history=history
    )
    module = build_transformer_multihead_self_attention(
        config
    ).float()

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        module(
            positioned,
            masks,
        )


@pytest.mark.parametrize(
    "parameter_name",
    (
        "query_projection",
        "key_projection",
        "value_projection",
        "output_projection",
    ),
)
def test_self_attention_rejects_nonfinite_projection_parameters(
    parameter_name: str,
) -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    module = _attention(
        config
    )
    projection = getattr(
        module,
        parameter_name,
    )
    with torch.no_grad():
        projection.weight[0, 0] = float("nan")

    with pytest.raises(
        FloatingPointError
    ):
        module(
            positioned,
            masks,
        )


def test_self_attention_rejects_empty_canonical_batch() -> None:
    zero_history = _history(
        lengths=(0, 0)
    )
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch(
        history=zero_history
    )

    with pytest.raises(
        ValueError,
        match="all-zero-history short circuit",
    ):
        _attention(
            config
        )(
            positioned,
            masks,
        )


def test_self_attention_result_is_frozen_and_replace_is_validated() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    result = _attention(
        config
    )(
        positioned,
        masks,
    )

    with pytest.raises(
        FrozenInstanceError
    ):
        result.execution_path = "manual_probability"  # type: ignore[misc]

    replaced = result.replace(
        batch=result.batch
    )
    assert replaced.execution_path == result.execution_path

    with pytest.raises(
        ValueError
    ):
        result.replace(
            execution_path=(
                TransformerAttentionExecutionPath.MANUAL_PROBABILITY
            )
        )


# =============================================================================
# Feed-forward architecture, numerical behavior, and gradients
# =============================================================================


def test_feed_forward_constructor_freezes_exact_architecture() -> None:
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
        dropout=0.2,
        activation=MemoryActivation.GELU,
        use_bias=True,
    )
    assert module.model_dim == MODEL_DIM
    assert module.feed_forward_dim == FF_DIM
    assert module.dropout == 0.2
    assert module.activation_kind == MemoryActivation.GELU
    assert isinstance(
        module.input_projection,
        nn.Linear,
    )
    assert isinstance(
        module.activation,
        nn.GELU,
    )
    assert isinstance(
        module.activation_dropout,
        nn.Dropout,
    )
    assert isinstance(
        module.output_projection,
        nn.Linear,
    )
    assert module.input_projection.weight.shape == (
        FF_DIM,
        MODEL_DIM,
    )
    assert module.output_projection.weight.shape == (
        MODEL_DIM,
        FF_DIM,
    )


def test_feed_forward_from_config_copies_fields() -> None:
    config = _config(
        dropout=0.3,
        use_bias=False,
    )
    module = TransformerFeedForward.from_config(
        config
    )
    assert module.model_dim == config.model_dim
    assert module.feed_forward_dim == config.feed_forward_dim
    assert module.dropout == config.dropout
    assert module.use_bias is False
    assert module.input_projection.bias is None
    assert module.output_projection.bias is None


@pytest.mark.parametrize(
    ("model_dim", "feed_forward_dim"),
    (
        (0, 8),
        (8, 0),
        (8, 7),
    ),
)
def test_feed_forward_rejects_invalid_dimensions(
    model_dim: int,
    feed_forward_dim: int,
) -> None:
    with pytest.raises(
        ValueError
    ):
        TransformerFeedForward(
            model_dim,
            feed_forward_dim,
        )


@pytest.mark.parametrize(
    "dropout",
    (
        -0.1,
        1.0,
        float("nan"),
    ),
)
def test_feed_forward_rejects_invalid_dropout(
    dropout: float,
) -> None:
    with pytest.raises(
        ValueError
    ):
        TransformerFeedForward(
            MODEL_DIM,
            FF_DIM,
            dropout=dropout,
        )


@pytest.mark.parametrize(
    "activation",
    (
        MemoryActivation.RELU,
        MemoryActivation.SILU,
        MemoryActivation.TANH,
    ),
)
def test_feed_forward_rejects_unimplemented_activations(
    activation: MemoryActivation,
) -> None:
    with pytest.raises(
        NotImplementedError,
        match="gelu",
    ):
        TransformerFeedForward(
            MODEL_DIM,
            FF_DIM,
            activation=activation,
        )


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_feed_forward_preserves_shape_dtype_and_exact_zero_padding(
    dtype: torch.dtype,
) -> None:
    _, _, _, _, positioned, _, _ = _positioned_batch(
        history=_history(
            dtype=dtype
        )
    )
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
        dropout=0.0,
    ).to(
        dtype=dtype
    )
    module.eval()

    output = module(
        positioned.values,
        positioned.timestep_mask,
    )

    assert output.shape == positioned.values.shape
    assert output.dtype == dtype
    assert output.device == positioned.device
    assert torch.equal(
        output[
            ~positioned.timestep_mask
        ],
        torch.zeros_like(
            output[
                ~positioned.timestep_mask
            ]
        ),
    )


def test_feed_forward_biases_cannot_leak_into_padding() -> None:
    _, _, _, _, positioned, _, _ = _positioned_batch()
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
        dropout=0.0,
        use_bias=True,
    ).double()

    with torch.no_grad():
        module.input_projection.bias.fill_(
            5.0
        )
        module.output_projection.bias.fill_(
            7.0
        )

    output = module(
        positioned.values,
        positioned.timestep_mask,
    )
    assert torch.equal(
        output[
            ~positioned.timestep_mask
        ],
        torch.zeros_like(
            output[
                ~positioned.timestep_mask
            ]
        ),
    )


def test_feed_forward_is_position_wise_on_fully_valid_sequences() -> None:
    history = _history(
        lengths=(T, T),
        padding_direction=TemporalPaddingDirection.NONE,
    )
    _, _, _, _, positioned, _, _ = _positioned_batch(
        history=history
    )
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
        dropout=0.0,
    ).double()
    module.eval()

    permutation = torch.tensor(
        [4, 2, 0, 3, 1],
        dtype=torch.long,
    )
    inverse = torch.argsort(
        permutation
    )

    original = module(
        positioned.values,
        positioned.timestep_mask,
    )
    permuted = module(
        positioned.values[
            :,
            permutation,
        ],
        positioned.timestep_mask[
            :,
            permutation,
        ],
    )

    assert torch.allclose(
        original,
        permuted[
            :,
            inverse,
        ],
        rtol=0.0,
        atol=0.0,
    )


def test_feed_forward_gradients_reach_inputs_and_both_projections() -> None:
    _, _, _, _, positioned, _, _ = _positioned_batch()
    values = (
        positioned
        .values
        .detach()
        .clone()
        .requires_grad_()
    )
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
        dropout=0.0,
    ).double()

    output = module(
        values,
        positioned.timestep_mask,
    )
    output.square().sum().backward()

    assert values.grad is not None
    assert torch.equal(
        values.grad[
            ~positioned.timestep_mask
        ],
        torch.zeros_like(
            values.grad[
                ~positioned.timestep_mask
            ]
        ),
    )
    assert module.input_projection.weight.grad is not None
    assert module.output_projection.weight.grad is not None


def test_feed_forward_training_dropout_is_stochastic() -> None:
    _, _, _, _, positioned, _, _ = _positioned_batch()
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
        dropout=0.5,
    ).double()
    module.train()

    torch.manual_seed(1)
    first = module(
        positioned.values,
        positioned.timestep_mask,
    )
    torch.manual_seed(2)
    second = module(
        positioned.values,
        positioned.timestep_mask,
    )

    assert not torch.equal(
        first[
            positioned.timestep_mask
        ],
        second[
            positioned.timestep_mask
        ],
    )


def test_feed_forward_evaluation_is_deterministic() -> None:
    _, _, _, _, positioned, _, _ = _positioned_batch()
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
        dropout=0.5,
    ).double()
    module.eval()

    torch.manual_seed(1)
    first = module(
        positioned.values,
        positioned.timestep_mask,
    )
    torch.manual_seed(2)
    second = module(
        positioned.values,
        positioned.timestep_mask,
    )

    assert torch.equal(
        first,
        second,
    )


def test_feed_forward_accepts_empty_canonical_tensor() -> None:
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
    ).double()
    values = torch.empty(
        0,
        T,
        MODEL_DIM,
        dtype=torch.float64,
    )
    mask = torch.empty(
        0,
        T,
        dtype=torch.bool,
    )

    output = module(
        values,
        mask,
    )
    assert output.shape == (
        0,
        T,
        MODEL_DIM,
    )


def test_feed_forward_rejects_noncanonical_mask() -> None:
    _, _, _, _, positioned, _, _ = _positioned_batch()
    broken_mask = positioned.timestep_mask.clone()
    broken_mask[0] = torch.tensor(
        [True, False, True, False, False]
    )

    with pytest.raises(
        ValueError,
        match="canonical right-padded",
    ):
        TransformerFeedForward(
            MODEL_DIM,
            FF_DIM,
        ).double()(
            positioned.values,
            broken_mask,
        )


def test_feed_forward_rejects_hidden_padded_input_values() -> None:
    _, _, _, _, positioned, _, _ = _positioned_batch()
    values = positioned.values.clone()
    values[
        ~positioned.timestep_mask
    ] = 1.0

    with pytest.raises(
        ValueError,
        match="exactly zero",
    ):
        TransformerFeedForward(
            MODEL_DIM,
            FF_DIM,
        ).double()(
            values,
            positioned.timestep_mask,
        )


@pytest.mark.parametrize(
    "projection_name",
    (
        "input_projection",
        "output_projection",
    ),
)
def test_feed_forward_rejects_nonfinite_parameters(
    projection_name: str,
) -> None:
    _, _, _, _, positioned, _, _ = _positioned_batch()
    module = TransformerFeedForward(
        MODEL_DIM,
        FF_DIM,
    ).double()
    projection = getattr(
        module,
        projection_name,
    )

    with torch.no_grad():
        projection.weight[0, 0] = float("nan")

    with pytest.raises(
        FloatingPointError
    ):
        module(
            positioned.values,
            positioned.timestep_mask,
        )


# =============================================================================
# Transformer block construction and exact pre-norm architecture
# =============================================================================


def test_block_constructor_builds_distinct_pre_norm_branches() -> None:
    block = TransformerBlock(
        MODEL_DIM,
        HEADS,
        FF_DIM,
        dropout=0.2,
        attention_dropout=0.1,
        activation=MemoryActivation.GELU,
        causal_attention=True,
        norm_first=True,
        use_bias=True,
    )
    assert isinstance(
        block.attention_layer_norm,
        nn.LayerNorm,
    )
    assert isinstance(
        block.self_attention,
        TransformerMultiheadSelfAttention,
    )
    assert isinstance(
        block.attention_residual_dropout,
        nn.Dropout,
    )
    assert isinstance(
        block.feed_forward_layer_norm,
        nn.LayerNorm,
    )
    assert isinstance(
        block.feed_forward,
        TransformerFeedForward,
    )
    assert isinstance(
        block.feed_forward_residual_dropout,
        nn.Dropout,
    )
    assert (
        block.attention_residual_dropout
        is not block.feed_forward_residual_dropout
    )
    assert block.attention_layer_norm.eps == (
        TRANSFORMER_BLOCK_LAYER_NORM_EPS
    )
    assert block.feed_forward_layer_norm.eps == (
        TRANSFORMER_BLOCK_LAYER_NORM_EPS
    )


def test_block_from_config_copies_exact_architecture() -> None:
    config = _config(
        dropout=0.2,
        attention_dropout=0.1,
        causal_attention=False,
        use_bias=False,
    )
    block = TransformerBlock.from_config(
        config
    )
    assert block.model_dim == config.model_dim
    assert block.num_heads == config.num_heads
    assert block.feed_forward_dim == config.feed_forward_dim
    assert block.dropout == config.dropout
    assert block.attention_dropout == config.attention_dropout
    assert block.causal_attention is False
    assert block.self_attention.attention_direction == (
        TransformerAttentionDirection.BIDIRECTIONAL
    )
    assert block.self_attention.query_projection.bias is None
    assert block.feed_forward.input_projection.bias is None


@pytest.mark.parametrize(
    "norm_first",
    (
        False,
    ),
)
def test_block_rejects_post_norm(
    norm_first: bool,
) -> None:
    with pytest.raises(
        NotImplementedError,
        match="norm_first=True",
    ):
        TransformerBlock(
            MODEL_DIM,
            HEADS,
            FF_DIM,
            norm_first=norm_first,
        )


@pytest.mark.parametrize(
    "activation",
    (
        MemoryActivation.RELU,
        MemoryActivation.SILU,
        MemoryActivation.TANH,
    ),
)
def test_block_rejects_non_gelu_activation(
    activation: MemoryActivation,
) -> None:
    with pytest.raises(
        NotImplementedError,
        match="gelu",
    ):
        TransformerBlock(
            MODEL_DIM,
            HEADS,
            FF_DIM,
            activation=activation,
        )


def test_block_rejects_noncanonical_layer_norm_epsilon() -> None:
    with pytest.raises(
        ValueError,
        match="freezes layer_norm_eps",
    ):
        TransformerBlock(
            MODEL_DIM,
            HEADS,
            FF_DIM,
            layer_norm_eps=1e-6,
        )


# =============================================================================
# Transformer block execution, traces, residuals, and gradients
# =============================================================================


@pytest.mark.parametrize(
    "trace_policy",
    (
        TransformerTracePolicy.NONE,
        TransformerTracePolicy.SUMMARY,
        TransformerTracePolicy.FULL,
    ),
)
def test_block_preserves_shape_stage_padding_and_trace_contract(
    trace_policy: TransformerTracePolicy,
) -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch()
    block = _block(
        config
    )

    result = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
        trace_policy=trace_policy,
    )

    assert result.values.shape == positioned.values.shape
    assert result.batch.value_stage == TRANSFORMER_BLOCK_OUTPUT_STAGE
    assert result.layer_index == 0
    assert torch.equal(
        result.values[
            ~positioned.timestep_mask
        ],
        torch.zeros_like(
            result.values[
                ~positioned.timestep_mask
            ]
        ),
    )

    if trace_policy == TransformerTracePolicy.NONE:
        assert result.execution_path == (
            TransformerAttentionExecutionPath.SDPA_FAST
        )
        assert result.layer_trace is None
    else:
        assert result.execution_path == (
            TransformerAttentionExecutionPath.MANUAL_PROBABILITY
        )
        assert isinstance(
            result.layer_trace,
            TransformerLayerTrace,
        )
        assert result.layer_trace.layer_index == 0
        assert result.layer_trace.trace_policy == trace_policy


def test_block_full_trace_is_source_aligned() -> None:
    history = _history(
        padding_direction=TemporalPaddingDirection.LEFT
    )
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        history=history
    )
    result = _block(
        config
    )(
        positioned,
        masks,
        layer_index=3,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )

    probabilities = (
        result
        .layer_trace
        .attention
        .probabilities
    )
    assert probabilities is not None
    assert probabilities.shape == (
        history.node_count,
        HEADS,
        T,
        T,
    )
    assert result.layer_trace.layer_index == 3


def test_block_output_can_feed_a_later_block() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch()
    first_block = _block(
        config
    )
    second_block = _block(
        config
    )

    first = first_block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
    )
    second = second_block(
        first.batch,
        masks,
        layer_index=1,
        relative_position_bias=relative_bias,
        trace_policy="summary",
    )

    assert first.batch.value_stage == TRANSFORMER_BLOCK_OUTPUT_STAGE
    assert second.batch.value_stage == TRANSFORMER_BLOCK_OUTPUT_STAGE
    assert second.layer_index == 1
    assert second.layer_trace.layer_index == 1


def test_block_matches_exact_pre_norm_equations_when_dropout_disabled() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch()
    block = _block(
        config
    )
    block.eval()

    x = positioned.values

    attention_normalized = block.attention_layer_norm(
        x
    )
    attention_normalized = torch.where(
        positioned.timestep_mask.unsqueeze(-1),
        attention_normalized,
        torch.zeros_like(attention_normalized),
    )
    attention_batch = _CanonicalTransformerBatch(
        values=attention_normalized,
        timestep_mask=positioned.timestep_mask,
        lengths=positioned.lengths,
        nonempty_node_indices=positioned.nonempty_node_indices,
        canonical_to_source_positions=(
            positioned.canonical_to_source_positions
        ),
        source_node_count=positioned.source_node_count,
        original_padding_direction=positioned.original_padding_direction,
        value_stage=TRANSFORMER_SELF_ATTENTION_INPUT_STAGE,
    )
    attention_branch = block.self_attention(
        attention_batch,
        masks,
        relative_position_bias=relative_bias,
        trace_policy="none",
    ).values
    after_attention = torch.where(
        positioned.timestep_mask.unsqueeze(-1),
        x + attention_branch,
        torch.zeros_like(x),
    )

    feed_forward_normalized = block.feed_forward_layer_norm(
        after_attention
    )
    feed_forward_normalized = torch.where(
        positioned.timestep_mask.unsqueeze(-1),
        feed_forward_normalized,
        torch.zeros_like(feed_forward_normalized),
    )
    feed_forward_branch = block.feed_forward(
        feed_forward_normalized,
        positioned.timestep_mask,
    )
    expected = torch.where(
        positioned.timestep_mask.unsqueeze(-1),
        after_attention + feed_forward_branch,
        torch.zeros_like(after_attention),
    )

    observed = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
        trace_policy="none",
    ).values

    assert torch.equal(
        observed,
        expected,
    )


def test_block_fast_and_manual_paths_match_in_eval() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch()
    block = _block(
        config
    )
    block.eval()

    fast = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
        trace_policy="none",
    )
    manual = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )

    assert torch.allclose(
        fast.values,
        manual.values,
        rtol=1e-10,
        atol=1e-10,
    )


def test_block_gradients_reach_input_and_all_trainable_sublayers() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch()
    leaf_batch, leaf_values = _batch_with_leaf_values(
        positioned
    )
    block = _block(
        config
    )

    result = block(
        leaf_batch,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )
    result.values.square().sum().backward()

    assert leaf_values.grad is not None
    assert torch.equal(
        leaf_values.grad[
            ~leaf_batch.timestep_mask
        ],
        torch.zeros_like(
            leaf_values.grad[
                ~leaf_batch.timestep_mask
            ]
        ),
    )
    assert block.attention_layer_norm.weight.grad is not None
    assert block.attention_layer_norm.bias.grad is not None
    assert block.self_attention.query_projection.weight.grad is not None
    assert block.self_attention.key_projection.weight.grad is not None
    assert block.self_attention.value_projection.weight.grad is not None
    assert block.self_attention.output_projection.weight.grad is not None
    assert block.feed_forward_layer_norm.weight.grad is not None
    assert block.feed_forward_layer_norm.bias.grad is not None
    assert block.feed_forward.input_projection.weight.grad is not None
    assert block.feed_forward.output_projection.weight.grad is not None


def test_block_relative_position_bias_receives_gradient() -> None:
    config = _config(
        positional_encoding=(
            TransformerPositionalEncodingKind.LEARNED_RELATIVE
        ),
        max_sequence_length=T,
    )
    (
        _,
        _,
        _,
        position,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    block = _block(
        config
    )

    result = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
        trace_policy="full",
    )
    result.values.sum().backward()

    assert position.relative_bias.grad is not None


def test_block_training_residual_dropout_is_stochastic_and_padding_safe() -> None:
    config = _config(
        dropout=0.5,
        attention_dropout=0.0,
    )
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    block = _block(
        config,
        training=True,
    )

    torch.manual_seed(11)
    first = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
    )
    torch.manual_seed(29)
    second = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
    )

    assert not torch.equal(
        first.values[
            positioned.timestep_mask
        ],
        second.values[
            positioned.timestep_mask
        ],
    )
    assert torch.equal(
        first.values[
            ~positioned.timestep_mask
        ],
        torch.zeros_like(
            first.values[
                ~positioned.timestep_mask
            ]
        ),
    )


def test_block_evaluation_disables_all_dropout() -> None:
    config = _config(
        dropout=0.5,
        attention_dropout=0.5,
    )
    (
        _,
        _,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        config=config
    )
    block = _block(
        config,
        training=False,
    )

    torch.manual_seed(1)
    first = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
        trace_policy="summary",
    )
    torch.manual_seed(2)
    second = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
        trace_policy="summary",
    )

    assert torch.equal(
        first.values,
        second.values,
    )
    assert not block.residual_dropout_active
    assert not block.self_attention.attention_dropout_active
    assert not block.feed_forward.activation_dropout_active


# =============================================================================
# Transformer block failure boundaries and immutable result
# =============================================================================


def test_block_rejects_negative_layer_index() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()

    with pytest.raises(
        ValueError,
        match="layer_index",
    ):
        _block(
            config
        )(
            positioned,
            masks,
            layer_index=-1,
        )


def test_block_rejects_wrong_input_stage() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    wrong = _CanonicalTransformerBatch(
        values=positioned.values,
        timestep_mask=positioned.timestep_mask,
        lengths=positioned.lengths,
        nonempty_node_indices=positioned.nonempty_node_indices,
        canonical_to_source_positions=positioned.canonical_to_source_positions,
        source_node_count=positioned.source_node_count,
        original_padding_direction=positioned.original_padding_direction,
        value_stage="canonical_input_adapted",
    )

    with pytest.raises(
        ValueError,
        match="allowed canonical hidden stage",
    ):
        _block(
            config
        )(
            wrong,
            masks,
            layer_index=0,
        )


def test_block_rejects_masks_from_different_batch() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        _,
        _,
    ) = _positioned_batch()
    other_history = _history(
        lengths=(2, 4)
    )
    _, _, _, _, other_positioned, other_masks, _ = _positioned_batch(
        history=other_history,
        config=config,
    )

    assert other_positioned.nonempty_node_count != (
        positioned.nonempty_node_count
    )

    with pytest.raises(
        ValueError,
        match="nonempty-node count",
    ):
        _block(
            config
        )(
            positioned,
            other_masks,
            layer_index=0,
        )


@pytest.mark.parametrize(
    "normalization_name",
    (
        "attention_layer_norm",
        "feed_forward_layer_norm",
    ),
)
def test_block_rejects_nonfinite_layer_norm_parameters(
    normalization_name: str,
) -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    block = _block(
        config
    )
    layer_norm = getattr(
        block,
        normalization_name,
    )

    with torch.no_grad():
        layer_norm.weight[0] = float("nan")

    with pytest.raises(
        FloatingPointError
    ):
        block(
            positioned,
            masks,
            layer_index=0,
        )


def test_block_rejects_parameter_dtype_mismatch() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    block = build_transformer_block(
        config
    ).float()

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        block(
            positioned,
            masks,
            layer_index=0,
        )


def test_block_rejects_empty_canonical_batch() -> None:
    zero_history = _history(
        lengths=(0, 0)
    )
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch(
        history=zero_history
    )

    with pytest.raises(
        ValueError,
        match="all-zero-history short circuit",
    ):
        _block(
            config
        )(
            positioned,
            masks,
            layer_index=0,
        )


def test_block_result_is_frozen_and_replace_is_validated() -> None:
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        _,
    ) = _positioned_batch()
    result = _block(
        config
    )(
        positioned,
        masks,
        layer_index=0,
    )

    with pytest.raises(
        FrozenInstanceError
    ):
        result.layer_index = 3  # type: ignore[misc]

    replaced = result.replace(
        layer_index=1
    )
    assert replaced.layer_index == 1

    with pytest.raises(
        ValueError
    ):
        result.replace(
            execution_path=(
                TransformerAttentionExecutionPath.MANUAL_PROBABILITY
            )
        )


# =============================================================================
# Device preservation
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_attention_feed_forward_and_block_preserve_cuda_device() -> None:
    requested_device = torch.device(
        "cuda"
    )
    history = _history(
        device=requested_device,
        dtype=torch.float32,
    )
    device = history.device
    (
        _,
        config,
        _,
        _,
        positioned,
        masks,
        relative_bias,
    ) = _positioned_batch(
        history=history
    )

    attention = build_transformer_multihead_self_attention(
        config
    ).to(
        device=device,
        dtype=torch.float32,
    )
    feed_forward = build_transformer_feed_forward(
        config
    ).to(
        device=device,
        dtype=torch.float32,
    )
    block = build_transformer_block(
        config
    ).to(
        device=device,
        dtype=torch.float32,
    )

    attention_result = attention(
        positioned,
        masks,
        relative_position_bias=relative_bias,
    )
    feed_forward_result = feed_forward(
        positioned.values,
        positioned.timestep_mask,
    )
    block_result = block(
        positioned,
        masks,
        layer_index=0,
        relative_position_bias=relative_bias,
    )

    assert attention_result.device == device
    assert feed_forward_result.device == device
    assert block_result.device == device
