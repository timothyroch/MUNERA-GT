"""
Consolidated Phase 7 tests for the complete temporal Transformer encoder.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    transformer_encoder/
                        test_transformer_encoder.py

Primary module under test:
    memory/transformer_encoder/transformer_encoder.py

The suite validates:

- construction and bounded architecture support;
- complete source-to-source temporal encoding;
- causal and bidirectional execution;
- every implemented positional policy;
- SDPA versus manual trace-path equivalence;
- source-aligned summary and full traces;
- exact-zero padding and zero-history semantics;
- all-zero short-circuit behavior;
- mandatory final normalization;
- provenance and explicit parameter snapshots;
- gradient, dropout, dtype, device, and train/eval boundaries;
- no cross-node attention and causal no-future leakage;
- aliases, helpers, signatures, immutable result contracts, and exports.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import inspect
import math
from typing import Callable

import pytest
import torch
from torch import nn

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.transformer_encoder as transformer_encoder_module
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
    MemoryParameterSnapshotProvenance,
    MemorySourceProvenance,
    TemporalFeatureAxis,
    TemporalNodeAxis,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_coordinates import (
    RelativeTemporalCoordinates,
    TemporalPaddingDirection,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.sequence_encoding import (
    TemporalSequenceEncoderKind,
    TemporalSequenceEncoding,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.input_adapter import (
    TransformerInputAdapter,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.positional_encoding import (
    LearnedAbsoluteSequenceIndexEncoding,
    LearnedRelativeSequenceDisplacementBias,
    NoTransformerPositionEncoding,
    SinusoidalAbsoluteSequenceIndexEncoding,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.schemas import (
    TransformerAttentionDirection,
    TransformerAttentionExecutionPath,
    TransformerAttentionProbabilitySemantics,
    TransformerCanonicalPaddingPolicy,
    TransformerEncoderRun,
    TransformerTracePolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.transformer_block import (
    TransformerBlock,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.transformer_encoder import (
    TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_EPS,
    TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_POLICY,
    TRANSFORMER_SEQUENCE_ENCODER_IMPLEMENTATION_VERSION,
    TRANSFORMER_SEQUENCE_ENCODER_OUTPUT_NAME,
    TRANSFORMER_SEQUENCE_ENCODER_PADDING_POLICY,
    TRANSFORMER_SEQUENCE_ENCODER_PARAMETER_SNAPSHOT_POLICY,
    TRANSFORMER_SEQUENCE_ENCODER_PIPELINE,
    TRANSFORMER_SEQUENCE_ENCODER_RUN_NAME,
    TRANSFORMER_SEQUENCE_ENCODER_SCIENTIFIC_INTERPRETATION,
    TRANSFORMER_SEQUENCE_ENCODER_TRACE_POLICY,
    TRANSFORMER_SEQUENCE_ENCODER_ZERO_HISTORY_POLICY,
    TemporalTransformerEncoder,
    TransformerEncoder,
    TransformerSequenceEncoder,
    build_temporal_transformer_encoder,
    build_transformer_execution_metadata,
    build_transformer_sequence_encoder,
    encode_history_with_transformer,
    encode_transformer_history,
)


N = 4
T = 5
D = 3
MODEL_DIM = 8
HEADS = 2
LAYERS = 2
FF_DIM = 24
BASE_LENGTHS = (3, 0, 5, 2)


@pytest.fixture(scope="module", autouse=True)
def _bound_torch_cpu_threads():
    """Keep tiny Transformer tests fast without leaking the setting."""

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


# =============================================================================
# Shared factories
# =============================================================================


def _mask_from_lengths(
    lengths: torch.Tensor,
    *,
    padding_direction: TemporalPaddingDirection,
    sequence_length: int,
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

    if bool(
        torch.any(
            lengths != sequence_length
        ).item()
    ):
        raise ValueError(
            "NONE padding requires every history to occupy all storage slots."
        )

    return torch.ones(
        int(lengths.numel()),
        sequence_length,
        dtype=torch.bool,
        device=lengths.device,
    )


def _history(
    *,
    lengths: tuple[int, ...] = BASE_LENGTHS,
    padding_direction: TemporalPaddingDirection = TemporalPaddingDirection.RIGHT,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
    sequence_length: int = T,
    feature_dim: int = D,
    source_suffix: str = "base",
    perturbation: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> HistoricalSequenceInputs:
    length_tensor = torch.tensor(
        lengths,
        dtype=torch.long,
        device=device,
    )
    node_count = int(
        length_tensor.numel()
    )

    mask = _mask_from_lengths(
        length_tensor,
        padding_direction=padding_direction,
        sequence_length=sequence_length,
    )

    values = torch.zeros(
        node_count,
        sequence_length,
        feature_dim,
        dtype=dtype,
        device=device,
    )
    coordinates = torch.zeros(
        node_count,
        sequence_length,
        dtype=dtype,
        device=device,
    )

    for node_index in range(
        node_count
    ):
        valid_slots = torch.nonzero(
            mask[node_index],
            as_tuple=False,
        ).flatten()
        logical_length = int(
            valid_slots.numel()
        )

        for logical_index, source_slot in enumerate(
            valid_slots.tolist()
        ):
            base = (
                1000.0 * node_index
                + 100.0 * logical_index
            )
            values[
                node_index,
                source_slot,
            ] = torch.arange(
                base + 1.0,
                base + 1.0 + feature_dim,
                dtype=dtype,
                device=device,
            )
            coordinates[
                node_index,
                source_slot,
            ] = float(
                logical_index - logical_length
            )

    if perturbation is not None:
        perturbation(
            values,
            mask,
        )

    if requires_grad:
        values.requires_grad_()

    return HistoricalSequenceInputs(
        history=values,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=tuple(
                f"node-{index}"
                for index in range(
                    node_count
                )
            ),
            node_batch_index=torch.zeros(
                node_count,
                dtype=torch.long,
                device=device,
            ),
            graph_count=1,
            graph_ids=("graph-0",),
            source_fingerprint=(
                f"transformer-encoder-node-axis-{source_suffix}"
            ),
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=tuple(
                f"feature-{index}"
                for index in range(
                    feature_dim
                )
            ),
            source_fingerprint=(
                f"transformer-encoder-feature-axis-{source_suffix}"
            ),
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="transformer-encoder-test-panel",
            source_kind="historical-node-sequence",
            source_fingerprint=(
                f"transformer-encoder-source-{source_suffix}"
            ),
            preprocessing_fingerprint=(
                f"transformer-encoder-preprocessing-{source_suffix}"
            ),
        ),
        padding_direction=padding_direction,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            if any(
                length == 0
                for length in lengths
            )
            else HistoryZeroLengthPolicy.ERROR
        ),
    )


def _config(
    *,
    input_dim: int = D,
    model_dim: int = MODEL_DIM,
    num_layers: int = LAYERS,
    num_heads: int = HEADS,
    feed_forward_dim: int = FF_DIM,
    dropout: float = 0.0,
    attention_dropout: float = 0.0,
    activation: MemoryActivation = MemoryActivation.GELU,
    positional_encoding: TransformerPositionalEncodingKind = (
        TransformerPositionalEncodingKind.SINUSOIDAL
    ),
    causal_attention: bool = True,
    norm_first: bool = True,
    use_bias: bool = True,
    max_sequence_length: int | None = None,
) -> TransformerSequenceEncoderConfig:
    return TransformerSequenceEncoderConfig(
        input_dim=input_dim,
        model_dim=model_dim,
        num_layers=num_layers,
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


def _encoder(
    config: TransformerSequenceEncoderConfig | None = None,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    training: bool = False,
) -> TransformerSequenceEncoder:
    if config is None:
        config = _config()

    encoder = build_transformer_sequence_encoder(
        config
    ).to(
        device=device,
        dtype=dtype,
    )
    encoder.train(
        training
    )
    return encoder


def _valid_logical_values(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    return tuple(
        values[
            node_index,
            mask[node_index],
        ]
        for node_index in range(
            int(
                values.shape[0]
            )
        )
    )


def _lineage_metadata(
    run: TransformerEncoderRun,
):
    return (
        run
        .public_output
        .computation_provenance
        .lineage
        .lineage_metadata
    )


def _parameter_gradients(
    encoder: TransformerSequenceEncoder,
) -> dict[str, torch.Tensor | None]:
    return {
        name: parameter.grad
        for name, parameter in encoder.named_parameters()
    }


# =============================================================================
# Identity, aliases, exports, and signatures
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        TRANSFORMER_SEQUENCE_ENCODER_IMPLEMENTATION_VERSION,
        TRANSFORMER_SEQUENCE_ENCODER_OUTPUT_NAME,
        TRANSFORMER_SEQUENCE_ENCODER_RUN_NAME,
        TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_POLICY,
        TRANSFORMER_SEQUENCE_ENCODER_PADDING_POLICY,
        TRANSFORMER_SEQUENCE_ENCODER_ZERO_HISTORY_POLICY,
        TRANSFORMER_SEQUENCE_ENCODER_PARAMETER_SNAPSHOT_POLICY,
        TRANSFORMER_SEQUENCE_ENCODER_TRACE_POLICY,
        TRANSFORMER_SEQUENCE_ENCODER_SCIENTIFIC_INTERPRETATION,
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


def test_pipeline_stage_order_is_exact() -> None:
    assert TRANSFORMER_SEQUENCE_ENCODER_PIPELINE == (
        "source_validation",
        "canonicalization",
        "input_adapter",
        "positional_policy",
        "explicit_attention_masks",
        "transformer_blocks",
        "final_layer_norm",
        "source_layout_restoration",
        "provenance_and_trace_packaging",
    )


def test_final_normalization_epsilon_matches_block_policy() -> None:
    assert (
        TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_EPS
        == 1e-5
    )


def test_encoder_aliases_are_exact() -> None:
    assert TemporalTransformerEncoder is TransformerSequenceEncoder
    assert TransformerEncoder is TransformerSequenceEncoder
    assert build_temporal_transformer_encoder is (
        build_transformer_sequence_encoder
    )
    assert encode_transformer_history is encode_history_with_transformer


def test_private_helpers_are_not_exported() -> None:
    for name in (
        "_validate_source_and_module",
        "_build_all_zero_layer_traces",
        "_execution_path",
        "_zero_padding",
    ):
        assert name not in transformer_encoder_module.__all__


def test_forward_signature_is_keyword_bounded() -> None:
    signature = inspect.signature(
        TransformerSequenceEncoder.forward
    )
    assert tuple(
        signature.parameters
    ) == (
        "self",
        "source_history",
        "trace_policy",
        "parameter_snapshot",
    )
    assert signature.parameters[
        "trace_policy"
    ].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters[
        "parameter_snapshot"
    ].kind is inspect.Parameter.KEYWORD_ONLY


def test_encode_signature_matches_forward_boundary() -> None:
    signature = inspect.signature(
        TransformerSequenceEncoder.encode
    )
    assert tuple(
        signature.parameters
    ) == (
        "self",
        "source_history",
        "trace_policy",
        "parameter_snapshot",
    )


def test_functional_encoder_signature_is_keyword_bounded() -> None:
    signature = inspect.signature(
        encode_history_with_transformer
    )
    assert tuple(
        signature.parameters
    ) == (
        "source_history",
        "encoder",
        "trace_policy",
        "parameter_snapshot",
    )
    assert signature.parameters[
        "trace_policy"
    ].kind is inspect.Parameter.KEYWORD_ONLY


# =============================================================================
# Construction and bounded architecture
# =============================================================================


def test_encoder_constructs_complete_module_tree() -> None:
    config = _config()
    encoder = TransformerSequenceEncoder(
        config
    )

    assert encoder.config is config
    assert isinstance(
        encoder.input_adapter,
        TransformerInputAdapter,
    )
    assert isinstance(
        encoder.blocks,
        nn.ModuleList,
    )
    assert len(
        encoder.blocks
    ) == config.num_layers
    assert all(
        isinstance(
            block,
            TransformerBlock,
        )
        for block in encoder.blocks
    )
    assert isinstance(
        encoder.final_layer_norm,
        nn.LayerNorm,
    )


def test_encoder_properties_match_configuration() -> None:
    config = _config(
        input_dim=3,
        model_dim=12,
        num_layers=3,
        num_heads=3,
        feed_forward_dim=36,
    )
    encoder = TransformerSequenceEncoder(
        config
    )

    assert encoder.input_dim == 3
    assert encoder.output_dim == 12
    assert encoder.model_dim == 12
    assert encoder.num_layers == 3
    assert encoder.num_heads == 3


def test_final_layer_norm_is_mandatory_affine_and_exact() -> None:
    encoder = TransformerSequenceEncoder(
        _config()
    )
    norm = encoder.final_layer_norm

    assert norm.normalized_shape == (
        MODEL_DIM,
    )
    assert norm.eps == (
        TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_EPS
    )
    assert norm.elementwise_affine
    assert norm.weight is not None
    assert norm.bias is not None


@pytest.mark.parametrize(
    ("policy", "expected_type", "max_length"),
    (
        (
            TransformerPositionalEncodingKind.NONE,
            NoTransformerPositionEncoding,
            None,
        ),
        (
            TransformerPositionalEncodingKind.SINUSOIDAL,
            SinusoidalAbsoluteSequenceIndexEncoding,
            None,
        ),
        (
            TransformerPositionalEncodingKind.LEARNED,
            LearnedAbsoluteSequenceIndexEncoding,
            T,
        ),
        (
            TransformerPositionalEncodingKind.LEARNED_RELATIVE,
            LearnedRelativeSequenceDisplacementBias,
            T,
        ),
    ),
)
def test_encoder_builds_every_supported_position_policy(
    policy: TransformerPositionalEncodingKind,
    expected_type: type[nn.Module],
    max_length: int | None,
) -> None:
    encoder = TransformerSequenceEncoder(
        _config(
            positional_encoding=policy,
            max_sequence_length=max_length,
        )
    )
    assert isinstance(
        encoder.position_encoding,
        expected_type,
    )


def test_encoder_rejects_post_norm_configuration() -> None:
    with pytest.raises(
        NotImplementedError,
        match="norm_first=True",
    ):
        TransformerSequenceEncoder(
            _config(
                norm_first=False
            )
        )


@pytest.mark.parametrize(
    "activation",
    (
        MemoryActivation.RELU,
        MemoryActivation.SILU,
        MemoryActivation.TANH,
    ),
)
def test_encoder_rejects_non_gelu_activation(
    activation: MemoryActivation,
) -> None:
    with pytest.raises(
        NotImplementedError,
        match="gelu",
    ):
        TransformerSequenceEncoder(
            _config(
                activation=activation
            )
        )


def test_encoder_rejects_relative_time_mlp_policy() -> None:
    with pytest.raises(
        NotImplementedError,
        match="relative_time_mlp",
    ):
        TransformerSequenceEncoder(
            _config(
                positional_encoding=(
                    TransformerPositionalEncodingKind.RELATIVE_TIME_MLP
                )
            )
        )


def test_builder_rejects_non_config_object() -> None:
    with pytest.raises(
        TypeError
    ):
        build_transformer_sequence_encoder(
            object()  # type: ignore[arg-type]
        )


def test_parameter_dtype_and_device_properties_follow_module() -> None:
    encoder = _encoder(
        dtype=torch.float64
    )
    assert encoder.parameter_dtype == torch.float64
    assert encoder.parameter_device == torch.device(
        "cpu"
    )


def test_extra_repr_exposes_architecture_without_parameters() -> None:
    representation = _encoder().extra_repr()
    assert "input_dim=3" in representation
    assert "model_dim=8" in representation
    assert "num_layers=2" in representation
    assert "num_heads=2" in representation
    assert "sinusoidal" in representation


# =============================================================================
# Execution metadata helper
# =============================================================================


@pytest.mark.parametrize(
    "padding_direction",
    (
        TemporalPaddingDirection.RIGHT,
        TemporalPaddingDirection.LEFT,
    ),
)
def test_execution_metadata_partitions_source_nodes_exactly(
    padding_direction: TemporalPaddingDirection,
) -> None:
    source = _history(
        padding_direction=padding_direction
    )
    metadata = build_transformer_execution_metadata(
        source_history=source,
        config=_config(),
        trace_policy="summary",
        training=False,
    )

    assert torch.equal(
        metadata.history_lengths,
        torch.tensor(
            BASE_LENGTHS,
            dtype=torch.long,
        ),
    )
    assert torch.equal(
        metadata.nonempty_node_indices,
        torch.tensor(
            [0, 2, 3],
            dtype=torch.long,
        ),
    )
    assert torch.equal(
        metadata.zero_history_node_indices,
        torch.tensor(
            [1],
            dtype=torch.long,
        ),
    )
    assert metadata.original_padding_direction == padding_direction
    assert metadata.canonical_padding_policy == (
        TransformerCanonicalPaddingPolicy.RIGHT_PADDED_VALID_PREFIX
    )


@pytest.mark.parametrize(
    ("trace_policy", "expected_path", "computed"),
    (
        (
            TransformerTracePolicy.NONE,
            TransformerAttentionExecutionPath.SDPA_FAST,
            False,
        ),
        (
            TransformerTracePolicy.SUMMARY,
            TransformerAttentionExecutionPath.MANUAL_PROBABILITY,
            True,
        ),
        (
            TransformerTracePolicy.FULL,
            TransformerAttentionExecutionPath.MANUAL_PROBABILITY,
            True,
        ),
    ),
)
def test_execution_metadata_resolves_nonempty_execution_path(
    trace_policy: TransformerTracePolicy,
    expected_path: TransformerAttentionExecutionPath,
    computed: bool,
) -> None:
    metadata = build_transformer_execution_metadata(
        source_history=_history(),
        config=_config(),
        trace_policy=trace_policy,
        training=False,
    )

    assert metadata.attention_execution_path == expected_path
    assert metadata.attention_kernel_executed
    assert not metadata.all_zero_history_short_circuit
    assert metadata.trace_contains_computed_probabilities is computed


@pytest.mark.parametrize(
    "trace_policy",
    tuple(
        TransformerTracePolicy
    ),
)
def test_execution_metadata_all_zero_always_short_circuits(
    trace_policy: TransformerTracePolicy,
) -> None:
    metadata = build_transformer_execution_metadata(
        source_history=_history(
            lengths=(0, 0, 0)
        ),
        config=_config(),
        trace_policy=trace_policy,
        training=True,
    )

    assert metadata.attention_execution_path == (
        TransformerAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert metadata.all_zero_history_short_circuit
    assert not metadata.attention_kernel_executed
    assert not metadata.trace_contains_computed_probabilities
    assert metadata.nonempty_node_count == 0
    assert metadata.zero_history_count == 3
    assert metadata.max_valid_length == 0


@pytest.mark.parametrize(
    ("causal", "direction"),
    (
        (
            True,
            TransformerAttentionDirection.CAUSAL,
        ),
        (
            False,
            TransformerAttentionDirection.BIDIRECTIONAL,
        ),
    ),
)
def test_execution_metadata_records_attention_direction(
    causal: bool,
    direction: TransformerAttentionDirection,
) -> None:
    metadata = build_transformer_execution_metadata(
        source_history=_history(),
        config=_config(
            causal_attention=causal
        ),
        trace_policy="none",
        training=False,
    )
    assert metadata.attention_direction == direction


@pytest.mark.parametrize(
    ("training", "dropout", "attention_dropout", "expected"),
    (
        (False, 0.5, 0.5, False),
        (True, 0.0, 0.0, False),
        (True, 0.5, 0.0, True),
        (True, 0.0, 0.5, True),
        (True, 0.5, 0.5, True),
    ),
)
def test_execution_metadata_dropout_flags(
    training: bool,
    dropout: float,
    attention_dropout: float,
    expected: bool,
) -> None:
    metadata = build_transformer_execution_metadata(
        source_history=_history(),
        config=_config(
            dropout=dropout,
            attention_dropout=attention_dropout,
        ),
        trace_policy="none",
        training=training,
    )

    assert metadata.attention_dropout_active == (
        training
        and attention_dropout > 0.0
    )
    assert metadata.feed_forward_dropout_active == (
        training
        and dropout > 0.0
    )
    assert metadata.residual_dropout_active == (
        training
        and dropout > 0.0
    )
    assert (
        metadata.attention_dropout_active
        or metadata.feed_forward_dropout_active
        or metadata.residual_dropout_active
    ) is expected


def test_execution_metadata_expected_attention_row_count() -> None:
    source = _history()
    metadata = build_transformer_execution_metadata(
        source_history=source,
        config=_config(),
        trace_policy="full",
        training=False,
    )
    assert metadata.total_valid_timestep_count == sum(
        BASE_LENGTHS
    )
    assert metadata.expected_attention_row_count == (
        HEADS
        * sum(
            BASE_LENGTHS
        )
    )


def test_execution_metadata_none_trace_has_zero_expected_rows() -> None:
    metadata = build_transformer_execution_metadata(
        source_history=_history(),
        config=_config(),
        trace_policy="none",
        training=False,
    )
    assert metadata.expected_attention_row_count == 0


def test_execution_metadata_rejects_invalid_inputs() -> None:
    with pytest.raises(
        TypeError
    ):
        build_transformer_execution_metadata(
            source_history=object(),  # type: ignore[arg-type]
            config=_config(),
            trace_policy="none",
            training=False,
        )

    with pytest.raises(
        TypeError
    ):
        build_transformer_execution_metadata(
            source_history=_history(),
            config=object(),  # type: ignore[arg-type]
            trace_policy="none",
            training=False,
        )

    with pytest.raises(
        TypeError
    ):
        build_transformer_execution_metadata(
            source_history=_history(),
            config=_config(),
            trace_policy="none",
            training=1,  # type: ignore[arg-type]
        )

    with pytest.raises(
        ValueError
    ):
        build_transformer_execution_metadata(
            source_history=_history(),
            config=_config(),
            trace_policy="invalid",
            training=False,
        )


# =============================================================================
# Public output, source alignment, and trace policies
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_forward_preserves_public_shape_dtype_device_and_source(
    dtype: torch.dtype,
) -> None:
    source = _history(
        dtype=dtype
    )
    encoder = _encoder(
        dtype=dtype
    )

    run = encoder(
        source
    )

    assert isinstance(
        run,
        TransformerEncoderRun,
    )
    assert isinstance(
        run.public_output,
        TemporalSequenceEncoding,
    )
    assert run.encoder_kind == TemporalSequenceEncoderKind.TRANSFORMER
    assert run.public_output.source_history is source
    assert run.public_output.encoded_sequence.shape == (
        N,
        T,
        MODEL_DIM,
    )
    assert run.dtype == dtype
    assert run.device == source.device
    assert run.hidden_dim == MODEL_DIM
    assert run.output_dim == MODEL_DIM


def test_forward_preserves_exact_source_contract_properties() -> None:
    source = _history()
    run = _encoder()(
        source
    )
    output = run.public_output

    assert output.node_axis is source.node_axis
    assert output.feature_axis is source.feature_axis
    assert output.temporal_coordinates is source.temporal_coordinates
    assert output.source_provenance is source.source_provenance
    assert output.node_ids == source.node_ids
    assert torch.equal(
        output.node_batch_index,
        source.node_batch_index,
    )
    assert output.graph_ids == source.graph_ids


@pytest.mark.parametrize(
    "padding_direction",
    (
        TemporalPaddingDirection.RIGHT,
        TemporalPaddingDirection.LEFT,
    ),
)
def test_output_is_exact_zero_on_source_padding_and_zero_history(
    padding_direction: TemporalPaddingDirection,
) -> None:
    source = _history(
        padding_direction=padding_direction
    )
    run = _encoder()(
        source,
        trace_policy="full",
    )
    encoded = run.public_output.encoded_sequence

    assert torch.equal(
        encoded[
            ~source.timestep_mask
        ],
        torch.zeros_like(
            encoded[
                ~source.timestep_mask
            ]
        ),
    )
    assert torch.equal(
        encoded[1],
        torch.zeros_like(
            encoded[1]
        ),
    )


@pytest.mark.parametrize(
    ("trace_policy", "path", "trace_count"),
    (
        (
            TransformerTracePolicy.NONE,
            TransformerAttentionExecutionPath.SDPA_FAST,
            0,
        ),
        (
            TransformerTracePolicy.SUMMARY,
            TransformerAttentionExecutionPath.MANUAL_PROBABILITY,
            LAYERS,
        ),
        (
            TransformerTracePolicy.FULL,
            TransformerAttentionExecutionPath.MANUAL_PROBABILITY,
            LAYERS,
        ),
    ),
)
def test_trace_policy_controls_path_and_trace_count(
    trace_policy: TransformerTracePolicy,
    path: TransformerAttentionExecutionPath,
    trace_count: int,
) -> None:
    run = _encoder()(
        _history(),
        trace_policy=trace_policy,
    )

    assert run.trace_policy == trace_policy
    assert run.execution_metadata.attention_execution_path == path
    assert len(
        run.layer_traces
    ) == trace_count
    assert run.has_attention_traces is (
        trace_count > 0
    )


def test_summary_traces_retain_only_scalar_diagnostics() -> None:
    source = _history()
    run = _encoder()(
        source,
        trace_policy="summary",
    )

    assert tuple(
        trace.layer_index
        for trace in run.layer_traces
    ) == tuple(
        range(
            LAYERS
        )
    )

    for layer_trace in run.layer_traces:
        attention = layer_trace.attention
        assert attention.trace_policy == TransformerTracePolicy.SUMMARY
        assert attention.probabilities is None
        assert attention.contains_computed_probabilities
        assert attention.probability_semantics == (
            TransformerAttentionProbabilitySemantics.PRE_DROPOUT_NORMALIZED
        )
        assert attention.summary.valid_query_count == (
            HEADS
            * sum(
                BASE_LENGTHS
            )
        )


@pytest.mark.parametrize(
    "padding_direction",
    (
        TemporalPaddingDirection.RIGHT,
        TemporalPaddingDirection.LEFT,
    ),
)
def test_full_traces_are_detached_per_head_and_source_aligned(
    padding_direction: TemporalPaddingDirection,
) -> None:
    source = _history(
        padding_direction=padding_direction
    )
    run = _encoder()(
        source,
        trace_policy="full",
    )

    for layer_trace in run.layer_traces:
        attention = layer_trace.attention
        probabilities = attention.probabilities

        assert probabilities is not None
        assert probabilities.shape == (
            source.node_count,
            HEADS,
            source.sequence_length,
            source.sequence_length,
        )
        assert probabilities.dtype == source.dtype
        assert probabilities.device == source.device
        assert not probabilities.requires_grad
        assert attention.source_aligned
        assert attention.detached
        assert not attention.head_averaged

        query_padding = (
            ~source.timestep_mask
        ).unsqueeze(
            1
        ).unsqueeze(
            -1
        ).expand_as(
            probabilities
        )
        key_padding = (
            ~source.timestep_mask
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


def test_full_trace_valid_query_rows_sum_to_one() -> None:
    source = _history(
        padding_direction=TemporalPaddingDirection.LEFT
    )
    run = _encoder()(
        source,
        trace_policy="full",
    )

    for layer_trace in run.layer_traces:
        probabilities = layer_trace.attention.probabilities
        assert probabilities is not None

        for node_index in range(
            source.node_count
        ):
            valid_slots = torch.nonzero(
                source.timestep_mask[
                    node_index
                ],
                as_tuple=False,
            ).flatten()

            for source_query in valid_slots.tolist():
                row_sums = probabilities[
                    node_index,
                    :,
                    source_query,
                    :,
                ].sum(
                    dim=-1
                )
                assert torch.allclose(
                    row_sums,
                    torch.ones_like(
                        row_sums
                    ),
                    rtol=0.0,
                    atol=1e-5,
                )


def test_causal_full_trace_has_no_future_mass() -> None:
    source = _history(
        padding_direction=TemporalPaddingDirection.LEFT
    )
    run = _encoder(
        _config(
            causal_attention=True
        )
    )(
        source,
        trace_policy="full",
    )

    for layer_trace in run.layer_traces:
        probabilities = layer_trace.attention.probabilities
        assert probabilities is not None
        assert layer_trace.attention.summary.maximum_future_mass == 0.0

        for node_index in range(
            source.node_count
        ):
            valid_slots = torch.nonzero(
                source.timestep_mask[
                    node_index
                ],
                as_tuple=False,
            ).flatten()

            for logical_query, source_query in enumerate(
                valid_slots.tolist()
            ):
                future_slots = valid_slots[
                    logical_query + 1 :
                ]
                if future_slots.numel() > 0:
                    observed = probabilities[
                        node_index,
                        :,
                        source_query,
                        future_slots,
                    ]
                    assert torch.equal(
                        observed,
                        torch.zeros_like(
                            observed
                        ),
                    )


def test_bidirectional_summary_uses_no_future_mass_metric() -> None:
    run = _encoder(
        _config(
            causal_attention=False
        )
    )(
        _history(),
        trace_policy="summary",
    )

    assert run.execution_metadata.attention_direction == (
        TransformerAttentionDirection.BIDIRECTIONAL
    )
    for trace in run.layer_traces:
        assert trace.attention.summary.maximum_future_mass is None


@pytest.mark.parametrize(
    "position_policy",
    (
        TransformerPositionalEncodingKind.NONE,
        TransformerPositionalEncodingKind.SINUSOIDAL,
        TransformerPositionalEncodingKind.LEARNED,
        TransformerPositionalEncodingKind.LEARNED_RELATIVE,
    ),
)
def test_fast_and_manual_paths_match_in_eval_without_dropout(
    position_policy: TransformerPositionalEncodingKind,
) -> None:
    max_length = (
        T
        if position_policy
        in {
            TransformerPositionalEncodingKind.LEARNED,
            TransformerPositionalEncodingKind.LEARNED_RELATIVE,
        }
        else None
    )
    config = _config(
        positional_encoding=position_policy,
        max_sequence_length=max_length,
    )
    source = _history()
    encoder = _encoder(
        config
    )
    encoder.eval()

    fast = encoder(
        source,
        trace_policy="none",
    )
    summary = encoder(
        source,
        trace_policy="summary",
    )
    full = encoder(
        source,
        trace_policy="full",
    )

    assert torch.allclose(
        fast.public_output.encoded_sequence,
        summary.public_output.encoded_sequence,
        rtol=1e-10,
        atol=1e-10,
    )
    assert torch.equal(
        summary.public_output.encoded_sequence,
        full.public_output.encoded_sequence,
    )


def test_encode_method_matches_forward() -> None:
    source = _history()
    encoder = _encoder()

    direct = encoder(
        source,
        trace_policy="full",
    )
    named = encoder.encode(
        source,
        trace_policy="full",
    )

    assert torch.equal(
        direct.public_output.encoded_sequence,
        named.public_output.encoded_sequence,
    )
    assert direct.execution_metadata.fingerprint() == (
        named.execution_metadata.fingerprint()
    )


def test_functional_helper_matches_module_call() -> None:
    source = _history()
    encoder = _encoder()

    direct = encoder(
        source,
        trace_policy="summary",
    )
    functional_run = encode_history_with_transformer(
        source,
        encoder,
        trace_policy="summary",
    )

    assert torch.equal(
        direct.public_output.encoded_sequence,
        functional_run.public_output.encoded_sequence,
    )
    assert direct.lineage_fingerprint() == (
        functional_run.lineage_fingerprint()
    )


def test_functional_helper_rejects_wrong_encoder_type() -> None:
    with pytest.raises(
        TypeError
    ):
        encode_history_with_transformer(
            _history(),
            object(),  # type: ignore[arg-type]
        )


# =============================================================================
# Logical equivalence, independence, and leakage boundaries
# =============================================================================


def test_left_and_right_padding_encode_same_logical_sequences() -> None:
    torch.manual_seed(
        101
    )
    encoder = _encoder()
    encoder.eval()

    right = _history(
        padding_direction=TemporalPaddingDirection.RIGHT,
        source_suffix="right",
    )
    left = _history(
        padding_direction=TemporalPaddingDirection.LEFT,
        source_suffix="left",
    )

    right_run = encoder(
        right
    )
    left_run = encoder(
        left
    )

    right_valid = _valid_logical_values(
        right_run.public_output.encoded_sequence,
        right.timestep_mask,
    )
    left_valid = _valid_logical_values(
        left_run.public_output.encoded_sequence,
        left.timestep_mask,
    )

    assert len(
        right_valid
    ) == len(
        left_valid
    )

    for right_values, left_values in zip(
        right_valid,
        left_valid,
        strict=True,
    ):
        assert torch.allclose(
            right_values,
            left_values,
            rtol=0.0,
            atol=0.0,
        )


def test_encoder_does_not_mix_nodes() -> None:
    source = _history(
        lengths=(T, T, T),
        padding_direction=TemporalPaddingDirection.NONE,
        source_suffix="original",
    )

    def perturb_first_node(
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        del mask
        values[0] += 10000.0

    changed = _history(
        lengths=(T, T, T),
        padding_direction=TemporalPaddingDirection.NONE,
        source_suffix="changed",
        perturbation=perturb_first_node,
    )

    encoder = _encoder()
    encoder.eval()

    original_run = encoder(
        source
    )
    changed_run = encoder(
        changed
    )

    assert torch.equal(
        original_run.public_output.encoded_sequence[
            1:
        ],
        changed_run.public_output.encoded_sequence[
            1:
        ],
    )


def test_causal_encoder_prevents_future_input_leakage() -> None:
    source = _history(
        lengths=(T,),
        padding_direction=TemporalPaddingDirection.NONE,
        source_suffix="causal-original",
    )

    def perturb_last_timestep(
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        del mask
        values[0, -1] += 100000.0

    changed = _history(
        lengths=(T,),
        padding_direction=TemporalPaddingDirection.NONE,
        source_suffix="causal-changed",
        perturbation=perturb_last_timestep,
    )

    encoder = _encoder(
        _config(
            causal_attention=True
        )
    )
    encoder.eval()

    original = encoder(
        source
    ).public_output.encoded_sequence
    modified = encoder(
        changed
    ).public_output.encoded_sequence

    assert torch.equal(
        original[
            0,
            :-1,
        ],
        modified[
            0,
            :-1,
        ],
    )
    assert not torch.equal(
        original[
            0,
            -1,
        ],
        modified[
            0,
            -1,
        ],
    )


def test_bidirectional_encoder_can_use_future_input() -> None:
    source = _history(
        lengths=(T,),
        padding_direction=TemporalPaddingDirection.NONE,
        source_suffix="bidirectional-original",
    )

    def perturb_last_timestep(
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        del mask
        values[0, -1] += 100000.0

    changed = _history(
        lengths=(T,),
        padding_direction=TemporalPaddingDirection.NONE,
        source_suffix="bidirectional-changed",
        perturbation=perturb_last_timestep,
    )

    encoder = _encoder(
        _config(
            causal_attention=False
        )
    )
    encoder.eval()

    original = encoder(
        source
    ).public_output.encoded_sequence
    modified = encoder(
        changed
    ).public_output.encoded_sequence

    assert not torch.allclose(
        original[
            0,
            0,
        ],
        modified[
            0,
            0,
        ],
        rtol=0.0,
        atol=0.0,
    )


# =============================================================================
# Final normalization and gradient behavior
# =============================================================================


def test_final_layer_norm_executes_exactly_once_for_nonempty_run() -> None:
    source = _history()
    encoder = _encoder()

    calls: list[int] = []
    handle = encoder.final_layer_norm.register_forward_hook(
        lambda module, inputs, output: calls.append(
            1
        )
    )
    try:
        encoder(
            source
        )
    finally:
        handle.remove()

    assert calls == [
        1
    ]


def test_final_output_is_layer_normalized_at_valid_timesteps() -> None:
    source = _history(
        lengths=(T, T),
        padding_direction=TemporalPaddingDirection.NONE,
    )
    encoder = _encoder()
    encoder.eval()

    encoded = encoder(
        source
    ).public_output.encoded_sequence

    means = encoded.mean(
        dim=-1
    )
    variances = encoded.var(
        dim=-1,
        unbiased=False,
    )

    assert torch.allclose(
        means,
        torch.zeros_like(
            means
        ),
        rtol=0.0,
        atol=1e-10,
    )
    assert torch.allclose(
        variances,
        torch.ones_like(
            variances
        ),
        rtol=0.0,
        atol=2e-4,
    )


def test_gradients_reach_source_and_every_parameter_group() -> None:
    source = _history(
        requires_grad=True
    )
    encoder = _encoder()

    run = encoder(
        source,
        trace_policy="full",
    )
    run.public_output.encoded_sequence.square().sum().backward()

    assert source.history.grad is not None
    assert torch.equal(
        source.history.grad[
            ~source.timestep_mask
        ],
        torch.zeros_like(
            source.history.grad[
                ~source.timestep_mask
            ]
        ),
    )

    gradients = _parameter_gradients(
        encoder
    )
    assert gradients
    assert all(
        gradient is not None
        for gradient in gradients.values()
    )


@pytest.mark.parametrize(
    "position_policy",
    (
        TransformerPositionalEncodingKind.LEARNED,
        TransformerPositionalEncodingKind.LEARNED_RELATIVE,
    ),
)
def test_learned_position_parameters_receive_gradients(
    position_policy: TransformerPositionalEncodingKind,
) -> None:
    config = _config(
        positional_encoding=position_policy,
        max_sequence_length=T,
    )
    encoder = _encoder(
        config
    )

    run = encoder(
        _history()
    )
    run.public_output.encoded_sequence.sum().backward()

    if position_policy == TransformerPositionalEncodingKind.LEARNED:
        gradient = encoder.position_encoding.embedding.weight.grad
    else:
        gradient = encoder.position_encoding.relative_bias.grad

    assert gradient is not None
    assert torch.isfinite(
        gradient
    ).all()


def test_full_traces_are_detached_without_breaking_output_gradients() -> None:
    source = _history(
        requires_grad=True
    )
    encoder = _encoder()

    run = encoder(
        source,
        trace_policy="full",
    )

    for trace in run.layer_traces:
        assert trace.attention.probabilities is not None
        assert not trace.attention.probabilities.requires_grad

    run.public_output.encoded_sequence.sum().backward()
    assert source.history.grad is not None


# =============================================================================
# Dropout and train/eval state
# =============================================================================


def test_training_dropout_makes_encoder_output_stochastic() -> None:
    config = _config(
        dropout=0.4,
        attention_dropout=0.3,
    )
    source = _history()
    encoder = _encoder(
        config,
        training=True,
    )

    torch.manual_seed(
        1
    )
    first = encoder(
        source,
        trace_policy="none",
    )
    torch.manual_seed(
        2
    )
    second = encoder(
        source,
        trace_policy="none",
    )

    assert not torch.equal(
        first.public_output.encoded_sequence[
            source.timestep_mask
        ],
        second.public_output.encoded_sequence[
            source.timestep_mask
        ],
    )
    assert first.execution_metadata.training
    assert first.execution_metadata.attention_dropout_active
    assert first.execution_metadata.feed_forward_dropout_active
    assert first.execution_metadata.residual_dropout_active


def test_evaluation_disables_all_dropout_and_is_deterministic() -> None:
    config = _config(
        dropout=0.4,
        attention_dropout=0.3,
    )
    source = _history()
    encoder = _encoder(
        config,
        training=False,
    )

    torch.manual_seed(
        1
    )
    first = encoder(
        source,
        trace_policy="summary",
    )
    torch.manual_seed(
        2
    )
    second = encoder(
        source,
        trace_policy="summary",
    )

    assert torch.equal(
        first.public_output.encoded_sequence,
        second.public_output.encoded_sequence,
    )
    assert not first.execution_metadata.training
    assert not first.execution_metadata.attention_dropout_active
    assert not first.execution_metadata.feed_forward_dropout_active
    assert not first.execution_metadata.residual_dropout_active


def test_attention_dropout_does_not_change_pre_dropout_full_traces() -> None:
    config = _config(
        num_layers=1,
        dropout=0.0,
        attention_dropout=0.5,
    )
    source = _history()
    encoder = _encoder(
        config,
        training=True,
    )

    torch.manual_seed(
        3
    )
    first = encoder(
        source,
        trace_policy="full",
    )
    torch.manual_seed(
        7
    )
    second = encoder(
        source,
        trace_policy="full",
    )

    assert not torch.equal(
        first.public_output.encoded_sequence[
            source.timestep_mask
        ],
        second.public_output.encoded_sequence[
            source.timestep_mask
        ],
    )

    for first_trace, second_trace in zip(
        first.layer_traces,
        second.layer_traces,
        strict=True,
    ):
        assert torch.equal(
            first_trace.attention.probabilities,
            second_trace.attention.probabilities,
        )


def test_mixed_train_eval_states_are_rejected() -> None:
    encoder = _encoder(
        training=True
    )
    encoder.blocks[0].eval()

    with pytest.raises(
        ValueError,
        match="mixed train/eval",
    ):
        encoder(
            _history()
        )


# =============================================================================
# All-zero-history shortcut
# =============================================================================


@pytest.mark.parametrize(
    "trace_policy",
    tuple(
        TransformerTracePolicy
    ),
)
def test_all_zero_output_and_metadata(
    trace_policy: TransformerTracePolicy,
) -> None:
    source = _history(
        lengths=(0, 0, 0)
    )
    encoder = _encoder(
        training=True
    )

    run = encoder(
        source,
        trace_policy=trace_policy,
    )

    assert run.execution_metadata.attention_execution_path == (
        TransformerAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert run.execution_metadata.all_zero_history_short_circuit
    assert not run.execution_metadata.attention_kernel_executed
    assert not run.execution_metadata.trace_contains_computed_probabilities
    assert torch.equal(
        run.public_output.encoded_sequence,
        torch.zeros_like(
            run.public_output.encoded_sequence
        ),
    )
    assert not run.public_output.encoded_sequence.requires_grad


def test_all_zero_none_trace_retains_no_layer_artifacts() -> None:
    run = _encoder()(
        _history(
            lengths=(0, 0)
        ),
        trace_policy="none",
    )
    assert run.layer_traces == ()


def test_all_zero_summary_retains_empty_summary_per_layer() -> None:
    run = _encoder()(
        _history(
            lengths=(0, 0)
        ),
        trace_policy="summary",
    )

    assert len(
        run.layer_traces
    ) == LAYERS

    for layer_index, trace in enumerate(
        run.layer_traces
    ):
        assert trace.layer_index == layer_index
        assert trace.attention.probabilities is None
        assert not trace.attention.contains_computed_probabilities
        assert not trace.attention.all_zero_placeholder_used
        assert trace.attention.probability_semantics is None
        assert trace.attention.summary.valid_query_count == 0
        assert trace.attention.summary.mean_entropy is None


def test_all_zero_full_retains_exact_zero_source_aligned_placeholders() -> None:
    source = _history(
        lengths=(0, 0, 0)
    )
    run = _encoder()(
        source,
        trace_policy="full",
    )

    assert len(
        run.layer_traces
    ) == LAYERS

    for trace in run.layer_traces:
        attention = trace.attention
        probabilities = attention.probabilities

        assert probabilities is not None
        assert probabilities.shape == (
            source.node_count,
            HEADS,
            source.sequence_length,
            source.sequence_length,
        )
        assert probabilities.dtype == source.dtype
        assert probabilities.device == source.device
        assert torch.equal(
            probabilities,
            torch.zeros_like(
                probabilities
            ),
        )
        assert attention.all_zero_placeholder_used
        assert not attention.contains_computed_probabilities


def test_all_zero_shortcut_skips_every_computational_stage() -> None:
    source = _history(
        lengths=(0, 0)
    )
    encoder = _encoder()

    calls: dict[str, int] = {
        "input_adapter": 0,
        "position_encoding": 0,
        "final_layer_norm": 0,
        **{
            f"block_{index}": 0
            for index in range(
                LAYERS
            )
        },
    }

    handles = [
        encoder.input_adapter.register_forward_hook(
            lambda module, inputs, output: calls.__setitem__(
                "input_adapter",
                calls[
                    "input_adapter"
                ]
                + 1,
            )
        ),
        encoder.position_encoding.register_forward_hook(
            lambda module, inputs, output: calls.__setitem__(
                "position_encoding",
                calls[
                    "position_encoding"
                ]
                + 1,
            )
        ),
        encoder.final_layer_norm.register_forward_hook(
            lambda module, inputs, output: calls.__setitem__(
                "final_layer_norm",
                calls[
                    "final_layer_norm"
                ]
                + 1,
            )
        ),
    ]

    for index, block in enumerate(
        encoder.blocks
    ):
        handles.append(
            block.register_forward_hook(
                lambda module, inputs, output, index=index: calls.__setitem__(
                    f"block_{index}",
                    calls[
                        f"block_{index}"
                    ]
                    + 1,
                )
            )
        )

    try:
        encoder(
            source,
            trace_policy="full",
        )
    finally:
        for handle in handles:
            handle.remove()

    assert all(
        count == 0
        for count in calls.values()
    )


def test_all_zero_shortcut_leaves_all_parameter_gradients_unset() -> None:
    source = _history(
        lengths=(0, 0)
    )
    encoder = _encoder()

    run = encoder(
        source
    )
    assert not run.public_output.encoded_sequence.requires_grad
    assert all(
        parameter.grad is None
        for parameter in encoder.parameters()
    )


def test_all_zero_shortcut_does_not_hide_nonfinite_parameters() -> None:
    encoder = _encoder()
    with torch.no_grad():
        encoder.final_layer_norm.weight[
            0
        ] = float(
            "nan"
        )

    with pytest.raises(
        FloatingPointError
    ):
        encoder(
            _history(
                lengths=(0, 0)
            )
        )


# =============================================================================
# Provenance and explicit parameter snapshots
# =============================================================================


def test_ordinary_forward_does_not_create_parameter_snapshot() -> None:
    run = _encoder()(
        _history()
    )
    provenance = run.public_output.computation_provenance

    assert provenance.parameter_snapshot is None
    assert run.public_output.parameter_snapshot_fingerprint is None


def test_explicit_parameter_snapshot_is_retained_in_provenance() -> None:
    source = _history()
    encoder = _encoder()
    snapshot = encoder.parameter_snapshot(
        checkpoint_id="checkpoint-a",
        checkpoint_fingerprint="checkpoint-file-a",
        training_step=17,
    )

    run = encoder(
        source,
        parameter_snapshot=snapshot,
    )

    provenance = run.public_output.computation_provenance
    assert provenance.parameter_snapshot is snapshot
    assert (
        run.public_output.parameter_snapshot_fingerprint
        == snapshot.parameter_snapshot_fingerprint
    )
    assert snapshot.checkpoint_id == "checkpoint-a"
    assert snapshot.checkpoint_fingerprint == "checkpoint-file-a"
    assert snapshot.training_step == 17


def test_snapshot_does_not_change_numerical_output() -> None:
    source = _history()
    encoder = _encoder()
    snapshot = encoder.parameter_snapshot()

    without = encoder(
        source
    )
    with_snapshot = encoder(
        source,
        parameter_snapshot=snapshot,
    )

    assert torch.equal(
        without.public_output.encoded_sequence,
        with_snapshot.public_output.encoded_sequence,
    )


def test_stale_parameter_snapshot_is_rejected() -> None:
    source = _history()
    encoder = _encoder()
    snapshot = encoder.parameter_snapshot()

    with torch.no_grad():
        encoder.final_layer_norm.bias.add_(
            0.01
        )

    with pytest.raises(
        ValueError,
        match="stale",
    ):
        encoder(
            source,
            parameter_snapshot=snapshot,
        )


def test_stale_snapshot_is_rejected_before_all_zero_shortcut() -> None:
    encoder = _encoder()
    snapshot = encoder.parameter_snapshot()

    with torch.no_grad():
        encoder.input_adapter.projection.weight.add_(
            0.01
        )

    with pytest.raises(
        ValueError,
        match="stale",
    ):
        encoder(
            _history(
                lengths=(0, 0)
            ),
            parameter_snapshot=snapshot,
        )


def test_parameter_snapshot_wrong_type_is_rejected() -> None:
    with pytest.raises(
        TypeError
    ):
        _encoder()(
            _history(),
            parameter_snapshot=object(),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("trace_policy", "all_zero"),
    (
        ("none", False),
        ("summary", False),
        ("full", False),
        ("none", True),
        ("summary", True),
        ("full", True),
    ),
)
def test_provenance_execution_flags_match_actual_pipeline(
    trace_policy: str,
    all_zero: bool,
) -> None:
    source = _history(
        lengths=(0, 0)
        if all_zero
        else BASE_LENGTHS
    )
    run = _encoder()(
        source,
        trace_policy=trace_policy,
    )
    metadata = _lineage_metadata(
        run
    )

    expected_execution = not all_zero

    assert metadata[
        "input_adapter_executed"
    ] is expected_execution
    assert metadata[
        "positional_encoding_executed"
    ] is expected_execution
    assert metadata[
        "transformer_blocks_executed"
    ] is expected_execution
    assert metadata[
        "final_normalization_executed"
    ] is expected_execution
    assert metadata[
        "attention_kernel_executed"
    ] is expected_execution
    assert metadata[
        "all_zero_history_short_circuit"
    ] is all_zero
    assert metadata[
        "trace_policy"
    ] == trace_policy


def test_provenance_records_explicit_attention_mask_and_sdpa_flag() -> None:
    run = _encoder()(
        _history(),
        trace_policy="full",
    )
    metadata = _lineage_metadata(
        run
    )

    assert metadata[
        "explicit_attention_mask_used"
    ] is True
    assert metadata[
        "sdpa_is_causal"
    ] is False
    assert metadata[
        "source_aligned_trace"
    ] is True
    assert metadata[
        "trace_detached"
    ] is True
    assert metadata[
        "trace_head_averaged"
    ] is False


def test_same_architecture_has_stable_architecture_fingerprint() -> None:
    source = _history()
    first = _encoder(
        _config()
    )(
        source
    )
    second = _encoder(
        _config()
    )(
        source
    )

    assert first.architecture_fingerprint == (
        second.architecture_fingerprint
    )


def test_architecture_change_changes_architecture_fingerprint() -> None:
    source = _history()
    causal = _encoder(
        _config(
            causal_attention=True
        )
    )(
        source
    )
    bidirectional = _encoder(
        _config(
            causal_attention=False
        )
    )(
        source
    )

    assert causal.architecture_fingerprint != (
        bidirectional.architecture_fingerprint
    )


def test_trace_policy_changes_computation_lineage_fingerprint() -> None:
    source = _history()
    encoder = _encoder()

    none_run = encoder(
        source,
        trace_policy="none",
    )
    full_run = encoder(
        source,
        trace_policy="full",
    )

    assert (
        none_run.computation_lineage_fingerprint
        != full_run.computation_lineage_fingerprint
    )


def test_run_semantic_identity_methods_are_stable() -> None:
    source = _history()
    encoder = _encoder()
    first = encoder(
        source,
        trace_policy="summary",
    )
    second = encoder(
        source,
        trace_policy="summary",
    )

    assert first.semantic_dict() == second.semantic_dict()
    assert first.lineage_dict() == second.lineage_dict()
    assert first.fingerprint() == second.fingerprint()


# =============================================================================
# Validation failures and bounded execution
# =============================================================================


def test_forward_rejects_non_history_input() -> None:
    with pytest.raises(
        TypeError
    ):
        _encoder()(
            object()  # type: ignore[arg-type]
        )


def test_forward_rejects_unknown_trace_policy() -> None:
    with pytest.raises(
        ValueError
    ):
        _encoder()(
            _history(),
            trace_policy="unknown",
        )


def test_forward_rejects_source_feature_width_mismatch() -> None:
    source = _history(
        feature_dim=4
    )
    encoder = _encoder(
        _config(
            input_dim=3
        )
    )

    with pytest.raises(
        ValueError
    ):
        encoder(
            source
        )


def test_forward_rejects_parameter_dtype_mismatch() -> None:
    source = _history(
        dtype=torch.float64
    )
    encoder = _encoder(
        dtype=torch.float32
    )

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        encoder(
            source
        )


@pytest.mark.parametrize(
    "parameter_name",
    (
        "input_adapter.projection.weight",
        "blocks.0.attention_layer_norm.weight",
        "blocks.0.self_attention.query_projection.weight",
        "blocks.0.feed_forward.input_projection.weight",
        "final_layer_norm.weight",
    ),
)
def test_forward_rejects_nonfinite_parameter_anywhere(
    parameter_name: str,
) -> None:
    encoder = _encoder()
    parameter = dict(
        encoder.named_parameters()
    )[
        parameter_name
    ]

    with torch.no_grad():
        parameter.view(
            -1
        )[
            0
        ] = float(
            "nan"
        )

    with pytest.raises(
        FloatingPointError
    ):
        encoder(
            _history()
        )


def test_learned_absolute_rejects_valid_history_beyond_capacity() -> None:
    config = _config(
        positional_encoding=TransformerPositionalEncodingKind.LEARNED,
        max_sequence_length=3,
    )
    encoder = _encoder(
        config
    )

    with pytest.raises(
        ValueError
    ):
        encoder(
            _history(
                lengths=(5,)
            )
        )


def test_learned_relative_rejects_valid_history_beyond_capacity() -> None:
    config = _config(
        positional_encoding=(
            TransformerPositionalEncodingKind.LEARNED_RELATIVE
        ),
        max_sequence_length=3,
    )
    encoder = _encoder(
        config
    )

    with pytest.raises(
        ValueError
    ):
        encoder(
            _history(
                lengths=(5,)
            )
        )


def test_corrupted_final_layer_norm_shape_is_rejected() -> None:
    encoder = _encoder()
    encoder.final_layer_norm = nn.LayerNorm(
        MODEL_DIM + 1
    ).double()

    with pytest.raises(
        RuntimeError,
        match="normalized_shape",
    ):
        encoder(
            _history()
        )


def test_corrupted_module_parameter_dtype_partition_is_rejected() -> None:
    encoder = _encoder()
    encoder.blocks[0].self_attention.query_projection = (
        encoder
        .blocks[0]
        .self_attention
        .query_projection
        .float()
    )

    with pytest.raises(
        ValueError,
        match="share one dtype",
    ):
        encoder(
            _history()
        )


# =============================================================================
# Immutable run contract and absence of pooled state
# =============================================================================


def test_encoder_run_is_frozen_and_replace_is_validated() -> None:
    run = _encoder()(
        _history()
    )

    with pytest.raises(
        FrozenInstanceError
    ):
        run.run_name = "changed"  # type: ignore[misc]

    replaced = run.replace(
        run_name="alternate-transformer-run"
    )
    assert replaced.run_name == "alternate-transformer-run"

    with pytest.raises(
        TypeError
    ):
        run.replace(
            layer_traces=(
                run.layer_traces
                if run.layer_traces
                else (
                    object(),  # type: ignore[arg-type]
                )
            )
        )


def test_public_output_intentionally_has_no_pooled_or_terminal_state() -> None:
    run = _encoder()(
        _history()
    )

    for forbidden_name in (
        "pooled_state",
        "final_hidden_state",
        "terminal_state",
        "last_hidden_state",
    ):
        assert not hasattr(
            run.public_output,
            forbidden_name,
        )
        assert not hasattr(
            run,
            forbidden_name,
        )


# =============================================================================
# CUDA device preservation
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
@pytest.mark.parametrize(
    "trace_policy",
    tuple(
        TransformerTracePolicy
    ),
)
def test_encoder_preserves_resolved_cuda_device(
    trace_policy: TransformerTracePolicy,
) -> None:
    requested_device = torch.device(
        "cuda"
    )
    source = _history(
        device=requested_device,
        dtype=torch.float32,
    )
    device = source.device
    encoder = _encoder(
        dtype=torch.float32,
        device=device,
    )

    run = encoder(
        source,
        trace_policy=trace_policy,
    )

    assert run.device == device
    assert run.public_output.encoded_sequence.device == device
    assert run.execution_metadata.device == device

    for trace in run.layer_traces:
        if trace.attention.probabilities is not None:
            assert trace.attention.probabilities.device == device
