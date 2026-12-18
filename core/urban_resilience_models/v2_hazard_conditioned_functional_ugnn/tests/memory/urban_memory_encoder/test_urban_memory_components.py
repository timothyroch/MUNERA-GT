"""
Consolidated component tests for the Phase 9 urban-memory encoder.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    urban_memory_encoder/
                        test_urban_memory_components.py

Modules under test:
    memory/urban_memory_encoder/encoder_dispatch.py
    memory/urban_memory_encoder/pooling_policy.py
    memory/urban_memory_encoder/output_assembly.py

This suite intentionally consolidates the three low-level Phase 9 test files
originally planned for encoder dispatch, pooling policy, and output assembly.
It freezes:

- exact dispatch across identity, linear projection, temporal MLP, GRU, LSTM,
  and Transformer sequence encoders;
- the distinction between exact implementation identity and shared schema
  encoder identity;
- canonical ``TemporalSequenceEncoding`` output for every family;
- Transformer-run retention without re-execution;
- optional deterministic and Phase 8 temporal-attention pooling;
- exact source object identity through pooling and assembly;
- pooled width ``P`` independent of sequence width ``H``;
- no-pooling, masked-mean, last-valid, and temporal-attention policies;
- rejection of silent fallback and silently ignored metadata;
- sequence-only and sequence-with-generic-pooling assembly;
- assembly architecture and execution provenance;
- config/output compatibility;
- mixed and all-zero histories;
- hooks, gradients, dtype/device behavior, and CUDA integration when available.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.baseline_encoders import (
    IdentitySequenceEncoder,
    LastValidTemporalPooler,
    LinearProjectionSequenceEncoder,
    MaskedMeanTemporalPooler,
    PointwiseMLPSequenceEncoder,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    BaselineSequenceEncoderConfig,
    BaselineSequenceEncoderKind,
    HistoryInputConfig,
    RecurrentCellKind,
    RecurrentSequenceEncoderConfig,
    TemporalAttentionConfig,
    TemporalAttentionScoreMode,
    TemporalPoolingConfig,
    TemporalSequenceEncoderConfig,
    TransformerPositionalEncodingKind,
    TransformerSequenceEncoderConfig,
    UrbanMemoryConfig,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.recurrent_memory_encoder import (
    RecurrentMemoryEncoder,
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
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention import (
    TemporalAttentionPooler,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder import (
    TransformerSequenceEncoder,
    TransformerTracePolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.encoder_dispatch import (
    IMPLEMENTED_URBAN_SEQUENCE_ENCODER_KINDS,
    URBAN_SEQUENCE_ENCODER_FAMILY_BY_IMPLEMENTATION,
    URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION,
    UrbanSequenceEncoderDispatchRun,
    UrbanSequenceEncoderFamily,
    UrbanSequenceEncoderImplementationKind,
    build_urban_sequence_encoder,
    encode_urban_history,
    encode_urban_history_with_dispatch,
    infer_urban_sequence_encoder_family,
    infer_urban_sequence_encoder_implementation_kind,
    is_urban_sequence_encoder,
    resolve_urban_sequence_encoder_family,
    resolve_urban_sequence_encoder_implementation_kind,
    schema_encoder_kind_for_implementation,
    validate_urban_sequence_encoder_config_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.output_assembly import (
    URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_KIND,
    URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_NAME,
    UrbanMemoryAssemblyRun,
    assemble_urban_memory,
    assemble_urban_memory_from_runs,
    build_urban_memory_computation_provenance,
    infer_urban_memory_assembly_policy,
    resolve_urban_memory_assembly_policy,
    urban_memory_assembly_architecture_fingerprint,
    urban_memory_assembly_configuration_fingerprint,
    validate_urban_memory_assembly_inputs,
    validate_urban_memory_config_outputs,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.pooling_policy import (
    IMPLEMENTED_URBAN_TEMPORAL_POOLING_KINDS,
    UrbanTemporalPoolingFamily,
    UrbanTemporalPoolingImplementationKind,
    UrbanTemporalPoolingPolicyRun,
    apply_urban_temporal_pooling_policy,
    build_urban_temporal_pooler,
    expected_schema_pooling_kind,
    expected_urban_temporal_pooling_output_dim,
    infer_urban_temporal_pooling_family,
    infer_urban_temporal_pooling_implementation_kind,
    is_urban_temporal_pooler,
    pool_urban_sequence,
    resolve_urban_temporal_pooling_family,
    resolve_urban_temporal_pooling_implementation_kind,
    validate_urban_temporal_pooling_config_against_sequence_dim,
    validate_urban_temporal_pooling_config_module,
)


N = 3
T = 4
D = 4
H = 4




# =============================================================================
# Shared source-history factories
# =============================================================================


def _history(
    *,
    lengths: tuple[int, ...] = (
        2,
        3,
        4,
    ),
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
    suffix: str = "default",
) -> HistoricalSequenceInputs:
    if len(
        lengths
    ) != N:
        raise ValueError(
            f"lengths must contain {N} entries."
        )

    if any(
        length < 0 or length > T
        for length in lengths
    ):
        raise ValueError(
            f"Each history length must lie in [0, {T}]."
        )

    device = torch.device(
        device
    )

    mask = torch.zeros(
        N,
        T,
        dtype=torch.bool,
        device=device,
    )
    values = torch.zeros(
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

    for node_index, length in enumerate(
        lengths
    ):
        if padding_direction == TemporalPaddingDirection.RIGHT:
            valid_slots = tuple(
                range(
                    length
                )
            )

        elif padding_direction == TemporalPaddingDirection.LEFT:
            valid_slots = tuple(
                range(
                    T - length,
                    T,
                )
            )

        elif padding_direction == TemporalPaddingDirection.NONE:
            if length != T:
                raise ValueError(
                    "padding_direction='none' requires every history to "
                    "have full storage length."
                )

            valid_slots = tuple(
                range(
                    T
                )
            )

        else:
            raise ValueError(
                f"Unsupported padding direction {padding_direction!r}."
            )

        for logical_index, storage_index in enumerate(
            valid_slots
        ):
            mask[
                node_index,
                storage_index,
            ] = True

            base = (
                100.0 * node_index
                + 10.0 * logical_index
            )
            values[
                node_index,
                storage_index,
            ] = torch.tensor(
                (
                    base + 1.0,
                    base + 2.0,
                    base + 3.0,
                    base + 4.0,
                ),
                dtype=dtype,
                device=device,
            )
            coordinates[
                node_index,
                storage_index,
            ] = float(
                logical_index
                - length
            )

    if requires_grad:
        values.requires_grad_()

    zero_length_policy = (
        HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
        if any(
            length == 0
            for length in lengths
        )
        else HistoryZeroLengthPolicy.ERROR
    )

    return HistoricalSequenceInputs(
        history=values,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=tuple(
                f"node-{index}"
                for index in range(
                    N
                )
            ),
            node_batch_index=torch.tensor(
                (
                    0,
                    0,
                    1,
                ),
                dtype=torch.long,
                device=device,
            ),
            graph_count=2,
            graph_ids=(
                "graph-0",
                "graph-1",
            ),
            source_fingerprint=(
                f"phase9-components-node-axis-{suffix}"
            ),
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=tuple(
                f"feature-{index}"
                for index in range(
                    D
                )
            ),
            source_fingerprint=(
                f"phase9-components-feature-axis-{suffix}"
            ),
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="phase9-components-panel",
            source_kind="historical-node-sequence",
            source_fingerprint=(
                f"phase9-components-source-{suffix}"
            ),
            preprocessing_fingerprint=(
                f"phase9-components-preprocessing-{suffix}"
            ),
        ),
        padding_direction=padding_direction,
        zero_length_policy=zero_length_policy,
    )


def _assert_exact_zero_padding(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    invalid = (
        ~mask
    ).unsqueeze(
        -1
    ).expand_as(
        values
    )
    invalid_values = values.masked_select(
        invalid
    )

    assert torch.equal(
        invalid_values,
        torch.zeros_like(
            invalid_values
        ),
    )


def _assert_finite(
    value: torch.Tensor,
) -> None:
    assert bool(
        torch.isfinite(
            value
        ).all().item()
    )


# =============================================================================
# Encoder configuration factories
# =============================================================================


def _identity_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig.identity(
        input_dim=D
    )


def _linear_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig(
        encoder_kind=(
            TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
        ),
        baseline=BaselineSequenceEncoderConfig(
            kind=(
                BaselineSequenceEncoderKind.LINEAR_PROJECTION
            ),
            input_dim=D,
            output_dim=H,
            use_bias=True,
        ),
        recurrent=None,
        transformer=None,
    )


def _temporal_mlp_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig.temporal_mlp(
        input_dim=D,
        hidden_dim=6,
        output_dim=H,
        num_hidden_layers=2,
        dropout=0.0,
    )


def _gru_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig.recurrent_encoder(
        RecurrentSequenceEncoderConfig(
            cell_kind=RecurrentCellKind.GRU,
            input_dim=D,
            hidden_dim=H,
            num_layers=1,
            dropout=0.0,
            bidirectional=False,
            input_projection_dim=None,
            layer_normalization=False,
            pack_sequences=True,
            enforce_sorted_lengths=False,
        )
    )


def _lstm_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig.recurrent_encoder(
        RecurrentSequenceEncoderConfig(
            cell_kind=RecurrentCellKind.LSTM,
            input_dim=D,
            hidden_dim=H,
            num_layers=1,
            dropout=0.0,
            bidirectional=False,
            input_projection_dim=None,
            layer_normalization=False,
            pack_sequences=True,
            enforce_sorted_lengths=False,
        )
    )


def _transformer_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig.transformer_encoder(
        TransformerSequenceEncoderConfig(
            input_dim=D,
            model_dim=H,
            num_layers=1,
            num_heads=2,
            feed_forward_dim=8,
            dropout=0.0,
            attention_dropout=0.0,
            positional_encoding=(
                TransformerPositionalEncodingKind.NONE
            ),
            causal_attention=True,
            norm_first=True,
            use_bias=True,
            max_sequence_length=None,
        )
    )


EncoderConfigFactory = Callable[
    [],
    TemporalSequenceEncoderConfig,
]


ENCODER_CASES = (
    pytest.param(
        _identity_config,
        UrbanSequenceEncoderImplementationKind.IDENTITY,
        UrbanSequenceEncoderFamily.BASELINE,
        TemporalSequenceEncoderKind.IDENTITY_SEQUENCE,
        IdentitySequenceEncoder,
        False,
        id="identity",
    ),
    pytest.param(
        _linear_config,
        UrbanSequenceEncoderImplementationKind.LINEAR_PROJECTION,
        UrbanSequenceEncoderFamily.BASELINE,
        TemporalSequenceEncoderKind.IDENTITY_SEQUENCE,
        LinearProjectionSequenceEncoder,
        False,
        id="linear-projection",
    ),
    pytest.param(
        _temporal_mlp_config,
        UrbanSequenceEncoderImplementationKind.TEMPORAL_MLP,
        UrbanSequenceEncoderFamily.BASELINE,
        TemporalSequenceEncoderKind.TEMPORAL_MLP,
        PointwiseMLPSequenceEncoder,
        False,
        id="temporal-mlp",
    ),
    pytest.param(
        _gru_config,
        UrbanSequenceEncoderImplementationKind.GRU,
        UrbanSequenceEncoderFamily.RECURRENT,
        TemporalSequenceEncoderKind.GRU,
        RecurrentMemoryEncoder,
        False,
        id="gru",
    ),
    pytest.param(
        _lstm_config,
        UrbanSequenceEncoderImplementationKind.LSTM,
        UrbanSequenceEncoderFamily.RECURRENT,
        TemporalSequenceEncoderKind.LSTM,
        RecurrentMemoryEncoder,
        False,
        id="lstm",
    ),
    pytest.param(
        _transformer_config,
        UrbanSequenceEncoderImplementationKind.TRANSFORMER,
        UrbanSequenceEncoderFamily.TRANSFORMER,
        TemporalSequenceEncoderKind.TRANSFORMER,
        TransformerSequenceEncoder,
        True,
        id="transformer",
    ),
)


# =============================================================================
# Pooling configuration factories
# =============================================================================


def _masked_mean_config(
    *,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalPoolingConfig:
    return TemporalPoolingConfig(
        kind=TemporalPoolingKind.MASKED_MEAN,
        output_dim=H,
        project_output=False,
        zero_history_policy=zero_history_policy,
    )


def _last_valid_config(
    *,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalPoolingConfig:
    return TemporalPoolingConfig(
        kind=TemporalPoolingKind.LAST_VALID,
        output_dim=H,
        project_output=False,
        zero_history_policy=zero_history_policy,
    )


def _uniform_attention_config(
    *,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalAttentionConfig:
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=TemporalAttentionScoreMode.UNIFORM,
        num_heads=1,
        head_reduction=(
            TemporalPoolingHeadReduction.SINGLE_HEAD
        ),
        zero_history_policy=zero_history_policy,
    )


def _concat_attention_config(
    *,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalAttentionConfig:
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=(
            TemporalAttentionScoreMode
            .MASKED_MEAN_CONDITIONED_QUERY
        ),
        num_heads=2,
        head_reduction=TemporalPoolingHeadReduction.CONCAT,
        zero_history_policy=zero_history_policy,
    )


def _identity_encoding(
    history: HistoricalSequenceInputs,
) -> tuple[
    object,
    UrbanSequenceEncoderDispatchRun,
    TemporalSequenceEncoding,
]:
    encoder = build_urban_sequence_encoder(
        _identity_config()
    )
    run = encode_urban_history_with_dispatch(
        encoder,
        history,
    )
    return (
        encoder,
        run,
        run.public_output,
    )


# =============================================================================
# Encoder dispatch: resolution and construction
# =============================================================================


def test_implemented_encoder_vocabulary_is_exact() -> None:
    assert IMPLEMENTED_URBAN_SEQUENCE_ENCODER_KINDS == (
        "identity",
        "linear_projection",
        "temporal_mlp",
        "gru",
        "lstm",
        "transformer",
    )


@pytest.mark.parametrize(
    (
        "config_factory",
        "expected_implementation",
        "expected_family",
        "expected_schema_kind",
        "expected_type",
        "retains_transformer_run",
    ),
    ENCODER_CASES,
)
def test_encoder_resolution_and_builder_are_exact(
    config_factory: EncoderConfigFactory,
    expected_implementation: (
        UrbanSequenceEncoderImplementationKind
    ),
    expected_family: UrbanSequenceEncoderFamily,
    expected_schema_kind: TemporalSequenceEncoderKind,
    expected_type: type,
    retains_transformer_run: bool,
) -> None:
    del retains_transformer_run

    config = config_factory()

    assert (
        resolve_urban_sequence_encoder_implementation_kind(
            config
        )
        == expected_implementation
    )
    assert (
        resolve_urban_sequence_encoder_family(
            config
        )
        == expected_family
    )
    assert (
        schema_encoder_kind_for_implementation(
            expected_implementation
        )
        == expected_schema_kind
    )
    assert (
        URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION[
            expected_implementation
        ]
        == expected_schema_kind
    )
    assert (
        URBAN_SEQUENCE_ENCODER_FAMILY_BY_IMPLEMENTATION[
            expected_implementation
        ]
        == expected_family
    )

    first = build_urban_sequence_encoder(
        config
    )
    second = build_urban_sequence_encoder(
        config
    )

    assert isinstance(
        first,
        expected_type,
    )
    assert isinstance(
        second,
        expected_type,
    )
    assert first is not second
    assert is_urban_sequence_encoder(
        first
    )

    assert (
        infer_urban_sequence_encoder_implementation_kind(
            first
        )
        == expected_implementation
    )
    assert (
        infer_urban_sequence_encoder_family(
            first
        )
        == expected_family
    )

    validate_urban_sequence_encoder_config_module(
        config,
        first,
    )

    first_parameters = dict(
        first.named_parameters()
    )
    second_parameters = dict(
        second.named_parameters()
    )

    assert tuple(
        first_parameters
    ) == tuple(
        second_parameters
    )

    for name in first_parameters:
        assert (
            first_parameters[
                name
            ]
            is not second_parameters[
                name
            ]
        )


@pytest.mark.parametrize(
    (
        "config_factory",
        "expected_implementation",
        "expected_family",
        "expected_schema_kind",
        "expected_type",
        "retains_transformer_run",
    ),
    ENCODER_CASES,
)
def test_encoder_execution_returns_one_canonical_sequence(
    config_factory: EncoderConfigFactory,
    expected_implementation: (
        UrbanSequenceEncoderImplementationKind
    ),
    expected_family: UrbanSequenceEncoderFamily,
    expected_schema_kind: TemporalSequenceEncoderKind,
    expected_type: type,
    retains_transformer_run: bool,
) -> None:
    history = _history(
        suffix=expected_implementation.value
    )
    encoder = build_urban_sequence_encoder(
        config_factory()
    )
    encoder.eval()

    hook_outputs: list[object] = []
    handle = encoder.register_forward_hook(
        lambda _module, _inputs, output: (
            hook_outputs.append(
                output
            )
        )
    )

    try:
        run = encode_urban_history_with_dispatch(
            encoder,
            history,
        )
    finally:
        handle.remove()

    assert isinstance(
        encoder,
        expected_type,
    )
    assert isinstance(
        run,
        UrbanSequenceEncoderDispatchRun,
    )
    assert len(
        hook_outputs
    ) == 1

    output = run.public_output

    assert isinstance(
        output,
        TemporalSequenceEncoding,
    )
    assert run.sequence_encoding is output
    assert output.source_history is history
    assert run.source_history is history
    assert output.encoder_kind == expected_schema_kind
    assert run.encoder_kind == expected_schema_kind
    assert run.implementation_kind == expected_implementation
    assert run.encoder_family == expected_family
    assert run.retains_transformer_run is retains_transformer_run

    assert tuple(
        output.encoded_sequence.shape
    ) == (
        N,
        T,
        H,
    )
    assert output.node_axis is history.node_axis
    assert torch.equal(
        output.timestep_mask,
        history.timestep_mask,
    )
    _assert_exact_zero_padding(
        output.encoded_sequence,
        history.timestep_mask,
    )
    _assert_finite(
        output.encoded_sequence
    )

    if retains_transformer_run:
        assert run.transformer_run is hook_outputs[0]
        assert (
            run.transformer_run.public_output
            is output
        )
    else:
        assert run.transformer_run is None
        assert hook_outputs[0] is output

    public_only = encode_urban_history(
        encoder,
        history,
    )
    assert isinstance(
        public_only,
        TemporalSequenceEncoding,
    )
    assert public_only.source_history is history


def test_identity_and_linear_projection_do_not_collapse_to_same_module() -> None:
    identity = build_urban_sequence_encoder(
        _identity_config()
    )
    linear = build_urban_sequence_encoder(
        _linear_config()
    )

    assert isinstance(
        identity,
        IdentitySequenceEncoder,
    )
    assert isinstance(
        linear,
        LinearProjectionSequenceEncoder,
    )

    assert (
        infer_urban_sequence_encoder_implementation_kind(
            identity
        )
        == UrbanSequenceEncoderImplementationKind.IDENTITY
    )
    assert (
        infer_urban_sequence_encoder_implementation_kind(
            linear
        )
        == (
            UrbanSequenceEncoderImplementationKind
            .LINEAR_PROJECTION
        )
    )

    assert (
        identity.config.schema_encoder_kind
        == linear.config.schema_encoder_kind
        == TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
    )


def test_encoder_config_module_exact_mismatch_is_rejected() -> None:
    linear = build_urban_sequence_encoder(
        _linear_config()
    )

    with pytest.raises(
        ValueError,
        match="exact implementation",
    ):
        validate_urban_sequence_encoder_config_module(
            _identity_config(),
            linear,
        )


def test_transformer_trace_policy_is_not_silently_ignored() -> None:
    history = _history(
        suffix="trace-policy"
    )
    identity = build_urban_sequence_encoder(
        _identity_config()
    )

    with pytest.raises(
        ValueError,
        match="applicable only",
    ):
        encode_urban_history_with_dispatch(
            identity,
            history,
            transformer_trace_policy=(
                TransformerTracePolicy.SUMMARY
            ),
        )


def test_transformer_summary_trace_is_retained_in_native_run() -> None:
    history = _history(
        suffix="transformer-summary"
    )
    transformer = build_urban_sequence_encoder(
        _transformer_config()
    )
    transformer.eval()

    run = encode_urban_history_with_dispatch(
        transformer,
        history,
        transformer_trace_policy=(
            TransformerTracePolicy.SUMMARY
        ),
    )

    assert run.transformer_run is not None
    assert (
        run.transformer_run.public_output
        is run.public_output
    )


# =============================================================================
# Pooling policy: resolution and construction
# =============================================================================


def test_implemented_pooling_vocabulary_is_exact() -> None:
    assert IMPLEMENTED_URBAN_TEMPORAL_POOLING_KINDS == (
        "none",
        "masked_mean",
        "last_valid",
        "temporal_attention",
    )


@pytest.mark.parametrize(
    (
        "config",
        "expected_implementation",
        "expected_family",
        "expected_type",
        "expected_output_dim",
    ),
    (
        pytest.param(
            None,
            UrbanTemporalPoolingImplementationKind.NONE,
            UrbanTemporalPoolingFamily.NONE,
            type(None),
            None,
            id="none",
        ),
        pytest.param(
            _masked_mean_config(),
            UrbanTemporalPoolingImplementationKind.MASKED_MEAN,
            UrbanTemporalPoolingFamily.DETERMINISTIC_BASELINE,
            MaskedMeanTemporalPooler,
            H,
            id="masked-mean",
        ),
        pytest.param(
            _last_valid_config(),
            UrbanTemporalPoolingImplementationKind.LAST_VALID,
            UrbanTemporalPoolingFamily.DETERMINISTIC_BASELINE,
            LastValidTemporalPooler,
            H,
            id="last-valid",
        ),
        pytest.param(
            _uniform_attention_config(),
            UrbanTemporalPoolingImplementationKind.TEMPORAL_ATTENTION,
            UrbanTemporalPoolingFamily.TEMPORAL_ATTENTION,
            TemporalAttentionPooler,
            H,
            id="uniform-attention",
        ),
        pytest.param(
            _concat_attention_config(),
            UrbanTemporalPoolingImplementationKind.TEMPORAL_ATTENTION,
            UrbanTemporalPoolingFamily.TEMPORAL_ATTENTION,
            TemporalAttentionPooler,
            2 * H,
            id="concat-attention",
        ),
    ),
)
def test_pooling_resolution_and_builder_are_exact(
    config: (
        TemporalPoolingConfig
        | TemporalAttentionConfig
        | None
    ),
    expected_implementation: (
        UrbanTemporalPoolingImplementationKind
    ),
    expected_family: UrbanTemporalPoolingFamily,
    expected_type: type,
    expected_output_dim: int | None,
) -> None:
    assert (
        resolve_urban_temporal_pooling_implementation_kind(
            config
        )
        == expected_implementation
    )
    assert (
        resolve_urban_temporal_pooling_family(
            config
        )
        == expected_family
    )

    validate_urban_temporal_pooling_config_against_sequence_dim(
        config,
        sequence_dim=H,
    )

    assert (
        expected_urban_temporal_pooling_output_dim(
            config,
            sequence_dim=H,
        )
        == expected_output_dim
    )

    pooler = build_urban_temporal_pooler(
        config,
        sequence_dim=H,
    )

    assert isinstance(
        pooler,
        expected_type,
    )

    validate_urban_temporal_pooling_config_module(
        config,
        pooler,
        sequence_dim=H,
    )

    if pooler is None:
        return

    assert is_urban_temporal_pooler(
        pooler
    )
    assert (
        infer_urban_temporal_pooling_implementation_kind(
            pooler
        )
        == expected_implementation
    )
    assert (
        infer_urban_temporal_pooling_family(
            pooler
        )
        == expected_family
    )


def test_legacy_learned_attention_pooling_config_is_rejected() -> None:
    legacy = TemporalPoolingConfig(
        kind=TemporalPoolingKind.LEARNED_ATTENTION,
        output_dim=H,
        project_output=False,
        num_heads=1,
        head_reduction=(
            TemporalPoolingHeadReduction.SINGLE_HEAD
        ),
        score_hidden_dim=5,
        zero_history_policy=(
            TemporalPoolingZeroHistoryPolicy.ZERO
        ),
    )

    with pytest.raises(
        NotImplementedError,
        match="TemporalAttentionConfig",
    ):
        resolve_urban_temporal_pooling_implementation_kind(
            legacy
        )


def test_deterministic_hidden_projection_is_rejected() -> None:
    projected = TemporalPoolingConfig(
        kind=TemporalPoolingKind.MASKED_MEAN,
        output_dim=7,
        project_output=True,
        zero_history_policy=(
            TemporalPoolingZeroHistoryPolicy.ZERO
        ),
    )

    with pytest.raises(
        NotImplementedError,
        match="does not implement hidden output projection",
    ):
        validate_urban_temporal_pooling_config_against_sequence_dim(
            projected,
            sequence_dim=H,
        )


# =============================================================================
# Pooling policy: numerical execution and identity
# =============================================================================


def test_no_pooling_policy_preserves_source_and_returns_none() -> None:
    history = _history(
        suffix="no-pooling"
    )
    _, _, encoding = _identity_encoding(
        history
    )

    run = apply_urban_temporal_pooling_policy(
        None,
        encoding,
    )

    assert isinstance(
        run,
        UrbanTemporalPoolingPolicyRun,
    )
    assert run.source_encoding is encoding
    assert run.public_output is None
    assert run.temporal_pooling is None
    assert run.pooled_memory is None
    assert run.pooling_weights is None
    assert run.pooling_kind is None
    assert run.output_dim is None
    assert not run.has_generic_pooling
    assert not run.retains_temporal_attention_run
    assert (
        run.implementation_kind
        == UrbanTemporalPoolingImplementationKind.NONE
    )
    assert run.pooling_family == UrbanTemporalPoolingFamily.NONE

    assert (
        pool_urban_sequence(
            None,
            encoding,
        )
        is None
    )


def test_masked_mean_pooling_matches_direct_valid_mean() -> None:
    history = _history(
        lengths=(
            2,
            0,
            4,
        ),
        suffix="masked-mean",
    )
    _, _, encoding = _identity_encoding(
        history
    )

    pooler = build_urban_temporal_pooler(
        _masked_mean_config(),
        sequence_dim=H,
    )
    assert isinstance(
        pooler,
        MaskedMeanTemporalPooler,
    )

    run = apply_urban_temporal_pooling_policy(
        pooler,
        encoding,
    )
    output = run.public_output

    assert isinstance(
        output,
        TemporalPoolingOutput,
    )
    assert output.source_encoding is encoding
    assert run.source_encoding is encoding
    assert run.temporal_attention_run is None
    assert run.pooling_kind == TemporalPoolingKind.MASKED_MEAN
    assert tuple(
        output.pooled_memory.shape
    ) == (
        N,
        H,
    )
    assert tuple(
        output.pooling_weights.shape
    ) == (
        N,
        1,
        T,
    )

    mask_float = history.timestep_mask.to(
        dtype=history.history.dtype
    )
    counts = mask_float.sum(
        dim=-1,
        keepdim=True,
    )
    expected = (
        history.history
        * mask_float.unsqueeze(
            -1
        )
    ).sum(
        dim=1
    ) / counts.clamp_min(
        1.0
    )
    expected = torch.where(
        counts > 0,
        expected,
        torch.zeros_like(
            expected
        ),
    )

    assert torch.allclose(
        output.pooled_memory,
        expected,
        rtol=0.0,
        atol=0.0,
    )
    assert torch.equal(
        output.pooled_memory[
            1
        ],
        torch.zeros_like(
            output.pooled_memory[
                1
            ]
        ),
    )
    assert torch.equal(
        output.pooling_weights[
            1
        ],
        torch.zeros_like(
            output.pooling_weights[
                1
            ]
        ),
    )


def test_last_valid_pooling_uses_mask_not_storage_direction() -> None:
    history = _history(
        lengths=(
            2,
            0,
            4,
        ),
        padding_direction=TemporalPaddingDirection.LEFT,
        suffix="last-valid-left",
    )
    _, _, encoding = _identity_encoding(
        history
    )

    pooler = build_urban_temporal_pooler(
        _last_valid_config(),
        sequence_dim=H,
    )
    assert isinstance(
        pooler,
        LastValidTemporalPooler,
    )

    output = pool_urban_sequence(
        pooler,
        encoding,
    )
    assert isinstance(
        output,
        TemporalPoolingOutput,
    )

    expected = torch.zeros(
        N,
        H,
        dtype=history.history.dtype,
        device=history.history.device,
    )

    for node_index in range(
        N
    ):
        valid_slots = torch.nonzero(
            history.timestep_mask[
                node_index
            ],
            as_tuple=False,
        ).flatten()

        if valid_slots.numel() > 0:
            expected[
                node_index
            ] = history.history[
                node_index,
                int(
                    valid_slots[
                        -1
                    ].item()
                ),
            ]

    assert torch.equal(
        output.pooled_memory,
        expected,
    )


def test_phase8_concat_attention_retains_run_and_expands_width() -> None:
    history = _history(
        lengths=(
            2,
            0,
            4,
        ),
        suffix="attention-concat",
    )
    _, _, encoding = _identity_encoding(
        history
    )

    config = _concat_attention_config()
    pooler = build_urban_temporal_pooler(
        config,
        sequence_dim=H,
    )
    assert isinstance(
        pooler,
        TemporalAttentionPooler,
    )
    pooler.eval()

    hook_outputs: list[object] = []
    handle = pooler.register_forward_hook(
        lambda _module, _inputs, output: (
            hook_outputs.append(
                output
            )
        )
    )

    try:
        run = apply_urban_temporal_pooling_policy(
            pooler,
            encoding,
            extra_architecture_metadata={
                "phase9_test": "concat",
            },
            extra_lineage_metadata={
                "phase9_case": "mixed_zero_history",
            },
        )
    finally:
        handle.remove()

    assert len(
        hook_outputs
    ) == 1
    assert run.temporal_attention_run is hook_outputs[0]
    assert (
        run.temporal_attention_run.public_output
        is run.public_output
    )
    assert (
        run.temporal_attention_run.source_encoding
        is encoding
    )
    assert run.source_encoding is encoding
    assert run.retains_temporal_attention_run

    output = run.public_output
    assert isinstance(
        output,
        TemporalPoolingOutput,
    )
    assert output.source_encoding is encoding
    assert output.output_dim == 2 * H
    assert tuple(
        output.pooled_memory.shape
    ) == (
        N,
        2 * H,
    )
    assert tuple(
        output.pooling_weights.shape
    ) == (
        N,
        2,
        T,
    )
    assert torch.equal(
        output.pooled_memory[
            1
        ],
        torch.zeros_like(
            output.pooled_memory[
                1
            ]
        ),
    )
    assert torch.equal(
        output.pooling_weights[
            1
        ],
        torch.zeros_like(
            output.pooling_weights[
                1
            ]
        ),
    )
    _assert_finite(
        output.pooled_memory
    )
    _assert_finite(
        output.pooling_weights
    )


@pytest.mark.parametrize(
    "pooler_factory",
    (
        pytest.param(
            lambda: None,
            id="none",
        ),
        pytest.param(
            lambda: build_urban_temporal_pooler(
                _masked_mean_config(),
                sequence_dim=H,
            ),
            id="deterministic",
        ),
    ),
)
def test_phase8_metadata_is_not_silently_ignored(
    pooler_factory: Callable[[], object],
) -> None:
    history = _history(
        suffix="metadata-rejection"
    )
    _, _, encoding = _identity_encoding(
        history
    )
    pooler = pooler_factory()

    with pytest.raises(
        ValueError,
        match="TemporalAttentionPooler|Phase 8",
    ):
        apply_urban_temporal_pooling_policy(
            pooler,
            encoding,
            extra_architecture_metadata={
                "should_not": "be_ignored",
            },
        )


@pytest.mark.parametrize(
    "config",
    (
        pytest.param(
            _masked_mean_config(),
            id="masked-mean",
        ),
        pytest.param(
            _uniform_attention_config(),
            id="uniform-attention",
        ),
    ),
)
def test_all_zero_history_pooling_is_exact_zero(
    config: TemporalPoolingConfig | TemporalAttentionConfig,
) -> None:
    history = _history(
        lengths=(
            0,
            0,
            0,
        ),
        suffix=f"all-zero-{type(config).__name__}",
    )
    _, _, encoding = _identity_encoding(
        history
    )

    assert torch.equal(
        encoding.encoded_sequence,
        torch.zeros_like(
            encoding.encoded_sequence
        ),
    )

    pooler = build_urban_temporal_pooler(
        config,
        sequence_dim=H,
    )
    run = apply_urban_temporal_pooling_policy(
        pooler,
        encoding,
    )
    assert run.public_output is not None

    assert torch.equal(
        run.public_output.pooled_memory,
        torch.zeros_like(
            run.public_output.pooled_memory
        ),
    )
    assert torch.equal(
        run.public_output.pooling_weights,
        torch.zeros_like(
            run.public_output.pooling_weights
        ),
    )


# =============================================================================
# Output assembly: direct shared-contract assembly
# =============================================================================


def test_direct_sequence_only_assembly_preserves_sequence_and_lineage() -> None:
    history = _history(
        suffix="assemble-sequence-only"
    )
    _, _, encoding = _identity_encoding(
        history
    )

    memory = assemble_urban_memory(
        encoding
    )

    assert isinstance(
        memory,
        UrbanMemory,
    )
    assert memory.sequence_encoding is encoding
    assert memory.temporal_pooling is None
    assert memory.assembly_policy == (
        UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
    )
    assert not memory.has_generic_pooled_memory
    assert not memory.has_temporal_pooling
    assert memory.generic_pooled_memory is None
    assert memory.temporal_pooling_weights is None




    provenance = memory.computation_provenance

    assert provenance.parameter_snapshot is None
    assert (
        provenance.architecture.component_name
        == URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_NAME
    )
    assert (
        provenance.architecture.component_kind
        == URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_KIND
    )
    assert (
        provenance.lineage.source_lineage_fingerprints
        == (
            encoding.lineage_fingerprint(),
        )
    )
    assert (
        provenance.lineage.node_axis_fingerprint
        == encoding.node_axis.fingerprint()
    )
    assert (
        provenance.lineage.temporal_axis_fingerprint
        == encoding.temporal_alignment_fingerprint()
    )
    assert (
        provenance.lineage.feature_axis_fingerprint
        == encoding.feature_axis.fingerprint()
    )


def test_direct_pooled_assembly_preserves_exact_objects_and_config_hash() -> None:
    history = _history(
        lengths=(
            2,
            0,
            4,
        ),
        suffix="assemble-pooled",
    )
    encoder_config = _identity_config()
    pooling_config = _masked_mean_config()

    encoder = build_urban_sequence_encoder(
        encoder_config
    )
    encoder_run = encode_urban_history_with_dispatch(
        encoder,
        history,
    )
    encoding = encoder_run.public_output

    pooler = build_urban_temporal_pooler(
        pooling_config,
        sequence_dim=H,
    )
    pooling_run = apply_urban_temporal_pooling_policy(
        pooler,
        encoding,
    )
    pooling = pooling_run.public_output
    assert pooling is not None

    config = UrbanMemoryConfig(
        history_inputs=HistoryInputConfig(
            zero_length_policy=(
                HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            ),
        ),
        sequence_encoder=encoder_config,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy
            .SEQUENCE_WITH_GENERIC_POOLING
        ),
        temporal_pooling=pooling_config,
    )

    memory = assemble_urban_memory(
        encoding,
        pooling,
        config=config,
    )

    assert memory.sequence_encoding is encoding
    assert memory.temporal_pooling is pooling
    assert (
        memory.temporal_pooling.source_encoding
        is memory.sequence_encoding
    )
    assert memory.generic_pooled_memory is pooling.pooled_memory
    assert (
        memory.temporal_pooling_weights
        is pooling.pooling_weights
    )
    assert memory.has_generic_pooled_memory
    assert memory.has_temporal_pooling

    provenance = memory.computation_provenance

    assert (
        provenance.architecture.configuration_fingerprint
        == config.config_hash()
    )
    assert (
        provenance.lineage.configuration_fingerprint
        == config.config_hash()
    )
    assert (
        provenance.lineage.source_lineage_fingerprints
        == (
            encoding.lineage_fingerprint(),
            pooling.lineage_fingerprint(),
        )
    )
    assert provenance.parameter_snapshot is None

    metadata = provenance.architecture.architecture_metadata
    assert metadata["sequence_dim"] == H
    assert metadata["generic_memory_dim"] == H
    assert metadata["has_generic_pooling"] is True
    assert (
        metadata["assembly_policy"]
        == (
            UrbanMemoryAssemblyPolicy
            .SEQUENCE_WITH_GENERIC_POOLING
            .value
        )
    )


def test_assembly_policy_resolution_matches_pooling_presence() -> None:
    history = _history(
        suffix="assembly-policy"
    )
    _, _, encoding = _identity_encoding(
        history
    )
    pooler = build_urban_temporal_pooler(
        _masked_mean_config(),
        sequence_dim=H,
    )
    pooling = pool_urban_sequence(
        pooler,
        encoding,
    )
    assert pooling is not None

    assert infer_urban_memory_assembly_policy(
        None
    ) == UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY

    assert infer_urban_memory_assembly_policy(
        pooling
    ) == (
        UrbanMemoryAssemblyPolicy
        .SEQUENCE_WITH_GENERIC_POOLING
    )

    assert resolve_urban_memory_assembly_policy(
        temporal_pooling=None,
    ) == UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY

    with pytest.raises(
        ValueError,
        match="does not match",
    ):
        resolve_urban_memory_assembly_policy(
            temporal_pooling=pooling,
            assembly_policy=(
                UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
            ),
        )


def test_assembly_rejects_pooling_from_different_sequence_object() -> None:
    first_history = _history(
        suffix="mismatch-first"
    )
    second_history = _history(
        suffix="mismatch-second"
    )

    _, _, first_encoding = _identity_encoding(
        first_history
    )
    _, _, second_encoding = _identity_encoding(
        second_history
    )

    pooler = build_urban_temporal_pooler(
        _masked_mean_config(),
        sequence_dim=H,
    )
    first_pooling = pool_urban_sequence(
        pooler,
        first_encoding,
    )
    assert first_pooling is not None

    with pytest.raises(
        ValueError,
        match="exact same",
    ):
        validate_urban_memory_assembly_inputs(
            second_encoding,
            first_pooling,
        )

    with pytest.raises(
        ValueError,
        match="exact same",
    ):
        assemble_urban_memory(
            second_encoding,
            first_pooling,
        )


def test_assembly_provenance_fingerprints_are_stable_and_policy_sensitive() -> None:
    sequence_only_first = (
        urban_memory_assembly_configuration_fingerprint(
            assembly_policy=(
                UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
            ),
            sequence_dim=H,
            generic_memory_dim=None,
        )
    )
    sequence_only_second = (
        urban_memory_assembly_configuration_fingerprint(
            assembly_policy=(
                UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
            ),
            sequence_dim=H,
            generic_memory_dim=None,
        )
    )
    pooled = urban_memory_assembly_configuration_fingerprint(
        assembly_policy=(
            UrbanMemoryAssemblyPolicy
            .SEQUENCE_WITH_GENERIC_POOLING
        ),
        sequence_dim=H,
        generic_memory_dim=H,
    )

    assert sequence_only_first == sequence_only_second
    assert sequence_only_first != pooled

    architecture_first = (
        urban_memory_assembly_architecture_fingerprint(
            assembly_policy=(
                UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
            ),
            sequence_dim=H,
            generic_memory_dim=None,
        )
    )
    architecture_second = (
        urban_memory_assembly_architecture_fingerprint(
            assembly_policy=(
                UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
            ),
            sequence_dim=H,
            generic_memory_dim=None,
        )
    )

    assert architecture_first == architecture_second


def test_assembly_extra_metadata_cannot_override_canonical_keys() -> None:
    history = _history(
        suffix="metadata-collision"
    )
    _, _, encoding = _identity_encoding(
        history
    )

    with pytest.raises(
        ValueError,
        match="must not override",
    ):
        assemble_urban_memory(
            encoding,
            extra_architecture_metadata={
                "sequence_dim": 999,
            },
        )

    with pytest.raises(
        TypeError,
        match="must not contain tensors",
    ):
        assemble_urban_memory(
            encoding,
            extra_lineage_metadata={
                "bad_tensor": torch.tensor(
                    1.0
                ),
            },
        )


# =============================================================================
# Output assembly from completed Phase 9 component runs
# =============================================================================


def test_run_based_assembly_retains_all_exact_completed_runs() -> None:
    history = _history(
        lengths=(
            2,
            0,
            4,
        ),
        suffix="run-based-assembly",
    )

    encoder_config = _transformer_config()
    pooling_config = _concat_attention_config()

    encoder = build_urban_sequence_encoder(
        encoder_config
    )
    encoder.eval()
    encoder_run = encode_urban_history_with_dispatch(
        encoder,
        history,
        transformer_trace_policy=(
            TransformerTracePolicy.SUMMARY
        ),
    )

    pooler = build_urban_temporal_pooler(
        pooling_config,
        sequence_dim=H,
    )
    assert pooler is not None
    pooler.eval()

    pooling_run = apply_urban_temporal_pooling_policy(
        pooler,
        encoder_run.public_output,
    )

    config = UrbanMemoryConfig(
        history_inputs=HistoryInputConfig(
            zero_length_policy=(
                HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            ),
        ),
        sequence_encoder=encoder_config,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy
            .SEQUENCE_WITH_GENERIC_POOLING
        ),
        temporal_pooling=pooling_config,
    )

    assembly_run = assemble_urban_memory_from_runs(
        encoder_run,
        pooling_run,
        config=config,
    )

    assert isinstance(
        assembly_run,
        UrbanMemoryAssemblyRun,
    )
    assert assembly_run.encoder_run is encoder_run
    assert assembly_run.pooling_run is pooling_run
    assert (
        assembly_run.sequence_encoding
        is encoder_run.public_output
    )
    assert (
        assembly_run.temporal_pooling
        is pooling_run.public_output
    )
    assert (
        assembly_run.public_output.sequence_encoding
        is encoder_run.public_output
    )
    assert (
        assembly_run.public_output.temporal_pooling
        is pooling_run.public_output
    )
    assert assembly_run.has_generic_pooling
    assert assembly_run.pooled_memory is (
        pooling_run.public_output.pooled_memory
    )
    assert assembly_run.pooling_weights is (
        pooling_run.public_output.pooling_weights
    )

    architecture_metadata = (
        assembly_run
        .public_output
        .computation_provenance
        .architecture
        .architecture_metadata
    )
    assert architecture_metadata[
        "encoder_implementation_kind"
    ] == UrbanSequenceEncoderImplementationKind.TRANSFORMER.value
    assert architecture_metadata[
        "pooling_implementation_kind"
    ] == (
        UrbanTemporalPoolingImplementationKind
        .TEMPORAL_ATTENTION
        .value
    )

    lineage_metadata = (
        assembly_run
        .public_output
        .computation_provenance
        .lineage
        .lineage_metadata
    )
    assert lineage_metadata[
        "transformer_run_retained"
    ] is True
    assert lineage_metadata[
        "temporal_attention_run_retained"
    ] is True


def test_run_based_assembly_detects_exact_encoder_config_mismatch() -> None:
    history = _history(
        suffix="exact-config-mismatch"
    )

    identity_encoder = build_urban_sequence_encoder(
        _identity_config()
    )
    encoder_run = encode_urban_history_with_dispatch(
        identity_encoder,
        history,
    )
    pooling_run = apply_urban_temporal_pooling_policy(
        None,
        encoder_run.public_output,
    )

    linear_sequence_only_config = UrbanMemoryConfig(
        sequence_encoder=_linear_config(),
        assembly_policy=(
            UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        ),
        temporal_pooling=None,
    )

    # Identity and linear projection deliberately share the broad schema kind,
    # so the richer dispatch run must provide the exact mismatch detection.
    assert (
        encoder_run.public_output.encoder_kind
        == linear_sequence_only_config.sequence_encoder.encoder_kind
        == TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
    )

    with pytest.raises(
        ValueError,
        match="exact implementation",
    ):
        assemble_urban_memory_from_runs(
            encoder_run,
            pooling_run,
            config=linear_sequence_only_config,
        )


def test_config_output_validation_rejects_wrong_pooling_kind() -> None:
    history = _history(
        suffix="wrong-pooling-kind"
    )
    encoder_config = _identity_config()
    encoder = build_urban_sequence_encoder(
        encoder_config
    )
    encoding = encode_urban_history(
        encoder,
        history,
    )

    mean_pooler = build_urban_temporal_pooler(
        _masked_mean_config(),
        sequence_dim=H,
    )
    mean_output = pool_urban_sequence(
        mean_pooler,
        encoding,
    )
    assert mean_output is not None

    last_valid_config = _last_valid_config()
    config = UrbanMemoryConfig(
        sequence_encoder=encoder_config,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy
            .SEQUENCE_WITH_GENERIC_POOLING
        ),
        temporal_pooling=last_valid_config,
    )

    with pytest.raises(
        ValueError,
        match="pooling_kind",
    ):
        validate_urban_memory_config_outputs(
            config,
            encoding,
            mean_output,
        )


def test_direct_provenance_builder_matches_urban_memory_requirements() -> None:
    history = _history(
        suffix="direct-provenance"
    )
    _, _, encoding = _identity_encoding(
        history
    )

    provenance = build_urban_memory_computation_provenance(
        encoding,
        None,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        ),
    )

    memory = UrbanMemory(
        sequence_encoding=encoding,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        ),
        computation_provenance=provenance,
        temporal_pooling=None,
    )

    assert memory.computation_provenance is provenance
    assert memory.sequence_encoding is encoding


# =============================================================================
# Gradient, dtype, and device integration at component boundaries
# =============================================================================


def test_gradient_flows_only_through_valid_history_slots() -> None:
    history = _history(
        lengths=(
            2,
            3,
            4,
        ),
        requires_grad=True,
        suffix="gradient",
    )

    encoder = build_urban_sequence_encoder(
        _identity_config()
    )
    encoder_run = encode_urban_history_with_dispatch(
        encoder,
        history,
    )

    pooler = build_urban_temporal_pooler(
        _masked_mean_config(),
        sequence_dim=H,
    )
    pooling_run = apply_urban_temporal_pooling_policy(
        pooler,
        encoder_run.public_output,
    )
    assert pooling_run.public_output is not None

    memory = assemble_urban_memory_from_runs(
        encoder_run,
        pooling_run,
    ).public_output

    assert memory.generic_pooled_memory is not None

    loss = memory.generic_pooled_memory.sum()
    loss.backward()

    gradient = history.history.grad
    assert gradient is not None
    _assert_finite(
        gradient
    )


    valid_gradient = gradient.masked_select(
        history
        .timestep_mask
        .unsqueeze(
            -1
        )
        .expand_as(
            gradient
        )
    )
    padded_gradient = gradient.masked_select(
        (
            ~history.timestep_mask
        )
        .unsqueeze(
            -1
        )
        .expand_as(
            gradient
        )
    )

    assert bool(
        (
            valid_gradient
            != 0
        ).all().item()
    )
    assert torch.equal(
        padded_gradient,
        torch.zeros_like(
            padded_gradient
        ),
    )


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_representative_component_pipeline_preserves_dtype(
    dtype: torch.dtype,
) -> None:
    history = _history(
        dtype=dtype,
        suffix=f"dtype-{dtype}",
    )

    encoder = build_urban_sequence_encoder(
        _linear_config()
    ).to(
        dtype=dtype
    )
    encoder.eval()

    encoder_run = encode_urban_history_with_dispatch(
        encoder,
        history,
    )

    pooler = build_urban_temporal_pooler(
        _uniform_attention_config(),
        sequence_dim=H,
    )
    assert pooler is not None
    pooler = pooler.to(
        dtype=dtype
    )
    pooler.eval()

    pooling_run = apply_urban_temporal_pooling_policy(
        pooler,
        encoder_run.public_output,
    )
    assembly_run = assemble_urban_memory_from_runs(
        encoder_run,
        pooling_run,
    )

    assert assembly_run.sequence_encoding.dtype == dtype
    assert assembly_run.temporal_pooling is not None
    assert assembly_run.temporal_pooling.dtype == dtype
    assert assembly_run.pooled_memory.dtype == dtype


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_cuda_component_pipeline_preserves_device_and_identity() -> None:
    device = torch.device(
        "cuda"
    )
    history = _history(
        lengths=(
            2,
            0,
            4,
        ),
        device=device,
        suffix="cuda",
    )

    encoder = build_urban_sequence_encoder(
        _temporal_mlp_config()
    ).to(
        device=device
    )
    encoder.eval()

    encoder_run = encode_urban_history_with_dispatch(
        encoder,
        history,
    )

    pooler = build_urban_temporal_pooler(
        _concat_attention_config(),
        sequence_dim=H,
    )
    assert pooler is not None
    pooler = pooler.to(
        device=device
    )
    pooler.eval()

    pooling_run = apply_urban_temporal_pooling_policy(
        pooler,
        encoder_run.public_output,
    )
    assembly_run = assemble_urban_memory_from_runs(
        encoder_run,
        pooling_run,
    )

    expected_device = history.device

    assert (
        assembly_run.sequence_encoding.device
        == expected_device
    )
    assert assembly_run.temporal_pooling is not None
    assert (
        assembly_run.temporal_pooling.device
        == expected_device
    )
    assert assembly_run.pooled_memory is not None
    assert (
        assembly_run.pooled_memory.device
        == expected_device
    )
    assert (
        assembly_run.temporal_pooling.source_encoding
        is assembly_run.sequence_encoding
    )


# =============================================================================
# Small contract sanity checks
# =============================================================================


def test_expected_schema_pooling_kind_handles_uniform_attention_explicitly() -> None:
    assert expected_schema_pooling_kind(
        None
    ) is None

    assert expected_schema_pooling_kind(
        _masked_mean_config()
    ) == TemporalPoolingKind.MASKED_MEAN

    assert expected_schema_pooling_kind(
        _last_valid_config()
    ) == TemporalPoolingKind.LAST_VALID

    # Uniform Phase 8 attention is mathematically masked mean while retaining
    # exact implementation identity as temporal_attention.
    assert expected_schema_pooling_kind(
        _uniform_attention_config()
    ) == TemporalPoolingKind.MASKED_MEAN


def test_invalid_public_input_types_fail_at_component_boundaries() -> None:
    with pytest.raises(
        TypeError,
        match="TemporalSequenceEncoderConfig",
    ):
        build_urban_sequence_encoder(
            object()
        )

    with pytest.raises(
        TypeError,
        match="TemporalPoolingConfig",
    ):
        build_urban_temporal_pooler(
            object(),
            sequence_dim=H,
        )

    with pytest.raises(
        TypeError,
        match="TemporalSequenceEncoding",
    ):
        assemble_urban_memory(
            object()
        )
