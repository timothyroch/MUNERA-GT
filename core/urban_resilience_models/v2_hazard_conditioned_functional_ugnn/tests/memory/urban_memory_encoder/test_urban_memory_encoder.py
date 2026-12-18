"""
End-to-end tests for the complete Phase 9 urban-memory encoder facade.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    urban_memory_encoder/
                        test_urban_memory_encoder.py

Scope
-----
This suite tests the public ``UrbanMemoryEncoder`` orchestration boundary:

    HistoricalSequenceInputs
        -> selected sequence encoder
        -> optional generic temporal pooling
        -> UrbanMemory

The lower-level dispatch, pooling-policy, and output-assembly contracts are
tested separately in ``test_urban_memory_components.py``. This file focuses on
integration properties that can fail only when those pieces are composed:

- representative coverage of every sequence-encoder family;
- sequence-only and pooled output assembly;
- deterministic and Phase 8 temporal-attention pooling;
- exact object identity through the complete path;
- rich run retention without stage re-execution;
- facade and child forward-hook behavior;
- train/eval propagation and mixed-state rejection;
- complete parameter/state-dict registration;
- autograd through both encoder and pooler;
- source/config validation;
- all-zero-history behavior;
- dtype and device propagation;
- public builders, predicates, helpers, and aliases.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch import nn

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
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_coordinates import (
    RelativeTemporalCoordinates,
    TemporalPaddingDirection,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_pooling import (
    TemporalPoolingHeadReduction,
    TemporalPoolingKind,
    TemporalPoolingZeroHistoryPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.urban_memory import (
    UrbanMemory,
    UrbanMemoryAssemblyPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder import (
    TransformerTracePolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.encoder_dispatch import (
    UrbanSequenceEncoderFamily,
    UrbanSequenceEncoderImplementationKind,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.output_assembly import (
    UrbanMemoryAssemblyRun,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.pooling_policy import (
    UrbanTemporalPoolingFamily,
    UrbanTemporalPoolingImplementationKind,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.urban_memory_encoder import (
    URBAN_MEMORY_ENCODER_EXECUTION_PIPELINE,
    URBAN_MEMORY_ENCODER_TYPES,
    UrbanMemoryEncoder,
    UrbanMemorySequenceEncoder,
    build_memory_encoder,
    build_urban_memory_encoder,
    encode_history,
    encode_history_with_run,
    encode_memory,
    encode_memory_with_run,
    encode_urban_memory,
    encode_urban_memory_with_run,
    is_urban_memory_encoder,
    validate_urban_memory_encoder_config_module,
    validate_urban_memory_source_history,
)


N = 3
T = 5
D = 4
H = 4


# =============================================================================
# Source-history factory
# =============================================================================


def _history(
    *,
    lengths: tuple[int, ...] = (
        3,
        4,
        5,
    ),
    feature_dim: int = D,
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
            f"lengths must contain {N} values."
        )

    if any(
        length < 0 or length > T
        for length in lengths
    ):
        raise ValueError(
            f"Each length must lie in [0, {T}]."
        )

    if feature_dim <= 0:
        raise ValueError(
            "feature_dim must be positive."
        )

    device = torch.device(
        device
    )

    values = torch.zeros(
        N,
        T,
        feature_dim,
        dtype=dtype,
        device=device,
    )
    mask = torch.zeros(
        N,
        T,
        dtype=torch.bool,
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
                    "padding_direction='none' requires full-length histories."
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

            values[
                node_index,
                storage_index,
            ] = (
                torch.arange(
                    feature_dim,
                    dtype=dtype,
                    device=device,
                )
                + 1.0
                + 100.0 * node_index
                + 10.0 * logical_index
            )

            coordinates[
                node_index,
                storage_index,
            ] = float(
                logical_index - length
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
                f"phase9-facade-node-axis-{suffix}"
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
                f"phase9-facade-feature-axis-{suffix}"
            ),
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="phase9-facade-panel",
            source_kind="historical-node-sequence",
            source_fingerprint=(
                f"phase9-facade-source-{suffix}"
            ),
            preprocessing_fingerprint=(
                f"phase9-facade-preprocessing-{suffix}"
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
    observed = values.masked_select(
        invalid
    )

    assert torch.equal(
        observed,
        torch.zeros_like(
            observed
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
# Sequence-encoder configurations
# =============================================================================


def _identity_sequence_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig.identity(
        input_dim=D
    )


def _linear_sequence_config() -> TemporalSequenceEncoderConfig:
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


def _mlp_sequence_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig.temporal_mlp(
        input_dim=D,
        hidden_dim=7,
        output_dim=H,
        num_hidden_layers=2,
        dropout=0.0,
    )


def _gru_sequence_config() -> TemporalSequenceEncoderConfig:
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


def _lstm_sequence_config() -> TemporalSequenceEncoderConfig:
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


def _transformer_sequence_config() -> TemporalSequenceEncoderConfig:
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


# =============================================================================
# Pooling configurations
# =============================================================================


def _masked_mean_pooling_config(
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


def _last_valid_pooling_config(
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


def _global_attention_config(
    *,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalAttentionConfig:
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=(
            TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
        ),
        num_heads=2,
        head_reduction=TemporalPoolingHeadReduction.MEAN,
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


# =============================================================================
# Complete facade configuration factories
# =============================================================================


def _sequence_only_config(
    sequence_encoder: TemporalSequenceEncoderConfig,
    *,
    allow_zero_history: bool = False,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
) -> UrbanMemoryConfig:
    return UrbanMemoryConfig(
        history_inputs=HistoryInputConfig(
            padding_direction=padding_direction,
            zero_length_policy=(
                HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
                if allow_zero_history
                else HistoryZeroLengthPolicy.ERROR
            ),
        ),
        sequence_encoder=sequence_encoder,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        ),
        temporal_pooling=None,
    )


def _pooled_config(
    sequence_encoder: TemporalSequenceEncoderConfig,
    pooling: (
        TemporalPoolingConfig
        | TemporalAttentionConfig
    ),
    *,
    allow_zero_history: bool = False,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
) -> UrbanMemoryConfig:
    return UrbanMemoryConfig(
        history_inputs=HistoryInputConfig(
            padding_direction=padding_direction,
            zero_length_policy=(
                HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
                if allow_zero_history
                else HistoryZeroLengthPolicy.ERROR
            ),
        ),
        sequence_encoder=sequence_encoder,
        assembly_policy=(
            UrbanMemoryAssemblyPolicy
            .SEQUENCE_WITH_GENERIC_POOLING
        ),
        temporal_pooling=pooling,
    )


ConfigFactory = Callable[
    [],
    UrbanMemoryConfig,
]


INTEGRATION_CASES = (
    pytest.param(
        lambda: _sequence_only_config(
            _identity_sequence_config()
        ),
        UrbanSequenceEncoderImplementationKind.IDENTITY,
        UrbanSequenceEncoderFamily.BASELINE,
        UrbanTemporalPoolingImplementationKind.NONE,
        UrbanTemporalPoolingFamily.NONE,
        H,
        None,
        id="identity-sequence-only",
    ),
    pytest.param(
        lambda: _pooled_config(
            _linear_sequence_config(),
            _masked_mean_pooling_config(),
        ),
        UrbanSequenceEncoderImplementationKind.LINEAR_PROJECTION,
        UrbanSequenceEncoderFamily.BASELINE,
        UrbanTemporalPoolingImplementationKind.MASKED_MEAN,
        UrbanTemporalPoolingFamily.DETERMINISTIC_BASELINE,
        H,
        H,
        id="linear-masked-mean",
    ),
    pytest.param(
        lambda: _pooled_config(
            _mlp_sequence_config(),
            _last_valid_pooling_config(),
        ),
        UrbanSequenceEncoderImplementationKind.TEMPORAL_MLP,
        UrbanSequenceEncoderFamily.BASELINE,
        UrbanTemporalPoolingImplementationKind.LAST_VALID,
        UrbanTemporalPoolingFamily.DETERMINISTIC_BASELINE,
        H,
        H,
        id="mlp-last-valid",
    ),
    pytest.param(
        lambda: _pooled_config(
            _gru_sequence_config(),
            _uniform_attention_config(),
        ),
        UrbanSequenceEncoderImplementationKind.GRU,
        UrbanSequenceEncoderFamily.RECURRENT,
        UrbanTemporalPoolingImplementationKind.TEMPORAL_ATTENTION,
        UrbanTemporalPoolingFamily.TEMPORAL_ATTENTION,
        H,
        H,
        id="gru-uniform-attention",
    ),
    pytest.param(
        lambda: _pooled_config(
            _lstm_sequence_config(),
            _concat_attention_config(),
        ),
        UrbanSequenceEncoderImplementationKind.LSTM,
        UrbanSequenceEncoderFamily.RECURRENT,
        UrbanTemporalPoolingImplementationKind.TEMPORAL_ATTENTION,
        UrbanTemporalPoolingFamily.TEMPORAL_ATTENTION,
        H,
        2 * H,
        id="lstm-concat-attention",
    ),
    pytest.param(
        lambda: _sequence_only_config(
            _transformer_sequence_config()
        ),
        UrbanSequenceEncoderImplementationKind.TRANSFORMER,
        UrbanSequenceEncoderFamily.TRANSFORMER,
        UrbanTemporalPoolingImplementationKind.NONE,
        UrbanTemporalPoolingFamily.NONE,
        H,
        None,
        id="transformer-sequence-only",
    ),
    pytest.param(
        lambda: _pooled_config(
            _transformer_sequence_config(),
            _global_attention_config(),
        ),
        UrbanSequenceEncoderImplementationKind.TRANSFORMER,
        UrbanSequenceEncoderFamily.TRANSFORMER,
        UrbanTemporalPoolingImplementationKind.TEMPORAL_ATTENTION,
        UrbanTemporalPoolingFamily.TEMPORAL_ATTENTION,
        H,
        H,
        id="transformer-global-attention",
    ),
)


# =============================================================================
# Construction and architecture inspection
# =============================================================================


def test_execution_pipeline_order_is_exact() -> None:
    assert URBAN_MEMORY_ENCODER_EXECUTION_PIPELINE == (
        "source_and_module_validation",
        "sequence_encoder_dispatch",
        "optional_generic_pooling_policy",
        "urban_memory_output_assembly",
    )


def test_builder_returns_fresh_registered_facades() -> None:
    config = _pooled_config(
        _mlp_sequence_config(),
        _global_attention_config(),
    )

    first = build_urban_memory_encoder(
        config
    )
    second = build_urban_memory_encoder(
        config
    )

    assert isinstance(
        first,
        UrbanMemoryEncoder,
    )
    assert isinstance(
        second,
        UrbanMemoryEncoder,
    )
    assert first is not second
    assert first.sequence_encoder is not second.sequence_encoder
    assert first.temporal_pooler is not second.temporal_pooler
    assert is_urban_memory_encoder(
        first
    )
    assert isinstance(
        first,
        URBAN_MEMORY_ENCODER_TYPES,
    )

    validate_urban_memory_encoder_config_module(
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
        "expected_encoder_kind",
        "expected_encoder_family",
        "expected_pooling_kind",
        "expected_pooling_family",
        "expected_sequence_dim",
        "expected_generic_dim",
    ),
    INTEGRATION_CASES,
)
def test_complete_facade_matrix(
    config_factory: ConfigFactory,
    expected_encoder_kind: (
        UrbanSequenceEncoderImplementationKind
    ),
    expected_encoder_family: UrbanSequenceEncoderFamily,
    expected_pooling_kind: (
        UrbanTemporalPoolingImplementationKind
    ),
    expected_pooling_family: UrbanTemporalPoolingFamily,
    expected_sequence_dim: int,
    expected_generic_dim: int | None,
) -> None:
    config = config_factory()
    encoder = UrbanMemoryEncoder(
        config
    )
    encoder.eval()

    history = _history(
        suffix=(
            f"{expected_encoder_kind.value}-"
            f"{expected_pooling_kind.value}"
        )
    )

    memory = encoder(
        history
    )

    assert isinstance(
        memory,
        UrbanMemory,
    )
    assert memory.sequence_encoding.source_history is history
    assert memory.sequence_encoding.node_axis is history.node_axis
    assert torch.equal(
        memory.sequence_encoding.timestep_mask,
        history.timestep_mask,
    )
    assert tuple(
        memory.encoded_sequence.shape
    ) == (
        N,
        T,
        expected_sequence_dim,
    )
    _assert_exact_zero_padding(
        memory.encoded_sequence,
        history.timestep_mask,
    )
    _assert_finite(
        memory.encoded_sequence
    )

    assert (
        encoder.encoder_implementation_kind
        == expected_encoder_kind
    )
    assert encoder.encoder_family == expected_encoder_family
    assert (
        encoder.pooling_implementation_kind
        == expected_pooling_kind
    )
    assert encoder.pooling_family == expected_pooling_family

    assert encoder.input_dim == D
    assert encoder.sequence_dim == expected_sequence_dim
    assert encoder.generic_memory_dim == expected_generic_dim
    assert encoder.output_dim == (
        expected_sequence_dim
        if expected_generic_dim is None
        else expected_generic_dim
    )
    assert encoder.has_generic_pooling is (
        expected_generic_dim is not None
    )

    if expected_generic_dim is None:
        assert memory.temporal_pooling is None
        assert not memory.has_temporal_pooling
        assert not memory.has_generic_pooled_memory
        assert memory.generic_pooled_memory is None
        assert memory.temporal_pooling_weights is None
        assert memory.assembly_policy == (
            UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        )
    else:
        assert memory.temporal_pooling is not None
        assert (
            memory.temporal_pooling.source_encoding
            is memory.sequence_encoding
        )
        assert memory.has_temporal_pooling
        assert memory.has_generic_pooled_memory
        assert memory.generic_pooled_memory is (
            memory.temporal_pooling.pooled_memory
        )
        assert memory.temporal_pooling_weights is (
            memory.temporal_pooling.pooling_weights
        )
        assert tuple(
            memory.generic_pooled_memory.shape
        ) == (
            N,
            expected_generic_dim,
        )
        _assert_finite(
            memory.generic_pooled_memory
        )
        _assert_finite(
            memory.temporal_pooling_weights
        )
        assert memory.assembly_policy == (
            UrbanMemoryAssemblyPolicy
            .SEQUENCE_WITH_GENERIC_POOLING
        )

    provenance = memory.computation_provenance
    assert (
        provenance.architecture.configuration_fingerprint
        == config.config_hash()
    )
    assert (
        provenance.lineage.configuration_fingerprint
        == config.config_hash()
    )
    assert provenance.parameter_snapshot is None


# =============================================================================
# Rich run and exact execution retention
# =============================================================================


def test_transformer_attention_rich_run_retains_every_completed_stage() -> None:
    config = _pooled_config(
        _transformer_sequence_config(),
        _global_attention_config(),
    )
    encoder = UrbanMemoryEncoder(
        config
    )
    encoder.eval()

    history = _history(
        suffix="rich-transformer-attention"
    )

    run = encoder.encode_with_run(
        history,
        transformer_trace_policy=(
            TransformerTracePolicy.SUMMARY
        ),
        temporal_attention_extra_architecture_metadata={
            "attention_case": "global_query",
        },
        temporal_attention_extra_lineage_metadata={
            "attention_source": "phase9_facade_test",
        },
        assembly_extra_architecture_metadata={
            "experiment_label": "rich_run",
        },
        assembly_extra_lineage_metadata={
            "request_id": "phase9-rich-run",
        },
        memory_name="phase9_test_memory",
    )

    assert isinstance(
        run,
        UrbanMemoryAssemblyRun,
    )
    assert run.public_output.memory_name == "phase9_test_memory"

    assert run.encoder_run.transformer_run is not None
    assert (
        run.encoder_run.transformer_run.public_output
        is run.sequence_encoding
    )

    assert run.pooling_run.temporal_attention_run is not None
    assert (
        run.pooling_run.temporal_attention_run.public_output
        is run.temporal_pooling
    )
    assert (
        run.pooling_run.temporal_attention_run.source_encoding
        is run.sequence_encoding
    )

    assert (
        run.public_output.sequence_encoding
        is run.sequence_encoding
    )
    assert (
        run.public_output.temporal_pooling
        is run.temporal_pooling
    )

    architecture_metadata = (
        run
        .public_output
        .computation_provenance
        .architecture
        .architecture_metadata
    )
    lineage_metadata = (
        run
        .public_output
        .computation_provenance
        .lineage
        .lineage_metadata
    )

    assert architecture_metadata[
        "experiment_label"
    ] == "rich_run"
    assert architecture_metadata[
        "urban_memory_encoder_component_name"
    ] == "urban_memory_encoder"

    assert lineage_metadata[
        "request_id"
    ] == "phase9-rich-run"
    assert lineage_metadata[
        "urban_memory_encoder_single_pass"
    ] is True
    assert lineage_metadata[
        "sequence_stage_executed_once"
    ] is True
    assert lineage_metadata[
        "pooling_stage_executed_once"
    ] is True
    assert lineage_metadata[
        "assembly_stage_executed_once"
    ] is True
    assert lineage_metadata[
        "transformer_run_retained"
    ] is True
    assert lineage_metadata[
        "temporal_attention_run_retained"
    ] is True


def test_forward_executes_facade_and_each_child_exactly_once() -> None:
    config = _pooled_config(
        _mlp_sequence_config(),
        _masked_mean_pooling_config(),
    )
    encoder = UrbanMemoryEncoder(
        config
    )
    encoder.eval()

    history = _history(
        suffix="hook-count"
    )

    facade_outputs: list[object] = []
    sequence_outputs: list[object] = []
    pooling_outputs: list[object] = []

    handles = (
        encoder.register_forward_hook(
            lambda _module, _inputs, output: (
                facade_outputs.append(
                    output
                )
            )
        ),
        encoder.sequence_encoder.register_forward_hook(
            lambda _module, _inputs, output: (
                sequence_outputs.append(
                    output
                )
            )
        ),
        encoder.temporal_pooler.register_forward_hook(
            lambda _module, _inputs, output: (
                pooling_outputs.append(
                    output
                )
            )
        ),
    )

    try:
        memory = encoder(
            history
        )
    finally:
        for handle in handles:
            handle.remove()

    assert len(
        facade_outputs
    ) == 1
    assert len(
        sequence_outputs
    ) == 1
    assert len(
        pooling_outputs
    ) == 1

    assert facade_outputs[0] is memory
    assert (
        memory.sequence_encoding
        is sequence_outputs[0]
    )
    assert memory.temporal_pooling is pooling_outputs[0]


# =============================================================================
# PyTorch registration and training-state behavior
# =============================================================================


def test_state_dict_and_optimizer_include_both_registered_stages() -> None:
    config = _pooled_config(
        _mlp_sequence_config(),
        _global_attention_config(),
    )
    encoder = UrbanMemoryEncoder(
        config
    )

    state_keys = tuple(
        encoder.state_dict()
    )

    assert any(
        key.startswith(
            "sequence_encoder."
        )
        for key in state_keys
    )
    assert any(
        key.startswith(
            "temporal_pooler."
        )
        for key in state_keys
    )

    optimizer = torch.optim.Adam(
        encoder.parameters(),
        lr=1e-3,
    )

    optimizer_parameter_ids = {
        id(
            parameter
        )
        for group in optimizer.param_groups
        for parameter in group[
            "params"
        ]
    }
    facade_parameter_ids = {
        id(
            parameter
        )
        for parameter in encoder.parameters()
    }

    assert optimizer_parameter_ids == facade_parameter_ids


def test_train_and_eval_propagate_to_registered_children() -> None:
    encoder = UrbanMemoryEncoder(
        _pooled_config(
            _mlp_sequence_config(),
            _global_attention_config(),
        )
    )

    encoder.train()

    assert encoder.training
    assert encoder.sequence_encoder.training
    assert encoder.temporal_pooler is not None
    assert encoder.temporal_pooler.training

    encoder.eval()

    assert not encoder.training
    assert not encoder.sequence_encoder.training
    assert not encoder.temporal_pooler.training


def test_mixed_training_state_is_rejected_before_execution() -> None:
    encoder = UrbanMemoryEncoder(
        _pooled_config(
            _mlp_sequence_config(),
            _masked_mean_pooling_config(),
        )
    )
    encoder.eval()
    encoder.sequence_encoder.train()

    with pytest.raises(
        ValueError,
        match="train/eval state",
    ):
        encoder(
            _history(
                suffix="mixed-training-state"
            )
        )


# =============================================================================
# Autograd and numerical behavior
# =============================================================================


def test_gradients_reach_source_and_all_trainable_parameters() -> None:
    torch.manual_seed(
        27
    )

    encoder = UrbanMemoryEncoder(
        _pooled_config(
            _mlp_sequence_config(),
            _concat_attention_config(),
        )
    ).double()
    encoder.train()

    history = _history(
        dtype=torch.float64,
        requires_grad=True,
        suffix="gradient",
    )

    memory = encoder(
        history
    )
    assert memory.generic_pooled_memory is not None

    coefficients = torch.arange(
        1,
        memory.generic_pooled_memory.numel() + 1,
        dtype=memory.dtype,
        device=memory.device,
    ).reshape_as(
        memory.generic_pooled_memory
    )

    loss = (
        memory.generic_pooled_memory
        * coefficients
    ).sum()
    loss.backward()

    gradient = history.history.grad
    assert gradient is not None
    _assert_finite(
        gradient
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

    assert torch.equal(
        padded_gradient,
        torch.zeros_like(
            padded_gradient
        ),
    )
    assert int(
        torch.count_nonzero(
            valid_gradient
        ).item()
    ) > 0

    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
        assert bool(
            torch.isfinite(
                parameter.grad
            ).all().item()
        ), name


def test_all_zero_transformer_attention_pipeline_is_exact_zero() -> None:
    config = _pooled_config(
        _transformer_sequence_config(),
        _uniform_attention_config(
            zero_history_policy=(
                TemporalPoolingZeroHistoryPolicy.ZERO
            )
        ),
        allow_zero_history=True,
    )
    encoder = UrbanMemoryEncoder(
        config
    )
    encoder.eval()

    history = _history(
        lengths=(
            0,
            0,
            0,
        ),
        suffix="all-zero"
    )

    run = encoder.encode_with_run(
        history,
        transformer_trace_policy=(
            TransformerTracePolicy.SUMMARY
        ),
    )

    assert run.encoder_run.transformer_run is not None
    assert run.pooling_run.temporal_attention_run is not None

    assert torch.equal(
        run.sequence_encoding.encoded_sequence,
        torch.zeros_like(
            run.sequence_encoding.encoded_sequence
        ),
    )

    assert run.temporal_pooling is not None
    assert torch.equal(
        run.temporal_pooling.pooled_memory,
        torch.zeros_like(
            run.temporal_pooling.pooled_memory
        ),
    )
    assert torch.equal(
        run.temporal_pooling.pooling_weights,
        torch.zeros_like(
            run.temporal_pooling.pooling_weights
        ),
    )


# =============================================================================
# Source/config validation and defensive behavior
# =============================================================================


def test_source_feature_width_mismatch_is_rejected_by_facade() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config(
            _identity_sequence_config()
        )
    )

    history = _history(
        feature_dim=D + 1,
        suffix="wrong-feature-width",
    )

    with pytest.raises(
        ValueError,
        match="feature dimension",
    ):
        encoder(
            history
        )


def test_source_padding_direction_mismatch_is_rejected() -> None:
    config = _sequence_only_config(
        _identity_sequence_config(),
        padding_direction=TemporalPaddingDirection.RIGHT,
    )
    encoder = UrbanMemoryEncoder(
        config
    )

    history = _history(
        padding_direction=TemporalPaddingDirection.LEFT,
        suffix="wrong-padding-direction",
    )

    with pytest.raises(
        ValueError,
        match="padding_direction",
    ):
        validate_urban_memory_source_history(
            config,
            history,
        )

    with pytest.raises(
        ValueError,
        match="padding_direction",
    ):
        encoder(
            history
        )


def test_zero_history_requires_config_permission() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config(
            _identity_sequence_config(),
            allow_zero_history=False,
        )
    )

    history = _history(
        lengths=(
            2,
            0,
            5,
        ),
        suffix="zero-history-not-allowed",
    )

    with pytest.raises(
        ValueError,
        match="zero-history",
    ):
        encoder(
            history
        )


def test_mutated_nonzero_padding_is_rejected() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config(
            _identity_sequence_config()
        )
    )

    history = _history(
        lengths=(
            2,
            4,
            5,
        ),
        suffix="mutated-padding",
    )

    with torch.no_grad():
        history.history[
            0,
            4,
            0,
        ] = 123.0

    with pytest.raises(
        ValueError,
        match="exactly zero",
    ):
        encoder(
            history
        )


def test_transformer_trace_policy_is_rejected_for_baseline_facade() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config(
            _identity_sequence_config()
        )
    )

    with pytest.raises(
        ValueError,
        match="applicable only",
    ):
        encoder(
            _history(
                suffix="baseline-trace-rejection"
            ),
            transformer_trace_policy=(
                TransformerTracePolicy.SUMMARY
            ),
        )


def test_attention_metadata_is_rejected_for_deterministic_pooling() -> None:
    encoder = UrbanMemoryEncoder(
        _pooled_config(
            _linear_sequence_config(),
            _masked_mean_pooling_config(),
        )
    )

    with pytest.raises(
        ValueError,
        match="TemporalAttentionPooler|Phase 8",
    ):
        encoder(
            _history(
                suffix="deterministic-attention-metadata"
            ),
            temporal_attention_extra_architecture_metadata={
                "must_not": "be_ignored",
            },
        )


def test_assembly_metadata_cannot_override_facade_keys() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config(
            _identity_sequence_config()
        )
    )

    with pytest.raises(
        ValueError,
        match="must not override",
    ):
        encoder(
            _history(
                suffix="metadata-collision"
            ),
            assembly_extra_architecture_metadata={
                "urban_memory_encoder_component_name": "incorrect",
            },
        )


# =============================================================================
# Public helper and alias behavior
# =============================================================================


def test_public_aliases_preserve_exact_objects() -> None:
    assert UrbanMemorySequenceEncoder is UrbanMemoryEncoder
    assert build_memory_encoder is build_urban_memory_encoder
    assert encode_memory is encode_urban_memory
    assert encode_memory_with_run is encode_urban_memory_with_run
    assert encode_history is encode_urban_memory
    assert encode_history_with_run is encode_urban_memory_with_run


def test_public_execution_helpers_return_expected_contracts() -> None:
    config = _pooled_config(
        _linear_sequence_config(),
        _masked_mean_pooling_config(),
    )
    encoder = build_memory_encoder(
        config
    )
    encoder.eval()

    history = _history(
        suffix="public-helpers"
    )

    memory = encode_memory(
        encoder,
        history,
        memory_name="helper_memory",
    )

    assert isinstance(
        memory,
        UrbanMemory,
    )
    assert memory.memory_name == "helper_memory"

    run = encode_memory_with_run(
        encoder,
        history,
        memory_name="helper_run_memory",
    )

    assert isinstance(
        run,
        UrbanMemoryAssemblyRun,
    )
    assert run.public_output.memory_name == "helper_run_memory"


@pytest.mark.parametrize(
    "bad_encoder",
    (
        None,
        object(),
        nn.Linear(
            D,
            H,
        ),
    ),
)
def test_public_execution_helpers_reject_wrong_encoder_type(
    bad_encoder: object,
) -> None:
    history = _history(
        suffix="bad-helper-type"
    )

    with pytest.raises(
        TypeError,
        match="UrbanMemoryEncoder",
    ):
        encode_urban_memory(
            bad_encoder,
            history,
        )

    with pytest.raises(
        TypeError,
        match="UrbanMemoryEncoder",
    ):
        encode_urban_memory_with_run(
            bad_encoder,
            history,
        )


# =============================================================================
# Dtype and device propagation
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_complete_facade_preserves_floating_dtype(
    dtype: torch.dtype,
) -> None:
    encoder = UrbanMemoryEncoder(
        _pooled_config(
            _linear_sequence_config(),
            _global_attention_config(),
        )
    ).to(
        dtype=dtype
    )
    encoder.eval()

    history = _history(
        dtype=dtype,
        suffix=f"dtype-{dtype}",
    )

    memory = encoder(
        history
    )

    assert memory.dtype == dtype
    assert memory.sequence_encoding.dtype == dtype
    assert memory.temporal_pooling is not None
    assert memory.temporal_pooling.dtype == dtype
    assert memory.generic_pooled_memory is not None
    assert memory.generic_pooled_memory.dtype == dtype


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_complete_facade_preserves_cuda_device_and_identity() -> None:
    device = torch.device(
        "cuda",
        torch.cuda.current_device(),
    )

    encoder = UrbanMemoryEncoder(
        _pooled_config(
            _mlp_sequence_config(),
            _concat_attention_config(),
        )
    ).to(
        device=device
    )
    encoder.eval()

    history = _history(
        lengths=(
            3,
            0,
            5,
        ),
        device=device,
        suffix="cuda",
    )

    # This config intentionally allows the zero-history row used above.
    zero_config = _pooled_config(
        _mlp_sequence_config(),
        _concat_attention_config(),
        allow_zero_history=True,
    )
    encoder = UrbanMemoryEncoder(
        zero_config
    ).to(
        device=device
    )
    encoder.eval()

    memory = encoder(
        history
    )

    expected_device = history.device

    assert memory.device == expected_device
    assert memory.sequence_encoding.device == expected_device
    assert memory.temporal_pooling is not None
    assert memory.temporal_pooling.device == expected_device
    assert memory.generic_pooled_memory is not None
    assert memory.generic_pooled_memory.device == expected_device
    assert (
        memory.temporal_pooling.source_encoding
        is memory.sequence_encoding
    )
