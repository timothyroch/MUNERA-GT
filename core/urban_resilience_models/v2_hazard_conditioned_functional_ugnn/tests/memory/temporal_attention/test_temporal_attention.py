"""
Complete Phase 8 tests for the top-level temporal-attention pooler.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    temporal_attention/
                        test_temporal_attention.py

Module under test:
    memory/temporal_attention/temporal_attention.py

The suite freezes:

- complete score -> normalize -> pool -> reduce orchestration;
- all three initial score modes;
- single-head, mean, and concat output contracts;
- exact public ``TemporalPoolingOutput`` reuse;
- exact ``TemporalAttentionRun`` alignment;
- standard and all-zero execution metadata;
- mixed zero-history behavior;
- zero-history policy rejection;
- all-zero short-circuit stage skipping;
- explicit parameter snapshots and stale-snapshot rejection;
- provenance and extra-metadata propagation;
- uniform masked-mean equivalence;
- valid-only gradients;
- no cross-node mixing;
- train/eval execution flags;
- builder, aliases, predicates, helper hooks, and exports;
- float32, float64, CPU, and CUDA behavior.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Callable
import subprocess
import pytest
import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    TemporalAttentionConfig,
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
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention._provenance import (
    module_parameter_snapshot_fingerprint,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.head_reduction import (
    TemporalHeadReduction,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.masked_normalization import (
    MaskedTemporalSoftmax,
    validate_normalized_temporal_weights,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.pooling import (
    TemporalWeightedPooling,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.schemas import (
    TemporalAttentionExecutionPath,
    TemporalAttentionRun,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.score_functions import (
    LearnedGlobalQueryTemporalScorer,
    MaskedMeanConditionedTemporalScorer,
    UniformTemporalScorer,
)
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.temporal_attention as temporal_attention_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.temporal_attention import (
    TEMPORAL_ATTENTION_ALL_ZERO_EXECUTION_POLICY,
    TEMPORAL_ATTENTION_IMPLEMENTATION_VERSION,
    TEMPORAL_ATTENTION_INPUT_AXIS_ORDER,
    TEMPORAL_ATTENTION_INTERMEDIATE_RETENTION_POLICY,
    TEMPORAL_ATTENTION_MIXED_ZERO_HISTORY_POLICY,
    TEMPORAL_ATTENTION_NODE_MIXING_POLICY,
    TEMPORAL_ATTENTION_OUTPUT_AXIS_ORDER,
    TEMPORAL_ATTENTION_PARAMETER_SNAPSHOT_POLICY,
    TEMPORAL_ATTENTION_PER_HEAD_AXIS_ORDER,
    TEMPORAL_ATTENTION_PIPELINE,
    TEMPORAL_ATTENTION_PUBLIC_OUTPUT_POLICY,
    TEMPORAL_ATTENTION_SCIENTIFIC_INTERPRETATION,
    TEMPORAL_ATTENTION_SCORE_AXIS_ORDER,
    TEMPORAL_ATTENTION_STANDARD_EXECUTION_POLICY,
    TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER,
    GenericTemporalAttention,
    TemporalAttention,
    TemporalAttentionModule,
    TemporalAttentionPooler,
    TemporalAttentionPoolingModule,
    build_temporal_attention,
    build_temporal_attention_pooler,
    execute_temporal_attention,
    is_temporal_attention,
    run_temporal_attention,
)


N = 3
T = 4
H = 4


# =============================================================================
# Shared factories
# =============================================================================


def _mask(
    *,
    all_zero: bool = False,
    include_zero_history: bool = True,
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
            [True, True, False, False],
            (
                [False, False, False, False]
                if include_zero_history
                else [True, True, True, False]
            ),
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

        for node_index, length in enumerate(
            right.sum(
                dim=-1
            ).tolist()
        ):
            if length > 0:
                left[
                    node_index,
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
            "padding_direction='none' requires full-length histories."
        )

    return right


def _history(
    *,
    all_zero: bool = False,
    include_zero_history: bool = True,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
) -> HistoricalSequenceInputs:
    mask = _mask(
        all_zero=all_zero,
        include_zero_history=include_zero_history,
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

        for logical_index, storage_index in enumerate(
            valid_slots.tolist()
        ):
            values[
                node_index,
                storage_index,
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
                storage_index,
            ] = float(
                logical_index
                - len(
                    valid_slots
                )
            )

    if requires_grad:
        values.requires_grad_()

    zero_policy = (
        HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
        if all_zero or include_zero_history
        else HistoryZeroLengthPolicy.ERROR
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
        zero_length_policy=zero_policy,
    )


def _encoding_computation(
    source_history: HistoricalSequenceInputs,
) -> MemoryComputationProvenance:
    architecture = MemoryArchitectureProvenance(
        component_name="identity_sequence_encoder",
        component_kind="identity_sequence",
        architecture_fingerprint="attention-test-identity-architecture",
        configuration_fingerprint="attention-test-identity-config",
        implementation_version="0.1",
    )
    lineage = MemoryExecutionLineage(
        operation_name="encode_attention_test_identity",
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
    include_zero_history: bool = True,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
) -> TemporalSequenceEncoding:
    history = _history(
        all_zero=all_zero,
        include_zero_history=include_zero_history,
        padding_direction=padding_direction,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )

    return TemporalSequenceEncoding(
        encoded_sequence=history.history,
        source_history=history,
        encoder_kind=TemporalSequenceEncoderKind.IDENTITY_SEQUENCE,
        computation_provenance=_encoding_computation(
            history
        ),
    )


def _config(
    score_mode: TemporalAttentionScoreMode,
    *,
    num_heads: int,
    head_reduction: TemporalPoolingHeadReduction,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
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


def _uniform_config(
    *,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalAttentionConfig:
    return _config(
        TemporalAttentionScoreMode.UNIFORM,
        num_heads=1,
        head_reduction=TemporalPoolingHeadReduction.SINGLE_HEAD,
        zero_history_policy=zero_history_policy,
    )


def _global_config(
    *,
    num_heads: int = 2,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalAttentionConfig:
    return _config(
        TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY,
        num_heads=num_heads,
        head_reduction=(
            TemporalPoolingHeadReduction.SINGLE_HEAD
            if num_heads == 1
            else TemporalPoolingHeadReduction.MEAN
        ),
        zero_history_policy=zero_history_policy,
    )


def _conditioned_config(
    *,
    num_heads: int = 2,
    zero_history_policy: TemporalPoolingZeroHistoryPolicy = (
        TemporalPoolingZeroHistoryPolicy.ZERO
    ),
) -> TemporalAttentionConfig:
    return _config(
        TemporalAttentionScoreMode.MASKED_MEAN_CONDITIONED_QUERY,
        num_heads=num_heads,
        head_reduction=(
            TemporalPoolingHeadReduction.SINGLE_HEAD
            if num_heads == 1
            else TemporalPoolingHeadReduction.CONCAT
        ),
        zero_history_policy=zero_history_policy,
    )


def _module_for_config(
    config: TemporalAttentionConfig,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> TemporalAttentionPooler:
    module = TemporalAttentionPooler(
        config
    )

    if config.has_trainable_score_parameters:
        module = module.to(
            dtype=dtype,
            device=device,
        )
    else:
        module = module.to(
            device=device
        )

    return module


def _expected_uniform_mean(
    source: TemporalSequenceEncoding,
) -> torch.Tensor:
    mask = source.timestep_mask
    sequence = source.encoded_sequence
    lengths = mask.sum(
        dim=-1
    ).clamp_min(
        1
    ).to(
        dtype=sequence.dtype
    ).unsqueeze(
        -1
    )

    expected = (
        sequence
        * mask.unsqueeze(
            -1
        ).to(
            dtype=sequence.dtype
        )
    ).sum(
        dim=1
    ) / lengths

    return expected.masked_fill(
        (~mask.any(
            dim=-1
        )).unsqueeze(
            -1
        ),
        0.0,
    )


# =============================================================================
# Identity, aliases, and public exports
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        TEMPORAL_ATTENTION_IMPLEMENTATION_VERSION,
        TEMPORAL_ATTENTION_INPUT_AXIS_ORDER,
        TEMPORAL_ATTENTION_SCORE_AXIS_ORDER,
        TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER,
        TEMPORAL_ATTENTION_PER_HEAD_AXIS_ORDER,
        TEMPORAL_ATTENTION_OUTPUT_AXIS_ORDER,
        TEMPORAL_ATTENTION_STANDARD_EXECUTION_POLICY,
        TEMPORAL_ATTENTION_ALL_ZERO_EXECUTION_POLICY,
        TEMPORAL_ATTENTION_MIXED_ZERO_HISTORY_POLICY,
        TEMPORAL_ATTENTION_PARAMETER_SNAPSHOT_POLICY,
        TEMPORAL_ATTENTION_PUBLIC_OUTPUT_POLICY,
        TEMPORAL_ATTENTION_INTERMEDIATE_RETENTION_POLICY,
        TEMPORAL_ATTENTION_NODE_MIXING_POLICY,
        TEMPORAL_ATTENTION_SCIENTIFIC_INTERPRETATION,
    ),
)
def test_identity_and_semantic_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(
        value,
        str,
    )
    assert value.strip()


def test_pipeline_stage_order_is_exact() -> None:
    assert TEMPORAL_ATTENTION_PIPELINE == (
        "temporal_scoring",
        "masked_normalization",
        "weighted_temporal_pooling",
        "deterministic_head_reduction",
    )


def test_aliases_are_exact() -> None:
    assert TemporalAttentionModule is TemporalAttentionPooler
    assert GenericTemporalAttention is TemporalAttentionPooler
    assert TemporalAttention is TemporalAttentionPooler
    assert TemporalAttentionPoolingModule is TemporalAttentionPooler
    assert build_temporal_attention_pooler is build_temporal_attention
    assert execute_temporal_attention is run_temporal_attention


def test_module_all_is_duplicate_free_and_resolves() -> None:
    exported = temporal_attention_module.__all__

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
            temporal_attention_module,
            name,
        )


# =============================================================================
# Construction and configured submodules
# =============================================================================


@pytest.mark.parametrize(
    (
        "config",
        "expected_scorer",
    ),
    (
        (
            _uniform_config(),
            UniformTemporalScorer,
        ),
        (
            _global_config(),
            LearnedGlobalQueryTemporalScorer,
        ),
        (
            _conditioned_config(),
            MaskedMeanConditionedTemporalScorer,
        ),
    ),
)
def test_complete_module_builds_expected_submodules(
    config: TemporalAttentionConfig,
    expected_scorer: type[nn.Module],
) -> None:
    module = TemporalAttentionPooler(
        config
    )

    assert module.config is config
    assert isinstance(
        module.scorer,
        expected_scorer,
    )
    assert isinstance(
        module.normalizer,
        MaskedTemporalSoftmax,
    )
    assert isinstance(
        module.temporal_pooling,
        TemporalWeightedPooling,
    )
    assert isinstance(
        module.head_reduction,
        TemporalHeadReduction,
    )


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_builder_returns_complete_module(
    config: TemporalAttentionConfig,
) -> None:
    module = build_temporal_attention(
        config
    )

    assert isinstance(
        module,
        TemporalAttentionPooler,
    )
    assert is_temporal_attention(
        module
    )


def test_builder_returns_fresh_modules() -> None:
    config = _global_config()
    first = build_temporal_attention(
        config
    )
    second = build_temporal_attention(
        config
    )

    assert first is not second
    assert first.scorer is not second.scorer


@pytest.mark.parametrize(
    "bad_config",
    (
        None,
        object(),
        "uniform",
    ),
)
def test_builder_rejects_wrong_config_type(
    bad_config: object,
) -> None:
    with pytest.raises(
        TypeError
    ):
        build_temporal_attention(
            bad_config  # type: ignore[arg-type]
        )


def test_predicate_rejects_unrelated_modules() -> None:
    assert not is_temporal_attention(
        nn.Linear(
            H,
            H,
        )
    )
    assert not is_temporal_attention(
        object()
    )


@pytest.mark.parametrize(
    (
        "config",
        "expected_parameter_count",
    ),
    (
        (
            _uniform_config(),
            0,
        ),
        (
            _global_config(),
            2 * H,
        ),
        (
            _conditioned_config(),
            (2 * H * H) + (2 * H),
        ),
    ),
)
def test_complete_module_parameter_counts(
    config: TemporalAttentionConfig,
    expected_parameter_count: int,
) -> None:
    module = TemporalAttentionPooler(
        config
    )

    assert sum(
        parameter.numel()
        for parameter in module.parameters()
    ) == expected_parameter_count


@pytest.mark.parametrize(
    (
        "config",
        "expected_kind",
        "expected_output_dim",
        "expected_trainable",
    ),
    (
        (
            _uniform_config(),
            TemporalPoolingKind.MASKED_MEAN,
            H,
            False,
        ),
        (
            _global_config(),
            TemporalPoolingKind.MULTIHEAD_ATTENTION,
            H,
            True,
        ),
        (
            _conditioned_config(),
            TemporalPoolingKind.MULTIHEAD_ATTENTION,
            2 * H,
            True,
        ),
    ),
)
def test_complete_module_properties(
    config: TemporalAttentionConfig,
    expected_kind: TemporalPoolingKind,
    expected_output_dim: int,
    expected_trainable: bool,
) -> None:
    module = TemporalAttentionPooler(
        config
    )

    assert module.sequence_dim == H
    assert module.num_heads == config.num_heads
    assert module.output_dim == expected_output_dim
    assert module.score_mode == config.score_mode
    assert module.pooling_kind == expected_kind
    assert module.head_reduction_kind == config.head_reduction
    assert module.zero_history_policy == config.zero_history_policy
    assert (
        module.has_trainable_score_parameters
        is expected_trainable
    )


def test_complete_module_repr_is_informative() -> None:
    representation = repr(
        TemporalAttentionPooler(
            _conditioned_config()
        )
    )

    assert "sequence_dim" in representation
    assert "score_mode" in representation
    assert "num_heads" in representation
    assert "head_reduction" in representation
    assert "output_dim" in representation
    assert "zero_history_policy" in representation


# =============================================================================
# Standard execution
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_standard_execution_returns_complete_run(
    config: TemporalAttentionConfig,
    dtype: torch.dtype,
) -> None:
    source = _encoding(
        dtype=dtype
    )
    module = _module_for_config(
        config,
        dtype=dtype,
    )

    run = module(
        source
    )

    assert isinstance(
        run,
        TemporalAttentionRun,
    )
    assert isinstance(
        run.public_output,
        TemporalPoolingOutput,
    )
    assert run.source_encoding is source
    assert run.public_output.source_encoding is source
    assert run.execution_path == TemporalAttentionExecutionPath.STANDARD
    assert run.pooling_weights.shape == (
        N,
        config.num_heads,
        T,
    )
    assert run.pooled_memory.shape == (
        N,
        config.output_dim,
    )
    assert run.dtype == dtype
    assert run.device == source.device
    assert run.score_mode == config.score_mode
    assert run.pooling_kind == config.schema_pooling_kind
    assert run.head_reduction == config.head_reduction
    assert run.zero_history_policy == config.zero_history_policy


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_standard_execution_metadata_reports_all_stages(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding()
    module = _module_for_config(
        config
    )
    run = module(
        source
    )
    metadata = run.execution_metadata

    assert metadata.execution_path == (
        TemporalAttentionExecutionPath.STANDARD
    )
    assert metadata.nonempty_node_count == 2
    assert metadata.zero_history_node_count == 1
    assert metadata.scoring_executed
    assert metadata.normalization_executed
    assert metadata.pooling_executed
    assert metadata.head_reduction_executed


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_standard_execution_weights_satisfy_shared_contract(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding()
    run = _module_for_config(
        config
    )(
        source
    )

    validate_normalized_temporal_weights(
        run.pooling_weights,
        source.timestep_mask,
    )


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_mixed_zero_history_rows_are_exact_zero(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding()
    run = _module_for_config(
        config
    )(
        source
    )

    assert torch.equal(
        run.pooling_weights[
            1
        ],
        torch.zeros_like(
            run.pooling_weights[
                1
            ]
        ),
    )
    assert torch.equal(
        run.pooled_memory[
            1
        ],
        torch.zeros_like(
            run.pooled_memory[
                1
            ]
        ),
    )


def test_uniform_mode_equals_masked_temporal_mean() -> None:
    source = _encoding()
    run = TemporalAttentionPooler(
        _uniform_config()
    )(
        source
    )

    assert torch.allclose(
        run.pooled_memory,
        _expected_uniform_mean(
            source
        ),
    )


@pytest.mark.parametrize(
    "padding_direction",
    (
        TemporalPaddingDirection.RIGHT,
        TemporalPaddingDirection.LEFT,
    ),
)
def test_uniform_mode_is_padding_direction_invariant(
    padding_direction: TemporalPaddingDirection,
) -> None:
    source = _encoding(
        padding_direction=padding_direction
    )
    run = TemporalAttentionPooler(
        _uniform_config()
    )(
        source
    )

    assert torch.allclose(
        run.pooled_memory,
        _expected_uniform_mean(
            source
        ),
    )


@pytest.mark.parametrize(
    "config",
    (
        _global_config(),
        _conditioned_config(),
    ),
)
def test_learned_modes_do_not_mix_nodes(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding()
    module = _module_for_config(
        config
    )
    before = module(
        source
    ).pooled_memory.detach()

    changed_values = source.encoded_sequence.detach().clone()
    changed_values[
        0,
        0
    ] += 1000.0

    changed_source = TemporalSequenceEncoding(
        encoded_sequence=changed_values,
        source_history=source.source_history,
        encoder_kind=source.encoder_kind,
        computation_provenance=source.computation_provenance,
    )
    after = module(
        changed_source
    ).pooled_memory.detach()

    assert not torch.equal(
        before[
            0
        ],
        after[
            0
        ],
    )
    assert torch.equal(
        before[
            1:
        ],
        after[
            1:
        ],
    )


# =============================================================================
# Gradient behavior
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_complete_pipeline_gradients_exclude_padding(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding(
        requires_grad=True
    )
    module = _module_for_config(
        config
    )

    run = module(
        source
    )
    run.pooled_memory.sum().backward()

    gradient = source.encoded_sequence.grad
    assert gradient is not None

    assert torch.equal(
        gradient[
            ~source.timestep_mask
        ],
        torch.zeros_like(
            gradient[
                ~source.timestep_mask
            ]
        ),
    )
    assert torch.equal(
        gradient[
            1
        ],
        torch.zeros_like(
            gradient[
                1
            ]
        ),
    )


@pytest.mark.parametrize(
    "config",
    (
        _global_config(),
        _conditioned_config(),
    ),
)
def test_learned_score_parameters_receive_gradients(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding(
        requires_grad=True
    )
    module = _module_for_config(
        config
    )

    module(
        source
    ).pooled_memory.sum().backward()

    gradients = [
        parameter.grad
        for parameter in module.parameters()
    ]

    assert gradients
    assert all(
        gradient is not None
        for gradient in gradients
    )


def test_uniform_mode_has_no_parameter_gradients() -> None:
    module = TemporalAttentionPooler(
        _uniform_config()
    )
    source = _encoding(
        requires_grad=True
    )

    module(
        source
    ).pooled_memory.sum().backward()

    assert tuple(
        module.parameters()
    ) == ()


# =============================================================================
# All-zero short-circuit
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_all_zero_batch_short_circuits_all_stages(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding(
        all_zero=True
    )
    module = _module_for_config(
        config
    )

    calls = {
        "scorer": 0,
        "normalizer": 0,
        "pooling": 0,
        "reduction": 0,
    }

    handles = (
        module.scorer.register_forward_hook(
            lambda *_: calls.__setitem__(
                "scorer",
                calls[
                    "scorer"
                ] + 1,
            )
        ),
        module.normalizer.register_forward_hook(
            lambda *_: calls.__setitem__(
                "normalizer",
                calls[
                    "normalizer"
                ] + 1,
            )
        ),
        module.temporal_pooling.register_forward_hook(
            lambda *_: calls.__setitem__(
                "pooling",
                calls[
                    "pooling"
                ] + 1,
            )
        ),
        module.head_reduction.register_forward_hook(
            lambda *_: calls.__setitem__(
                "reduction",
                calls[
                    "reduction"
                ] + 1,
            )
        ),
    )

    try:
        run = module(
            source
        )
    finally:
        for handle in handles:
            handle.remove()

    assert calls == {
        "scorer": 0,
        "normalizer": 0,
        "pooling": 0,
        "reduction": 0,
    }
    assert run.execution_path == (
        TemporalAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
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


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_all_zero_metadata_reports_skipped_stages(
    config: TemporalAttentionConfig,
) -> None:
    source = _encoding(
        all_zero=True
    )
    run = _module_for_config(
        config
    )(
        source
    )
    metadata = run.execution_metadata

    assert metadata.all_zero_history_short_circuit
    assert metadata.nonempty_node_count == 0
    assert metadata.zero_history_node_count == N
    assert not metadata.scoring_executed
    assert not metadata.normalization_executed
    assert not metadata.pooling_executed
    assert not metadata.head_reduction_executed


# =============================================================================
# Train/eval execution metadata
# =============================================================================


@pytest.mark.parametrize(
    (
        "training",
        "expected",
    ),
    (
        (
            True,
            True,
        ),
        (
            False,
            False,
        ),
    ),
)
def test_execution_metadata_records_module_training_mode(
    training: bool,
    expected: bool,
) -> None:
    module = _module_for_config(
        _global_config()
    )
    module.train(
        training
    )

    run = module(
        _encoding()
    )

    assert run.execution_metadata.training is expected


# =============================================================================
# Parameter snapshots
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_explicit_snapshot_matches_current_module(
    config: TemporalAttentionConfig,
) -> None:
    module = _module_for_config(
        config
    )
    snapshot = module.build_parameter_snapshot(
        checkpoint_id="phase8-checkpoint",
        checkpoint_fingerprint="phase8-checkpoint-fingerprint",
        training_step=11,
    )

    assert isinstance(
        snapshot,
        MemoryParameterSnapshotProvenance,
    )
    assert snapshot.parameter_snapshot_fingerprint == (
        module_parameter_snapshot_fingerprint(
            module
        )
    )

    module.validate_parameter_snapshot(
        snapshot
    )


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_snapshot_fingerprint_is_preserved_in_run_provenance(
    config: TemporalAttentionConfig,
) -> None:
    module = _module_for_config(
        config
    )
    snapshot = module.build_parameter_snapshot()

    run = module(
        _encoding(),
        parameter_snapshot=snapshot,
    )

    assert run.parameter_snapshot_fingerprint == (
        snapshot.parameter_snapshot_fingerprint
    )


@pytest.mark.parametrize(
    "config",
    (
        _global_config(),
        _conditioned_config(),
    ),
)
def test_stale_snapshot_is_rejected(
    config: TemporalAttentionConfig,
) -> None:
    module = _module_for_config(
        config
    )
    snapshot = module.build_parameter_snapshot()

    with torch.no_grad():
        first_parameter = next(
            module.parameters()
        )
        first_parameter.add_(
            1.0
        )

    with pytest.raises(
        ValueError,
        match="stale",
    ):
        module(
            _encoding(),
            parameter_snapshot=snapshot,
        )


@pytest.mark.parametrize(
    "config",
    (
        _global_config(),
        _conditioned_config(),
    ),
)
def test_stale_snapshot_is_rejected_before_all_zero_short_circuit(
    config: TemporalAttentionConfig,
) -> None:
    module = _module_for_config(
        config
    )
    snapshot = module.build_parameter_snapshot()

    with torch.no_grad():
        next(
            module.parameters()
        ).add_(
            1.0
        )

    calls = {
        "scorer": 0,
    }
    handle = module.scorer.register_forward_hook(
        lambda *_: calls.__setitem__(
            "scorer",
            calls[
                "scorer"
            ] + 1,
        )
    )
    try:
        with pytest.raises(
            ValueError,
            match="stale",
        ):
            module(
                _encoding(
                    all_zero=True
                ),
                parameter_snapshot=snapshot,
            )
    finally:
        handle.remove()

    assert calls[
        "scorer"
    ] == 0


# =============================================================================
# Provenance and public-output boundaries
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_public_output_reuses_shared_temporal_pooling_schema(
    config: TemporalAttentionConfig,
) -> None:
    run = _module_for_config(
        config
    )(
        _encoding()
    )

    assert type(
        run.public_output
    ) is TemporalPoolingOutput
    assert run.public_output.pooling_kind == (
        config.schema_pooling_kind
    )
    assert run.public_output.head_reduction == (
        config.head_reduction
    )
    assert run.public_output.zero_history_policy == (
        config.zero_history_policy
    )


def test_scores_and_per_head_states_are_not_retained_on_run() -> None:
    run = TemporalAttentionPooler(
        _uniform_config()
    )(
        _encoding()
    )

    assert not hasattr(
        run,
        "scores",
    )
    assert not hasattr(
        run,
        "per_head_states",
    )


def test_extra_provenance_metadata_is_preserved() -> None:
    module = _module_for_config(
        _global_config()
    )
    run = module(
        _encoding(),
        extra_architecture_metadata={
            "experiment_family": "phase8-test",
        },
        extra_lineage_metadata={
            "case_id": "case-17",
        },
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
        "experiment_family"
    ] == "phase8-test"
    assert lineage_metadata[
        "case_id"
    ] == "case-17"


def test_extra_architecture_metadata_cannot_override_frozen_fields() -> None:
    module = _module_for_config(
        _global_config()
    )

    with pytest.raises(
        ValueError,
        match="override",
    ):
        module(
            _encoding(),
            extra_architecture_metadata={
                "num_heads": 999,
            },
        )


def test_extra_lineage_metadata_cannot_override_frozen_fields() -> None:
    module = _module_for_config(
        _global_config()
    )

    with pytest.raises(
        ValueError,
        match="override",
    ):
        module(
            _encoding(),
            extra_lineage_metadata={
                "execution_path": "other",
            },
        )


# =============================================================================
# Zero-history policy and input compatibility
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(
            zero_history_policy=TemporalPoolingZeroHistoryPolicy.ERROR
        ),
        _global_config(
            zero_history_policy=TemporalPoolingZeroHistoryPolicy.ERROR
        ),
        _conditioned_config(
            zero_history_policy=TemporalPoolingZeroHistoryPolicy.ERROR
        ),
    ),
)
def test_error_policy_rejects_mixed_zero_history(
    config: TemporalAttentionConfig,
) -> None:
    module = _module_for_config(
        config
    )

    with pytest.raises(
        ValueError,
        match="zero-history",
    ):
        module(
            _encoding()
        )


def test_error_policy_accepts_batch_without_zero_history() -> None:
    config = _uniform_config(
        zero_history_policy=TemporalPoolingZeroHistoryPolicy.ERROR
    )
    source = _encoding(
        include_zero_history=False
    )

    run = TemporalAttentionPooler(
        config
    )(
        source
    )

    assert run.execution_path == TemporalAttentionExecutionPath.STANDARD
    assert run.execution_metadata.zero_history_node_count == 0


def test_source_hidden_dimension_mismatch_is_rejected() -> None:
    source = _encoding()
    config = TemporalAttentionConfig(
        sequence_dim=H + 1,
        score_mode=TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY,
        num_heads=2,
        head_reduction=TemporalPoolingHeadReduction.MEAN,
        zero_history_policy=TemporalPoolingZeroHistoryPolicy.ZERO,
    )
    module = TemporalAttentionPooler(
        config
    ).to(
        dtype=source.dtype
    )

    with pytest.raises(
        ValueError
    ):
        module(
            source
        )


def test_learned_module_source_dtype_mismatch_is_rejected() -> None:
    module = TemporalAttentionPooler(
        _global_config()
    )
    source = _encoding(
        dtype=torch.float64
    )

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        module(
            source
        )


def test_uniform_module_does_not_require_parameter_dtype_alignment() -> None:
    module = TemporalAttentionPooler(
        _uniform_config()
    )
    source = _encoding(
        dtype=torch.float64
    )

    run = module(
        source
    )

    assert run.dtype == torch.float64


# =============================================================================
# Thin execution helper and hooks
# =============================================================================


@pytest.mark.parametrize(
    "config",
    (
        _uniform_config(),
        _global_config(),
        _conditioned_config(),
    ),
)
def test_run_helper_preserves_top_level_forward_hooks(
    config: TemporalAttentionConfig,
) -> None:
    module = _module_for_config(
        config
    )
    source = _encoding()
    called = {
        "value": False,
    }

    def hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        _output: TemporalAttentionRun,
    ) -> None:
        called[
            "value"
        ] = True

    handle = module.register_forward_hook(
        hook
    )
    try:
        run = run_temporal_attention(
            module,
            source,
        )
    finally:
        handle.remove()

    assert called[
        "value"
    ]
    assert isinstance(
        run,
        TemporalAttentionRun,
    )


def test_run_helper_rejects_wrong_module() -> None:
    with pytest.raises(
        TypeError
    ):
        run_temporal_attention(
            nn.Linear(
                H,
                H,
            ),  # type: ignore[arg-type]
            _encoding(),
        )


def test_run_helper_rejects_wrong_source() -> None:
    with pytest.raises(
        TypeError
    ):
        run_temporal_attention(
            TemporalAttentionPooler(
                _uniform_config()
            ),
            object(),  # type: ignore[arg-type]
        )


# =============================================================================
# Import boundaries
# =============================================================================


def test_importing_top_level_attention_does_not_import_deferred_packages() -> None:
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
        f"target_module = {temporal_attention_module.__name__!r}\n"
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
        "Importing temporal_attention.temporal_attention loaded deferred "
        "implementation packages in an isolated interpreter.\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


# =============================================================================
# CUDA behavior
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
@pytest.mark.parametrize(
    (
        "config",
        "expected_output_dim",
    ),
    (
        (
            _uniform_config(),
            H,
        ),
        (
            _global_config(),
            H,
        ),
        (
            _conditioned_config(),
            2 * H,
        ),
    ),
)
def test_cuda_complete_execution(
    config: TemporalAttentionConfig,
    expected_output_dim: int,
) -> None:
    source = _encoding(
        dtype=torch.float32,
        device="cuda",
    )
    module = _module_for_config(
        config,
        dtype=torch.float32,
        device="cuda",
    )

    run = module(
        source
    )

    assert run.device.type == "cuda"
    assert run.dtype == torch.float32
    assert run.pooling_weights.device.type == "cuda"
    assert run.pooled_memory.device.type == "cuda"
    assert run.pooled_memory.shape == (
        N,
        expected_output_dim,
    )
