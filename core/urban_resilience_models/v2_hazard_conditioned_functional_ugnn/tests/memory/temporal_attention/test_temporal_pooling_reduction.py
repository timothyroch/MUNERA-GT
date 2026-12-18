"""
Consolidated Phase 8 tests for weighted temporal pooling and head reduction.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    temporal_attention/
                        test_temporal_pooling_reduction.py

Modules under test:
    memory/temporal_attention/pooling.py
    memory/temporal_attention/head_reduction.py

The suite freezes:

- weighted pooling equation ``[N,A,T] x [N,T,H] -> [N,A,H]``;
- exact source/weight alignment validation;
- normalized-weight reuse;
- exact-zero padded and zero-history semantics;
- valid-only gradients;
- no cross-node mixing;
- deterministic single-head reduction;
- deterministic mean reduction;
- head-major concatenation;
- exact output widths;
- zero-history output and gradient semantics;
- builder, aliases, predicates, and public exports;
- float32, float64, CPU, and CUDA behavior.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Callable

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
    TemporalPoolingZeroHistoryPolicy,
)
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.head_reduction as reduction_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.pooling as pooling_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.head_reduction import (
    SUPPORTED_TEMPORAL_HEAD_REDUCTIONS,
    TEMPORAL_HEAD_REDUCTION_CONCAT_ORDER,
    TEMPORAL_HEAD_REDUCTION_CONCAT_POLICY,
    TEMPORAL_HEAD_REDUCTION_IMPLEMENTATION_VERSION,
    TEMPORAL_HEAD_REDUCTION_INPUT_AXIS_ORDER,
    TEMPORAL_HEAD_REDUCTION_MEAN_POLICY,
    TEMPORAL_HEAD_REDUCTION_NODE_MIXING_POLICY,
    TEMPORAL_HEAD_REDUCTION_OUTPUT_AXIS_ORDER,
    TEMPORAL_HEAD_REDUCTION_PARAMETER_POLICY,
    TEMPORAL_HEAD_REDUCTION_SCIENTIFIC_INTERPRETATION,
    TEMPORAL_HEAD_REDUCTION_SINGLE_HEAD_POLICY,
    TEMPORAL_HEAD_REDUCTION_SUPPORTED_DTYPES,
    TEMPORAL_HEAD_REDUCTION_ZERO_HISTORY_POLICY,
    DeterministicTemporalHeadReduction,
    TemporalAttentionHeadReduction,
    TemporalHeadReduction,
    build_head_reduction,
    build_temporal_head_reduction,
    expected_reduced_temporal_dim,
    is_temporal_head_reduction,
    reduce_attention_heads,
    reduce_per_head_temporal_states,
    reduce_temporal_heads,
    validate_head_reduction_output,
    validate_reduced_temporal_heads,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.masked_normalization import (
    masked_temporal_softmax,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.pooling import (
    TEMPORAL_WEIGHTED_POOLING_EQUATION,
    TEMPORAL_WEIGHTED_POOLING_GRADIENT_POLICY,
    TEMPORAL_WEIGHTED_POOLING_HEAD_REDUCTION_POLICY,
    TEMPORAL_WEIGHTED_POOLING_IMPLEMENTATION_VERSION,
    TEMPORAL_WEIGHTED_POOLING_INPUT_SEQUENCE_AXIS_ORDER,
    TEMPORAL_WEIGHTED_POOLING_INPUT_WEIGHT_AXIS_ORDER,
    TEMPORAL_WEIGHTED_POOLING_NODE_MIXING_POLICY,
    TEMPORAL_WEIGHTED_POOLING_OUTPUT_AXIS_ORDER,
    TEMPORAL_WEIGHTED_POOLING_PADDING_POLICY,
    TEMPORAL_WEIGHTED_POOLING_SCIENTIFIC_INTERPRETATION,
    TEMPORAL_WEIGHTED_POOLING_SUPPORTED_DTYPES,
    TEMPORAL_WEIGHTED_POOLING_VALUE_POLICY,
    TEMPORAL_WEIGHTED_POOLING_ZERO_HISTORY_POLICY,
    TemporalAttentionPooling,
    TemporalWeightedPooling,
    WeightedTemporalPooling,
    pool_temporal_sequence,
    pool_temporal_sequence_per_head,
    validate_per_head_temporal_states,
    validate_temporal_pooling_inputs,
    validate_temporal_pooling_output,
    weighted_temporal_pool,
)


N = 3
T = 4
H = 3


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
            [True, True, False, False],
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

    raise ValueError(
        "This test fixture requires padded histories."
    )


def _history(
    *,
    all_zero: bool = False,
    padding_direction: TemporalPaddingDirection = (
        TemporalPaddingDirection.RIGHT
    ),
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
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
            source_fingerprint="pooling-reduction-node-axis",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=(
                "feature-0",
                "feature-1",
                "feature-2",
            ),
            source_fingerprint="pooling-reduction-feature-axis",
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="pooling-reduction-panel",
            source_kind="historical-node-sequence",
            source_fingerprint="pooling-reduction-source",
            preprocessing_fingerprint=(
                "pooling-reduction-preprocessing"
            ),
        ),
        padding_direction=padding_direction,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
        ),
    )


def _encoding_computation(
    source_history: HistoricalSequenceInputs,
) -> MemoryComputationProvenance:
    architecture = MemoryArchitectureProvenance(
        component_name="identity_sequence_encoder",
        component_kind="identity_sequence",
        architecture_fingerprint="pooling-test-identity-architecture",
        configuration_fingerprint="pooling-test-identity-config",
        implementation_version="0.1",
    )
    lineage = MemoryExecutionLineage(
        operation_name="encode_pooling_test_identity",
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
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
) -> TemporalSequenceEncoding:
    history = _history(
        all_zero=all_zero,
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


def _weights(
    source: TemporalSequenceEncoding,
    *,
    num_heads: int = 2,
    requires_grad: bool = False,
) -> torch.Tensor:
    base_scores = torch.arange(
        source.node_count
        * num_heads
        * source.sequence_length,
        dtype=source.dtype,
        device=source.device,
    ).reshape(
        source.node_count,
        num_heads,
        source.sequence_length,
    )

    weights = masked_temporal_softmax(
        base_scores,
        source.timestep_mask,
    )

    if requires_grad:
        weights = weights.detach().clone().requires_grad_()

    return weights


def _uniform_weights(
    source: TemporalSequenceEncoding,
    *,
    num_heads: int = 2,
    requires_grad: bool = False,
) -> torch.Tensor:
    scores = torch.zeros(
        source.node_count,
        num_heads,
        source.sequence_length,
        dtype=source.dtype,
        device=source.device,
    )
    weights = masked_temporal_softmax(
        scores,
        source.timestep_mask,
    )

    if requires_grad:
        weights = weights.detach().clone().requires_grad_()

    return weights


def _zero_history_mask(
    source: TemporalSequenceEncoding,
) -> torch.Tensor:
    return ~source.timestep_mask.any(
        dim=-1
    )


def _expanded_mask(
    source: TemporalSequenceEncoding,
    *,
    num_heads: int,
) -> torch.Tensor:
    return (
        source
        .timestep_mask
        .unsqueeze(
            1
        )
        .expand(
            -1,
            num_heads,
            -1,
        )
    )


def _config(
    *,
    score_mode: TemporalAttentionScoreMode,
    num_heads: int,
    head_reduction: TemporalPoolingHeadReduction,
) -> TemporalAttentionConfig:
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=score_mode,
        num_heads=num_heads,
        head_reduction=head_reduction,
        zero_history_policy=TemporalPoolingZeroHistoryPolicy.ZERO,
    )


def _single_config() -> TemporalAttentionConfig:
    return _config(
        score_mode=TemporalAttentionScoreMode.UNIFORM,
        num_heads=1,
        head_reduction=TemporalPoolingHeadReduction.SINGLE_HEAD,
    )


def _mean_config() -> TemporalAttentionConfig:
    return _config(
        score_mode=TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY,
        num_heads=2,
        head_reduction=TemporalPoolingHeadReduction.MEAN,
    )


def _concat_config() -> TemporalAttentionConfig:
    return _config(
        score_mode=(
            TemporalAttentionScoreMode.MASKED_MEAN_CONDITIONED_QUERY
        ),
        num_heads=2,
        head_reduction=TemporalPoolingHeadReduction.CONCAT,
    )


# =============================================================================
# Identity, aliases, and exports
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        TEMPORAL_WEIGHTED_POOLING_IMPLEMENTATION_VERSION,
        TEMPORAL_WEIGHTED_POOLING_INPUT_WEIGHT_AXIS_ORDER,
        TEMPORAL_WEIGHTED_POOLING_INPUT_SEQUENCE_AXIS_ORDER,
        TEMPORAL_WEIGHTED_POOLING_OUTPUT_AXIS_ORDER,
        TEMPORAL_WEIGHTED_POOLING_EQUATION,
        TEMPORAL_WEIGHTED_POOLING_VALUE_POLICY,
        TEMPORAL_WEIGHTED_POOLING_PADDING_POLICY,
        TEMPORAL_WEIGHTED_POOLING_ZERO_HISTORY_POLICY,
        TEMPORAL_WEIGHTED_POOLING_GRADIENT_POLICY,
        TEMPORAL_WEIGHTED_POOLING_HEAD_REDUCTION_POLICY,
        TEMPORAL_WEIGHTED_POOLING_NODE_MIXING_POLICY,
        TEMPORAL_WEIGHTED_POOLING_SCIENTIFIC_INTERPRETATION,
        TEMPORAL_HEAD_REDUCTION_IMPLEMENTATION_VERSION,
        TEMPORAL_HEAD_REDUCTION_INPUT_AXIS_ORDER,
        TEMPORAL_HEAD_REDUCTION_OUTPUT_AXIS_ORDER,
        TEMPORAL_HEAD_REDUCTION_SINGLE_HEAD_POLICY,
        TEMPORAL_HEAD_REDUCTION_MEAN_POLICY,
        TEMPORAL_HEAD_REDUCTION_CONCAT_POLICY,
        TEMPORAL_HEAD_REDUCTION_CONCAT_ORDER,
        TEMPORAL_HEAD_REDUCTION_PARAMETER_POLICY,
        TEMPORAL_HEAD_REDUCTION_ZERO_HISTORY_POLICY,
        TEMPORAL_HEAD_REDUCTION_NODE_MIXING_POLICY,
        TEMPORAL_HEAD_REDUCTION_SCIENTIFIC_INTERPRETATION,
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


def test_supported_dtype_vocabularies_are_exact() -> None:
    assert TEMPORAL_WEIGHTED_POOLING_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )
    assert TEMPORAL_HEAD_REDUCTION_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )


def test_supported_reduction_vocabulary_is_exact() -> None:
    assert SUPPORTED_TEMPORAL_HEAD_REDUCTIONS == (
        TemporalPoolingHeadReduction.SINGLE_HEAD,
        TemporalPoolingHeadReduction.MEAN,
        TemporalPoolingHeadReduction.CONCAT,
    )


def test_pooling_aliases_are_exact() -> None:
    assert TemporalAttentionPooling is TemporalWeightedPooling
    assert WeightedTemporalPooling is TemporalWeightedPooling
    assert pool_temporal_sequence is pool_temporal_sequence_per_head
    assert weighted_temporal_pool is pool_temporal_sequence_per_head
    assert validate_temporal_pooling_output is (
        validate_per_head_temporal_states
    )


def test_reduction_aliases_are_exact() -> None:
    assert TemporalAttentionHeadReduction is TemporalHeadReduction
    assert DeterministicTemporalHeadReduction is TemporalHeadReduction
    assert reduce_attention_heads is reduce_temporal_heads
    assert reduce_per_head_temporal_states is reduce_temporal_heads
    assert build_head_reduction is build_temporal_head_reduction
    assert validate_head_reduction_output is (
        validate_reduced_temporal_heads
    )


@pytest.mark.parametrize(
    "module",
    (
        pooling_module,
        reduction_module,
    ),
)
def test_module_all_is_duplicate_free_and_resolves(
    module,
) -> None:
    exported = module.__all__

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
            module,
            name,
        )


# =============================================================================
# Weighted temporal pooling equation
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_weighted_pooling_matches_explicit_equation(
    dtype: torch.dtype,
) -> None:
    source = _encoding(
        dtype=dtype
    )
    weights = _weights(
        source,
        num_heads=2,
    )

    pooled = pool_temporal_sequence_per_head(
        weights,
        source,
    )

    expected = torch.einsum(
        "nat,nth->nah",
        weights,
        source.encoded_sequence,
    )

    assert pooled.shape == (
        N,
        2,
        H,
    )
    assert pooled.dtype == dtype
    assert pooled.device == source.device
    assert torch.allclose(
        pooled,
        expected,
    )


@pytest.mark.parametrize(
    "padding_direction",
    (
        TemporalPaddingDirection.RIGHT,
        TemporalPaddingDirection.LEFT,
    ),
)
def test_weighted_pooling_is_padding_direction_invariant(
    padding_direction: TemporalPaddingDirection,
) -> None:
    source = _encoding(
        padding_direction=padding_direction,
    )
    weights = _uniform_weights(
        source,
        num_heads=2,
    )

    pooled = pool_temporal_sequence_per_head(
        weights,
        source,
    )

    expected_node_zero = torch.tensor(
        [
            6.0,
            7.0,
            8.0,
        ],
        dtype=source.dtype,
        device=source.device,
    )
    expected_node_two = torch.tensor(
        [
            216.0,
            217.0,
            218.0,
        ],
        dtype=source.dtype,
        device=source.device,
    )

    assert torch.allclose(
        pooled[
            0,
            0,
        ],
        expected_node_zero,
    )
    assert torch.allclose(
        pooled[
            0,
            1,
        ],
        expected_node_zero,
    )
    assert torch.equal(
        pooled[
            1
        ],
        torch.zeros_like(
            pooled[
                1
            ]
        ),
    )
    assert torch.allclose(
        pooled[
            2,
            0,
        ],
        expected_node_two,
    )
    assert torch.allclose(
        pooled[
            2,
            1,
        ],
        expected_node_two,
    )


def test_all_zero_history_pooling_returns_exact_zero() -> None:
    source = _encoding(
        all_zero=True
    )
    weights = torch.zeros(
        N,
        2,
        T,
        dtype=source.dtype,
        device=source.device,
    )

    pooled = pool_temporal_sequence_per_head(
        weights,
        source,
    )

    assert torch.equal(
        pooled,
        torch.zeros_like(
            pooled
        ),
    )


def test_weighted_pooling_module_is_parameter_free() -> None:
    module = TemporalWeightedPooling()

    assert tuple(
        module.parameters()
    ) == ()


def test_weighted_pooling_module_matches_function() -> None:
    source = _encoding()
    weights = _weights(
        source,
        num_heads=2,
    )
    module = TemporalWeightedPooling()

    assert torch.equal(
        module(
            weights,
            source,
        ),
        pool_temporal_sequence_per_head(
            weights,
            source,
        ),
    )


def test_weighted_pooling_module_repr_contains_tolerances() -> None:
    representation = repr(
        TemporalWeightedPooling(
            absolute_tolerance=1e-8,
            relative_tolerance=1e-5,
        )
    )

    assert "absolute_tolerance" in representation
    assert "relative_tolerance" in representation
    assert "parameter_free=True" in representation


# =============================================================================
# Weighted pooling gradients
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_weighted_pooling_gradients_exclude_padding(
    dtype: torch.dtype,
) -> None:
    source = _encoding(
        dtype=dtype,
        requires_grad=True,
    )
    weights = _weights(
        source,
        num_heads=2,
        requires_grad=True,
    )

    pooled = pool_temporal_sequence_per_head(
        weights,
        source,
    )
    pooled.sum().backward()

    assert source.encoded_sequence.grad is not None
    assert weights.grad is not None

    expanded_mask = _expanded_mask(
        source,
        num_heads=2,
    )

    assert torch.equal(
        source.encoded_sequence.grad[
            ~source.timestep_mask
        ],
        torch.zeros_like(
            source.encoded_sequence.grad[
                ~source.timestep_mask
            ]
        ),
    )
    assert torch.equal(
        weights.grad[
            ~expanded_mask
        ],
        torch.zeros_like(
            weights.grad[
                ~expanded_mask
            ]
        ),
    )


def test_all_zero_history_pooling_has_zero_gradients() -> None:
    source = _encoding(
        all_zero=True,
        requires_grad=True,
    )
    weights = torch.zeros(
        N,
        2,
        T,
        dtype=source.dtype,
        device=source.device,
        requires_grad=True,
    )

    pooled = pool_temporal_sequence_per_head(
        weights,
        source,
    )
    pooled.sum().backward()

    assert torch.equal(
        source.encoded_sequence.grad,
        torch.zeros_like(
            source.encoded_sequence.grad
        ),
    )
    assert torch.equal(
        weights.grad,
        torch.zeros_like(
            weights.grad
        ),
    )


def test_weighted_pooling_does_not_mix_nodes() -> None:
    source = _encoding()
    weights = _weights(
        source,
        num_heads=2,
    )

    before = pool_temporal_sequence_per_head(
        weights,
        source,
    )

    changed_values = source.encoded_sequence.detach().clone()
    changed_values[
        0,
        0,
    ] += 1000.0

    changed_source = TemporalSequenceEncoding(
        encoded_sequence=changed_values,
        source_history=source.source_history,
        encoder_kind=source.encoder_kind,
        computation_provenance=source.computation_provenance,
    )

    after = pool_temporal_sequence_per_head(
        weights,
        changed_source,
    )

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
# Weighted pooling validation failures
# =============================================================================


def test_pooling_rejects_wrong_weight_rank() -> None:
    with pytest.raises(
        ValueError
    ):
        pool_temporal_sequence_per_head(
            torch.zeros(
                N,
                T,
                dtype=torch.float64,
            ),
            _encoding(),
        )


def test_pooling_rejects_node_mismatch() -> None:
    source = _encoding()

    with pytest.raises(
        ValueError
    ):
        pool_temporal_sequence_per_head(
            torch.zeros(
                N + 1,
                2,
                T,
                dtype=source.dtype,
            ),
            source,
        )


def test_pooling_rejects_sequence_length_mismatch() -> None:
    source = _encoding()

    with pytest.raises(
        ValueError
    ):
        pool_temporal_sequence_per_head(
            torch.zeros(
                N,
                2,
                T + 1,
                dtype=source.dtype,
            ),
            source,
        )


def test_pooling_rejects_dtype_mismatch() -> None:
    source = _encoding(
        dtype=torch.float64
    )
    weights = _uniform_weights(
        source,
        num_heads=2,
    ).to(
        dtype=torch.float32
    )

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        pool_temporal_sequence_per_head(
            weights,
            source,
        )


def test_pooling_rejects_non_normalized_weights() -> None:
    source = _encoding()
    weights = torch.zeros(
        N,
        2,
        T,
        dtype=source.dtype,
    )
    weights[
        0,
        :,
        0
    ] = 0.5
    weights[
        2
    ] = 0.25

    with pytest.raises(
        ValueError
    ):
        pool_temporal_sequence_per_head(
            weights,
            source,
        )


def test_pooling_rejects_negative_weights() -> None:
    source = _encoding()
    weights = _uniform_weights(
        source,
        num_heads=2,
    ).clone()
    weights[
        0,
        0,
        0
    ] = -0.1
    weights[
        0,
        0,
        1
    ] = 1.1

    with pytest.raises(
        ValueError,
        match="nonnegative",
    ):
        pool_temporal_sequence_per_head(
            weights,
            source,
        )


def test_pooling_rejects_invalid_timestep_mass() -> None:
    source = _encoding()
    weights = _uniform_weights(
        source,
        num_heads=2,
    ).clone()
    weights[
        0,
        0,
        2
    ] = 0.1
    weights[
        0,
        0,
        0
    ] -= 0.1

    with pytest.raises(
        ValueError,
        match="exactly zero",
    ):
        pool_temporal_sequence_per_head(
            weights,
            source,
        )


@pytest.mark.parametrize(
    "bad_tolerance",
    (
        0.0,
        -1.0,
        float(
            "nan"
        ),
        True,
    ),
)
def test_pooling_rejects_invalid_tolerances(
    bad_tolerance: Any,
) -> None:
    source = _encoding()
    weights = _uniform_weights(
        source,
        num_heads=2,
    )

    with pytest.raises(
        (
            TypeError,
            ValueError,
        )
    ):
        validate_temporal_pooling_inputs(
            weights,
            source,
            absolute_tolerance=bad_tolerance,
        )


# =============================================================================
# Reduced-dimension inference
# =============================================================================


@pytest.mark.parametrize(
    (
        "num_heads",
        "hidden_dim",
        "reduction",
        "expected_dim",
    ),
    (
        (
            1,
            3,
            TemporalPoolingHeadReduction.SINGLE_HEAD,
            3,
        ),
        (
            2,
            3,
            TemporalPoolingHeadReduction.MEAN,
            3,
        ),
        (
            4,
            3,
            TemporalPoolingHeadReduction.CONCAT,
            12,
        ),
    ),
)
def test_expected_reduced_dimension(
    num_heads: int,
    hidden_dim: int,
    reduction: TemporalPoolingHeadReduction,
    expected_dim: int,
) -> None:
    assert expected_reduced_temporal_dim(
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        head_reduction=reduction,
    ) == expected_dim


@pytest.mark.parametrize(
    "bad_kwargs",
    (
        {
            "num_heads": 0,
            "hidden_dim": 3,
            "head_reduction": TemporalPoolingHeadReduction.MEAN,
        },
        {
            "num_heads": 2,
            "hidden_dim": 0,
            "head_reduction": TemporalPoolingHeadReduction.MEAN,
        },
        {
            "num_heads": 2,
            "hidden_dim": 3,
            "head_reduction": TemporalPoolingHeadReduction.SINGLE_HEAD,
        },
        {
            "num_heads": 1,
            "hidden_dim": 3,
            "head_reduction": TemporalPoolingHeadReduction.MEAN,
        },
        {
            "num_heads": 2,
            "hidden_dim": 3,
            "head_reduction": (
                TemporalPoolingHeadReduction.WEIGHTED_MEAN
            ),
        },
    ),
)
def test_expected_reduced_dimension_rejects_invalid_contracts(
    bad_kwargs: dict[str, Any],
) -> None:
    with pytest.raises(
        (
            TypeError,
            ValueError,
        )
    ):
        expected_reduced_temporal_dim(
            **bad_kwargs
        )


# =============================================================================
# Deterministic head reductions
# =============================================================================


def test_single_head_reduction_selects_only_head() -> None:
    states = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0],
            ],
            [
                [4.0, 5.0, 6.0],
            ],
        ],
        dtype=torch.float64,
    )

    reduced = reduce_temporal_heads(
        states,
        TemporalPoolingHeadReduction.SINGLE_HEAD,
    )

    assert reduced.shape == (
        2,
        3,
    )
    assert torch.equal(
        reduced,
        states[
            :,
            0,
            :,
        ],
    )


def test_mean_reduction_matches_arithmetic_mean() -> None:
    states = torch.tensor(
        [
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
            ],
        ],
        dtype=torch.float64,
    )

    reduced = reduce_temporal_heads(
        states,
        TemporalPoolingHeadReduction.MEAN,
    )

    assert reduced.shape == (
        1,
        2,
    )
    assert torch.allclose(
        reduced,
        states.mean(
            dim=1
        ),
    )


def test_concat_reduction_is_head_major() -> None:
    states = torch.tensor(
        [
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
            ],
        ],
        dtype=torch.float64,
    )

    reduced = reduce_temporal_heads(
        states,
        TemporalPoolingHeadReduction.CONCAT,
    )

    assert reduced.shape == (
        1,
        6,
    )
    assert torch.equal(
        reduced,
        torch.tensor(
            [
                [
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                    5.0,
                    6.0,
                ],
            ],
            dtype=torch.float64,
        ),
    )


@pytest.mark.parametrize(
    "reduction",
    (
        TemporalPoolingHeadReduction.SINGLE_HEAD,
        TemporalPoolingHeadReduction.MEAN,
        TemporalPoolingHeadReduction.CONCAT,
    ),
)
def test_reduction_preserves_dtype_and_device(
    reduction: TemporalPoolingHeadReduction,
) -> None:
    num_heads = (
        1
        if reduction == TemporalPoolingHeadReduction.SINGLE_HEAD
        else 2
    )
    states = torch.randn(
        3,
        num_heads,
        4,
        dtype=torch.float32,
    )

    reduced = reduce_temporal_heads(
        states,
        reduction,
    )

    assert reduced.dtype == states.dtype
    assert reduced.device == states.device


# =============================================================================
# Zero-history reduction semantics
# =============================================================================


@pytest.mark.parametrize(
    "reduction",
    (
        TemporalPoolingHeadReduction.SINGLE_HEAD,
        TemporalPoolingHeadReduction.MEAN,
        TemporalPoolingHeadReduction.CONCAT,
    ),
)
def test_reduction_zeroes_marked_history_rows(
    reduction: TemporalPoolingHeadReduction,
) -> None:
    num_heads = (
        1
        if reduction == TemporalPoolingHeadReduction.SINGLE_HEAD
        else 2
    )
    states = torch.arange(
        3
        * num_heads
        * H,
        dtype=torch.float64,
    ).reshape(
        3,
        num_heads,
        H,
    )
    zero_mask = torch.tensor(
        [
            False,
            True,
            False,
        ],
        dtype=torch.bool,
    )

    reduced = reduce_temporal_heads(
        states,
        reduction,
        zero_history_mask=zero_mask,
    )

    assert torch.equal(
        reduced[
            1
        ],
        torch.zeros_like(
            reduced[
                1
            ]
        ),
    )


@pytest.mark.parametrize(
    "reduction",
    (
        TemporalPoolingHeadReduction.SINGLE_HEAD,
        TemporalPoolingHeadReduction.MEAN,
        TemporalPoolingHeadReduction.CONCAT,
    ),
)
def test_reduction_zero_history_rows_have_zero_gradient(
    reduction: TemporalPoolingHeadReduction,
) -> None:
    num_heads = (
        1
        if reduction == TemporalPoolingHeadReduction.SINGLE_HEAD
        else 2
    )
    states = torch.randn(
        3,
        num_heads,
        H,
        dtype=torch.float64,
        requires_grad=True,
    )
    zero_mask = torch.tensor(
        [
            False,
            True,
            False,
        ],
        dtype=torch.bool,
    )

    reduced = reduce_temporal_heads(
        states,
        reduction,
        zero_history_mask=zero_mask,
    )
    reduced.sum().backward()

    assert states.grad is not None
    assert torch.equal(
        states.grad[
            1
        ],
        torch.zeros_like(
            states.grad[
                1
            ]
        ),
    )
    assert not torch.equal(
        states.grad[
            0
        ],
        torch.zeros_like(
            states.grad[
                0
            ]
        ),
    )


def test_reduction_does_not_mix_nodes() -> None:
    states = torch.randn(
        3,
        2,
        H,
        dtype=torch.float64,
    )

    before = reduce_temporal_heads(
        states,
        TemporalPoolingHeadReduction.CONCAT,
    )

    changed = states.clone()
    changed[
        0
    ] += 1000.0

    after = reduce_temporal_heads(
        changed,
        TemporalPoolingHeadReduction.CONCAT,
    )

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
# Head-reduction module
# =============================================================================


@pytest.mark.parametrize(
    (
        "config",
        "expected_output_dim",
    ),
    (
        (
            _single_config(),
            H,
        ),
        (
            _mean_config(),
            H,
        ),
        (
            _concat_config(),
            2 * H,
        ),
    ),
)
def test_head_reduction_builder_and_properties(
    config: TemporalAttentionConfig,
    expected_output_dim: int,
) -> None:
    module = build_temporal_head_reduction(
        config
    )

    assert isinstance(
        module,
        TemporalHeadReduction,
    )
    assert is_temporal_head_reduction(
        module
    )
    assert module.config is config
    assert module.sequence_dim == H
    assert module.num_heads == config.num_heads
    assert module.head_reduction == config.head_reduction
    assert module.output_dim == expected_output_dim
    assert tuple(
        module.parameters()
    ) == ()


def test_head_reduction_predicate_rejects_unrelated_module() -> None:
    assert not is_temporal_head_reduction(
        nn.Linear(
            H,
            H,
        )
    )
    assert not is_temporal_head_reduction(
        object()
    )


def test_head_reduction_module_matches_function() -> None:
    source = _encoding()
    weights = _weights(
        source,
        num_heads=2,
    )
    per_head = pool_temporal_sequence_per_head(
        weights,
        source,
    )
    zero_mask = _zero_history_mask(
        source
    )

    module = TemporalHeadReduction(
        _concat_config()
    )

    assert torch.equal(
        module(
            per_head,
            zero_history_mask=zero_mask,
        ),
        reduce_temporal_heads(
            per_head,
            TemporalPoolingHeadReduction.CONCAT,
            zero_history_mask=zero_mask,
        ),
    )


def test_head_reduction_module_repr_is_informative() -> None:
    representation = repr(
        TemporalHeadReduction(
            _concat_config()
        )
    )

    assert "sequence_dim" in representation
    assert "num_heads" in representation
    assert "head_reduction" in representation
    assert "output_dim" in representation
    assert "parameter_free=True" in representation


def test_head_reduction_module_rejects_head_count_mismatch() -> None:
    module = TemporalHeadReduction(
        _mean_config()
    )

    with pytest.raises(
        ValueError,
        match="head count",
    ):
        module(
            torch.zeros(
                N,
                3,
                H,
                dtype=torch.float64,
            )
        )


def test_head_reduction_module_rejects_hidden_dim_mismatch() -> None:
    module = TemporalHeadReduction(
        _mean_config()
    )

    with pytest.raises(
        ValueError,
        match="hidden dimension",
    ):
        module(
            torch.zeros(
                N,
                2,
                H + 1,
                dtype=torch.float64,
            )
        )


# =============================================================================
# Reduction validation failures
# =============================================================================


def test_reduction_rejects_wrong_rank() -> None:
    with pytest.raises(
        ValueError
    ):
        reduce_temporal_heads(
            torch.zeros(
                2,
                3,
                dtype=torch.float64,
            ),
            TemporalPoolingHeadReduction.MEAN,
        )


@pytest.mark.parametrize(
    "bad_reduction",
    (
        TemporalPoolingHeadReduction.WEIGHTED_MEAN,
        TemporalPoolingHeadReduction.CONCAT_PROJECTION,
        TemporalPoolingHeadReduction.OTHER,
    ),
)
def test_reduction_rejects_unsupported_policies(
    bad_reduction: TemporalPoolingHeadReduction,
) -> None:
    with pytest.raises(
        ValueError
    ):
        reduce_temporal_heads(
            torch.zeros(
                2,
                2,
                H,
                dtype=torch.float64,
            ),
            bad_reduction,
        )


def test_reduction_rejects_nonfinite_states() -> None:
    states = torch.zeros(
        2,
        2,
        H,
        dtype=torch.float64,
    )
    states[
        0,
        0,
        0
    ] = float(
        "nan"
    )

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        reduce_temporal_heads(
            states,
            TemporalPoolingHeadReduction.MEAN,
        )


def test_reduction_rejects_unsupported_dtype() -> None:
    with pytest.raises(
        ValueError
    ):
        reduce_temporal_heads(
            torch.zeros(
                2,
                2,
                H,
                dtype=torch.float16,
            ),
            TemporalPoolingHeadReduction.MEAN,
        )


def test_reduction_rejects_wrong_zero_history_mask_shape() -> None:
    states = torch.zeros(
        2,
        2,
        H,
        dtype=torch.float64,
    )

    with pytest.raises(
        ValueError
    ):
        reduce_temporal_heads(
            states,
            TemporalPoolingHeadReduction.MEAN,
            zero_history_mask=torch.zeros(
                3,
                dtype=torch.bool,
            ),
        )


def test_reduction_rejects_nonboolean_zero_history_mask() -> None:
    states = torch.zeros(
        2,
        2,
        H,
        dtype=torch.float64,
    )

    with pytest.raises(
        ValueError
    ):
        reduce_temporal_heads(
            states,
            TemporalPoolingHeadReduction.MEAN,
            zero_history_mask=torch.zeros(
                2,
                dtype=torch.int64,
            ),
        )


# =============================================================================
# Pooling-to-reduction integration
# =============================================================================


@pytest.mark.parametrize(
    (
        "config",
        "num_heads",
        "expected_shape",
    ),
    (
        (
            _single_config(),
            1,
            (
                N,
                H,
            ),
        ),
        (
            _mean_config(),
            2,
            (
                N,
                H,
            ),
        ),
        (
            _concat_config(),
            2,
            (
                N,
                2 * H,
            ),
        ),
    ),
)
def test_pooling_then_reduction_produces_configured_output_shape(
    config: TemporalAttentionConfig,
    num_heads: int,
    expected_shape: tuple[int, int],
) -> None:
    source = _encoding()
    weights = _weights(
        source,
        num_heads=num_heads,
    )

    per_head = pool_temporal_sequence_per_head(
        weights,
        source,
    )
    reduced = reduce_temporal_heads(
        per_head,
        config.head_reduction,
        zero_history_mask=_zero_history_mask(
            source
        ),
    )

    assert reduced.shape == expected_shape
    assert int(
        reduced.shape[
            1
        ]
    ) == config.output_dim
    assert torch.equal(
        reduced[
            1
        ],
        torch.zeros_like(
            reduced[
                1
            ]
        ),
    )


def test_complete_pooling_reduction_gradient_flow() -> None:
    source = _encoding(
        requires_grad=True
    )
    weights = _weights(
        source,
        num_heads=2,
        requires_grad=True,
    )

    per_head = pool_temporal_sequence_per_head(
        weights,
        source,
    )
    pooled_memory = reduce_temporal_heads(
        per_head,
        TemporalPoolingHeadReduction.CONCAT,
        zero_history_mask=_zero_history_mask(
            source
        ),
    )
    pooled_memory.sum().backward()

    assert source.encoded_sequence.grad is not None
    assert weights.grad is not None

    expanded_mask = _expanded_mask(
        source,
        num_heads=2,
    )

    assert torch.equal(
        source.encoded_sequence.grad[
            ~source.timestep_mask
        ],
        torch.zeros_like(
            source.encoded_sequence.grad[
                ~source.timestep_mask
            ]
        ),
    )
    assert torch.equal(
        weights.grad[
            ~expanded_mask
        ],
        torch.zeros_like(
            weights.grad[
                ~expanded_mask
            ]
        ),
    )
    assert torch.equal(
        source.encoded_sequence.grad[
            1
        ],
        torch.zeros_like(
            source.encoded_sequence.grad[
                1
            ]
        ),
    )
    assert torch.equal(
        weights.grad[
            1
        ],
        torch.zeros_like(
            weights.grad[
                1
            ]
        ),
    )


# =============================================================================
# Import boundaries
# =============================================================================


def test_importing_pooling_modules_does_not_import_deferred_packages() -> None:
    forbidden_suffixes = (
        ".baseline_encoders",
        ".recurrent_memory_encoder",
        ".transformer_encoder",
        ".hazard",
        ".urban_memory_encoder",
    )

    before = set(
        sys.modules
    )

    importlib.reload(
        pooling_module
    )
    importlib.reload(
        reduction_module
    )

    newly_loaded = set(
        sys.modules
    ) - before

    assert not any(
        module_name.endswith(
            forbidden_suffixes
        )
        for module_name in newly_loaded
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
        "num_heads",
    ),
    (
        (
            _single_config(),
            1,
        ),
        (
            _mean_config(),
            2,
        ),
        (
            _concat_config(),
            2,
        ),
    ),
)
def test_cuda_pooling_and_reduction(
    config: TemporalAttentionConfig,
    num_heads: int,
) -> None:
    source = _encoding(
        dtype=torch.float32,
        device="cuda",
    )
    weights = _weights(
        source,
        num_heads=num_heads,
    )

    pooling = TemporalWeightedPooling().to(
        device="cuda"
    )
    reduction = TemporalHeadReduction(
        config
    ).to(
        device="cuda"
    )

    per_head = pooling(
        weights,
        source,
    )
    pooled_memory = reduction(
        per_head,
        zero_history_mask=_zero_history_mask(
            source
        ),
    )

    assert per_head.device.type == "cuda"
    assert pooled_memory.device.type == "cuda"
    assert pooled_memory.shape == (
        N,
        config.output_dim,
    )
