"""
Consolidated Phase 8 tests for temporal scoring and masked normalization.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    temporal_attention/
                        test_temporal_scoring_normalization.py

Modules under test:
    memory/temporal_attention/score_functions.py
    memory/temporal_attention/masked_normalization.py

The suite freezes:

- the three initial score modes;
- exact score shapes ``[N, A, T]``;
- scaled-dot-product equations;
- deterministic masked-mean query context;
- score-function parameter counts;
- exact-zero padded logits;
- finite zero-history logits;
- absence of cross-node mixing;
- masked-softmax polarity and normalization;
- exact-zero invalid-timestep mass;
- exact-zero all-masked rows;
- rejection of nonfinite logits before masking;
- gradients through valid positions only;
- float32, float64, CPU, and CUDA behavior;
- builders, aliases, public exports, and thin execution helpers.
"""

from __future__ import annotations

import importlib
import math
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
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.masked_normalization as normalization_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.score_functions as score_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.masked_normalization import (
    DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE,
    DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE,
    MASKED_TEMPORAL_NORMALIZATION_AXIS_ORDER,
    MASKED_TEMPORAL_NORMALIZATION_FINITE_INPUT_POLICY,
    MASKED_TEMPORAL_NORMALIZATION_GRADIENT_POLICY,
    MASKED_TEMPORAL_NORMALIZATION_IMPLEMENTATION_VERSION,
    MASKED_TEMPORAL_NORMALIZATION_MASK_POLARITY,
    MASKED_TEMPORAL_NORMALIZATION_NONEMPTY_POLICY,
    MASKED_TEMPORAL_NORMALIZATION_PADDING_POLICY,
    MASKED_TEMPORAL_NORMALIZATION_SCIENTIFIC_INTERPRETATION,
    MASKED_TEMPORAL_NORMALIZATION_SUPPORTED_DTYPES,
    MASKED_TEMPORAL_NORMALIZATION_ZERO_HISTORY_POLICY,
    MaskedTemporalNormalizer,
    MaskedTemporalSoftmax,
    masked_temporal_softmax,
    maximum_invalid_temporal_mass,
    maximum_temporal_row_normalization_error,
    normalize_temporal_scores,
    temporal_row_mass,
    temporal_weight_row_mass,
    validate_normalized_temporal_weights,
    validate_temporal_weights,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.score_functions import (
    TEMPORAL_SCORE_FUNCTIONS_CONDITIONED_QUERY_POLICY,
    TEMPORAL_SCORE_FUNCTIONS_GLOBAL_QUERY_POLICY,
    TEMPORAL_SCORE_FUNCTIONS_IMPLEMENTATION_VERSION,
    TEMPORAL_SCORE_FUNCTIONS_KEY_POLICY,
    TEMPORAL_SCORE_FUNCTIONS_OUTPUT_AXIS_ORDER,
    TEMPORAL_SCORE_FUNCTIONS_PADDING_POLICY,
    TEMPORAL_SCORE_FUNCTIONS_SCALE_POLICY,
    TEMPORAL_SCORE_FUNCTIONS_SCIENTIFIC_INTERPRETATION,
    TEMPORAL_SCORE_FUNCTIONS_SCORE_FAMILY,
    TEMPORAL_SCORE_FUNCTIONS_SUPPORTED_DTYPES,
    TEMPORAL_SCORE_FUNCTIONS_UNIFORM_POLICY,
    TEMPORAL_SCORE_FUNCTIONS_ZERO_HISTORY_POLICY,
    ConditionedTemporalScorer,
    GlobalQueryTemporalScorer,
    LearnedGlobalQueryTemporalScorer,
    MaskedMeanConditionedTemporalScorer,
    TEMPORAL_SCORE_FUNCTION_TYPES,
    TemporalScoreFunctionModule,
    UniformTemporalScoreFunction,
    UniformTemporalScorer,
    build_temporal_score_function,
    build_temporal_scorer,
    compute_temporal_scores,
    is_temporal_score_function,
    masked_mean_temporal_context,
    score_temporal_sequence,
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
        "This factory uses padding and therefore does not support "
        "padding_direction='none'."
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
            source_fingerprint="score-normalization-node-axis",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=(
                "feature-0",
                "feature-1",
                "feature-2",
                "feature-3",
            ),
            source_fingerprint="score-normalization-feature-axis",
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="score-normalization-panel",
            source_kind="historical-node-sequence",
            source_fingerprint="score-normalization-source",
            preprocessing_fingerprint=(
                "score-normalization-preprocessing"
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
        architecture_fingerprint="score-test-identity-architecture",
        configuration_fingerprint="score-test-identity-config",
        implementation_version="0.1",
    )
    lineage = MemoryExecutionLineage(
        operation_name="encode_score_test_identity",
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


def _config(
    score_mode: TemporalAttentionScoreMode | str,
    *,
    num_heads: int,
    head_reduction: TemporalPoolingHeadReduction | str,
) -> TemporalAttentionConfig:
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=score_mode,
        num_heads=num_heads,
        head_reduction=head_reduction,
        zero_history_policy=TemporalPoolingZeroHistoryPolicy.ZERO,
    )


def _uniform_config() -> TemporalAttentionConfig:
    return _config(
        TemporalAttentionScoreMode.UNIFORM,
        num_heads=1,
        head_reduction=TemporalPoolingHeadReduction.SINGLE_HEAD,
    )


def _global_config(
    *,
    num_heads: int = 2,
) -> TemporalAttentionConfig:
    return _config(
        TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY,
        num_heads=num_heads,
        head_reduction=(
            TemporalPoolingHeadReduction.SINGLE_HEAD
            if num_heads == 1
            else TemporalPoolingHeadReduction.MEAN
        ),
    )


def _conditioned_config(
    *,
    num_heads: int = 2,
) -> TemporalAttentionConfig:
    return _config(
        TemporalAttentionScoreMode.MASKED_MEAN_CONDITIONED_QUERY,
        num_heads=num_heads,
        head_reduction=(
            TemporalPoolingHeadReduction.SINGLE_HEAD
            if num_heads == 1
            else TemporalPoolingHeadReduction.CONCAT
        ),
    )


def _expanded_mask(
    source_encoding: TemporalSequenceEncoding,
    *,
    num_heads: int,
) -> torch.Tensor:
    return (
        source_encoding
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


# =============================================================================
# Published identity and public exports
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        TEMPORAL_SCORE_FUNCTIONS_IMPLEMENTATION_VERSION,
        TEMPORAL_SCORE_FUNCTIONS_OUTPUT_AXIS_ORDER,
        TEMPORAL_SCORE_FUNCTIONS_SCORE_FAMILY,
        TEMPORAL_SCORE_FUNCTIONS_SCALE_POLICY,
        TEMPORAL_SCORE_FUNCTIONS_KEY_POLICY,
        TEMPORAL_SCORE_FUNCTIONS_UNIFORM_POLICY,
        TEMPORAL_SCORE_FUNCTIONS_GLOBAL_QUERY_POLICY,
        TEMPORAL_SCORE_FUNCTIONS_CONDITIONED_QUERY_POLICY,
        TEMPORAL_SCORE_FUNCTIONS_ZERO_HISTORY_POLICY,
        TEMPORAL_SCORE_FUNCTIONS_PADDING_POLICY,
        TEMPORAL_SCORE_FUNCTIONS_SCIENTIFIC_INTERPRETATION,
        MASKED_TEMPORAL_NORMALIZATION_IMPLEMENTATION_VERSION,
        MASKED_TEMPORAL_NORMALIZATION_AXIS_ORDER,
        MASKED_TEMPORAL_NORMALIZATION_MASK_POLARITY,
        MASKED_TEMPORAL_NORMALIZATION_NONEMPTY_POLICY,
        MASKED_TEMPORAL_NORMALIZATION_ZERO_HISTORY_POLICY,
        MASKED_TEMPORAL_NORMALIZATION_PADDING_POLICY,
        MASKED_TEMPORAL_NORMALIZATION_FINITE_INPUT_POLICY,
        MASKED_TEMPORAL_NORMALIZATION_GRADIENT_POLICY,
        MASKED_TEMPORAL_NORMALIZATION_SCIENTIFIC_INTERPRETATION,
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
    assert TEMPORAL_SCORE_FUNCTIONS_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )
    assert MASKED_TEMPORAL_NORMALIZATION_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )


def test_default_normalization_tolerances_are_positive() -> None:
    assert DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE > 0.0
    assert DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE > 0.0


def test_score_aliases_are_exact() -> None:
    assert UniformTemporalScoreFunction is UniformTemporalScorer
    assert GlobalQueryTemporalScorer is (
        LearnedGlobalQueryTemporalScorer
    )
    assert ConditionedTemporalScorer is (
        MaskedMeanConditionedTemporalScorer
    )
    assert build_temporal_scorer is build_temporal_score_function
    assert compute_temporal_scores is score_temporal_sequence


def test_normalization_aliases_are_exact() -> None:
    assert MaskedTemporalNormalizer is MaskedTemporalSoftmax
    assert normalize_temporal_scores is masked_temporal_softmax
    assert validate_temporal_weights is (
        validate_normalized_temporal_weights
    )
    assert temporal_row_mass is temporal_weight_row_mass


@pytest.mark.parametrize(
    "module",
    (
        score_module,
        normalization_module,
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
# Builders, predicates, and module parameters
# =============================================================================


@pytest.mark.parametrize(
    (
        "config",
        "expected_type",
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
def test_score_builder_dispatch(
    config: TemporalAttentionConfig,
    expected_type: type[nn.Module],
) -> None:
    scorer = build_temporal_score_function(
        config
    )

    assert isinstance(
        scorer,
        expected_type,
    )
    assert scorer.config is config
    assert is_temporal_score_function(
        scorer
    )
    assert isinstance(
        scorer,
        TEMPORAL_SCORE_FUNCTION_TYPES,
    )


def test_score_builder_returns_fresh_modules() -> None:
    config = _global_config()
    first = build_temporal_score_function(
        config
    )
    second = build_temporal_score_function(
        config
    )

    assert first is not second
    assert first.global_queries is not second.global_queries


@pytest.mark.parametrize(
    "bad_config",
    (
        None,
        object(),
        "uniform",
    ),
)
def test_score_builder_rejects_wrong_config_type(
    bad_config: object,
) -> None:
    with pytest.raises(
        TypeError
    ):
        build_temporal_score_function(
            bad_config  # type: ignore[arg-type]
        )


def test_score_predicate_rejects_unrelated_modules() -> None:
    assert not is_temporal_score_function(
        nn.Linear(
            H,
            H,
        )
    )
    assert not is_temporal_score_function(
        object()
    )


@pytest.mark.parametrize(
    (
        "scorer",
        "expected_parameter_count",
    ),
    (
        (
            UniformTemporalScorer(
                _uniform_config()
            ),
            0,
        ),
        (
            LearnedGlobalQueryTemporalScorer(
                _global_config()
            ),
            2 * H,
        ),
        (
            MaskedMeanConditionedTemporalScorer(
                _conditioned_config()
            ),
            (2 * H * H) + (2 * H),
        ),
    ),
)
def test_score_parameter_counts_are_exact(
    scorer: nn.Module,
    expected_parameter_count: int,
) -> None:
    assert sum(
        parameter.numel()
        for parameter in scorer.parameters()
    ) == expected_parameter_count


def test_uniform_scorer_is_parameter_free() -> None:
    scorer = UniformTemporalScorer(
        _uniform_config()
    )

    assert tuple(
        scorer.parameters()
    ) == ()


def test_global_query_parameter_shape_is_exact() -> None:
    scorer = LearnedGlobalQueryTemporalScorer(
        _global_config(
            num_heads=3
        )
    )

    assert tuple(
        scorer.global_queries.shape
    ) == (
        3,
        H,
    )


def test_conditioned_projection_shape_and_bias_are_exact() -> None:
    scorer = MaskedMeanConditionedTemporalScorer(
        _conditioned_config(
            num_heads=3
        )
    )

    assert scorer.query_projection.in_features == H
    assert scorer.query_projection.out_features == 3 * H
    assert scorer.query_projection.bias is not None


# =============================================================================
# Deterministic masked-mean context
# =============================================================================


@pytest.mark.parametrize(
    "padding_direction",
    (
        TemporalPaddingDirection.RIGHT,
        TemporalPaddingDirection.LEFT,
    ),
)
def test_masked_mean_context_is_padding_direction_invariant(
    padding_direction: TemporalPaddingDirection,
) -> None:
    source = _encoding(
        padding_direction=padding_direction,
    )
    context = masked_mean_temporal_context(
        source
    )

    assert context.shape == (
        N,
        H,
    )

    expected_node_zero = torch.tensor(
        [
            11.0,
            12.0,
            13.0,
            14.0,
        ],
        dtype=source.dtype,
        device=source.device,
    )
    expected_node_two = torch.tensor(
        [
            216.0,
            217.0,
            218.0,
            219.0,
        ],
        dtype=source.dtype,
        device=source.device,
    )

    assert torch.allclose(
        context[
            0
        ],
        expected_node_zero,
    )
    assert torch.equal(
        context[
            1
        ],
        torch.zeros_like(
            context[
                1
            ]
        ),
    )
    assert torch.allclose(
        context[
            2
        ],
        expected_node_two,
    )


def test_masked_mean_context_has_zero_padding_gradient() -> None:
    source = _encoding(
        requires_grad=True
    )
    context = masked_mean_temporal_context(
        source
    )
    context.sum().backward()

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


# =============================================================================
# Uniform score function
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_uniform_scores_are_exact_zero(
    dtype: torch.dtype,
) -> None:
    source = _encoding(
        dtype=dtype
    )
    scorer = UniformTemporalScorer(
        _uniform_config()
    )
    scores = scorer(
        source
    )

    assert scores.shape == (
        N,
        1,
        T,
    )
    assert scores.dtype == dtype
    assert scores.device == source.device
    assert torch.equal(
        scores,
        torch.zeros_like(
            scores
        ),
    )


def test_uniform_scores_support_all_zero_batch() -> None:
    source = _encoding(
        all_zero=True
    )
    scores = UniformTemporalScorer(
        _uniform_config()
    )(
        source
    )

    assert torch.equal(
        scores,
        torch.zeros_like(
            scores
        ),
    )


# =============================================================================
# Learned global-query score function
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_global_query_scores_match_scaled_dot_product(
    dtype: torch.dtype,
) -> None:
    source = _encoding(
        dtype=dtype
    )
    scorer = LearnedGlobalQueryTemporalScorer(
        _global_config()
    ).to(
        dtype=dtype
    )

    with torch.no_grad():
        scorer.global_queries.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ],
                dtype=dtype,
            )
        )

    scores = scorer(
        source
    )

    expected = torch.einsum(
        "ah,nth->nat",
        scorer.global_queries,
        source.encoded_sequence,
    ) / math.sqrt(
        float(
            H
        )
    )
    expected = expected.masked_fill(
        ~source.timestep_mask.unsqueeze(
            1
        ),
        0.0,
    )

    assert scores.shape == (
        N,
        2,
        T,
    )
    assert torch.allclose(
        scores,
        expected,
    )


def test_global_query_scores_are_zero_for_zero_history_node() -> None:
    source = _encoding()
    scorer = LearnedGlobalQueryTemporalScorer(
        _global_config()
    ).to(
        dtype=source.dtype
    )

    scores = scorer(
        source
    )

    assert torch.equal(
        scores[
            1
        ],
        torch.zeros_like(
            scores[
                1
            ]
        ),
    )


def test_global_query_gradient_excludes_padding() -> None:
    source = _encoding(
        requires_grad=True
    )
    scorer = LearnedGlobalQueryTemporalScorer(
        _global_config()
    ).to(
        dtype=source.dtype
    )

    scores = scorer(
        source
    )
    scores.sum().backward()

    assert scorer.global_queries.grad is not None
    assert source.encoded_sequence.grad is not None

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


# =============================================================================
# Masked-mean-conditioned score function
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_conditioned_scores_match_explicit_equation(
    dtype: torch.dtype,
) -> None:
    source = _encoding(
        dtype=dtype
    )
    scorer = MaskedMeanConditionedTemporalScorer(
        _conditioned_config()
    ).to(
        dtype=dtype
    )

    with torch.no_grad():
        scorer.query_projection.weight.copy_(
            torch.arange(
                2 * H * H,
                dtype=dtype,
            ).reshape(
                2 * H,
                H,
            ) / 100.0
        )
        scorer.query_projection.bias.copy_(
            torch.arange(
                2 * H,
                dtype=dtype,
            ) / 10.0
        )

    context = masked_mean_temporal_context(
        source
    )
    explicit_queries = scorer.query_projection(
        context
    ).reshape(
        N,
        2,
        H,
    )

    built_queries = scorer.build_queries(
        source
    )

    assert torch.allclose(
        built_queries,
        explicit_queries,
    )

    scores = scorer(
        source
    )
    expected = torch.einsum(
        "nah,nth->nat",
        explicit_queries,
        source.encoded_sequence,
    ) / math.sqrt(
        float(
            H
        )
    )
    expected = expected.masked_fill(
        ~source.timestep_mask.unsqueeze(
            1
        ),
        0.0,
    )

    assert scores.shape == (
        N,
        2,
        T,
    )
    assert torch.allclose(
        scores,
        expected,
    )


def test_conditioned_scores_are_zero_for_zero_history_node_even_with_bias() -> None:
    source = _encoding()
    scorer = MaskedMeanConditionedTemporalScorer(
        _conditioned_config()
    ).to(
        dtype=source.dtype
    )

    with torch.no_grad():
        scorer.query_projection.weight.fill_(
            1.0
        )
        scorer.query_projection.bias.fill_(
            9.0
        )

    queries = scorer.build_queries(
        source
    )
    scores = scorer(
        source
    )

    assert not torch.equal(
        queries[
            1
        ],
        torch.zeros_like(
            queries[
                1
            ]
        ),
    )
    assert torch.equal(
        scores[
            1
        ],
        torch.zeros_like(
            scores[
                1
            ]
        ),
    )


def test_conditioned_gradient_excludes_padding() -> None:
    source = _encoding(
        requires_grad=True
    )
    scorer = MaskedMeanConditionedTemporalScorer(
        _conditioned_config()
    ).to(
        dtype=source.dtype
    )

    scorer(
        source
    ).sum().backward()

    assert scorer.query_projection.weight.grad is not None
    assert scorer.query_projection.bias.grad is not None
    assert source.encoded_sequence.grad is not None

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


def test_conditioned_scores_do_not_mix_nodes() -> None:
    source = _encoding()
    scorer = MaskedMeanConditionedTemporalScorer(
        _conditioned_config()
    ).to(
        dtype=source.dtype
    )

    before = scorer(
        source
    ).detach()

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

    after = scorer(
        changed_source
    ).detach()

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
# Thin score execution helper and hooks
# =============================================================================


@pytest.mark.parametrize(
    "scorer",
    (
        UniformTemporalScorer(
            _uniform_config()
        ),
        LearnedGlobalQueryTemporalScorer(
            _global_config()
        ).to(
            dtype=torch.float64
        ),
        MaskedMeanConditionedTemporalScorer(
            _conditioned_config()
        ).to(
            dtype=torch.float64
        ),
    ),
)
def test_score_execution_helper_preserves_module_call_hooks(
    scorer: TemporalScoreFunctionModule,
) -> None:
    source = _encoding()
    called = {
        "value": False,
    }

    def hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        _output: torch.Tensor,
    ) -> None:
        called[
            "value"
        ] = True

    handle = scorer.register_forward_hook(
        hook
    )
    try:
        scores = score_temporal_sequence(
            scorer,
            source,
        )
    finally:
        handle.remove()

    assert called[
        "value"
    ]
    assert scores.shape == (
        N,
        scorer.num_heads,
        T,
    )


def test_score_execution_helper_rejects_wrong_module() -> None:
    with pytest.raises(
        TypeError
    ):
        score_temporal_sequence(
            nn.Linear(
                H,
                H,
            ),  # type: ignore[arg-type]
            _encoding(),
        )


def test_score_execution_helper_rejects_wrong_source() -> None:
    with pytest.raises(
        TypeError
    ):
        score_temporal_sequence(
            UniformTemporalScorer(
                _uniform_config()
            ),
            object(),  # type: ignore[arg-type]
        )


# =============================================================================
# Masked normalization semantics
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_masked_softmax_normalizes_valid_positions_only(
    dtype: torch.dtype,
) -> None:
    mask = torch.tensor(
        [
            [True, True, False, False],
            [False, False, False, False],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    scores = torch.tensor(
        [
            [
                [1.0, 2.0, 100.0, -100.0],
                [2.0, 1.0, 50.0, -50.0],
            ],
            [
                [5.0, 6.0, 7.0, 8.0],
                [8.0, 7.0, 6.0, 5.0],
            ],
            [
                [0.0, 1.0, 2.0, 3.0],
                [3.0, 2.0, 1.0, 0.0],
            ],
        ],
        dtype=dtype,
    )

    weights = masked_temporal_softmax(
        scores,
        mask,
    )

    expanded = mask.unsqueeze(
        1
    ).expand_as(
        weights
    )

    assert weights.shape == scores.shape
    assert weights.dtype == dtype
    assert torch.equal(
        weights[
            ~expanded
        ],
        torch.zeros_like(
            weights[
                ~expanded
            ]
        ),
    )

    row_mass = temporal_weight_row_mass(
        weights
    )

    assert torch.allclose(
        row_mass[
            [0, 2]
        ],
        torch.ones_like(
            row_mass[
                [0, 2]
            ]
        ),
    )
    assert torch.equal(
        row_mass[
            1
        ],
        torch.zeros_like(
            row_mass[
                1
            ]
        ),
    )

    validate_normalized_temporal_weights(
        weights,
        mask,
    )


@pytest.mark.parametrize(
    "valid_length",
    (
        1,
        2,
        4,
    ),
)
def test_uniform_logits_produce_uniform_valid_weights(
    valid_length: int,
) -> None:
    mask = torch.zeros(
        1,
        T,
        dtype=torch.bool,
    )
    mask[
        0,
        :valid_length,
    ] = True

    scores = torch.zeros(
        1,
        1,
        T,
        dtype=torch.float64,
    )

    weights = masked_temporal_softmax(
        scores,
        mask,
    )

    assert torch.allclose(
        weights[
            0,
            0,
            :valid_length,
        ],
        torch.full(
            (
                valid_length,
            ),
            1.0 / float(
                valid_length
            ),
            dtype=torch.float64,
        ),
    )
    assert torch.equal(
        weights[
            0,
            0,
            valid_length:,
        ],
        torch.zeros_like(
            weights[
                0,
                0,
                valid_length:
            ]
        ),
    )


def test_all_masked_batch_returns_exact_zero_weights() -> None:
    scores = torch.randn(
        N,
        3,
        T,
        dtype=torch.float64,
    )
    mask = torch.zeros(
        N,
        T,
        dtype=torch.bool,
    )

    weights = masked_temporal_softmax(
        scores,
        mask,
    )

    assert torch.equal(
        weights,
        torch.zeros_like(
            weights
        ),
    )
    assert torch.equal(
        temporal_weight_row_mass(
            weights
        ),
        torch.zeros(
            N,
            3,
            dtype=torch.float64,
        ),
    )


def test_masked_softmax_is_shift_invariant_on_valid_positions() -> None:
    scores = torch.tensor(
        [
            [
                [1.0, 2.0, 7.0],
            ],
        ],
        dtype=torch.float64,
    )
    mask = torch.tensor(
        [
            [True, True, False],
        ],
        dtype=torch.bool,
    )

    first = masked_temporal_softmax(
        scores,
        mask,
    )
    shifted = scores.clone()
    shifted[
        0,
        0,
        :2,
    ] += 1000.0
    second = masked_temporal_softmax(
        shifted,
        mask,
    )

    assert torch.allclose(
        first,
        second,
    )


# =============================================================================
# Masked normalization gradients
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_masked_softmax_gradients_are_zero_at_invalid_positions(
    dtype: torch.dtype,
) -> None:
    mask = torch.tensor(
        [
            [True, True, False],
            [False, False, False],
        ],
        dtype=torch.bool,
    )
    scores = torch.tensor(
        [
            [
                [1.0, 2.0, 9.0],
                [2.0, 1.0, 8.0],
            ],
            [
                [3.0, 4.0, 5.0],
                [5.0, 4.0, 3.0],
            ],
        ],
        dtype=dtype,
        requires_grad=True,
    )

    weights = masked_temporal_softmax(
        scores,
        mask,
    )

    objective = (
        weights
        * torch.tensor(
            [
                0.0,
                1.0,
                2.0,
            ],
            dtype=dtype,
        ).view(
            1,
            1,
            3,
        )
    ).sum()
    objective.backward()

    expanded = mask.unsqueeze(
        1
    ).expand_as(
        scores
    )

    assert scores.grad is not None
    assert torch.equal(
        scores.grad[
            ~expanded
        ],
        torch.zeros_like(
            scores.grad[
                ~expanded
            ]
        ),
    )
    assert torch.equal(
        scores.grad[
            1
        ],
        torch.zeros_like(
            scores.grad[
                1
            ]
        ),
    )
    assert not torch.equal(
        scores.grad[
            0,
            :,
            :2
        ],
        torch.zeros_like(
            scores.grad[
                0,
                :,
                :2
            ]
        ),
    )


def test_masked_softmax_does_not_detach_weights() -> None:
    scores = torch.randn(
        2,
        2,
        3,
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.tensor(
        [
            [True, True, False],
            [True, True, True],
        ],
        dtype=torch.bool,
    )

    weights = masked_temporal_softmax(
        scores,
        mask,
    )

    assert weights.requires_grad
    assert weights.grad_fn is not None


# =============================================================================
# Validation failures
# =============================================================================


@pytest.mark.parametrize(
    "bad_scores",
    (
        torch.zeros(
            2,
            3,
        ),
        torch.zeros(
            2,
            1,
            3,
            1,
        ),
    ),
)
def test_masked_softmax_rejects_wrong_score_rank(
    bad_scores: torch.Tensor,
) -> None:
    with pytest.raises(
        ValueError
    ):
        masked_temporal_softmax(
            bad_scores,
            torch.ones(
                2,
                3,
                dtype=torch.bool,
            ),
        )


def test_masked_softmax_rejects_wrong_mask_rank() -> None:
    with pytest.raises(
        ValueError
    ):
        masked_temporal_softmax(
            torch.zeros(
                2,
                1,
                3,
            ),
            torch.ones(
                2,
                1,
                3,
                dtype=torch.bool,
            ),
        )


def test_masked_softmax_rejects_shape_mismatch() -> None:
    with pytest.raises(
        ValueError
    ):
        masked_temporal_softmax(
            torch.zeros(
                2,
                1,
                3,
            ),
            torch.ones(
                3,
                3,
                dtype=torch.bool,
            ),
        )


def test_masked_softmax_rejects_nonboolean_mask() -> None:
    with pytest.raises(
        ValueError
    ):
        masked_temporal_softmax(
            torch.zeros(
                2,
                1,
                3,
            ),
            torch.ones(
                2,
                3,
                dtype=torch.int64,
            ),
        )


@pytest.mark.parametrize(
    "bad_value",
    (
        float(
            "nan"
        ),
        float(
            "inf"
        ),
        float(
            "-inf"
        ),
    ),
)
def test_masked_softmax_rejects_nonfinite_scores_even_at_padding(
    bad_value: float,
) -> None:
    scores = torch.zeros(
        1,
        1,
        3,
        dtype=torch.float64,
    )
    mask = torch.tensor(
        [
            [True, True, False],
        ],
        dtype=torch.bool,
    )
    scores[
        0,
        0,
        2
    ] = bad_value

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        masked_temporal_softmax(
            scores,
            mask,
        )


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float16,
        torch.bfloat16,
        torch.int64,
    ),
)
def test_masked_softmax_rejects_unsupported_dtype(
    dtype: torch.dtype,
) -> None:
    with pytest.raises(
        ValueError
    ):
        masked_temporal_softmax(
            torch.zeros(
                1,
                1,
                2,
                dtype=dtype,
            ),
            torch.ones(
                1,
                2,
                dtype=torch.bool,
            ),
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
def test_normalization_rejects_invalid_tolerances(
    bad_tolerance: Any,
) -> None:
    scores = torch.zeros(
        1,
        1,
        2,
        dtype=torch.float64,
    )
    mask = torch.ones(
        1,
        2,
        dtype=torch.bool,
    )

    with pytest.raises(
        (
            TypeError,
            ValueError,
        )
    ):
        masked_temporal_softmax(
            scores,
            mask,
            absolute_tolerance=bad_tolerance,
        )


def test_weight_validator_rejects_negative_weight() -> None:
    weights = torch.tensor(
        [
            [
                [1.1, -0.1],
            ],
        ],
        dtype=torch.float64,
    )
    mask = torch.ones(
        1,
        2,
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="nonnegative",
    ):
        validate_normalized_temporal_weights(
            weights,
            mask,
        )


def test_weight_validator_rejects_invalid_timestep_mass() -> None:
    weights = torch.tensor(
        [
            [
                [0.5, 0.4, 0.1],
            ],
        ],
        dtype=torch.float64,
    )
    mask = torch.tensor(
        [
            [True, True, False],
        ],
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="exactly zero",
    ):
        validate_normalized_temporal_weights(
            weights,
            mask,
        )


def test_weight_validator_rejects_nonunit_nonempty_mass() -> None:
    weights = torch.tensor(
        [
            [
                [0.2, 0.2, 0.0],
            ],
        ],
        dtype=torch.float64,
    )
    mask = torch.tensor(
        [
            [True, True, False],
        ],
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="mass one",
    ):
        validate_normalized_temporal_weights(
            weights,
            mask,
        )


def test_weight_validator_rejects_zero_history_mass() -> None:
    weights = torch.tensor(
        [
            [
                [0.2, 0.8],
            ],
        ],
        dtype=torch.float64,
    )
    mask = torch.zeros(
        1,
        2,
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="exactly zero|zero-history",
    ):
        validate_normalized_temporal_weights(
            weights,
            mask,
        )


# =============================================================================
# Diagnostic helper functions
# =============================================================================


def test_row_mass_helper_returns_expected_shape_and_values() -> None:
    weights = torch.tensor(
        [
            [
                [0.25, 0.75],
                [0.5, 0.5],
            ],
        ],
        dtype=torch.float64,
    )

    mass = temporal_weight_row_mass(
        weights
    )

    assert mass.shape == (
        1,
        2,
    )
    assert torch.equal(
        mass,
        torch.ones_like(
            mass
        ),
    )


def test_maximum_error_helpers_are_exact_on_clean_weights() -> None:
    mask = torch.tensor(
        [
            [True, True, False],
            [False, False, False],
        ],
        dtype=torch.bool,
    )
    weights = torch.tensor(
        [
            [
                [0.4, 0.6, 0.0],
                [0.7, 0.3, 0.0],
            ],
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
        ],
        dtype=torch.float64,
    )

    assert maximum_invalid_temporal_mass(
        weights,
        mask,
    ) == 0.0
    assert maximum_temporal_row_normalization_error(
        weights,
        mask,
    ) == pytest.approx(
        0.0
    )


def test_maximum_error_helpers_detect_corruption() -> None:
    mask = torch.tensor(
        [
            [True, True, False],
        ],
        dtype=torch.bool,
    )
    weights = torch.tensor(
        [
            [
                [0.4, 0.5, 0.1],
            ],
        ],
        dtype=torch.float64,
    )

    assert maximum_invalid_temporal_mass(
        weights,
        mask,
    ) == pytest.approx(
        0.1
    )
    assert maximum_temporal_row_normalization_error(
        weights,
        mask,
    ) == pytest.approx(
        0.0
    )


def test_maximum_row_error_is_zero_for_all_masked_batch() -> None:
    weights = torch.zeros(
        2,
        3,
        4,
        dtype=torch.float64,
    )
    mask = torch.zeros(
        2,
        4,
        dtype=torch.bool,
    )

    assert maximum_temporal_row_normalization_error(
        weights,
        mask,
    ) == 0.0


# =============================================================================
# Module wrapper
# =============================================================================


def test_masked_softmax_module_is_parameter_free() -> None:
    module = MaskedTemporalSoftmax()

    assert tuple(
        module.parameters()
    ) == ()


def test_masked_softmax_module_matches_function() -> None:
    scores = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0],
            ],
        ],
        dtype=torch.float64,
    )
    mask = torch.tensor(
        [
            [True, True, False],
        ],
        dtype=torch.bool,
    )

    module = MaskedTemporalSoftmax()

    assert torch.equal(
        module(
            scores,
            mask,
        ),
        masked_temporal_softmax(
            scores,
            mask,
        ),
    )


def test_masked_softmax_module_repr_contains_tolerances() -> None:
    module = MaskedTemporalSoftmax(
        absolute_tolerance=1e-8,
        relative_tolerance=1e-5,
    )

    representation = repr(
        module
    )

    assert "absolute_tolerance" in representation
    assert "relative_tolerance" in representation


# =============================================================================
# Scorer-to-normalizer integration
# =============================================================================


@pytest.mark.parametrize(
    "scorer_factory",
    (
        lambda: UniformTemporalScorer(
            _uniform_config()
        ),
        lambda: LearnedGlobalQueryTemporalScorer(
            _global_config()
        ).to(
            dtype=torch.float64
        ),
        lambda: MaskedMeanConditionedTemporalScorer(
            _conditioned_config()
        ).to(
            dtype=torch.float64
        ),
    ),
)
def test_all_score_modes_normalize_to_valid_pooling_weights(
    scorer_factory: Callable[[], TemporalScoreFunctionModule],
) -> None:
    source = _encoding()
    scorer = scorer_factory()

    scores = score_temporal_sequence(
        scorer,
        source,
    )
    weights = masked_temporal_softmax(
        scores,
        source.timestep_mask,
    )

    validate_normalized_temporal_weights(
        weights,
        source.timestep_mask,
    )

    expanded = _expanded_mask(
        source,
        num_heads=scorer.num_heads,
    )

    assert torch.equal(
        weights[
            ~expanded
        ],
        torch.zeros_like(
            weights[
                ~expanded
            ]
        ),
    )
    assert torch.equal(
        weights[
            1
        ],
        torch.zeros_like(
            weights[
                1
            ]
        ),
    )


def test_uniform_scorer_plus_normalizer_equals_masked_mean_weights() -> None:
    source = _encoding()
    scores = UniformTemporalScorer(
        _uniform_config()
    )(
        source
    )
    weights = masked_temporal_softmax(
        scores,
        source.timestep_mask,
    )

    for node_index, length in enumerate(
        source.valid_lengths.tolist()
    ):
        valid_slots = torch.nonzero(
            source.timestep_mask[
                node_index
            ],
            as_tuple=False,
        ).flatten()

        if length == 0:
            assert torch.equal(
                weights[
                    node_index
                ],
                torch.zeros_like(
                    weights[
                        node_index
                    ]
                ),
            )
        else:
            assert torch.allclose(
                weights[
                    node_index,
                    0,
                    valid_slots,
                ],
                torch.full(
                    (
                        length,
                    ),
                    1.0 / float(
                        length
                    ),
                    dtype=source.dtype,
                    device=source.device,
                ),
            )


# =============================================================================
# Import boundaries
# =============================================================================


def test_importing_score_modules_does_not_import_deferred_packages() -> None:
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
        score_module
    )
    importlib.reload(
        normalization_module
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
        "scorer_factory",
        "config",
        "num_heads",
    ),
    (
        (
            lambda config, dtype, device: UniformTemporalScorer(
                config
            ).to(
                device=device,
            ),
            _uniform_config(),
            1,
        ),
        (
            lambda config, dtype, device: (
                LearnedGlobalQueryTemporalScorer(
                    config
                ).to(
                    device=device,
                    dtype=dtype,
                )
            ),
            _global_config(),
            2,
        ),
        (
            lambda config, dtype, device: (
                MaskedMeanConditionedTemporalScorer(
                    config
                ).to(
                    device=device,
                    dtype=dtype,
                )
            ),
            _conditioned_config(),
            2,
        ),
    ),
)
def test_cuda_scoring_and_normalization(
    scorer_factory,
    config: TemporalAttentionConfig,
    num_heads: int,
) -> None:
    scorer = scorer_factory(
        config,
        torch.float32,
        torch.device(
            "cuda"
        ),
    )

    source = _encoding(
        dtype=torch.float32,
        device="cuda",
    )

    scores = scorer(
        source
    )
    weights = masked_temporal_softmax(
        scores,
        source.timestep_mask,
    )

    assert scores.device.type == "cuda"
    assert weights.device.type == "cuda"
    assert scores.shape == (
        N,
        num_heads,
        T,
    )
    validate_normalized_temporal_weights(
        weights,
        source.timestep_mask,
    )
