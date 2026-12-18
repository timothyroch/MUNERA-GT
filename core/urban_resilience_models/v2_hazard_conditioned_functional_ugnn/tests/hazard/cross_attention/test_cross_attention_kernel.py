"""
Numerical contract tests for Phase 10 multihead hazard cross-attention.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                hazard/
                    cross_attention/
                        test_cross_attention_kernel.py

Module under test:
    hazard/cross_attention/multihead.py

The suite freezes the tensor-only numerical kernel before the public
``HazardCrossAttention`` facade is introduced. It verifies:

- exact scaled query-key dot-product equations;
- exact projected-value aggregation equations;
- a complete manually solvable two-head retrieval example;
- one-head helper behavior independent of orchestration configuration;
- deterministic head-major output ordering;
- exact projected-padding zeroing;
- exact attention-padding mass;
- exact zero-history weights and post-output-projection context;
- error-policy rejection of zero-history rows;
- no cross-node numerical or gradient mixing;
- zero gradients through padded and zero-history inputs;
- all four projection layers and the normalizer execute exactly once;
- train/eval equivalence because dropout is frozen off;
- state-dict round trips;
- float32, float64, CPU, and optional CUDA behavior;
- explicit rejection of unsupported future configuration choices;
- tensor-only kernel boundaries and controlled exports.

The shared configuration currently requires ``num_heads > 1`` for
``concat_projection``. Therefore the complete manually solved kernel example
uses two heads, while the independent score and value-aggregation helpers are
also checked with one head.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import pytest
import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    TemporalAttentionScoreKind,
    TemporalCrossAttentionConfig,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.hazard_queried_memory import (
    TemporalQueryRetrievalHeadReduction,
    TemporalQueryRetrievalKind,
    TemporalQueryRetrievalZeroHistoryPolicy,
)

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.multihead as multihead_module

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.masking import (
    maximum_projected_padding_magnitude,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.multihead import (
    HAZARD_CROSS_ATTENTION_ALL_ZERO_DIRECT_KERNEL_POLICY,
    HAZARD_CROSS_ATTENTION_ALL_ZERO_FACADE_POLICY,
    HAZARD_CROSS_ATTENTION_DROPOUT_POLICY,
    HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY,
    HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY,
    HAZARD_CROSS_ATTENTION_KERNEL_INPUT_POLICY,
    HAZARD_CROSS_ATTENTION_KERNEL_OUTPUT_POLICY,
    HAZARD_CROSS_ATTENTION_KERNEL_PIPELINE,
    HAZARD_CROSS_ATTENTION_MULTIHEAD_IMPLEMENTATION_VERSION,
    HAZARD_CROSS_ATTENTION_MULTIHEAD_SCIENTIFIC_INTERPRETATION,
    HAZARD_CROSS_ATTENTION_MULTIHEAD_SUPPORTED_DTYPES,
    HAZARD_CROSS_ATTENTION_NODE_MIXING_POLICY,
    HAZARD_CROSS_ATTENTION_NORMALIZATION_POLICY,
    HAZARD_CROSS_ATTENTION_PARAMETER_POLICY,
    HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY,
    HAZARD_CROSS_ATTENTION_SCORE_EQUATION,
    HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY,
    HAZARD_CROSS_ATTENTION_TEMPORAL_MIXING_POLICY,
    HAZARD_CROSS_ATTENTION_VALUE_AGGREGATION_EQUATION,
    HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY,
    HazardCrossAttentionKernel,
    HazardCrossAttentionMultiheadKernel,
    MultiheadHazardCrossAttention,
    TemporalHazardCrossAttentionKernel,
    aggregate_hazard_cross_attention_values,
    aggregate_projected_hazard_values,
    build_hazard_cross_attention_kernel,
    build_hazard_cross_attention_multihead_kernel,
    build_multihead_hazard_cross_attention,
    hazard_cross_attention_score_scale,
    is_hazard_cross_attention_multihead_kernel,
    run_hazard_cross_attention_kernel,
    run_hazard_cross_attention_multihead_kernel,
    run_multihead_hazard_cross_attention,
    scaled_dot_product_hazard_scores,
    scaled_hazard_query_key_scores,
    validate_attention_weight_value_alignment,
    validate_hazard_cross_attention_kernel_inputs,
    validate_hazard_cross_attention_kernel_output,
    validate_projected_query_key_alignment,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.normalization import (
    HazardCrossAttentionNormalizer,
    hazard_cross_attention_weight_row_mass,
    maximum_hazard_cross_attention_padding_mass,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.projections import (
    HazardCrossAttentionProjections,
    build_hazard_cross_attention_projections,
)


# =============================================================================
# Shared dimensions and fixtures
# =============================================================================


N = 3
T = 4
Q = 4
H = 6
A = 2
KEY_DIM = 8
VALUE_DIM = 6
R = 8


def _config(
    *,
    query_dim: int = Q,
    output_dim: int = R,
    num_heads: int = A,
    key_dim: int | None = KEY_DIM,
    value_dim: int | None = VALUE_DIM,
    use_bias: bool = True,
    zero_history_policy: (
        TemporalQueryRetrievalZeroHistoryPolicy
        | str
    ) = TemporalQueryRetrievalZeroHistoryPolicy.ZERO,
    score_kind: TemporalAttentionScoreKind | str = (
        TemporalAttentionScoreKind.SCALED_DOT_PRODUCT
    ),
    head_reduction: (
        TemporalQueryRetrievalHeadReduction
        | str
    ) = TemporalQueryRetrievalHeadReduction.CONCAT_PROJECTION,
    head_reduction_weights: tuple[float, ...] | None = None,
    attention_dropout: float = 0.0,
    output_dropout: float = 0.0,
) -> TemporalCrossAttentionConfig:
    return TemporalCrossAttentionConfig(
        retrieval_kind=(
            TemporalQueryRetrievalKind.MULTIHEAD_CROSS_ATTENTION
        ),
        query_dim=query_dim,
        output_dim=output_dim,
        num_heads=num_heads,
        head_reduction=head_reduction,
        head_reduction_weights=head_reduction_weights,
        score_kind=score_kind,
        key_dim=key_dim,
        value_dim=value_dim,
        attention_dropout=attention_dropout,
        output_dropout=output_dropout,
        use_bias=use_bias,
        zero_history_policy=zero_history_policy,
    )


def _mask(
    *,
    mixed: bool = True,
    all_zero: bool = False,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    if all_zero:
        return torch.zeros(
            N,
            T,
            dtype=torch.bool,
            device=device,
        )

    if mixed:
        return torch.tensor(
            [
                [True, True, True, False],
                [False, False, False, False],
                [True, True, True, True],
            ],
            dtype=torch.bool,
            device=device,
        )

    return torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, True],
        ],
        dtype=torch.bool,
        device=device,
    )


def _inputs(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    mixed: bool = True,
    all_zero: bool = False,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(104729)

    query = torch.randn(
        N,
        Q,
        dtype=dtype,
        device=device,
    )
    sequence = torch.randn(
        N,
        T,
        H,
        dtype=dtype,
        device=device,
    )
    mask = _mask(
        mixed=mixed,
        all_zero=all_zero,
        device=device,
    )

    if requires_grad:
        query.requires_grad_()
        sequence.requires_grad_()

    return query, sequence, mask


def _kernel(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    config: TemporalCrossAttentionConfig | None = None,
    sequence_dim: int = H,
) -> HazardCrossAttentionMultiheadKernel:
    if config is None:
        config = _config()

    return build_hazard_cross_attention_multihead_kernel(
        config,
        sequence_dim=sequence_dim,
    ).to(
        device=device,
        dtype=dtype,
    )


def _zero_all_projection_biases(
    module: HazardCrossAttentionMultiheadKernel,
) -> None:
    with torch.no_grad():
        for linear in (
            module.query_projection,
            module.key_projection,
            module.value_projection,
            module.output_projection,
        ):
            if linear.bias is not None:
                linear.bias.zero_()


def _copy_identity(
    linear: nn.Linear,
) -> None:
    if linear.in_features != linear.out_features:
        raise ValueError(
            "Identity initialization requires a square linear map."
        )

    with torch.no_grad():
        linear.weight.copy_(
            torch.eye(
                linear.in_features,
                dtype=linear.weight.dtype,
                device=linear.weight.device,
            )
        )
        if linear.bias is not None:
            linear.bias.zero_()


# =============================================================================
# Stable identity, policies, aliases, and boundaries
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        HAZARD_CROSS_ATTENTION_MULTIHEAD_IMPLEMENTATION_VERSION,
        HAZARD_CROSS_ATTENTION_KERNEL_INPUT_POLICY,
        HAZARD_CROSS_ATTENTION_KERNEL_OUTPUT_POLICY,
        HAZARD_CROSS_ATTENTION_SCORE_EQUATION,
        HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY,
        HAZARD_CROSS_ATTENTION_VALUE_AGGREGATION_EQUATION,
        HAZARD_CROSS_ATTENTION_NORMALIZATION_POLICY,
        HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY,
        HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY,
        HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY,
        HAZARD_CROSS_ATTENTION_ALL_ZERO_DIRECT_KERNEL_POLICY,
        HAZARD_CROSS_ATTENTION_ALL_ZERO_FACADE_POLICY,
        HAZARD_CROSS_ATTENTION_DROPOUT_POLICY,
        HAZARD_CROSS_ATTENTION_PARAMETER_POLICY,
        HAZARD_CROSS_ATTENTION_NODE_MIXING_POLICY,
        HAZARD_CROSS_ATTENTION_TEMPORAL_MIXING_POLICY,
        HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY,
        HAZARD_CROSS_ATTENTION_MULTIHEAD_SCIENTIFIC_INTERPRETATION,
    ),
)
def test_frozen_policy_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(value, str)
    assert value.strip()


def test_pipeline_order_is_frozen() -> None:
    assert HAZARD_CROSS_ATTENTION_KERNEL_PIPELINE == (
        "query_key_value_projection",
        "projected_key_value_padding_zeroing",
        "scaled_query_key_dot_product",
        "phase8_masked_temporal_normalization",
        "weighted_projected_value_aggregation",
        "head_major_concatenation",
        "output_projection",
        "post_projection_zero_history_zeroing",
    )


def test_supported_dtypes_are_float32_and_float64() -> None:
    assert HAZARD_CROSS_ATTENTION_MULTIHEAD_SUPPORTED_DTYPES == (
        torch.float32,
        torch.float64,
    )


def test_kernel_aliases_are_exact() -> None:
    assert HazardCrossAttentionKernel is (
        HazardCrossAttentionMultiheadKernel
    )
    assert MultiheadHazardCrossAttention is (
        HazardCrossAttentionMultiheadKernel
    )
    assert TemporalHazardCrossAttentionKernel is (
        HazardCrossAttentionMultiheadKernel
    )
    assert build_hazard_cross_attention_kernel is (
        build_hazard_cross_attention_multihead_kernel
    )
    assert build_multihead_hazard_cross_attention is (
        build_hazard_cross_attention_multihead_kernel
    )
    assert run_hazard_cross_attention_kernel is (
        run_hazard_cross_attention_multihead_kernel
    )
    assert run_multihead_hazard_cross_attention is (
        run_hazard_cross_attention_multihead_kernel
    )
    assert scaled_dot_product_hazard_scores is (
        scaled_hazard_query_key_scores
    )
    assert aggregate_projected_hazard_values is (
        aggregate_hazard_cross_attention_values
    )


def test_kernel_forward_boundary_is_tensor_only() -> None:
    signature = inspect.signature(
        HazardCrossAttentionMultiheadKernel.forward
    )

    assert tuple(signature.parameters) == (
        "self",
        "node_hazard_query",
        "encoded_sequence",
        "timestep_mask",
    )


def test_kernel_module_has_only_projection_and_normalizer_children() -> None:
    module = _kernel()

    assert tuple(
        name
        for name, _ in module.named_children()
    ) == (
        "projections",
        "normalizer",
    )
    assert isinstance(
        module.projections,
        HazardCrossAttentionProjections,
    )
    assert isinstance(
        module.normalizer,
        HazardCrossAttentionNormalizer,
    )


def test_builder_predicate_and_functional_wrapper() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    assert is_hazard_cross_attention_multihead_kernel(
        module
    )
    assert not is_hazard_cross_attention_multihead_kernel(
        nn.Identity()
    )

    expected = module(
        query,
        sequence,
        mask,
    )
    observed = run_hazard_cross_attention_multihead_kernel(
        module,
        query,
        sequence,
        mask,
    )

    assert torch.equal(
        observed[0],
        expected[0],
    )
    assert torch.equal(
        observed[1],
        expected[1],
    )


def test_functional_wrapper_rejects_wrong_module() -> None:
    query, sequence, mask = _inputs()

    with pytest.raises(
        TypeError,
        match="HazardCrossAttentionMultiheadKernel",
    ):
        run_hazard_cross_attention_multihead_kernel(
            nn.Identity(),  # type: ignore[arg-type]
            query,
            sequence,
            mask,
        )


def test_exports_are_valid_duplicate_free_and_public() -> None:
    exports = multihead_module.__all__

    assert isinstance(exports, tuple)
    assert exports
    assert len(exports) == len(set(exports))

    for name in exports:
        assert isinstance(name, str)
        assert name
        assert not name.startswith("_")
        assert hasattr(
            multihead_module,
            name,
        )


# =============================================================================
# Score scale and exact score equations
# =============================================================================


@pytest.mark.parametrize(
    ("dimension", "expected"),
    (
        (1, 1.0),
        (2, 1.0 / math.sqrt(2.0)),
        (4, 0.5),
        (16, 0.25),
    ),
)
def test_score_scale_is_inverse_square_root(
    dimension: int,
    expected: float,
) -> None:
    assert hazard_cross_attention_score_scale(
        dimension
    ) == pytest.approx(
        expected,
        rel=0.0,
        abs=1e-15,
    )


@pytest.mark.parametrize(
    "bad_dimension",
    (
        0,
        -1,
    ),
)
def test_score_scale_rejects_nonpositive_dimension(
    bad_dimension: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="strictly positive",
    ):
        hazard_cross_attention_score_scale(
            bad_dimension
        )


def test_score_scale_rejects_boolean_dimension() -> None:
    with pytest.raises(
        TypeError,
        match="integer",
    ):
        hazard_cross_attention_score_scale(
            True  # type: ignore[arg-type]
        )


def test_manual_one_head_scaled_scores() -> None:
    query = torch.tensor(
        [
            [
                [1.0, 2.0],
            ],
        ],
        dtype=torch.float64,
    )
    keys = torch.tensor(
        [
            [
                [
                    [3.0, 4.0],
                    [5.0, 6.0],
                    [-1.0, 2.0],
                ],
            ],
        ],
        dtype=torch.float64,
    )

    observed = scaled_hazard_query_key_scores(
        query,
        keys,
    )
    expected = torch.tensor(
        [
            [
                [
                    11.0 / math.sqrt(2.0),
                    17.0 / math.sqrt(2.0),
                    3.0 / math.sqrt(2.0),
                ],
            ],
        ],
        dtype=torch.float64,
    )

    assert torch.allclose(
        observed,
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_multihead_scores_match_explicit_einsum_and_scale() -> None:
    torch.manual_seed(13)
    query = torch.randn(
        N,
        A,
        KEY_DIM // A,
        dtype=torch.float64,
    )
    keys = torch.randn(
        N,
        A,
        T,
        KEY_DIM // A,
        dtype=torch.float64,
    )

    observed = scaled_hazard_query_key_scores(
        query,
        keys,
    )
    expected = (
        torch.einsum(
            "nad,natd->nat",
            query,
            keys,
        )
        / math.sqrt(
            KEY_DIM // A
        )
    )

    assert torch.allclose(
        observed,
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_score_alignment_rejects_key_head_width_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="share Dk",
    ):
        validate_projected_query_key_alignment(
            torch.zeros(
                N,
                A,
                3,
                dtype=torch.float64,
            ),
            torch.zeros(
                N,
                A,
                T,
                4,
                dtype=torch.float64,
            ),
        )


def test_score_alignment_rejects_head_count_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="share N and A",
    ):
        validate_projected_query_key_alignment(
            torch.zeros(
                N,
                A,
                4,
                dtype=torch.float64,
            ),
            torch.zeros(
                N,
                A + 1,
                T,
                4,
                dtype=torch.float64,
            ),
        )


def test_score_alignment_rejects_dtype_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        validate_projected_query_key_alignment(
            torch.zeros(
                N,
                A,
                4,
                dtype=torch.float32,
            ),
            torch.zeros(
                N,
                A,
                T,
                4,
                dtype=torch.float64,
            ),
        )


def test_score_helper_rejects_nonfinite_projected_inputs() -> None:
    query = torch.zeros(
        N,
        A,
        4,
        dtype=torch.float64,
    )
    keys = torch.zeros(
        N,
        A,
        T,
        4,
        dtype=torch.float64,
    )
    keys[0, 0, 0, 0] = float("nan")

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        scaled_hazard_query_key_scores(
            query,
            keys,
        )


# =============================================================================
# Exact value aggregation equations
# =============================================================================


def test_manual_one_head_value_aggregation() -> None:
    weights = torch.tensor(
        [
            [
                [0.25, 0.75],
            ],
        ],
        dtype=torch.float64,
    )
    values = torch.tensor(
        [
            [
                [
                    [2.0, 4.0, 6.0],
                    [10.0, 20.0, 30.0],
                ],
            ],
        ],
        dtype=torch.float64,
    )

    observed = aggregate_hazard_cross_attention_values(
        weights,
        values,
    )
    expected = torch.tensor(
        [
            [
                [8.0, 16.0, 24.0],
            ],
        ],
        dtype=torch.float64,
    )

    assert torch.equal(
        observed,
        expected,
    )


def test_multihead_value_aggregation_matches_explicit_sum() -> None:
    torch.manual_seed(17)
    raw_weights = torch.rand(
        N,
        A,
        T,
        dtype=torch.float64,
    )
    weights = raw_weights / raw_weights.sum(
        dim=-1,
        keepdim=True,
    )
    values = torch.randn(
        N,
        A,
        T,
        VALUE_DIM // A,
        dtype=torch.float64,
    )

    observed = aggregate_hazard_cross_attention_values(
        weights,
        values,
    )
    expected = (
        weights.unsqueeze(-1)
        * values
    ).sum(dim=2)

    assert torch.allclose(
        observed,
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_value_alignment_rejects_temporal_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="share N, A, and T",
    ):
        validate_attention_weight_value_alignment(
            torch.zeros(
                N,
                A,
                T,
                dtype=torch.float64,
            ),
            torch.zeros(
                N,
                A,
                T + 1,
                3,
                dtype=torch.float64,
            ),
        )


def test_value_alignment_rejects_negative_weights() -> None:
    weights = torch.zeros(
        N,
        A,
        T,
        dtype=torch.float64,
    )
    weights[0, 0, 0] = -0.1

    with pytest.raises(
        ValueError,
        match="nonnegative",
    ):
        validate_attention_weight_value_alignment(
            weights,
            torch.zeros(
                N,
                A,
                T,
                3,
                dtype=torch.float64,
            ),
        )


def test_value_alignment_rejects_dtype_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        validate_attention_weight_value_alignment(
            torch.zeros(
                N,
                A,
                T,
                dtype=torch.float32,
            ),
            torch.zeros(
                N,
                A,
                T,
                3,
                dtype=torch.float64,
            ),
        )


# =============================================================================
# Complete manual two-head numerical example
# =============================================================================


def test_complete_two_head_kernel_matches_manual_equation() -> None:
    config = _config(
        query_dim=4,
        output_dim=4,
        num_heads=2,
        key_dim=4,
        value_dim=4,
        use_bias=True,
    )
    module = _kernel(
        config=config,
        sequence_dim=4,
    )

    _copy_identity(
        module.query_projection
    )
    _copy_identity(
        module.key_projection
    )
    _copy_identity(
        module.value_projection
    )
    _copy_identity(
        module.output_projection
    )

    query = torch.tensor(
        [
            [1.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    sequence = torch.tensor(
        [
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
            ],
        ],
        dtype=torch.float64,
    )
    mask = torch.tensor(
        [
            [True, True],
        ],
        dtype=torch.bool,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    scale = 1.0 / math.sqrt(2.0)

    expected_head_0 = torch.softmax(
        torch.tensor(
            [scale, 0.0],
            dtype=torch.float64,
        ),
        dim=0,
    )
    expected_head_1 = torch.softmax(
        torch.tensor(
            [0.0, scale],
            dtype=torch.float64,
        ),
        dim=0,
    )
    expected_weights = torch.stack(
        (
            expected_head_0,
            expected_head_1,
        ),
        dim=0,
    ).unsqueeze(0)

    expected_retrieved = torch.tensor(
        [
            [
                expected_head_0[0],
                expected_head_0[1],
                expected_head_1[0],
                expected_head_1[1],
            ],
        ],
        dtype=torch.float64,
    )

    assert torch.allclose(
        weights,
        expected_weights,
        rtol=0.0,
        atol=1e-12,
    )
    assert torch.allclose(
        retrieved,
        expected_retrieved,
        rtol=0.0,
        atol=1e-12,
    )


def test_complete_manual_example_preserves_head_major_order() -> None:
    config = _config(
        query_dim=4,
        output_dim=4,
        num_heads=2,
        key_dim=4,
        value_dim=4,
    )
    module = _kernel(
        config=config,
        sequence_dim=4,
    )

    _copy_identity(module.query_projection)
    _copy_identity(module.key_projection)
    _copy_identity(module.value_projection)
    _copy_identity(module.output_projection)

    query = torch.zeros(
        1,
        4,
        dtype=torch.float64,
    )
    sequence = torch.tensor(
        [
            [
                [1.0, 2.0, 10.0, 20.0],
            ],
        ],
        dtype=torch.float64,
    )
    mask = torch.ones(
        1,
        1,
        dtype=torch.bool,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    assert torch.equal(
        weights,
        torch.ones_like(weights),
    )
    assert torch.equal(
        retrieved,
        torch.tensor(
            [
                [1.0, 2.0, 10.0, 20.0],
            ],
            dtype=torch.float64,
        ),
    )


# =============================================================================
# Complete kernel shape, dtype, and normalization contracts
# =============================================================================


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
@pytest.mark.parametrize(
    "use_bias",
    (
        True,
        False,
    ),
)
def test_complete_kernel_shapes_dtype_and_parameter_ownership(
    dtype: torch.dtype,
    use_bias: bool,
) -> None:
    config = _config(
        use_bias=use_bias
    )
    module = _kernel(
        dtype=dtype,
        config=config,
    )
    query, sequence, mask = _inputs(
        dtype=dtype,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    assert retrieved.shape == (
        N,
        R,
    )
    assert weights.shape == (
        N,
        A,
        T,
    )
    assert retrieved.dtype == dtype
    assert weights.dtype == dtype
    assert retrieved.device == query.device
    assert weights.device == query.device

    assert module.parameter_count == (
        module.projections.parameter_count
    )
    assert module.trainable_parameter_count == (
        module.projections.trainable_parameter_count
    )
    assert module.normalizer.parameter_count == 0


def test_attention_mass_is_one_for_nonempty_and_zero_for_empty_rows() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    _, weights = module(
        query,
        sequence,
        mask,
    )
    mass = hazard_cross_attention_weight_row_mass(
        weights
    )

    assert torch.allclose(
        mass[[0, 2]],
        torch.ones_like(
            mass[[0, 2]]
        ),
        rtol=0.0,
        atol=1e-12,
    )
    assert torch.equal(
        mass[1],
        torch.zeros_like(
            mass[1]
        ),
    )
    assert maximum_hazard_cross_attention_padding_mass(
        weights,
        mask,
    ) == 0.0


def test_stagewise_execution_matches_forward() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    (
        projected_query,
        keys,
        values,
    ) = module.project_and_mask(
        query,
        sequence,
        mask,
    )
    scores = module.compute_scores(
        projected_query,
        keys,
    )
    weights = module.normalize_scores(
        scores,
        mask,
    )
    per_head = module.aggregate_values(
        weights,
        values,
    )
    retrieved = module.project_retrieved_context(
        per_head,
        mask,
    )

    forward_retrieved, forward_weights = module(
        query,
        sequence,
        mask,
    )

    assert torch.equal(
        retrieved,
        forward_retrieved,
    )
    assert torch.equal(
        weights,
        forward_weights,
    )


def test_kernel_output_validator_accepts_real_output() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    validate_hazard_cross_attention_kernel_output(
        retrieved,
        weights,
        mask,
        num_heads=A,
        output_dim=R,
    )


def test_kernel_input_validator_accepts_real_inputs() -> None:
    query, sequence, mask = _inputs()

    validate_hazard_cross_attention_kernel_inputs(
        query,
        sequence,
        mask,
        query_dim=Q,
        sequence_dim=H,
    )


def test_kernel_input_validator_rejects_query_width() -> None:
    _, sequence, mask = _inputs()

    with pytest.raises(
        ValueError,
        match="query",
    ):
        validate_hazard_cross_attention_kernel_inputs(
            torch.zeros(
                N,
                Q + 1,
                dtype=torch.float64,
            ),
            sequence,
            mask,
            query_dim=Q,
            sequence_dim=H,
        )


def test_kernel_input_validator_rejects_non_boolean_mask() -> None:
    query, sequence, _ = _inputs()

    with pytest.raises(
        ValueError,
        match="torch.bool",
    ):
        validate_hazard_cross_attention_kernel_inputs(
            query,
            sequence,
            torch.ones(
                N,
                T,
                dtype=torch.float64,
            ),
            query_dim=Q,
            sequence_dim=H,
        )


def test_kernel_output_validator_rejects_nonzero_empty_context() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()
    retrieved, weights = module(
        query,
        sequence,
        mask,
    )
    changed = retrieved.clone()
    changed[1, 0] = 1.0

    with pytest.raises(
        ValueError,
        match="zero-history",
    ):
        validate_hazard_cross_attention_kernel_output(
            changed,
            weights,
            mask,
            num_heads=A,
            output_dim=R,
        )


def test_kernel_output_validator_rejects_wrong_weight_shape() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()
    retrieved, _ = module(
        query,
        sequence,
        mask,
    )

    with pytest.raises(
        ValueError,
        match=r"\[N, A, T\]",
    ):
        validate_hazard_cross_attention_kernel_output(
            retrieved,
            torch.zeros(
                N,
                A + 1,
                T,
                dtype=torch.float64,
            ),
            mask,
            num_heads=A,
            output_dim=R,
        )


# =============================================================================
# Exact padding and zero-history behavior
# =============================================================================


def test_projected_keys_and_values_are_exact_zero_at_padding_with_bias() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    with torch.no_grad():
        assert module.key_projection.bias is not None
        assert module.value_projection.bias is not None
        module.key_projection.bias.fill_(7.0)
        module.value_projection.bias.fill_(-9.0)

    _, keys, values = module.project_and_mask(
        query,
        sequence,
        mask,
    )

    assert maximum_projected_padding_magnitude(
        keys,
        mask,
    ) == 0.0
    assert maximum_projected_padding_magnitude(
        values,
        mask,
    ) == 0.0


def test_padded_source_values_do_not_change_outputs() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()
    changed = sequence.clone()

    invalid = ~mask
    changed[invalid] = (
        torch.arange(
            int(invalid.sum().item()) * H,
            dtype=changed.dtype,
        ).reshape(-1, H)
        + 10000.0
    )

    first = module(
        query,
        sequence,
        mask,
    )
    second = module(
        query,
        changed,
        mask,
    )

    assert torch.equal(
        first[0],
        second[0],
    )
    assert torch.equal(
        first[1],
        second[1],
    )


def test_zero_history_output_is_exact_zero_even_with_output_bias() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    with torch.no_grad():
        assert module.output_projection.bias is not None
        module.output_projection.bias.fill_(
            37.0
        )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    assert torch.equal(
        retrieved[1],
        torch.zeros_like(
            retrieved[1]
        ),
    )
    assert torch.equal(
        weights[1],
        torch.zeros_like(
            weights[1]
        ),
    )


def test_direct_all_zero_batch_is_numerically_safe_under_zero_policy() -> None:
    module = _kernel()
    query, sequence, mask = _inputs(
        all_zero=True,
    )

    with torch.no_grad():
        assert module.output_projection.bias is not None
        module.output_projection.bias.fill_(
            123.0
        )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    assert torch.equal(
        retrieved,
        torch.zeros_like(
            retrieved
        ),
    )
    assert torch.equal(
        weights,
        torch.zeros_like(
            weights
        ),
    )


def test_error_policy_rejects_mixed_zero_history_batch() -> None:
    module = _kernel(
        config=_config(
            zero_history_policy=(
                TemporalQueryRetrievalZeroHistoryPolicy.ERROR
            )
        )
    )
    query, sequence, mask = _inputs(
        mixed=True,
    )

    with pytest.raises(
        ValueError,
        match="zero_history_policy='error'",
    ):
        module(
            query,
            sequence,
            mask,
        )


def test_error_policy_accepts_batch_without_empty_histories() -> None:
    module = _kernel(
        config=_config(
            zero_history_policy=(
                TemporalQueryRetrievalZeroHistoryPolicy.ERROR
            )
        )
    )
    query, sequence, mask = _inputs(
        mixed=False,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    assert retrieved.shape == (
        N,
        R,
    )
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(
            N,
            A,
            dtype=weights.dtype,
            device=weights.device,
        ),
    )


# =============================================================================
# No node mixing and locality
# =============================================================================


def test_changing_one_node_does_not_change_other_nodes() -> None:
    module = _kernel()
    query, sequence, mask = _inputs(
        mixed=False,
    )

    baseline_retrieved, baseline_weights = module(
        query,
        sequence,
        mask,
    )

    changed_query = query.clone()
    changed_sequence = sequence.clone()
    changed_query[1] += 1000.0
    changed_sequence[1] -= 2000.0

    changed_retrieved, changed_weights = module(
        changed_query,
        changed_sequence,
        mask,
    )

    assert torch.equal(
        changed_retrieved[[0, 2]],
        baseline_retrieved[[0, 2]],
    )
    assert torch.equal(
        changed_weights[[0, 2]],
        baseline_weights[[0, 2]],
    )


def test_loss_on_one_node_has_no_gradient_to_other_nodes() -> None:
    module = _kernel()
    query, sequence, mask = _inputs(
        mixed=False,
        requires_grad=True,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )
    loss = (
        retrieved[0].square().sum()
        + weights[0].square().sum()
    )
    loss.backward()

    assert query.grad is not None
    assert sequence.grad is not None

    assert torch.equal(
        query.grad[1:],
        torch.zeros_like(
            query.grad[1:]
        ),
    )
    assert torch.equal(
        sequence.grad[1:],
        torch.zeros_like(
            sequence.grad[1:]
        ),
    )


# =============================================================================
# Gradient contracts
# =============================================================================


def test_gradients_reach_query_sequence_and_all_projection_parameters() -> None:
    module = _kernel()
    query, sequence, mask = _inputs(
        mixed=False,
        requires_grad=True,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )
    coefficient = torch.arange(
        1,
        T + 1,
        dtype=weights.dtype,
    ).reshape(1, 1, T)

    loss = (
        retrieved.square().mean()
        + (
            weights
            * coefficient
        ).sum()
    )
    loss.backward()

    assert query.grad is not None
    assert sequence.grad is not None
    assert bool(
        torch.isfinite(
            query.grad
        ).all().item()
    )
    assert bool(
        torch.isfinite(
            sequence.grad
        ).all().item()
    )

    for parameter in module.projections.parameters():
        assert parameter.grad is not None
        assert bool(
            torch.isfinite(
                parameter.grad
            ).all().item()
        )


def test_padded_sequence_positions_receive_exact_zero_gradient() -> None:
    module = _kernel()
    query, sequence, mask = _inputs(
        requires_grad=True,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )
    coefficient = torch.arange(
        1,
        T + 1,
        dtype=weights.dtype,
    ).reshape(1, 1, T)
    loss = (
        retrieved.square().sum()
        + (
            weights
            * coefficient
        ).sum()
    )
    loss.backward()

    assert sequence.grad is not None
    invalid = ~mask

    assert torch.equal(
        sequence.grad[invalid],
        torch.zeros_like(
            sequence.grad[invalid]
        ),
    )


def test_zero_history_query_and_sequence_receive_exact_zero_gradient() -> None:
    module = _kernel()
    query, sequence, mask = _inputs(
        requires_grad=True,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )
    coefficient = torch.arange(
        1,
        T + 1,
        dtype=weights.dtype,
    ).reshape(1, 1, T)
    loss = (
        retrieved.square().sum()
        + (
            weights
            * coefficient
        ).sum()
    )
    loss.backward()

    assert query.grad is not None
    assert sequence.grad is not None

    assert torch.equal(
        query.grad[1],
        torch.zeros_like(
            query.grad[1]
        ),
    )
    assert torch.equal(
        sequence.grad[1],
        torch.zeros_like(
            sequence.grad[1]
        ),
    )


def test_direct_all_zero_batch_blocks_input_gradients() -> None:
    module = _kernel()
    query, sequence, mask = _inputs(
        all_zero=True,
        requires_grad=True,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    # Retain a graph-connected scalar while preserving the exact-zero outputs.
    loss = (
        retrieved.sum()
        + weights.sum()
    )
    loss.backward()

    assert query.grad is not None
    assert sequence.grad is not None
    assert torch.equal(
        query.grad,
        torch.zeros_like(
            query.grad
        ),
    )
    assert torch.equal(
        sequence.grad,
        torch.zeros_like(
            sequence.grad
        ),
    )


# =============================================================================
# Stage call counts and hook behavior
# =============================================================================


def test_all_four_linear_layers_and_normalizer_execute_once() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    calls = {
        "query": 0,
        "key": 0,
        "value": 0,
        "output": 0,
        "normalizer": 0,
    }

    handles = []

    def hook_for(
        name: str,
    ):
        def hook(
            _module: nn.Module,
            _inputs: tuple[Any, ...],
            _output: Any,
        ) -> None:
            calls[name] += 1

        return hook

    handles.append(
        module.query_projection.register_forward_hook(
            hook_for("query")
        )
    )
    handles.append(
        module.key_projection.register_forward_hook(
            hook_for("key")
        )
    )
    handles.append(
        module.value_projection.register_forward_hook(
            hook_for("value")
        )
    )
    handles.append(
        module.output_projection.register_forward_hook(
            hook_for("output")
        )
    )
    handles.append(
        module.normalizer.register_forward_hook(
            hook_for("normalizer")
        )
    )

    try:
        module(
            query,
            sequence,
            mask,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert calls == {
        "query": 1,
        "key": 1,
        "value": 1,
        "output": 1,
        "normalizer": 1,
    }


def test_direct_all_zero_batch_still_executes_full_kernel_once() -> None:
    module = _kernel()
    query, sequence, mask = _inputs(
        all_zero=True,
    )

    calls = {
        "query": 0,
        "key": 0,
        "value": 0,
        "output": 0,
        "normalizer": 0,
    }
    handles = []

    def hook_for(
        name: str,
    ):
        def hook(
            _module: nn.Module,
            _inputs: tuple[Any, ...],
            _output: Any,
        ) -> None:
            calls[name] += 1

        return hook

    for name, child in (
        ("query", module.query_projection),
        ("key", module.key_projection),
        ("value", module.value_projection),
        ("output", module.output_projection),
        ("normalizer", module.normalizer),
    ):
        handles.append(
            child.register_forward_hook(
                hook_for(name)
            )
        )

    try:
        module(
            query,
            sequence,
            mask,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert calls == {
        "query": 1,
        "key": 1,
        "value": 1,
        "output": 1,
        "normalizer": 1,
    }


def test_normalizer_is_called_once_not_reimplemented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    calls = 0
    original = module.normalizer.forward

    def wrapped(
        scores: torch.Tensor,
        timestep_mask: torch.Tensor,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original(
            scores,
            timestep_mask,
        )

    monkeypatch.setattr(
        module.normalizer,
        "forward",
        wrapped,
    )

    module(
        query,
        sequence,
        mask,
    )

    assert calls == 1


# =============================================================================
# Train/eval, state dict, construction, and representation
# =============================================================================


def test_train_and_eval_outputs_are_identical() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()

    module.train()
    train_output = module(
        query,
        sequence,
        mask,
    )

    module.eval()
    eval_output = module(
        query,
        sequence,
        mask,
    )

    assert torch.equal(
        train_output[0],
        eval_output[0],
    )
    assert torch.equal(
        train_output[1],
        eval_output[1],
    )


def test_state_dict_round_trip_preserves_outputs() -> None:
    torch.manual_seed(23)
    first = _kernel()
    query, sequence, mask = _inputs()
    expected = first(
        query,
        sequence,
        mask,
    )

    second = _kernel()
    second.load_state_dict(
        first.state_dict()
    )
    observed = second(
        query,
        sequence,
        mask,
    )

    assert torch.equal(
        observed[0],
        expected[0],
    )
    assert torch.equal(
        observed[1],
        expected[1],
    )


def test_custom_matching_children_are_preserved_exactly() -> None:
    config = _config()
    projections = build_hazard_cross_attention_projections(
        config,
        sequence_dim=H,
    )
    normalizer = HazardCrossAttentionNormalizer(
        config
    )

    module = build_hazard_cross_attention_multihead_kernel(
        config,
        sequence_dim=H,
        projections=projections,
        normalizer=normalizer,
    )

    assert module.projections is projections
    assert module.normalizer is normalizer


def test_mismatched_projection_config_is_rejected() -> None:
    config = _config(
        use_bias=True
    )
    projections = build_hazard_cross_attention_projections(
        _config(
            use_bias=False
        ),
        sequence_dim=H,
    )

    with pytest.raises(
        ValueError,
        match=r"projections\.config",
    ):
        build_hazard_cross_attention_multihead_kernel(
            config,
            sequence_dim=H,
            projections=projections,
        )


def test_mismatched_normalizer_config_is_rejected() -> None:
    config = _config(
        zero_history_policy=(
            TemporalQueryRetrievalZeroHistoryPolicy.ZERO
        )
    )
    normalizer = HazardCrossAttentionNormalizer(
        _config(
            zero_history_policy=(
                TemporalQueryRetrievalZeroHistoryPolicy.ERROR
            )
        )
    )

    with pytest.raises(
        ValueError,
        match=r"normalizer\.config",
    ):
        build_hazard_cross_attention_multihead_kernel(
            config,
            sequence_dim=H,
            normalizer=normalizer,
        )


def test_extra_repr_contains_resolved_dimensions_and_scale() -> None:
    module = _kernel()
    representation = module.extra_repr()

    for fragment in (
        f"query_dim={Q}",
        f"sequence_dim={H}",
        f"key_dim={KEY_DIM}",
        f"value_dim={VALUE_DIM}",
        f"num_heads={A}",
        f"output_dim={R}",
        "score_scale=",
        "zero_history_policy='zero'",
    ):
        assert fragment in representation


# =============================================================================
# Unsupported and invalid configurations
# =============================================================================


def test_dot_product_without_scaling_is_rejected() -> None:
    with pytest.raises(
        NotImplementedError,
        match="scaled_dot_product",
    ):
        build_hazard_cross_attention_multihead_kernel(
            _config(
                score_kind=(
                    TemporalAttentionScoreKind.DOT_PRODUCT
                )
            ),
            sequence_dim=H,
        )


@pytest.mark.parametrize(
    ("attention_dropout", "output_dropout"),
    (
        (0.1, 0.0),
        (0.0, 0.2),
    ),
)
def test_dropout_is_rejected(
    attention_dropout: float,
    output_dropout: float,
) -> None:
    with pytest.raises(
        NotImplementedError,
        match="dropout=0",
    ):
        build_hazard_cross_attention_multihead_kernel(
            _config(
                attention_dropout=attention_dropout,
                output_dropout=output_dropout,
            ),
            sequence_dim=H,
        )


def test_learned_zero_history_fallback_is_rejected() -> None:
    with pytest.raises(
        NotImplementedError,
        match="learned_fallback",
    ):
        build_hazard_cross_attention_multihead_kernel(
            _config(
                zero_history_policy=(
                    TemporalQueryRetrievalZeroHistoryPolicy.LEARNED_FALLBACK
                )
            ),
            sequence_dim=H,
        )


def test_weighted_mean_head_reduction_is_rejected() -> None:
    config = _config(
        head_reduction=(
            TemporalQueryRetrievalHeadReduction.WEIGHTED_MEAN
        ),
        head_reduction_weights=(
            0.25,
            0.75,
        ),
    )

    with pytest.raises(
        NotImplementedError,
        match="concat_projection",
    ):
        build_hazard_cross_attention_multihead_kernel(
            config,
            sequence_dim=H,
        )


def test_nonpositive_sequence_dimension_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="strictly positive",
    ):
        build_hazard_cross_attention_multihead_kernel(
            _config(),
            sequence_dim=0,
        )


def test_forward_rejects_nonfinite_query() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()
    query = query.clone()
    query[0, 0] = float("nan")

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        module(
            query,
            sequence,
            mask,
        )


def test_forward_rejects_nonfinite_sequence_even_at_padding() -> None:
    module = _kernel()
    query, sequence, mask = _inputs()
    sequence = sequence.clone()
    sequence[0, 3, 0] = float("nan")

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        module(
            query,
            sequence,
            mask,
        )


def test_forward_rejects_dtype_mismatch() -> None:
    module = _kernel(
        dtype=torch.float64
    )
    query, sequence, mask = _inputs(
        dtype=torch.float64,
    )

    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        module(
            query.float(),
            sequence,
            mask,
        )


# =============================================================================
# Optional CUDA coverage
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_complete_kernel_on_cuda(
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda")
    module = _kernel(
        dtype=dtype,
        device=device,
    )
    query, sequence, mask = _inputs(
        dtype=dtype,
        device=device,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )

    assert retrieved.device == query.device
    assert weights.device == query.device
    assert retrieved.dtype == dtype
    assert weights.dtype == dtype
    assert torch.equal(
        retrieved[1],
        torch.zeros_like(
            retrieved[1]
        ),
    )
    assert maximum_hazard_cross_attention_padding_mass(
        weights,
        mask,
    ) == 0.0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_cuda_gradients_preserve_padding_and_node_locality() -> None:
    device = torch.device("cuda")
    module = _kernel(
        dtype=torch.float64,
        device=device,
    )
    query, sequence, mask = _inputs(
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )

    retrieved, weights = module(
        query,
        sequence,
        mask,
    )
    loss = (
        retrieved[0].square().sum()
        + weights[0].square().sum()
    )
    loss.backward()

    assert query.grad is not None
    assert sequence.grad is not None

    assert torch.equal(
        query.grad[1:],
        torch.zeros_like(
            query.grad[1:]
        ),
    )
    assert torch.equal(
        sequence.grad[1:],
        torch.zeros_like(
            sequence.grad[1:]
        ),
    )
    assert torch.equal(
        sequence.grad[~mask],
        torch.zeros_like(
            sequence.grad[~mask]
        ),
    )
