"""
Numerical multihead hazard-to-memory cross-attention kernel for Phase 10.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    multihead.py

This module implements the frozen numerical retrieval kernel:

    node_hazard_query [N, Q]
        -> Wq
        -> projected_query [N, A, Dk]

    encoded_sequence [N, T, H]
        -> Wk, Wv
        -> projected_keys   [N, A, T, Dk]
        -> projected_values [N, A, T, Dv]

    projected_keys / projected_values
        -> exact temporal padding zeroing

    scores[n, a, t]
        = dot(projected_query[n, a], projected_keys[n, a, t])
          / sqrt(Dk)

    attention_weights
        = Phase 8 masked temporal softmax(scores, timestep_mask)

    per_head_context[n, a]
        = sum_t attention_weights[n, a, t]
                * projected_values[n, a, t]

    per_head_context [N, A, Dv]
        -> deterministic head-major concatenation [N, A * Dv]
        -> Wo
        -> retrieved_context [N, R]
        -> exact zero restoration for zero-history rows

The kernel consumes only numerical tensors whose semantic alignment was already
validated by the Phase 10 masking boundary:

- ``node_hazard_query [N, Q]`` is already explicitly aligned to nodes;
- ``encoded_sequence [N, T, H]`` is the preserved temporal sequence;
- ``timestep_mask [N, T]`` is the exact temporal-validity mask.

Boundary
--------
This module does not:

- accept ``UrbanMemory`` or ``HazardQueryEncoding`` objects;
- broadcast graph-scoped queries;
- inspect or consume generic pooled memory;
- construct public ``TemporalQueryRetrievalOutput`` objects;
- construct execution metadata or provenance;
- choose the all-zero short-circuit execution path;
- fuse retrieved memory with the hazard query;
- implement a second masked-softmax algorithm.

The later public facade may bypass this complete kernel for an all-zero-history
batch after validating source contracts, configuration, module compatibility,
and any explicit parameter snapshot. When this kernel is called directly with
``zero_history_policy='zero'``, an all-zero batch remains numerically safe and
returns exact-zero attention weights and retrieved context while executing the
ordinary projection path.

Interpretation
--------------
Attention weights are model-internal hazard-conditioned temporal retrieval
coefficients over encoded historical states. They are not causal attribution,
calibrated uncertainty, or direct importance scores for raw historical
variables.
"""

from __future__ import annotations

import math
from typing import Final, TypeAlias

import torch
from torch import nn

from ...memory.config import (
    TemporalAttentionScoreKind,
    TemporalCrossAttentionConfig,
)
from ...memory.schemas.hazard_queried_memory import (
    TemporalQueryRetrievalHeadReduction,
    TemporalQueryRetrievalKind,
    TemporalQueryRetrievalZeroHistoryPolicy,
)
from .masking import (
    mask_projected_keys_and_values,
    validate_projected_padding_is_zero,
    validate_temporal_validity_mask,
    validate_zero_history_rows_are_zero,
    zero_zero_history_rows,
)
from .normalization import (
    DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE,
    DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE,
    HazardCrossAttentionNormalizer,
    build_hazard_cross_attention_normalizer,
    validate_hazard_cross_attention_weights,
)
from .projections import (
    HazardCrossAttentionProjections,
    ProjectedHazardQuery,
    ProjectedTemporalKeys,
    ProjectedTemporalValues,
    build_hazard_cross_attention_projections,
    validate_projection_source_alignment,
    validate_projected_query_heads,
    validate_projected_retrieval_output,
    validate_projected_temporal_heads,
)


# =============================================================================
# Implementation identity and frozen numerical policies
# =============================================================================


HAZARD_CROSS_ATTENTION_MULTIHEAD_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_KERNEL_INPUT_POLICY: Final[str] = (
    "already_node_aligned_query_preserved_sequence_and_exact_temporal_mask"
)

HAZARD_CROSS_ATTENTION_KERNEL_OUTPUT_POLICY: Final[str] = (
    "retrieved_context_and_attention_weights_only"
)

HAZARD_CROSS_ATTENTION_KERNEL_PIPELINE: Final[tuple[str, ...]] = (
    "query_key_value_projection",
    "projected_key_value_padding_zeroing",
    "scaled_query_key_dot_product",
    "phase8_masked_temporal_normalization",
    "weighted_projected_value_aggregation",
    "head_major_concatenation",
    "output_projection",
    "post_projection_zero_history_zeroing",
)

HAZARD_CROSS_ATTENTION_SCORE_EQUATION: Final[str] = (
    "scores_n_a_t_equals_dot_query_n_a_key_n_a_t_div_sqrt_key_head_dim"
)

HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY: Final[str] = (
    "inverse_square_root_key_head_dimension"
)

HAZARD_CROSS_ATTENTION_VALUE_AGGREGATION_EQUATION: Final[str] = (
    "per_head_context_n_a_d_equals_sum_t_weight_n_a_t_times_value_n_a_t_d"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_POLICY: Final[str] = (
    "reuse_phase8_masked_temporal_softmax"
)

HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY: Final[str] = (
    "head_major_concatenation_then_learned_output_projection"
)

HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY: Final[str] = (
    "exact_zero_before_scoring_and_value_aggregation"
)

HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY: Final[str] = (
    "error_or_exact_zero_weights_and_post_projection_retrieved_context"
)

HAZARD_CROSS_ATTENTION_ALL_ZERO_DIRECT_KERNEL_POLICY: Final[str] = (
    "ordinary_full_numerical_path_remains_safe_under_zero_policy"
)

HAZARD_CROSS_ATTENTION_ALL_ZERO_FACADE_POLICY: Final[str] = (
    "public_facade_may_validate_then_skip_complete_kernel"
)

HAZARD_CROSS_ATTENTION_DROPOUT_POLICY: Final[str] = "disabled"

HAZARD_CROSS_ATTENTION_PARAMETER_POLICY: Final[str] = (
    "parameters_owned_only_by_four_projection_layers"
)

HAZARD_CROSS_ATTENTION_NODE_MIXING_POLICY: Final[str] = (
    "none_every_numerical_operation_is_node_local"
)

HAZARD_CROSS_ATTENTION_TEMPORAL_MIXING_POLICY: Final[str] = (
    "only_masked_weighted_sum_within_each_node_and_head"
)

HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY: Final[str] = (
    "generic_temporal_pooling_not_accepted_or_consumed"
)

HAZARD_CROSS_ATTENTION_MULTIHEAD_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)

HAZARD_CROSS_ATTENTION_MULTIHEAD_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_conditioned_retrieval_over_encoded_history_not_causal_attribution"
)


# =============================================================================
# Public tensor aliases
# =============================================================================


HazardCrossAttentionScores: TypeAlias = torch.Tensor
HazardCrossAttentionWeights: TypeAlias = torch.Tensor
PerHeadHazardRetrievedContext: TypeAlias = torch.Tensor
HazardRetrievedContext: TypeAlias = torch.Tensor

HazardCrossAttentionKernelOutput: TypeAlias = tuple[
    HazardRetrievedContext,
    HazardCrossAttentionWeights,
]

HazardCrossAttentionProjectedState: TypeAlias = tuple[
    ProjectedHazardQuery,
    ProjectedTemporalKeys,
    ProjectedTemporalValues,
]


# =============================================================================
# Generic validation
# =============================================================================


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive.")


def _require_tensor(
    name: str,
    value: torch.Tensor,
) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor.")
    if value.is_meta:
        raise ValueError(f"{name} cannot reside on the meta device.")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must use strided tensor layout.")


def _require_supported_floating_tensor(
    name: str,
    value: torch.Tensor,
) -> None:
    _require_tensor(name, value)

    if value.dtype not in HAZARD_CROSS_ATTENTION_MULTIHEAD_SUPPORTED_DTYPES:
        raise ValueError(
            f"{name} must use torch.float32 or torch.float64; "
            f"observed {value.dtype}."
        )

    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(
            f"{name} must contain only finite values."
        )


def _require_same_device_and_dtype(
    tensors: dict[str, torch.Tensor],
) -> tuple[torch.device, torch.dtype]:
    if not tensors:
        raise ValueError("At least one tensor is required.")

    iterator = iter(tensors.items())
    first_name, first = next(iterator)
    _require_supported_floating_tensor(
        first_name,
        first,
    )

    device = first.device
    dtype = first.dtype

    for name, tensor in iterator:
        _require_supported_floating_tensor(
            name,
            tensor,
        )
        if tensor.device != device:
            raise ValueError(
                f"{name} and {first_name} must share one device; observed "
                f"{tensor.device} and {device}."
            )
        if tensor.dtype != dtype:
            raise ValueError(
                f"{name} and {first_name} must share one dtype; observed "
                f"{tensor.dtype} and {dtype}."
            )

    return device, dtype


def _validate_supported_config(
    config: TemporalCrossAttentionConfig,
) -> None:
    if not isinstance(
        config,
        TemporalCrossAttentionConfig,
    ):
        raise TypeError(
            "config must be a TemporalCrossAttentionConfig."
        )

    if (
        config.retrieval_kind
        != TemporalQueryRetrievalKind.MULTIHEAD_CROSS_ATTENTION
    ):
        raise NotImplementedError(
            "The Phase 10 multihead kernel implements only "
            "retrieval_kind='multihead_cross_attention'."
        )

    if (
        config.score_kind
        != TemporalAttentionScoreKind.SCALED_DOT_PRODUCT
    ):
        raise NotImplementedError(
            "The Phase 10 multihead kernel implements only "
            "score_kind='scaled_dot_product'."
        )

    if (
        config.head_reduction
        != TemporalQueryRetrievalHeadReduction.CONCAT_PROJECTION
    ):
        raise NotImplementedError(
            "The Phase 10 multihead kernel implements only "
            "head_reduction='concat_projection'."
        )

    if config.head_reduction_weights is not None:
        raise ValueError(
            "concat_projection retrieval does not use "
            "head_reduction_weights."
        )

    if (
        config.attention_dropout != 0.0
        or config.output_dropout != 0.0
    ):
        raise NotImplementedError(
            "The initial Phase 10 multihead kernel requires "
            "attention_dropout=0 and output_dropout=0."
        )

    if (
        config.zero_history_policy
        == TemporalQueryRetrievalZeroHistoryPolicy.LEARNED_FALLBACK
    ):
        raise NotImplementedError(
            "The initial Phase 10 multihead kernel does not implement "
            "zero_history_policy='learned_fallback'."
        )


# =============================================================================
# Projected query/key score contract
# =============================================================================


def validate_projected_query_key_alignment(
    projected_query: ProjectedHazardQuery,
    projected_keys: ProjectedTemporalKeys,
) -> None:
    """Validate ``[N,A,Dk]`` query and ``[N,A,T,Dk]`` key alignment."""

    _require_same_device_and_dtype(
        {
            "projected_query": projected_query,
            "projected_keys": projected_keys,
        }
    )

    if projected_query.ndim != 3:
        raise ValueError(
            "projected_query must have shape [N, A, Dk]; observed "
            f"{tuple(projected_query.shape)}."
        )
    if projected_keys.ndim != 4:
        raise ValueError(
            "projected_keys must have shape [N, A, T, Dk]; observed "
            f"{tuple(projected_keys.shape)}."
        )

    node_count = int(projected_query.shape[0])
    num_heads = int(projected_query.shape[1])
    key_head_dim = int(projected_query.shape[2])

    if any(
        dimension <= 0
        for dimension in (
            node_count,
            num_heads,
            key_head_dim,
        )
    ):
        raise ValueError(
            "projected_query dimensions N, A, and Dk must all be "
            "strictly positive."
        )

    if int(projected_keys.shape[2]) <= 0:
        raise ValueError(
            "projected_keys temporal dimension T must be strictly positive."
        )

    expected_key_prefix = (
        node_count,
        num_heads,
    )
    if tuple(projected_keys.shape[:2]) != expected_key_prefix:
        raise ValueError(
            "projected_query and projected_keys must share N and A; "
            f"observed {tuple(projected_query.shape[:2])} and "
            f"{tuple(projected_keys.shape[:2])}."
        )

    if int(projected_keys.shape[3]) != key_head_dim:
        raise ValueError(
            "projected_query and projected_keys must share Dk; observed "
            f"{key_head_dim} and {int(projected_keys.shape[3])}."
        )


def hazard_cross_attention_score_scale(
    key_head_dim: int,
) -> float:
    """Return the frozen scaled-dot-product factor ``1 / sqrt(Dk)``."""

    _require_positive_int(
        "key_head_dim",
        key_head_dim,
    )

    return 1.0 / math.sqrt(
        float(key_head_dim)
    )


def scaled_hazard_query_key_scores(
    projected_query: ProjectedHazardQuery,
    projected_keys: ProjectedTemporalKeys,
) -> HazardCrossAttentionScores:
    """
    Compute scaled query-key dot products with shape ``[N, A, T]``.

    No mask is applied here. The complete score tensor must remain finite
    before masked normalization, including positions that will later receive
    zero probability.
    """

    validate_projected_query_key_alignment(
        projected_query,
        projected_keys,
    )

    key_head_dim = int(
        projected_query.shape[-1]
    )
    scores = torch.einsum(
        "nad,natd->nat",
        projected_query,
        projected_keys,
    )
    scores = scores * hazard_cross_attention_score_scale(
        key_head_dim
    )

    if tuple(scores.shape) != (
        int(projected_query.shape[0]),
        int(projected_query.shape[1]),
        int(projected_keys.shape[2]),
    ):
        raise RuntimeError(
            "Scaled query-key scoring produced an unexpected shape."
        )

    if scores.device != projected_query.device:
        raise RuntimeError(
            "Scaled query-key scoring changed the tensor device."
        )
    if scores.dtype != projected_query.dtype:
        raise RuntimeError(
            "Scaled query-key scoring changed the tensor dtype."
        )
    if not bool(torch.isfinite(scores).all().item()):
        raise ValueError(
            "Scaled hazard cross-attention scores must remain finite."
        )

    return scores


# =============================================================================
# Attention-weight/value aggregation contract
# =============================================================================


def validate_attention_weight_value_alignment(
    attention_weights: HazardCrossAttentionWeights,
    projected_values: ProjectedTemporalValues,
) -> None:
    """Validate ``[N,A,T]`` weights and ``[N,A,T,Dv]`` values."""

    _require_same_device_and_dtype(
        {
            "attention_weights": attention_weights,
            "projected_values": projected_values,
        }
    )

    if attention_weights.ndim != 3:
        raise ValueError(
            "attention_weights must have shape [N, A, T]; observed "
            f"{tuple(attention_weights.shape)}."
        )
    if projected_values.ndim != 4:
        raise ValueError(
            "projected_values must have shape [N, A, T, Dv]; observed "
            f"{tuple(projected_values.shape)}."
        )

    if any(
        int(dimension) <= 0
        for dimension in attention_weights.shape
    ):
        raise ValueError(
            "attention_weights dimensions N, A, and T must all be "
            "strictly positive."
        )

    if any(
        int(dimension) <= 0
        for dimension in projected_values.shape
    ):
        raise ValueError(
            "projected_values dimensions N, A, T, and Dv must all be "
            "strictly positive."
        )

    if tuple(projected_values.shape[:3]) != tuple(
        attention_weights.shape
    ):
        raise ValueError(
            "attention_weights and projected_values must share N, A, and T; "
            f"observed {tuple(attention_weights.shape)} and "
            f"{tuple(projected_values.shape[:3])}."
        )

    if bool(torch.any(attention_weights < 0).item()):
        raise ValueError(
            "attention_weights must be nonnegative."
        )


def aggregate_hazard_cross_attention_values(
    attention_weights: HazardCrossAttentionWeights,
    projected_values: ProjectedTemporalValues,
) -> PerHeadHazardRetrievedContext:
    """
    Compute the masked weighted value sum with shape ``[N, A, Dv]``.

    The caller is responsible for obtaining valid normalized weights from the
    canonical Phase 10 normalizer. This helper validates alignment and
    nonnegativity but does not independently renormalize the weights.
    """

    validate_attention_weight_value_alignment(
        attention_weights,
        projected_values,
    )

    per_head_context = torch.einsum(
        "nat,natd->nad",
        attention_weights,
        projected_values,
    )

    expected_shape = (
        int(projected_values.shape[0]),
        int(projected_values.shape[1]),
        int(projected_values.shape[3]),
    )
    if tuple(per_head_context.shape) != expected_shape:
        raise RuntimeError(
            "Weighted projected-value aggregation produced an unexpected "
            "shape."
        )

    if per_head_context.device != projected_values.device:
        raise RuntimeError(
            "Weighted projected-value aggregation changed the tensor device."
        )
    if per_head_context.dtype != projected_values.dtype:
        raise RuntimeError(
            "Weighted projected-value aggregation changed the tensor dtype."
        )
    if not bool(torch.isfinite(per_head_context).all().item()):
        raise ValueError(
            "Per-head hazard-retrieved context must remain finite."
        )

    return per_head_context


# =============================================================================
# Complete kernel input/output validation
# =============================================================================


def validate_hazard_cross_attention_kernel_inputs(
    node_hazard_query: torch.Tensor,
    encoded_sequence: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    query_dim: int,
    sequence_dim: int,
) -> None:
    """Validate the tensor-only Phase 10 kernel boundary."""

    _require_positive_int(
        "query_dim",
        query_dim,
    )
    _require_positive_int(
        "sequence_dim",
        sequence_dim,
    )

    validate_projection_source_alignment(
        node_hazard_query,
        encoded_sequence,
        query_dim=query_dim,
        sequence_dim=sequence_dim,
    )

    validate_temporal_validity_mask(
        timestep_mask,
        node_count=int(encoded_sequence.shape[0]),
        sequence_length=int(encoded_sequence.shape[1]),
        expected_device=encoded_sequence.device,
    )

    if timestep_mask.device != node_hazard_query.device:
        raise ValueError(
            "node_hazard_query, encoded_sequence, and timestep_mask must "
            "share one device."
        )


def validate_hazard_cross_attention_kernel_output(
    retrieved_context: HazardRetrievedContext,
    attention_weights: HazardCrossAttentionWeights,
    timestep_mask: torch.Tensor,
    *,
    num_heads: int,
    output_dim: int,
    absolute_tolerance: float = (
        DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> None:
    """Validate the final tensor-only output of the Phase 10 kernel."""

    _require_positive_int(
        "num_heads",
        num_heads,
    )
    _require_positive_int(
        "output_dim",
        output_dim,
    )

    validate_temporal_validity_mask(
        timestep_mask,
        expected_device=retrieved_context.device,
    )

    validate_projected_retrieval_output(
        retrieved_context,
        node_count=int(timestep_mask.shape[0]),
        output_dim=output_dim,
    )

    if tuple(attention_weights.shape) != (
        int(timestep_mask.shape[0]),
        num_heads,
        int(timestep_mask.shape[1]),
    ):
        raise ValueError(
            "attention_weights must have shape [N, A, T] matching the "
            "configured kernel and timestep mask; expected "
            f"{(int(timestep_mask.shape[0]), num_heads, int(timestep_mask.shape[1]))}, "
            f"observed {tuple(attention_weights.shape)}."
        )

    if retrieved_context.device != attention_weights.device:
        raise ValueError(
            "retrieved_context and attention_weights must share one device."
        )
    if retrieved_context.dtype != attention_weights.dtype:
        raise ValueError(
            "retrieved_context and attention_weights must share one dtype."
        )

    validate_hazard_cross_attention_weights(
        attention_weights,
        timestep_mask,
        expected_num_heads=num_heads,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )

    validate_zero_history_rows_are_zero(
        retrieved_context,
        timestep_mask,
        tensor_name="retrieved_context",
    )


# =============================================================================
# Configured numerical kernel
# =============================================================================


class HazardCrossAttentionMultiheadKernel(
    nn.Module
):
    """
    Tensor-only numerical kernel for Phase 10 temporal retrieval.

    Parameters
    ----------
    config:
        Frozen cross-attention configuration. The initial implementation
        supports only scaled-dot-product multihead retrieval, concat projection,
        no dropout, and ``error`` or exact-``zero`` zero-history behavior.

    sequence_dim:
        Width ``H`` of the preserved encoded temporal sequence.

    projections:
        Optional already-constructed canonical four-projection module. When
        omitted, one is built from ``config`` and ``sequence_dim``.

    normalizer:
        Optional configured Phase 10 adapter over the Phase 8 masked temporal
        softmax. When omitted, one is built from ``config``.

    Notes
    -----
    This module registers exactly two conceptual children:

    - ``projections`` owns all trainable parameters;
    - ``normalizer`` is parameter-free.

    ``forward`` returns ``(retrieved_context, attention_weights)`` and does not
    construct a competing public retrieval schema.
    """

    config: TemporalCrossAttentionConfig
    sequence_dim: int

    projections: HazardCrossAttentionProjections
    normalizer: HazardCrossAttentionNormalizer

    def __init__(
        self,
        config: TemporalCrossAttentionConfig,
        *,
        sequence_dim: int,
        projections: HazardCrossAttentionProjections | None = None,
        normalizer: HazardCrossAttentionNormalizer | None = None,
    ) -> None:
        super().__init__()

        _validate_supported_config(
            config
        )
        _require_positive_int(
            "sequence_dim",
            sequence_dim,
        )

        self.config = config
        self.sequence_dim = sequence_dim

        if projections is None:
            projections = build_hazard_cross_attention_projections(
                config,
                sequence_dim=sequence_dim,
            )
        if normalizer is None:
            normalizer = build_hazard_cross_attention_normalizer(
                config
            )

        if not isinstance(
            projections,
            HazardCrossAttentionProjections,
        ):
            raise TypeError(
                "projections must be a HazardCrossAttentionProjections."
            )
        if not isinstance(
            normalizer,
            HazardCrossAttentionNormalizer,
        ):
            raise TypeError(
                "normalizer must be a HazardCrossAttentionNormalizer."
            )

        self.projections = projections
        self.normalizer = normalizer

        self.validate_configuration()

    # ------------------------------------------------------------------
    # Stable architecture inspection
    # ------------------------------------------------------------------

    @property
    def query_dim(self) -> int:
        return self.config.query_dim

    @property
    def key_dim(self) -> int:
        return self.projections.key_dim

    @property
    def value_dim(self) -> int:
        return self.projections.value_dim

    @property
    def num_heads(self) -> int:
        return self.config.num_heads

    @property
    def key_head_dim(self) -> int:
        return self.projections.key_head_dim

    @property
    def value_head_dim(self) -> int:
        return self.projections.value_head_dim

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    @property
    def score_scale(self) -> float:
        return hazard_cross_attention_score_scale(
            self.key_head_dim
        )

    @property
    def zero_history_policy(
        self,
    ) -> TemporalQueryRetrievalZeroHistoryPolicy:
        return self.config.zero_history_policy

    @property
    def parameter_count(self) -> int:
        return sum(
            int(parameter.numel())
            for parameter in self.parameters()
        )

    @property
    def trainable_parameter_count(self) -> int:
        return sum(
            int(parameter.numel())
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    @property
    def device(self) -> torch.device:
        return self.projections.device

    @property
    def dtype(self) -> torch.dtype:
        return self.projections.dtype

    # Non-registering convenience accessors for tests and initialization.
    @property
    def query_projection(self) -> nn.Linear:
        return self.projections.query_projection

    @property
    def key_projection(self) -> nn.Linear:
        return self.projections.key_projection

    @property
    def value_projection(self) -> nn.Linear:
        return self.projections.value_projection

    @property
    def output_projection(self) -> nn.Linear:
        return self.projections.output_projection

    # ------------------------------------------------------------------
    # Configuration validation
    # ------------------------------------------------------------------

    def validate_configuration(self) -> None:
        _validate_supported_config(
            self.config
        )
        _require_positive_int(
            "sequence_dim",
            self.sequence_dim,
        )

        if not isinstance(
            self.projections,
            HazardCrossAttentionProjections,
        ):
            raise TypeError(
                "projections must remain a "
                "HazardCrossAttentionProjections."
            )
        if not isinstance(
            self.normalizer,
            HazardCrossAttentionNormalizer,
        ):
            raise TypeError(
                "normalizer must remain a "
                "HazardCrossAttentionNormalizer."
            )

        self.projections.validate_configuration()
        self.normalizer.validate_configuration()

        if self.projections.config != self.config:
            raise ValueError(
                "projections.config must equal the kernel config."
            )
        if self.normalizer.config != self.config:
            raise ValueError(
                "normalizer.config must equal the kernel config."
            )
        if self.projections.sequence_dim != self.sequence_dim:
            raise ValueError(
                "projections.sequence_dim must equal the kernel "
                "sequence_dim."
            )

        if self.normalizer.num_heads != self.num_heads:
            raise ValueError(
                "normalizer head count must equal the kernel head count."
            )
        if (
            self.normalizer.zero_history_policy
            != self.zero_history_policy
        ):
            raise ValueError(
                "normalizer zero-history policy must equal the kernel "
                "zero-history policy."
            )

        if self.normalizer.parameter_count != 0:
            raise ValueError(
                "The Phase 10 normalizer must remain parameter-free."
            )
        if self.parameter_count != self.projections.parameter_count:
            raise ValueError(
                "All multihead-kernel parameters must be owned by the "
                "four canonical projections."
            )
        if (
            self.trainable_parameter_count
            != self.projections.trainable_parameter_count
        ):
            raise ValueError(
                "All trainable multihead-kernel parameters must be owned "
                "by the four canonical projections."
            )

    # ------------------------------------------------------------------
    # Individually testable numerical stages
    # ------------------------------------------------------------------

    def project_and_mask(
        self,
        node_hazard_query: torch.Tensor,
        encoded_sequence: torch.Tensor,
        timestep_mask: torch.Tensor,
    ) -> HazardCrossAttentionProjectedState:
        """Project Q/K/V once and force projected padded K/V to exact zero."""

        validate_hazard_cross_attention_kernel_inputs(
            node_hazard_query,
            encoded_sequence,
            timestep_mask,
            query_dim=self.query_dim,
            sequence_dim=self.sequence_dim,
        )

        (
            projected_query,
            projected_keys,
            projected_values,
        ) = self.projections(
            node_hazard_query,
            encoded_sequence,
        )

        (
            masked_keys,
            masked_values,
        ) = mask_projected_keys_and_values(
            projected_keys,
            projected_values,
            timestep_mask,
        )

        validate_projected_query_heads(
            projected_query,
            node_count=int(node_hazard_query.shape[0]),
            num_heads=self.num_heads,
            key_head_dim=self.key_head_dim,
        )
        validate_projected_temporal_heads(
            masked_keys,
            node_count=int(encoded_sequence.shape[0]),
            sequence_length=int(encoded_sequence.shape[1]),
            num_heads=self.num_heads,
            head_dim=self.key_head_dim,
            tensor_name="masked_projected_keys",
        )
        validate_projected_temporal_heads(
            masked_values,
            node_count=int(encoded_sequence.shape[0]),
            sequence_length=int(encoded_sequence.shape[1]),
            num_heads=self.num_heads,
            head_dim=self.value_head_dim,
            tensor_name="masked_projected_values",
        )

        validate_projected_padding_is_zero(
            masked_keys,
            timestep_mask,
            tensor_name="masked_projected_keys",
        )
        validate_projected_padding_is_zero(
            masked_values,
            timestep_mask,
            tensor_name="masked_projected_values",
        )

        return (
            projected_query,
            masked_keys,
            masked_values,
        )

    def compute_scores(
        self,
        projected_query: ProjectedHazardQuery,
        masked_projected_keys: ProjectedTemporalKeys,
    ) -> HazardCrossAttentionScores:
        """Compute the fixed ``Dk^-0.5`` scaled query-key scores."""

        validate_projected_query_heads(
            projected_query,
            node_count=int(projected_query.shape[0]),
            num_heads=self.num_heads,
            key_head_dim=self.key_head_dim,
        )
        validate_projected_temporal_heads(
            masked_projected_keys,
            node_count=int(projected_query.shape[0]),
            sequence_length=int(masked_projected_keys.shape[2]),
            num_heads=self.num_heads,
            head_dim=self.key_head_dim,
            tensor_name="masked_projected_keys",
        )

        return scaled_hazard_query_key_scores(
            projected_query,
            masked_projected_keys,
        )

    def normalize_scores(
        self,
        scores: HazardCrossAttentionScores,
        timestep_mask: torch.Tensor,
    ) -> HazardCrossAttentionWeights:
        """Delegate temporal normalization exactly once to Phase 8."""

        return self.normalizer(
            scores,
            timestep_mask,
        )

    def aggregate_values(
        self,
        attention_weights: HazardCrossAttentionWeights,
        masked_projected_values: ProjectedTemporalValues,
    ) -> PerHeadHazardRetrievedContext:
        """Aggregate projected values independently per node and head."""

        return aggregate_hazard_cross_attention_values(
            attention_weights,
            masked_projected_values,
        )

    def project_retrieved_context(
        self,
        per_head_context: PerHeadHazardRetrievedContext,
        timestep_mask: torch.Tensor,
    ) -> HazardRetrievedContext:
        """Apply head-major ``Wo`` then restore zero-history exact zeros."""

        retrieved_context = self.projections.project_output(
            per_head_context
        )
        retrieved_context = zero_zero_history_rows(
            retrieved_context,
            timestep_mask,
            tensor_name="retrieved_context",
        )

        validate_projected_retrieval_output(
            retrieved_context,
            node_count=int(timestep_mask.shape[0]),
            output_dim=self.output_dim,
        )
        validate_zero_history_rows_are_zero(
            retrieved_context,
            timestep_mask,
            tensor_name="retrieved_context",
        )

        return retrieved_context

    # ------------------------------------------------------------------
    # Complete numerical path
    # ------------------------------------------------------------------

    def forward(
        self,
        node_hazard_query: torch.Tensor,
        encoded_sequence: torch.Tensor,
        timestep_mask: torch.Tensor,
    ) -> HazardCrossAttentionKernelOutput:
        """
        Execute the complete numerical retrieval kernel exactly once.

        Returns
        -------
        tuple
            ``(retrieved_context, attention_weights)`` with shapes
            ``[N, R]`` and ``[N, A, T]``.
        """

        self.validate_configuration()

        (
            projected_query,
            masked_projected_keys,
            masked_projected_values,
        ) = self.project_and_mask(
            node_hazard_query,
            encoded_sequence,
            timestep_mask,
        )

        scores = self.compute_scores(
            projected_query,
            masked_projected_keys,
        )

        attention_weights = self.normalize_scores(
            scores,
            timestep_mask,
        )

        per_head_context = self.aggregate_values(
            attention_weights,
            masked_projected_values,
        )

        retrieved_context = self.project_retrieved_context(
            per_head_context,
            timestep_mask,
        )

        validate_hazard_cross_attention_kernel_output(
            retrieved_context,
            attention_weights,
            timestep_mask,
            num_heads=self.num_heads,
            output_dim=self.output_dim,
            absolute_tolerance=self.normalizer.absolute_tolerance,
            relative_tolerance=self.normalizer.relative_tolerance,
        )

        return (
            retrieved_context,
            attention_weights,
        )

    def extra_repr(self) -> str:
        return (
            f"query_dim={self.query_dim}, "
            f"sequence_dim={self.sequence_dim}, "
            f"key_dim={self.key_dim}, "
            f"value_dim={self.value_dim}, "
            f"num_heads={self.num_heads}, "
            f"key_head_dim={self.key_head_dim}, "
            f"value_head_dim={self.value_head_dim}, "
            f"output_dim={self.output_dim}, "
            f"score_scale={self.score_scale:.8g}, "
            f"zero_history_policy={self.zero_history_policy.value!r}"
        )


# =============================================================================
# Builders, predicates, and functional execution
# =============================================================================


def build_hazard_cross_attention_multihead_kernel(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
    projections: HazardCrossAttentionProjections | None = None,
    normalizer: HazardCrossAttentionNormalizer | None = None,
) -> HazardCrossAttentionMultiheadKernel:
    """Build the canonical tensor-only Phase 10 numerical kernel."""

    return HazardCrossAttentionMultiheadKernel(
        config,
        sequence_dim=sequence_dim,
        projections=projections,
        normalizer=normalizer,
    )


def is_hazard_cross_attention_multihead_kernel(
    value: object,
) -> bool:
    """Return whether ``value`` is the canonical Phase 10 kernel."""

    return isinstance(
        value,
        HazardCrossAttentionMultiheadKernel,
    )


def run_hazard_cross_attention_multihead_kernel(
    module: HazardCrossAttentionMultiheadKernel,
    node_hazard_query: torch.Tensor,
    encoded_sequence: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> HazardCrossAttentionKernelOutput:
    """Thin functional wrapper around the configured numerical kernel."""

    if not isinstance(
        module,
        HazardCrossAttentionMultiheadKernel,
    ):
        raise TypeError(
            "module must be a HazardCrossAttentionMultiheadKernel."
        )

    return module(
        node_hazard_query,
        encoded_sequence,
        timestep_mask,
    )


# =============================================================================
# Compact aliases
# =============================================================================


MultiheadHazardCrossAttention = HazardCrossAttentionMultiheadKernel
HazardCrossAttentionKernel = HazardCrossAttentionMultiheadKernel
TemporalHazardCrossAttentionKernel = HazardCrossAttentionMultiheadKernel

build_multihead_hazard_cross_attention = (
    build_hazard_cross_attention_multihead_kernel
)
build_hazard_cross_attention_kernel = (
    build_hazard_cross_attention_multihead_kernel
)

run_multihead_hazard_cross_attention = (
    run_hazard_cross_attention_multihead_kernel
)
run_hazard_cross_attention_kernel = (
    run_hazard_cross_attention_multihead_kernel
)

scaled_dot_product_hazard_scores = (
    scaled_hazard_query_key_scores
)
aggregate_projected_hazard_values = (
    aggregate_hazard_cross_attention_values
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    "HAZARD_CROSS_ATTENTION_MULTIHEAD_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_KERNEL_INPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_KERNEL_OUTPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_KERNEL_PIPELINE",
    "HAZARD_CROSS_ATTENTION_SCORE_EQUATION",
    "HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY",
    "HAZARD_CROSS_ATTENTION_VALUE_AGGREGATION_EQUATION",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_POLICY",
    "HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY",
    "HAZARD_CROSS_ATTENTION_ALL_ZERO_DIRECT_KERNEL_POLICY",
    "HAZARD_CROSS_ATTENTION_ALL_ZERO_FACADE_POLICY",
    "HAZARD_CROSS_ATTENTION_DROPOUT_POLICY",
    "HAZARD_CROSS_ATTENTION_PARAMETER_POLICY",
    "HAZARD_CROSS_ATTENTION_NODE_MIXING_POLICY",
    "HAZARD_CROSS_ATTENTION_TEMPORAL_MIXING_POLICY",
    "HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY",
    "HAZARD_CROSS_ATTENTION_MULTIHEAD_SUPPORTED_DTYPES",
    "HAZARD_CROSS_ATTENTION_MULTIHEAD_SCIENTIFIC_INTERPRETATION",
    "HazardCrossAttentionScores",
    "HazardCrossAttentionWeights",
    "PerHeadHazardRetrievedContext",
    "HazardRetrievedContext",
    "HazardCrossAttentionKernelOutput",
    "HazardCrossAttentionProjectedState",
    "validate_projected_query_key_alignment",
    "hazard_cross_attention_score_scale",
    "scaled_hazard_query_key_scores",
    "scaled_dot_product_hazard_scores",
    "validate_attention_weight_value_alignment",
    "aggregate_hazard_cross_attention_values",
    "aggregate_projected_hazard_values",
    "validate_hazard_cross_attention_kernel_inputs",
    "validate_hazard_cross_attention_kernel_output",
    "HazardCrossAttentionMultiheadKernel",
    "MultiheadHazardCrossAttention",
    "HazardCrossAttentionKernel",
    "TemporalHazardCrossAttentionKernel",
    "build_hazard_cross_attention_multihead_kernel",
    "build_multihead_hazard_cross_attention",
    "build_hazard_cross_attention_kernel",
    "is_hazard_cross_attention_multihead_kernel",
    "run_hazard_cross_attention_multihead_kernel",
    "run_multihead_hazard_cross_attention",
    "run_hazard_cross_attention_kernel",
)
