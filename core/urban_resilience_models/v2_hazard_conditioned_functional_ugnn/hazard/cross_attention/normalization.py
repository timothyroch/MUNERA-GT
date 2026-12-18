"""
Hazard-cross-attention temporal normalization for Phase 10.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    normalization.py

This module is a deliberately thin adapter over the existing Phase 8 masked
temporal normalization authority:

    scores:        [N, A, T]
    timestep_mask: [N, T]
        -> Phase 8 masked_temporal_softmax
        -> weights: [N, A, T]

The Phase 8 implementation remains the only masked-softmax algorithm in the
repository. This module adds only Phase 10-specific validation:

- the configured cross-attention head count;
- retrieval zero-history policy;
- exact score/mask alignment;
- exact output shape, dtype, and device preservation;
- Phase 10 naming, builders, aliases, and diagnostic helpers.

Normalization contract
-----------------------
For every node with at least one valid historical timestep and every head:

- invalid timesteps receive exact-zero mass;
- valid weights are finite and nonnegative;
- valid weights sum to one within the configured floating-point tolerance.

For every zero-history node under ``zero_history_policy='zero'``:

- every attention weight is exactly zero;
- row mass is exactly zero;
- no score position contributes gradient.

Under ``zero_history_policy='error'``, any zero-history row is rejected before
normalization. ``learned_fallback`` is recognized by shared schemas but is not
implemented in the initial Phase 10 retrieval kernel.

Boundary
--------
This module does not:

- align graph-scoped hazard queries to nodes;
- project queries, keys, or values;
- compute query-key scores or their scale;
- aggregate projected values;
- concatenate attention heads;
- apply the output projection;
- restore zero-history rows after output-projection bias;
- construct public retrieval outputs or provenance;
- fuse retrieved context with the hazard query.

Interpretation
--------------
Normalized weights are model-assigned hazard-conditioned temporal retrieval
mass over encoded historical states. They are not causal attribution,
calibrated uncertainty, or direct importance scores for raw observations.
"""

from __future__ import annotations

import math
from typing import Final, TypeAlias

import torch
from torch import nn

from ...memory.config import (
    TemporalCrossAttentionConfig,
)
from ...memory.schemas.hazard_queried_memory import (
    TemporalQueryRetrievalZeroHistoryPolicy,
)
from ...memory.temporal_attention.masked_normalization import (
    DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE,
    DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE,
    MASKED_TEMPORAL_NORMALIZATION_SUPPORTED_DTYPES,
    MaskedTemporalSoftmax,
    masked_temporal_softmax,
    maximum_invalid_temporal_mass,
    maximum_temporal_row_normalization_error,
    temporal_weight_row_mass,
    validate_normalized_temporal_weights,
)


# =============================================================================
# Module identity and frozen normalization semantics
# =============================================================================


HAZARD_CROSS_ATTENTION_NORMALIZATION_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_NORMALIZATION_AXIS_ORDER: Final[str] = (
    "node_head_time"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_MASK_POLARITY: Final[str] = (
    "true_is_valid_false_is_padding"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_REUSE_POLICY: Final[str] = (
    "delegate_to_phase8_masked_temporal_softmax_without_second_softmax"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_FINITE_INPUT_POLICY: Final[str] = (
    "complete_score_tensor_must_be_finite_before_masking"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_NONEMPTY_POLICY: Final[str] = (
    "unit_mass_over_valid_timesteps_per_node_and_head"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_PADDING_POLICY: Final[str] = (
    "exact_zero_attention_mass_at_invalid_timesteps"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_ZERO_HISTORY_POLICY: Final[str] = (
    "error_or_exact_zero_weights_according_to_retrieval_configuration"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_GRADIENT_POLICY: Final[str] = (
    "invalid_and_zero_history_score_positions_receive_zero_gradient"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_PARAMETER_POLICY: Final[str] = (
    "parameter_free_adapter_over_parameter_free_phase8_normalizer"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_HEAD_POLICY: Final[str] = (
    "score_head_axis_must_equal_configured_cross_attention_num_heads"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_SHAPE_POLICY: Final[str] = (
    "preserve_exact_N_A_T_shape_dtype_and_device"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_conditioned_temporal_retrieval_mass_not_causal_importance"
)

HAZARD_CROSS_ATTENTION_NORMALIZATION_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = MASKED_TEMPORAL_NORMALIZATION_SUPPORTED_DTYPES

DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE: Final[float] = (
    DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE
)

DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE: Final[float] = (
    DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE
)


# =============================================================================
# Public type aliases
# =============================================================================


HazardCrossAttentionScores: TypeAlias = torch.Tensor
HazardCrossAttentionWeights: TypeAlias = torch.Tensor
HazardCrossAttentionTemporalMask: TypeAlias = torch.Tensor


# =============================================================================
# Generic scalar and enum validation
# =============================================================================


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive.")


def _require_positive_finite_number(
    name: str,
    value: int | float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")

    converted = float(value)

    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite.")
    if converted <= 0.0:
        raise ValueError(f"{name} must be strictly positive.")

    return converted


def _normalize_zero_history_policy(
    value: TemporalQueryRetrievalZeroHistoryPolicy | str,
) -> TemporalQueryRetrievalZeroHistoryPolicy:
    if isinstance(value, TemporalQueryRetrievalZeroHistoryPolicy):
        return value

    try:
        return TemporalQueryRetrievalZeroHistoryPolicy(value)
    except (TypeError, ValueError) as error:
        allowed = tuple(
            member.value
            for member in TemporalQueryRetrievalZeroHistoryPolicy
        )
        raise ValueError(
            "Unknown temporal retrieval zero-history policy "
            f"{value!r}. Expected one of {allowed}."
        ) from error


def _validate_config(
    config: TemporalCrossAttentionConfig,
) -> None:
    if not isinstance(config, TemporalCrossAttentionConfig):
        raise TypeError(
            "config must be a TemporalCrossAttentionConfig."
        )


# =============================================================================
# Input and output validation
# =============================================================================


def validate_hazard_cross_attention_normalization_inputs(
    scores: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    expected_num_heads: int | None = None,
) -> None:
    """
    Validate Phase 10 score and temporal-mask alignment.

    Full numerical finiteness and supported-dtype validation intentionally
    mirrors the Phase 8 normalizer so invalid logits are rejected before they
    can be hidden by the mask.
    """

    if not isinstance(scores, torch.Tensor):
        raise TypeError("scores must be a tensor.")
    if not isinstance(timestep_mask, torch.Tensor):
        raise TypeError("timestep_mask must be a tensor.")

    if scores.is_meta:
        raise ValueError("scores cannot reside on the meta device.")
    if timestep_mask.is_meta:
        raise ValueError("timestep_mask cannot reside on the meta device.")

    if scores.layout != torch.strided:
        raise ValueError("scores must use strided tensor layout.")
    if timestep_mask.layout != torch.strided:
        raise ValueError("timestep_mask must use strided tensor layout.")

    if scores.ndim != 3:
        raise ValueError(
            "scores must have shape [N, A, T]; observed "
            f"{tuple(scores.shape)}."
        )
    if timestep_mask.ndim != 2:
        raise ValueError(
            "timestep_mask must have shape [N, T]; observed "
            f"{tuple(timestep_mask.shape)}."
        )

    node_count = int(scores.shape[0])
    num_heads = int(scores.shape[1])
    sequence_length = int(scores.shape[2])

    if node_count <= 0 or num_heads <= 0 or sequence_length <= 0:
        raise ValueError(
            "scores dimensions N, A, and T must all be strictly positive."
        )

    if tuple(timestep_mask.shape) != (
        node_count,
        sequence_length,
    ):
        raise ValueError(
            "timestep_mask must align with scores on N and T; expected "
            f"{(node_count, sequence_length)}, observed "
            f"{tuple(timestep_mask.shape)}."
        )

    if timestep_mask.dtype != torch.bool:
        raise ValueError("timestep_mask must use torch.bool.")

    if scores.device != timestep_mask.device:
        raise ValueError(
            "scores and timestep_mask must share one device."
        )

    if scores.dtype not in (
        HAZARD_CROSS_ATTENTION_NORMALIZATION_SUPPORTED_DTYPES
    ):
        raise ValueError(
            "scores must use torch.float32 or torch.float64; observed "
            f"{scores.dtype}."
        )

    if not bool(torch.isfinite(scores).all().item()):
        raise ValueError(
            "The complete cross-attention score tensor must contain only "
            "finite values before masking."
        )

    if expected_num_heads is not None:
        _require_positive_int(
            "expected_num_heads",
            expected_num_heads,
        )
        if num_heads != expected_num_heads:
            raise ValueError(
                "scores head dimension does not match the configured "
                f"cross-attention head count; expected "
                f"{expected_num_heads}, observed {num_heads}."
            )


def validate_hazard_cross_attention_zero_history_policy(
    timestep_mask: torch.Tensor,
    zero_history_policy: (
        TemporalQueryRetrievalZeroHistoryPolicy
        | str
    ),
) -> TemporalQueryRetrievalZeroHistoryPolicy:
    """Validate zero-history rows against the Phase 10 retrieval policy."""

    if not isinstance(timestep_mask, torch.Tensor):
        raise TypeError("timestep_mask must be a tensor.")
    if timestep_mask.ndim != 2:
        raise ValueError(
            "timestep_mask must have shape [N, T]."
        )
    if timestep_mask.dtype != torch.bool:
        raise ValueError("timestep_mask must use torch.bool.")
    if timestep_mask.is_meta:
        raise ValueError("timestep_mask cannot reside on the meta device.")
    if timestep_mask.layout != torch.strided:
        raise ValueError("timestep_mask must use strided tensor layout.")
    if int(timestep_mask.shape[0]) <= 0 or int(timestep_mask.shape[1]) <= 0:
        raise ValueError(
            "timestep_mask dimensions N and T must be strictly positive."
        )

    policy = _normalize_zero_history_policy(
        zero_history_policy
    )

    if (
        policy
        == TemporalQueryRetrievalZeroHistoryPolicy.LEARNED_FALLBACK
    ):
        raise NotImplementedError(
            "Phase 10 cross-attention normalization does not implement "
            "zero_history_policy='learned_fallback'."
        )

    has_zero_history = bool(
        (~timestep_mask.any(dim=-1)).any().item()
    )

    if (
        has_zero_history
        and policy
        == TemporalQueryRetrievalZeroHistoryPolicy.ERROR
    ):
        raise ValueError(
            "Hazard cross-attention received one or more zero-history "
            "nodes while zero_history_policy='error'."
        )

    return policy


def validate_hazard_cross_attention_weights(
    weights: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    expected_num_heads: int | None = None,
    absolute_tolerance: float = (
        DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> None:
    """Validate the complete Phase 10 normalized-weight contract."""

    absolute_tolerance = _require_positive_finite_number(
        "absolute_tolerance",
        absolute_tolerance,
    )
    relative_tolerance = _require_positive_finite_number(
        "relative_tolerance",
        relative_tolerance,
    )

    validate_hazard_cross_attention_normalization_inputs(
        weights,
        timestep_mask,
        expected_num_heads=expected_num_heads,
    )

    validate_normalized_temporal_weights(
        weights,
        timestep_mask,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )


# =============================================================================
# Thin Phase 8 normalization adapter
# =============================================================================


def hazard_cross_attention_masked_softmax(
    scores: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    expected_num_heads: int | None = None,
    zero_history_policy: (
        TemporalQueryRetrievalZeroHistoryPolicy
        | str
    ) = TemporalQueryRetrievalZeroHistoryPolicy.ZERO,
    absolute_tolerance: float = (
        DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> HazardCrossAttentionWeights:
    """
    Normalize Phase 10 scores by delegating to the Phase 8 implementation.

    This function contains no softmax implementation of its own.
    """

    absolute_tolerance = _require_positive_finite_number(
        "absolute_tolerance",
        absolute_tolerance,
    )
    relative_tolerance = _require_positive_finite_number(
        "relative_tolerance",
        relative_tolerance,
    )

    validate_hazard_cross_attention_normalization_inputs(
        scores,
        timestep_mask,
        expected_num_heads=expected_num_heads,
    )
    validate_hazard_cross_attention_zero_history_policy(
        timestep_mask,
        zero_history_policy,
    )

    weights = masked_temporal_softmax(
        scores,
        timestep_mask,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )

    if tuple(weights.shape) != tuple(scores.shape):
        raise RuntimeError(
            "Phase 8 masked normalization changed the cross-attention "
            "score shape."
        )
    if weights.device != scores.device:
        raise RuntimeError(
            "Phase 8 masked normalization changed the score device."
        )
    if weights.dtype != scores.dtype:
        raise RuntimeError(
            "Phase 8 masked normalization changed the score dtype."
        )

    validate_hazard_cross_attention_weights(
        weights,
        timestep_mask,
        expected_num_heads=expected_num_heads,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )

    return weights


# =============================================================================
# Diagnostics delegated to the Phase 8 numerical authority
# =============================================================================


def hazard_cross_attention_weight_row_mass(
    weights: torch.Tensor,
) -> torch.Tensor:
    """Return per-node, per-head retrieval mass with shape ``[N, A]``."""

    return temporal_weight_row_mass(
        weights
    )


def maximum_hazard_cross_attention_padding_mass(
    weights: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> float:
    """Return the largest absolute weight assigned to an invalid timestep."""

    return maximum_invalid_temporal_mass(
        weights,
        timestep_mask,
    )


def maximum_hazard_cross_attention_row_normalization_error(
    weights: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> float:
    """Return the maximum nonempty node-head deviation from unit mass."""

    return maximum_temporal_row_normalization_error(
        weights,
        timestep_mask,
    )


# =============================================================================
# Configured parameter-free module
# =============================================================================


class HazardCrossAttentionNormalizer(
    nn.Module
):
    """Configured Phase 10 adapter over ``MaskedTemporalSoftmax``."""

    config: TemporalCrossAttentionConfig
    normalizer: MaskedTemporalSoftmax

    def __init__(
        self,
        config: TemporalCrossAttentionConfig,
        *,
        absolute_tolerance: float = (
            DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE
        ),
        relative_tolerance: float = (
            DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE
        ),
    ) -> None:
        super().__init__()

        _validate_config(
            config
        )

        self.config = config
        self.absolute_tolerance = _require_positive_finite_number(
            "absolute_tolerance",
            absolute_tolerance,
        )
        self.relative_tolerance = _require_positive_finite_number(
            "relative_tolerance",
            relative_tolerance,
        )

        # Validate recognized-but-unsupported policy at construction.
        _normalize_zero_history_policy(
            config.zero_history_policy
        )
        if (
            config.zero_history_policy
            == TemporalQueryRetrievalZeroHistoryPolicy.LEARNED_FALLBACK
        ):
            raise NotImplementedError(
                "Phase 10 cross-attention normalization does not implement "
                "zero_history_policy='learned_fallback'."
            )

        self.normalizer = MaskedTemporalSoftmax(
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
        )

    @property
    def num_heads(self) -> int:
        return self.config.num_heads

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

    def validate_configuration(self) -> None:
        _validate_config(
            self.config
        )

        if not isinstance(
            self.normalizer,
            MaskedTemporalSoftmax,
        ):
            raise TypeError(
                "normalizer must be a MaskedTemporalSoftmax."
            )

        if self.parameter_count != 0:
            raise ValueError(
                "HazardCrossAttentionNormalizer must remain parameter-free."
            )

        if (
            self.normalizer.absolute_tolerance
            != self.absolute_tolerance
        ):
            raise ValueError(
                "The Phase 8 normalizer absolute tolerance does not match "
                "the Phase 10 adapter."
            )
        if (
            self.normalizer.relative_tolerance
            != self.relative_tolerance
        ):
            raise ValueError(
                "The Phase 8 normalizer relative tolerance does not match "
                "the Phase 10 adapter."
            )

    def forward(
        self,
        scores: torch.Tensor,
        timestep_mask: torch.Tensor,
    ) -> HazardCrossAttentionWeights:
        self.validate_configuration()

        validate_hazard_cross_attention_normalization_inputs(
            scores,
            timestep_mask,
            expected_num_heads=self.num_heads,
        )
        validate_hazard_cross_attention_zero_history_policy(
            timestep_mask,
            self.zero_history_policy,
        )

        weights = self.normalizer(
            scores,
            timestep_mask,
        )

        if tuple(weights.shape) != tuple(scores.shape):
            raise RuntimeError(
                "MaskedTemporalSoftmax changed the cross-attention score "
                "shape."
            )
        if weights.device != scores.device:
            raise RuntimeError(
                "MaskedTemporalSoftmax changed the cross-attention device."
            )
        if weights.dtype != scores.dtype:
            raise RuntimeError(
                "MaskedTemporalSoftmax changed the cross-attention dtype."
            )

        validate_hazard_cross_attention_weights(
            weights,
            timestep_mask,
            expected_num_heads=self.num_heads,
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
        )

        return weights

    def extra_repr(self) -> str:
        return (
            f"num_heads={self.num_heads}, "
            f"zero_history_policy={self.zero_history_policy.value!r}, "
            f"absolute_tolerance={self.absolute_tolerance:.8g}, "
            f"relative_tolerance={self.relative_tolerance:.8g}"
        )


# =============================================================================
# Builders, predicates, and thin execution helpers
# =============================================================================


def build_hazard_cross_attention_normalizer(
    config: TemporalCrossAttentionConfig,
    *,
    absolute_tolerance: float = (
        DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> HazardCrossAttentionNormalizer:
    """Build the configured parameter-free Phase 10 normalizer."""

    return HazardCrossAttentionNormalizer(
        config,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )


def is_hazard_cross_attention_normalizer(
    value: object,
) -> bool:
    """Return whether ``value`` is the canonical Phase 10 normalizer."""

    return isinstance(
        value,
        HazardCrossAttentionNormalizer,
    )


def normalize_hazard_cross_attention_scores(
    module: HazardCrossAttentionNormalizer,
    scores: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> HazardCrossAttentionWeights:
    """Thin functional wrapper around the configured normalizer."""

    if not isinstance(
        module,
        HazardCrossAttentionNormalizer,
    ):
        raise TypeError(
            "module must be a HazardCrossAttentionNormalizer."
        )

    return module(
        scores,
        timestep_mask,
    )


# =============================================================================
# Compact aliases
# =============================================================================


CrossAttentionNormalizer = HazardCrossAttentionNormalizer
HazardTemporalRetrievalNormalizer = HazardCrossAttentionNormalizer

build_cross_attention_normalizer = (
    build_hazard_cross_attention_normalizer
)

normalize_cross_attention_scores = (
    normalize_hazard_cross_attention_scores
)

masked_hazard_cross_attention_softmax = (
    hazard_cross_attention_masked_softmax
)

validate_retrieval_weights = (
    validate_hazard_cross_attention_weights
)

retrieval_weight_row_mass = (
    hazard_cross_attention_weight_row_mass
)

maximum_invalid_retrieval_mass = (
    maximum_hazard_cross_attention_padding_mass
)

maximum_retrieval_row_normalization_error = (
    maximum_hazard_cross_attention_row_normalization_error
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_MASK_POLARITY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_REUSE_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_FINITE_INPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_NONEMPTY_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_PADDING_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_ZERO_HISTORY_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_GRADIENT_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_PARAMETER_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_HEAD_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_SHAPE_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_SCIENTIFIC_INTERPRETATION",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_SUPPORTED_DTYPES",
    "DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE",
    "DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE",
    "HazardCrossAttentionScores",
    "HazardCrossAttentionWeights",
    "HazardCrossAttentionTemporalMask",
    "validate_hazard_cross_attention_normalization_inputs",
    "validate_hazard_cross_attention_zero_history_policy",
    "validate_hazard_cross_attention_weights",
    "hazard_cross_attention_masked_softmax",
    "hazard_cross_attention_weight_row_mass",
    "maximum_hazard_cross_attention_padding_mass",
    "maximum_hazard_cross_attention_row_normalization_error",
    "HazardCrossAttentionNormalizer",
    "CrossAttentionNormalizer",
    "HazardTemporalRetrievalNormalizer",
    "build_hazard_cross_attention_normalizer",
    "build_cross_attention_normalizer",
    "is_hazard_cross_attention_normalizer",
    "normalize_hazard_cross_attention_scores",
    "normalize_cross_attention_scores",
    "masked_hazard_cross_attention_softmax",
    "validate_retrieval_weights",
    "retrieval_weight_row_mass",
    "maximum_invalid_retrieval_mass",
    "maximum_retrieval_row_normalization_error",
)
