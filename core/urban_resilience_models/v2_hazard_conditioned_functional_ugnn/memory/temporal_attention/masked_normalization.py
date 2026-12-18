"""
Mask-aware temporal normalization for Phase 8 generic temporal attention.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    masked_normalization.py

This module converts finite temporal scores

    scores:        [N, A, T]
    timestep_mask: [N, T]

into normalized temporal pooling weights

    weights:       [N, A, T]

with the frozen polarity:

    True  = valid temporal position
    False = padded or otherwise invalid temporal position

Normalization contract
----------------------

For every nonempty node and every attention head:

- invalid positions receive exact-zero mass;
- valid weights are finite and nonnegative;
- valid weights sum to one within floating-point tolerance.

For every zero-history node:

- all temporal weights are exactly zero;
- row mass is exactly zero;
- no score position contributes gradient.

The complete input score tensor is required to be finite before masking.
Nonfinite padded logits are therefore rejected rather than silently hidden.

Safe all-masked handling
------------------------

Softmax is never applied to a row containing only negative infinity.

The implementation:

1. expands the source mask over heads;
2. replaces invalid positions with negative infinity;
3. replaces complete empty rows with finite zero placeholders;
4. applies softmax;
5. writes invalid positions to exact zero;
6. writes every all-masked row to exact zero;
7. validates normalization and padding mass.

Boundary
-------------------

This module performs numerical normalization only. It does not:

- construct temporal scores;
- pool encoded states;
- reduce attention heads;
- consume hazard context;
- interpret pooling weights causally;
- detach pooling weights from autograd.
"""

from __future__ import annotations

import math
from typing import Final

import torch
from torch import nn


# =============================================================================
# Module identity and frozen semantics
# =============================================================================


MASKED_TEMPORAL_NORMALIZATION_IMPLEMENTATION_VERSION: Final[str] = "0.1"

MASKED_TEMPORAL_NORMALIZATION_AXIS_ORDER: Final[str] = "node_head_time"

MASKED_TEMPORAL_NORMALIZATION_MASK_POLARITY: Final[str] = (
    "true_is_valid_false_is_padding"
)

MASKED_TEMPORAL_NORMALIZATION_NONEMPTY_POLICY: Final[str] = (
    "softmax_over_valid_timesteps_only"
)

MASKED_TEMPORAL_NORMALIZATION_ZERO_HISTORY_POLICY: Final[str] = (
    "exact_zero_weights_and_zero_row_mass"
)

MASKED_TEMPORAL_NORMALIZATION_PADDING_POLICY: Final[str] = (
    "exact_zero_mass_at_invalid_timesteps"
)

MASKED_TEMPORAL_NORMALIZATION_FINITE_INPUT_POLICY: Final[str] = (
    "entire_score_tensor_must_be_finite_before_masking"
)

MASKED_TEMPORAL_NORMALIZATION_GRADIENT_POLICY: Final[str] = (
    "invalid_and_zero_history_score_positions_receive_zero_gradient"
)

MASKED_TEMPORAL_NORMALIZATION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "normalized_temporal_pooling_weights_not_causal_importance"
)

MASKED_TEMPORAL_NORMALIZATION_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)

DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE: Final[float] = 1e-7

DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE: Final[float] = 1e-6


# =============================================================================
# Scalar and tensor validation
# =============================================================================


def _require_positive_finite_number(
    name: str,
    value: int | float,
) -> float:
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            (
                int,
                float,
            ),
        )
    ):
        raise TypeError(
            f"{name} must be numeric."
        )

    converted = float(
        value
    )

    if not math.isfinite(
        converted
    ):
        raise ValueError(
            f"{name} must be finite."
        )

    if converted <= 0.0:
        raise ValueError(
            f"{name} must be strictly positive."
        )

    return converted


def _validate_temporal_normalization_inputs(
    scores: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> None:
    if not isinstance(
        scores,
        torch.Tensor,
    ):
        raise TypeError(
            "scores must be a tensor."
        )

    if not isinstance(
        timestep_mask,
        torch.Tensor,
    ):
        raise TypeError(
            "timestep_mask must be a tensor."
        )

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

    node_count = int(
        scores.shape[
            0
        ]
    )
    num_heads = int(
        scores.shape[
            1
        ]
    )
    sequence_length = int(
        scores.shape[
            2
        ]
    )

    if (
        node_count <= 0
        or num_heads <= 0
        or sequence_length <= 0
    ):
        raise ValueError(
            "scores dimensions N, A, and T must all be strictly positive."
        )

    if tuple(
        timestep_mask.shape
    ) != (
        node_count,
        sequence_length,
    ):
        raise ValueError(
            "timestep_mask must align with scores on N and T; expected "
            f"{(node_count, sequence_length)}, observed "
            f"{tuple(timestep_mask.shape)}."
        )

    if timestep_mask.dtype != torch.bool:
        raise ValueError(
            "timestep_mask must use torch.bool."
        )

    if scores.device != timestep_mask.device:
        raise ValueError(
            "scores and timestep_mask must share one device."
        )

    if scores.dtype not in MASKED_TEMPORAL_NORMALIZATION_SUPPORTED_DTYPES:
        raise ValueError(
            "scores must use torch.float32 or torch.float64; observed "
            f"{scores.dtype}."
        )

    if not bool(
        torch.isfinite(
            scores
        ).all().item()
    ):
        raise ValueError(
            "The complete score tensor must contain only finite values "
            "before masking."
        )


def _expanded_temporal_mask(
    timestep_mask: torch.Tensor,
    *,
    num_heads: int,
) -> torch.Tensor:
    return (
        timestep_mask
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
# Output validation
# =============================================================================


def temporal_weight_row_mass(
    weights: torch.Tensor,
) -> torch.Tensor:
    """Return per-node, per-head temporal mass with shape ``[N, A]``."""

    if not isinstance(
        weights,
        torch.Tensor,
    ):
        raise TypeError(
            "weights must be a tensor."
        )

    if weights.ndim != 3:
        raise ValueError(
            "weights must have shape [N, A, T]."
        )

    return weights.sum(
        dim=-1
    )


def maximum_temporal_row_normalization_error(
    weights: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> float:
    """
    Return the largest absolute row-mass error among nonempty node-head rows.

    Returns ``0.0`` when the batch has no nonempty history.
    """

    _validate_temporal_normalization_inputs(
        weights,
        timestep_mask,
    )

    has_history = timestep_mask.any(
        dim=-1
    )

    if not bool(
        has_history.any().item()
    ):
        return 0.0

    row_mass = temporal_weight_row_mass(
        weights
    )
    valid_mass = row_mass[
        has_history
    ]
    error = torch.abs(
        valid_mass
        - torch.ones_like(
            valid_mass
        )
    )
    return float(
        error.max().item()
    )


def maximum_invalid_temporal_mass(
    weights: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> float:
    """
    Return the largest absolute weight assigned to an invalid timestep.

    Returns ``0.0`` when there are no invalid temporal positions.
    """

    _validate_temporal_normalization_inputs(
        weights,
        timestep_mask,
    )

    expanded_mask = _expanded_temporal_mask(
        timestep_mask,
        num_heads=int(
            weights.shape[
                1
            ]
        ),
    )
    invalid = weights[
        ~expanded_mask
    ]

    if invalid.numel() == 0:
        return 0.0

    return float(
        invalid.abs().max().item()
    )


def validate_normalized_temporal_weights(
    weights: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    absolute_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> None:
    """Validate the complete Phase 8 normalized-weight contract."""

    absolute_tolerance = _require_positive_finite_number(
        "absolute_tolerance",
        absolute_tolerance,
    )
    relative_tolerance = _require_positive_finite_number(
        "relative_tolerance",
        relative_tolerance,
    )

    _validate_temporal_normalization_inputs(
        weights,
        timestep_mask,
    )

    if bool(
        (
            weights
            < 0
        ).any().item()
    ):
        raise ValueError(
            "normalized temporal weights must be nonnegative."
        )

    expanded_mask = _expanded_temporal_mask(
        timestep_mask,
        num_heads=int(
            weights.shape[
                1
            ]
        ),
    )

    invalid_weights = weights[
        ~expanded_mask
    ]

    if invalid_weights.numel() > 0 and not torch.equal(
        invalid_weights,
        torch.zeros_like(
            invalid_weights
        ),
    ):
        raise ValueError(
            "normalized temporal weights at invalid timesteps must be "
            "exactly zero."
        )

    row_mass = weights.sum(
        dim=-1
    )
    has_history = timestep_mask.any(
        dim=-1
    )

    nonempty_mass = row_mass[
        has_history
    ]

    if nonempty_mass.numel() > 0:
        expected_one = torch.ones_like(
            nonempty_mass
        )

        if not bool(
            torch.isclose(
                nonempty_mass,
                expected_one,
                atol=absolute_tolerance,
                rtol=relative_tolerance,
            ).all().item()
        ):
            raise ValueError(
                "Every nonempty node-head row must have temporal mass one "
                "within tolerance."
            )

    zero_history_mass = row_mass[
        ~has_history
    ]

    if zero_history_mass.numel() > 0 and not torch.equal(
        zero_history_mass,
        torch.zeros_like(
            zero_history_mass
        ),
    ):
        raise ValueError(
            "Every zero-history node-head row must have exact-zero "
            "temporal mass."
        )


# =============================================================================
# Safe masked softmax
# =============================================================================


def masked_temporal_softmax(
    scores: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    absolute_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> torch.Tensor:
    """
    Normalize ``scores [N, A, T]`` over valid temporal positions only.

    The returned tensor remains attached to autograd.
    """

    absolute_tolerance = _require_positive_finite_number(
        "absolute_tolerance",
        absolute_tolerance,
    )
    relative_tolerance = _require_positive_finite_number(
        "relative_tolerance",
        relative_tolerance,
    )

    _validate_temporal_normalization_inputs(
        scores,
        timestep_mask,
    )

    num_heads = int(
        scores.shape[
            1
        ]
    )
    expanded_mask = _expanded_temporal_mask(
        timestep_mask,
        num_heads=num_heads,
    )
    has_history = timestep_mask.any(
        dim=-1
    )

    masked_scores = scores.masked_fill(
        ~expanded_mask,
        -torch.inf,
    )

    safe_scores = torch.where(
        has_history.view(
            -1,
            1,
            1,
        ),
        masked_scores,
        torch.zeros_like(
            masked_scores
        ),
    )

    weights = torch.softmax(
        safe_scores,
        dim=-1,
    )

    weights = weights.masked_fill(
        ~expanded_mask,
        0.0,
    )

    weights = weights.masked_fill(
        ~has_history.view(
            -1,
            1,
            1,
        ),
        0.0,
    )

    validate_normalized_temporal_weights(
        weights,
        timestep_mask,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )

    return weights


# =============================================================================
# Parameter-free module wrapper
# =============================================================================


class MaskedTemporalSoftmax(
    nn.Module
):
    """Parameter-free module wrapper around ``masked_temporal_softmax``."""

    def __init__(
        self,
        *,
        absolute_tolerance: float = (
            DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE
        ),
        relative_tolerance: float = (
            DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE
        ),
    ) -> None:
        super().__init__()

        self.absolute_tolerance = _require_positive_finite_number(
            "absolute_tolerance",
            absolute_tolerance,
        )
        self.relative_tolerance = _require_positive_finite_number(
            "relative_tolerance",
            relative_tolerance,
        )

    def forward(
        self,
        scores: torch.Tensor,
        timestep_mask: torch.Tensor,
    ) -> torch.Tensor:
        return masked_temporal_softmax(
            scores,
            timestep_mask,
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"absolute_tolerance={self.absolute_tolerance:.8g}, "
            f"relative_tolerance={self.relative_tolerance:.8g}"
        )


# =============================================================================
# Compact aliases
# =============================================================================


MaskedTemporalNormalizer = MaskedTemporalSoftmax

normalize_temporal_scores = masked_temporal_softmax
validate_temporal_weights = validate_normalized_temporal_weights
temporal_row_mass = temporal_weight_row_mass


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Identity and frozen semantics.
    "MASKED_TEMPORAL_NORMALIZATION_IMPLEMENTATION_VERSION",
    "MASKED_TEMPORAL_NORMALIZATION_AXIS_ORDER",
    "MASKED_TEMPORAL_NORMALIZATION_MASK_POLARITY",
    "MASKED_TEMPORAL_NORMALIZATION_NONEMPTY_POLICY",
    "MASKED_TEMPORAL_NORMALIZATION_ZERO_HISTORY_POLICY",
    "MASKED_TEMPORAL_NORMALIZATION_PADDING_POLICY",
    "MASKED_TEMPORAL_NORMALIZATION_FINITE_INPUT_POLICY",
    "MASKED_TEMPORAL_NORMALIZATION_GRADIENT_POLICY",
    "MASKED_TEMPORAL_NORMALIZATION_SCIENTIFIC_INTERPRETATION",
    "MASKED_TEMPORAL_NORMALIZATION_SUPPORTED_DTYPES",
    "DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE",
    "DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE",

    # Numerical functions.
    "masked_temporal_softmax",
    "validate_normalized_temporal_weights",
    "temporal_weight_row_mass",
    "maximum_temporal_row_normalization_error",
    "maximum_invalid_temporal_mass",

    # Module wrapper.
    "MaskedTemporalSoftmax",

    # Compact aliases.
    "MaskedTemporalNormalizer",
    "normalize_temporal_scores",
    "validate_temporal_weights",
    "temporal_row_mass",
)
