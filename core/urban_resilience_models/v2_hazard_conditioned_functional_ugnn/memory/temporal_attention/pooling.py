"""
Weighted temporal pooling for Phase 8 generic temporal attention.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    pooling.py

This module combines normalized temporal pooling weights

    weights:          [N, A, T]

with an already encoded temporal sequence

    encoded_sequence: [N, T, H]

to produce one pooled state per node and attention head

    per_head_states:  [N, A, H]

according to

    per_head_states[n, a, h]
        = sum_t weights[n, a, t] * encoded_sequence[n, t, h]

where:

- ``N`` is the preserved node axis;
- ``A`` is the temporal-attention head axis;
- ``T`` is the preserved temporal axis;
- ``H`` is the encoded sequence width.

Boundary
-------------------

This module performs only weighted temporal aggregation. It does not:

- construct temporal scores;
- normalize scores;
- reduce attention heads;
- project pooled states;
- consume hazard context;
- consume external node context;
- consume temporal coordinates as model inputs;
- mix nodes;
- create ``TemporalPoolingOutput``;
- retain per-head states in the public Phase 8 run contract;
- interpret pooling weights causally.

Mask and zero-history semantics
-------------------------------

The shared ``TemporalSequenceEncoding`` contract requires encoded padded
positions to be exact zero. The normalized-weight contract requires:

- exact-zero weight at every invalid timestep;
- unit temporal mass for every nonempty node-head row;
- exact-zero temporal mass for every zero-history node-head row.

Consequently:

- padded encoded positions contribute exactly zero;
- padded pooling-weight positions contribute exactly zero;
- zero-history per-head states are exact zero;
- gradients through padded encoded positions are exact zero;
- gradients through padded and zero-history weight positions are exact zero.

The top-level temporal-attention module owns the explicit all-zero-batch
short circuit. This lower-level pooling operation remains mathematically valid
for all-zero batches and returns exact-zero per-head states.
"""

from __future__ import annotations

from typing import Final

import torch
from torch import nn

from ..schemas.sequence_encoding import (
    TemporalSequenceEncoding,
)
from .masked_normalization import (
    DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE,
    DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE,
    validate_normalized_temporal_weights,
)


# =============================================================================
# Module identity and frozen semantics
# =============================================================================


TEMPORAL_WEIGHTED_POOLING_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TEMPORAL_WEIGHTED_POOLING_INPUT_WEIGHT_AXIS_ORDER: Final[str] = (
    "node_head_time"
)

TEMPORAL_WEIGHTED_POOLING_INPUT_SEQUENCE_AXIS_ORDER: Final[str] = (
    "node_time_hidden"
)

TEMPORAL_WEIGHTED_POOLING_OUTPUT_AXIS_ORDER: Final[str] = (
    "node_head_hidden"
)

TEMPORAL_WEIGHTED_POOLING_EQUATION: Final[str] = (
    "sum_over_time_weight_times_encoded_state"
)

TEMPORAL_WEIGHTED_POOLING_VALUE_POLICY: Final[str] = (
    "encoded_sequence_without_value_projection"
)

TEMPORAL_WEIGHTED_POOLING_PADDING_POLICY: Final[str] = (
    "exact_zero_contribution_from_invalid_timesteps"
)

TEMPORAL_WEIGHTED_POOLING_ZERO_HISTORY_POLICY: Final[str] = (
    "exact_zero_per_head_state"
)

TEMPORAL_WEIGHTED_POOLING_GRADIENT_POLICY: Final[str] = (
    "zero_gradient_through_invalid_encoded_and_weight_positions"
)

TEMPORAL_WEIGHTED_POOLING_HEAD_REDUCTION_POLICY: Final[str] = (
    "not_performed_in_this_module"
)

TEMPORAL_WEIGHTED_POOLING_NODE_MIXING_POLICY: Final[str] = (
    "independent_per_node"
)

TEMPORAL_WEIGHTED_POOLING_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "weighted_temporal_aggregation_not_causal_historical_importance"
)

TEMPORAL_WEIGHTED_POOLING_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)


# =============================================================================
# Validation helpers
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

    if not torch.isfinite(
        torch.tensor(
            converted,
            dtype=torch.float64,
        )
    ).item():
        raise ValueError(
            f"{name} must be finite."
        )

    if converted <= 0.0:
        raise ValueError(
            f"{name} must be strictly positive."
        )

    return converted


def _validate_source_encoding(
    source_encoding: TemporalSequenceEncoding,
) -> None:
    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )

    sequence = source_encoding.encoded_sequence
    mask = source_encoding.timestep_mask

    if sequence.ndim != 3:
        raise ValueError(
            "source encoded sequence must have shape [N, T, H]."
        )

    if mask.ndim != 2:
        raise ValueError(
            "source timestep mask must have shape [N, T]."
        )

    if tuple(
        sequence.shape[
            :2
        ]
    ) != tuple(
        mask.shape
    ):
        raise ValueError(
            "source encoded sequence and timestep mask must align on N and T."
        )

    if mask.dtype != torch.bool:
        raise ValueError(
            "source timestep mask must use torch.bool."
        )

    if sequence.device != mask.device:
        raise ValueError(
            "source encoded sequence and timestep mask must share one device."
        )

    if sequence.dtype not in TEMPORAL_WEIGHTED_POOLING_SUPPORTED_DTYPES:
        raise ValueError(
            "Temporal weighted pooling supports only torch.float32 and "
            f"torch.float64; observed {sequence.dtype}."
        )

    if not bool(
        torch.isfinite(
            sequence
        ).all().item()
    ):
        raise ValueError(
            "source encoded sequence must contain only finite values."
        )

    invalid_values = sequence[
        ~mask
    ]

    if invalid_values.numel() > 0 and not torch.equal(
        invalid_values,
        torch.zeros_like(
            invalid_values
        ),
    ):
        raise ValueError(
            "source encoded sequence must be exactly zero at invalid "
            "timesteps."
        )


def _validate_pooling_weights_alignment(
    pooling_weights: torch.Tensor,
    source_encoding: TemporalSequenceEncoding,
) -> None:
    if not isinstance(
        pooling_weights,
        torch.Tensor,
    ):
        raise TypeError(
            "pooling_weights must be a tensor."
        )

    if pooling_weights.ndim != 3:
        raise ValueError(
            "pooling_weights must have shape [N, A, T]; observed "
            f"{tuple(pooling_weights.shape)}."
        )

    node_count = int(
        pooling_weights.shape[
            0
        ]
    )
    num_heads = int(
        pooling_weights.shape[
            1
        ]
    )
    sequence_length = int(
        pooling_weights.shape[
            2
        ]
    )

    if (
        node_count <= 0
        or num_heads <= 0
        or sequence_length <= 0
    ):
        raise ValueError(
            "pooling_weights dimensions N, A, and T must all be strictly "
            "positive."
        )

    expected_shape = (
        source_encoding.node_count,
        num_heads,
        source_encoding.sequence_length,
    )

    if tuple(
        pooling_weights.shape
    ) != expected_shape:
        raise ValueError(
            "pooling_weights must align with source encoding on N and T; "
            f"expected {expected_shape}, observed "
            f"{tuple(pooling_weights.shape)}."
        )

    if pooling_weights.device != source_encoding.device:
        raise ValueError(
            "pooling_weights and source encoding must share one device."
        )

    if pooling_weights.dtype != source_encoding.dtype:
        raise ValueError(
            "pooling_weights and source encoding must use one dtype."
        )


def validate_temporal_pooling_inputs(
    pooling_weights: torch.Tensor,
    source_encoding: TemporalSequenceEncoding,
    *,
    absolute_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> None:
    """
    Validate the complete lower-level weighted-pooling input contract.
    """

    absolute_tolerance = _require_positive_finite_number(
        "absolute_tolerance",
        absolute_tolerance,
    )
    relative_tolerance = _require_positive_finite_number(
        "relative_tolerance",
        relative_tolerance,
    )

    _validate_source_encoding(
        source_encoding
    )
    _validate_pooling_weights_alignment(
        pooling_weights,
        source_encoding,
    )
    validate_normalized_temporal_weights(
        pooling_weights,
        source_encoding.timestep_mask,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )


def validate_per_head_temporal_states(
    per_head_states: torch.Tensor,
    *,
    pooling_weights: torch.Tensor,
    source_encoding: TemporalSequenceEncoding,
) -> None:
    """
    Validate shape, dtype, device, finiteness, and zero-history semantics.
    """

    if not isinstance(
        per_head_states,
        torch.Tensor,
    ):
        raise TypeError(
            "per_head_states must be a tensor."
        )

    if per_head_states.ndim != 3:
        raise ValueError(
            "per_head_states must have shape [N, A, H]; observed "
            f"{tuple(per_head_states.shape)}."
        )

    expected_shape = (
        source_encoding.node_count,
        int(
            pooling_weights.shape[
                1
            ]
        ),
        source_encoding.hidden_dim,
    )

    if tuple(
        per_head_states.shape
    ) != expected_shape:
        raise ValueError(
            "per_head_states shape does not match source encoding and "
            f"pooling heads; expected {expected_shape}, observed "
            f"{tuple(per_head_states.shape)}."
        )

    if per_head_states.device != source_encoding.device:
        raise ValueError(
            "per_head_states and source encoding must share one device."
        )

    if per_head_states.dtype != source_encoding.dtype:
        raise ValueError(
            "per_head_states and source encoding must use one dtype."
        )

    if not bool(
        torch.isfinite(
            per_head_states
        ).all().item()
    ):
        raise ValueError(
            "per_head_states must contain only finite values."
        )

    zero_history = ~source_encoding.timestep_mask.any(
        dim=-1
    )

    zero_history_states = per_head_states[
        zero_history
    ]

    if zero_history_states.numel() > 0 and not torch.equal(
        zero_history_states,
        torch.zeros_like(
            zero_history_states
        ),
    ):
        raise ValueError(
            "zero-history per-head temporal states must be exactly zero."
        )


# =============================================================================
# Weighted temporal pooling
# =============================================================================


def pool_temporal_sequence_per_head(
    pooling_weights: torch.Tensor,
    source_encoding: TemporalSequenceEncoding,
    *,
    absolute_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> torch.Tensor:
    """
    Return weighted per-head temporal states with shape ``[N, A, H]``.

    The function preserves autograd and performs no head reduction.
    """

    validate_temporal_pooling_inputs(
        pooling_weights,
        source_encoding,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )

    per_head_states = torch.einsum(
        "nat,nth->nah",
        pooling_weights,
        source_encoding.encoded_sequence,
    )

    zero_history = ~source_encoding.timestep_mask.any(
        dim=-1
    )

    if bool(
        zero_history.any().item()
    ):
        per_head_states = per_head_states.masked_fill(
            zero_history.view(
                -1,
                1,
                1,
            ),
            0.0,
        )

    validate_per_head_temporal_states(
        per_head_states,
        pooling_weights=pooling_weights,
        source_encoding=source_encoding,
    )

    return per_head_states


# =============================================================================
# Parameter-free module wrapper
# =============================================================================


class TemporalWeightedPooling(
    nn.Module
):
    """
    Parameter-free module wrapper for weighted temporal aggregation.
    """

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
        pooling_weights: torch.Tensor,
        source_encoding: TemporalSequenceEncoding,
    ) -> torch.Tensor:
        return pool_temporal_sequence_per_head(
            pooling_weights,
            source_encoding,
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"absolute_tolerance={self.absolute_tolerance:.8g}, "
            f"relative_tolerance={self.relative_tolerance:.8g}, "
            "parameter_free=True"
        )


# =============================================================================
# Compact aliases
# =============================================================================


TemporalAttentionPooling = TemporalWeightedPooling
WeightedTemporalPooling = TemporalWeightedPooling

pool_temporal_sequence = pool_temporal_sequence_per_head
weighted_temporal_pool = pool_temporal_sequence_per_head
validate_temporal_pooling_output = validate_per_head_temporal_states


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Identity and frozen semantics.
    "TEMPORAL_WEIGHTED_POOLING_IMPLEMENTATION_VERSION",
    "TEMPORAL_WEIGHTED_POOLING_INPUT_WEIGHT_AXIS_ORDER",
    "TEMPORAL_WEIGHTED_POOLING_INPUT_SEQUENCE_AXIS_ORDER",
    "TEMPORAL_WEIGHTED_POOLING_OUTPUT_AXIS_ORDER",
    "TEMPORAL_WEIGHTED_POOLING_EQUATION",
    "TEMPORAL_WEIGHTED_POOLING_VALUE_POLICY",
    "TEMPORAL_WEIGHTED_POOLING_PADDING_POLICY",
    "TEMPORAL_WEIGHTED_POOLING_ZERO_HISTORY_POLICY",
    "TEMPORAL_WEIGHTED_POOLING_GRADIENT_POLICY",
    "TEMPORAL_WEIGHTED_POOLING_HEAD_REDUCTION_POLICY",
    "TEMPORAL_WEIGHTED_POOLING_NODE_MIXING_POLICY",
    "TEMPORAL_WEIGHTED_POOLING_SCIENTIFIC_INTERPRETATION",
    "TEMPORAL_WEIGHTED_POOLING_SUPPORTED_DTYPES",

    # Validation.
    "validate_temporal_pooling_inputs",
    "validate_per_head_temporal_states",

    # Weighted pooling.
    "pool_temporal_sequence_per_head",
    "TemporalWeightedPooling",

    # Compact aliases.
    "TemporalAttentionPooling",
    "WeightedTemporalPooling",
    "pool_temporal_sequence",
    "weighted_temporal_pool",
    "validate_temporal_pooling_output",
)
