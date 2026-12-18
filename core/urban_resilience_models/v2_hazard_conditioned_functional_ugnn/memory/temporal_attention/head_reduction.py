"""
Deterministic head reduction for Phase 8 generic temporal attention.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    head_reduction.py

This module converts per-head temporal states

    per_head_states: [N, A, H]

into the public pooled-memory representation

    pooled_memory:   [N, P]

using one of the frozen Phase 8 reductions:

``single_head``
    Requires ``A == 1`` and returns ``per_head_states[:, 0, :]``.

``mean``
    Requires ``A > 1`` and returns the deterministic arithmetic mean over
    heads. The output width is ``P = H``.

``concat``
    Requires ``A > 1`` and flattens heads in head-major order:

        [N, A, H] -> [N, A * H]

    The output ordering is:

        head 0 features,
        head 1 features,
        ...,
        head A - 1 features.

Boundary
-------------------

This module performs deterministic reduction only. It does not:

- score temporal positions;
- normalize temporal weights;
- pool across time;
- learn head weights;
- project concatenated states;
- consume hazard context;
- consume external node context;
- mix nodes;
- construct ``TemporalPoolingOutput``;
- interpret heads or temporal weights causally.

Zero-history behavior
---------------------

An optional source-aligned ``zero_history_mask [N]`` may be supplied.
Rows marked ``True`` are written to exact zero after reduction. This also
ensures exact-zero gradients through all corresponding per-head inputs.

The top-level Phase 8 module should pass the zero-history mask derived from the
source ``TemporalSequenceEncoding``.
"""

from __future__ import annotations

from typing import Final

import torch
from torch import nn

from ..config import (
    TemporalAttentionConfig,
)
from ..schemas.temporal_pooling import (
    TemporalPoolingHeadReduction,
)


# =============================================================================
# Module identity and frozen semantics
# =============================================================================


TEMPORAL_HEAD_REDUCTION_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TEMPORAL_HEAD_REDUCTION_INPUT_AXIS_ORDER: Final[str] = (
    "node_head_hidden"
)

TEMPORAL_HEAD_REDUCTION_OUTPUT_AXIS_ORDER: Final[str] = (
    "node_pooled_feature"
)

TEMPORAL_HEAD_REDUCTION_SINGLE_HEAD_POLICY: Final[str] = (
    "select_the_only_head_without_projection"
)

TEMPORAL_HEAD_REDUCTION_MEAN_POLICY: Final[str] = (
    "deterministic_arithmetic_mean_over_heads"
)

TEMPORAL_HEAD_REDUCTION_CONCAT_POLICY: Final[str] = (
    "deterministic_head_major_flattening_without_projection"
)

TEMPORAL_HEAD_REDUCTION_CONCAT_ORDER: Final[str] = "head_major"

TEMPORAL_HEAD_REDUCTION_PARAMETER_POLICY: Final[str] = (
    "parameter_free"
)

TEMPORAL_HEAD_REDUCTION_ZERO_HISTORY_POLICY: Final[str] = (
    "exact_zero_output_and_zero_input_gradient_for_marked_rows"
)

TEMPORAL_HEAD_REDUCTION_NODE_MIXING_POLICY: Final[str] = (
    "independent_per_node"
)

TEMPORAL_HEAD_REDUCTION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "deterministic_head_aggregation_not_head_importance"
)

TEMPORAL_HEAD_REDUCTION_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)

SUPPORTED_TEMPORAL_HEAD_REDUCTIONS: Final[
    tuple[TemporalPoolingHeadReduction, ...]
] = (
    TemporalPoolingHeadReduction.SINGLE_HEAD,
    TemporalPoolingHeadReduction.MEAN,
    TemporalPoolingHeadReduction.CONCAT,
)


# =============================================================================
# Validation helpers
# =============================================================================


def _normalize_head_reduction(
    value: TemporalPoolingHeadReduction | str,
) -> TemporalPoolingHeadReduction:
    if isinstance(
        value,
        TemporalPoolingHeadReduction,
    ):
        reduction = value
    else:
        try:
            reduction = TemporalPoolingHeadReduction(
                value
            )
        except (
            TypeError,
            ValueError,
        ) as error:
            allowed = tuple(
                member.value
                for member in SUPPORTED_TEMPORAL_HEAD_REDUCTIONS
            )
            raise ValueError(
                f"Unknown temporal head reduction {value!r}. "
                f"Expected one of {allowed}."
            ) from error

    if reduction not in SUPPORTED_TEMPORAL_HEAD_REDUCTIONS:
        allowed = tuple(
            member.value
            for member in SUPPORTED_TEMPORAL_HEAD_REDUCTIONS
        )
        raise ValueError(
            "Phase 8 temporal attention supports only deterministic "
            f"head reductions {allowed}; observed {reduction.value!r}."
        )

    return reduction


def _validate_per_head_states(
    per_head_states: torch.Tensor,
) -> tuple[int, int, int]:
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

    node_count = int(
        per_head_states.shape[
            0
        ]
    )
    num_heads = int(
        per_head_states.shape[
            1
        ]
    )
    hidden_dim = int(
        per_head_states.shape[
            2
        ]
    )

    if (
        node_count <= 0
        or num_heads <= 0
        or hidden_dim <= 0
    ):
        raise ValueError(
            "per_head_states dimensions N, A, and H must all be strictly "
            "positive."
        )

    if (
        per_head_states.dtype
        not in TEMPORAL_HEAD_REDUCTION_SUPPORTED_DTYPES
    ):
        raise ValueError(
            "Temporal head reduction supports only torch.float32 and "
            f"torch.float64; observed {per_head_states.dtype}."
        )

    if not bool(
        torch.isfinite(
            per_head_states
        ).all().item()
    ):
        raise ValueError(
            "per_head_states must contain only finite values."
        )

    return (
        node_count,
        num_heads,
        hidden_dim,
    )


def _validate_zero_history_mask(
    zero_history_mask: torch.Tensor | None,
    *,
    node_count: int,
    device: torch.device,
) -> None:
    if zero_history_mask is None:
        return

    if not isinstance(
        zero_history_mask,
        torch.Tensor,
    ):
        raise TypeError(
            "zero_history_mask must be a tensor or None."
        )

    if zero_history_mask.ndim != 1:
        raise ValueError(
            "zero_history_mask must have shape [N]; observed "
            f"{tuple(zero_history_mask.shape)}."
        )

    if tuple(
        zero_history_mask.shape
    ) != (
        node_count,
    ):
        raise ValueError(
            "zero_history_mask must align with per_head_states on N; "
            f"expected {(node_count,)}, observed "
            f"{tuple(zero_history_mask.shape)}."
        )

    if zero_history_mask.dtype != torch.bool:
        raise ValueError(
            "zero_history_mask must use torch.bool."
        )

    if zero_history_mask.device != device:
        raise ValueError(
            "zero_history_mask and per_head_states must share one device."
        )

    if zero_history_mask.requires_grad:
        raise ValueError(
            "zero_history_mask must not require gradients."
        )


def expected_reduced_temporal_dim(
    *,
    num_heads: int,
    hidden_dim: int,
    head_reduction: TemporalPoolingHeadReduction | str,
) -> int:
    """Return the deterministic Phase 8 output width ``P``."""

    if (
        isinstance(
            num_heads,
            bool,
        )
        or not isinstance(
            num_heads,
            int,
        )
    ):
        raise TypeError(
            "num_heads must be an integer."
        )

    if (
        isinstance(
            hidden_dim,
            bool,
        )
        or not isinstance(
            hidden_dim,
            int,
        )
    ):
        raise TypeError(
            "hidden_dim must be an integer."
        )

    if num_heads <= 0:
        raise ValueError(
            "num_heads must be strictly positive."
        )

    if hidden_dim <= 0:
        raise ValueError(
            "hidden_dim must be strictly positive."
        )

    reduction = _normalize_head_reduction(
        head_reduction
    )

    if reduction == TemporalPoolingHeadReduction.SINGLE_HEAD:
        if num_heads != 1:
            raise ValueError(
                "head_reduction='single_head' requires exactly one head."
            )
        return hidden_dim

    if num_heads <= 1:
        raise ValueError(
            f"head_reduction={reduction.value!r} requires more than one "
            "head."
        )

    if reduction == TemporalPoolingHeadReduction.MEAN:
        return hidden_dim

    return (
        num_heads
        * hidden_dim
    )


def validate_reduced_temporal_heads(
    pooled_memory: torch.Tensor,
    *,
    per_head_states: torch.Tensor,
    head_reduction: TemporalPoolingHeadReduction | str,
    zero_history_mask: torch.Tensor | None = None,
) -> None:
    """
    Validate output shape, dtype, device, finiteness, and zero-history rows.
    """

    if not isinstance(
        pooled_memory,
        torch.Tensor,
    ):
        raise TypeError(
            "pooled_memory must be a tensor."
        )

    node_count, num_heads, hidden_dim = _validate_per_head_states(
        per_head_states
    )
    reduction = _normalize_head_reduction(
        head_reduction
    )
    _validate_zero_history_mask(
        zero_history_mask,
        node_count=node_count,
        device=per_head_states.device,
    )

    expected_dim = expected_reduced_temporal_dim(
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        head_reduction=reduction,
    )
    expected_shape = (
        node_count,
        expected_dim,
    )

    if pooled_memory.ndim != 2:
        raise ValueError(
            "pooled_memory must have shape [N, P]; observed "
            f"{tuple(pooled_memory.shape)}."
        )

    if tuple(
        pooled_memory.shape
    ) != expected_shape:
        raise ValueError(
            "pooled_memory shape does not match the declared head "
            f"reduction; expected {expected_shape}, observed "
            f"{tuple(pooled_memory.shape)}."
        )

    if pooled_memory.dtype != per_head_states.dtype:
        raise ValueError(
            "pooled_memory and per_head_states must use one dtype."
        )

    if pooled_memory.device != per_head_states.device:
        raise ValueError(
            "pooled_memory and per_head_states must share one device."
        )

    if not bool(
        torch.isfinite(
            pooled_memory
        ).all().item()
    ):
        raise ValueError(
            "pooled_memory must contain only finite values."
        )

    if zero_history_mask is not None:
        zero_rows = pooled_memory[
            zero_history_mask
        ]

        if zero_rows.numel() > 0 and not torch.equal(
            zero_rows,
            torch.zeros_like(
                zero_rows
            ),
        ):
            raise ValueError(
                "Rows marked as zero history must be exactly zero after "
                "head reduction."
            )


# =============================================================================
# Deterministic reduction
# =============================================================================


def reduce_temporal_heads(
    per_head_states: torch.Tensor,
    head_reduction: TemporalPoolingHeadReduction | str,
    *,
    zero_history_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Reduce ``per_head_states [N, A, H]`` to ``pooled_memory [N, P]``.

    The operation remains attached to autograd and contains no learned
    parameters.
    """

    node_count, num_heads, hidden_dim = _validate_per_head_states(
        per_head_states
    )
    reduction = _normalize_head_reduction(
        head_reduction
    )
    _validate_zero_history_mask(
        zero_history_mask,
        node_count=node_count,
        device=per_head_states.device,
    )

    expected_reduced_temporal_dim(
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        head_reduction=reduction,
    )

    if reduction == TemporalPoolingHeadReduction.SINGLE_HEAD:
        pooled_memory = per_head_states[
            :,
            0,
            :,
        ]

    elif reduction == TemporalPoolingHeadReduction.MEAN:
        pooled_memory = per_head_states.mean(
            dim=1
        )

    else:
        pooled_memory = per_head_states.reshape(
            node_count,
            num_heads
            * hidden_dim,
        )

    if zero_history_mask is not None and bool(
        zero_history_mask.any().item()
    ):
        pooled_memory = pooled_memory.masked_fill(
            zero_history_mask.unsqueeze(
                -1
            ),
            0.0,
        )

    validate_reduced_temporal_heads(
        pooled_memory,
        per_head_states=per_head_states,
        head_reduction=reduction,
        zero_history_mask=zero_history_mask,
    )

    return pooled_memory


# =============================================================================
# Parameter-free module wrapper
# =============================================================================


class TemporalHeadReduction(
    nn.Module
):
    """
    Configured deterministic Phase 8 head reduction.

    ``config.sequence_dim``, ``config.num_heads``, and ``config.output_dim``
    are revalidated at every call.
    """

    def __init__(
        self,
        config: TemporalAttentionConfig,
    ) -> None:
        super().__init__()

        if not isinstance(
            config,
            TemporalAttentionConfig,
        ):
            raise TypeError(
                "config must be a TemporalAttentionConfig."
            )

        expected_dim = expected_reduced_temporal_dim(
            num_heads=config.num_heads,
            hidden_dim=config.sequence_dim,
            head_reduction=config.head_reduction,
        )

        if expected_dim != config.output_dim:
            raise ValueError(
                "TemporalAttentionConfig.output_dim does not match its "
                "head-reduction contract."
            )

        self.config = config
        self.sequence_dim = config.sequence_dim
        self.num_heads = config.num_heads
        self.head_reduction = config.head_reduction
        self.output_dim = config.output_dim

    def forward(
        self,
        per_head_states: torch.Tensor,
        *,
        zero_history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        node_count, num_heads, hidden_dim = _validate_per_head_states(
            per_head_states
        )

        if num_heads != self.num_heads:
            raise ValueError(
                "per_head_states head count does not match the configured "
                f"temporal attention; expected {self.num_heads}, observed "
                f"{num_heads}."
            )

        if hidden_dim != self.sequence_dim:
            raise ValueError(
                "per_head_states hidden dimension does not match the "
                f"configured sequence width; expected {self.sequence_dim}, "
                f"observed {hidden_dim}."
            )

        _validate_zero_history_mask(
            zero_history_mask,
            node_count=node_count,
            device=per_head_states.device,
        )

        pooled_memory = reduce_temporal_heads(
            per_head_states,
            self.head_reduction,
            zero_history_mask=zero_history_mask,
        )

        if int(
            pooled_memory.shape[
                1
            ]
        ) != self.output_dim:
            raise RuntimeError(
                "Reduced temporal output width does not match the configured "
                f"output_dim={self.output_dim}."
            )

        return pooled_memory

    def extra_repr(
        self,
    ) -> str:
        return (
            f"sequence_dim={self.sequence_dim}, "
            f"num_heads={self.num_heads}, "
            f"head_reduction={self.head_reduction.value!r}, "
            f"output_dim={self.output_dim}, "
            "parameter_free=True"
        )


# =============================================================================
# Builder and predicates
# =============================================================================


def build_temporal_head_reduction(
    config: TemporalAttentionConfig,
) -> TemporalHeadReduction:
    """Construct the deterministic head reducer declared by ``config``."""

    return TemporalHeadReduction(
        config
    )


def is_temporal_head_reduction(
    module: object,
) -> bool:
    """Return whether ``module`` is a Phase 8 deterministic head reducer."""

    return isinstance(
        module,
        TemporalHeadReduction,
    )


# =============================================================================
# Compact aliases
# =============================================================================


TemporalAttentionHeadReduction = TemporalHeadReduction
DeterministicTemporalHeadReduction = TemporalHeadReduction

reduce_attention_heads = reduce_temporal_heads
reduce_per_head_temporal_states = reduce_temporal_heads
build_head_reduction = build_temporal_head_reduction
validate_head_reduction_output = validate_reduced_temporal_heads


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Identity and frozen semantics.
    "TEMPORAL_HEAD_REDUCTION_IMPLEMENTATION_VERSION",
    "TEMPORAL_HEAD_REDUCTION_INPUT_AXIS_ORDER",
    "TEMPORAL_HEAD_REDUCTION_OUTPUT_AXIS_ORDER",
    "TEMPORAL_HEAD_REDUCTION_SINGLE_HEAD_POLICY",
    "TEMPORAL_HEAD_REDUCTION_MEAN_POLICY",
    "TEMPORAL_HEAD_REDUCTION_CONCAT_POLICY",
    "TEMPORAL_HEAD_REDUCTION_CONCAT_ORDER",
    "TEMPORAL_HEAD_REDUCTION_PARAMETER_POLICY",
    "TEMPORAL_HEAD_REDUCTION_ZERO_HISTORY_POLICY",
    "TEMPORAL_HEAD_REDUCTION_NODE_MIXING_POLICY",
    "TEMPORAL_HEAD_REDUCTION_SCIENTIFIC_INTERPRETATION",
    "TEMPORAL_HEAD_REDUCTION_SUPPORTED_DTYPES",
    "SUPPORTED_TEMPORAL_HEAD_REDUCTIONS",

    # Validation and dimension inference.
    "expected_reduced_temporal_dim",
    "validate_reduced_temporal_heads",

    # Reduction.
    "reduce_temporal_heads",
    "TemporalHeadReduction",
    "build_temporal_head_reduction",
    "is_temporal_head_reduction",

    # Compact aliases.
    "TemporalAttentionHeadReduction",
    "DeterministicTemporalHeadReduction",
    "reduce_attention_heads",
    "reduce_per_head_temporal_states",
    "build_head_reduction",
    "validate_head_reduction_output",
)
