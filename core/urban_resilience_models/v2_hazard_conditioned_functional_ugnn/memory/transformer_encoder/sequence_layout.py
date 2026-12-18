"""
Canonical temporal-layout utilities for Phase 7 Transformer encoders.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    sequence_layout.py

This module owns only the storage-layout boundary of the temporal Transformer:

- derive source-aligned history lengths;
- partition nonempty and zero-history nodes;
- canonicalize left-, right-, or unpadded histories into right-padded valid
  prefixes containing only nonempty nodes;
- define logical sequence positions independently of source storage slots;
- restore encoded sequences to the exact source node/time layout;
- restore attention tensors on both query and key temporal axes.

It deliberately does not own:

- input projection;
- positional values or relative-position parameters;
- causal or bidirectional attention masks;
- attention execution;
- feed-forward blocks;
- provenance construction;
- generic temporal pooling.

Canonicalization boundary
-------------------------
A left-padded history such as::

    [PAD, PAD, x0, x1, x2]

and its right-padded equivalent::

    [x0, x1, x2, PAD, PAD]

both become::

    [x0, x1, x2, PAD, PAD]

before any position-dependent operation. Canonical valid positions therefore
always have logical indices ``0, 1, ..., length - 1`` regardless of source
padding direction.

Restoration boundary
--------------------
Sequence restoration is differentiable and uses tensor ``index_copy`` rather
than Python scalar extraction of model values. Attention restoration applies
the same mapping to both query and key axes. Source padding and zero-history
rows are created as exact zeros.

Mutation and security boundary
------------------------------
``HistoricalSequenceInputs`` is frozen, but its tensors remain mutable. This
module therefore revalidates the source tensor, mask, declared padding layout,
canonical zero padding, and zero-history policy before canonicalization. It
does not silently accept hidden values in padded source or canonical slots.
"""

from __future__ import annotations

from typing import Final

import torch

from ..schemas.history_inputs import (
    HistoricalSequenceInputs,
    HistoryZeroLengthPolicy,
)
from ..schemas.temporal_coordinates import (
    TemporalPaddingDirection,
)
from .schemas import (
    TRANSFORMER_CANONICAL_PADDING_DIRECTION,
    _CanonicalTransformerBatch,
)


# =============================================================================
# Module identity and frozen policies
# =============================================================================


TRANSFORMER_SEQUENCE_LAYOUT_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_SEQUENCE_LAYOUT_POLICY: Final[str] = (
    "nonempty_nodes_chronological_valid_timesteps_right_padded"
)

TRANSFORMER_LOGICAL_POSITION_POLICY: Final[str] = (
    "canonical_valid_prefix_zero_based_sequence_index"
)

TRANSFORMER_SEQUENCE_RESTORATION_POLICY: Final[str] = (
    "differentiable_source_node_and_temporal_index_copy"
)

TRANSFORMER_ATTENTION_RESTORATION_POLICY: Final[str] = (
    "source_aligned_node_head_query_key_with_exact_zero_padding"
)

TRANSFORMER_SEQUENCE_LAYOUT_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "storage_layout_normalization_not_calendar_time_or_causal_semantics"
)


# =============================================================================
# Generic validation helpers
# =============================================================================


def _require_nonempty_string(
    name: str,
    value: str,
) -> None:
    if not isinstance(
        value,
        str,
    ):
        raise TypeError(
            f"{name} must be a string."
        )

    if not value.strip():
        raise ValueError(
            f"{name} must be a non-empty string."
        )


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            int,
        )
    ):
        raise TypeError(
            f"{name} must be an integer."
        )

    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
        )


def _require_index_vector(
    name: str,
    value: torch.Tensor,
) -> None:
    if not isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{name} must be a tensor."
        )

    if value.ndim != 1:
        raise ValueError(
            f"{name} must have shape [N]; observed {tuple(value.shape)}."
        )

    if value.dtype != torch.long:
        raise ValueError(
            f"{name} must use torch.int64."
        )

    if value.layout != torch.strided:
        raise ValueError(
            f"{name} must use strided tensor layout."
        )

    if value.is_meta:
        raise ValueError(
            f"{name} cannot reside on the meta device."
        )

    if value.requires_grad:
        raise ValueError(
            f"{name} must not require gradients."
        )


def _require_bool_matrix(
    name: str,
    value: torch.Tensor,
) -> None:
    if not isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{name} must be a tensor."
        )

    if value.ndim != 2:
        raise ValueError(
            f"{name} must have shape [N, T]; observed {tuple(value.shape)}."
        )

    if value.dtype != torch.bool:
        raise ValueError(
            f"{name} must use torch.bool."
        )

    if value.layout != torch.strided:
        raise ValueError(
            f"{name} must use strided tensor layout."
        )

    if value.is_meta:
        raise ValueError(
            f"{name} cannot reside on the meta device."
        )

    if value.requires_grad:
        raise ValueError(
            f"{name} must not require gradients."
        )

    if (
        int(
            value.shape[0]
        )
        <= 0
        or int(
            value.shape[1]
        )
        <= 0
    ):
        raise ValueError(
            f"{name} dimensions N and T must be strictly positive."
        )


def _require_floating_tensor(
    name: str,
    value: torch.Tensor,
    *,
    rank: int,
) -> None:
    if not isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{name} must be a tensor."
        )

    if value.ndim != rank:
        raise ValueError(
            f"{name} must have rank {rank}; observed shape "
            f"{tuple(value.shape)}."
        )

    if not value.dtype.is_floating_point:
        raise ValueError(
            f"{name} must use a floating-point dtype."
        )

    if value.layout != torch.strided:
        raise ValueError(
            f"{name} must use strided tensor layout."
        )

    if value.is_meta:
        raise ValueError(
            f"{name} cannot reside on the meta device."
        )

    if not bool(
        torch.isfinite(
            value
        ).all().item()
    ):
        raise ValueError(
            f"{name} must contain only finite values."
        )


def _require_exact_zero(
    name: str,
    value: torch.Tensor,
) -> None:
    if value.numel() == 0:
        return

    if bool(
        torch.any(
            value != 0
        ).item()
    ):
        raise ValueError(
            f"{name} must be exactly zero."
        )


def _normalize_padding_direction(
    value: TemporalPaddingDirection | str,
) -> TemporalPaddingDirection:
    if isinstance(
        value,
        TemporalPaddingDirection,
    ):
        return value

    try:
        return TemporalPaddingDirection(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TemporalPaddingDirection
        )
        raise ValueError(
            f"Unknown temporal padding direction {value!r}. Expected one "
            f"of {allowed}."
        ) from error


def _normalize_zero_history_policy(
    value: HistoryZeroLengthPolicy | str,
) -> HistoryZeroLengthPolicy:
    if isinstance(
        value,
        HistoryZeroLengthPolicy,
    ):
        return value

    try:
        return HistoryZeroLengthPolicy(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in HistoryZeroLengthPolicy
        )
        raise ValueError(
            f"Unknown zero-history policy {value!r}. Expected one of "
            f"{allowed}."
        ) from error


def _require_canonical_batch(
    layout: _CanonicalTransformerBatch,
) -> None:
    if not isinstance(
        layout,
        _CanonicalTransformerBatch,
    ):
        raise TypeError(
            "layout must be a _CanonicalTransformerBatch."
        )


# =============================================================================
# Source mask and policy validation
# =============================================================================


def derive_transformer_history_lengths(
    timestep_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Return source-aligned valid history lengths as ``torch.int64`` ``[N]``.

    The result remains on the mask device. The input mask is not cloned or
    modified.
    """

    _require_bool_matrix(
        "timestep_mask",
        timestep_mask,
    )

    return timestep_mask.sum(
        dim=1,
        dtype=torch.long,
    )


def partition_transformer_history_nodes(
    history_lengths: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
]:
    """
    Partition the source node axis into increasing nonempty and zero indices.
    """

    _require_index_vector(
        "history_lengths",
        history_lengths,
    )

    if history_lengths.numel() <= 0:
        raise ValueError(
            "history_lengths must describe at least one source node."
        )

    if bool(
        torch.any(
            history_lengths < 0
        ).item()
    ):
        raise ValueError(
            "history_lengths must be nonnegative."
        )

    nonempty_node_indices = torch.nonzero(
        history_lengths > 0,
        as_tuple=False,
    ).flatten()

    zero_history_node_indices = torch.nonzero(
        history_lengths == 0,
        as_tuple=False,
    ).flatten()

    return (
        nonempty_node_indices,
        zero_history_node_indices,
    )


def _validate_declared_padding_layout(
    timestep_mask: torch.Tensor,
    history_lengths: torch.Tensor,
    padding_direction: TemporalPaddingDirection,
) -> None:
    node_count = int(
        timestep_mask.shape[0]
    )
    sequence_length = int(
        timestep_mask.shape[1]
    )

    if history_lengths.shape != (
        node_count,
    ):
        raise ValueError(
            "history_lengths must align with timestep_mask dimension N."
        )

    logical_slots = torch.arange(
        sequence_length,
        dtype=torch.long,
        device=timestep_mask.device,
    ).unsqueeze(
        0
    )

    if padding_direction == TemporalPaddingDirection.RIGHT:
        expected = (
            logical_slots
            < history_lengths.unsqueeze(
                1
            )
        )

    elif padding_direction == TemporalPaddingDirection.LEFT:
        expected = (
            logical_slots
            >= (
                sequence_length
                - history_lengths
            ).unsqueeze(
                1
            )
        )

    else:
        if bool(
            torch.any(
                history_lengths != sequence_length
            ).item()
        ):
            raise ValueError(
                "padding_direction='none' requires every source node to "
                "contain exactly T valid timesteps."
            )

        expected = torch.ones_like(
            timestep_mask
        )

    if not torch.equal(
        timestep_mask,
        expected,
    ):
        raise ValueError(
            "timestep_mask does not match the declared temporal padding "
            f"direction {padding_direction.value!r}. Valid timesteps must "
            "form one contiguous chronological segment."
        )


def _validate_source_history_for_layout(
    source_history: HistoricalSequenceInputs,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    TemporalPaddingDirection,
]:
    if not isinstance(
        source_history,
        HistoricalSequenceInputs,
    ):
        raise TypeError(
            "source_history must be a HistoricalSequenceInputs object."
        )

    _require_floating_tensor(
        "source_history.history",
        source_history.history,
        rank=3,
    )
    _require_bool_matrix(
        "source_history.timestep_mask",
        source_history.timestep_mask,
    )

    node_count = int(
        source_history.history.shape[0]
    )
    sequence_length = int(
        source_history.history.shape[1]
    )
    feature_dim = int(
        source_history.history.shape[2]
    )

    if node_count <= 0:
        raise ValueError(
            "source_history must describe at least one source node."
        )

    if sequence_length <= 0 or feature_dim <= 0:
        raise ValueError(
            "source history dimensions T and D must be strictly positive."
        )

    if tuple(
        source_history.timestep_mask.shape
    ) != (
        node_count,
        sequence_length,
    ):
        raise ValueError(
            "source_history.timestep_mask must align with history [N, T]."
        )

    if source_history.timestep_mask.device != source_history.history.device:
        raise ValueError(
            "source history values and timestep_mask must share one device."
        )

    history_lengths = derive_transformer_history_lengths(
        source_history.timestep_mask
    )

    padding_direction = _normalize_padding_direction(
        source_history.padding_direction
    )

    _validate_declared_padding_layout(
        source_history.timestep_mask,
        history_lengths,
        padding_direction,
    )

    padded_values = source_history.history.masked_select(
        (~source_history.timestep_mask)
        .unsqueeze(
            -1
        )
        .expand_as(
            source_history.history
        )
    )
    _require_exact_zero(
        "source history values at padded timesteps",
        padded_values,
    )

    zero_history_policy = _normalize_zero_history_policy(
        source_history.zero_length_policy
    )

    has_zero_history = bool(
        torch.any(
            history_lengths == 0
        ).item()
    )

    if (
        has_zero_history
        and zero_history_policy
        != HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
    ):
        raise ValueError(
            "Zero-history source nodes require "
            "zero_length_policy='allow_zero_history'."
        )

    if (
        has_zero_history
        and padding_direction == TemporalPaddingDirection.NONE
    ):
        raise ValueError(
            "Zero-history source nodes are incompatible with "
            "padding_direction='none'."
        )

    (
        nonempty_node_indices,
        zero_history_node_indices,
    ) = partition_transformer_history_nodes(
        history_lengths
    )

    return (
        history_lengths,
        nonempty_node_indices,
        zero_history_node_indices,
        padding_direction,
    )


# =============================================================================
# Canonical logical positions
# =============================================================================


def canonical_transformer_logical_positions(
    layout: _CanonicalTransformerBatch,
) -> torch.Tensor:
    """
    Return zero-based logical storage positions ``[T]`` for a canonical batch.

    The valid logical positions for row ``m`` are the prefix selected by
    ``layout.timestep_mask[m]``. No source padding offset is encoded here.
    """

    _require_canonical_batch(
        layout
    )

    return torch.arange(
        layout.sequence_length,
        dtype=torch.long,
        device=layout.device,
    )


# =============================================================================
# Canonicalization
# =============================================================================


def canonicalize_transformer_history(
    source_history: HistoricalSequenceInputs,
) -> _CanonicalTransformerBatch:
    """
    Convert source storage to a nonempty, right-padded canonical batch.

    Source temporal length ``T`` is preserved. Valid timesteps are gathered in
    chronological source order, placed at the canonical prefix, and mapped back
    through ``canonical_to_source_positions``. Zero-history nodes are omitted
    from the canonical value tensor rather than represented by fake rows.
    """

    (
        source_lengths,
        nonempty_node_indices,
        _zero_history_node_indices,
        padding_direction,
    ) = _validate_source_history_for_layout(
        source_history
    )

    sequence_length = source_history.sequence_length
    feature_dim = source_history.feature_dim
    nonempty_count = int(
        nonempty_node_indices.numel()
    )

    nonempty_lengths = source_lengths.index_select(
        0,
        nonempty_node_indices,
    )

    canonical_mask = (
        torch.arange(
            sequence_length,
            dtype=torch.long,
            device=source_history.device,
        ).unsqueeze(
            0
        )
        < nonempty_lengths.unsqueeze(
            1
        )
    )

    if nonempty_count == 0:
        canonical_values = source_history.history.new_zeros(
            (
                0,
                sequence_length,
                feature_dim,
            )
        )
        canonical_to_source_positions = torch.zeros(
            (
                0,
                sequence_length,
            ),
            dtype=torch.long,
            device=source_history.device,
        )

    else:
        selected_values = source_history.history.index_select(
            0,
            nonempty_node_indices,
        )
        selected_mask = source_history.timestep_mask.index_select(
            0,
            nonempty_node_indices,
        )

        source_slots = torch.arange(
            sequence_length,
            dtype=torch.long,
            device=source_history.device,
        ).unsqueeze(
            0
        ).expand(
            nonempty_count,
            sequence_length,
        )

        sentinel = torch.full_like(
            source_slots,
            sequence_length,
        )

        ordered_source_positions = torch.sort(
            torch.where(
                selected_mask,
                source_slots,
                sentinel,
            ),
            dim=1,
        ).values

        canonical_to_source_positions = torch.where(
            canonical_mask,
            ordered_source_positions,
            torch.zeros_like(
                ordered_source_positions
            ),
        )

        gather_index = (
            canonical_to_source_positions
            .unsqueeze(
                -1
            )
            .expand(
                nonempty_count,
                sequence_length,
                feature_dim,
            )
        )

        canonical_values = selected_values.gather(
            1,
            gather_index,
        )

        canonical_values = canonical_values.masked_fill(
            (~canonical_mask)
            .unsqueeze(
                -1
            ),
            0,
        ).contiguous()

    return _CanonicalTransformerBatch(
        values=canonical_values,
        timestep_mask=canonical_mask,
        lengths=nonempty_lengths,
        nonempty_node_indices=nonempty_node_indices,
        canonical_to_source_positions=(
            canonical_to_source_positions
        ),
        source_node_count=source_history.node_count,
        original_padding_direction=padding_direction,
        value_stage="canonical_raw_history",
    )


# =============================================================================
# Source-layout restoration
# =============================================================================


def _validate_canonical_sequence_for_restoration(
    canonical_sequence: torch.Tensor,
    layout: _CanonicalTransformerBatch,
) -> None:
    _require_floating_tensor(
        "canonical_sequence",
        canonical_sequence,
        rank=3,
    )
    _require_canonical_batch(
        layout
    )

    if tuple(
        canonical_sequence.shape[:2]
    ) != (
        layout.nonempty_node_count,
        layout.sequence_length,
    ):
        raise ValueError(
            "canonical_sequence dimensions [M, T] must match layout."
        )

    if int(
        canonical_sequence.shape[2]
    ) <= 0:
        raise ValueError(
            "canonical_sequence hidden dimension must be positive."
        )

    if canonical_sequence.device != layout.device:
        raise ValueError(
            "canonical_sequence and layout must share one device."
        )

    padded_values = canonical_sequence.masked_select(
        (~layout.timestep_mask)
        .unsqueeze(
            -1
        )
        .expand_as(
            canonical_sequence
        )
    )
    _require_exact_zero(
        "canonical_sequence values at padded timesteps",
        padded_values,
    )


def restore_transformer_sequence(
    canonical_sequence: torch.Tensor,
    layout: _CanonicalTransformerBatch,
) -> torch.Tensor:
    """
    Restore ``[M, T, H]`` canonical values to source-aligned ``[N, T, H]``.

    The operation preserves autograd from each restored valid source position
    back to its canonical value. Source padding and zero-history rows remain
    exact zero by construction.
    """

    _validate_canonical_sequence_for_restoration(
        canonical_sequence,
        layout,
    )

    hidden_dim = int(
        canonical_sequence.shape[2]
    )
    sequence_length = layout.sequence_length

    restored_flat = canonical_sequence.new_zeros(
        (
            layout.source_node_count
            * sequence_length,
            hidden_dim,
        )
    )

    if layout.nonempty_node_count == 0:
        return restored_flat.reshape(
            layout.source_node_count,
            sequence_length,
            hidden_dim,
        )

    valid_mask = layout.timestep_mask

    source_nodes = (
        layout.nonempty_node_indices
        .unsqueeze(
            1
        )
        .expand(
            layout.nonempty_node_count,
            sequence_length,
        )
    )

    target_flat_indices = (
        source_nodes
        * sequence_length
        + layout.canonical_to_source_positions
    ).masked_select(
        valid_mask
    )

    valid_values = canonical_sequence.masked_select(
        valid_mask
        .unsqueeze(
            -1
        )
        .expand_as(
            canonical_sequence
        )
    ).reshape(
        -1,
        hidden_dim,
    )

    restored_flat = restored_flat.index_copy(
        0,
        target_flat_indices,
        valid_values,
    )

    return restored_flat.reshape(
        layout.source_node_count,
        sequence_length,
        hidden_dim,
    )


def _validate_canonical_attention_for_restoration(
    canonical_probabilities: torch.Tensor,
    layout: _CanonicalTransformerBatch,
) -> None:
    _require_floating_tensor(
        "canonical_probabilities",
        canonical_probabilities,
        rank=4,
    )
    _require_canonical_batch(
        layout
    )

    if int(
        canonical_probabilities.shape[0]
    ) != layout.nonempty_node_count:
        raise ValueError(
            "canonical_probabilities dimension M must match layout."
        )

    if int(
        canonical_probabilities.shape[1]
    ) <= 0:
        raise ValueError(
            "canonical_probabilities must contain at least one head."
        )

    if tuple(
        canonical_probabilities.shape[2:]
    ) != (
        layout.sequence_length,
        layout.sequence_length,
    ):
        raise ValueError(
            "canonical_probabilities query and key dimensions must both "
            "match layout sequence length T."
        )

    if canonical_probabilities.device != layout.device:
        raise ValueError(
            "canonical_probabilities and layout must share one device."
        )

    valid_pairs = (
        layout.timestep_mask
        .unsqueeze(
            2
        )
        & layout.timestep_mask
        .unsqueeze(
            1
        )
    )

    invalid_values = canonical_probabilities.masked_select(
        (~valid_pairs)
        .unsqueeze(
            1
        )
        .expand_as(
            canonical_probabilities
        )
    )
    _require_exact_zero(
        "canonical attention at padded query or key positions",
        invalid_values,
    )


def restore_transformer_attention(
    canonical_probabilities: torch.Tensor,
    layout: _CanonicalTransformerBatch,
) -> torch.Tensor:
    """
    Restore canonical attention ``[M, heads, T, T]`` to source layout.

    Both temporal axes are mapped through
    ``layout.canonical_to_source_positions``. Head order is preserved. Source
    padding and zero-history node matrices are exact zero.
    """

    _validate_canonical_attention_for_restoration(
        canonical_probabilities,
        layout,
    )

    head_count = int(
        canonical_probabilities.shape[1]
    )
    sequence_length = layout.sequence_length

    restored_flat = canonical_probabilities.new_zeros(
        (
            layout.source_node_count
            * sequence_length
            * sequence_length,
            head_count,
        )
    )

    if layout.nonempty_node_count == 0:
        return (
            restored_flat
            .reshape(
                layout.source_node_count,
                sequence_length,
                sequence_length,
                head_count,
            )
            .permute(
                0,
                3,
                1,
                2,
            )
            .contiguous()
        )

    valid_pairs = (
        layout.timestep_mask
        .unsqueeze(
            2
        )
        & layout.timestep_mask
        .unsqueeze(
            1
        )
    )

    source_nodes = (
        layout.nonempty_node_indices
        .view(
            -1,
            1,
            1,
        )
        .expand(
            layout.nonempty_node_count,
            sequence_length,
            sequence_length,
        )
    )

    source_queries = (
        layout.canonical_to_source_positions
        .unsqueeze(
            2
        )
        .expand(
            layout.nonempty_node_count,
            sequence_length,
            sequence_length,
        )
    )

    source_keys = (
        layout.canonical_to_source_positions
        .unsqueeze(
            1
        )
        .expand(
            layout.nonempty_node_count,
            sequence_length,
            sequence_length,
        )
    )

    target_flat_indices = (
        (
            source_nodes
            * sequence_length
            + source_queries
        )
        * sequence_length
        + source_keys
    ).masked_select(
        valid_pairs
    )

    values_by_pair = canonical_probabilities.permute(
        0,
        2,
        3,
        1,
    )

    valid_values = values_by_pair.masked_select(
        valid_pairs
        .unsqueeze(
            -1
        )
        .expand_as(
            values_by_pair
        )
    ).reshape(
        -1,
        head_count,
    )

    restored_flat = restored_flat.index_copy(
        0,
        target_flat_indices,
        valid_values,
    )

    return (
        restored_flat
        .reshape(
            layout.source_node_count,
            sequence_length,
            sequence_length,
            head_count,
        )
        .permute(
            0,
            3,
            1,
            2,
        )
        .contiguous()
    )


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "TRANSFORMER_SEQUENCE_LAYOUT_IMPLEMENTATION_VERSION",
    "TRANSFORMER_SEQUENCE_LAYOUT_POLICY",
    "TRANSFORMER_LOGICAL_POSITION_POLICY",
    "TRANSFORMER_SEQUENCE_RESTORATION_POLICY",
    "TRANSFORMER_ATTENTION_RESTORATION_POLICY",
    "TRANSFORMER_SEQUENCE_LAYOUT_SCIENTIFIC_INTERPRETATION",

    # Layout derivation and canonicalization.
    "derive_transformer_history_lengths",
    "partition_transformer_history_nodes",
    "canonical_transformer_logical_positions",
    "canonicalize_transformer_history",

    # Source restoration.
    "restore_transformer_sequence",
    "restore_transformer_attention",
)


# Freeze the intended internal canonical direction at import time rather than
# allowing the module to drift from the schema contract.
_require_nonempty_string(
    "TRANSFORMER_SEQUENCE_LAYOUT_IMPLEMENTATION_VERSION",
    TRANSFORMER_SEQUENCE_LAYOUT_IMPLEMENTATION_VERSION,
)

if (
    TRANSFORMER_CANONICAL_PADDING_DIRECTION
    != TemporalPaddingDirection.RIGHT
):
    raise RuntimeError(
        "Phase 7 sequence layout requires canonical right padding."
    )
