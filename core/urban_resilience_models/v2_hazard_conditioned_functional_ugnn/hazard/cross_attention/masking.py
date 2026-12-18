"""
Explicit query alignment and temporal masking utilities for Phase 10.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    masking.py

This module owns the alignment and validity boundary between the existing
hazard-query and urban-memory contracts and the numerical cross-attention
kernel.

Query alignment
---------------
A ``HazardQueryEncoding`` may preserve either:

``HazardEmbeddingLookup``
    One query row per packed graph. The query is explicitly gathered with the
    urban-memory ``node_batch_index`` to produce ``node_hazard_query [N, Q]``.

``NodeAlignedHazardEmbeddingLookup``
    One query row per node. The preserved hazard ``node_batch_index`` must
    equal the urban-memory membership vector exactly, and the original query
    tensor is retained without copying.

Ordinary PyTorch broadcasting is never used. The authoritative shared
``hazard_query_alignment_fingerprint`` validator is reused after alignment so
this implementation cannot drift from the public memory-schema contract.

Temporal masking
----------------
The authoritative validity mask is the exact
``UrbanMemory.sequence_encoding.timestep_mask [N, T]`` where:

    True  = valid encoded historical timestep
    False = padding or an otherwise invalid timestep

Biased key/value projections can turn exact-zero padded sequence values into
nonzero projected states. This module therefore writes projected keys and
values at invalid positions back to exact zero after projection and before
score computation or value aggregation.

It also provides the reusable post-output helper required to restore exact-zero
retrieved context for zero-history rows after a biased output projection.

Boundary
--------
This module does not:

- construct or execute trainable projections;
- compute query-key scores;
- normalize temporal weights;
- aggregate projected values;
- apply the output projection;
- construct public retrieval outputs or provenance;
- fuse the retrieved context with the hazard query.

Interpretation
--------------
Masks and alignment checks are software validity constraints. They do not
establish causal historical relevance, data sufficiency, or semantic identity
between independently produced model artifacts.
"""

from __future__ import annotations

from typing import Final, TypeAlias

import torch

from ..hazard_embeddings import (
    HazardEmbeddingLookup,
    NodeAlignedHazardEmbeddingLookup,
)
from ..hazard_query_encoder import (
    HazardQueryEncoding,
)
from ...memory.schemas.hazard_queried_memory import (
    HazardQueryAlignmentScope,
    hazard_query_alignment_fingerprint,
)
from ...memory.schemas.urban_memory import (
    UrbanMemory,
)
from .projections import (
    ProjectedTemporalKeys,
    ProjectedTemporalValues,
)


# =============================================================================
# Module identity and frozen masking semantics
# =============================================================================


HAZARD_CROSS_ATTENTION_MASKING_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_QUERY_ALIGNMENT_POLICY: Final[str] = (
    "explicit_graph_gather_or_exact_node_membership_no_implicit_broadcasting"
)

HAZARD_CROSS_ATTENTION_NODE_QUERY_IDENTITY_POLICY: Final[str] = (
    "node_scoped_query_preserves_exact_tensor_graph_scoped_query_is_index_gathered"
)

HAZARD_CROSS_ATTENTION_TEMPORAL_MASK_AXIS_ORDER: Final[str] = "node_time"

HAZARD_CROSS_ATTENTION_TEMPORAL_MASK_POLARITY: Final[str] = (
    "true_is_valid_false_is_padding"
)

HAZARD_CROSS_ATTENTION_HISTORY_LENGTH_POLICY: Final[str] = (
    "sum_boolean_validity_mask_per_node"
)

HAZARD_CROSS_ATTENTION_PROJECTED_MASK_AXIS_ORDER: Final[str] = (
    "node_head_time_feature"
)

HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY: Final[str] = (
    "exact_zero_projected_keys_and_values_at_invalid_timesteps"
)

HAZARD_CROSS_ATTENTION_ZERO_HISTORY_ROW_POLICY: Final[str] = (
    "exact_zero_after_output_projection"
)

HAZARD_CROSS_ATTENTION_MASKING_GRADIENT_POLICY: Final[str] = (
    "invalid_projected_positions_and_zero_history_output_rows_receive_zero_gradient"
)

HAZARD_CROSS_ATTENTION_MASKING_MUTATION_POLICY: Final[str] = (
    "functional_nonmutating_mask_application"
)

HAZARD_CROSS_ATTENTION_MASKING_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)

HAZARD_CROSS_ATTENTION_MASKING_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "alignment_and_padding_validity_not_causal_historical_importance"
)


# =============================================================================
# Public type aliases
# =============================================================================


AlignedHazardQuery: TypeAlias = torch.Tensor
TemporalValidityMask: TypeAlias = torch.Tensor
TemporalHistoryLengths: TypeAlias = torch.Tensor
TemporalNodeIndices: TypeAlias = torch.Tensor

TemporalHistoryPartition: TypeAlias = tuple[
    TemporalHistoryLengths,
    TemporalNodeIndices,
    TemporalNodeIndices,
]

MaskedProjectedTemporalStates: TypeAlias = tuple[
    ProjectedTemporalKeys,
    ProjectedTemporalValues,
]

HazardCrossAttentionMaskingInputs: TypeAlias = tuple[
    AlignedHazardQuery,
    TemporalValidityMask,
    TemporalHistoryLengths,
    TemporalNodeIndices,
    TemporalNodeIndices,
]


# =============================================================================
# Generic tensor validation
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

    if value.dtype not in HAZARD_CROSS_ATTENTION_MASKING_SUPPORTED_DTYPES:
        raise ValueError(
            f"{name} must use torch.float32 or torch.float64; observed "
            f"{value.dtype}."
        )

    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


def _require_long_vector(
    name: str,
    value: torch.Tensor,
    *,
    length: int | None = None,
) -> None:
    _require_tensor(name, value)

    if value.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional; observed {tuple(value.shape)}."
        )
    if value.dtype != torch.long:
        raise ValueError(f"{name} must use torch.int64.")
    if value.requires_grad:
        raise ValueError(f"{name} must not require gradients.")
    if length is not None and int(value.shape[0]) != length:
        raise ValueError(
            f"{name} must have length {length}; observed "
            f"{int(value.shape[0])}."
        )


def _require_shared_device_and_dtype(
    tensors: dict[str, torch.Tensor],
) -> tuple[torch.device, torch.dtype]:
    if not tensors:
        raise ValueError("At least one tensor is required.")

    iterator = iter(tensors.items())
    first_name, first_tensor = next(iterator)
    _require_supported_floating_tensor(first_name, first_tensor)

    device = first_tensor.device
    dtype = first_tensor.dtype

    for name, tensor in iterator:
        _require_supported_floating_tensor(name, tensor)
        if tensor.device != device:
            raise ValueError(
                f"{name} device {tensor.device} does not match "
                f"{first_name} device {device}."
            )
        if tensor.dtype != dtype:
            raise ValueError(
                f"{name} dtype {tensor.dtype} does not match "
                f"{first_name} dtype {dtype}."
            )

    return device, dtype


# =============================================================================
# Hazard-query scope and explicit node alignment
# =============================================================================


def resolve_hazard_query_alignment_scope(
    source_hazard_query: HazardQueryEncoding,
) -> HazardQueryAlignmentScope:
    """Return the original query scope preserved by its embedding result."""

    if not isinstance(source_hazard_query, HazardQueryEncoding):
        raise TypeError(
            "source_hazard_query must be a HazardQueryEncoding."
        )

    source_embedding = source_hazard_query.source_embedding

    if isinstance(source_embedding, NodeAlignedHazardEmbeddingLookup):
        return HazardQueryAlignmentScope.NODE

    if isinstance(source_embedding, HazardEmbeddingLookup):
        return HazardQueryAlignmentScope.GRAPH_BROADCAST

    raise TypeError(
        "HazardQueryEncoding.source_embedding must be a "
        "HazardEmbeddingLookup or NodeAlignedHazardEmbeddingLookup."
    )


def validate_aligned_node_hazard_query(
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    node_hazard_query: torch.Tensor,
    *,
    expected_query_dim: int | None = None,
) -> HazardQueryAlignmentScope:
    """
    Validate one explicit node-aligned query against the shared public schema.

    The shared ``hazard_query_alignment_fingerprint`` function is the
    authoritative equality and membership validator. Calling it here verifies:

    - graph-scoped query row count and explicit index-gathered values;
    - node-scoped row count and exact ``node_batch_index`` agreement;
    - node count, query width, device, dtype, and finite values.
    """

    if not isinstance(source_urban_memory, UrbanMemory):
        raise TypeError("source_urban_memory must be an UrbanMemory.")
    if not isinstance(source_hazard_query, HazardQueryEncoding):
        raise TypeError(
            "source_hazard_query must be a HazardQueryEncoding."
        )

    _require_supported_floating_tensor(
        "node_hazard_query",
        node_hazard_query,
    )

    if node_hazard_query.ndim != 2:
        raise ValueError(
            "node_hazard_query must have shape [N, Q]; observed "
            f"{tuple(node_hazard_query.shape)}."
        )
    if int(node_hazard_query.shape[0]) != source_urban_memory.node_count:
        raise ValueError(
            "node_hazard_query must contain one row per urban-memory node."
        )
    if int(node_hazard_query.shape[1]) != source_hazard_query.query_dim:
        raise ValueError(
            "node_hazard_query width must match "
            "source_hazard_query.query_dim."
        )

    if expected_query_dim is not None:
        _require_positive_int("expected_query_dim", expected_query_dim)
        if source_hazard_query.query_dim != expected_query_dim:
            raise ValueError(
                "source_hazard_query.query_dim does not match the expected "
                f"query width; expected {expected_query_dim}, observed "
                f"{source_hazard_query.query_dim}."
            )

    if node_hazard_query.device != source_urban_memory.device:
        raise ValueError(
            "node_hazard_query and source_urban_memory must share one device."
        )
    if node_hazard_query.dtype != source_urban_memory.dtype:
        raise ValueError(
            "node_hazard_query and source_urban_memory must use one dtype."
        )

    # This call deliberately performs the final value and membership check.
    hazard_query_alignment_fingerprint(
        source_urban_memory=source_urban_memory,
        source_hazard_query=source_hazard_query,
        node_hazard_query=node_hazard_query,
    )

    return resolve_hazard_query_alignment_scope(source_hazard_query)


def align_hazard_query_to_nodes(
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    *,
    expected_query_dim: int | None = None,
) -> AlignedHazardQuery:
    """
    Explicitly align one graph- or node-scoped hazard query to ``[N, Q]``.

    Node-scoped inputs return the exact original ``query`` tensor. Graph-scoped
    inputs use explicit advanced indexing with the urban-memory
    ``node_batch_index``. No implicit broadcast or hidden device transfer is
    performed.
    """

    if not isinstance(source_urban_memory, UrbanMemory):
        raise TypeError("source_urban_memory must be an UrbanMemory.")
    if not isinstance(source_hazard_query, HazardQueryEncoding):
        raise TypeError(
            "source_hazard_query must be a HazardQueryEncoding."
        )

    source_query = source_hazard_query.query
    _require_supported_floating_tensor(
        "source_hazard_query.query",
        source_query,
    )

    if source_query.ndim != 2:
        raise ValueError(
            "source_hazard_query.query must have shape [items, Q]."
        )
    if source_query.device != source_urban_memory.device:
        raise ValueError(
            "source_hazard_query and source_urban_memory must share one "
            "device."
        )
    if source_query.dtype != source_urban_memory.dtype:
        raise ValueError(
            "source_hazard_query and source_urban_memory must use one dtype."
        )

    if expected_query_dim is not None:
        _require_positive_int("expected_query_dim", expected_query_dim)
        if source_hazard_query.query_dim != expected_query_dim:
            raise ValueError(
                "source_hazard_query.query_dim does not match the expected "
                f"query width; expected {expected_query_dim}, observed "
                f"{source_hazard_query.query_dim}."
            )

    scope = resolve_hazard_query_alignment_scope(source_hazard_query)
    source_embedding = source_hazard_query.source_embedding

    if scope == HazardQueryAlignmentScope.NODE:
        assert isinstance(
            source_embedding,
            NodeAlignedHazardEmbeddingLookup,
        )

        if source_hazard_query.item_count != source_urban_memory.node_count:
            raise ValueError(
                "Node-scoped hazard-query rows must match the urban-memory "
                "node count."
            )

        _require_long_vector(
            "hazard node_batch_index",
            source_embedding.node_batch_index,
            length=source_urban_memory.node_count,
        )
        if source_embedding.node_batch_index.device != source_urban_memory.device:
            raise ValueError(
                "Hazard node membership and urban memory must share one device."
            )
        if not torch.equal(
            source_embedding.node_batch_index,
            source_urban_memory.node_batch_index,
        ):
            raise ValueError(
                "Node-aligned hazard graph membership differs from "
                "urban-memory node_batch_index."
            )

        node_hazard_query = source_query
    else:
        assert isinstance(source_embedding, HazardEmbeddingLookup)

        if source_hazard_query.item_count != source_urban_memory.graph_count:
            raise ValueError(
                "Graph-scoped hazard-query rows must match the packed "
                "urban-memory graph count."
            )

        node_batch_index = source_urban_memory.node_batch_index
        _require_long_vector(
            "source_urban_memory.node_batch_index",
            node_batch_index,
            length=source_urban_memory.node_count,
        )
        if node_batch_index.device != source_query.device:
            raise ValueError(
                "Urban-memory node membership and graph-scoped hazard query "
                "must share one device."
            )

        node_hazard_query = source_query[node_batch_index]

    validate_aligned_node_hazard_query(
        source_urban_memory,
        source_hazard_query,
        node_hazard_query,
        expected_query_dim=expected_query_dim,
    )

    return node_hazard_query


def hazard_query_node_alignment_fingerprint(
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    node_hazard_query: torch.Tensor | None = None,
    *,
    expected_query_dim: int | None = None,
) -> str:
    """Return the shared alignment fingerprint after explicit validation."""

    aligned = (
        align_hazard_query_to_nodes(
            source_urban_memory,
            source_hazard_query,
            expected_query_dim=expected_query_dim,
        )
        if node_hazard_query is None
        else node_hazard_query
    )

    validate_aligned_node_hazard_query(
        source_urban_memory,
        source_hazard_query,
        aligned,
        expected_query_dim=expected_query_dim,
    )

    return hazard_query_alignment_fingerprint(
        source_urban_memory=source_urban_memory,
        source_hazard_query=source_hazard_query,
        node_hazard_query=aligned,
    )


# =============================================================================
# Authoritative temporal validity mask and history partition
# =============================================================================


def validate_temporal_validity_mask(
    timestep_mask: torch.Tensor,
    *,
    node_count: int | None = None,
    sequence_length: int | None = None,
    expected_device: torch.device | None = None,
) -> None:
    """Validate a ``True=valid`` temporal mask with shape ``[N, T]``."""

    _require_tensor("timestep_mask", timestep_mask)

    if timestep_mask.ndim != 2:
        raise ValueError(
            "timestep_mask must have shape [N, T]; observed "
            f"{tuple(timestep_mask.shape)}."
        )
    if timestep_mask.dtype != torch.bool:
        raise ValueError("timestep_mask must use torch.bool.")
    if timestep_mask.requires_grad:
        raise ValueError("timestep_mask must not require gradients.")

    observed_nodes = int(timestep_mask.shape[0])
    observed_length = int(timestep_mask.shape[1])
    if observed_nodes <= 0 or observed_length <= 0:
        raise ValueError(
            "timestep_mask dimensions N and T must be strictly positive."
        )

    if node_count is not None:
        _require_positive_int("node_count", node_count)
        if observed_nodes != node_count:
            raise ValueError(
                "timestep_mask node dimension does not match the expected "
                f"node count; expected {node_count}, observed "
                f"{observed_nodes}."
            )

    if sequence_length is not None:
        _require_positive_int("sequence_length", sequence_length)
        if observed_length != sequence_length:
            raise ValueError(
                "timestep_mask temporal dimension does not match the expected "
                f"sequence length; expected {sequence_length}, observed "
                f"{observed_length}."
            )

    if expected_device is not None and timestep_mask.device != expected_device:
        raise ValueError(
            "timestep_mask device does not match the expected source device; "
            f"expected {expected_device}, observed {timestep_mask.device}."
        )


def extract_temporal_validity_mask(
    source_urban_memory: UrbanMemory,
) -> TemporalValidityMask:
    """Return the exact validity mask preserved by ``UrbanMemory``."""

    if not isinstance(source_urban_memory, UrbanMemory):
        raise TypeError("source_urban_memory must be an UrbanMemory.")

    timestep_mask = source_urban_memory.sequence_encoding.timestep_mask
    validate_temporal_validity_mask(
        timestep_mask,
        node_count=source_urban_memory.node_count,
        sequence_length=source_urban_memory.sequence_length,
        expected_device=source_urban_memory.device,
    )
    return timestep_mask


def temporal_history_lengths(
    timestep_mask: torch.Tensor,
) -> TemporalHistoryLengths:
    """Return valid temporal counts with shape ``[N]`` and dtype long."""

    validate_temporal_validity_mask(timestep_mask)
    return timestep_mask.sum(
        dim=-1,
        dtype=torch.long,
    )


def temporal_history_partition(
    timestep_mask: torch.Tensor,
) -> TemporalHistoryPartition:
    """Return lengths, ordered nonempty indices, and ordered empty indices."""

    lengths = temporal_history_lengths(timestep_mask)
    nonempty_node_indices = torch.nonzero(
        lengths > 0,
        as_tuple=False,
    ).flatten()
    zero_history_node_indices = torch.nonzero(
        lengths == 0,
        as_tuple=False,
    ).flatten()

    return (
        lengths,
        nonempty_node_indices,
        zero_history_node_indices,
    )


def temporal_zero_history_mask(
    timestep_mask: torch.Tensor,
) -> torch.Tensor:
    """Return a Boolean vector identifying nodes with no valid history."""

    validate_temporal_validity_mask(timestep_mask)
    return ~timestep_mask.any(dim=-1)


def batch_has_temporal_history(
    timestep_mask: torch.Tensor,
) -> bool:
    """Return whether at least one node contains one valid timestep."""

    validate_temporal_validity_mask(timestep_mask)
    return bool(timestep_mask.any().item())


def batch_is_all_zero_history(
    timestep_mask: torch.Tensor,
) -> bool:
    """Return whether every node has an empty historical sequence."""

    return not batch_has_temporal_history(timestep_mask)


def expand_temporal_validity_mask(
    timestep_mask: torch.Tensor,
    *,
    num_heads: int,
    include_feature_axis: bool = False,
) -> torch.Tensor:
    """
    Expand ``[N,T]`` to ``[N,A,T]`` or ``[N,A,T,1]`` without copying.
    """

    validate_temporal_validity_mask(timestep_mask)
    _require_positive_int("num_heads", num_heads)

    expanded = timestep_mask.unsqueeze(1).expand(
        -1,
        num_heads,
        -1,
    )

    if include_feature_axis:
        expanded = expanded.unsqueeze(-1)

    return expanded


# =============================================================================
# Projected key/value padding zeroing
# =============================================================================


def validate_projected_temporal_state(
    projected_state: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    tensor_name: str = "projected_state",
) -> None:
    """Validate one projected key/value tensor ``[N,A,T,D]``."""

    _require_supported_floating_tensor(tensor_name, projected_state)
    validate_temporal_validity_mask(
        timestep_mask,
        expected_device=projected_state.device,
    )

    if projected_state.ndim != 4:
        raise ValueError(
            f"{tensor_name} must have shape [N, A, T, D]; observed "
            f"{tuple(projected_state.shape)}."
        )

    node_count = int(projected_state.shape[0])
    num_heads = int(projected_state.shape[1])
    sequence_length = int(projected_state.shape[2])
    head_dim = int(projected_state.shape[3])

    if any(
        dimension <= 0
        for dimension in (
            node_count,
            num_heads,
            sequence_length,
            head_dim,
        )
    ):
        raise ValueError(
            f"{tensor_name} dimensions N, A, T, and D must all be "
            "strictly positive."
        )

    if tuple(timestep_mask.shape) != (node_count, sequence_length):
        raise ValueError(
            "timestep_mask must align with projected temporal states on N "
            f"and T; expected {(node_count, sequence_length)}, observed "
            f"{tuple(timestep_mask.shape)}."
        )


def mask_projected_temporal_state(
    projected_state: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    tensor_name: str = "projected_state",
) -> torch.Tensor:
    """
    Functionally replace projected invalid positions with exact zeros.

    Gradients pass unchanged through valid positions and are exactly zero with
    respect to invalid projected positions.
    """

    validate_projected_temporal_state(
        projected_state,
        timestep_mask,
        tensor_name=tensor_name,
    )

    expanded_mask = expand_temporal_validity_mask(
        timestep_mask,
        num_heads=int(projected_state.shape[1]),
        include_feature_axis=True,
    )

    masked = torch.where(
        expanded_mask,
        projected_state,
        torch.zeros_like(projected_state),
    )

    validate_projected_padding_is_zero(
        masked,
        timestep_mask,
        tensor_name=tensor_name,
    )
    return masked


def mask_projected_keys_and_values(
    projected_keys: ProjectedTemporalKeys,
    projected_values: ProjectedTemporalValues,
    timestep_mask: torch.Tensor,
) -> MaskedProjectedTemporalStates:
    """Apply the same exact temporal validity boundary to keys and values."""

    validate_projected_temporal_state(
        projected_keys,
        timestep_mask,
        tensor_name="projected_keys",
    )
    validate_projected_temporal_state(
        projected_values,
        timestep_mask,
        tensor_name="projected_values",
    )

    _require_shared_device_and_dtype(
        {
            "projected_keys": projected_keys,
            "projected_values": projected_values,
        }
    )

    if tuple(projected_keys.shape[:3]) != tuple(projected_values.shape[:3]):
        raise ValueError(
            "projected_keys and projected_values must share N, A, and T; "
            f"observed {tuple(projected_keys.shape[:3])} and "
            f"{tuple(projected_values.shape[:3])}."
        )

    return (
        mask_projected_temporal_state(
            projected_keys,
            timestep_mask,
            tensor_name="projected_keys",
        ),
        mask_projected_temporal_state(
            projected_values,
            timestep_mask,
            tensor_name="projected_values",
        ),
    )


def maximum_projected_padding_magnitude(
    projected_state: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    tensor_name: str = "projected_state",
) -> float:
    """Return the largest absolute projected value at an invalid timestep."""

    validate_projected_temporal_state(
        projected_state,
        timestep_mask,
        tensor_name=tensor_name,
    )

    invalid_mask = (
        ~expand_temporal_validity_mask(
            timestep_mask,
            num_heads=int(projected_state.shape[1]),
            include_feature_axis=True,
        )
    ).expand_as(projected_state)

    invalid_values = projected_state[invalid_mask]
    if invalid_values.numel() == 0:
        return 0.0

    return float(invalid_values.abs().max().item())


def validate_projected_padding_is_zero(
    projected_state: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    tensor_name: str = "projected_state",
) -> None:
    """Require bit-exact zero projected state at every invalid timestep."""

    validate_projected_temporal_state(
        projected_state,
        timestep_mask,
        tensor_name=tensor_name,
    )

    invalid_mask = (
        ~expand_temporal_validity_mask(
            timestep_mask,
            num_heads=int(projected_state.shape[1]),
            include_feature_axis=True,
        )
    ).expand_as(projected_state)

    invalid_values = projected_state[invalid_mask]
    if invalid_values.numel() == 0:
        return

    if not torch.equal(
        invalid_values,
        torch.zeros_like(invalid_values),
    ):
        raise ValueError(
            f"{tensor_name} must be exactly zero at invalid timesteps."
        )


# =============================================================================
# Exact-zero restoration for zero-history output rows
# =============================================================================


def validate_node_aligned_floating_output(
    value: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    tensor_name: str = "value",
) -> None:
    """Validate a finite node-aligned floating tensor ``[N, ...]``."""

    _require_supported_floating_tensor(tensor_name, value)
    validate_temporal_validity_mask(
        timestep_mask,
        expected_device=value.device,
    )

    if value.ndim < 2:
        raise ValueError(
            f"{tensor_name} must have shape [N, ...] with at least two "
            f"dimensions; observed {tuple(value.shape)}."
        )
    if int(value.shape[0]) != int(timestep_mask.shape[0]):
        raise ValueError(
            f"{tensor_name} node dimension must match timestep_mask."
        )
    if any(int(dimension) <= 0 for dimension in value.shape):
        raise ValueError(
            f"{tensor_name} dimensions must all be strictly positive."
        )


def zero_zero_history_rows(
    value: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    tensor_name: str = "value",
) -> torch.Tensor:
    """
    Functionally set every zero-history node row to exact zero.

    This helper is required after the output projection because an output bias
    can otherwise turn an exact-zero per-head context into nonzero retrieved
    memory.
    """

    validate_node_aligned_floating_output(
        value,
        timestep_mask,
        tensor_name=tensor_name,
    )

    has_history = timestep_mask.any(dim=-1)
    row_mask_shape = (
        int(value.shape[0]),
        *(
            1
            for _ in range(value.ndim - 1)
        ),
    )
    row_mask = has_history.reshape(row_mask_shape)

    zeroed = torch.where(
        row_mask,
        value,
        torch.zeros_like(value),
    )

    validate_zero_history_rows_are_zero(
        zeroed,
        timestep_mask,
        tensor_name=tensor_name,
    )
    return zeroed


def maximum_zero_history_row_magnitude(
    value: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    tensor_name: str = "value",
) -> float:
    """Return the largest absolute value among all zero-history rows."""

    validate_node_aligned_floating_output(
        value,
        timestep_mask,
        tensor_name=tensor_name,
    )

    zero_history = temporal_zero_history_mask(timestep_mask)
    zero_rows = value[zero_history]
    if zero_rows.numel() == 0:
        return 0.0

    return float(zero_rows.abs().max().item())


def validate_zero_history_rows_are_zero(
    value: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    tensor_name: str = "value",
) -> None:
    """Require every zero-history node row to be bit-exact zero."""

    validate_node_aligned_floating_output(
        value,
        timestep_mask,
        tensor_name=tensor_name,
    )

    zero_history = temporal_zero_history_mask(timestep_mask)
    zero_rows = value[zero_history]
    if zero_rows.numel() == 0:
        return

    if not torch.equal(
        zero_rows,
        torch.zeros_like(zero_rows),
    ):
        raise ValueError(
            f"{tensor_name} must be exactly zero for zero-history nodes."
        )


# =============================================================================
# Complete pure masking preparation helper
# =============================================================================


def prepare_hazard_cross_attention_masking_inputs(
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    *,
    expected_query_dim: int | None = None,
) -> HazardCrossAttentionMaskingInputs:
    """
    Align the query and partition history without executing trainable stages.

    Returns
    -------
    tuple
        ``(node_hazard_query, timestep_mask, history_lengths,
        nonempty_node_indices, zero_history_node_indices)``.
    """

    node_hazard_query = align_hazard_query_to_nodes(
        source_urban_memory,
        source_hazard_query,
        expected_query_dim=expected_query_dim,
    )
    timestep_mask = extract_temporal_validity_mask(source_urban_memory)
    (
        history_lengths,
        nonempty_node_indices,
        zero_history_node_indices,
    ) = temporal_history_partition(timestep_mask)

    return (
        node_hazard_query,
        timestep_mask,
        history_lengths,
        nonempty_node_indices,
        zero_history_node_indices,
    )


# =============================================================================
# Compact aliases
# =============================================================================


resolve_query_alignment_scope = resolve_hazard_query_alignment_scope
align_query_to_nodes = align_hazard_query_to_nodes
validate_node_hazard_query = validate_aligned_node_hazard_query
query_alignment_fingerprint = hazard_query_node_alignment_fingerprint

extract_history_mask = extract_temporal_validity_mask
history_lengths_from_mask = temporal_history_lengths
partition_temporal_history = temporal_history_partition
zero_history_mask = temporal_zero_history_mask
expand_history_mask = expand_temporal_validity_mask

mask_projected_padding = mask_projected_temporal_state
mask_projected_key_values = mask_projected_keys_and_values
zero_empty_history_rows = zero_zero_history_rows
prepare_cross_attention_masking_inputs = (
    prepare_hazard_cross_attention_masking_inputs
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    "HAZARD_CROSS_ATTENTION_MASKING_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_QUERY_ALIGNMENT_POLICY",
    "HAZARD_CROSS_ATTENTION_NODE_QUERY_IDENTITY_POLICY",
    "HAZARD_CROSS_ATTENTION_TEMPORAL_MASK_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_TEMPORAL_MASK_POLARITY",
    "HAZARD_CROSS_ATTENTION_HISTORY_LENGTH_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTED_MASK_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_ROW_POLICY",
    "HAZARD_CROSS_ATTENTION_MASKING_GRADIENT_POLICY",
    "HAZARD_CROSS_ATTENTION_MASKING_MUTATION_POLICY",
    "HAZARD_CROSS_ATTENTION_MASKING_SUPPORTED_DTYPES",
    "HAZARD_CROSS_ATTENTION_MASKING_SCIENTIFIC_INTERPRETATION",
    "AlignedHazardQuery",
    "TemporalValidityMask",
    "TemporalHistoryLengths",
    "TemporalNodeIndices",
    "TemporalHistoryPartition",
    "MaskedProjectedTemporalStates",
    "HazardCrossAttentionMaskingInputs",
    "resolve_hazard_query_alignment_scope",
    "validate_aligned_node_hazard_query",
    "align_hazard_query_to_nodes",
    "hazard_query_node_alignment_fingerprint",
    "validate_temporal_validity_mask",
    "extract_temporal_validity_mask",
    "temporal_history_lengths",
    "temporal_history_partition",
    "temporal_zero_history_mask",
    "batch_has_temporal_history",
    "batch_is_all_zero_history",
    "expand_temporal_validity_mask",
    "validate_projected_temporal_state",
    "mask_projected_temporal_state",
    "mask_projected_keys_and_values",
    "maximum_projected_padding_magnitude",
    "validate_projected_padding_is_zero",
    "validate_node_aligned_floating_output",
    "zero_zero_history_rows",
    "maximum_zero_history_row_magnitude",
    "validate_zero_history_rows_are_zero",
    "prepare_hazard_cross_attention_masking_inputs",
    "resolve_query_alignment_scope",
    "align_query_to_nodes",
    "validate_node_hazard_query",
    "query_alignment_fingerprint",
    "extract_history_mask",
    "history_lengths_from_mask",
    "partition_temporal_history",
    "zero_history_mask",
    "expand_history_mask",
    "mask_projected_padding",
    "mask_projected_key_values",
    "zero_empty_history_rows",
    "prepare_cross_attention_masking_inputs",
)
