"""
Trainable projections and deterministic head reshaping for Phase 10.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    projections.py

This module owns the four explicit learned projections used by the frozen
hazard-to-memory cross-attention architecture:

    node_hazard_query [N, Q]
        -> Wq
        -> projected query [N, A, Dk]

    encoded_sequence [N, T, H]
        -> Wk
        -> projected keys [N, A, T, Dk]

    encoded_sequence [N, T, H]
        -> Wv
        -> projected values [N, A, T, Dv]

    per_head_context [N, A, Dv]
        -> deterministic head-major concatenation [N, A * Dv]
        -> Wo
        -> retrieved context [N, R]

where:

- ``N`` is the preserved node axis;
- ``T`` is the preserved temporal axis;
- ``Q`` is the hazard-query width;
- ``H`` is the encoded temporal-sequence width;
- ``A`` is the number of cross-attention heads;
- ``Dk`` is the per-head key/query width;
- ``Dv`` is the per-head value width;
- ``R`` is the final retrieved-memory width.

Boundary
--------
This module performs only learned affine projection and deterministic shape
transformations. It does not:

- align graph-scoped hazard queries to nodes;
- validate semantic graph/node membership;
- extract or apply the temporal validity mask;
- force projected padded keys or values to zero;
- compute query-key scores;
- normalize temporal weights;
- aggregate values over time;
- re-zero zero-history outputs after the output-projection bias;
- fuse the retrieved context with the hazard query;
- construct public retrieval outputs or provenance objects.

Padded encoded sequence positions are exact zero at the shared memory boundary,
but a biased key or value projection can map zero input to nonzero output.
Canonical projected-padding zeroing therefore belongs to ``masking.py`` and
must occur after these projections.

Initialization
--------------
Each projection is an ordinary ``torch.nn.Linear`` layer and uses PyTorch's
standard ``Linear.reset_parameters`` initialization. Initialization values are
parameter state, not architecture identity. Exact trained or initialized values
are covered by the explicit parameter-snapshot machinery in ``_provenance.py``.

Interpretation
--------------
Projected query, key, and value states are internal model representations. They
do not establish causal hazard effects, causal historical importance, or
semantic equivalence between independently trained models.
"""

from __future__ import annotations

from typing import Final, TypeAlias

import torch
from torch import nn

from ...memory.config import (
    TemporalCrossAttentionConfig,
)
from ._provenance import (
    expected_hazard_cross_attention_parameter_count,
    resolved_hazard_cross_attention_dimensions,
)


# =============================================================================
# Module identity and frozen projection semantics
# =============================================================================


HAZARD_CROSS_ATTENTION_PROJECTIONS_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_QUERY_INPUT_AXIS_ORDER: Final[str] = (
    "node_query_feature"
)

HAZARD_CROSS_ATTENTION_SEQUENCE_INPUT_AXIS_ORDER: Final[str] = (
    "node_time_sequence_feature"
)

HAZARD_CROSS_ATTENTION_PROJECTED_QUERY_AXIS_ORDER: Final[str] = (
    "node_head_key_feature"
)

HAZARD_CROSS_ATTENTION_PROJECTED_KEY_AXIS_ORDER: Final[str] = (
    "node_head_time_key_feature"
)

HAZARD_CROSS_ATTENTION_PROJECTED_VALUE_AXIS_ORDER: Final[str] = (
    "node_head_time_value_feature"
)

HAZARD_CROSS_ATTENTION_PER_HEAD_CONTEXT_AXIS_ORDER: Final[str] = (
    "node_head_value_feature"
)

HAZARD_CROSS_ATTENTION_CONCATENATED_CONTEXT_AXIS_ORDER: Final[str] = (
    "node_head_major_value_feature"
)

HAZARD_CROSS_ATTENTION_OUTPUT_AXIS_ORDER: Final[str] = (
    "node_retrieval_feature"
)

HAZARD_CROSS_ATTENTION_QUERY_PROJECTION_EQUATION: Final[str] = (
    "linear_Q_to_total_key_dim_then_reshape_N_A_Dk"
)

HAZARD_CROSS_ATTENTION_KEY_PROJECTION_EQUATION: Final[str] = (
    "linear_H_to_total_key_dim_then_reshape_N_A_T_Dk"
)

HAZARD_CROSS_ATTENTION_VALUE_PROJECTION_EQUATION: Final[str] = (
    "linear_H_to_total_value_dim_then_reshape_N_A_T_Dv"
)

HAZARD_CROSS_ATTENTION_OUTPUT_PROJECTION_EQUATION: Final[str] = (
    "head_major_concat_N_A_Dv_to_N_total_value_dim_then_linear_to_R"
)

HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER: Final[str] = "head_major"

HAZARD_CROSS_ATTENTION_PROJECTION_INITIALIZATION_POLICY: Final[str] = (
    "pytorch_nn_linear_default_reset_parameters"
)

HAZARD_CROSS_ATTENTION_PROJECTION_BIAS_POLICY: Final[str] = (
    "shared_config_use_bias_applies_to_all_four_projections"
)

HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY: Final[str] = (
    "not_applied_here_masking_module_zeroes_projected_padded_keys_and_values"
)

HAZARD_CROSS_ATTENTION_PROJECTION_NODE_MIXING_POLICY: Final[str] = (
    "independent_per_node"
)

HAZARD_CROSS_ATTENTION_PROJECTION_TEMPORAL_MIXING_POLICY: Final[str] = (
    "independent_per_timestep"
)

HAZARD_CROSS_ATTENTION_PROJECTION_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)

HAZARD_CROSS_ATTENTION_PROJECTIONS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "internal_learned_coordinate_maps_not_causal_or_mechanistic_attribution"
)


# =============================================================================
# Public type aliases
# =============================================================================


ProjectedHazardQuery: TypeAlias = torch.Tensor
ProjectedTemporalKeys: TypeAlias = torch.Tensor
ProjectedTemporalValues: TypeAlias = torch.Tensor
PerHeadRetrievedContext: TypeAlias = torch.Tensor
ConcatenatedRetrievedContext: TypeAlias = torch.Tensor

HazardCrossAttentionProjectedInputs: TypeAlias = tuple[
    ProjectedHazardQuery,
    ProjectedTemporalKeys,
    ProjectedTemporalValues,
]


# =============================================================================
# Generic scalar and tensor validation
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

    if value.dtype not in HAZARD_CROSS_ATTENTION_PROJECTION_SUPPORTED_DTYPES:
        raise ValueError(
            f"{name} must use torch.float32 or torch.float64; "
            f"observed {value.dtype}."
        )

    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


def _require_shape_dimensions_positive(
    name: str,
    shape: tuple[int, ...],
) -> None:
    if any(int(dimension) <= 0 for dimension in shape):
        raise ValueError(
            f"{name} dimensions must all be strictly positive; "
            f"observed {shape}."
        )


def _require_same_device_and_dtype(
    tensors: dict[str, torch.Tensor],
) -> tuple[torch.device, torch.dtype]:
    if not tensors:
        raise ValueError("At least one tensor is required.")

    iterator = iter(tensors.items())
    first_name, first = next(iterator)
    _require_supported_floating_tensor(first_name, first)

    device = first.device
    dtype = first.dtype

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


def validate_hazard_query_projection_input(
    node_hazard_query: torch.Tensor,
    *,
    query_dim: int,
) -> None:
    """Validate an aligned hazard-query matrix before ``Wq``."""

    _require_positive_int("query_dim", query_dim)
    _require_supported_floating_tensor(
        "node_hazard_query",
        node_hazard_query,
    )

    if node_hazard_query.ndim != 2:
        raise ValueError(
            "node_hazard_query must have shape [N, Q]; observed "
            f"{tuple(node_hazard_query.shape)}."
        )

    _require_shape_dimensions_positive(
        "node_hazard_query",
        tuple(int(dimension) for dimension in node_hazard_query.shape),
    )

    if int(node_hazard_query.shape[1]) != query_dim:
        raise ValueError(
            "node_hazard_query width does not match query_dim; "
            f"expected {query_dim}, observed "
            f"{int(node_hazard_query.shape[1])}."
        )


def validate_temporal_projection_input(
    encoded_sequence: torch.Tensor,
    *,
    sequence_dim: int,
) -> None:
    """Validate an encoded sequence before ``Wk`` or ``Wv``."""

    _require_positive_int("sequence_dim", sequence_dim)
    _require_supported_floating_tensor(
        "encoded_sequence",
        encoded_sequence,
    )

    if encoded_sequence.ndim != 3:
        raise ValueError(
            "encoded_sequence must have shape [N, T, H]; observed "
            f"{tuple(encoded_sequence.shape)}."
        )

    _require_shape_dimensions_positive(
        "encoded_sequence",
        tuple(int(dimension) for dimension in encoded_sequence.shape),
    )

    if int(encoded_sequence.shape[2]) != sequence_dim:
        raise ValueError(
            "encoded_sequence width does not match sequence_dim; "
            f"expected {sequence_dim}, observed "
            f"{int(encoded_sequence.shape[2])}."
        )


def validate_projection_source_alignment(
    node_hazard_query: torch.Tensor,
    encoded_sequence: torch.Tensor,
    *,
    query_dim: int,
    sequence_dim: int,
) -> None:
    """
    Validate tensor-level alignment needed by the projection module.

    Semantic graph/node membership remains the responsibility of
    ``masking.py``. This function validates only node count, device, dtype,
    shape, and finiteness.
    """

    validate_hazard_query_projection_input(
        node_hazard_query,
        query_dim=query_dim,
    )
    validate_temporal_projection_input(
        encoded_sequence,
        sequence_dim=sequence_dim,
    )

    _require_same_device_and_dtype(
        {
            "node_hazard_query": node_hazard_query,
            "encoded_sequence": encoded_sequence,
        }
    )

    if int(node_hazard_query.shape[0]) != int(encoded_sequence.shape[0]):
        raise ValueError(
            "node_hazard_query and encoded_sequence must share dimension N; "
            f"observed {int(node_hazard_query.shape[0])} and "
            f"{int(encoded_sequence.shape[0])}."
        )


# =============================================================================
# Deterministic projection reshaping
# =============================================================================


def reshape_projected_query_heads(
    projected_query: torch.Tensor,
    *,
    num_heads: int,
    key_head_dim: int,
) -> torch.Tensor:
    """
    Reshape a flat query projection ``[N, A * Dk]`` to ``[N, A, Dk]``.

    The flat feature axis is interpreted in deterministic head-major order:
    all features of head 0, followed by all features of head 1, and so on.
    """

    _require_positive_int("num_heads", num_heads)
    _require_positive_int("key_head_dim", key_head_dim)
    _require_supported_floating_tensor(
        "projected_query",
        projected_query,
    )

    if projected_query.ndim != 2:
        raise ValueError(
            "projected_query must have shape [N, A * Dk]; observed "
            f"{tuple(projected_query.shape)}."
        )

    _require_shape_dimensions_positive(
        "projected_query",
        tuple(int(dimension) for dimension in projected_query.shape),
    )

    expected_width = num_heads * key_head_dim
    if int(projected_query.shape[1]) != expected_width:
        raise ValueError(
            "projected_query width must equal num_heads * key_head_dim; "
            f"expected {expected_width}, observed "
            f"{int(projected_query.shape[1])}."
        )

    return projected_query.reshape(
        int(projected_query.shape[0]),
        num_heads,
        key_head_dim,
    )


def reshape_projected_temporal_heads(
    projected_sequence: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    tensor_name: str = "projected_sequence",
) -> torch.Tensor:
    """
    Reshape ``[N, T, A * D]`` to head-major ``[N, A, T, D]``.

    The returned tensor is contiguous so later batched dot products and value
    aggregation observe one stable axis layout.
    """

    if not isinstance(tensor_name, str):
        raise TypeError("tensor_name must be a string.")
    if not tensor_name.strip():
        raise ValueError("tensor_name must be a non-empty string.")

    _require_positive_int("num_heads", num_heads)
    _require_positive_int("head_dim", head_dim)
    _require_supported_floating_tensor(
        tensor_name,
        projected_sequence,
    )

    if projected_sequence.ndim != 3:
        raise ValueError(
            f"{tensor_name} must have shape [N, T, A * D]; observed "
            f"{tuple(projected_sequence.shape)}."
        )

    _require_shape_dimensions_positive(
        tensor_name,
        tuple(int(dimension) for dimension in projected_sequence.shape),
    )

    expected_width = num_heads * head_dim
    if int(projected_sequence.shape[2]) != expected_width:
        raise ValueError(
            f"{tensor_name} width must equal num_heads * head_dim; "
            f"expected {expected_width}, observed "
            f"{int(projected_sequence.shape[2])}."
        )

    node_count = int(projected_sequence.shape[0])
    sequence_length = int(projected_sequence.shape[1])

    return (
        projected_sequence
        .reshape(
            node_count,
            sequence_length,
            num_heads,
            head_dim,
        )
        .permute(0, 2, 1, 3)
        .contiguous()
    )


def concatenate_projected_value_heads(
    per_head_context: torch.Tensor,
    *,
    num_heads: int,
    value_head_dim: int,
) -> torch.Tensor:
    """
    Flatten ``[N, A, Dv]`` to ``[N, A * Dv]`` in head-major order.

    The feature order is:

        head 0 features, head 1 features, ..., head A-1 features.
    """

    _require_positive_int("num_heads", num_heads)
    _require_positive_int("value_head_dim", value_head_dim)
    _require_supported_floating_tensor(
        "per_head_context",
        per_head_context,
    )

    if per_head_context.ndim != 3:
        raise ValueError(
            "per_head_context must have shape [N, A, Dv]; observed "
            f"{tuple(per_head_context.shape)}."
        )

    _require_shape_dimensions_positive(
        "per_head_context",
        tuple(int(dimension) for dimension in per_head_context.shape),
    )

    if int(per_head_context.shape[1]) != num_heads:
        raise ValueError(
            "per_head_context head count does not match num_heads; "
            f"expected {num_heads}, observed "
            f"{int(per_head_context.shape[1])}."
        )

    if int(per_head_context.shape[2]) != value_head_dim:
        raise ValueError(
            "per_head_context width does not match value_head_dim; "
            f"expected {value_head_dim}, observed "
            f"{int(per_head_context.shape[2])}."
        )

    return per_head_context.contiguous().reshape(
        int(per_head_context.shape[0]),
        num_heads * value_head_dim,
    )


# =============================================================================
# Projected-output validation
# =============================================================================


def validate_projected_query_heads(
    projected_query: torch.Tensor,
    *,
    node_count: int,
    num_heads: int,
    key_head_dim: int,
) -> None:
    """Validate the canonical projected-query shape ``[N, A, Dk]``."""

    for name, value in (
        ("node_count", node_count),
        ("num_heads", num_heads),
        ("key_head_dim", key_head_dim),
    ):
        _require_positive_int(name, value)

    _require_supported_floating_tensor(
        "projected_query",
        projected_query,
    )

    expected = (
        node_count,
        num_heads,
        key_head_dim,
    )
    if tuple(projected_query.shape) != expected:
        raise ValueError(
            "projected_query must have shape [N, A, Dk]; "
            f"expected {expected}, observed {tuple(projected_query.shape)}."
        )


def validate_projected_temporal_heads(
    projected_sequence: torch.Tensor,
    *,
    node_count: int,
    sequence_length: int,
    num_heads: int,
    head_dim: int,
    tensor_name: str,
) -> None:
    """Validate a canonical projected key/value tensor ``[N, A, T, D]``."""

    if not isinstance(tensor_name, str):
        raise TypeError("tensor_name must be a string.")
    if not tensor_name.strip():
        raise ValueError("tensor_name must be a non-empty string.")

    for name, value in (
        ("node_count", node_count),
        ("sequence_length", sequence_length),
        ("num_heads", num_heads),
        ("head_dim", head_dim),
    ):
        _require_positive_int(name, value)

    _require_supported_floating_tensor(
        tensor_name,
        projected_sequence,
    )

    expected = (
        node_count,
        num_heads,
        sequence_length,
        head_dim,
    )
    if tuple(projected_sequence.shape) != expected:
        raise ValueError(
            f"{tensor_name} must have shape [N, A, T, D]; "
            f"expected {expected}, observed "
            f"{tuple(projected_sequence.shape)}."
        )


def validate_concatenated_value_heads(
    concatenated_context: torch.Tensor,
    *,
    node_count: int,
    value_dim: int,
) -> None:
    """Validate head-major context ``[N, A * Dv] == [N, value_dim]``."""

    _require_positive_int("node_count", node_count)
    _require_positive_int("value_dim", value_dim)
    _require_supported_floating_tensor(
        "concatenated_context",
        concatenated_context,
    )

    expected = (
        node_count,
        value_dim,
    )
    if tuple(concatenated_context.shape) != expected:
        raise ValueError(
            "concatenated_context must have shape [N, value_dim]; "
            f"expected {expected}, observed "
            f"{tuple(concatenated_context.shape)}."
        )


def validate_projected_retrieval_output(
    retrieved_context: torch.Tensor,
    *,
    node_count: int,
    output_dim: int,
) -> None:
    """Validate the output-projection result ``[N, R]``."""

    _require_positive_int("node_count", node_count)
    _require_positive_int("output_dim", output_dim)
    _require_supported_floating_tensor(
        "retrieved_context",
        retrieved_context,
    )

    expected = (
        node_count,
        output_dim,
    )
    if tuple(retrieved_context.shape) != expected:
        raise ValueError(
            "retrieved_context must have shape [N, R]; "
            f"expected {expected}, observed "
            f"{tuple(retrieved_context.shape)}."
        )


# =============================================================================
# Complete projection module
# =============================================================================


class HazardCrossAttentionProjections(nn.Module):
    """
    Four explicit learned projections for Phase 10 cross-attention.

    Parameters
    ----------
    config:
        Frozen ``TemporalCrossAttentionConfig``. The initial implementation
        requires multihead scaled-dot-product attention with concatenation and
        an output projection; those restrictions are validated by the shared
        provenance helper used during construction.

    sequence_dim:
        Width ``H`` of ``UrbanMemory.sequence_encoding.encoded_sequence``.

    Notes
    -----
    ``forward`` projects only query, keys, and values because output projection
    requires the later attention-aggregated per-head context. Call
    ``project_output`` after weighted value aggregation.
    """

    config: TemporalCrossAttentionConfig
    sequence_dim: int

    query_projection: nn.Linear
    key_projection: nn.Linear
    value_projection: nn.Linear
    output_projection: nn.Linear

    def __init__(
        self,
        config: TemporalCrossAttentionConfig,
        *,
        sequence_dim: int,
    ) -> None:
        super().__init__()

        if not isinstance(config, TemporalCrossAttentionConfig):
            raise TypeError(
                "config must be a TemporalCrossAttentionConfig."
            )

        _require_positive_int("sequence_dim", sequence_dim)

        dimensions = resolved_hazard_cross_attention_dimensions(
            config,
            sequence_dim=sequence_dim,
        )

        self.config = config
        self.sequence_dim = sequence_dim

        self.query_projection = nn.Linear(
            dimensions["query_dim"],
            dimensions["key_dim"],
            bias=config.use_bias,
        )
        self.key_projection = nn.Linear(
            dimensions["sequence_dim"],
            dimensions["key_dim"],
            bias=config.use_bias,
        )
        self.value_projection = nn.Linear(
            dimensions["sequence_dim"],
            dimensions["value_dim"],
            bias=config.use_bias,
        )
        self.output_projection = nn.Linear(
            dimensions["value_dim"],
            dimensions["output_dim"],
            bias=config.use_bias,
        )

        self.validate_configuration()

    # ---------------------------------------------------------------------
    # Stable architecture inspection
    # ---------------------------------------------------------------------

    @property
    def query_dim(self) -> int:
        return self.config.query_dim

    @property
    def key_dim(self) -> int:
        return (
            self.sequence_dim
            if self.config.key_dim is None
            else self.config.key_dim
        )

    @property
    def value_dim(self) -> int:
        return (
            self.sequence_dim
            if self.config.value_dim is None
            else self.config.value_dim
        )

    @property
    def num_heads(self) -> int:
        return self.config.num_heads

    @property
    def key_head_dim(self) -> int:
        return self.key_dim // self.num_heads

    @property
    def value_head_dim(self) -> int:
        return self.value_dim // self.num_heads

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    @property
    def use_bias(self) -> bool:
        return self.config.use_bias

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
        return self.query_projection.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.query_projection.weight.dtype

    # ---------------------------------------------------------------------
    # Module/config validation
    # ---------------------------------------------------------------------

    def validate_configuration(self) -> None:
        """Validate exact dimensions and the four-projection parameter count."""

        dimensions = resolved_hazard_cross_attention_dimensions(
            self.config,
            sequence_dim=self.sequence_dim,
        )

        expected_linear_shapes = {
            "query_projection": (
                dimensions["key_dim"],
                dimensions["query_dim"],
            ),
            "key_projection": (
                dimensions["key_dim"],
                dimensions["sequence_dim"],
            ),
            "value_projection": (
                dimensions["value_dim"],
                dimensions["sequence_dim"],
            ),
            "output_projection": (
                dimensions["output_dim"],
                dimensions["value_dim"],
            ),
        }

        for name, expected_weight_shape in expected_linear_shapes.items():
            layer = getattr(self, name)
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"{name} must be a torch.nn.Linear.")

            if tuple(layer.weight.shape) != expected_weight_shape:
                raise ValueError(
                    f"{name}.weight has the wrong shape; expected "
                    f"{expected_weight_shape}, observed "
                    f"{tuple(layer.weight.shape)}."
                )

            if self.use_bias:
                if layer.bias is None:
                    raise ValueError(
                        f"{name} must include bias when config.use_bias=True."
                    )
                if tuple(layer.bias.shape) != (expected_weight_shape[0],):
                    raise ValueError(
                        f"{name}.bias has the wrong shape; expected "
                        f"{(expected_weight_shape[0],)}, observed "
                        f"{tuple(layer.bias.shape)}."
                    )
            elif layer.bias is not None:
                raise ValueError(
                    f"{name} must omit bias when config.use_bias=False."
                )

        expected_count = expected_hazard_cross_attention_parameter_count(
            self.config,
            sequence_dim=self.sequence_dim,
        )
        if self.parameter_count != expected_count:
            raise ValueError(
                "Projection parameter count does not match the frozen "
                "four-projection architecture; expected "
                f"{expected_count}, observed {self.parameter_count}."
            )

    def _validate_module_tensor_compatibility(
        self,
        name: str,
        value: torch.Tensor,
    ) -> None:
        _require_supported_floating_tensor(name, value)

        if value.device != self.device:
            raise ValueError(
                f"{name} and projection parameters must share one device; "
                f"observed {value.device} and {self.device}."
            )

        if value.dtype != self.dtype:
            raise ValueError(
                f"{name} and projection parameters must share one dtype; "
                f"observed {value.dtype} and {self.dtype}."
            )

    # ---------------------------------------------------------------------
    # Individual projections
    # ---------------------------------------------------------------------

    def project_query(
        self,
        node_hazard_query: torch.Tensor,
    ) -> ProjectedHazardQuery:
        """Project ``[N, Q]`` to canonical per-head query ``[N, A, Dk]``."""

        validate_hazard_query_projection_input(
            node_hazard_query,
            query_dim=self.query_dim,
        )
        self._validate_module_tensor_compatibility(
            "node_hazard_query",
            node_hazard_query,
        )

        flat = self.query_projection(
            node_hazard_query
        )
        projected = reshape_projected_query_heads(
            flat,
            num_heads=self.num_heads,
            key_head_dim=self.key_head_dim,
        )

        validate_projected_query_heads(
            projected,
            node_count=int(node_hazard_query.shape[0]),
            num_heads=self.num_heads,
            key_head_dim=self.key_head_dim,
        )
        return projected

    def project_keys(
        self,
        encoded_sequence: torch.Tensor,
    ) -> ProjectedTemporalKeys:
        """Project ``[N, T, H]`` to canonical keys ``[N, A, T, Dk]``."""

        validate_temporal_projection_input(
            encoded_sequence,
            sequence_dim=self.sequence_dim,
        )
        self._validate_module_tensor_compatibility(
            "encoded_sequence",
            encoded_sequence,
        )

        flat = self.key_projection(
            encoded_sequence
        )
        projected = reshape_projected_temporal_heads(
            flat,
            num_heads=self.num_heads,
            head_dim=self.key_head_dim,
            tensor_name="flat_projected_keys",
        )

        validate_projected_temporal_heads(
            projected,
            node_count=int(encoded_sequence.shape[0]),
            sequence_length=int(encoded_sequence.shape[1]),
            num_heads=self.num_heads,
            head_dim=self.key_head_dim,
            tensor_name="projected_keys",
        )
        return projected

    def project_values(
        self,
        encoded_sequence: torch.Tensor,
    ) -> ProjectedTemporalValues:
        """Project ``[N, T, H]`` to canonical values ``[N, A, T, Dv]``."""

        validate_temporal_projection_input(
            encoded_sequence,
            sequence_dim=self.sequence_dim,
        )
        self._validate_module_tensor_compatibility(
            "encoded_sequence",
            encoded_sequence,
        )

        flat = self.value_projection(
            encoded_sequence
        )
        projected = reshape_projected_temporal_heads(
            flat,
            num_heads=self.num_heads,
            head_dim=self.value_head_dim,
            tensor_name="flat_projected_values",
        )

        validate_projected_temporal_heads(
            projected,
            node_count=int(encoded_sequence.shape[0]),
            sequence_length=int(encoded_sequence.shape[1]),
            num_heads=self.num_heads,
            head_dim=self.value_head_dim,
            tensor_name="projected_values",
        )
        return projected

    def project_concatenated_output(
        self,
        concatenated_context: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ``Wo`` to an already concatenated ``[N, value_dim]`` state."""

        _require_supported_floating_tensor(
            "concatenated_context",
            concatenated_context,
        )
        if concatenated_context.ndim != 2:
            raise ValueError(
                "concatenated_context must have shape [N, value_dim]; "
                f"observed {tuple(concatenated_context.shape)}."
            )
        if int(concatenated_context.shape[0]) <= 0:
            raise ValueError(
                "concatenated_context must contain at least one node."
            )

        validate_concatenated_value_heads(
            concatenated_context,
            node_count=int(concatenated_context.shape[0]),
            value_dim=self.value_dim,
        )
        self._validate_module_tensor_compatibility(
            "concatenated_context",
            concatenated_context,
        )

        retrieved_context = self.output_projection(
            concatenated_context
        )
        validate_projected_retrieval_output(
            retrieved_context,
            node_count=int(concatenated_context.shape[0]),
            output_dim=self.output_dim,
        )
        return retrieved_context

    def project_output(
        self,
        per_head_context: torch.Tensor,
    ) -> torch.Tensor:
        """
        Concatenate ``[N, A, Dv]`` head-major and apply ``Wo`` to ``[N, R]``.

        This method intentionally does not re-zero zero-history rows. The
        multihead kernel must do so after this projection because a configured
        output bias can otherwise create nonzero retrieved memory.
        """

        concatenated = concatenate_projected_value_heads(
            per_head_context,
            num_heads=self.num_heads,
            value_head_dim=self.value_head_dim,
        )
        return self.project_concatenated_output(
            concatenated
        )

    # ---------------------------------------------------------------------
    # Complete Q/K/V projection path
    # ---------------------------------------------------------------------

    def forward(
        self,
        node_hazard_query: torch.Tensor,
        encoded_sequence: torch.Tensor,
    ) -> HazardCrossAttentionProjectedInputs:
        """
        Project one aligned query and one temporal sequence exactly once.

        Returns
        -------
        tuple
            ``(projected_query, projected_keys, projected_values)`` with
            shapes ``[N,A,Dk]``, ``[N,A,T,Dk]``, and ``[N,A,T,Dv]``.
        """

        self.validate_configuration()
        validate_projection_source_alignment(
            node_hazard_query,
            encoded_sequence,
            query_dim=self.query_dim,
            sequence_dim=self.sequence_dim,
        )
        self._validate_module_tensor_compatibility(
            "node_hazard_query",
            node_hazard_query,
        )
        self._validate_module_tensor_compatibility(
            "encoded_sequence",
            encoded_sequence,
        )

        projected_query = self.project_query(
            node_hazard_query
        )
        projected_keys = self.project_keys(
            encoded_sequence
        )
        projected_values = self.project_values(
            encoded_sequence
        )

        return (
            projected_query,
            projected_keys,
            projected_values,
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
            f"bias={self.use_bias}"
        )


# =============================================================================
# Builders, predicates, and thin execution helpers
# =============================================================================


def build_hazard_cross_attention_projections(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
) -> HazardCrossAttentionProjections:
    """Build the exact four-projection module selected by ``config``."""

    return HazardCrossAttentionProjections(
        config,
        sequence_dim=sequence_dim,
    )


def is_hazard_cross_attention_projections(
    value: object,
) -> bool:
    """Return whether ``value`` is the canonical Phase 10 projection module."""

    return isinstance(
        value,
        HazardCrossAttentionProjections,
    )


def project_hazard_cross_attention_inputs(
    module: HazardCrossAttentionProjections,
    node_hazard_query: torch.Tensor,
    encoded_sequence: torch.Tensor,
) -> HazardCrossAttentionProjectedInputs:
    """Thin functional wrapper around ``HazardCrossAttentionProjections``."""

    if not isinstance(module, HazardCrossAttentionProjections):
        raise TypeError(
            "module must be a HazardCrossAttentionProjections."
        )

    return module(
        node_hazard_query,
        encoded_sequence,
    )


def project_hazard_cross_attention_output(
    module: HazardCrossAttentionProjections,
    per_head_context: torch.Tensor,
) -> torch.Tensor:
    """Thin functional wrapper for head concatenation plus ``Wo``."""

    if not isinstance(module, HazardCrossAttentionProjections):
        raise TypeError(
            "module must be a HazardCrossAttentionProjections."
        )

    return module.project_output(
        per_head_context
    )


# Compact aliases used by focused implementation tests and downstream kernels.
CrossAttentionProjections = HazardCrossAttentionProjections
HazardMemoryCrossAttentionProjections = HazardCrossAttentionProjections
build_cross_attention_projections = build_hazard_cross_attention_projections
project_cross_attention_inputs = project_hazard_cross_attention_inputs
project_cross_attention_output = project_hazard_cross_attention_output
reshape_query_heads = reshape_projected_query_heads
reshape_temporal_heads = reshape_projected_temporal_heads
concatenate_value_heads = concatenate_projected_value_heads


# =============================================================================
# Public API of this implementation module
# =============================================================================


__all__ = (
    "HAZARD_CROSS_ATTENTION_PROJECTIONS_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_QUERY_INPUT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_SEQUENCE_INPUT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTED_QUERY_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTED_KEY_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTED_VALUE_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PER_HEAD_CONTEXT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_CONCATENATED_CONTEXT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_OUTPUT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_QUERY_PROJECTION_EQUATION",
    "HAZARD_CROSS_ATTENTION_KEY_PROJECTION_EQUATION",
    "HAZARD_CROSS_ATTENTION_VALUE_PROJECTION_EQUATION",
    "HAZARD_CROSS_ATTENTION_OUTPUT_PROJECTION_EQUATION",
    "HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTION_INITIALIZATION_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_BIAS_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_NODE_MIXING_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_TEMPORAL_MIXING_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_SUPPORTED_DTYPES",
    "HAZARD_CROSS_ATTENTION_PROJECTIONS_SCIENTIFIC_INTERPRETATION",
    "ProjectedHazardQuery",
    "ProjectedTemporalKeys",
    "ProjectedTemporalValues",
    "PerHeadRetrievedContext",
    "ConcatenatedRetrievedContext",
    "HazardCrossAttentionProjectedInputs",
    "validate_hazard_query_projection_input",
    "validate_temporal_projection_input",
    "validate_projection_source_alignment",
    "reshape_projected_query_heads",
    "reshape_projected_temporal_heads",
    "concatenate_projected_value_heads",
    "validate_projected_query_heads",
    "validate_projected_temporal_heads",
    "validate_concatenated_value_heads",
    "validate_projected_retrieval_output",
    "HazardCrossAttentionProjections",
    "CrossAttentionProjections",
    "HazardMemoryCrossAttentionProjections",
    "build_hazard_cross_attention_projections",
    "build_cross_attention_projections",
    "is_hazard_cross_attention_projections",
    "project_hazard_cross_attention_inputs",
    "project_cross_attention_inputs",
    "project_hazard_cross_attention_output",
    "project_cross_attention_output",
    "reshape_query_heads",
    "reshape_temporal_heads",
    "concatenate_value_heads",
)
