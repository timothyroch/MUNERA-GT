"""
Attention-mask construction for Phase 7 temporal Transformer encoders.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    masking.py

The module freezes two distinct Boolean mask semantics.

Primitive kernel allowance
--------------------------
``primitive_allowed[n, q, k]`` is the mask passed to the numerical attention
primitive. ``True`` means that key ``k`` may contribute to query ``q``.

It includes:

- key validity;
- causal or bidirectional direction visibility.

It deliberately does not include query validity. Canonical Transformer batches
contain only nonempty histories, so every primitive query row retains at least
one allowed key. This prevents fully masked softmax rows and the NaN behavior
that can follow from them.

Semantic allowance
------------------
``semantic_allowed[n, q, k]`` is the output-level mask. It adds
query validity:

    semantic_allowed
        = primitive_allowed
        & valid_query

Padded query rows are therefore semantically absent. Attention probabilities,
traces, and attention outputs must be restored to exact zero for those rows
after the numerical primitive has executed.

Direction convention
--------------------
For causal attention, query ``q`` may see key ``k`` exactly when:

    k <= q

Both axes use canonical logical sequence order from oldest to newest. The mask
does not inspect source padded-array offsets, calendar timestamps, elapsed
time, or hazard state.

Kernel-mask convention
----------------------
Project Boolean masks use:

    True = allowed
    False = forbidden

When no learned relative-position bias is present, the SDPA-compatible kernel
mask remains Boolean with shape ``[M, 1, T, T]``.

When a learned relative-position bias is present, this module combines it with
the primitive allowance into a floating additive mask with shape
``[M, heads, T, T]``:

- allowed entries contain the finite relative bias;
- forbidden entries contain negative infinity.

Security boundary
-----------------
The implementation validates:

- canonical right-padded valid-prefix masks;
- exact primitive and semantic mask formulas;
- absence of fully masked primitive rows;
- exact-zero leakage at forbidden primitive probability entries;
- normalized valid semantic probability rows;
- exact-zero padded-query probability rows and outputs;
- dtype/device/shape compatibility;
- nonfinite values before masking can hide them.

Interpretation
--------------
Attention masks define which canonical sequence interactions are numerically
and semantically permitted. They do not establish real-world causality,
feature availability, leakage freedom in upstream data, or explanation
faithfulness.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from typing import Final, Self

import torch

from ..config import (
    TransformerSequenceEncoderConfig,
)
from .input_adapter import (
    TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES,
)
from .schemas import (
    TRANSFORMER_ATTENTION_MASK_POLARITY,
    TRANSFORMER_ATTENTION_VALIDATION_ATOL,
    TransformerAttentionDirection,
    _CanonicalTransformerBatch,
)


# =============================================================================
# Module identity and frozen semantic policies
# =============================================================================


TRANSFORMER_MASKING_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_MASK_POLARITY: Final[str] = (
    TRANSFORMER_ATTENTION_MASK_POLARITY
)

TRANSFORMER_PRIMITIVE_MASK_POLICY: Final[str] = (
    "valid_key_and_direction_without_query_validity"
)

TRANSFORMER_SEMANTIC_MASK_POLICY: Final[str] = (
    "primitive_allowance_and_valid_query"
)

TRANSFORMER_CAUSAL_VISIBILITY_POLICY: Final[str] = (
    "key_logical_index_less_than_or_equal_to_query_logical_index"
)

TRANSFORMER_BIDIRECTIONAL_VISIBILITY_POLICY: Final[str] = (
    "all_logical_query_key_pairs_visible_before_padding_mask"
)

TRANSFORMER_FULLY_MASKED_PRIMITIVE_ROW_POLICY: Final[str] = "forbidden"

TRANSFORMER_KERNEL_BOOLEAN_MASK_SHAPE: Final[str] = (
    "nonempty_node_singleton_head_query_key"
)

TRANSFORMER_KERNEL_ADDITIVE_MASK_SHAPE: Final[str] = (
    "nonempty_node_head_query_key"
)

TRANSFORMER_KERNEL_FORBIDDEN_LOGIT_VALUE: Final[float] = float("-inf")

TRANSFORMER_PADDING_QUERY_OUTPUT_POLICY: Final[str] = (
    "exact_zero_after_attention"
)

TRANSFORMER_MASKING_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "allowed_logical_sequence_interactions_not_causal_or_leakage_proof"
)


# =============================================================================
# Validation helpers
# =============================================================================


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if isinstance(
        value,
        bool,
    ) or not isinstance(
        value,
        int,
    ):
        raise TypeError(
            f"{name} must be an integer."
        )

    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
        )


def _require_boolean(
    name: str,
    value: bool,
) -> None:
    if not isinstance(
        value,
        bool,
    ):
        raise TypeError(
            f"{name} must be a Boolean."
        )


def _require_supported_dtype(
    name: str,
    dtype: torch.dtype,
) -> None:
    if not isinstance(
        dtype,
        torch.dtype,
    ):
        raise TypeError(
            f"{name} must be a torch.dtype."
        )

    if dtype not in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES:
        expected = tuple(
            str(value)
            for value in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES
        )
        raise ValueError(
            f"{name} must use a Phase 7 supported dtype; "
            f"expected one of {expected}, observed {dtype}."
        )


def _normalize_direction(
    value: TransformerAttentionDirection | str,
) -> TransformerAttentionDirection:
    if isinstance(
        value,
        TransformerAttentionDirection,
    ):
        return value

    try:
        return TransformerAttentionDirection(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TransformerAttentionDirection
        )
        raise ValueError(
            "Unknown Transformer attention direction "
            f"{value!r}; expected one of {allowed}."
        ) from error


def _clone_bool_tensor(
    name: str,
    value: torch.Tensor,
    *,
    ndim: int,
) -> torch.Tensor:
    if not isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{name} must be a tensor."
        )

    if value.ndim != ndim:
        raise ValueError(
            f"{name} must have rank {ndim}; "
            f"observed shape {tuple(value.shape)}."
        )

    if value.dtype != torch.bool:
        raise ValueError(
            f"{name} must use torch.bool."
        )

    if value.is_meta:
        raise ValueError(
            f"{name} cannot reside on the meta device."
        )

    if value.layout != torch.strided:
        raise ValueError(
            f"{name} must use strided tensor layout."
        )

    return (
        value
        .detach()
        .clone()
    )


def _require_shared_device(
    tensors: dict[str, torch.Tensor],
) -> None:
    devices = {
        tensor.device
        for tensor in tensors.values()
    }

    if len(
        devices
    ) != 1:
        observed = {
            name: str(
                tensor.device
            )
            for name, tensor in tensors.items()
        }
        raise ValueError(
            "Transformer attention masks must share one device; "
            f"observed {observed}."
        )


def _expected_direction_visibility(
    sequence_length: int,
    *,
    attention_direction: TransformerAttentionDirection,
    device: torch.device,
) -> torch.Tensor:
    _require_positive_int(
        "sequence_length",
        sequence_length,
    )

    if attention_direction == TransformerAttentionDirection.CAUSAL:
        return torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=device,
        ).tril()

    return torch.ones(
        sequence_length,
        sequence_length,
        dtype=torch.bool,
        device=device,
    )


def _require_probability_tensor(
    probabilities: torch.Tensor,
    *,
    masks: "TransformerAttentionMasks",
) -> None:
    if not isinstance(
        probabilities,
        torch.Tensor,
    ):
        raise TypeError(
            "probabilities must be a tensor."
        )

    if probabilities.ndim != 4:
        raise ValueError(
            "probabilities must have shape [M, heads, T, T]; "
            f"observed {tuple(probabilities.shape)}."
        )

    if probabilities.is_meta:
        raise ValueError(
            "probabilities cannot reside on the meta device."
        )

    if probabilities.layout != torch.strided:
        raise ValueError(
            "probabilities must use strided tensor layout."
        )

    _require_supported_dtype(
        "probabilities dtype",
        probabilities.dtype,
    )

    expected_prefix = (
        masks.nonempty_node_count,
    )
    expected_suffix = (
        masks.sequence_length,
        masks.sequence_length,
    )

    if int(
        probabilities.shape[0]
    ) != expected_prefix[0] or tuple(
        probabilities.shape[2:]
    ) != expected_suffix:
        raise ValueError(
            "probabilities must align with mask dimensions [M, T, T]; "
            f"expected M={masks.nonempty_node_count}, "
            f"T={masks.sequence_length}, observed "
            f"{tuple(probabilities.shape)}."
        )

    if int(
        probabilities.shape[1]
    ) <= 0:
        raise ValueError(
            "probabilities head dimension must be strictly positive."
        )

    if probabilities.device != masks.device:
        raise ValueError(
            "probabilities and masks must share one device."
        )

    if not bool(
        torch.isfinite(
            probabilities
        ).all().item()
    ):
        raise ValueError(
            "probabilities must contain only finite values."
        )

    if bool(
        torch.any(
            probabilities < 0
        ).item()
    ):
        raise ValueError(
            "probabilities must be nonnegative."
        )


def _require_attention_output_tensor(
    values: torch.Tensor,
    *,
    masks: "TransformerAttentionMasks",
) -> None:
    if not isinstance(
        values,
        torch.Tensor,
    ):
        raise TypeError(
            "values must be a tensor."
        )

    if values.ndim != 3:
        raise ValueError(
            "values must have shape [M, T, F]; "
            f"observed {tuple(values.shape)}."
        )

    if values.is_meta:
        raise ValueError(
            "values cannot reside on the meta device."
        )

    if values.layout != torch.strided:
        raise ValueError(
            "values must use strided tensor layout."
        )

    _require_supported_dtype(
        "values dtype",
        values.dtype,
    )

    if tuple(
        values.shape[:2]
    ) != (
        masks.nonempty_node_count,
        masks.sequence_length,
    ):
        raise ValueError(
            "values dimensions [M, T] must match masks; "
            f"expected {(masks.nonempty_node_count, masks.sequence_length)}, "
            f"observed {tuple(values.shape[:2])}."
        )

    if int(
        values.shape[2]
    ) <= 0:
        raise ValueError(
            "values feature dimension must be strictly positive."
        )

    if values.device != masks.device:
        raise ValueError(
            "values and masks must share one device."
        )

    if not bool(
        torch.isfinite(
            values
        ).all().item()
    ):
        raise ValueError(
            "values must contain only finite values before query masking."
        )


def _require_attention_logits(
    logits: torch.Tensor,
    *,
    masks: "TransformerAttentionMasks",
) -> None:
    if not isinstance(
        logits,
        torch.Tensor,
    ):
        raise TypeError(
            "logits must be a tensor."
        )

    if logits.ndim != 4:
        raise ValueError(
            "logits must have shape [M, heads, T, T]; "
            f"observed {tuple(logits.shape)}."
        )

    if logits.is_meta:
        raise ValueError(
            "logits cannot reside on the meta device."
        )

    if logits.layout != torch.strided:
        raise ValueError(
            "logits must use strided tensor layout."
        )

    _require_supported_dtype(
        "logits dtype",
        logits.dtype,
    )

    if int(
        logits.shape[0]
    ) != masks.nonempty_node_count or tuple(
        logits.shape[2:]
    ) != (
        masks.sequence_length,
        masks.sequence_length,
    ):
        raise ValueError(
            "logits must align with masks [M, heads, T, T]."
        )

    if int(
        logits.shape[1]
    ) <= 0:
        raise ValueError(
            "logits head dimension must be strictly positive."
        )

    if logits.device != masks.device:
        raise ValueError(
            "logits and masks must share one device."
        )

    if not bool(
        torch.isfinite(
            logits
        ).all().item()
    ):
        raise FloatingPointError(
            "Raw attention logits must be finite before masking."
        )


def _validate_relative_position_bias(
    relative_position_bias: torch.Tensor,
    *,
    nonempty_node_count: int,
    num_heads: int,
    sequence_length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(
        relative_position_bias,
        torch.Tensor,
    ):
        raise TypeError(
            "relative_position_bias must be a tensor."
        )

    if relative_position_bias.ndim != 4:
        raise ValueError(
            "relative_position_bias must have shape [1, heads, T, T]; "
            f"observed {tuple(relative_position_bias.shape)}."
        )

    expected_shape = (
        1,
        num_heads,
        sequence_length,
        sequence_length,
    )

    if tuple(
        relative_position_bias.shape
    ) != expected_shape:
        raise ValueError(
            "relative_position_bias has incompatible shape; "
            f"expected {expected_shape}, observed "
            f"{tuple(relative_position_bias.shape)}."
        )

    if relative_position_bias.dtype != dtype:
        raise ValueError(
            "relative_position_bias and attention values must share one "
            f"dtype; observed {relative_position_bias.dtype} and {dtype}."
        )

    if relative_position_bias.device != device:
        raise ValueError(
            "relative_position_bias and masks must share one device."
        )

    if relative_position_bias.is_meta:
        raise ValueError(
            "relative_position_bias cannot reside on the meta device."
        )

    if relative_position_bias.layout != torch.strided:
        raise ValueError(
            "relative_position_bias must use strided tensor layout."
        )

    if not bool(
        torch.isfinite(
            relative_position_bias
        ).all().item()
    ):
        raise FloatingPointError(
            "relative_position_bias must contain only finite values."
        )

    return relative_position_bias.expand(
        nonempty_node_count,
        num_heads,
        sequence_length,
        sequence_length,
    )


# =============================================================================
# Immutable mask bundle
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerAttentionMasks:
    """
    Canonical primitive and semantic attention masks.

    Tensor axis conventions:

    - ``key_validity``: ``[M, T]``
    - ``query_validity``: ``[M, T]``
    - ``direction_visibility``: ``[T, T]``
    - ``primitive_allowed``: ``[M, T, T]``
    - ``semantic_allowed``: ``[M, T, T]``
    """

    key_validity: torch.Tensor
    query_validity: torch.Tensor
    direction_visibility: torch.Tensor
    primitive_allowed: torch.Tensor
    semantic_allowed: torch.Tensor

    attention_direction: (
        TransformerAttentionDirection
        | str
    )

    def __post_init__(
        self,
    ) -> None:
        key_validity = _clone_bool_tensor(
            "key_validity",
            self.key_validity,
            ndim=2,
        )
        query_validity = _clone_bool_tensor(
            "query_validity",
            self.query_validity,
            ndim=2,
        )
        direction_visibility = _clone_bool_tensor(
            "direction_visibility",
            self.direction_visibility,
            ndim=2,
        )
        primitive_allowed = _clone_bool_tensor(
            "primitive_allowed",
            self.primitive_allowed,
            ndim=3,
        )
        semantic_allowed = _clone_bool_tensor(
            "semantic_allowed",
            self.semantic_allowed,
            ndim=3,
        )

        _require_shared_device(
            {
                "key_validity": key_validity,
                "query_validity": query_validity,
                "direction_visibility": direction_visibility,
                "primitive_allowed": primitive_allowed,
                "semantic_allowed": semantic_allowed,
            }
        )

        attention_direction = _normalize_direction(
            self.attention_direction
        )

        if key_validity.shape != query_validity.shape:
            raise ValueError(
                "key_validity and query_validity must share shape [M, T]."
            )

        nonempty_node_count = int(
            key_validity.shape[0]
        )
        sequence_length = int(
            key_validity.shape[1]
        )

        _require_positive_int(
            "sequence_length",
            sequence_length,
        )

        if tuple(
            direction_visibility.shape
        ) != (
            sequence_length,
            sequence_length,
        ):
            raise ValueError(
                "direction_visibility must have shape [T, T]."
            )

        expected_pair_shape = (
            nonempty_node_count,
            sequence_length,
            sequence_length,
        )

        if tuple(
            primitive_allowed.shape
        ) != expected_pair_shape:
            raise ValueError(
                "primitive_allowed must have shape [M, T, T]."
            )

        if tuple(
            semantic_allowed.shape
        ) != expected_pair_shape:
            raise ValueError(
                "semantic_allowed must have shape [M, T, T]."
            )

        if not torch.equal(
            key_validity,
            query_validity,
        ):
            raise ValueError(
                "Self-attention key and query validity must derive from the "
                "same canonical timestep mask."
            )

        if nonempty_node_count > 0:
            lengths = key_validity.sum(
                dim=1
            )

            if bool(
                torch.any(
                    lengths <= 0
                ).item()
            ):
                raise ValueError(
                    "Every represented Transformer row must contain at least "
                    "one valid timestep."
                )

            expected_prefix = (
                torch.arange(
                    sequence_length,
                    dtype=torch.long,
                    device=key_validity.device,
                ).unsqueeze(0)
                < lengths.unsqueeze(1)
            )

            if not torch.equal(
                key_validity,
                expected_prefix,
            ):
                raise ValueError(
                    "Self-attention validity must be a canonical "
                    "right-padded valid prefix."
                )

        expected_direction = _expected_direction_visibility(
            sequence_length,
            attention_direction=attention_direction,
            device=key_validity.device,
        )

        if not torch.equal(
            direction_visibility,
            expected_direction,
        ):
            raise ValueError(
                "direction_visibility does not match attention_direction."
            )

        expected_primitive = (
            key_validity.unsqueeze(
                1
            )
            & direction_visibility.unsqueeze(
                0
            )
        )

        if not torch.equal(
            primitive_allowed,
            expected_primitive,
        ):
            raise ValueError(
                "primitive_allowed must equal valid-key allowance combined "
                "with direction visibility and must not include query "
                "validity."
            )

        expected_semantic = (
            expected_primitive
            & query_validity.unsqueeze(
                2
            )
        )

        if not torch.equal(
            semantic_allowed,
            expected_semantic,
        ):
            raise ValueError(
                "semantic_allowed must equal primitive_allowed combined with "
                "query validity."
            )

        if nonempty_node_count > 0:
            primitive_row_has_key = primitive_allowed.any(
                dim=-1
            )

            if not bool(
                primitive_row_has_key.all().item()
            ):
                raise ValueError(
                    "Every primitive attention query row must retain at "
                    "least one allowed key."
                )

            valid_semantic_rows = semantic_allowed.any(
                dim=-1
            )

            if not torch.equal(
                valid_semantic_rows,
                query_validity,
            ):
                raise ValueError(
                    "Semantic attention rows must exist exactly for valid "
                    "queries."
                )

        object.__setattr__(
            self,
            "key_validity",
            key_validity,
        )
        object.__setattr__(
            self,
            "query_validity",
            query_validity,
        )
        object.__setattr__(
            self,
            "direction_visibility",
            direction_visibility,
        )
        object.__setattr__(
            self,
            "primitive_allowed",
            primitive_allowed,
        )
        object.__setattr__(
            self,
            "semantic_allowed",
            semantic_allowed,
        )
        object.__setattr__(
            self,
            "attention_direction",
            attention_direction,
        )

    @property
    def nonempty_node_count(
        self,
    ) -> int:
        return int(
            self.key_validity.shape[0]
        )

    @property
    def sequence_length(
        self,
    ) -> int:
        return int(
            self.key_validity.shape[1]
        )

    @property
    def device(
        self,
    ) -> torch.device:
        return self.key_validity.device

    @property
    def valid_query_count(
        self,
    ) -> int:
        return int(
            self.query_validity.sum().item()
        )

    @property
    def valid_key_count(
        self,
    ) -> int:
        return int(
            self.key_validity.sum().item()
        )

    @property
    def has_fully_masked_primitive_rows(
        self,
    ) -> bool:
        if self.nonempty_node_count == 0:
            return False

        return bool(
            torch.any(
                ~self
                .primitive_allowed
                .any(
                    dim=-1
                )
            ).item()
        )

    @property
    def is_causal(
        self,
    ) -> bool:
        return (
            self.attention_direction
            == TransformerAttentionDirection.CAUSAL
        )

    def primitive_kernel_mask(
        self,
    ) -> torch.Tensor:
        """
        Return Boolean SDPA mask ``[M, 1, T, T]`` with ``True=allowed``.
        """

        return self.primitive_allowed.unsqueeze(
            1
        )

    def semantic_trace_mask(
        self,
    ) -> torch.Tensor:
        """Return source-canonical trace mask ``[M, 1, T, T]``."""

        return self.semantic_allowed.unsqueeze(
            1
        )

    def replace(
        self,
        **changes: object,
    ) -> Self:
        return dataclass_replace(
            self,
            **changes,
        )


# =============================================================================
# Direction and mask construction
# =============================================================================


def transformer_attention_direction_from_causality(
    causal_attention: bool,
) -> TransformerAttentionDirection:
    """Resolve the frozen direction vocabulary from config causality."""

    _require_boolean(
        "causal_attention",
        causal_attention,
    )

    if causal_attention:
        return TransformerAttentionDirection.CAUSAL

    return TransformerAttentionDirection.BIDIRECTIONAL


def build_transformer_direction_visibility(
    sequence_length: int,
    *,
    attention_direction: (
        TransformerAttentionDirection
        | str
    ),
    device: torch.device | str,
) -> torch.Tensor:
    """Build direction-only visibility ``[T, T]`` with ``True=allowed``."""

    normalized_direction = _normalize_direction(
        attention_direction
    )

    try:
        normalized_device = torch.device(
            device
        )
    except (
        TypeError,
        RuntimeError,
    ) as error:
        raise TypeError(
            "device must be a valid torch device."
        ) from error

    if normalized_device.type == "meta":
        raise ValueError(
            "device cannot be the meta device."
        )

    return _expected_direction_visibility(
        sequence_length,
        attention_direction=normalized_direction,
        device=normalized_device,
    )


def build_transformer_attention_masks(
    batch: _CanonicalTransformerBatch,
    *,
    attention_direction: (
        TransformerAttentionDirection
        | str
    ),
) -> TransformerAttentionMasks:
    """Build primitive and semantic masks for one canonical batch."""

    if not isinstance(
        batch,
        _CanonicalTransformerBatch,
    ):
        raise TypeError(
            "batch must be a _CanonicalTransformerBatch."
        )

    direction = _normalize_direction(
        attention_direction
    )

    key_validity = batch.timestep_mask
    query_validity = batch.timestep_mask

    direction_visibility = (
        build_transformer_direction_visibility(
            batch.sequence_length,
            attention_direction=direction,
            device=batch.device,
        )
    )

    primitive_allowed = (
        key_validity.unsqueeze(
            1
        )
        & direction_visibility.unsqueeze(
            0
        )
    )

    semantic_allowed = (
        primitive_allowed
        & query_validity.unsqueeze(
            2
        )
    )

    return TransformerAttentionMasks(
        key_validity=key_validity,
        query_validity=query_validity,
        direction_visibility=direction_visibility,
        primitive_allowed=primitive_allowed,
        semantic_allowed=semantic_allowed,
        attention_direction=direction,
    )


def build_transformer_attention_masks_from_config(
    batch: _CanonicalTransformerBatch,
    config: TransformerSequenceEncoderConfig,
) -> TransformerAttentionMasks:
    """Build canonical attention masks from Transformer configuration."""

    if not isinstance(
        config,
        TransformerSequenceEncoderConfig,
    ):
        raise TypeError(
            "config must be a TransformerSequenceEncoderConfig."
        )

    direction = (
        transformer_attention_direction_from_causality(
            config.causal_attention
        )
    )

    return build_transformer_attention_masks(
        batch,
        attention_direction=direction,
    )


# =============================================================================
# Numerical-kernel masks
# =============================================================================


def build_transformer_attention_kernel_mask(
    masks: TransformerAttentionMasks,
    *,
    num_heads: int,
    dtype: torch.dtype,
    relative_position_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Build the SDPA-compatible primitive kernel mask.

    Without relative bias, returns Boolean ``[M, 1, T, T]``.
    With relative bias, returns floating ``[M, heads, T, T]`` containing
    finite bias values at allowed entries and ``-inf`` elsewhere.
    """

    if not isinstance(
        masks,
        TransformerAttentionMasks,
    ):
        raise TypeError(
            "masks must be TransformerAttentionMasks."
        )

    _require_positive_int(
        "num_heads",
        num_heads,
    )
    _require_supported_dtype(
        "dtype",
        dtype,
    )

    if relative_position_bias is None:
        return masks.primitive_kernel_mask()

    expanded_bias = _validate_relative_position_bias(
        relative_position_bias,
        nonempty_node_count=masks.nonempty_node_count,
        num_heads=num_heads,
        sequence_length=masks.sequence_length,
        dtype=dtype,
        device=masks.device,
    )

    allowed = (
        masks
        .primitive_allowed
        .unsqueeze(
            1
        )
        .expand(
            masks.nonempty_node_count,
            num_heads,
            masks.sequence_length,
            masks.sequence_length,
        )
    )

    additive_mask = torch.where(
        allowed,
        expanded_bias,
        torch.full_like(
            expanded_bias,
            TRANSFORMER_KERNEL_FORBIDDEN_LOGIT_VALUE,
        ),
    )

    allowed_values = additive_mask.masked_select(
        allowed
    )

    if not bool(
        torch.isfinite(
            allowed_values
        ).all().item()
    ):
        raise FloatingPointError(
            "Allowed additive attention-mask entries must remain finite."
        )

    forbidden_values = additive_mask.masked_select(
        ~allowed
    )

    if forbidden_values.numel() > 0:
        if not bool(
            torch.isneginf(
                forbidden_values
            ).all().item()
        ):
            raise RuntimeError(
                "Forbidden additive attention-mask entries must be "
                "negative infinity."
            )

    return additive_mask


def mask_transformer_attention_logits(
    logits: torch.Tensor,
    masks: TransformerAttentionMasks,
    *,
    relative_position_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Add optional relative bias and apply primitive allowance to manual logits.

    Returned invalid entries are ``-inf``. Primitive padded-query rows remain
    numerically safe because query validity is intentionally excluded here.
    """

    if not isinstance(
        masks,
        TransformerAttentionMasks,
    ):
        raise TypeError(
            "masks must be TransformerAttentionMasks."
        )

    _require_attention_logits(
        logits,
        masks=masks,
    )

    num_heads = int(
        logits.shape[1]
    )

    if relative_position_bias is None:
        biased_logits = logits
    else:
        expanded_bias = _validate_relative_position_bias(
            relative_position_bias,
            nonempty_node_count=masks.nonempty_node_count,
            num_heads=num_heads,
            sequence_length=masks.sequence_length,
            dtype=logits.dtype,
            device=logits.device,
        )
        biased_logits = (
            logits
            + expanded_bias
        )

        if not bool(
            torch.isfinite(
                biased_logits
            ).all().item()
        ):
            raise FloatingPointError(
                "Attention logits became non-finite after relative-position "
                "bias addition."
            )

    allowed = (
        masks
        .primitive_allowed
        .unsqueeze(
            1
        )
    )

    masked_logits = biased_logits.masked_fill(
        ~allowed,
        TRANSFORMER_KERNEL_FORBIDDEN_LOGIT_VALUE,
    )

    expanded_allowed = allowed.expand(
        masks.nonempty_node_count,
        num_heads,
        masks.sequence_length,
        masks.sequence_length,
    )

    finite_entries = masked_logits.masked_select(
        expanded_allowed
    )

    if not bool(
        torch.isfinite(
            finite_entries
        ).all().item()
    ):
        raise FloatingPointError(
            "Allowed masked attention logits must remain finite."
        )

    if masks.nonempty_node_count > 0:
        if bool(
            torch.any(
                torch.isneginf(
                    masked_logits
                ).all(
                    dim=-1
                )
            ).item()
        ):
            raise RuntimeError(
                "Primitive attention masking produced a fully masked row."
            )

    return masked_logits


# =============================================================================
# Semantic probability and output restoration
# =============================================================================


def apply_transformer_attention_probability_semantics(
    probabilities: torch.Tensor,
    masks: TransformerAttentionMasks,
    *,
    atol: float = TRANSFORMER_ATTENTION_VALIDATION_ATOL,
) -> torch.Tensor:
    """
    Validate primitive softmax output and zero semantically invalid entries.

    Valid query rows must remain normalized. Padded query rows become exact
    zero without introducing fake normalized attention distributions.
    """

    if not isinstance(
        masks,
        TransformerAttentionMasks,
    ):
        raise TypeError(
            "masks must be TransformerAttentionMasks."
        )

    if (
        isinstance(
            atol,
            bool,
        )
        or not isinstance(
            atol,
            (
                int,
                float,
            ),
        )
    ):
        raise TypeError(
            "atol must be numeric."
        )

    tolerance = float(
        atol
    )

    if not torch.isfinite(
        torch.tensor(
            tolerance
        )
    ).item() or tolerance < 0.0:
        raise ValueError(
            "atol must be finite and nonnegative."
        )

    _require_probability_tensor(
        probabilities,
        masks=masks,
    )

    num_heads = int(
        probabilities.shape[1]
    )

    primitive_allowed = (
        masks
        .primitive_allowed
        .unsqueeze(
            1
        )
        .expand(
            masks.nonempty_node_count,
            num_heads,
            masks.sequence_length,
            masks.sequence_length,
        )
    )

    primitive_forbidden_values = probabilities.masked_select(
        ~primitive_allowed
    )

    if primitive_forbidden_values.numel() > 0:
        if not torch.equal(
            primitive_forbidden_values,
            torch.zeros_like(
                primitive_forbidden_values
            ),
        ):
            raise ValueError(
                "Attention probabilities at primitive-forbidden entries "
                "must be exactly zero."
            )

    semantic_allowed = (
        masks
        .semantic_allowed
        .unsqueeze(
            1
        )
        .expand_as(
            probabilities
        )
    )

    semantic_probabilities = torch.where(
        semantic_allowed,
        probabilities,
        torch.zeros_like(
            probabilities
        ),
    )

    valid_rows = (
        masks
        .query_validity
        .unsqueeze(
            1
        )
        .expand(
            masks.nonempty_node_count,
            num_heads,
            masks.sequence_length,
        )
    )

    row_sums = semantic_probabilities.sum(
        dim=-1
    )

    if valid_rows.any():
        expected_ones = torch.ones_like(
            row_sums[
                valid_rows
            ]
        )

        if not torch.allclose(
            row_sums[
                valid_rows
            ],
            expected_ones,
            rtol=0.0,
            atol=tolerance,
        ):
            maximum_error = float(
                torch.max(
                    torch.abs(
                        row_sums[
                            valid_rows
                        ]
                        - expected_ones
                    )
                ).item()
            )
            raise ValueError(
                "Valid semantic attention-probability rows must sum to one; "
                f"maximum absolute error {maximum_error}."
            )

    invalid_rows = ~valid_rows

    if invalid_rows.any():
        invalid_row_values = semantic_probabilities[
            invalid_rows
        ]

        if not torch.equal(
            invalid_row_values,
            torch.zeros_like(
                invalid_row_values
            ),
        ):
            raise RuntimeError(
                "Padded query probability rows must be exactly zero."
            )

    return semantic_probabilities


def zero_transformer_invalid_query_outputs(
    values: torch.Tensor,
    masks: TransformerAttentionMasks,
) -> torch.Tensor:
    """Restore exact-zero output vectors for padded canonical queries."""

    if not isinstance(
        masks,
        TransformerAttentionMasks,
    ):
        raise TypeError(
            "masks must be TransformerAttentionMasks."
        )

    _require_attention_output_tensor(
        values,
        masks=masks,
    )

    zeroed = torch.where(
        masks
        .query_validity
        .unsqueeze(
            -1
        ),
        values,
        torch.zeros_like(
            values
        ),
    )

    padded_values = zeroed.masked_select(
        (~masks.query_validity)
        .unsqueeze(
            -1
        )
        .expand_as(
            zeroed
        )
    )

    if padded_values.numel() > 0:
        if not torch.equal(
            padded_values,
            torch.zeros_like(
                padded_values
            ),
        ):
            raise RuntimeError(
                "Padded query outputs must be exactly zero."
            )

    return zeroed


# Compact aliases for local implementation code.
TransformerSelfAttentionMasks = TransformerAttentionMasks
build_attention_masks = build_transformer_attention_masks
build_attention_kernel_mask = (
    build_transformer_attention_kernel_mask
)
mask_attention_logits = mask_transformer_attention_logits
apply_attention_probability_semantics = (
    apply_transformer_attention_probability_semantics
)
zero_invalid_query_outputs = (
    zero_transformer_invalid_query_outputs
)


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "TRANSFORMER_MASKING_IMPLEMENTATION_VERSION",
    "TRANSFORMER_MASK_POLARITY",
    "TRANSFORMER_PRIMITIVE_MASK_POLICY",
    "TRANSFORMER_SEMANTIC_MASK_POLICY",
    "TRANSFORMER_CAUSAL_VISIBILITY_POLICY",
    "TRANSFORMER_BIDIRECTIONAL_VISIBILITY_POLICY",
    "TRANSFORMER_FULLY_MASKED_PRIMITIVE_ROW_POLICY",
    "TRANSFORMER_KERNEL_BOOLEAN_MASK_SHAPE",
    "TRANSFORMER_KERNEL_ADDITIVE_MASK_SHAPE",
    "TRANSFORMER_KERNEL_FORBIDDEN_LOGIT_VALUE",
    "TRANSFORMER_PADDING_QUERY_OUTPUT_POLICY",
    "TRANSFORMER_MASKING_SCIENTIFIC_INTERPRETATION",

    # Runtime contract.
    "TransformerAttentionMasks",
    "TransformerSelfAttentionMasks",

    # Direction and mask construction.
    "transformer_attention_direction_from_causality",
    "build_transformer_direction_visibility",
    "build_transformer_attention_masks",
    "build_transformer_attention_masks_from_config",

    # Numerical-kernel helpers.
    "build_transformer_attention_kernel_mask",
    "mask_transformer_attention_logits",

    # Semantic probability and output restoration.
    "apply_transformer_attention_probability_semantics",
    "zero_transformer_invalid_query_outputs",

    # Compact aliases.
    "build_attention_masks",
    "build_attention_kernel_mask",
    "mask_attention_logits",
    "apply_attention_probability_semantics",
    "zero_invalid_query_outputs",
)
