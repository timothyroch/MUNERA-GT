"""
Positional representations for Phase 7 temporal Transformer encoders.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    positional_encoding.py

Implemented policies
--------------------
``none``
    Preserves the adapted canonical input and produces no attention bias.

``sinusoidal``
    Adds deterministic sinusoidal vectors derived from canonical logical
    sequence indices ``0, 1, ..., T - 1``.

``learned``
    Adds one learned vector per canonical logical sequence index. The
    configured ``max_sequence_length`` bounds valid history lengths rather
    than the padded storage dimension by itself.

``learned_relative``
    Produces a learned per-head attention-logit bias from relative logical
    displacement:

        displacement = query_index - key_index

    Displacements are symmetrically clamped to the supported range
    ``[-R, R]`` where ``R = max_sequence_length - 1``.

``relative_time_mlp``
    Remains a recognized configuration vocabulary value but is intentionally
    not implemented in Phase 7. Constructing it raises ``NotImplementedError``.

Canonical-time boundary
-----------------------
All implemented positions use canonical logical sequence order. They do not
use:

- original padded-array offsets;
- absolute dates;
- calendar units;
- elapsed-time gaps;
- staleness;
- temporal-coordinate tensors.

Left- and right-padded source histories must therefore be canonicalized before
this module is called.

Padding boundary
----------------
Position-enriched values are exactly zero at padded timesteps. Input padding is
validated before any positional operation, and output padding is re-zeroed
with ``torch.where`` after addition.

Learned relative bias is not itself masked here. The masking module remains
responsible for key validity, direction visibility, and the complete primitive
attention mask.

Numerical boundary
------------------
Phase 7 initially supports ``torch.float32`` and ``torch.float64``. Learned
position parameters must share dtype and device with the values or attention
logits that consume them. Full intermediate tensors are checked for finiteness
before masking can hide invalid values.

Interpretation
--------------
These representations encode sequence order for model computation. They do
not establish calendar-time meaning, causal influence, mechanistic
importance, or explanation faithfulness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Final

import torch
from torch import nn

from ..config import (
    TransformerPositionalEncodingKind,
    TransformerSequenceEncoderConfig,
)
from .input_adapter import (
    TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE,
    TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES,
)
from .schemas import _CanonicalTransformerBatch
from .sequence_layout import (
    canonical_transformer_logical_positions,
)


# =============================================================================
# Module identity and frozen policies
# =============================================================================


TRANSFORMER_POSITIONAL_ENCODING_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_POSITIONAL_ENCODING_INPUT_STAGE: Final[str] = (
    TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE
)

TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE: Final[str] = (
    "canonical_position_enriched"
)

TRANSFORMER_POSITIONAL_ENCODING_PADDING_POLICY: Final[str] = (
    "exact_zero_after_position_application"
)

TRANSFORMER_POSITIONAL_ENCODING_INDEX_POLICY: Final[str] = (
    "canonical_zero_based_logical_sequence_index"
)

TRANSFORMER_SINUSOIDAL_FORMULA_VERSION: Final[str] = (
    "vaswani_sine_cosine_base_10000_v1"
)

TRANSFORMER_SINUSOIDAL_BASE: Final[float] = 10_000.0

TRANSFORMER_LEARNED_ABSOLUTE_POSITION_POLICY: Final[str] = (
    "learned_absolute_logical_sequence_index_v1"
)

TRANSFORMER_LEARNED_RELATIVE_POSITION_POLICY: Final[str] = (
    "learned_relative_logical_displacement_v1"
)

TRANSFORMER_RELATIVE_DISPLACEMENT_SIGN: Final[str] = "query_minus_key"

TRANSFORMER_RELATIVE_CLIPPING_POLICY: Final[str] = "symmetric_clamp"

TRANSFORMER_RELATIVE_PARAMETERIZATION: Final[str] = (
    "per_head_attention_logit_bias"
)

TRANSFORMER_POSITIONAL_ENCODING_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "logical_sequence_order_representation_not_calendar_time_or_causal_effect"
)


# =============================================================================
# Validation helpers
# =============================================================================


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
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
    if not isinstance(value, bool):
        raise TypeError(
            f"{name} must be a Boolean."
        )


def _require_supported_dtype(
    name: str,
    dtype: torch.dtype,
) -> None:
    if not isinstance(dtype, torch.dtype):
        raise TypeError(
            f"{name} must be a torch.dtype."
        )

    if dtype not in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES:
        supported = tuple(
            str(value)
            for value in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES
        )
        raise ValueError(
            f"{name} must use a Phase 7 supported dtype; "
            f"expected one of {supported}, observed {dtype}."
        )


def _require_device(
    name: str,
    device: torch.device | str,
) -> torch.device:
    try:
        normalized = torch.device(
            device
        )
    except (
        TypeError,
        RuntimeError,
    ) as error:
        raise TypeError(
            f"{name} must be a valid torch device."
        ) from error

    if normalized.type == "meta":
        raise ValueError(
            f"{name} cannot be the meta device."
        )

    return normalized


def _require_position_values(
    values: torch.Tensor,
    *,
    model_dim: int,
) -> None:
    if not isinstance(values, torch.Tensor):
        raise TypeError(
            "values must be a tensor."
        )

    if values.ndim != 3:
        raise ValueError(
            "values must have shape [M, T, model_dim]; "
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

    if int(values.shape[1]) <= 0:
        raise ValueError(
            "values temporal dimension T must be strictly positive."
        )

    if int(values.shape[2]) != model_dim:
        raise ValueError(
            "values final dimension must match model_dim; "
            f"expected {model_dim}, observed {int(values.shape[2])}."
        )

    if not bool(
        torch.isfinite(
            values
        ).all().item()
    ):
        raise ValueError(
            "values must contain only finite values."
        )


def _require_timestep_mask(
    timestep_mask: torch.Tensor,
    *,
    expected_shape: tuple[int, int],
    device: torch.device,
) -> None:
    if not isinstance(timestep_mask, torch.Tensor):
        raise TypeError(
            "timestep_mask must be a tensor."
        )

    if timestep_mask.ndim != 2:
        raise ValueError(
            "timestep_mask must have shape [M, T]; "
            f"observed {tuple(timestep_mask.shape)}."
        )

    if timestep_mask.dtype != torch.bool:
        raise ValueError(
            "timestep_mask must use torch.bool."
        )

    if tuple(timestep_mask.shape) != expected_shape:
        raise ValueError(
            "timestep_mask must match values dimensions [M, T]; "
            f"expected {expected_shape}, observed "
            f"{tuple(timestep_mask.shape)}."
        )

    if timestep_mask.device != device:
        raise ValueError(
            "values and timestep_mask must share one device."
        )


def _require_lengths(
    lengths: torch.Tensor,
    *,
    expected_count: int,
    sequence_length: int,
    device: torch.device,
) -> None:
    if not isinstance(lengths, torch.Tensor):
        raise TypeError(
            "lengths must be a tensor."
        )

    if lengths.ndim != 1:
        raise ValueError(
            "lengths must have shape [M]."
        )

    if lengths.dtype != torch.long:
        raise ValueError(
            "lengths must use torch.long."
        )

    if int(lengths.numel()) != expected_count:
        raise ValueError(
            "lengths must contain one value per canonical row."
        )

    if lengths.device != device:
        raise ValueError(
            "values and lengths must share one device."
        )

    if lengths.numel() == 0:
        return

    if bool(
        torch.any(
            lengths <= 0
        ).item()
    ):
        raise ValueError(
            "Every represented canonical row must have positive length."
        )

    if bool(
        torch.any(
            lengths > sequence_length
        ).item()
    ):
        raise ValueError(
            "Canonical lengths cannot exceed storage sequence length."
        )


def _require_valid_prefix_mask(
    timestep_mask: torch.Tensor,
    lengths: torch.Tensor,
) -> None:
    sequence_length = int(
        timestep_mask.shape[1]
    )

    expected = (
        torch.arange(
            sequence_length,
            dtype=torch.long,
            device=timestep_mask.device,
        ).unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    if not torch.equal(
        timestep_mask,
        expected,
    ):
        raise ValueError(
            "timestep_mask must be the canonical right-padded valid-prefix "
            "mask derived from lengths."
        )


def _require_exact_zero_padding(
    name: str,
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> None:
    padded = values.masked_select(
        (~timestep_mask)
        .unsqueeze(-1)
        .expand_as(values)
    )

    if padded.numel() == 0:
        return

    if not torch.equal(
        padded,
        torch.zeros_like(
            padded
        ),
    ):
        raise ValueError(
            f"{name} must be exactly zero at padded timesteps."
        )


def _validate_position_inputs(
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
    lengths: torch.Tensor,
    *,
    model_dim: int,
) -> None:
    _require_position_values(
        values,
        model_dim=model_dim,
    )

    node_count = int(
        values.shape[0]
    )
    sequence_length = int(
        values.shape[1]
    )

    _require_timestep_mask(
        timestep_mask,
        expected_shape=(
            node_count,
            sequence_length,
        ),
        device=values.device,
    )
    _require_lengths(
        lengths,
        expected_count=node_count,
        sequence_length=sequence_length,
        device=values.device,
    )
    _require_valid_prefix_mask(
        timestep_mask,
        lengths,
    )
    _require_exact_zero_padding(
        "Position-module input values",
        values,
        timestep_mask,
    )


def _max_valid_length(
    lengths: torch.Tensor,
) -> int:
    if lengths.numel() == 0:
        return 0

    return int(
        lengths.max().item()
    )


def _zero_padding(
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> torch.Tensor:
    return torch.where(
        timestep_mask.unsqueeze(-1),
        values,
        torch.zeros_like(
            values
        ),
    )


def _validate_positioned_values(
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    model_dim: int,
) -> None:
    _require_position_values(
        values,
        model_dim=model_dim,
    )

    if not bool(
        torch.isfinite(
            values
        ).all().item()
    ):
        raise FloatingPointError(
            "Positional encoding produced non-finite values."
        )

    _require_exact_zero_padding(
        "Position-enriched values",
        values,
        timestep_mask,
    )


def _module_parameter_reference(
    module: nn.Module,
) -> torch.Tensor | None:
    parameter = next(
        module.parameters(),
        None,
    )

    return parameter


def _validate_parameter_tensor(
    name: str,
    parameter: torch.Tensor,
    *,
    expected_shape: tuple[int, ...],
) -> None:
    if tuple(
        parameter.shape
    ) != expected_shape:
        raise RuntimeError(
            f"{name} has unexpected shape; expected {expected_shape}, "
            f"observed {tuple(parameter.shape)}."
        )

    _require_supported_dtype(
        f"{name} dtype",
        parameter.dtype,
    )

    if parameter.is_meta:
        raise ValueError(
            f"{name} cannot reside on the meta device."
        )

    if not bool(
        torch.isfinite(
            parameter
        ).all().item()
    ):
        raise FloatingPointError(
            f"{name} contains non-finite values."
        )


def _validate_parameter_compatibility(
    module: nn.Module,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    reference = _module_parameter_reference(
        module
    )

    if reference is None:
        return

    if reference.dtype != dtype:
        raise ValueError(
            "Position parameters and consuming values must share one dtype; "
            f"observed parameter dtype {reference.dtype} and value dtype "
            f"{dtype}."
        )

    if reference.device != device:
        raise ValueError(
            "Position parameters and consuming values must share one device; "
            f"observed parameter device {reference.device} and value device "
            f"{device}."
        )


def _validate_config_object(
    config: TransformerSequenceEncoderConfig,
) -> None:
    if not isinstance(
        config,
        TransformerSequenceEncoderConfig,
    ):
        raise TypeError(
            "config must be a TransformerSequenceEncoderConfig."
        )


# =============================================================================
# Abstract position-module contract
# =============================================================================


class TransformerPositionEncoding(nn.Module, ABC):
    """
    Base contract for additive input positions or attention-logit bias.

    Exactly one of ``adds_to_inputs`` and ``adds_to_attention_logits`` may be
    true for implemented non-identity policies.
    """

    position_policy: TransformerPositionalEncodingKind
    model_dim: int
    num_heads: int
    max_sequence_length: int | None
    adds_to_inputs: bool
    adds_to_attention_logits: bool

    def __init__(
        self,
        *,
        position_policy: TransformerPositionalEncodingKind,
        model_dim: int,
        num_heads: int,
        max_sequence_length: int | None,
        adds_to_inputs: bool,
        adds_to_attention_logits: bool,
    ) -> None:
        super().__init__()

        if not isinstance(
            position_policy,
            TransformerPositionalEncodingKind,
        ):
            raise TypeError(
                "position_policy must be a "
                "TransformerPositionalEncodingKind."
            )

        _require_positive_int(
            "model_dim",
            model_dim,
        )
        _require_positive_int(
            "num_heads",
            num_heads,
        )
        _require_boolean(
            "adds_to_inputs",
            adds_to_inputs,
        )
        _require_boolean(
            "adds_to_attention_logits",
            adds_to_attention_logits,
        )

        if (
            adds_to_inputs
            and adds_to_attention_logits
        ):
            raise ValueError(
                "A Phase 7 position module cannot both add to inputs and "
                "attention logits."
            )

        if max_sequence_length is not None:
            _require_positive_int(
                "max_sequence_length",
                max_sequence_length,
            )

        self.position_policy = position_policy
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.max_sequence_length = max_sequence_length
        self.adds_to_inputs = adds_to_inputs
        self.adds_to_attention_logits = (
            adds_to_attention_logits
        )

    @property
    def max_relative_distance(
        self,
    ) -> int | None:
        if (
            self.position_policy
            != TransformerPositionalEncodingKind.LEARNED_RELATIVE
            or self.max_sequence_length is None
        ):
            return None

        return self.max_sequence_length - 1

    def validate_history_lengths(
        self,
        lengths: torch.Tensor,
    ) -> None:
        if self.max_sequence_length is None:
            return

        observed = _max_valid_length(
            lengths
        )

        if observed > self.max_sequence_length:
            raise ValueError(
                "Maximum valid history length exceeds the configured "
                "max_sequence_length; "
                f"observed {observed}, configured "
                f"{self.max_sequence_length}."
            )

    @abstractmethod
    def apply_to_inputs(
        self,
        values: torch.Tensor,
        timestep_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Return position-enriched canonical values ``[M, T, model_dim]``."""

    @abstractmethod
    def build_attention_bias(
        self,
        sequence_length: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Return optional bias ``[1, heads, T, T]`` for attention logits."""

    def position_batch(
        self,
        batch: _CanonicalTransformerBatch,
    ) -> _CanonicalTransformerBatch:
        """Apply this policy while preserving canonical layout metadata."""

        if not isinstance(
            batch,
            _CanonicalTransformerBatch,
        ):
            raise TypeError(
                "batch must be a _CanonicalTransformerBatch."
            )

        if (
            batch.value_stage
            != TRANSFORMER_POSITIONAL_ENCODING_INPUT_STAGE
        ):
            raise ValueError(
                "Position module requires value_stage="
                f"{TRANSFORMER_POSITIONAL_ENCODING_INPUT_STAGE!r}; "
                f"observed {batch.value_stage!r}."
            )

        if batch.feature_dim != self.model_dim:
            raise ValueError(
                "Canonical batch feature width must match model_dim; "
                f"expected {self.model_dim}, observed {batch.feature_dim}."
            )

        # This call anchors positional semantics to the canonical-layout
        # contract and validates the batch before any position operation.
        logical_positions = (
            canonical_transformer_logical_positions(
                batch
            )
        )

        if int(
            logical_positions.numel()
        ) != batch.sequence_length:
            raise RuntimeError(
                "Canonical logical-position helper returned an unexpected "
                "length."
            )

        positioned_values = self.apply_to_inputs(
            batch.values,
            batch.timestep_mask,
            batch.lengths,
        )

        return _CanonicalTransformerBatch(
            values=positioned_values,
            timestep_mask=batch.timestep_mask,
            lengths=batch.lengths,
            nonempty_node_indices=(
                batch.nonempty_node_indices
            ),
            canonical_to_source_positions=(
                batch.canonical_to_source_positions
            ),
            source_node_count=batch.source_node_count,
            original_padding_direction=(
                batch.original_padding_direction
            ),
            value_stage=(
                TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE
            ),
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"policy={self.position_policy.value!r}, "
            f"model_dim={self.model_dim}, "
            f"num_heads={self.num_heads}, "
            f"max_sequence_length={self.max_sequence_length}, "
            f"adds_to_inputs={self.adds_to_inputs}, "
            "adds_to_attention_logits="
            f"{self.adds_to_attention_logits}"
        )


# =============================================================================
# Identity policy
# =============================================================================


class NoTransformerPositionEncoding(
    TransformerPositionEncoding
):
    """Identity position policy with exact-zero padding enforcement."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
    ) -> None:
        super().__init__(
            position_policy=(
                TransformerPositionalEncodingKind.NONE
            ),
            model_dim=model_dim,
            num_heads=num_heads,
            max_sequence_length=None,
            adds_to_inputs=False,
            adds_to_attention_logits=False,
        )

    def apply_to_inputs(
        self,
        values: torch.Tensor,
        timestep_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        _validate_position_inputs(
            values,
            timestep_mask,
            lengths,
            model_dim=self.model_dim,
        )

        positioned = _zero_padding(
            values,
            timestep_mask,
        )

        _validate_positioned_values(
            positioned,
            timestep_mask,
            model_dim=self.model_dim,
        )
        return positioned

    def build_attention_bias(
        self,
        sequence_length: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        _require_positive_int(
            "sequence_length",
            sequence_length,
        )
        _require_device(
            "device",
            device,
        )
        _require_supported_dtype(
            "dtype",
            dtype,
        )
        return None


# =============================================================================
# Deterministic sinusoidal absolute logical positions
# =============================================================================


class SinusoidalAbsoluteSequenceIndexEncoding(
    TransformerPositionEncoding
):
    """Dynamic sinusoidal encoding of canonical logical sequence indices."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
    ) -> None:
        super().__init__(
            position_policy=(
                TransformerPositionalEncodingKind.SINUSOIDAL
            ),
            model_dim=model_dim,
            num_heads=num_heads,
            max_sequence_length=None,
            adds_to_inputs=True,
            adds_to_attention_logits=False,
        )

    def position_table(
        self,
        sequence_length: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build deterministic sinusoidal values ``[T, model_dim]``."""

        _require_positive_int(
            "sequence_length",
            sequence_length,
        )
        normalized_device = _require_device(
            "device",
            device,
        )
        _require_supported_dtype(
            "dtype",
            dtype,
        )

        positions = torch.arange(
            sequence_length,
            dtype=dtype,
            device=normalized_device,
        ).unsqueeze(
            1
        )

        even_dimensions = torch.arange(
            0,
            self.model_dim,
            2,
            dtype=dtype,
            device=normalized_device,
        )

        inverse_scales = torch.exp(
            (
                -math.log(
                    TRANSFORMER_SINUSOIDAL_BASE
                )
                / float(
                    self.model_dim
                )
            )
            * even_dimensions
        )

        angles = positions * inverse_scales.unsqueeze(
            0
        )

        table = torch.zeros(
            sequence_length,
            self.model_dim,
            dtype=dtype,
            device=normalized_device,
        )

        table[
            :,
            0::2,
        ] = torch.sin(
            angles
        )

        odd_width = int(
            table[
                :,
                1::2,
            ].shape[1]
        )

        if odd_width > 0:
            table[
                :,
                1::2,
            ] = torch.cos(
                angles[
                    :,
                    :odd_width,
                ]
            )

        if not bool(
            torch.isfinite(
                table
            ).all().item()
        ):
            raise FloatingPointError(
                "Sinusoidal position generation produced non-finite values."
            )

        return table

    def apply_to_inputs(
        self,
        values: torch.Tensor,
        timestep_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        _validate_position_inputs(
            values,
            timestep_mask,
            lengths,
            model_dim=self.model_dim,
        )

        table = self.position_table(
            int(
                values.shape[1]
            ),
            device=values.device,
            dtype=values.dtype,
        )

        enriched = (
            values
            + table.unsqueeze(
                0
            )
        )

        # Validate before masking so numerical errors cannot be hidden.
        if not bool(
            torch.isfinite(
                enriched
            ).all().item()
        ):
            raise FloatingPointError(
                "Sinusoidal position addition produced non-finite values."
            )

        positioned = _zero_padding(
            enriched,
            timestep_mask,
        )

        _validate_positioned_values(
            positioned,
            timestep_mask,
            model_dim=self.model_dim,
        )
        return positioned

    def build_attention_bias(
        self,
        sequence_length: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        _require_positive_int(
            "sequence_length",
            sequence_length,
        )
        _require_device(
            "device",
            device,
        )
        _require_supported_dtype(
            "dtype",
            dtype,
        )
        return None


# =============================================================================
# Learned absolute logical positions
# =============================================================================


class LearnedAbsoluteSequenceIndexEncoding(
    TransformerPositionEncoding
):
    """Learned vectors for canonical logical sequence indices."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        max_sequence_length: int,
    ) -> None:
        _require_positive_int(
            "max_sequence_length",
            max_sequence_length,
        )

        super().__init__(
            position_policy=(
                TransformerPositionalEncodingKind.LEARNED
            ),
            model_dim=model_dim,
            num_heads=num_heads,
            max_sequence_length=max_sequence_length,
            adds_to_inputs=True,
            adds_to_attention_logits=False,
        )

        self.embedding = nn.Embedding(
            max_sequence_length,
            model_dim,
        )

    def apply_to_inputs(
        self,
        values: torch.Tensor,
        timestep_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        _validate_position_inputs(
            values,
            timestep_mask,
            lengths,
            model_dim=self.model_dim,
        )
        self.validate_history_lengths(
            lengths
        )

        assert self.max_sequence_length is not None

        _validate_parameter_tensor(
            "learned absolute position embedding",
            self.embedding.weight,
            expected_shape=(
                self.max_sequence_length,
                self.model_dim,
            ),
        )
        _validate_parameter_compatibility(
            self,
            dtype=values.dtype,
            device=values.device,
        )

        sequence_length = int(
            values.shape[1]
        )

        logical_positions = torch.arange(
            sequence_length,
            dtype=torch.long,
            device=values.device,
        ).unsqueeze(
            0
        ).expand(
            int(
                values.shape[0]
            ),
            sequence_length,
        )

        # Padded storage slots may exceed the learned capacity when actual
        # valid lengths do not. Redirect only those masked slots to index zero.
        lookup_positions = torch.where(
            timestep_mask,
            logical_positions,
            torch.zeros_like(
                logical_positions
            ),
        )

        if lookup_positions.numel() > 0:
            maximum_lookup = int(
                lookup_positions.max().item()
            )
            if maximum_lookup >= self.max_sequence_length:
                raise RuntimeError(
                    "A valid learned absolute position exceeded the "
                    "configured embedding table."
                )

        position_values = self.embedding(
            lookup_positions
        )

        if not bool(
            torch.isfinite(
                position_values
            ).all().item()
        ):
            raise FloatingPointError(
                "Learned absolute position lookup produced non-finite values."
            )

        enriched = (
            values
            + position_values
        )

        if not bool(
            torch.isfinite(
                enriched
            ).all().item()
        ):
            raise FloatingPointError(
                "Learned absolute position addition produced non-finite "
                "values."
            )

        positioned = _zero_padding(
            enriched,
            timestep_mask,
        )

        _validate_positioned_values(
            positioned,
            timestep_mask,
            model_dim=self.model_dim,
        )
        return positioned

    def build_attention_bias(
        self,
        sequence_length: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        _require_positive_int(
            "sequence_length",
            sequence_length,
        )
        _require_device(
            "device",
            device,
        )
        _require_supported_dtype(
            "dtype",
            dtype,
        )
        return None


# =============================================================================
# Learned relative logical displacement
# =============================================================================


class LearnedRelativeSequenceDisplacementBias(
    TransformerPositionEncoding
):
    """
    Per-head learned bias indexed by ``query_index - key_index``.

    The parameter table has shape ``[num_heads, 2 * R + 1]`` where
    ``R = max_sequence_length - 1``.
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        max_sequence_length: int,
    ) -> None:
        _require_positive_int(
            "max_sequence_length",
            max_sequence_length,
        )

        super().__init__(
            position_policy=(
                TransformerPositionalEncodingKind.LEARNED_RELATIVE
            ),
            model_dim=model_dim,
            num_heads=num_heads,
            max_sequence_length=max_sequence_length,
            adds_to_inputs=False,
            adds_to_attention_logits=True,
        )

        assert self.max_relative_distance is not None

        self.relative_bias = nn.Parameter(
            torch.zeros(
                num_heads,
                2 * self.max_relative_distance + 1,
            )
        )

    def apply_to_inputs(
        self,
        values: torch.Tensor,
        timestep_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        _validate_position_inputs(
            values,
            timestep_mask,
            lengths,
            model_dim=self.model_dim,
        )
        self.validate_history_lengths(
            lengths
        )

        positioned = _zero_padding(
            values,
            timestep_mask,
        )

        _validate_positioned_values(
            positioned,
            timestep_mask,
            model_dim=self.model_dim,
        )
        return positioned

    def displacement_indices(
        self,
        sequence_length: int,
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Return clipped table indices ``[T, T]`` for query/key pairs."""

        _require_positive_int(
            "sequence_length",
            sequence_length,
        )
        normalized_device = _require_device(
            "device",
            device,
        )

        assert self.max_relative_distance is not None
        radius = self.max_relative_distance

        logical_positions = torch.arange(
            sequence_length,
            dtype=torch.long,
            device=normalized_device,
        )

        query_positions = logical_positions.unsqueeze(
            1
        )
        key_positions = logical_positions.unsqueeze(
            0
        )

        displacement = (
            query_positions
            - key_positions
        )

        clipped = torch.clamp(
            displacement,
            min=-radius,
            max=radius,
        )

        return clipped + radius

    def build_attention_bias(
        self,
        sequence_length: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        _require_positive_int(
            "sequence_length",
            sequence_length,
        )
        normalized_device = _require_device(
            "device",
            device,
        )
        _require_supported_dtype(
            "dtype",
            dtype,
        )

        assert self.max_relative_distance is not None
        expected_width = (
            2 * self.max_relative_distance + 1
        )

        _validate_parameter_tensor(
            "learned relative position bias",
            self.relative_bias,
            expected_shape=(
                self.num_heads,
                expected_width,
            ),
        )
        _validate_parameter_compatibility(
            self,
            dtype=dtype,
            device=normalized_device,
        )

        indices = self.displacement_indices(
            sequence_length,
            device=normalized_device,
        )

        # Advanced indexing yields [heads, query, key].
        bias = self.relative_bias[
            :,
            indices,
        ].unsqueeze(
            0
        )

        expected_shape = (
            1,
            self.num_heads,
            sequence_length,
            sequence_length,
        )

        if tuple(
            bias.shape
        ) != expected_shape:
            raise RuntimeError(
                "Learned relative position bias has unexpected shape; "
                f"expected {expected_shape}, observed {tuple(bias.shape)}."
            )

        if bias.dtype != dtype:
            raise RuntimeError(
                "Learned relative position bias changed dtype unexpectedly."
            )

        if bias.device != normalized_device:
            raise RuntimeError(
                "Learned relative position bias changed device unexpectedly."
            )

        if not bool(
            torch.isfinite(
                bias
            ).all().item()
        ):
            raise FloatingPointError(
                "Learned relative position bias contains non-finite values."
            )

        return bias


# =============================================================================
# Configuration construction
# =============================================================================


def build_transformer_position_encoding(
    config: TransformerSequenceEncoderConfig,
) -> TransformerPositionEncoding:
    """Construct the implemented Phase 7 positional policy from config."""

    _validate_config_object(
        config
    )

    policy = config.positional_encoding

    if policy == TransformerPositionalEncodingKind.NONE:
        return NoTransformerPositionEncoding(
            model_dim=config.model_dim,
            num_heads=config.num_heads,
        )

    if policy == TransformerPositionalEncodingKind.SINUSOIDAL:
        return SinusoidalAbsoluteSequenceIndexEncoding(
            model_dim=config.model_dim,
            num_heads=config.num_heads,
        )

    if policy == TransformerPositionalEncodingKind.LEARNED:
        if config.max_sequence_length is None:
            raise ValueError(
                "Learned absolute positions require "
                "max_sequence_length."
            )

        return LearnedAbsoluteSequenceIndexEncoding(
            model_dim=config.model_dim,
            num_heads=config.num_heads,
            max_sequence_length=(
                config.max_sequence_length
            ),
        )

    if policy == TransformerPositionalEncodingKind.LEARNED_RELATIVE:
        if config.max_sequence_length is None:
            raise ValueError(
                "Learned relative positions require "
                "max_sequence_length."
            )

        return LearnedRelativeSequenceDisplacementBias(
            model_dim=config.model_dim,
            num_heads=config.num_heads,
            max_sequence_length=(
                config.max_sequence_length
            ),
        )

    if policy == TransformerPositionalEncodingKind.RELATIVE_TIME_MLP:
        raise NotImplementedError(
            "Phase 7 does not implement relative_time_mlp positional "
            "encoding. Implemented policies use canonical logical sequence "
            "indices and do not consume temporal-coordinate tensors."
        )

    raise ValueError(
        "Unsupported Transformer positional encoding "
        f"{policy.value!r}."
    )


def apply_transformer_position_encoding(
    batch: _CanonicalTransformerBatch,
    position_encoding: TransformerPositionEncoding,
) -> _CanonicalTransformerBatch:
    """Apply one validated position module to a canonical adapted batch."""

    if not isinstance(
        position_encoding,
        TransformerPositionEncoding,
    ):
        raise TypeError(
            "position_encoding must be a TransformerPositionEncoding."
        )

    return position_encoding.position_batch(
        batch
    )


def build_transformer_attention_position_bias(
    position_encoding: TransformerPositionEncoding,
    sequence_length: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Build optional source-independent canonical attention-logit bias."""

    if not isinstance(
        position_encoding,
        TransformerPositionEncoding,
    ):
        raise TypeError(
            "position_encoding must be a TransformerPositionEncoding."
        )

    return position_encoding.build_attention_bias(
        sequence_length,
        device=device,
        dtype=dtype,
    )


# Compact aliases for local implementation code.
TransformerPositionalEncoding = TransformerPositionEncoding
NoPositionEncoding = NoTransformerPositionEncoding
SinusoidalPositionEncoding = (
    SinusoidalAbsoluteSequenceIndexEncoding
)
LearnedAbsolutePositionEncoding = (
    LearnedAbsoluteSequenceIndexEncoding
)
LearnedRelativePositionBias = (
    LearnedRelativeSequenceDisplacementBias
)


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "TRANSFORMER_POSITIONAL_ENCODING_IMPLEMENTATION_VERSION",
    "TRANSFORMER_POSITIONAL_ENCODING_INPUT_STAGE",
    "TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE",
    "TRANSFORMER_POSITIONAL_ENCODING_PADDING_POLICY",
    "TRANSFORMER_POSITIONAL_ENCODING_INDEX_POLICY",
    "TRANSFORMER_SINUSOIDAL_FORMULA_VERSION",
    "TRANSFORMER_SINUSOIDAL_BASE",
    "TRANSFORMER_LEARNED_ABSOLUTE_POSITION_POLICY",
    "TRANSFORMER_LEARNED_RELATIVE_POSITION_POLICY",
    "TRANSFORMER_RELATIVE_DISPLACEMENT_SIGN",
    "TRANSFORMER_RELATIVE_CLIPPING_POLICY",
    "TRANSFORMER_RELATIVE_PARAMETERIZATION",
    "TRANSFORMER_POSITIONAL_ENCODING_SCIENTIFIC_INTERPRETATION",

    # Modules.
    "TransformerPositionEncoding",
    "NoTransformerPositionEncoding",
    "SinusoidalAbsoluteSequenceIndexEncoding",
    "LearnedAbsoluteSequenceIndexEncoding",
    "LearnedRelativeSequenceDisplacementBias",

    # Compact aliases.
    "TransformerPositionalEncoding",
    "NoPositionEncoding",
    "SinusoidalPositionEncoding",
    "LearnedAbsolutePositionEncoding",
    "LearnedRelativePositionBias",

    # Construction and functional helpers.
    "build_transformer_position_encoding",
    "apply_transformer_position_encoding",
    "build_transformer_attention_position_bias",
)
