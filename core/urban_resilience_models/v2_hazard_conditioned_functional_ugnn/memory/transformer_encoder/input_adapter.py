"""
Learned input projection for Phase 7 temporal Transformer encoders.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    input_adapter.py

The adapter maps canonical model-facing history features

    [M, T, input_dim] -> [M, T, model_dim]

with one learned linear projection shared by every node and timestep. The
projection always exists, including when ``input_dim == model_dim``. This keeps
architecture identity independent of accidental equality between the source
feature width and the Transformer model width.

The adapter owns only input projection. It does not own:

- source-layout canonicalization or restoration;
- positional encoding;
- attention masks or attention execution;
- temporal pooling;
- provenance construction.

Padding boundary
----------------
Canonical padded inputs must be exact zero. A linear bias may produce nonzero
values at padded positions, so the projected output is explicitly re-zeroed
with ``torch.where``. Padding is therefore exact zero even when
``use_bias=True``.

Numerical boundary
------------------
Phase 7 initially supports ``torch.float32`` and ``torch.float64``. Input,
projection parameters, and projection bias must share one dtype and device.
The full projection result is checked for finiteness before padded positions
are zeroed, preventing invalid parameters or numerical overflow from being
hidden by masking.

The module supports an empty canonical leading dimension for unit testing, but
the complete encoder must bypass it during an all-zero-history short circuit.
"""

from __future__ import annotations

from typing import Final, TYPE_CHECKING

import torch
from torch import nn

from .schemas import _CanonicalTransformerBatch

if TYPE_CHECKING:
    from ..config import TransformerSequenceEncoderConfig


# =============================================================================
# Module identity and frozen policies
# =============================================================================


TRANSFORMER_INPUT_ADAPTER_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_INPUT_PROJECTION_POLICY: Final[str] = "always_learned_linear"

TRANSFORMER_INPUT_ADAPTER_INPUT_STAGE: Final[str] = "canonical_raw_history"

TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE: Final[str] = (
    "canonical_input_adapted"
)

TRANSFORMER_INPUT_ADAPTER_PADDING_POLICY: Final[str] = (
    "exact_zero_before_and_after_projection"
)

TRANSFORMER_INPUT_ADAPTER_FINITE_CHECK_POLICY: Final[str] = (
    "validate_full_projection_before_padding_zeroing"
)

TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)

TRANSFORMER_INPUT_ADAPTER_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_feature_projection_not_temporal_aggregation_or_causal_effect"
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


def _require_floating_values(
    values: torch.Tensor,
) -> None:
    if not isinstance(values, torch.Tensor):
        raise TypeError(
            "values must be a tensor."
        )

    if values.ndim != 3:
        raise ValueError(
            "values must have shape [M, T, input_dim]; "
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

    if values.dtype not in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES:
        supported = tuple(
            str(dtype)
            for dtype in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES
        )
        raise ValueError(
            "values must use a Phase 7 supported floating dtype; "
            f"expected one of {supported}, observed {values.dtype}."
        )

    if not bool(
        torch.isfinite(values).all().item()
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
        torch.zeros_like(padded),
    ):
        raise ValueError(
            f"{name} at padded timesteps must be exactly zero."
        )


def _module_reference_tensor(
    module: nn.Module,
) -> torch.Tensor:
    for parameter in module.parameters():
        return parameter

    raise RuntimeError(
        "TransformerInputAdapter must own projection parameters."
    )


def _validate_parameter_state(
    adapter: "TransformerInputAdapter",
) -> torch.Tensor:
    weight = adapter.projection.weight

    if weight.is_meta:
        raise ValueError(
            "Input-adapter parameters cannot reside on the meta device."
        )

    if weight.layout != torch.strided:
        raise ValueError(
            "Input-adapter parameters must use strided tensor layout."
        )

    if weight.dtype not in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES:
        supported = tuple(
            str(dtype)
            for dtype in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES
        )
        raise ValueError(
            "Input-adapter parameters must use a Phase 7 supported dtype; "
            f"expected one of {supported}, observed {weight.dtype}."
        )

    if not bool(
        torch.isfinite(weight).all().item()
    ):
        raise ValueError(
            "Input-adapter projection weight must contain only finite values."
        )

    bias = adapter.projection.bias

    if bias is not None:
        if bias.device != weight.device:
            raise ValueError(
                "Input-adapter projection weight and bias must share one "
                "device."
            )

        if bias.dtype != weight.dtype:
            raise ValueError(
                "Input-adapter projection weight and bias must share one "
                "dtype."
            )

        if not bool(
            torch.isfinite(bias).all().item()
        ):
            raise ValueError(
                "Input-adapter projection bias must contain only finite "
                "values."
            )

    return weight


def _validate_values_against_adapter(
    values: torch.Tensor,
    adapter: "TransformerInputAdapter",
) -> None:
    if int(values.shape[-1]) != adapter.input_dim:
        raise ValueError(
            "values feature dimension must equal adapter input_dim; "
            f"expected {adapter.input_dim}, observed "
            f"{int(values.shape[-1])}."
        )

    reference = _validate_parameter_state(
        adapter
    )

    if values.device != reference.device:
        raise ValueError(
            "values and input-adapter parameters must share one device."
        )

    if values.dtype != reference.dtype:
        raise ValueError(
            "values and input-adapter parameters must share one dtype."
        )


def _validate_config_object(
    config: object,
) -> None:
    # Import locally so this implementation module does not force the complete
    # memory configuration dependency graph merely to be imported.
    from ..config import TransformerSequenceEncoderConfig

    if not isinstance(
        config,
        TransformerSequenceEncoderConfig,
    ):
        raise TypeError(
            "config must be a TransformerSequenceEncoderConfig."
        )


# =============================================================================
# Learned input adapter
# =============================================================================


class TransformerInputAdapter(nn.Module):
    """
    Shared learned projection from source features to Transformer model width.

    The linear projection always exists, even when ``input_dim == model_dim``.
    No activation, normalization, dropout, positional encoding, or residual
    addition is performed here.
    """

    input_dim: int
    model_dim: int
    use_bias: bool

    def __init__(
        self,
        input_dim: int,
        model_dim: int,
        *,
        use_bias: bool = True,
    ) -> None:
        super().__init__()

        _require_positive_int(
            "input_dim",
            input_dim,
        )
        _require_positive_int(
            "model_dim",
            model_dim,
        )
        _require_boolean(
            "use_bias",
            use_bias,
        )

        self.input_dim = input_dim
        self.model_dim = model_dim
        self.use_bias = use_bias

        self.projection = nn.Linear(
            input_dim,
            model_dim,
            bias=use_bias,
        )

    @classmethod
    def from_config(
        cls,
        config: "TransformerSequenceEncoderConfig",
    ) -> "TransformerInputAdapter":
        """Construct the adapter from the canonical Transformer config."""

        _validate_config_object(
            config
        )

        return cls(
            input_dim=config.input_dim,
            model_dim=config.model_dim,
            use_bias=config.use_bias,
        )

    @property
    def output_dim(
        self,
    ) -> int:
        return self.model_dim

    @property
    def parameter_dtype(
        self,
    ) -> torch.dtype:
        return _module_reference_tensor(
            self
        ).dtype

    @property
    def parameter_device(
        self,
    ) -> torch.device:
        return _module_reference_tensor(
            self
        ).device

    def extra_repr(
        self,
    ) -> str:
        return (
            f"input_dim={self.input_dim}, "
            f"model_dim={self.model_dim}, "
            f"use_bias={self.use_bias}, "
            f"projection_policy={TRANSFORMER_INPUT_PROJECTION_POLICY!r}"
        )

    def forward(
        self,
        values: torch.Tensor,
        timestep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Project canonical values and restore exact-zero temporal padding.

        Args:
            values:
                Canonical right-padded tensor ``[M, T, input_dim]``.
            timestep_mask:
                Boolean validity mask ``[M, T]`` where ``True`` denotes a
                declared temporal position.

        Returns:
            Projected canonical tensor ``[M, T, model_dim]``.
        """

        _require_floating_values(
            values
        )
        _require_timestep_mask(
            timestep_mask,
            expected_shape=(
                int(values.shape[0]),
                int(values.shape[1]),
            ),
            device=values.device,
        )
        _require_exact_zero_padding(
            "Input-adapter values",
            values,
            timestep_mask,
        )
        _validate_values_against_adapter(
            values,
            self,
        )

        projected = self.projection(
            values
        )

        if tuple(projected.shape) != (
            int(values.shape[0]),
            int(values.shape[1]),
            self.model_dim,
        ):
            raise RuntimeError(
                "Input projection returned an unexpected tensor shape."
            )

        # Check before masking so invalid parameters or numerical overflow at
        # padded positions cannot be hidden by exact-zero restoration.
        if not bool(
            torch.isfinite(projected).all().item()
        ):
            raise FloatingPointError(
                "Input projection produced non-finite values."
            )

        adapted = torch.where(
            timestep_mask.unsqueeze(-1),
            projected,
            torch.zeros_like(projected),
        )

        _require_exact_zero_padding(
            "Adapted Transformer input",
            adapted,
            timestep_mask,
        )

        return adapted

    def adapt_batch(
        self,
        batch: _CanonicalTransformerBatch,
    ) -> _CanonicalTransformerBatch:
        """Project a canonical batch while preserving its layout metadata."""

        if not isinstance(
            batch,
            _CanonicalTransformerBatch,
        ):
            raise TypeError(
                "batch must be a _CanonicalTransformerBatch."
            )

        if batch.value_stage != TRANSFORMER_INPUT_ADAPTER_INPUT_STAGE:
            raise ValueError(
                "Input adapter requires value_stage="
                f"{TRANSFORMER_INPUT_ADAPTER_INPUT_STAGE!r}; observed "
                f"{batch.value_stage!r}."
            )

        adapted_values = self(
            batch.values,
            batch.timestep_mask,
        )

        return _CanonicalTransformerBatch(
            values=adapted_values,
            timestep_mask=batch.timestep_mask,
            lengths=batch.lengths,
            nonempty_node_indices=batch.nonempty_node_indices,
            canonical_to_source_positions=(
                batch.canonical_to_source_positions
            ),
            source_node_count=batch.source_node_count,
            original_padding_direction=(
                batch.original_padding_direction
            ),
            value_stage=TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE,
        )


# =============================================================================
# Construction and functional helpers
# =============================================================================


def build_transformer_input_adapter(
    config: "TransformerSequenceEncoderConfig",
) -> TransformerInputAdapter:
    """Build the canonical Phase 7 input adapter from configuration."""

    return TransformerInputAdapter.from_config(
        config
    )


def adapt_transformer_input(
    batch: _CanonicalTransformerBatch,
    adapter: TransformerInputAdapter,
) -> _CanonicalTransformerBatch:
    """Apply a validated adapter to one canonical Transformer batch."""

    if not isinstance(
        adapter,
        TransformerInputAdapter,
    ):
        raise TypeError(
            "adapter must be a TransformerInputAdapter."
        )

    return adapter.adapt_batch(
        batch
    )


# Compact alias used by local implementation code.
InputAdapter = TransformerInputAdapter


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and policies.
    "TRANSFORMER_INPUT_ADAPTER_IMPLEMENTATION_VERSION",
    "TRANSFORMER_INPUT_PROJECTION_POLICY",
    "TRANSFORMER_INPUT_ADAPTER_INPUT_STAGE",
    "TRANSFORMER_INPUT_ADAPTER_OUTPUT_STAGE",
    "TRANSFORMER_INPUT_ADAPTER_PADDING_POLICY",
    "TRANSFORMER_INPUT_ADAPTER_FINITE_CHECK_POLICY",
    "TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES",
    "TRANSFORMER_INPUT_ADAPTER_SCIENTIFIC_INTERPRETATION",

    # Module and helpers.
    "TransformerInputAdapter",
    "InputAdapter",
    "build_transformer_input_adapter",
    "adapt_transformer_input",
)
