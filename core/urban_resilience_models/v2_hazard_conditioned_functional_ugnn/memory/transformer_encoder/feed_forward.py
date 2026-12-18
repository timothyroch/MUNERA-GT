"""
Position-wise feed-forward network for Phase 7 temporal Transformers.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    feed_forward.py

The module implements the trainable position-wise transformation used inside
each Transformer block:

    model_dim
        -> feed_forward_dim
        -> GELU
        -> activation dropout
        -> model_dim

The same learned transformation is applied independently to every canonical
node/timestep position. This module does not mix:

- nodes;
- timesteps;
- attention heads;
- temporal coordinates;
- hazard state.

Dropout boundary
----------------
``TransformerSequenceEncoderConfig.dropout`` is used here as the internal
feed-forward activation dropout. The Transformer block separately applies the
same configured probability to each residual branch. Keeping those operations
in separate modules prevents accidental double application inside this file.

Activation boundary
-------------------
The initial Phase 7 implementation deliberately supports exact GELU only.
Other activations remain valid configuration vocabulary values for future
implementations, but construction of this module rejects them explicitly.

Padding boundary
----------------
Canonical padded timesteps must be exactly zero on entry. Linear biases would
otherwise create hidden padded values, so padding is restored to exact zero
after every bias-producing or stochastic stage:

- first linear projection;
- GELU activation;
- activation dropout;
- output projection.

The full intermediate tensor is checked for finiteness before masking can hide
a numerical failure.

Numerical boundary
------------------
Phase 7 initially guarantees ``torch.float32`` and ``torch.float64``. Input
values and module parameters must share one dtype and device.

Interpretation
--------------
The feed-forward network learns a nonlinear per-timestep feature
transformation. It does not aggregate time, prove causal influence, perform
hazard conditioning, or provide mechanistic explanation.
"""

from __future__ import annotations

import math
from typing import Final

import torch
from torch import nn
from torch.nn import functional as functional

from ..config import (
    MemoryActivation,
    TransformerSequenceEncoderConfig,
)
from .input_adapter import (
    TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES,
)


# =============================================================================
# Module identity and frozen implementation policies
# =============================================================================


TRANSFORMER_FEED_FORWARD_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_FEED_FORWARD_ARCHITECTURE: Final[str] = (
    "linear_gelu_dropout_linear"
)

TRANSFORMER_FEED_FORWARD_ACTIVATION: Final[str] = (
    MemoryActivation.GELU.value
)

TRANSFORMER_FEED_FORWARD_GELU_APPROXIMATION: Final[str] = "none"

TRANSFORMER_FEED_FORWARD_DROPOUT_POLICY: Final[str] = (
    "activation_dropout_between_linear_projections"
)

TRANSFORMER_FEED_FORWARD_PADDING_POLICY: Final[str] = (
    "exact_zero_after_each_bias_or_stochastic_stage"
)

TRANSFORMER_FEED_FORWARD_TEMPORAL_POLICY: Final[str] = (
    "shared_position_wise_transformation_without_temporal_mixing"
)

TRANSFORMER_FEED_FORWARD_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "nonlinear_per_timestep_feature_transformation_not_temporal_aggregation"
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


def _require_probability(
    name: str,
    value: int | float,
) -> float:
    if isinstance(
        value,
        bool,
    ) or not isinstance(
        value,
        (
            int,
            float,
        ),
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

    if converted < 0.0 or converted >= 1.0:
        raise ValueError(
            f"{name} must lie in [0, 1)."
        )

    return converted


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
        supported = tuple(
            str(
                value
            )
            for value in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES
        )
        raise ValueError(
            f"{name} must use a Phase 7 supported dtype; "
            f"expected one of {supported}, observed {dtype}."
        )


def _normalize_activation(
    value: MemoryActivation | str,
) -> MemoryActivation:
    if isinstance(
        value,
        MemoryActivation,
    ):
        return value

    try:
        return MemoryActivation(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in MemoryActivation
        )
        raise ValueError(
            f"Unknown Transformer feed-forward activation {value!r}; "
            f"expected one of {allowed}."
        ) from error


def _validate_config(
    config: TransformerSequenceEncoderConfig,
) -> None:
    if not isinstance(
        config,
        TransformerSequenceEncoderConfig,
    ):
        raise TypeError(
            "config must be a TransformerSequenceEncoderConfig."
        )


def _require_finite_tensor(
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

    if value.is_meta:
        raise ValueError(
            f"{name} cannot reside on the meta device."
        )

    if value.layout != torch.strided:
        raise ValueError(
            f"{name} must use strided tensor layout."
        )

    if not value.dtype.is_floating_point:
        raise ValueError(
            f"{name} must use a floating-point dtype."
        )

    if not bool(
        torch.isfinite(
            value
        ).all().item()
    ):
        raise FloatingPointError(
            f"{name} must contain only finite values."
        )


def _validate_timestep_mask(
    timestep_mask: torch.Tensor,
    *,
    node_count: int,
    sequence_length: int,
    device: torch.device,
) -> None:
    if not isinstance(
        timestep_mask,
        torch.Tensor,
    ):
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

    expected_shape = (
        node_count,
        sequence_length,
    )

    if tuple(
        timestep_mask.shape
    ) != expected_shape:
        raise ValueError(
            "timestep_mask must match values dimensions [M, T]; "
            f"expected {expected_shape}, observed "
            f"{tuple(timestep_mask.shape)}."
        )

    if timestep_mask.device != device:
        raise ValueError(
            "values and timestep_mask must share one device."
        )

    if node_count == 0:
        return

    lengths = timestep_mask.sum(
        dim=1
    )

    if bool(
        torch.any(
            lengths <= 0
        ).item()
    ):
        raise ValueError(
            "Every represented canonical Transformer row must contain at "
            "least one valid timestep."
        )

    expected_prefix = (
        torch.arange(
            sequence_length,
            dtype=torch.long,
            device=device,
        ).unsqueeze(
            0
        )
        < lengths.unsqueeze(
            1
        )
    )

    if not torch.equal(
        timestep_mask,
        expected_prefix,
    ):
        raise ValueError(
            "timestep_mask must be a canonical right-padded valid prefix."
        )


def _require_exact_zero_padding(
    name: str,
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> None:
    padded = values.masked_select(
        (~timestep_mask)
        .unsqueeze(
            -1
        )
        .expand_as(
            values
        )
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


def _validate_input_values(
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    model_dim: int,
) -> None:
    _require_finite_tensor(
        "feed-forward input values",
        values,
    )

    if values.ndim != 3:
        raise ValueError(
            "feed-forward input values must have shape [M, T, model_dim]; "
            f"observed {tuple(values.shape)}."
        )

    node_count = int(
        values.shape[0]
    )
    sequence_length = int(
        values.shape[1]
    )
    observed_model_dim = int(
        values.shape[2]
    )

    if sequence_length <= 0:
        raise ValueError(
            "feed-forward input temporal dimension T must be strictly "
            "positive."
        )

    if observed_model_dim != model_dim:
        raise ValueError(
            "feed-forward input final dimension must match model_dim; "
            f"expected {model_dim}, observed {observed_model_dim}."
        )

    _require_supported_dtype(
        "feed-forward input dtype",
        values.dtype,
    )

    _validate_timestep_mask(
        timestep_mask,
        node_count=node_count,
        sequence_length=sequence_length,
        device=values.device,
    )

    _require_exact_zero_padding(
        "feed-forward input values",
        values,
        timestep_mask,
    )


def _zero_padding(
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> torch.Tensor:
    return torch.where(
        timestep_mask.unsqueeze(
            -1
        ),
        values,
        torch.zeros_like(
            values
        ),
    )


def _validate_linear(
    name: str,
    layer: nn.Linear,
    *,
    in_features: int,
    out_features: int,
    use_bias: bool,
) -> None:
    if not isinstance(
        layer,
        nn.Linear,
    ):
        raise TypeError(
            f"{name} must be torch.nn.Linear."
        )

    expected_weight_shape = (
        out_features,
        in_features,
    )

    if tuple(
        layer.weight.shape
    ) != expected_weight_shape:
        raise RuntimeError(
            f"{name}.weight must have shape {expected_weight_shape}; "
            f"observed {tuple(layer.weight.shape)}."
        )

    _require_supported_dtype(
        f"{name}.weight dtype",
        layer.weight.dtype,
    )

    if layer.weight.is_meta:
        raise ValueError(
            f"{name}.weight cannot reside on the meta device."
        )

    if not bool(
        torch.isfinite(
            layer.weight
        ).all().item()
    ):
        raise FloatingPointError(
            f"{name}.weight contains non-finite values."
        )

    if use_bias:
        if layer.bias is None:
            raise RuntimeError(
                f"{name} must contain a bias parameter."
            )

        if tuple(
            layer.bias.shape
        ) != (
            out_features,
        ):
            raise RuntimeError(
                f"{name}.bias must have shape {(out_features,)}."
            )

        if layer.bias.dtype != layer.weight.dtype:
            raise RuntimeError(
                f"{name}.bias and weight must share one dtype."
            )

        if layer.bias.device != layer.weight.device:
            raise RuntimeError(
                f"{name}.bias and weight must share one device."
            )

        if not bool(
            torch.isfinite(
                layer.bias
            ).all().item()
        ):
            raise FloatingPointError(
                f"{name}.bias contains non-finite values."
            )
    elif layer.bias is not None:
        raise RuntimeError(
            f"{name} must not contain a bias parameter."
        )


def _validate_module_parameters(
    module: "TransformerFeedForward",
    values: torch.Tensor,
) -> None:
    _validate_linear(
        "input_projection",
        module.input_projection,
        in_features=module.model_dim,
        out_features=module.feed_forward_dim,
        use_bias=module.use_bias,
    )
    _validate_linear(
        "output_projection",
        module.output_projection,
        in_features=module.feed_forward_dim,
        out_features=module.model_dim,
        use_bias=module.use_bias,
    )

    input_weight = module.input_projection.weight
    output_weight = module.output_projection.weight

    if input_weight.dtype != output_weight.dtype:
        raise RuntimeError(
            "Feed-forward projection weights must share one dtype."
        )

    if input_weight.device != output_weight.device:
        raise RuntimeError(
            "Feed-forward projection weights must share one device."
        )

    if input_weight.dtype != values.dtype:
        raise ValueError(
            "Feed-forward parameters and input values must share one dtype; "
            f"observed parameter dtype {input_weight.dtype} and input dtype "
            f"{values.dtype}."
        )

    if input_weight.device != values.device:
        raise ValueError(
            "Feed-forward parameters and input values must share one device; "
            f"observed parameter device {input_weight.device} and input "
            f"device {values.device}."
        )


def _validate_stage_output(
    name: str,
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    expected_final_dim: int,
) -> None:
    _require_finite_tensor(
        name,
        values,
    )

    if values.ndim != 3:
        raise RuntimeError(
            f"{name} must remain rank three."
        )

    if tuple(
        values.shape[:2]
    ) != tuple(
        timestep_mask.shape
    ):
        raise RuntimeError(
            f"{name} dimensions [M, T] changed unexpectedly."
        )

    if int(
        values.shape[2]
    ) != expected_final_dim:
        raise RuntimeError(
            f"{name} final dimension changed unexpectedly; expected "
            f"{expected_final_dim}, observed {int(values.shape[2])}."
        )

    _require_exact_zero_padding(
        name,
        values,
        timestep_mask,
    )


# =============================================================================
# Position-wise feed-forward module
# =============================================================================


class TransformerFeedForward(
    nn.Module
):
    """
    Exact-GELU position-wise feed-forward network.

    Residual addition and residual-branch dropout belong to
    ``transformer_block.py`` rather than this module.
    """

    def __init__(
        self,
        model_dim: int,
        feed_forward_dim: int,
        *,
        dropout: float = 0.0,
        activation: (
            MemoryActivation
            | str
        ) = MemoryActivation.GELU,
        use_bias: bool = True,
    ) -> None:
        super().__init__()

        _require_positive_int(
            "model_dim",
            model_dim,
        )
        _require_positive_int(
            "feed_forward_dim",
            feed_forward_dim,
        )

        if feed_forward_dim < model_dim:
            raise ValueError(
                "feed_forward_dim must be at least model_dim."
            )

        normalized_dropout = _require_probability(
            "dropout",
            dropout,
        )
        normalized_activation = _normalize_activation(
            activation
        )
        _require_boolean(
            "use_bias",
            use_bias,
        )

        if normalized_activation != MemoryActivation.GELU:
            raise NotImplementedError(
                "Phase 7 Transformer feed-forward currently implements "
                "only activation='gelu'."
            )

        self.model_dim = model_dim
        self.feed_forward_dim = feed_forward_dim
        self.dropout = normalized_dropout
        self.activation_kind = normalized_activation
        self.use_bias = use_bias

        self.input_projection = nn.Linear(
            model_dim,
            feed_forward_dim,
            bias=use_bias,
        )
        self.activation = nn.GELU(
            approximate=(
                TRANSFORMER_FEED_FORWARD_GELU_APPROXIMATION
            )
        )
        self.activation_dropout = nn.Dropout(
            p=normalized_dropout
        )
        self.output_projection = nn.Linear(
            feed_forward_dim,
            model_dim,
            bias=use_bias,
        )

    @classmethod
    def from_config(
        cls,
        config: TransformerSequenceEncoderConfig,
    ) -> "TransformerFeedForward":
        _validate_config(
            config
        )

        return cls(
            model_dim=config.model_dim,
            feed_forward_dim=(
                config.feed_forward_dim
            ),
            dropout=config.dropout,
            activation=config.activation,
            use_bias=config.use_bias,
        )

    @property
    def parameter_dtype(
        self,
    ) -> torch.dtype:
        return self.input_projection.weight.dtype

    @property
    def parameter_device(
        self,
    ) -> torch.device:
        return self.input_projection.weight.device

    @property
    def activation_dropout_active(
        self,
    ) -> bool:
        return (
            self.training
            and self.dropout > 0.0
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"model_dim={self.model_dim}, "
            f"feed_forward_dim={self.feed_forward_dim}, "
            f"activation={self.activation_kind.value!r}, "
            f"dropout={self.dropout}, "
            f"use_bias={self.use_bias}"
        )

    def forward(
        self,
        values: torch.Tensor,
        timestep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply the shared FFN to canonical values ``[M, T, model_dim]``.
        """

        _validate_input_values(
            values,
            timestep_mask,
            model_dim=self.model_dim,
        )
        _validate_module_parameters(
            self,
            values,
        )

        # Reapply the trusted canonical mask before the first trainable stage.
        # This also guarantees zero gradient into padded source positions.
        canonical_values = _zero_padding(
            values,
            timestep_mask,
        )

        expanded = self.input_projection(
            canonical_values
        )

        _require_finite_tensor(
            "feed-forward input projection",
            expanded,
        )

        expanded = _zero_padding(
            expanded,
            timestep_mask,
        )

        _validate_stage_output(
            "feed-forward input projection",
            expanded,
            timestep_mask,
            expected_final_dim=(
                self.feed_forward_dim
            ),
        )

        activated = self.activation(
            expanded
        )

        _require_finite_tensor(
            "feed-forward GELU activation",
            activated,
        )

        activated = _zero_padding(
            activated,
            timestep_mask,
        )

        _validate_stage_output(
            "feed-forward GELU activation",
            activated,
            timestep_mask,
            expected_final_dim=(
                self.feed_forward_dim
            ),
        )

        dropped = self.activation_dropout(
            activated
        )

        _require_finite_tensor(
            "feed-forward activation dropout",
            dropped,
        )

        dropped = _zero_padding(
            dropped,
            timestep_mask,
        )

        _validate_stage_output(
            "feed-forward activation dropout",
            dropped,
            timestep_mask,
            expected_final_dim=(
                self.feed_forward_dim
            ),
        )

        projected = self.output_projection(
            dropped
        )

        _require_finite_tensor(
            "feed-forward output projection",
            projected,
        )

        output = _zero_padding(
            projected,
            timestep_mask,
        )

        _validate_stage_output(
            "feed-forward output",
            output,
            timestep_mask,
            expected_final_dim=self.model_dim,
        )

        return output


# =============================================================================
# Construction and functional helpers
# =============================================================================


def build_transformer_feed_forward(
    config: TransformerSequenceEncoderConfig,
) -> TransformerFeedForward:
    """Construct the bounded Phase 7 feed-forward network from config."""

    return TransformerFeedForward.from_config(
        config
    )


def apply_transformer_feed_forward(
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
    feed_forward: TransformerFeedForward,
) -> torch.Tensor:
    """Apply one validated feed-forward module."""

    if not isinstance(
        feed_forward,
        TransformerFeedForward,
    ):
        raise TypeError(
            "feed_forward must be a TransformerFeedForward."
        )

    return feed_forward(
        values,
        timestep_mask,
    )


# Compact aliases for local implementation code.
PositionWiseFeedForward = TransformerFeedForward
TransformerPositionWiseFeedForward = TransformerFeedForward
build_position_wise_feed_forward = build_transformer_feed_forward
apply_position_wise_feed_forward = apply_transformer_feed_forward


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "TRANSFORMER_FEED_FORWARD_IMPLEMENTATION_VERSION",
    "TRANSFORMER_FEED_FORWARD_ARCHITECTURE",
    "TRANSFORMER_FEED_FORWARD_ACTIVATION",
    "TRANSFORMER_FEED_FORWARD_GELU_APPROXIMATION",
    "TRANSFORMER_FEED_FORWARD_DROPOUT_POLICY",
    "TRANSFORMER_FEED_FORWARD_PADDING_POLICY",
    "TRANSFORMER_FEED_FORWARD_TEMPORAL_POLICY",
    "TRANSFORMER_FEED_FORWARD_SCIENTIFIC_INTERPRETATION",

    # Module.
    "TransformerFeedForward",

    # Construction and application helpers.
    "build_transformer_feed_forward",
    "apply_transformer_feed_forward",

    # Compact aliases.
    "PositionWiseFeedForward",
    "TransformerPositionWiseFeedForward",
    "build_position_wise_feed_forward",
    "apply_position_wise_feed_forward",
)
