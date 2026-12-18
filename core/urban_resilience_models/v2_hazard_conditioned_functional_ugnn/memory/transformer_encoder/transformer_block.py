"""
Pre-norm Transformer block for Phase 7 temporal memory.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    transformer_block.py

The block preserves one canonical nonempty temporal batch:

    [M, T, model_dim] -> [M, T, model_dim]

and applies the frozen Phase 7 equations:

    a = SelfAttention(LayerNorm(x))
    x = x + ResidualDropout(a)

    f = FeedForward(LayerNorm(x))
    x = x + ResidualDropout(f)

where:

- self-attention may be causal or bidirectional;
- feed-forward uses exact GELU;
- attention and feed-forward have separate residual-dropout draws;
- padded timesteps are restored to exact zero after every normalization,
  trainable branch, stochastic branch, and residual addition.

Normalization boundary
----------------------
Phase 7 implements pre-norm only. ``norm_first=False`` remains a conceptually
valid configuration value for possible future implementations, but this module
rejects it explicitly rather than silently changing architecture semantics.

Dropout boundary
----------------
``config.dropout`` has two responsibilities:

- internal activation dropout inside ``TransformerFeedForward``;
- residual-branch dropout inside this block.

The block owns two independent ``nn.Dropout`` modules so the attention and
feed-forward residual branches receive independent stochastic masks.

Trace boundary
--------------
The block delegates attention execution and probability tracing to
``TransformerMultiheadSelfAttention``. When tracing is enabled, the returned
``TransformerLayerTrace`` is detached and source-aligned through the shared
attention-trace contract. The hidden-state batch itself preserves autograd.

Position boundary
-----------------
The first block accepts the position-enriched canonical stage. Later blocks
accept the preceding block-output stage. Internally, the normalized attention
input is reconstructed with the exact stage expected by the self-attention
module while preserving all canonical layout metadata.

Zero-history boundary
---------------------
A block must never execute on an empty canonical batch. The complete encoder
owns the all-zero-history short circuit.

Numerical boundary
------------------
Phase 7 initially guarantees ``torch.float32`` and ``torch.float64``. Inputs,
LayerNorm parameters, self-attention parameters, feed-forward parameters, and
optional learned relative-position bias must share one dtype and device.

Interpretation
--------------
A Transformer block computes a contextual temporal representation. It does
not pool time, condition on hazards, pass graph messages, establish causal
effects, or provide mechanistic explanation.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
import math
from typing import Final, Self

import torch
from torch import nn

from ..config import (
    MemoryActivation,
    TransformerSequenceEncoderConfig,
)
from .feed_forward import (
    TransformerFeedForward,
    build_transformer_feed_forward,
)
from .input_adapter import (
    TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES,
)
from .masking import (
    TransformerAttentionMasks,
)
from .multihead_self_attention import (
    TRANSFORMER_SELF_ATTENTION_INPUT_STAGE,
    TransformerMultiheadSelfAttention,
    TransformerSelfAttentionResult,
    build_transformer_multihead_self_attention,
)
from .positional_encoding import (
    TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE,
)
from .schemas import (
    TransformerAttentionExecutionPath,
    TransformerLayerTrace,
    TransformerTracePolicy,
    _CanonicalTransformerBatch,
)


# =============================================================================
# Module identity and frozen implementation policies
# =============================================================================


TRANSFORMER_BLOCK_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_BLOCK_INPUT_STAGES: Final[tuple[str, ...]] = (
    TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE,
    "canonical_transformer_block_output",
)

TRANSFORMER_BLOCK_OUTPUT_STAGE: Final[str] = (
    "canonical_transformer_block_output"
)

TRANSFORMER_BLOCK_NORMALIZATION_POLICY: Final[str] = (
    "pre_norm_attention_then_pre_norm_feed_forward"
)

TRANSFORMER_BLOCK_LAYER_NORM_EPS: Final[float] = 1e-5

TRANSFORMER_BLOCK_RESIDUAL_POLICY: Final[str] = (
    "identity_plus_independently_dropped_branch"
)

TRANSFORMER_BLOCK_RESIDUAL_DROPOUT_POLICY: Final[str] = (
    "separate_attention_and_feed_forward_dropout_modules"
)

TRANSFORMER_BLOCK_PADDING_POLICY: Final[str] = (
    "exact_zero_after_normalization_branch_dropout_and_residual_addition"
)

TRANSFORMER_BLOCK_ZERO_HISTORY_POLICY: Final[str] = (
    "reject_and_require_encoder_short_circuit"
)

TRANSFORMER_BLOCK_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "contextual_temporal_representation_not_pooling_causal_effect_or_graph_message"
)


# =============================================================================
# Generic validation helpers
# =============================================================================


def _require_nonnegative_int(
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

    if value < 0:
        raise ValueError(
            f"{name} must be nonnegative."
        )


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


def _normalize_trace_policy(
    value: TransformerTracePolicy | str,
) -> TransformerTracePolicy:
    if isinstance(
        value,
        TransformerTracePolicy,
    ):
        return value

    try:
        return TransformerTracePolicy(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TransformerTracePolicy
        )
        raise ValueError(
            f"Unknown Transformer trace policy {value!r}; "
            f"expected one of {allowed}."
        ) from error


def _normalize_execution_path(
    value: TransformerAttentionExecutionPath | str,
) -> TransformerAttentionExecutionPath:
    if isinstance(
        value,
        TransformerAttentionExecutionPath,
    ):
        return value

    try:
        return TransformerAttentionExecutionPath(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TransformerAttentionExecutionPath
        )
        raise ValueError(
            f"Unknown attention execution path {value!r}; "
            f"expected one of {allowed}."
        ) from error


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
            f"Unknown Transformer activation {value!r}; "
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

    if not config.norm_first:
        raise NotImplementedError(
            "Phase 7 Transformer blocks currently implement only "
            "norm_first=True pre-norm architecture."
        )

    activation = _normalize_activation(
        config.activation
    )

    if activation != MemoryActivation.GELU:
        raise NotImplementedError(
            "Phase 7 Transformer blocks currently implement only "
            "activation='gelu'."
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


def _require_exact_zero_padding(
    name: str,
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
) -> None:
    padded_values = values.masked_select(
        (~timestep_mask)
        .unsqueeze(
            -1
        )
        .expand_as(
            values
        )
    )

    if padded_values.numel() == 0:
        return

    if not torch.equal(
        padded_values,
        torch.zeros_like(
            padded_values
        ),
    ):
        raise ValueError(
            f"{name} must be exactly zero at padded timesteps."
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


def _validate_layer_norm(
    name: str,
    layer_norm: nn.LayerNorm,
    *,
    model_dim: int,
) -> None:
    if not isinstance(
        layer_norm,
        nn.LayerNorm,
    ):
        raise TypeError(
            f"{name} must be torch.nn.LayerNorm."
        )

    if tuple(
        layer_norm.normalized_shape
    ) != (
        model_dim,
    ):
        raise RuntimeError(
            f"{name}.normalized_shape must be {(model_dim,)}; "
            f"observed {tuple(layer_norm.normalized_shape)}."
        )

    if not math.isclose(
        float(
            layer_norm.eps
        ),
        TRANSFORMER_BLOCK_LAYER_NORM_EPS,
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise RuntimeError(
            f"{name}.eps must equal "
            f"{TRANSFORMER_BLOCK_LAYER_NORM_EPS}."
        )

    if not layer_norm.elementwise_affine:
        raise RuntimeError(
            f"{name} must use elementwise affine parameters."
        )

    if layer_norm.weight is None:
        raise RuntimeError(
            f"{name}.weight is required."
        )

    if tuple(
        layer_norm.weight.shape
    ) != (
        model_dim,
    ):
        raise RuntimeError(
            f"{name}.weight must have shape {(model_dim,)}."
        )

    _require_supported_dtype(
        f"{name}.weight dtype",
        layer_norm.weight.dtype,
    )

    if layer_norm.weight.is_meta:
        raise ValueError(
            f"{name}.weight cannot reside on the meta device."
        )

    if not bool(
        torch.isfinite(
            layer_norm.weight
        ).all().item()
    ):
        raise FloatingPointError(
            f"{name}.weight contains non-finite values."
        )

    if layer_norm.bias is None:
        raise RuntimeError(
            f"{name}.bias is required."
        )

    if tuple(
        layer_norm.bias.shape
    ) != (
        model_dim,
    ):
        raise RuntimeError(
            f"{name}.bias must have shape {(model_dim,)}."
        )

    if layer_norm.bias.dtype != layer_norm.weight.dtype:
        raise RuntimeError(
            f"{name}.bias and weight must share one dtype."
        )

    if layer_norm.bias.device != layer_norm.weight.device:
        raise RuntimeError(
            f"{name}.bias and weight must share one device."
        )

    if not bool(
        torch.isfinite(
            layer_norm.bias
        ).all().item()
    ):
        raise FloatingPointError(
            f"{name}.bias contains non-finite values."
        )


def _validate_batch(
    batch: _CanonicalTransformerBatch,
    *,
    model_dim: int,
) -> None:
    if not isinstance(
        batch,
        _CanonicalTransformerBatch,
    ):
        raise TypeError(
            "batch must be a _CanonicalTransformerBatch."
        )

    if batch.value_stage not in TRANSFORMER_BLOCK_INPUT_STAGES:
        raise ValueError(
            "Transformer block requires an allowed canonical hidden stage; "
            f"expected one of {TRANSFORMER_BLOCK_INPUT_STAGES}, observed "
            f"{batch.value_stage!r}."
        )

    if batch.nonempty_node_count <= 0:
        raise ValueError(
            "Transformer block received no nonempty histories. The complete "
            "encoder must use its all-zero-history short circuit."
        )

    if batch.feature_dim != model_dim:
        raise ValueError(
            "Transformer block input width must match model_dim; "
            f"expected {model_dim}, observed {batch.feature_dim}."
        )

    _require_supported_dtype(
        "Transformer block input dtype",
        batch.dtype,
    )
    _require_finite_tensor(
        "Transformer block input values",
        batch.values,
    )
    _require_exact_zero_padding(
        "Transformer block input values",
        batch.values,
        batch.timestep_mask,
    )


def _validate_masks(
    masks: TransformerAttentionMasks,
    batch: _CanonicalTransformerBatch,
) -> None:
    if not isinstance(
        masks,
        TransformerAttentionMasks,
    ):
        raise TypeError(
            "masks must be TransformerAttentionMasks."
        )

    if masks.nonempty_node_count != batch.nonempty_node_count:
        raise ValueError(
            "Transformer block masks and batch must share nonempty-node "
            "count."
        )

    if masks.sequence_length != batch.sequence_length:
        raise ValueError(
            "Transformer block masks and batch must share sequence length."
        )

    if masks.device != batch.device:
        raise ValueError(
            "Transformer block masks and batch must share one device."
        )

    if not torch.equal(
        masks.key_validity,
        batch.timestep_mask,
    ):
        raise ValueError(
            "Transformer block key validity must match batch timestep_mask."
        )

    if not torch.equal(
        masks.query_validity,
        batch.timestep_mask,
    ):
        raise ValueError(
            "Transformer block query validity must match batch timestep_mask."
        )

    if masks.has_fully_masked_primitive_rows:
        raise ValueError(
            "Transformer block masks cannot contain fully masked primitive "
            "rows."
        )


def _validate_optional_relative_bias(
    relative_position_bias: torch.Tensor | None,
    *,
    batch: _CanonicalTransformerBatch,
    num_heads: int,
) -> None:
    if relative_position_bias is None:
        return

    if not isinstance(
        relative_position_bias,
        torch.Tensor,
    ):
        raise TypeError(
            "relative_position_bias must be a tensor or None."
        )

    expected_shape = (
        1,
        num_heads,
        batch.sequence_length,
        batch.sequence_length,
    )

    if tuple(
        relative_position_bias.shape
    ) != expected_shape:
        raise ValueError(
            "relative_position_bias must have shape "
            f"{expected_shape}; observed "
            f"{tuple(relative_position_bias.shape)}."
        )

    if relative_position_bias.dtype != batch.dtype:
        raise ValueError(
            "relative_position_bias and Transformer block values must share "
            "one dtype."
        )

    if relative_position_bias.device != batch.device:
        raise ValueError(
            "relative_position_bias and Transformer block values must share "
            "one device."
        )

    _require_finite_tensor(
        "relative_position_bias",
        relative_position_bias,
    )


def _validate_submodule_compatibility(
    block: "TransformerBlock",
    batch: _CanonicalTransformerBatch,
) -> None:
    for name, layer_norm in (
        (
            "attention_layer_norm",
            block.attention_layer_norm,
        ),
        (
            "feed_forward_layer_norm",
            block.feed_forward_layer_norm,
        ),
    ):
        _validate_layer_norm(
            name,
            layer_norm,
            model_dim=block.model_dim,
        )

    reference = block.attention_layer_norm.weight

    if reference is None:
        raise RuntimeError(
            "Transformer block unexpectedly lacks LayerNorm parameters."
        )

    if reference.dtype != batch.dtype:
        raise ValueError(
            "Transformer block parameters and input values must share one "
            f"dtype; observed parameter dtype {reference.dtype} and batch "
            f"dtype {batch.dtype}."
        )

    if reference.device != batch.device:
        raise ValueError(
            "Transformer block parameters and input values must share one "
            f"device; observed parameter device {reference.device} and batch "
            f"device {batch.device}."
        )

    if block.self_attention.parameter_dtype != batch.dtype:
        raise ValueError(
            "Self-attention parameters and block input must share one dtype."
        )

    if block.self_attention.parameter_device != batch.device:
        raise ValueError(
            "Self-attention parameters and block input must share one device."
        )

    if block.feed_forward.parameter_dtype != batch.dtype:
        raise ValueError(
            "Feed-forward parameters and block input must share one dtype."
        )

    if block.feed_forward.parameter_device != batch.device:
        raise ValueError(
            "Feed-forward parameters and block input must share one device."
        )


def _build_batch_like(
    source: _CanonicalTransformerBatch,
    values: torch.Tensor,
    *,
    value_stage: str,
) -> _CanonicalTransformerBatch:
    return _CanonicalTransformerBatch(
        values=values,
        timestep_mask=source.timestep_mask,
        lengths=source.lengths,
        nonempty_node_indices=(
            source.nonempty_node_indices
        ),
        canonical_to_source_positions=(
            source.canonical_to_source_positions
        ),
        source_node_count=source.source_node_count,
        original_padding_direction=(
            source.original_padding_direction
        ),
        value_stage=value_stage,
    )


def _normalize_and_zero(
    layer_norm: nn.LayerNorm,
    values: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    stage_name: str,
) -> torch.Tensor:
    normalized = layer_norm(
        values
    )

    _require_finite_tensor(
        stage_name,
        normalized,
    )

    zeroed = _zero_padding(
        normalized,
        timestep_mask,
    )

    _require_exact_zero_padding(
        stage_name,
        zeroed,
        timestep_mask,
    )

    return zeroed


def _apply_residual_branch(
    residual: torch.Tensor,
    branch: torch.Tensor,
    dropout: nn.Dropout,
    timestep_mask: torch.Tensor,
    *,
    branch_name: str,
) -> torch.Tensor:
    _require_finite_tensor(
        f"{branch_name} branch input",
        branch,
    )

    dropped = dropout(
        branch
    )

    _require_finite_tensor(
        f"{branch_name} residual dropout",
        dropped,
    )

    dropped = _zero_padding(
        dropped,
        timestep_mask,
    )

    _require_exact_zero_padding(
        f"{branch_name} residual dropout",
        dropped,
        timestep_mask,
    )

    combined = residual + dropped

    _require_finite_tensor(
        f"{branch_name} residual addition",
        combined,
    )

    output = _zero_padding(
        combined,
        timestep_mask,
    )

    _require_exact_zero_padding(
        f"{branch_name} residual output",
        output,
        timestep_mask,
    )

    return output


# =============================================================================
# Local block result contract
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerBlockResult:
    """
    Canonical block output and optional detached per-layer trace.
    """

    batch: _CanonicalTransformerBatch
    layer_index: int

    trace_policy: (
        TransformerTracePolicy
        | str
    )

    execution_path: (
        TransformerAttentionExecutionPath
        | str
    )

    layer_trace: TransformerLayerTrace | None

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.batch,
            _CanonicalTransformerBatch,
        ):
            raise TypeError(
                "batch must be a _CanonicalTransformerBatch."
            )

        if (
            self.batch.value_stage
            != TRANSFORMER_BLOCK_OUTPUT_STAGE
        ):
            raise ValueError(
                "Transformer block result has unexpected value_stage."
            )

        _require_nonnegative_int(
            "layer_index",
            self.layer_index,
        )

        trace_policy = _normalize_trace_policy(
            self.trace_policy
        )
        execution_path = _normalize_execution_path(
            self.execution_path
        )

        if trace_policy == TransformerTracePolicy.NONE:
            if self.layer_trace is not None:
                raise ValueError(
                    "trace_policy='none' must not retain a layer trace."
                )

            if (
                execution_path
                != TransformerAttentionExecutionPath.SDPA_FAST
            ):
                raise ValueError(
                    "trace_policy='none' requires the SDPA fast path."
                )
        else:
            if not isinstance(
                self.layer_trace,
                TransformerLayerTrace,
            ):
                raise TypeError(
                    "summary/full tracing requires TransformerLayerTrace."
                )

            if self.layer_trace.layer_index != self.layer_index:
                raise ValueError(
                    "layer_trace.layer_index must match result layer_index."
                )

            if self.layer_trace.trace_policy != trace_policy:
                raise ValueError(
                    "layer_trace.trace_policy must match result policy."
                )

            if (
                execution_path
                != TransformerAttentionExecutionPath.MANUAL_PROBABILITY
            ):
                raise ValueError(
                    "summary/full tracing requires the manual probability "
                    "execution path."
                )

        object.__setattr__(
            self,
            "trace_policy",
            trace_policy,
        )
        object.__setattr__(
            self,
            "execution_path",
            execution_path,
        )

    @property
    def values(
        self,
    ) -> torch.Tensor:
        return self.batch.values

    @property
    def device(
        self,
    ) -> torch.device:
        return self.batch.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.batch.dtype

    def replace(
        self,
        **changes: object,
    ) -> Self:
        return dataclass_replace(
            self,
            **changes,
        )


# =============================================================================
# Pre-norm Transformer block
# =============================================================================


class TransformerBlock(
    nn.Module
):
    """
    One pre-norm temporal Transformer block.
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        feed_forward_dim: int,
        *,
        dropout: float = 0.1,
        attention_dropout: float = 0.0,
        activation: (
            MemoryActivation
            | str
        ) = MemoryActivation.GELU,
        causal_attention: bool = True,
        norm_first: bool = True,
        use_bias: bool = True,
        layer_norm_eps: float = (
            TRANSFORMER_BLOCK_LAYER_NORM_EPS
        ),
    ) -> None:
        super().__init__()

        _require_positive_int(
            "model_dim",
            model_dim,
        )
        _require_positive_int(
            "num_heads",
            num_heads,
        )
        _require_positive_int(
            "feed_forward_dim",
            feed_forward_dim,
        )

        if model_dim % num_heads != 0:
            raise ValueError(
                "model_dim must be divisible by num_heads."
            )

        if feed_forward_dim < model_dim:
            raise ValueError(
                "feed_forward_dim must be at least model_dim."
            )

        normalized_dropout = _require_probability(
            "dropout",
            dropout,
        )
        normalized_attention_dropout = _require_probability(
            "attention_dropout",
            attention_dropout,
        )
        normalized_activation = _normalize_activation(
            activation
        )
        _require_boolean(
            "causal_attention",
            causal_attention,
        )
        _require_boolean(
            "norm_first",
            norm_first,
        )
        _require_boolean(
            "use_bias",
            use_bias,
        )

        if not norm_first:
            raise NotImplementedError(
                "Phase 7 Transformer blocks currently implement only "
                "norm_first=True pre-norm architecture."
            )

        if normalized_activation != MemoryActivation.GELU:
            raise NotImplementedError(
                "Phase 7 Transformer blocks currently implement only "
                "activation='gelu'."
            )

        if (
            isinstance(
                layer_norm_eps,
                bool,
            )
            or not isinstance(
                layer_norm_eps,
                (
                    int,
                    float,
                ),
            )
        ):
            raise TypeError(
                "layer_norm_eps must be numeric."
            )

        normalized_eps = float(
            layer_norm_eps
        )

        if (
            not math.isfinite(
                normalized_eps
            )
            or normalized_eps <= 0.0
        ):
            raise ValueError(
                "layer_norm_eps must be finite and strictly positive."
            )

        if not math.isclose(
            normalized_eps,
            TRANSFORMER_BLOCK_LAYER_NORM_EPS,
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError(
                "Phase 7 freezes layer_norm_eps at "
                f"{TRANSFORMER_BLOCK_LAYER_NORM_EPS}."
            )

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.feed_forward_dim = feed_forward_dim
        self.dropout = normalized_dropout
        self.attention_dropout = normalized_attention_dropout
        self.activation_kind = normalized_activation
        self.causal_attention = causal_attention
        self.norm_first = norm_first
        self.use_bias = use_bias
        self.layer_norm_eps = normalized_eps

        self.attention_layer_norm = nn.LayerNorm(
            model_dim,
            eps=normalized_eps,
            elementwise_affine=True,
        )
        self.self_attention = (
            TransformerMultiheadSelfAttention(
                model_dim=model_dim,
                num_heads=num_heads,
                attention_dropout=(
                    normalized_attention_dropout
                ),
                use_bias=use_bias,
                causal_attention=(
                    causal_attention
                ),
            )
        )
        self.attention_residual_dropout = nn.Dropout(
            p=normalized_dropout
        )

        self.feed_forward_layer_norm = nn.LayerNorm(
            model_dim,
            eps=normalized_eps,
            elementwise_affine=True,
        )
        self.feed_forward = TransformerFeedForward(
            model_dim=model_dim,
            feed_forward_dim=feed_forward_dim,
            dropout=normalized_dropout,
            activation=normalized_activation,
            use_bias=use_bias,
        )
        self.feed_forward_residual_dropout = nn.Dropout(
            p=normalized_dropout
        )

    @classmethod
    def from_config(
        cls,
        config: TransformerSequenceEncoderConfig,
    ) -> "TransformerBlock":
        _validate_config(
            config
        )

        return cls(
            model_dim=config.model_dim,
            num_heads=config.num_heads,
            feed_forward_dim=(
                config.feed_forward_dim
            ),
            dropout=config.dropout,
            attention_dropout=(
                config.attention_dropout
            ),
            activation=config.activation,
            causal_attention=(
                config.causal_attention
            ),
            norm_first=config.norm_first,
            use_bias=config.use_bias,
        )

    @property
    def parameter_dtype(
        self,
    ) -> torch.dtype:
        weight = self.attention_layer_norm.weight

        if weight is None:
            raise RuntimeError(
                "attention_layer_norm.weight is missing."
            )

        return weight.dtype

    @property
    def parameter_device(
        self,
    ) -> torch.device:
        weight = self.attention_layer_norm.weight

        if weight is None:
            raise RuntimeError(
                "attention_layer_norm.weight is missing."
            )

        return weight.device

    @property
    def residual_dropout_active(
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
            f"num_heads={self.num_heads}, "
            f"feed_forward_dim={self.feed_forward_dim}, "
            f"dropout={self.dropout}, "
            f"attention_dropout={self.attention_dropout}, "
            f"activation={self.activation_kind.value!r}, "
            f"causal_attention={self.causal_attention}, "
            f"norm_first={self.norm_first}, "
            f"use_bias={self.use_bias}, "
            f"layer_norm_eps={self.layer_norm_eps}"
        )

    def forward(
        self,
        batch: _CanonicalTransformerBatch,
        masks: TransformerAttentionMasks,
        *,
        layer_index: int,
        relative_position_bias: torch.Tensor | None = None,
        trace_policy: (
            TransformerTracePolicy
            | str
        ) = TransformerTracePolicy.NONE,
    ) -> TransformerBlockResult:
        """
        Apply one pre-norm Transformer block.
        """

        _require_nonnegative_int(
            "layer_index",
            layer_index,
        )
        policy = _normalize_trace_policy(
            trace_policy
        )

        _validate_batch(
            batch,
            model_dim=self.model_dim,
        )
        _validate_masks(
            masks,
            batch,
        )
        _validate_optional_relative_bias(
            relative_position_bias,
            batch=batch,
            num_heads=self.num_heads,
        )
        _validate_submodule_compatibility(
            self,
            batch,
        )

        attention_normalized = _normalize_and_zero(
            self.attention_layer_norm,
            batch.values,
            batch.timestep_mask,
            stage_name=(
                "attention pre-normalization"
            ),
        )

        attention_input_batch = _build_batch_like(
            batch,
            attention_normalized,
            value_stage=(
                TRANSFORMER_SELF_ATTENTION_INPUT_STAGE
            ),
        )

        attention_result: (
            TransformerSelfAttentionResult
        ) = self.self_attention(
            attention_input_batch,
            masks,
            relative_position_bias=(
                relative_position_bias
            ),
            trace_policy=policy,
        )

        after_attention = _apply_residual_branch(
            batch.values,
            attention_result.values,
            self.attention_residual_dropout,
            batch.timestep_mask,
            branch_name="attention",
        )

        feed_forward_normalized = _normalize_and_zero(
            self.feed_forward_layer_norm,
            after_attention,
            batch.timestep_mask,
            stage_name=(
                "feed-forward pre-normalization"
            ),
        )

        feed_forward_output = self.feed_forward(
            feed_forward_normalized,
            batch.timestep_mask,
        )

        block_output = _apply_residual_branch(
            after_attention,
            feed_forward_output,
            self.feed_forward_residual_dropout,
            batch.timestep_mask,
            branch_name="feed-forward",
        )

        output_batch = _build_batch_like(
            batch,
            block_output,
            value_stage=(
                TRANSFORMER_BLOCK_OUTPUT_STAGE
            ),
        )

        layer_trace: TransformerLayerTrace | None

        if attention_result.attention_trace is None:
            layer_trace = None
        else:
            layer_trace = TransformerLayerTrace(
                layer_index=layer_index,
                attention=(
                    attention_result
                    .attention_trace
                ),
            )

        return TransformerBlockResult(
            batch=output_batch,
            layer_index=layer_index,
            trace_policy=policy,
            execution_path=(
                attention_result.execution_path
            ),
            layer_trace=layer_trace,
        )


# =============================================================================
# Construction and functional helpers
# =============================================================================


def build_transformer_block(
    config: TransformerSequenceEncoderConfig,
) -> TransformerBlock:
    """Construct one Phase 7 pre-norm Transformer block from config."""

    return TransformerBlock.from_config(
        config
    )


def apply_transformer_block(
    batch: _CanonicalTransformerBatch,
    block: TransformerBlock,
    masks: TransformerAttentionMasks,
    *,
    layer_index: int,
    relative_position_bias: torch.Tensor | None = None,
    trace_policy: (
        TransformerTracePolicy
        | str
    ) = TransformerTracePolicy.NONE,
) -> TransformerBlockResult:
    """Apply one validated Transformer block."""

    if not isinstance(
        block,
        TransformerBlock,
    ):
        raise TypeError(
            "block must be a TransformerBlock."
        )

    return block(
        batch,
        masks,
        layer_index=layer_index,
        relative_position_bias=(
            relative_position_bias
        ),
        trace_policy=trace_policy,
    )


# Compact aliases for local implementation code.
TemporalTransformerBlock = TransformerBlock
PreNormTransformerBlock = TransformerBlock
TransformerBlockOutput = TransformerBlockResult
build_pre_norm_transformer_block = build_transformer_block
apply_pre_norm_transformer_block = apply_transformer_block


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "TRANSFORMER_BLOCK_IMPLEMENTATION_VERSION",
    "TRANSFORMER_BLOCK_INPUT_STAGES",
    "TRANSFORMER_BLOCK_OUTPUT_STAGE",
    "TRANSFORMER_BLOCK_NORMALIZATION_POLICY",
    "TRANSFORMER_BLOCK_LAYER_NORM_EPS",
    "TRANSFORMER_BLOCK_RESIDUAL_POLICY",
    "TRANSFORMER_BLOCK_RESIDUAL_DROPOUT_POLICY",
    "TRANSFORMER_BLOCK_PADDING_POLICY",
    "TRANSFORMER_BLOCK_ZERO_HISTORY_POLICY",
    "TRANSFORMER_BLOCK_SCIENTIFIC_INTERPRETATION",

    # Runtime result and module.
    "TransformerBlockResult",
    "TransformerBlock",

    # Construction and application helpers.
    "build_transformer_block",
    "apply_transformer_block",

    # Compact aliases.
    "TemporalTransformerBlock",
    "PreNormTransformerBlock",
    "TransformerBlockOutput",
    "build_pre_norm_transformer_block",
    "apply_pre_norm_transformer_block",
)
