"""
Multihead temporal self-attention for Phase 7 Transformer encoders.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    multihead_self_attention.py

The module implements one sequence-preserving self-attention operation over
canonical nonempty node histories:

    [M, T, model_dim] -> [M, T, model_dim]

where ``M`` contains only nonempty source nodes and every row uses canonical
oldest-to-newest logical sequence order.

Execution paths
---------------
``trace_policy='none'``
    Uses ``torch.nn.functional.scaled_dot_product_attention`` with an explicit
    complete mask and ``is_causal=False``. The complete project mask already
    encodes key validity and causal or bidirectional direction visibility.

``trace_policy='summary'`` or ``'full'``
    Uses an explicit scaled-dot-product implementation so pre-dropout
    normalized probabilities can be validated and summarized. ``full`` traces
    are restored to source node/time layout before being stored.

The two routes share:

- separate learned Q, K, V, and output projections;
- identical ``1 / sqrt(head_dim)`` scaling;
- identical primitive attention masks;
- identical optional learned relative-position bias;
- identical attention-probability dropout;
- exact-zero padded-query outputs after output projection.

Mask boundary
-------------
Primitive masks intentionally exclude query validity so every numerical query
row has at least one allowed key. Padded-query outputs are restored to exact
zero after attention and output projection. Retained probability traces use the
semantic mask and therefore contain exact-zero padded-query rows.

Trace boundary
--------------
Retained probabilities are:

- pre-dropout;
- normalized over allowed keys;
- per-head;
- detached;
- source-aligned for full traces;
- descriptive model internals, not causal effects or feature importance.

Zero-history boundary
---------------------
This module must never be invoked for an all-zero-history source batch. The
encoder orchestration layer owns the explicit all-zero short circuit and its
placeholder trace contracts.

Numerical boundary
------------------
Phase 7 initially supports ``torch.float32`` and ``torch.float64``. Inputs,
projection parameters, relative-position bias, and masks must share one device
and compatible dtype. Projection outputs and raw logits are checked before
masking can hide nonfinite values.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
import math
from typing import Final, Self

import torch
from torch import nn
from torch.nn import functional as functional

from ..config import (
    TransformerSequenceEncoderConfig,
)
from .input_adapter import (
    TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES,
)
from .masking import (
    TransformerAttentionMasks,
    apply_transformer_attention_probability_semantics,
    build_transformer_attention_kernel_mask,
    mask_transformer_attention_logits,
    zero_transformer_invalid_query_outputs,
)
from .positional_encoding import (
    TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE,
)
from .schemas import (
    TRANSFORMER_ATTENTION_VALIDATION_ATOL,
    TRANSFORMER_NEAR_ONE_HOT_THRESHOLD,
    TransformerAttentionDirection,
    TransformerAttentionExecutionPath,
    TransformerAttentionProbabilitySemantics,
    TransformerAttentionSummary,
    TransformerAttentionTrace,
    TransformerTracePolicy,
    _CanonicalTransformerBatch,
)
from .sequence_layout import (
    restore_transformer_attention,
)


# =============================================================================
# Module identity and frozen implementation policies
# =============================================================================


TRANSFORMER_SELF_ATTENTION_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_SELF_ATTENTION_INPUT_STAGE: Final[str] = (
    TRANSFORMER_POSITIONAL_ENCODING_OUTPUT_STAGE
)

TRANSFORMER_SELF_ATTENTION_OUTPUT_STAGE: Final[str] = (
    "canonical_self_attention_output"
)

TRANSFORMER_QKV_PROJECTION_POLICY: Final[str] = (
    "separate_query_key_value_linear_projections"
)

TRANSFORMER_ATTENTION_SCALING_POLICY: Final[str] = (
    "inverse_square_root_head_dimension"
)

TRANSFORMER_ATTENTION_FAST_PATH_POLICY: Final[str] = (
    "scaled_dot_product_attention_when_trace_policy_none"
)

TRANSFORMER_ATTENTION_TRACE_PATH_POLICY: Final[str] = (
    "manual_normalized_probability_path_for_summary_or_full_trace"
)

TRANSFORMER_ATTENTION_KERNEL_CAUSAL_FLAG_POLICY: Final[str] = (
    "explicit_complete_mask_and_is_causal_false"
)

TRANSFORMER_ATTENTION_DROPOUT_POLICY: Final[str] = (
    "dropout_on_normalized_probabilities_before_value_aggregation"
)

TRANSFORMER_ATTENTION_TRACE_PROBABILITY_POLICY: Final[str] = (
    "pre_dropout_normalized_semantic_probabilities"
)

TRANSFORMER_SELF_ATTENTION_PADDING_POLICY: Final[str] = (
    "exact_zero_padded_queries_after_output_projection"
)

TRANSFORMER_SELF_ATTENTION_EMPTY_BATCH_POLICY: Final[str] = (
    "reject_and_require_encoder_all_zero_history_short_circuit"
)

TRANSFORMER_SELF_ATTENTION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "contextual_temporal_weighting_not_causal_effect_or_feature_importance"
)


# =============================================================================
# Generic validation helpers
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
            f"Unknown Transformer attention execution path {value!r}; "
            f"expected one of {allowed}."
        ) from error


def _normalize_attention_direction(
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
            f"Unknown Transformer attention direction {value!r}; "
            f"expected one of {allowed}."
        ) from error


def _attention_direction_from_causal_flag(
    causal_attention: bool,
) -> TransformerAttentionDirection:
    _require_boolean(
        "causal_attention",
        causal_attention,
    )

    if causal_attention:
        return TransformerAttentionDirection.CAUSAL

    return TransformerAttentionDirection.BIDIRECTIONAL


def _require_finite_tensor(
    name: str,
    value: torch.Tensor,
    *,
    floating: bool = True,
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

    if floating:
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


def _validate_projection(
    name: str,
    projection: nn.Linear,
    *,
    model_dim: int,
    use_bias: bool,
) -> None:
    if not isinstance(
        projection,
        nn.Linear,
    ):
        raise TypeError(
            f"{name} must be torch.nn.Linear."
        )

    expected_weight_shape = (
        model_dim,
        model_dim,
    )

    if tuple(
        projection.weight.shape
    ) != expected_weight_shape:
        raise RuntimeError(
            f"{name}.weight must have shape {expected_weight_shape}; "
            f"observed {tuple(projection.weight.shape)}."
        )

    _require_supported_dtype(
        f"{name}.weight dtype",
        projection.weight.dtype,
    )

    if not bool(
        torch.isfinite(
            projection.weight
        ).all().item()
    ):
        raise FloatingPointError(
            f"{name}.weight contains non-finite values."
        )

    if use_bias:
        if projection.bias is None:
            raise RuntimeError(
                f"{name} must contain a bias parameter."
            )

        if tuple(
            projection.bias.shape
        ) != (
            model_dim,
        ):
            raise RuntimeError(
                f"{name}.bias must have shape {(model_dim,)}."
            )

        if projection.bias.dtype != projection.weight.dtype:
            raise RuntimeError(
                f"{name}.bias and weight must share one dtype."
            )

        if projection.bias.device != projection.weight.device:
            raise RuntimeError(
                f"{name}.bias and weight must share one device."
            )

        if not bool(
            torch.isfinite(
                projection.bias
            ).all().item()
        ):
            raise FloatingPointError(
                f"{name}.bias contains non-finite values."
            )
    elif projection.bias is not None:
        raise RuntimeError(
            f"{name} must not contain a bias parameter."
        )


def _module_reference_parameter(
    module: nn.Module,
) -> torch.Tensor:
    parameter = next(
        module.parameters(),
        None,
    )

    if parameter is None:
        raise RuntimeError(
            "Multihead self-attention unexpectedly has no parameters."
        )

    return parameter


def _validate_module_against_batch(
    module: "TransformerMultiheadSelfAttention",
    batch: _CanonicalTransformerBatch,
) -> None:
    if not isinstance(
        batch,
        _CanonicalTransformerBatch,
    ):
        raise TypeError(
            "batch must be a _CanonicalTransformerBatch."
        )

    if (
        batch.value_stage
        != TRANSFORMER_SELF_ATTENTION_INPUT_STAGE
    ):
        raise ValueError(
            "Multihead self-attention requires value_stage="
            f"{TRANSFORMER_SELF_ATTENTION_INPUT_STAGE!r}; "
            f"observed {batch.value_stage!r}."
        )

    if batch.nonempty_node_count <= 0:
        raise ValueError(
            "Multihead self-attention received no nonempty histories. "
            "The encoder must use its all-zero-history short circuit."
        )

    if batch.feature_dim != module.model_dim:
        raise ValueError(
            "Canonical batch feature width must match model_dim; "
            f"expected {module.model_dim}, observed {batch.feature_dim}."
        )

    _require_supported_dtype(
        "Canonical batch dtype",
        batch.dtype,
    )
    _require_exact_zero_padding(
        "Canonical self-attention input",
        batch.values,
        batch.timestep_mask,
    )

    for name, projection in (
        (
            "query_projection",
            module.query_projection,
        ),
        (
            "key_projection",
            module.key_projection,
        ),
        (
            "value_projection",
            module.value_projection,
        ),
        (
            "output_projection",
            module.output_projection,
        ),
    ):
        _validate_projection(
            name,
            projection,
            model_dim=module.model_dim,
            use_bias=module.use_bias,
        )

    reference = _module_reference_parameter(
        module
    )

    if reference.dtype != batch.dtype:
        raise ValueError(
            "Self-attention parameters and canonical values must share one "
            f"dtype; observed parameter dtype {reference.dtype} and batch "
            f"dtype {batch.dtype}."
        )

    if reference.device != batch.device:
        raise ValueError(
            "Self-attention parameters and canonical values must share one "
            f"device; observed parameter device {reference.device} and batch "
            f"device {batch.device}."
        )


def _validate_masks_against_batch(
    masks: TransformerAttentionMasks,
    batch: _CanonicalTransformerBatch,
    *,
    expected_direction: TransformerAttentionDirection,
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
            "Attention masks and canonical batch must share nonempty-node "
            "count."
        )

    if masks.sequence_length != batch.sequence_length:
        raise ValueError(
            "Attention masks and canonical batch must share sequence length."
        )

    if masks.device != batch.device:
        raise ValueError(
            "Attention masks and canonical batch must share one device."
        )

    if not torch.equal(
        masks.key_validity,
        batch.timestep_mask,
    ):
        raise ValueError(
            "Attention key validity must exactly match the canonical "
            "timestep mask."
        )

    if not torch.equal(
        masks.query_validity,
        batch.timestep_mask,
    ):
        raise ValueError(
            "Attention query validity must exactly match the canonical "
            "timestep mask."
        )

    if masks.attention_direction != expected_direction:
        raise ValueError(
            "Attention-mask direction does not match the configured "
            "self-attention architecture."
        )

    if masks.has_fully_masked_primitive_rows:
        raise ValueError(
            "Primitive attention masks must not contain fully masked rows."
        )


def _validate_relative_position_bias(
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
            "relative_position_bias and canonical values must share one "
            "dtype."
        )

    if relative_position_bias.device != batch.device:
        raise ValueError(
            "relative_position_bias and canonical values must share one "
            "device."
        )

    _require_finite_tensor(
        "relative_position_bias",
        relative_position_bias,
    )


# =============================================================================
# Local result contract
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerSelfAttentionResult:
    """
    Canonical self-attention output and optional detached public trace.

    ``batch`` preserves canonical layout metadata and autograd. ``trace`` is
    detached by the shared trace schema.
    """

    batch: _CanonicalTransformerBatch

    trace_policy: (
        TransformerTracePolicy
        | str
    )

    execution_path: (
        TransformerAttentionExecutionPath
        | str
    )

    attention_trace: TransformerAttentionTrace | None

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
            != TRANSFORMER_SELF_ATTENTION_OUTPUT_STAGE
        ):
            raise ValueError(
                "Self-attention result batch has unexpected value_stage."
            )

        trace_policy = _normalize_trace_policy(
            self.trace_policy
        )
        execution_path = _normalize_execution_path(
            self.execution_path
        )

        if trace_policy == TransformerTracePolicy.NONE:
            if (
                execution_path
                != TransformerAttentionExecutionPath.SDPA_FAST
            ):
                raise ValueError(
                    "trace_policy='none' requires the SDPA fast path."
                )

            if self.attention_trace is not None:
                raise ValueError(
                    "trace_policy='none' must not retain an attention trace."
                )
        else:
            if (
                execution_path
                != TransformerAttentionExecutionPath.MANUAL_PROBABILITY
            ):
                raise ValueError(
                    "summary/full tracing requires the manual probability "
                    "execution path."
                )

            if not isinstance(
                self.attention_trace,
                TransformerAttentionTrace,
            ):
                raise TypeError(
                    "summary/full tracing requires TransformerAttentionTrace."
                )

            if self.attention_trace.trace_policy != trace_policy:
                raise ValueError(
                    "attention_trace.trace_policy must match result policy."
                )

            if not self.attention_trace.contains_computed_probabilities:
                raise ValueError(
                    "Executed attention traces must contain computed "
                    "probability metrics."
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
# Head transforms and summary construction
# =============================================================================


def _split_attention_heads(
    values: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    _require_finite_tensor(
        "Projected attention values",
        values,
    )

    if values.ndim != 3:
        raise ValueError(
            "Projected attention values must have shape [M, T, model_dim]."
        )

    node_count = int(
        values.shape[0]
    )
    sequence_length = int(
        values.shape[1]
    )
    model_dim = int(
        values.shape[2]
    )

    if model_dim != num_heads * head_dim:
        raise ValueError(
            "Projected attention width must equal num_heads * head_dim."
        )

    return (
        values
        .reshape(
            node_count,
            sequence_length,
            num_heads,
            head_dim,
        )
        .transpose(
            1,
            2,
        )
        .contiguous()
    )


def _merge_attention_heads(
    values: torch.Tensor,
    *,
    model_dim: int,
) -> torch.Tensor:
    _require_finite_tensor(
        "Attention head output",
        values,
    )

    if values.ndim != 4:
        raise ValueError(
            "Attention head output must have shape [M, heads, T, head_dim]."
        )

    node_count = int(
        values.shape[0]
    )
    num_heads = int(
        values.shape[1]
    )
    sequence_length = int(
        values.shape[2]
    )
    head_dim = int(
        values.shape[3]
    )

    if num_heads * head_dim != model_dim:
        raise ValueError(
            "Attention head dimensions do not reconstruct model_dim."
        )

    return (
        values
        .transpose(
            1,
            2,
        )
        .contiguous()
        .reshape(
            node_count,
            sequence_length,
            model_dim,
        )
    )


def summarize_transformer_attention_probabilities(
    probabilities: torch.Tensor,
    masks: TransformerAttentionMasks,
    *,
    near_one_hot_threshold: float = (
        TRANSFORMER_NEAR_ONE_HOT_THRESHOLD
    ),
) -> TransformerAttentionSummary:
    """
    Build detached scalar diagnostics from semantic pre-dropout probabilities.
    """

    if not isinstance(
        masks,
        TransformerAttentionMasks,
    ):
        raise TypeError(
            "masks must be TransformerAttentionMasks."
        )

    threshold = float(
        near_one_hot_threshold
    )

    if (
        not math.isfinite(
            threshold
        )
        or threshold < 0.0
        or threshold > 1.0
    ):
        raise ValueError(
            "near_one_hot_threshold must lie in [0, 1]."
        )

    semantic = (
        apply_transformer_attention_probability_semantics(
            probabilities,
            masks,
            atol=TRANSFORMER_ATTENTION_VALIDATION_ATOL,
        )
        .detach()
        .to(
            dtype=torch.float64
        )
    )

    num_heads = int(
        semantic.shape[1]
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

    valid_query_count = int(
        valid_rows.sum().item()
    )

    if valid_query_count == 0:
        return TransformerAttentionSummary(
            valid_query_count=0,
            mean_entropy=None,
            mean_normalized_entropy=None,
            mean_max_probability=None,
            maximum_row_normalization_error=None,
            maximum_invalid_key_mass=None,
            maximum_padded_query_mass=None,
            maximum_future_mass=None,
            near_one_hot_fraction=None,
            near_one_hot_threshold=threshold,
        )

    safe_probabilities = torch.where(
        semantic > 0.0,
        semantic,
        torch.ones_like(
            semantic
        ),
    )

    entropy = (
        -torch.sum(
            torch.where(
                semantic > 0.0,
                semantic
                * torch.log(
                    safe_probabilities
                ),
                torch.zeros_like(
                    semantic
                ),
            ),
            dim=-1,
        )
    ).clamp_min(
        0.0
    )

    allowed_counts = (
        masks
        .semantic_allowed
        .sum(
            dim=-1
        )
        .unsqueeze(
            1
        )
        .expand(
            masks.nonempty_node_count,
            num_heads,
            masks.sequence_length,
        )
        .to(
            dtype=torch.float64
        )
    )

    normalizer = torch.log(
        allowed_counts.clamp_min(
            1.0
        )
    )

    normalized_entropy = torch.where(
        normalizer > 0.0,
        entropy / normalizer,
        torch.zeros_like(
            entropy
        ),
    ).clamp(
        min=0.0,
        max=1.0,
    )

    row_maximum = semantic.max(
        dim=-1
    ).values.clamp(
        min=0.0,
        max=1.0,
    )

    row_sums = semantic.sum(
        dim=-1
    )

    row_error = torch.abs(
        row_sums[
            valid_rows
        ]
        - 1.0
    )

    invalid_key_mask = (
        ~masks
        .key_validity
        .unsqueeze(
            1
        )
        .unsqueeze(
            2
        )
        .expand_as(
            semantic
        )
    )

    invalid_key_mass = semantic.masked_fill(
        ~invalid_key_mask,
        0.0,
    ).sum(
        dim=-1
    )

    padded_query_rows = (
        ~masks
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

    if bool(
        padded_query_rows.any().item()
    ):
        maximum_padded_query_mass = float(
            row_sums[
                padded_query_rows
            ].max().item()
        )
    else:
        maximum_padded_query_mass = 0.0

    if masks.attention_direction == TransformerAttentionDirection.CAUSAL:
        future = torch.triu(
            torch.ones(
                masks.sequence_length,
                masks.sequence_length,
                dtype=torch.bool,
                device=semantic.device,
            ),
            diagonal=1,
        )

        future_mass = semantic.masked_fill(
            ~future
            .unsqueeze(
                0
            )
            .unsqueeze(
                0
            ),
            0.0,
        ).sum(
            dim=-1
        )

        maximum_future_mass: float | None = float(
            future_mass.max().item()
        )
    else:
        maximum_future_mass = None

    near_one_hot = (
        row_maximum[
            valid_rows
        ]
        >= threshold
    ).to(
        dtype=torch.float64
    )

    return TransformerAttentionSummary(
        valid_query_count=valid_query_count,
        mean_entropy=float(
            entropy[
                valid_rows
            ].mean().item()
        ),
        mean_normalized_entropy=float(
            normalized_entropy[
                valid_rows
            ].mean().item()
        ),
        mean_max_probability=float(
            row_maximum[
                valid_rows
            ].mean().item()
        ),
        maximum_row_normalization_error=float(
            row_error.max().item()
        ),
        maximum_invalid_key_mass=float(
            invalid_key_mass.max().item()
        ),
        maximum_padded_query_mass=(
            maximum_padded_query_mass
        ),
        maximum_future_mass=maximum_future_mass,
        near_one_hot_fraction=float(
            near_one_hot.mean().item()
        ),
        near_one_hot_threshold=threshold,
    )


def build_transformer_attention_trace(
    probabilities: torch.Tensor,
    masks: TransformerAttentionMasks,
    layout: _CanonicalTransformerBatch,
    *,
    trace_policy: TransformerTracePolicy | str,
) -> TransformerAttentionTrace | None:
    """
    Build an optional detached summary or source-aligned full trace.
    """

    policy = _normalize_trace_policy(
        trace_policy
    )

    if policy == TransformerTracePolicy.NONE:
        return None

    if not isinstance(
        layout,
        _CanonicalTransformerBatch,
    ):
        raise TypeError(
            "layout must be a _CanonicalTransformerBatch."
        )

    if (
        layout.nonempty_node_count
        != masks.nonempty_node_count
        or layout.sequence_length
        != masks.sequence_length
    ):
        raise ValueError(
            "Trace layout and attention masks must align."
        )

    semantic_probabilities = (
        apply_transformer_attention_probability_semantics(
            probabilities,
            masks,
            atol=TRANSFORMER_ATTENTION_VALIDATION_ATOL,
        )
    )

    summary = (
        summarize_transformer_attention_probabilities(
            semantic_probabilities,
            masks,
        )
    )

    retained_probabilities: torch.Tensor | None

    if policy == TransformerTracePolicy.FULL:
        retained_probabilities = (
            restore_transformer_attention(
                semantic_probabilities.detach(),
                layout,
            )
        )
    else:
        retained_probabilities = None

    return TransformerAttentionTrace(
        trace_policy=policy,
        probabilities=retained_probabilities,
        summary=summary,
        probability_semantics=(
            TransformerAttentionProbabilitySemantics
            .PRE_DROPOUT_NORMALIZED
        ),
        contains_computed_probabilities=True,
        source_aligned=True,
        detached=True,
        head_averaged=False,
        all_zero_placeholder_used=False,
    )


# =============================================================================
# Multihead self-attention module
# =============================================================================


class TransformerMultiheadSelfAttention(
    nn.Module
):
    """
    Separate-projection temporal self-attention over one canonical batch.
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        *,
        attention_dropout: float = 0.0,
        use_bias: bool = True,
        causal_attention: bool = True,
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

        if model_dim % num_heads != 0:
            raise ValueError(
                "model_dim must be divisible by num_heads."
            )

        normalized_dropout = _require_probability(
            "attention_dropout",
            attention_dropout,
        )
        _require_boolean(
            "use_bias",
            use_bias,
        )
        direction = (
            _attention_direction_from_causal_flag(
                causal_attention
            )
        )

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.attention_dropout = normalized_dropout
        self.use_bias = use_bias
        self.causal_attention = causal_attention
        self.attention_direction = direction
        self.scale = 1.0 / math.sqrt(
            float(
                self.head_dim
            )
        )

        self.query_projection = nn.Linear(
            model_dim,
            model_dim,
            bias=use_bias,
        )
        self.key_projection = nn.Linear(
            model_dim,
            model_dim,
            bias=use_bias,
        )
        self.value_projection = nn.Linear(
            model_dim,
            model_dim,
            bias=use_bias,
        )
        self.output_projection = nn.Linear(
            model_dim,
            model_dim,
            bias=use_bias,
        )

    @classmethod
    def from_config(
        cls,
        config: TransformerSequenceEncoderConfig,
    ) -> "TransformerMultiheadSelfAttention":
        _validate_config(
            config
        )

        return cls(
            model_dim=config.model_dim,
            num_heads=config.num_heads,
            attention_dropout=(
                config.attention_dropout
            ),
            use_bias=config.use_bias,
            causal_attention=(
                config.causal_attention
            ),
        )

    @property
    def parameter_dtype(
        self,
    ) -> torch.dtype:
        return _module_reference_parameter(
            self
        ).dtype

    @property
    def parameter_device(
        self,
    ) -> torch.device:
        return _module_reference_parameter(
            self
        ).device

    @property
    def attention_dropout_active(
        self,
    ) -> bool:
        return (
            self.training
            and self.attention_dropout > 0.0
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"model_dim={self.model_dim}, "
            f"num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}, "
            f"attention_dropout={self.attention_dropout}, "
            f"use_bias={self.use_bias}, "
            f"attention_direction={self.attention_direction.value!r}"
        )

    def _project_qkv(
        self,
        values: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        query = self.query_projection(
            values
        )
        key = self.key_projection(
            values
        )
        value = self.value_projection(
            values
        )

        for name, projected in (
            (
                "query projection output",
                query,
            ),
            (
                "key projection output",
                key,
            ),
            (
                "value projection output",
                value,
            ),
        ):
            _require_finite_tensor(
                name,
                projected,
            )

        return (
            _split_attention_heads(
                query,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
            ),
            _split_attention_heads(
                key,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
            ),
            _split_attention_heads(
                value,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
            ),
        )

    def _forward_sdpa(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        masks: TransformerAttentionMasks,
        *,
        relative_position_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        kernel_mask = (
            build_transformer_attention_kernel_mask(
                masks,
                num_heads=self.num_heads,
                dtype=query.dtype,
                relative_position_bias=(
                    relative_position_bias
                ),
            )
        )

        dropout_probability = (
            self.attention_dropout
            if self.training
            else 0.0
        )

        output = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=kernel_mask,
            dropout_p=dropout_probability,
            is_causal=False,
        )

        _require_finite_tensor(
            "SDPA attention output",
            output,
        )

        return output

    def _forward_manual(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        masks: TransformerAttentionMasks,
        layout: _CanonicalTransformerBatch,
        *,
        relative_position_bias: torch.Tensor | None,
        trace_policy: TransformerTracePolicy,
    ) -> tuple[
        torch.Tensor,
        TransformerAttentionTrace,
    ]:
        logits = torch.matmul(
            query,
            key.transpose(
                -2,
                -1,
            ),
        ) * self.scale

        _require_finite_tensor(
            "Raw scaled attention logits",
            logits,
        )

        masked_logits = (
            mask_transformer_attention_logits(
                logits,
                masks,
                relative_position_bias=(
                    relative_position_bias
                ),
            )
        )

        primitive_probabilities = torch.softmax(
            masked_logits,
            dim=-1,
        )

        if not bool(
            torch.isfinite(
                primitive_probabilities
            ).all().item()
        ):
            raise FloatingPointError(
                "Manual attention softmax produced non-finite "
                "probabilities."
            )

        semantic_probabilities = (
            apply_transformer_attention_probability_semantics(
                primitive_probabilities,
                masks,
                atol=(
                    TRANSFORMER_ATTENTION_VALIDATION_ATOL
                ),
            )
        )

        trace = build_transformer_attention_trace(
            semantic_probabilities,
            masks,
            layout,
            trace_policy=trace_policy,
        )

        assert trace is not None

        dropped_probabilities = functional.dropout(
            primitive_probabilities,
            p=self.attention_dropout,
            training=self.training,
        )

        if not bool(
            torch.isfinite(
                dropped_probabilities
            ).all().item()
        ):
            raise FloatingPointError(
                "Attention-probability dropout produced non-finite values."
            )

        output = torch.matmul(
            dropped_probabilities,
            value,
        )

        _require_finite_tensor(
            "Manual attention output",
            output,
        )

        return output, trace

    def forward(
        self,
        batch: _CanonicalTransformerBatch,
        masks: TransformerAttentionMasks,
        *,
        relative_position_bias: torch.Tensor | None = None,
        trace_policy: (
            TransformerTracePolicy
            | str
        ) = TransformerTracePolicy.NONE,
    ) -> TransformerSelfAttentionResult:
        """
        Execute one canonical multihead self-attention operation.
        """

        policy = _normalize_trace_policy(
            trace_policy
        )

        _validate_module_against_batch(
            self,
            batch,
        )
        _validate_masks_against_batch(
            masks,
            batch,
            expected_direction=(
                self.attention_direction
            ),
        )
        _validate_relative_position_bias(
            relative_position_bias,
            batch=batch,
            num_heads=self.num_heads,
        )

        query, key, value = self._project_qkv(
            batch.values
        )

        if policy == TransformerTracePolicy.NONE:
            attention_heads = self._forward_sdpa(
                query,
                key,
                value,
                masks,
                relative_position_bias=(
                    relative_position_bias
                ),
            )
            trace = None
            execution_path = (
                TransformerAttentionExecutionPath
                .SDPA_FAST
            )
        else:
            attention_heads, trace = (
                self._forward_manual(
                    query,
                    key,
                    value,
                    masks,
                    batch,
                    relative_position_bias=(
                        relative_position_bias
                    ),
                    trace_policy=policy,
                )
            )
            execution_path = (
                TransformerAttentionExecutionPath
                .MANUAL_PROBABILITY
            )

        merged = _merge_attention_heads(
            attention_heads,
            model_dim=self.model_dim,
        )

        projected = self.output_projection(
            merged
        )

        _require_finite_tensor(
            "Self-attention output projection",
            projected,
        )

        output_values = (
            zero_transformer_invalid_query_outputs(
                projected,
                masks,
            )
        )

        _require_exact_zero_padding(
            "Self-attention output",
            output_values,
            batch.timestep_mask,
        )

        output_batch = _CanonicalTransformerBatch(
            values=output_values,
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
                TRANSFORMER_SELF_ATTENTION_OUTPUT_STAGE
            ),
        )

        return TransformerSelfAttentionResult(
            batch=output_batch,
            trace_policy=policy,
            execution_path=execution_path,
            attention_trace=trace,
        )


# =============================================================================
# Construction and functional helpers
# =============================================================================


def build_transformer_multihead_self_attention(
    config: TransformerSequenceEncoderConfig,
) -> TransformerMultiheadSelfAttention:
    """Construct Phase 7 self-attention from canonical configuration."""

    return TransformerMultiheadSelfAttention.from_config(
        config
    )


def apply_transformer_multihead_self_attention(
    batch: _CanonicalTransformerBatch,
    attention: TransformerMultiheadSelfAttention,
    masks: TransformerAttentionMasks,
    *,
    relative_position_bias: torch.Tensor | None = None,
    trace_policy: (
        TransformerTracePolicy
        | str
    ) = TransformerTracePolicy.NONE,
) -> TransformerSelfAttentionResult:
    """Apply one validated self-attention module to a canonical batch."""

    if not isinstance(
        attention,
        TransformerMultiheadSelfAttention,
    ):
        raise TypeError(
            "attention must be a TransformerMultiheadSelfAttention."
        )

    return attention(
        batch,
        masks,
        relative_position_bias=relative_position_bias,
        trace_policy=trace_policy,
    )


# Compact aliases used by local implementation code.
MultiheadSelfAttention = TransformerMultiheadSelfAttention
TemporalMultiheadSelfAttention = TransformerMultiheadSelfAttention
SelfAttentionResult = TransformerSelfAttentionResult
build_multihead_self_attention = (
    build_transformer_multihead_self_attention
)
apply_multihead_self_attention = (
    apply_transformer_multihead_self_attention
)


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "TRANSFORMER_SELF_ATTENTION_IMPLEMENTATION_VERSION",
    "TRANSFORMER_SELF_ATTENTION_INPUT_STAGE",
    "TRANSFORMER_SELF_ATTENTION_OUTPUT_STAGE",
    "TRANSFORMER_QKV_PROJECTION_POLICY",
    "TRANSFORMER_ATTENTION_SCALING_POLICY",
    "TRANSFORMER_ATTENTION_FAST_PATH_POLICY",
    "TRANSFORMER_ATTENTION_TRACE_PATH_POLICY",
    "TRANSFORMER_ATTENTION_KERNEL_CAUSAL_FLAG_POLICY",
    "TRANSFORMER_ATTENTION_DROPOUT_POLICY",
    "TRANSFORMER_ATTENTION_TRACE_PROBABILITY_POLICY",
    "TRANSFORMER_SELF_ATTENTION_PADDING_POLICY",
    "TRANSFORMER_SELF_ATTENTION_EMPTY_BATCH_POLICY",
    "TRANSFORMER_SELF_ATTENTION_SCIENTIFIC_INTERPRETATION",

    # Runtime result and module.
    "TransformerSelfAttentionResult",
    "TransformerMultiheadSelfAttention",

    # Summary and trace helpers.
    "summarize_transformer_attention_probabilities",
    "build_transformer_attention_trace",

    # Construction and application helpers.
    "build_transformer_multihead_self_attention",
    "apply_transformer_multihead_self_attention",

    # Compact aliases.
    "MultiheadSelfAttention",
    "TemporalMultiheadSelfAttention",
    "SelfAttentionResult",
    "build_multihead_self_attention",
    "apply_multihead_self_attention",
)
