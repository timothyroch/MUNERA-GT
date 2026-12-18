"""
Complete Phase 7 temporal Transformer sequence encoder.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    transformer_encoder.py

Public boundary
--------------------------
The encoder preserves the common temporal-memory contract:

    HistoricalSequenceInputs
        -> TransformerSequenceEncoder
        -> TemporalSequenceEncoding [N, T, H]

It does not introduce a pooled state, terminal recurrent state, hazard query,
graph message, prediction head, or implicit calendar-time interpretation.

Execution pipeline
------------------
For a source batch containing at least one nonempty history:

1. validate source/module compatibility and any explicit parameter snapshot;
2. canonicalize each nonempty history to a right-padded valid prefix;
3. apply the always-learned input projection;
4. apply the configured logical positional policy;
5. construct the complete explicit attention mask;
6. execute ``num_layers`` pre-norm Transformer blocks;
7. apply the mandatory final LayerNorm;
8. restore the encoded sequence to the original source node/time layout;
9. build execution metadata, provenance, and optional source-aligned traces.

All-zero-history boundary
-------------------------
When every source node has zero valid history:

- module/source and explicit snapshot validation still run;
- no input projection, position module, attention kernel, block, or final
  normalization executes;
- the public output is exact zero ``[N, T, model_dim]``;
- execution metadata records ``all_zero_short_circuit``;
- summary tracing retains one empty summary per configured layer;
- full tracing additionally retains exact-zero source-aligned placeholders,
  explicitly marked as not computed.

Trace paths
-----------
``trace_policy='none'``
    Every layer uses the SDPA fast path and no layer traces are retained.

``trace_policy='summary'`` or ``'full'``
    Every layer uses the manual probability path so pre-dropout normalized
    probabilities can be summarized. ``full`` additionally retains detached,
    per-head, source-aligned tensors ``[N, heads, T, T]``.

Padding boundary
----------------
Padded timesteps and zero-history rows are exact zero in the public output.
Exact-zero restoration is applied after final normalization and again through
source-layout restoration.

Numerical boundary
------------------
Phase 7 initially guarantees ``torch.float32`` and ``torch.float64``. The
source history and every floating module parameter must share one dtype and
device. Nonfinite parameter values are rejected before an all-zero shortcut
can hide them.

Provenance boundary
-------------------
Ordinary forward execution never hashes parameters automatically. A caller may
supply an explicit ``MemoryParameterSnapshotProvenance``; it is validated
against the current module before execution or early return.

Interpretation
--------------
The output is a learned contextual temporal representation. Attention traces
are descriptive model internals, not causal effects, feature importance,
mechanistic explanations, or calibrated uncertainty.
"""

from __future__ import annotations

import math
from typing import Final

import torch
from torch import nn

from ..config import (
    MemoryActivation,
    TransformerPositionalEncodingKind,
    TransformerSequenceEncoderConfig,
)
from ..schemas.history_inputs import (
    HistoricalSequenceInputs,
)
from ..schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoderKind,
    TemporalSequenceEncoding,
)
from ._provenance import (
    TRANSFORMER_CANONICALIZATION_VERSION,
    build_parameter_snapshot_provenance,
    build_transformer_computation_provenance,
    validate_parameter_snapshot_provenance,
    validate_transformer_module_source_compatibility,
)
from .input_adapter import (
    TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES,
    TransformerInputAdapter,
    build_transformer_input_adapter,
)
from .masking import (
    TransformerAttentionMasks,
    build_transformer_attention_masks_from_config,
)
from .positional_encoding import (
    TransformerPositionEncoding,
    build_transformer_attention_position_bias,
    build_transformer_position_encoding,
)
from .schemas import (
    TransformerAttentionDirection,
    TransformerAttentionExecutionPath,
    TransformerAttentionSummary,
    TransformerAttentionTrace,
    TransformerCanonicalPaddingPolicy,
    TransformerEncoderRun,
    TransformerExecutionMetadata,
    TransformerLayerTrace,
    TransformerTracePolicy,
    _CanonicalTransformerBatch,
)
from .sequence_layout import (
    canonicalize_transformer_history,
    derive_transformer_history_lengths,
    partition_transformer_history_nodes,
    restore_transformer_sequence,
)
from .transformer_block import (
    TRANSFORMER_BLOCK_LAYER_NORM_EPS,
    TransformerBlock,
    build_transformer_block,
)


# =============================================================================
# Module identity and frozen implementation policies
# =============================================================================


TRANSFORMER_SEQUENCE_ENCODER_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_SEQUENCE_ENCODER_OUTPUT_NAME: Final[str] = (
    "transformer_temporal_sequence_encoding"
)

TRANSFORMER_SEQUENCE_ENCODER_RUN_NAME: Final[str] = (
    "transformer_sequence_encoder_run"
)

TRANSFORMER_SEQUENCE_ENCODER_PIPELINE: Final[tuple[str, ...]] = (
    "source_validation",
    "canonicalization",
    "input_adapter",
    "positional_policy",
    "explicit_attention_masks",
    "transformer_blocks",
    "final_layer_norm",
    "source_layout_restoration",
    "provenance_and_trace_packaging",
)

TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_POLICY: Final[str] = (
    "mandatory_affine_layer_norm_after_last_transformer_block"
)

TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_EPS: Final[float] = (
    TRANSFORMER_BLOCK_LAYER_NORM_EPS
)

TRANSFORMER_SEQUENCE_ENCODER_PADDING_POLICY: Final[str] = (
    "exact_zero_source_padding_and_zero_history_rows"
)

TRANSFORMER_SEQUENCE_ENCODER_ZERO_HISTORY_POLICY: Final[str] = (
    "validate_then_skip_all_trainable_and_normalization_stages"
)

TRANSFORMER_SEQUENCE_ENCODER_PARAMETER_SNAPSHOT_POLICY: Final[str] = (
    "optional_explicit_snapshot_never_automatic"
)

TRANSFORMER_SEQUENCE_ENCODER_TRACE_POLICY: Final[str] = (
    "none_sdpa_summary_or_full_manual_probability_all_layers"
)

TRANSFORMER_SEQUENCE_ENCODER_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "contextual_temporal_sequence_representation_not_pooling_or_causal_explanation"
)


# =============================================================================
# Generic validation helpers
# =============================================================================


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

    if not config.norm_first:
        raise NotImplementedError(
            "Phase 7 Transformer sequence encoding currently implements "
            "only norm_first=True pre-norm blocks."
        )

    if config.activation != MemoryActivation.GELU:
        raise NotImplementedError(
            "Phase 7 Transformer sequence encoding currently implements "
            "only activation='gelu'."
        )

    if (
        config.positional_encoding
        == TransformerPositionalEncodingKind.RELATIVE_TIME_MLP
    ):
        raise NotImplementedError(
            "Phase 7 does not implement relative_time_mlp positional "
            "encoding."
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


def _validate_all_floating_parameters(
    module: nn.Module,
) -> None:
    """
    Validate finite, strided, non-meta floating parameter state.

    This runs before the all-zero-history shortcut so invalid parameters cannot
    be hidden by a batch that performs no trainable computation.
    """

    if not isinstance(
        module,
        nn.Module,
    ):
        raise TypeError(
            "module must be a torch.nn.Module."
        )

    reference_dtype: torch.dtype | None = None
    reference_device: torch.device | None = None

    for name, parameter in module.named_parameters():
        if not parameter.dtype.is_floating_point:
            continue

        if parameter.is_meta:
            raise ValueError(
                f"Transformer parameter {name!r} cannot reside on the meta "
                "device."
            )

        if parameter.layout != torch.strided:
            raise ValueError(
                f"Transformer parameter {name!r} must use strided layout."
            )

        if parameter.dtype not in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES:
            supported = tuple(
                str(
                    dtype
                )
                for dtype in TRANSFORMER_INPUT_ADAPTER_SUPPORTED_DTYPES
            )
            raise ValueError(
                f"Transformer parameter {name!r} must use one of "
                f"{supported}; observed {parameter.dtype}."
            )

        if reference_dtype is None:
            reference_dtype = parameter.dtype
            reference_device = parameter.device
        else:
            if parameter.dtype != reference_dtype:
                raise ValueError(
                    "All floating Transformer parameters must share one "
                    f"dtype; parameter {name!r} uses {parameter.dtype}, "
                    f"expected {reference_dtype}."
                )

            if parameter.device != reference_device:
                raise ValueError(
                    "All floating Transformer parameters must share one "
                    f"device; parameter {name!r} uses {parameter.device}, "
                    f"expected {reference_device}."
                )

        if not bool(
            torch.isfinite(
                parameter
            ).all().item()
        ):
            raise FloatingPointError(
                f"Transformer parameter {name!r} contains non-finite values."
            )


def _validate_uniform_training_state(
    encoder: "TransformerSequenceEncoder",
) -> None:
    """
    Prevent runtime metadata from describing a mixed train/eval module tree.
    """

    expected = encoder.training

    for layer_index, block in enumerate(
        encoder.blocks
    ):
        named_states = {
            "block": block.training,
            "self_attention": block.self_attention.training,
            "attention_residual_dropout": (
                block.attention_residual_dropout.training
            ),
            "feed_forward": block.feed_forward.training,
            "feed_forward_activation_dropout": (
                block.feed_forward.activation_dropout.training
            ),
            "feed_forward_residual_dropout": (
                block.feed_forward_residual_dropout.training
            ),
        }

        inconsistent = {
            name: state
            for name, state in named_states.items()
            if state != expected
        }

        if inconsistent:
            raise ValueError(
                "Transformer encoder contains mixed train/eval states in "
                f"layer {layer_index}: expected training={expected}, "
                f"observed {inconsistent}."
            )


def _validate_final_layer_norm(
    layer_norm: nn.LayerNorm,
    *,
    model_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if not isinstance(
        layer_norm,
        nn.LayerNorm,
    ):
        raise TypeError(
            "final_layer_norm must be torch.nn.LayerNorm."
        )

    if tuple(
        layer_norm.normalized_shape
    ) != (
        model_dim,
    ):
        raise RuntimeError(
            "final_layer_norm.normalized_shape does not match model_dim."
        )

    if not math.isclose(
        float(
            layer_norm.eps
        ),
        TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_EPS,
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise RuntimeError(
            "final_layer_norm.eps does not match the frozen Phase 7 value."
        )

    if not layer_norm.elementwise_affine:
        raise RuntimeError(
            "final_layer_norm must use affine parameters."
        )

    if layer_norm.weight is None or layer_norm.bias is None:
        raise RuntimeError(
            "final_layer_norm requires weight and bias parameters."
        )

    for name, parameter in (
        (
            "final_layer_norm.weight",
            layer_norm.weight,
        ),
        (
            "final_layer_norm.bias",
            layer_norm.bias,
        ),
    ):
        if tuple(
            parameter.shape
        ) != (
            model_dim,
        ):
            raise RuntimeError(
                f"{name} must have shape {(model_dim,)}."
            )

        if parameter.dtype != dtype:
            raise ValueError(
                f"{name} and source history must share one dtype."
            )

        if parameter.device != device:
            raise ValueError(
                f"{name} and source history must share one device."
            )

        if not bool(
            torch.isfinite(
                parameter
            ).all().item()
        ):
            raise FloatingPointError(
                f"{name} contains non-finite values."
            )


def _attention_direction(
    config: TransformerSequenceEncoderConfig,
) -> TransformerAttentionDirection:
    if config.causal_attention:
        return TransformerAttentionDirection.CAUSAL

    return TransformerAttentionDirection.BIDIRECTIONAL


def _execution_path(
    *,
    trace_policy: TransformerTracePolicy,
    all_zero: bool,
) -> TransformerAttentionExecutionPath:
    if all_zero:
        return TransformerAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT

    if trace_policy == TransformerTracePolicy.NONE:
        return TransformerAttentionExecutionPath.SDPA_FAST

    return TransformerAttentionExecutionPath.MANUAL_PROBABILITY


def _validate_source_and_module(
    encoder: "TransformerSequenceEncoder",
    source_history: HistoricalSequenceInputs,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None,
) -> None:
    if not isinstance(
        source_history,
        HistoricalSequenceInputs,
    ):
        raise TypeError(
            "source_history must be a HistoricalSequenceInputs."
        )

    _validate_all_floating_parameters(
        encoder
    )

    validate_transformer_module_source_compatibility(
        encoder,
        source_history,
        expected_input_dim=encoder.config.input_dim,
    )

    validate_parameter_snapshot_provenance(
        encoder,
        parameter_snapshot,
    )

    _validate_uniform_training_state(
        encoder
    )

    _validate_final_layer_norm(
        encoder.final_layer_norm,
        model_dim=encoder.config.model_dim,
        dtype=source_history.dtype,
        device=source_history.device,
    )


# =============================================================================
# Runtime metadata and all-zero trace construction
# =============================================================================


def build_transformer_execution_metadata(
    *,
    source_history: HistoricalSequenceInputs,
    config: TransformerSequenceEncoderConfig,
    trace_policy: TransformerTracePolicy | str,
    training: bool,
) -> TransformerExecutionMetadata:
    """Build validated source-aligned execution metadata for one run."""

    if not isinstance(
        source_history,
        HistoricalSequenceInputs,
    ):
        raise TypeError(
            "source_history must be a HistoricalSequenceInputs."
        )

    _validate_config_object(
        config
    )

    if not isinstance(
        training,
        bool,
    ):
        raise TypeError(
            "training must be a Boolean."
        )

    policy = _normalize_trace_policy(
        trace_policy
    )

    history_lengths = derive_transformer_history_lengths(
        source_history.timestep_mask
    )
    (
        nonempty_node_indices,
        zero_history_node_indices,
    ) = partition_transformer_history_nodes(
        history_lengths
    )

    all_zero = int(
        nonempty_node_indices.numel()
    ) == 0

    max_valid_length = int(
        history_lengths.max().item()
    )

    path = _execution_path(
        trace_policy=policy,
        all_zero=all_zero,
    )

    return TransformerExecutionMetadata(
        history_lengths=history_lengths,
        nonempty_node_indices=nonempty_node_indices,
        zero_history_node_indices=zero_history_node_indices,
        original_padding_direction=(
            source_history.padding_direction
        ),
        canonical_padding_policy=(
            TransformerCanonicalPaddingPolicy
            .RIGHT_PADDED_VALID_PREFIX
        ),
        attention_direction=_attention_direction(
            config
        ),
        position_policy=config.positional_encoding,
        trace_policy=policy,
        attention_execution_path=path,
        training=training,
        attention_dropout_active=(
            training
            and config.attention_dropout > 0.0
        ),
        feed_forward_dropout_active=(
            training
            and config.dropout > 0.0
        ),
        residual_dropout_active=(
            training
            and config.dropout > 0.0
        ),
        all_zero_history_short_circuit=all_zero,
        attention_kernel_executed=not all_zero,
        trace_contains_computed_probabilities=(
            not all_zero
            and policy
            in (
                TransformerTracePolicy.SUMMARY,
                TransformerTracePolicy.FULL,
            )
        ),
        canonicalization_version=(
            TRANSFORMER_CANONICALIZATION_VERSION
        ),
        storage_sequence_length=(
            source_history.sequence_length
        ),
        max_valid_length=max_valid_length,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
    )


def _empty_attention_summary() -> TransformerAttentionSummary:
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
    )


def _build_all_zero_layer_traces(
    *,
    source_history: HistoricalSequenceInputs,
    config: TransformerSequenceEncoderConfig,
    trace_policy: TransformerTracePolicy,
) -> tuple[TransformerLayerTrace, ...]:
    if trace_policy == TransformerTracePolicy.NONE:
        return ()

    summary = _empty_attention_summary()

    traces: list[TransformerLayerTrace] = []

    for layer_index in range(
        config.num_layers
    ):
        if trace_policy == TransformerTracePolicy.FULL:
            probabilities: torch.Tensor | None = torch.zeros(
                source_history.node_count,
                config.num_heads,
                source_history.sequence_length,
                source_history.sequence_length,
                dtype=source_history.dtype,
                device=source_history.device,
            )
            placeholder_used = True
        else:
            probabilities = None
            placeholder_used = False

        attention = TransformerAttentionTrace(
            trace_policy=trace_policy,
            probabilities=probabilities,
            summary=summary,
            probability_semantics=None,
            contains_computed_probabilities=False,
            source_aligned=True,
            detached=True,
            head_averaged=False,
            all_zero_placeholder_used=placeholder_used,
        )

        traces.append(
            TransformerLayerTrace(
                layer_index=layer_index,
                attention=attention,
            )
        )

    return tuple(
        traces
    )


# =============================================================================
# Complete Transformer sequence encoder
# =============================================================================


class TransformerSequenceEncoder(
    nn.Module
):
    """
    Complete sequence-preserving Phase 7 temporal Transformer.
    """

    def __init__(
        self,
        config: TransformerSequenceEncoderConfig,
    ) -> None:
        super().__init__()

        _validate_config_object(
            config
        )

        self.config = config

        self.input_adapter: TransformerInputAdapter = (
            build_transformer_input_adapter(
                config
            )
        )

        self.position_encoding: TransformerPositionEncoding = (
            build_transformer_position_encoding(
                config
            )
        )

        self.blocks = nn.ModuleList(
            build_transformer_block(
                config
            )
            for _ in range(
                config.num_layers
            )
        )

        self.final_layer_norm = nn.LayerNorm(
            config.model_dim,
            eps=(
                TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_EPS
            ),
            elementwise_affine=True,
        )

    @classmethod
    def from_config(
        cls,
        config: TransformerSequenceEncoderConfig,
    ) -> "TransformerSequenceEncoder":
        return cls(
            config
        )

    @property
    def input_dim(
        self,
    ) -> int:
        return self.config.input_dim

    @property
    def output_dim(
        self,
    ) -> int:
        return self.config.model_dim

    @property
    def model_dim(
        self,
    ) -> int:
        return self.config.model_dim

    @property
    def num_layers(
        self,
    ) -> int:
        return self.config.num_layers

    @property
    def num_heads(
        self,
    ) -> int:
        return self.config.num_heads

    @property
    def parameter_dtype(
        self,
    ) -> torch.dtype:
        return self.input_adapter.parameter_dtype

    @property
    def parameter_device(
        self,
    ) -> torch.device:
        return self.input_adapter.parameter_device

    def extra_repr(
        self,
    ) -> str:
        return (
            f"input_dim={self.config.input_dim}, "
            f"model_dim={self.config.model_dim}, "
            f"num_layers={self.config.num_layers}, "
            f"num_heads={self.config.num_heads}, "
            f"feed_forward_dim={self.config.feed_forward_dim}, "
            f"dropout={self.config.dropout}, "
            f"attention_dropout={self.config.attention_dropout}, "
            f"activation={self.config.activation.value!r}, "
            "positional_encoding="
            f"{self.config.positional_encoding.value!r}, "
            f"causal_attention={self.config.causal_attention}, "
            f"norm_first={self.config.norm_first}, "
            f"use_bias={self.config.use_bias}"
        )

    def parameter_snapshot(
        self,
        *,
        checkpoint_id: str | None = None,
        checkpoint_fingerprint: str | None = None,
        training_step: int | None = None,
    ) -> MemoryParameterSnapshotProvenance:
        """
        Explicitly fingerprint the current parameter state.

        This method is never called automatically by ``forward``.
        """

        return build_parameter_snapshot_provenance(
            self,
            checkpoint_id=checkpoint_id,
            checkpoint_fingerprint=checkpoint_fingerprint,
            training_step=training_step,
        )

    def _final_normalize(
        self,
        batch: _CanonicalTransformerBatch,
    ) -> torch.Tensor:
        normalized = self.final_layer_norm(
            batch.values
        )

        _require_finite_tensor(
            "Final Transformer LayerNorm output",
            normalized,
        )

        normalized = _zero_padding(
            normalized,
            batch.timestep_mask,
        )

        _require_exact_zero_padding(
            "Final Transformer LayerNorm output",
            normalized,
            batch.timestep_mask,
        )

        return normalized

    def _run_nonempty(
        self,
        source_history: HistoricalSequenceInputs,
        *,
        trace_policy: TransformerTracePolicy,
    ) -> tuple[
        torch.Tensor,
        tuple[TransformerLayerTrace, ...],
    ]:
        canonical = canonicalize_transformer_history(
            source_history
        )

        if canonical.nonempty_node_count <= 0:
            raise RuntimeError(
                "_run_nonempty requires at least one nonempty history."
            )

        adapted = self.input_adapter.adapt_batch(
            canonical
        )

        positioned = self.position_encoding.position_batch(
            adapted
        )

        masks: TransformerAttentionMasks = (
            build_transformer_attention_masks_from_config(
                positioned,
                self.config,
            )
        )

        relative_position_bias = (
            build_transformer_attention_position_bias(
                self.position_encoding,
                positioned.sequence_length,
                device=positioned.device,
                dtype=positioned.dtype,
            )
        )

        hidden = positioned
        layer_traces: list[TransformerLayerTrace] = []
        expected_path = _execution_path(
            trace_policy=trace_policy,
            all_zero=False,
        )

        for layer_index, block in enumerate(
            self.blocks
        ):
            result = block(
                hidden,
                masks,
                layer_index=layer_index,
                relative_position_bias=(
                    relative_position_bias
                ),
                trace_policy=trace_policy,
            )

            if result.execution_path != expected_path:
                raise RuntimeError(
                    "Transformer block execution path does not match the "
                    "encoder trace policy."
                )

            hidden = result.batch

            if result.layer_trace is not None:
                layer_traces.append(
                    result.layer_trace
                )

        expected_trace_count = (
            0
            if trace_policy == TransformerTracePolicy.NONE
            else self.config.num_layers
        )

        if len(
            layer_traces
        ) != expected_trace_count:
            raise RuntimeError(
                "Transformer encoder retained an unexpected number of layer "
                "traces."
            )

        normalized = self._final_normalize(
            hidden
        )

        restored = restore_transformer_sequence(
            normalized,
            canonical,
        )

        _require_finite_tensor(
            "Restored Transformer sequence",
            restored,
        )
        _require_exact_zero_padding(
            "Restored Transformer sequence",
            restored,
            source_history.timestep_mask,
        )

        return (
            restored,
            tuple(
                layer_traces
            ),
        )

    def forward(
        self,
        source_history: HistoricalSequenceInputs,
        *,
        trace_policy: (
            TransformerTracePolicy
            | str
        ) = TransformerTracePolicy.NONE,
        parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
    ) -> TransformerEncoderRun:
        """
        Encode one source-aligned historical sequence batch.
        """

        policy = _normalize_trace_policy(
            trace_policy
        )

        _validate_source_and_module(
            self,
            source_history,
            parameter_snapshot,
        )

        execution_metadata = (
            build_transformer_execution_metadata(
                source_history=source_history,
                config=self.config,
                trace_policy=policy,
                training=self.training,
            )
        )

        all_zero = (
            execution_metadata
            .all_zero_history_short_circuit
        )

        if all_zero:
            encoded_sequence = torch.zeros(
                source_history.node_count,
                source_history.sequence_length,
                self.config.model_dim,
                dtype=source_history.dtype,
                device=source_history.device,
            )

            layer_traces = _build_all_zero_layer_traces(
                source_history=source_history,
                config=self.config,
                trace_policy=policy,
            )

            input_adapter_executed = False
            positional_encoding_executed = False
            transformer_blocks_executed = False
            final_normalization_executed = False
        else:
            (
                encoded_sequence,
                layer_traces,
            ) = self._run_nonempty(
                source_history,
                trace_policy=policy,
            )

            input_adapter_executed = True
            positional_encoding_executed = True
            transformer_blocks_executed = True
            final_normalization_executed = True

        computation_provenance = (
            build_transformer_computation_provenance(
                source_history=source_history,
                config=self.config,
                execution_metadata=execution_metadata,
                parameter_snapshot=parameter_snapshot,
                input_adapter_executed=(
                    input_adapter_executed
                ),
                positional_encoding_executed=(
                    positional_encoding_executed
                ),
                transformer_blocks_executed=(
                    transformer_blocks_executed
                ),
                final_normalization_executed=(
                    final_normalization_executed
                ),
                implementation_version=(
                    TRANSFORMER_SEQUENCE_ENCODER_IMPLEMENTATION_VERSION
                ),
            )
        )

        public_output = TemporalSequenceEncoding(
            encoded_sequence=encoded_sequence,
            source_history=source_history,
            encoder_kind=(
                TemporalSequenceEncoderKind.TRANSFORMER
            ),
            computation_provenance=(
                computation_provenance
            ),
            encoding_name=(
                TRANSFORMER_SEQUENCE_ENCODER_OUTPUT_NAME
            ),
        )

        return TransformerEncoderRun(
            public_output=public_output,
            execution_metadata=execution_metadata,
            layer_traces=layer_traces,
            run_name=(
                TRANSFORMER_SEQUENCE_ENCODER_RUN_NAME
            ),
        )

    def encode(
        self,
        source_history: HistoricalSequenceInputs,
        *,
        trace_policy: (
            TransformerTracePolicy
            | str
        ) = TransformerTracePolicy.NONE,
        parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
    ) -> TransformerEncoderRun:
        """Named equivalent of ``forward`` for explicit orchestration code."""

        return self(
            source_history,
            trace_policy=trace_policy,
            parameter_snapshot=parameter_snapshot,
        )


# =============================================================================
# Construction and functional helpers
# =============================================================================


def build_transformer_sequence_encoder(
    config: TransformerSequenceEncoderConfig,
) -> TransformerSequenceEncoder:
    """Construct the complete Phase 7 temporal Transformer."""

    return TransformerSequenceEncoder.from_config(
        config
    )


def encode_history_with_transformer(
    source_history: HistoricalSequenceInputs,
    encoder: TransformerSequenceEncoder,
    *,
    trace_policy: (
        TransformerTracePolicy
        | str
    ) = TransformerTracePolicy.NONE,
    parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
) -> TransformerEncoderRun:
    """Apply one validated complete Transformer sequence encoder."""

    if not isinstance(
        encoder,
        TransformerSequenceEncoder,
    ):
        raise TypeError(
            "encoder must be a TransformerSequenceEncoder."
        )

    return encoder(
        source_history,
        trace_policy=trace_policy,
        parameter_snapshot=parameter_snapshot,
    )


# Compact aliases for local implementation code.
TemporalTransformerEncoder = TransformerSequenceEncoder
TransformerEncoder = TransformerSequenceEncoder
build_temporal_transformer_encoder = build_transformer_sequence_encoder
encode_transformer_history = encode_history_with_transformer


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "TRANSFORMER_SEQUENCE_ENCODER_IMPLEMENTATION_VERSION",
    "TRANSFORMER_SEQUENCE_ENCODER_OUTPUT_NAME",
    "TRANSFORMER_SEQUENCE_ENCODER_RUN_NAME",
    "TRANSFORMER_SEQUENCE_ENCODER_PIPELINE",
    "TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_POLICY",
    "TRANSFORMER_SEQUENCE_ENCODER_FINAL_NORMALIZATION_EPS",
    "TRANSFORMER_SEQUENCE_ENCODER_PADDING_POLICY",
    "TRANSFORMER_SEQUENCE_ENCODER_ZERO_HISTORY_POLICY",
    "TRANSFORMER_SEQUENCE_ENCODER_PARAMETER_SNAPSHOT_POLICY",
    "TRANSFORMER_SEQUENCE_ENCODER_TRACE_POLICY",
    "TRANSFORMER_SEQUENCE_ENCODER_SCIENTIFIC_INTERPRETATION",

    # Runtime metadata helper.
    "build_transformer_execution_metadata",

    # Module.
    "TransformerSequenceEncoder",

    # Construction and application helpers.
    "build_transformer_sequence_encoder",
    "encode_history_with_transformer",

    # Compact aliases.
    "TemporalTransformerEncoder",
    "TransformerEncoder",
    "build_temporal_transformer_encoder",
    "encode_transformer_history",
)
