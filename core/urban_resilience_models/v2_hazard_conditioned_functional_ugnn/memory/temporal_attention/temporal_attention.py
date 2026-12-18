"""
Top-level Phase 8 generic temporal-attention pooling module.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    temporal_attention.py

This module composes the complete hazard-independent Phase 8 pipeline:

    TemporalSequenceEncoding [N, T, H]
        -> temporal scores [N, A, T]
        -> masked temporal weights [N, A, T]
        -> per-head states [N, A, H]
        -> deterministic head reduction [N, P]
        -> TemporalPoolingOutput
        -> TemporalAttentionRun

Implemented scoring modes
-------------------------

``uniform``
    Parameter-free zero logits followed by masked softmax. This reproduces
    masked temporal mean pooling through the generic attention pathway.

``learned_global_query``
    One learned scaled-dot-product query per head, shared across nodes.

``masked_mean_conditioned_query``
    Node-specific queries produced by a learned projection of each node's
    deterministic masked-mean encoded history.

Implemented head reductions
----------------------------

``single_head``
    Select the only head.

``mean``
    Arithmetic mean over multiple heads.

``concat``
    Plain head-major concatenation without projection.

Boundary
-------------------

The module consumes an already contextualized temporal sequence. It does not:

- encode new temporal interactions;
- consume hazard context;
- consume external node context;
- infer calendar-time semantics;
- project keys or values;
- apply attention dropout;
- perform graph message passing;
- interpret temporal weights as causal historical importance.

Execution and zero-history semantics
------------------------------------

For a standard batch containing at least one nonempty history, all four
computational stages execute:

1. score;
2. normalize;
3. pool over time;
4. reduce heads.

Mixed batches may also contain zero-history rows when
``zero_history_policy='zero'``. Their weights, per-head states, and final
pooled outputs remain exact zero.

An entirely zero-history batch uses the explicit
``all_zero_short_circuit`` route. After source/module compatibility and any
supplied parameter snapshot are validated, the four computational stages are
skipped and exact-zero public tensors are constructed directly.

Parameter snapshots
-------------------

Parameter snapshot hashing is never performed implicitly during ordinary
forward execution. Call ``build_parameter_snapshot`` explicitly when a
checkpoint-level identity is required, then supply that snapshot to
``forward``. A supplied snapshot is validated before either the standard or
all-zero execution route.
"""

from __future__ import annotations

import math
from typing import Final, Mapping, TypeAlias

import torch
from torch import nn

from ..config import (
    TemporalAttentionConfig,
)
from ..schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoding,
)
from ..schemas.temporal_pooling import (
    TemporalPoolingOutput,
    TemporalPoolingZeroHistoryPolicy,
)
from ._provenance import (
    build_parameter_snapshot_provenance,
    build_temporal_attention_computation_provenance,
    validate_parameter_snapshot_provenance,
    validate_temporal_attention_module_source_compatibility,
)
from .head_reduction import (
    TemporalHeadReduction,
    build_temporal_head_reduction,
)
from .masked_normalization import (
    DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE,
    DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE,
    MaskedTemporalSoftmax,
)
from .pooling import (
    TemporalWeightedPooling,
)
from .schemas import (
    TemporalAttentionExecutionMetadata,
    TemporalAttentionExecutionPath,
    TemporalAttentionRun,
)
from .score_functions import (
    TemporalScoreFunctionModule,
    build_temporal_score_function,
)


# =============================================================================
# Module identity and frozen orchestration semantics
# =============================================================================


TEMPORAL_ATTENTION_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_PIPELINE: Final[tuple[str, ...]] = (
    "temporal_scoring",
    "masked_normalization",
    "weighted_temporal_pooling",
    "deterministic_head_reduction",
)

TEMPORAL_ATTENTION_INPUT_AXIS_ORDER: Final[str] = "node_time_hidden"

TEMPORAL_ATTENTION_SCORE_AXIS_ORDER: Final[str] = "node_head_time"

TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER: Final[str] = "node_head_time"

TEMPORAL_ATTENTION_PER_HEAD_AXIS_ORDER: Final[str] = "node_head_hidden"

TEMPORAL_ATTENTION_OUTPUT_AXIS_ORDER: Final[str] = "node_pooled_feature"

TEMPORAL_ATTENTION_STANDARD_EXECUTION_POLICY: Final[str] = (
    "all_four_computational_stages_execute"
)

TEMPORAL_ATTENTION_ALL_ZERO_EXECUTION_POLICY: Final[str] = (
    "validate_then_skip_all_four_stages_and_construct_exact_zero_outputs"
)

TEMPORAL_ATTENTION_MIXED_ZERO_HISTORY_POLICY: Final[str] = (
    "standard_execution_with_exact_zero_rows_under_zero_policy"
)

TEMPORAL_ATTENTION_PARAMETER_SNAPSHOT_POLICY: Final[str] = (
    "explicit_optional_snapshot_validated_before_execution_path_selection"
)

TEMPORAL_ATTENTION_PUBLIC_OUTPUT_POLICY: Final[str] = (
    "reuse_temporal_pooling_output_wrapped_by_temporal_attention_run"
)

TEMPORAL_ATTENTION_INTERMEDIATE_RETENTION_POLICY: Final[str] = (
    "retain_public_pooling_weights_but_not_scores_or_per_head_states"
)

TEMPORAL_ATTENTION_NODE_MIXING_POLICY: Final[str] = (
    "independent_per_node"
)

TEMPORAL_ATTENTION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_independent_temporal_pooling_not_causal_historical_importance"
)


# =============================================================================
# Local validation helpers
# =============================================================================


def _require_positive_finite_number(
    name: str,
    value: int | float,
) -> float:
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            (
                int,
                float,
            ),
        )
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

    if converted <= 0.0:
        raise ValueError(
            f"{name} must be strictly positive."
        )

    return converted


def _validate_config(
    config: TemporalAttentionConfig,
) -> None:
    if not isinstance(
        config,
        TemporalAttentionConfig,
    ):
        raise TypeError(
            "config must be a TemporalAttentionConfig."
        )


def _validate_source_encoding(
    source_encoding: TemporalSequenceEncoding,
) -> None:
    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )


def _history_partition(
    source_encoding: TemporalSequenceEncoding,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    history_lengths = source_encoding.valid_lengths

    nonempty_node_indices = torch.nonzero(
        history_lengths > 0,
        as_tuple=False,
    ).flatten()

    zero_history_node_indices = torch.nonzero(
        history_lengths == 0,
        as_tuple=False,
    ).flatten()

    return (
        history_lengths,
        nonempty_node_indices,
        zero_history_node_indices,
    )


def _validate_zero_history_policy(
    config: TemporalAttentionConfig,
    *,
    zero_history_node_indices: torch.Tensor,
) -> None:
    has_zero_history = zero_history_node_indices.numel() > 0

    if (
        has_zero_history
        and config.zero_history_policy
        == TemporalPoolingZeroHistoryPolicy.ERROR
    ):
        raise ValueError(
            "Temporal attention received one or more zero-history nodes "
            "while zero_history_policy='error'."
        )

    if (
        config.zero_history_policy
        == TemporalPoolingZeroHistoryPolicy.LEARNED_FALLBACK
    ):
        raise NotImplementedError(
            "Phase 8 temporal attention does not implement "
            "zero_history_policy='learned_fallback'."
        )


def _build_execution_metadata(
    *,
    source_encoding: TemporalSequenceEncoding,
    config: TemporalAttentionConfig,
    execution_path: TemporalAttentionExecutionPath,
    training: bool,
) -> TemporalAttentionExecutionMetadata:
    (
        history_lengths,
        nonempty_node_indices,
        zero_history_node_indices,
    ) = _history_partition(
        source_encoding
    )

    standard_execution = (
        execution_path
        == TemporalAttentionExecutionPath.STANDARD
    )

    return TemporalAttentionExecutionMetadata(
        history_lengths=history_lengths,
        nonempty_node_indices=nonempty_node_indices,
        zero_history_node_indices=zero_history_node_indices,
        source_padding_direction=(
            source_encoding
            .source_history
            .padding_direction
        ),
        score_mode=config.score_mode,
        pooling_kind=config.schema_pooling_kind,
        head_reduction=config.head_reduction,
        zero_history_policy=config.zero_history_policy,
        execution_path=execution_path,
        training=training,
        scoring_executed=standard_execution,
        normalization_executed=standard_execution,
        pooling_executed=standard_execution,
        head_reduction_executed=standard_execution,
        storage_sequence_length=source_encoding.sequence_length,
        sequence_dim=source_encoding.hidden_dim,
        num_heads=config.num_heads,
        output_dim=config.output_dim,
    )


# =============================================================================
# Top-level Phase 8 module
# =============================================================================


class TemporalAttentionPooler(
    nn.Module
):
    """
    Complete generic temporal-attention sequence-to-vector pooler.

    Parameters
    ----------
    config:
        Frozen Phase 8 scoring, head-count, reduction, and zero-history
        configuration.

    absolute_tolerance:
        Absolute tolerance used by masked-weight and weighted-pooling
        validation.

    relative_tolerance:
        Relative tolerance used by masked-weight and weighted-pooling
        validation.
    """

    def __init__(
        self,
        config: TemporalAttentionConfig,
        *,
        absolute_tolerance: float = (
            DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE
        ),
        relative_tolerance: float = (
            DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE
        ),
    ) -> None:
        super().__init__()

        _validate_config(
            config
        )

        self.config = config
        self.absolute_tolerance = _require_positive_finite_number(
            "absolute_tolerance",
            absolute_tolerance,
        )
        self.relative_tolerance = _require_positive_finite_number(
            "relative_tolerance",
            relative_tolerance,
        )

        self.scorer: TemporalScoreFunctionModule = (
            build_temporal_score_function(
                config
            )
        )
        self.normalizer = MaskedTemporalSoftmax(
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
        )
        self.temporal_pooling = TemporalWeightedPooling(
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
        )
        self.head_reduction: TemporalHeadReduction = (
            build_temporal_head_reduction(
                config
            )
        )

    # -------------------------------------------------------------------------
    # Configuration properties
    # -------------------------------------------------------------------------

    @property
    def sequence_dim(
        self,
    ) -> int:
        return self.config.sequence_dim

    @property
    def num_heads(
        self,
    ) -> int:
        return self.config.num_heads

    @property
    def output_dim(
        self,
    ) -> int:
        return self.config.output_dim

    @property
    def score_mode(
        self,
    ):
        return self.config.score_mode

    @property
    def pooling_kind(
        self,
    ):
        return self.config.schema_pooling_kind

    @property
    def head_reduction_kind(
        self,
    ):
        return self.config.head_reduction

    @property
    def zero_history_policy(
        self,
    ):
        return self.config.zero_history_policy

    @property
    def has_trainable_score_parameters(
        self,
    ) -> bool:
        return self.config.has_trainable_score_parameters

    # -------------------------------------------------------------------------
    # Explicit parameter snapshot support
    # -------------------------------------------------------------------------

    def build_parameter_snapshot(
        self,
        *,
        checkpoint_id: str | None = None,
        checkpoint_fingerprint: str | None = None,
        training_step: int | None = None,
    ) -> MemoryParameterSnapshotProvenance:
        """
        Explicitly hash the current module parameters.

        This method is never called implicitly by ``forward``.
        """

        return build_parameter_snapshot_provenance(
            self,
            checkpoint_id=checkpoint_id,
            checkpoint_fingerprint=checkpoint_fingerprint,
            training_step=training_step,
        )

    def validate_parameter_snapshot(
        self,
        parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ),
    ) -> None:
        """Validate an optional snapshot against current module parameters."""

        validate_parameter_snapshot_provenance(
            self,
            parameter_snapshot,
        )

    # -------------------------------------------------------------------------
    # Execution routes
    # -------------------------------------------------------------------------

    def _build_public_output(
        self,
        *,
        source_encoding: TemporalSequenceEncoding,
        pooling_weights: torch.Tensor,
        pooled_memory: torch.Tensor,
        execution_metadata: TemporalAttentionExecutionMetadata,
        parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ),
        extra_architecture_metadata: Mapping[str, object] | None,
        extra_lineage_metadata: Mapping[str, object] | None,
    ) -> TemporalPoolingOutput:
        computation_provenance = (
            build_temporal_attention_computation_provenance(
                source_encoding=source_encoding,
                config=self.config,
                execution_metadata=execution_metadata,
                parameter_snapshot=parameter_snapshot,
                extra_architecture_metadata=(
                    extra_architecture_metadata
                ),
                extra_lineage_metadata=(
                    extra_lineage_metadata
                ),
            )
        )

        return TemporalPoolingOutput(
            pooled_memory=pooled_memory,
            pooling_weights=pooling_weights,
            source_encoding=source_encoding,
            pooling_kind=self.config.schema_pooling_kind,
            head_reduction=self.config.head_reduction,
            zero_history_policy=self.config.zero_history_policy,
            computation_provenance=computation_provenance,
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
        )

    def _standard_forward(
        self,
        source_encoding: TemporalSequenceEncoding,
        *,
        execution_metadata: TemporalAttentionExecutionMetadata,
        parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ),
        extra_architecture_metadata: Mapping[str, object] | None,
        extra_lineage_metadata: Mapping[str, object] | None,
    ) -> TemporalAttentionRun:
        scores = self.scorer(
            source_encoding
        )

        pooling_weights = self.normalizer(
            scores,
            source_encoding.timestep_mask,
        )

        per_head_states = self.temporal_pooling(
            pooling_weights,
            source_encoding,
        )

        zero_history_mask = (
            source_encoding.valid_lengths == 0
        )

        pooled_memory = self.head_reduction(
            per_head_states,
            zero_history_mask=zero_history_mask,
        )

        public_output = self._build_public_output(
            source_encoding=source_encoding,
            pooling_weights=pooling_weights,
            pooled_memory=pooled_memory,
            execution_metadata=execution_metadata,
            parameter_snapshot=parameter_snapshot,
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        )

        return TemporalAttentionRun(
            public_output=public_output,
            execution_metadata=execution_metadata,
        )

    def _all_zero_forward(
        self,
        source_encoding: TemporalSequenceEncoding,
        *,
        execution_metadata: TemporalAttentionExecutionMetadata,
        parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ),
        extra_architecture_metadata: Mapping[str, object] | None,
        extra_lineage_metadata: Mapping[str, object] | None,
    ) -> TemporalAttentionRun:
        pooling_weights = torch.zeros(
            (
                source_encoding.node_count,
                self.num_heads,
                source_encoding.sequence_length,
            ),
            dtype=source_encoding.dtype,
            device=source_encoding.device,
        )

        pooled_memory = torch.zeros(
            (
                source_encoding.node_count,
                self.output_dim,
            ),
            dtype=source_encoding.dtype,
            device=source_encoding.device,
        )

        public_output = self._build_public_output(
            source_encoding=source_encoding,
            pooling_weights=pooling_weights,
            pooled_memory=pooled_memory,
            execution_metadata=execution_metadata,
            parameter_snapshot=parameter_snapshot,
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        )

        return TemporalAttentionRun(
            public_output=public_output,
            execution_metadata=execution_metadata,
        )

    # -------------------------------------------------------------------------
    # Public execution
    # -------------------------------------------------------------------------

    def forward(
        self,
        source_encoding: TemporalSequenceEncoding,
        *,
        parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
        extra_architecture_metadata: (
            Mapping[str, object]
            | None
        ) = None,
        extra_lineage_metadata: (
            Mapping[str, object]
            | None
        ) = None,
    ) -> TemporalAttentionRun:
        """
        Execute one complete Phase 8 temporal-attention pooling run.

        A supplied parameter snapshot is validated before the standard versus
        all-zero execution route is selected.
        """

        _validate_source_encoding(
            source_encoding
        )

        validate_temporal_attention_module_source_compatibility(
            self,
            source_encoding,
            self.config,
        )

        self.validate_parameter_snapshot(
            parameter_snapshot
        )

        (
            _history_lengths,
            nonempty_node_indices,
            zero_history_node_indices,
        ) = _history_partition(
            source_encoding
        )

        _validate_zero_history_policy(
            self.config,
            zero_history_node_indices=zero_history_node_indices,
        )

        all_zero_history = (
            nonempty_node_indices.numel() == 0
        )

        execution_path = (
            TemporalAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
            if all_zero_history
            else TemporalAttentionExecutionPath.STANDARD
        )

        execution_metadata = _build_execution_metadata(
            source_encoding=source_encoding,
            config=self.config,
            execution_path=execution_path,
            training=self.training,
        )

        if all_zero_history:
            return self._all_zero_forward(
                source_encoding,
                execution_metadata=execution_metadata,
                parameter_snapshot=parameter_snapshot,
                extra_architecture_metadata=(
                    extra_architecture_metadata
                ),
                extra_lineage_metadata=(
                    extra_lineage_metadata
                ),
            )

        return self._standard_forward(
            source_encoding,
            execution_metadata=execution_metadata,
            parameter_snapshot=parameter_snapshot,
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"sequence_dim={self.sequence_dim}, "
            f"score_mode={self.score_mode.value!r}, "
            f"num_heads={self.num_heads}, "
            f"head_reduction={self.head_reduction_kind.value!r}, "
            f"output_dim={self.output_dim}, "
            f"zero_history_policy={self.zero_history_policy.value!r}, "
            f"absolute_tolerance={self.absolute_tolerance:.8g}, "
            f"relative_tolerance={self.relative_tolerance:.8g}"
        )


# =============================================================================
# Builders, predicates, and thin execution helper
# =============================================================================


TemporalAttentionModule: TypeAlias = TemporalAttentionPooler


def build_temporal_attention(
    config: TemporalAttentionConfig,
    *,
    absolute_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_ABSOLUTE_TOLERANCE
    ),
    relative_tolerance: float = (
        DEFAULT_TEMPORAL_WEIGHT_RELATIVE_TOLERANCE
    ),
) -> TemporalAttentionPooler:
    """Construct the complete Phase 8 temporal-attention pooler."""

    return TemporalAttentionPooler(
        config,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )


def is_temporal_attention(
    module: object,
) -> bool:
    """Return whether ``module`` is a complete Phase 8 attention pooler."""

    return isinstance(
        module,
        TemporalAttentionPooler,
    )


def run_temporal_attention(
    module: TemporalAttentionPooler,
    source_encoding: TemporalSequenceEncoding,
    *,
    parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    extra_architecture_metadata: (
        Mapping[str, object]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, object]
        | None
    ) = None,
) -> TemporalAttentionRun:
    """
    Execute ``module`` through ``nn.Module.__call__`` to preserve hooks.
    """

    if not isinstance(
        module,
        TemporalAttentionPooler,
    ):
        raise TypeError(
            "module must be a TemporalAttentionPooler."
        )

    _validate_source_encoding(
        source_encoding
    )

    return module(
        source_encoding,
        parameter_snapshot=parameter_snapshot,
        extra_architecture_metadata=extra_architecture_metadata,
        extra_lineage_metadata=extra_lineage_metadata,
    )


# =============================================================================
# Compact aliases
# =============================================================================


GenericTemporalAttention = TemporalAttentionPooler
TemporalAttention = TemporalAttentionPooler
TemporalAttentionPoolingModule = TemporalAttentionPooler

build_temporal_attention_pooler = build_temporal_attention
execute_temporal_attention = run_temporal_attention


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Identity and frozen orchestration semantics.
    "TEMPORAL_ATTENTION_IMPLEMENTATION_VERSION",
    "TEMPORAL_ATTENTION_PIPELINE",
    "TEMPORAL_ATTENTION_INPUT_AXIS_ORDER",
    "TEMPORAL_ATTENTION_SCORE_AXIS_ORDER",
    "TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER",
    "TEMPORAL_ATTENTION_PER_HEAD_AXIS_ORDER",
    "TEMPORAL_ATTENTION_OUTPUT_AXIS_ORDER",
    "TEMPORAL_ATTENTION_STANDARD_EXECUTION_POLICY",
    "TEMPORAL_ATTENTION_ALL_ZERO_EXECUTION_POLICY",
    "TEMPORAL_ATTENTION_MIXED_ZERO_HISTORY_POLICY",
    "TEMPORAL_ATTENTION_PARAMETER_SNAPSHOT_POLICY",
    "TEMPORAL_ATTENTION_PUBLIC_OUTPUT_POLICY",
    "TEMPORAL_ATTENTION_INTERMEDIATE_RETENTION_POLICY",
    "TEMPORAL_ATTENTION_NODE_MIXING_POLICY",
    "TEMPORAL_ATTENTION_SCIENTIFIC_INTERPRETATION",

    # Complete module.
    "TemporalAttentionPooler",
    "TemporalAttentionModule",
    "build_temporal_attention",
    "is_temporal_attention",
    "run_temporal_attention",

    # Compact aliases.
    "GenericTemporalAttention",
    "TemporalAttention",
    "TemporalAttentionPoolingModule",
    "build_temporal_attention_pooler",
    "execute_temporal_attention",
)
