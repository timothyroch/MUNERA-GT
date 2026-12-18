"""
Public Phase 10 hazard-to-memory cross-attention facade.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    cross_attention.py

The public retrieval pathway is:

    HazardQueryEncoding
        -> explicit graph-to-node or node-preserving alignment
        -> node_hazard_query [N, Q]

    UrbanMemory.sequence_encoding [N, T, H]
        -> HazardCrossAttentionMultiheadKernel
        -> retrieved_context [N, R]
        -> attention_weights [N, A, T]

    retrieved tensors + exact source contracts + provenance
        -> TemporalQueryRetrievalOutput

The ordinary ``forward`` method returns the shared public semantic output:

    TemporalQueryRetrievalOutput

The richer ``retrieve_with_run`` method returns:

    HazardCrossAttentionRun

Both routes execute retrieval at most once. ``forward`` delegates to
``retrieve_with_run`` and returns its already-completed public output.

Frozen Phase 10 execution routes
--------------------------------
Standard route
    Used whenever at least one node has nonempty history. The complete
    numerical kernel executes exactly once:

        Q/K/V projection
        -> exact projected-padding zeroing
        -> scaled dot-product scoring
        -> Phase 8 masked normalization
        -> projected-value aggregation
        -> head-major concatenation
        -> output projection
        -> exact zero-history output restoration

All-zero shortcut
    Used only when every node has zero history and
    ``zero_history_policy='zero'``. After all source, module, configuration,
    alignment, and optional parameter-snapshot validation, the complete
    numerical kernel is skipped and exact-zero retrieval tensors are created
    directly.

A supplied parameter snapshot is always validated before route selection. This
prevents an all-zero batch from hiding stale or mismatched parameters.

Boundary
--------
This module:

- consumes the exact preserved sequence, never optional generic pooled memory;
- owns explicit graph-to-node query alignment through ``masking.py``;
- owns standard versus all-zero route selection;
- constructs execution metadata, provenance, public output, and rich runs;
- never reruns the kernel to create diagnostics or richer outputs;
- does not perform post-retrieval hazard-memory fusion.

Interpretation
--------------
Attention weights are model-internal hazard-conditioned temporal retrieval
coefficients over encoded historical states. They are not causal attribution,
calibrated uncertainty, or direct importance scores for raw historical
variables.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Final, TypeAlias

import torch
from torch import nn

from ..hazard_query_encoder import (
    HazardQueryEncoding,
)
from ...memory.config import (
    TemporalCrossAttentionConfig,
)
from ...memory.schemas.hazard_queried_memory import (
    TemporalQueryRetrievalOutput,
    TemporalQueryRetrievalZeroHistoryPolicy,
)
from ...memory.schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ...memory.schemas.urban_memory import (
    UrbanMemory,
)
from ._provenance import (
    build_hazard_cross_attention_computation_provenance,
    build_hazard_cross_attention_parameter_snapshot_provenance,
    validate_hazard_cross_attention_module_source_compatibility,
    validate_hazard_cross_attention_parameter_snapshot_provenance,
)
from .masking import (
    batch_is_all_zero_history,
    hazard_query_node_alignment_fingerprint,
    prepare_hazard_cross_attention_masking_inputs,
    resolve_hazard_query_alignment_scope,
)
from .multihead import (
    HazardCrossAttentionMultiheadKernel,
    build_hazard_cross_attention_multihead_kernel,
    is_hazard_cross_attention_multihead_kernel,
)
from .normalization import (
    HazardCrossAttentionNormalizer,
)
from .projections import (
    HazardCrossAttentionProjections,
)
from .schemas import (
    HazardCrossAttentionExecutionMetadata,
    HazardCrossAttentionExecutionPath,
    HazardCrossAttentionRun,
)


# =============================================================================
# Facade identity and frozen execution semantics
# =============================================================================


HAZARD_CROSS_ATTENTION_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_COMPONENT_NAME: Final[str] = (
    "hazard_cross_attention"
)

HAZARD_CROSS_ATTENTION_COMPONENT_KIND: Final[str] = (
    "hazard_to_temporal_memory_retrieval"
)

HAZARD_CROSS_ATTENTION_EXECUTION_PIPELINE: Final[tuple[str, ...]] = (
    "validate_facade_configuration",
    "validate_source_contracts",
    "explicitly_align_hazard_query_to_nodes",
    "extract_and_partition_temporal_validity",
    "validate_module_source_compatibility",
    "validate_optional_parameter_snapshot",
    "validate_zero_history_policy",
    "select_standard_or_all_zero_path",
    "execute_kernel_at_most_once",
    "construct_computation_provenance",
    "construct_temporal_query_retrieval_output",
    "construct_optional_rich_run",
)

HAZARD_CROSS_ATTENTION_PUBLIC_FORWARD_POLICY: Final[str] = (
    "forward_returns_temporal_query_retrieval_output"
)

HAZARD_CROSS_ATTENTION_RICH_RUN_POLICY: Final[str] = (
    "retrieve_with_run_returns_completed_run_without_reexecution"
)

HAZARD_CROSS_ATTENTION_EXECUTION_COUNT_POLICY: Final[str] = (
    "complete_numerical_kernel_executes_at_most_once_per_facade_call"
)

HAZARD_CROSS_ATTENTION_SOURCE_SEQUENCE_POLICY: Final[str] = (
    "consume_exact_urban_memory_sequence_encoding_only"
)

HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY: Final[str] = (
    "optional_generic_temporal_pooling_is_never_consumed"
)

HAZARD_CROSS_ATTENTION_QUERY_ALIGNMENT_POLICY: Final[str] = (
    "graph_queries_explicitly_gathered_by_node_batch_index_and_node_queries_preserved"
)

HAZARD_CROSS_ATTENTION_SNAPSHOT_POLICY: Final[str] = (
    "explicit_optional_snapshot_validated_before_execution_path_selection"
)

HAZARD_CROSS_ATTENTION_STANDARD_PATH_POLICY: Final[str] = (
    "execute_complete_multihead_kernel_once_when_any_history_is_nonempty"
)

HAZARD_CROSS_ATTENTION_ALL_ZERO_PATH_POLICY: Final[str] = (
    "after_complete_validation_skip_kernel_and_return_exact_zero_tensors"
)

HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY: Final[str] = (
    "error_or_exact_zero_according_to_temporal_cross_attention_config"
)

HAZARD_CROSS_ATTENTION_TRAINING_STATE_POLICY: Final[str] = (
    "facade_and_registered_kernel_children_share_train_eval_state"
)

HAZARD_CROSS_ATTENTION_PARAMETER_POLICY: Final[str] = (
    "all_trainable_parameters_are_owned_by_kernel_q_k_v_o_projections"
)

HAZARD_CROSS_ATTENTION_FUSION_POLICY: Final[str] = (
    "retrieval_only_post_retrieval_fusion_is_a_separate_module"
)

HAZARD_CROSS_ATTENTION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_conditioned_encoded_history_retrieval_not_causal_attribution"
)


# =============================================================================
# Public aliases
# =============================================================================


HazardCrossAttentionConfig: TypeAlias = TemporalCrossAttentionConfig

HazardCrossAttentionParameterSnapshot: TypeAlias = (
    MemoryParameterSnapshotProvenance
    | None
)

HazardCrossAttentionOutput: TypeAlias = TemporalQueryRetrievalOutput


# =============================================================================
# Generic validation helpers
# =============================================================================


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive.")


def _require_positive_finite_number(
    name: str,
    value: int | float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")

    converted = float(value)

    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite.")
    if converted <= 0.0:
        raise ValueError(f"{name} must be strictly positive.")

    return converted


def _validate_config(
    config: TemporalCrossAttentionConfig,
) -> None:
    if not isinstance(
        config,
        TemporalCrossAttentionConfig,
    ):
        raise TypeError(
            "config must be a TemporalCrossAttentionConfig."
        )


def _validate_snapshot(
    parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ),
) -> None:
    if (
        parameter_snapshot is not None
        and not isinstance(
            parameter_snapshot,
            MemoryParameterSnapshotProvenance,
        )
    ):
        raise TypeError(
            "parameter_snapshot must be a "
            "MemoryParameterSnapshotProvenance or None."
        )


def _validate_metadata_mapping(
    name: str,
    value: Mapping[str, Any] | None,
) -> None:
    if value is None:
        return

    if not isinstance(value, Mapping):
        raise TypeError(
            f"{name} must be a mapping or None."
        )

    for key in value:
        if not isinstance(key, str):
            raise TypeError(
                f"{name} keys must be strings."
            )
        if not key.strip():
            raise ValueError(
                f"{name} keys must be non-empty strings."
            )


def _validate_sources(
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
) -> None:
    if not isinstance(
        source_urban_memory,
        UrbanMemory,
    ):
        raise TypeError(
            "source_urban_memory must be an UrbanMemory."
        )

    if not isinstance(
        source_hazard_query,
        HazardQueryEncoding,
    ):
        raise TypeError(
            "source_hazard_query must be a HazardQueryEncoding."
        )


def _validate_uniform_training_state(
    module: nn.Module,
) -> None:
    expected = module.training

    for name, child in module.named_modules():
        if child is module:
            continue

        if child.training != expected:
            raise ValueError(
                "HazardCrossAttention and every registered child must share "
                "one train/eval state; child "
                f"{name!r} has training={child.training}, expected "
                f"{expected}."
            )


def _validate_zero_history_policy(
    config: TemporalCrossAttentionConfig,
    *,
    zero_history_node_indices: torch.Tensor,
) -> None:
    if not isinstance(
        zero_history_node_indices,
        torch.Tensor,
    ):
        raise TypeError(
            "zero_history_node_indices must be a tensor."
        )
    if zero_history_node_indices.ndim != 1:
        raise ValueError(
            "zero_history_node_indices must be one-dimensional."
        )
    if zero_history_node_indices.dtype != torch.long:
        raise ValueError(
            "zero_history_node_indices must use torch.int64."
        )

    if (
        zero_history_node_indices.numel() > 0
        and config.zero_history_policy
        == TemporalQueryRetrievalZeroHistoryPolicy.ERROR
    ):
        raise ValueError(
            "Hazard cross-attention received one or more zero-history nodes "
            "while zero_history_policy='error'."
        )

    if (
        config.zero_history_policy
        == TemporalQueryRetrievalZeroHistoryPolicy.LEARNED_FALLBACK
    ):
        raise NotImplementedError(
            "The initial Phase 10 hazard cross-attention facade does not "
            "implement zero_history_policy='learned_fallback'."
        )


# =============================================================================
# Execution metadata
# =============================================================================


def build_hazard_cross_attention_execution_metadata(
    *,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    history_lengths: torch.Tensor,
    nonempty_node_indices: torch.Tensor,
    zero_history_node_indices: torch.Tensor,
    config: TemporalCrossAttentionConfig,
    execution_path: HazardCrossAttentionExecutionPath | str,
    training: bool,
    key_dim: int,
    value_dim: int,
) -> HazardCrossAttentionExecutionMetadata:
    """Build immutable metadata for one standard or all-zero retrieval route."""

    _validate_sources(
        source_urban_memory,
        source_hazard_query,
    )
    _validate_config(
        config
    )
    _require_positive_int(
        "key_dim",
        key_dim,
    )
    _require_positive_int(
        "value_dim",
        value_dim,
    )

    try:
        normalized_path = HazardCrossAttentionExecutionPath(
            execution_path
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown hazard cross-attention execution path "
            f"{execution_path!r}."
        ) from error

    standard = (
        normalized_path
        == HazardCrossAttentionExecutionPath.STANDARD
    )

    return HazardCrossAttentionExecutionMetadata(
        history_lengths=history_lengths,
        nonempty_node_indices=nonempty_node_indices,
        zero_history_node_indices=zero_history_node_indices,
        query_alignment_scope=(
            resolve_hazard_query_alignment_scope(
                source_hazard_query
            )
        ),
        source_padding_direction=(
            source_urban_memory
            .sequence_encoding
            .source_history
            .padding_direction
        ),
        retrieval_kind=config.retrieval_kind,
        score_kind=config.score_kind,
        head_reduction=config.head_reduction,
        zero_history_policy=config.zero_history_policy,
        execution_path=normalized_path,
        training=training,
        query_projection_executed=standard,
        key_projection_executed=standard,
        value_projection_executed=standard,
        scoring_executed=standard,
        normalization_executed=standard,
        aggregation_executed=standard,
        output_projection_executed=standard,
        storage_sequence_length=(
            source_urban_memory.sequence_length
        ),
        query_dim=config.query_dim,
        sequence_dim=(
            source_urban_memory.sequence_hidden_dim
        ),
        key_dim=key_dim,
        value_dim=value_dim,
        num_heads=config.num_heads,
        output_dim=config.output_dim,
    )


# =============================================================================
# Public facade
# =============================================================================


class HazardCrossAttention(
    nn.Module
):
    """
    Public Phase 10 hazard-to-memory temporal-retrieval facade.

    Parameters
    ----------
    config:
        Frozen temporal cross-attention configuration.

    sequence_dim:
        Width ``H`` of the exact encoded sequence that this module accepts.

    kernel:
        Optional already-constructed canonical numerical kernel. If omitted,
        one is built from ``config`` and ``sequence_dim``.

    Notes
    -----
    The facade registers exactly one direct child, ``kernel``. All trainable
    parameters remain inside the kernel's Q/K/V/output projections. The
    kernel's normalizer remains parameter-free.
    """

    config: TemporalCrossAttentionConfig
    sequence_dim: int
    kernel: HazardCrossAttentionMultiheadKernel

    def __init__(
        self,
        config: TemporalCrossAttentionConfig,
        *,
        sequence_dim: int,
        kernel: (
            HazardCrossAttentionMultiheadKernel
            | None
        ) = None,
    ) -> None:
        super().__init__()

        _validate_config(
            config
        )
        _require_positive_int(
            "sequence_dim",
            sequence_dim,
        )

        self.config = config
        self.sequence_dim = sequence_dim

        if kernel is None:
            kernel = (
                build_hazard_cross_attention_multihead_kernel(
                    config,
                    sequence_dim=sequence_dim,
                )
            )

        if not isinstance(
            kernel,
            HazardCrossAttentionMultiheadKernel,
        ):
            raise TypeError(
                "kernel must be a "
                "HazardCrossAttentionMultiheadKernel."
            )

        self.kernel = kernel

        self.validate_configuration()

    # ------------------------------------------------------------------
    # Stable architecture inspection
    # ------------------------------------------------------------------

    @property
    def query_dim(self) -> int:
        return self.config.query_dim

    @property
    def key_dim(self) -> int:
        return self.kernel.key_dim

    @property
    def value_dim(self) -> int:
        return self.kernel.value_dim

    @property
    def num_heads(self) -> int:
        return self.config.num_heads

    @property
    def key_head_dim(self) -> int:
        return self.kernel.key_head_dim

    @property
    def value_head_dim(self) -> int:
        return self.kernel.value_head_dim

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    @property
    def zero_history_policy(
        self,
    ) -> TemporalQueryRetrievalZeroHistoryPolicy:
        return self.config.zero_history_policy

    @property
    def absolute_tolerance(self) -> float:
        return self.kernel.normalizer.absolute_tolerance

    @property
    def relative_tolerance(self) -> float:
        return self.kernel.normalizer.relative_tolerance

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
        return self.kernel.device

    @property
    def dtype(self) -> torch.dtype:
        return self.kernel.dtype

    # Non-registering convenience accessors.
    @property
    def projections(self) -> HazardCrossAttentionProjections:
        return self.kernel.projections

    @property
    def normalizer(self) -> HazardCrossAttentionNormalizer:
        return self.kernel.normalizer

    @property
    def query_projection(self) -> nn.Linear:
        return self.kernel.query_projection

    @property
    def key_projection(self) -> nn.Linear:
        return self.kernel.key_projection

    @property
    def value_projection(self) -> nn.Linear:
        return self.kernel.value_projection

    @property
    def output_projection(self) -> nn.Linear:
        return self.kernel.output_projection

    # ------------------------------------------------------------------
    # Configuration and explicit snapshots
    # ------------------------------------------------------------------

    def validate_configuration(self) -> None:
        """Validate facade, kernel, parameter ownership, and training state."""

        _validate_config(
            self.config
        )
        _require_positive_int(
            "sequence_dim",
            self.sequence_dim,
        )

        if not isinstance(
            self.kernel,
            HazardCrossAttentionMultiheadKernel,
        ):
            raise TypeError(
                "kernel must remain a "
                "HazardCrossAttentionMultiheadKernel."
            )

        self.kernel.validate_configuration()

        if self.kernel.config != self.config:
            raise ValueError(
                "kernel.config must equal the facade config."
            )
        if self.kernel.sequence_dim != self.sequence_dim:
            raise ValueError(
                "kernel.sequence_dim must equal the facade sequence_dim."
            )
        if self.parameter_count != self.kernel.parameter_count:
            raise ValueError(
                "All HazardCrossAttention parameters must be owned by the "
                "registered numerical kernel."
            )
        if (
            self.trainable_parameter_count
            != self.kernel.trainable_parameter_count
        ):
            raise ValueError(
                "All trainable HazardCrossAttention parameters must be owned "
                "by the registered numerical kernel."
            )

        _validate_uniform_training_state(
            self
        )

    def build_parameter_snapshot(
        self,
        *,
        checkpoint_id: str | None = None,
        checkpoint_fingerprint: str | None = None,
        training_step: int | None = None,
    ) -> MemoryParameterSnapshotProvenance:
        """
        Explicitly hash the current complete retrieval facade.

        No ordinary forward call hashes parameters implicitly.
        """

        return (
            build_hazard_cross_attention_parameter_snapshot_provenance(
                self,
                checkpoint_id=checkpoint_id,
                checkpoint_fingerprint=checkpoint_fingerprint,
                training_step=training_step,
            )
        )

    def validate_parameter_snapshot(
        self,
        parameter_snapshot: HazardCrossAttentionParameterSnapshot,
    ) -> None:
        """Validate an optional snapshot against the current facade."""

        _validate_snapshot(
            parameter_snapshot
        )

        validate_hazard_cross_attention_parameter_snapshot_provenance(
            self,
            parameter_snapshot,
        )

    # ------------------------------------------------------------------
    # Source compatibility and output construction
    # ------------------------------------------------------------------

    def validate_sources(
        self,
        source_urban_memory: UrbanMemory,
        source_hazard_query: HazardQueryEncoding,
        node_hazard_query: torch.Tensor,
    ) -> None:
        """Validate exact source contracts against this registered module."""

        _validate_sources(
            source_urban_memory,
            source_hazard_query,
        )

        if (
            source_urban_memory.sequence_hidden_dim
            != self.sequence_dim
        ):
            raise ValueError(
                "source_urban_memory sequence width does not match the "
                "HazardCrossAttention sequence_dim."
            )

        if (
            source_hazard_query.query_dim
            != self.query_dim
        ):
            raise ValueError(
                "source_hazard_query.query_dim does not match the "
                "HazardCrossAttention query_dim."
            )

        validate_hazard_cross_attention_module_source_compatibility(
            self,
            source_urban_memory=source_urban_memory,
            source_hazard_query=source_hazard_query,
            node_hazard_query=node_hazard_query,
            config=self.config,
        )

    def _build_public_output(
        self,
        *,
        source_urban_memory: UrbanMemory,
        source_hazard_query: HazardQueryEncoding,
        node_hazard_query: torch.Tensor,
        retrieved_context: torch.Tensor,
        attention_weights: torch.Tensor,
        execution_metadata: HazardCrossAttentionExecutionMetadata,
        parameter_snapshot: HazardCrossAttentionParameterSnapshot,
        extra_architecture_metadata: Mapping[str, Any] | None,
        extra_lineage_metadata: Mapping[str, Any] | None,
    ) -> TemporalQueryRetrievalOutput:
        computation_provenance = (
            build_hazard_cross_attention_computation_provenance(
                source_urban_memory=source_urban_memory,
                source_hazard_query=source_hazard_query,
                node_hazard_query=node_hazard_query,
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

        return TemporalQueryRetrievalOutput(
            retrieved_context=retrieved_context,
            attention_weights=attention_weights,
            source_sequence=(
                source_urban_memory.sequence_encoding
            ),
            query_alignment_fingerprint=(
                hazard_query_node_alignment_fingerprint(
                    source_urban_memory,
                    source_hazard_query,
                    node_hazard_query,
                )
            ),
            query_lineage_fingerprint=(
                source_hazard_query.lineage_fingerprint
            ),
            retrieval_kind=self.config.retrieval_kind,
            head_reduction=self.config.head_reduction,
            zero_history_policy=(
                self.config.zero_history_policy
            ),
            computation_provenance=computation_provenance,
            head_reduction_weights=None,
            absolute_tolerance=self.absolute_tolerance,
            relative_tolerance=self.relative_tolerance,
        )

    # ------------------------------------------------------------------
    # Numerical execution routes
    # ------------------------------------------------------------------

    def _standard_retrieval(
        self,
        *,
        source_urban_memory: UrbanMemory,
        node_hazard_query: torch.Tensor,
        timestep_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute the complete tensor-only numerical kernel exactly once."""

        return self.kernel(
            node_hazard_query,
            source_urban_memory.sequence_encoding.encoded_sequence,
            timestep_mask,
        )

    def _all_zero_retrieval(
        self,
        *,
        source_urban_memory: UrbanMemory,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create exact-zero retrieval tensors without invoking the kernel."""

        retrieved_context = torch.zeros(
            (
                source_urban_memory.node_count,
                self.output_dim,
            ),
            dtype=source_urban_memory.dtype,
            device=source_urban_memory.device,
        )

        attention_weights = torch.zeros(
            (
                source_urban_memory.node_count,
                self.num_heads,
                source_urban_memory.sequence_length,
            ),
            dtype=source_urban_memory.dtype,
            device=source_urban_memory.device,
        )

        return (
            retrieved_context,
            attention_weights,
        )

    # ------------------------------------------------------------------
    # Public execution
    # ------------------------------------------------------------------

    def retrieve_with_run(
        self,
        source_urban_memory: UrbanMemory,
        source_hazard_query: HazardQueryEncoding,
        *,
        parameter_snapshot: HazardCrossAttentionParameterSnapshot = None,
        extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
    ) -> HazardCrossAttentionRun:
        """
        Execute one complete Phase 10 retrieval and retain its rich run.

        Validation order is intentionally frozen:

        1. facade and child configuration;
        2. source object types;
        3. explicit query alignment and history partition;
        4. module/source compatibility;
        5. optional parameter-snapshot freshness;
        6. zero-history policy;
        7. execution-path selection;
        8. kernel execution at most once;
        9. provenance and public-output construction.

        A stale snapshot therefore fails even when every history row is empty.
        """

        self.validate_configuration()

        _validate_sources(
            source_urban_memory,
            source_hazard_query,
        )
        _validate_snapshot(
            parameter_snapshot
        )
        _validate_metadata_mapping(
            "extra_architecture_metadata",
            extra_architecture_metadata,
        )
        _validate_metadata_mapping(
            "extra_lineage_metadata",
            extra_lineage_metadata,
        )

        (
            node_hazard_query,
            timestep_mask,
            history_lengths,
            nonempty_node_indices,
            zero_history_node_indices,
        ) = prepare_hazard_cross_attention_masking_inputs(
            source_urban_memory,
            source_hazard_query,
            expected_query_dim=self.query_dim,
        )

        self.validate_sources(
            source_urban_memory,
            source_hazard_query,
            node_hazard_query,
        )

        # Snapshot validation deliberately precedes path selection.
        self.validate_parameter_snapshot(
            parameter_snapshot
        )

        _validate_zero_history_policy(
            self.config,
            zero_history_node_indices=(
                zero_history_node_indices
            ),
        )

        all_zero_history = batch_is_all_zero_history(
            timestep_mask
        )

        execution_path = (
            HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
            if all_zero_history
            else HazardCrossAttentionExecutionPath.STANDARD
        )

        execution_metadata = (
            build_hazard_cross_attention_execution_metadata(
                source_urban_memory=source_urban_memory,
                source_hazard_query=source_hazard_query,
                history_lengths=history_lengths,
                nonempty_node_indices=nonempty_node_indices,
                zero_history_node_indices=zero_history_node_indices,
                config=self.config,
                execution_path=execution_path,
                training=self.training,
                key_dim=self.key_dim,
                value_dim=self.value_dim,
            )
        )

        if all_zero_history:
            (
                retrieved_context,
                attention_weights,
            ) = self._all_zero_retrieval(
                source_urban_memory=source_urban_memory,
            )
        else:
            (
                retrieved_context,
                attention_weights,
            ) = self._standard_retrieval(
                source_urban_memory=source_urban_memory,
                node_hazard_query=node_hazard_query,
                timestep_mask=timestep_mask,
            )

        public_output = self._build_public_output(
            source_urban_memory=source_urban_memory,
            source_hazard_query=source_hazard_query,
            node_hazard_query=node_hazard_query,
            retrieved_context=retrieved_context,
            attention_weights=attention_weights,
            execution_metadata=execution_metadata,
            parameter_snapshot=parameter_snapshot,
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        )

        return HazardCrossAttentionRun(
            public_output=public_output,
            source_urban_memory=source_urban_memory,
            source_hazard_query=source_hazard_query,
            node_hazard_query=node_hazard_query,
            execution_metadata=execution_metadata,
        )

    def forward(
        self,
        source_urban_memory: UrbanMemory,
        source_hazard_query: HazardQueryEncoding,
        *,
        parameter_snapshot: HazardCrossAttentionParameterSnapshot = None,
        extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
    ) -> TemporalQueryRetrievalOutput:
        """
        Return the shared public retrieval output.

        The rich run is constructed once internally and its completed public
        output is returned. No numerical stage is rerun.
        """

        return self.retrieve_with_run(
            source_urban_memory,
            source_hazard_query,
            parameter_snapshot=parameter_snapshot,
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        ).public_output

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
            f"zero_history_policy={self.zero_history_policy.value!r}, "
            f"absolute_tolerance={self.absolute_tolerance:.8g}, "
            f"relative_tolerance={self.relative_tolerance:.8g}"
        )


# =============================================================================
# Builders, predicates, and thin execution helpers
# =============================================================================


def build_hazard_cross_attention(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
    kernel: (
        HazardCrossAttentionMultiheadKernel
        | None
    ) = None,
) -> HazardCrossAttention:
    """Build the public Phase 10 hazard-to-memory retrieval facade."""

    return HazardCrossAttention(
        config,
        sequence_dim=sequence_dim,
        kernel=kernel,
    )


def is_hazard_cross_attention(
    value: object,
) -> bool:
    """Return whether ``value`` is the canonical public Phase 10 facade."""

    return isinstance(
        value,
        HazardCrossAttention,
    )


def retrieve_hazard_conditioned_temporal_memory(
    module: HazardCrossAttention,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    *,
    parameter_snapshot: HazardCrossAttentionParameterSnapshot = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
) -> TemporalQueryRetrievalOutput:
    """Thin functional wrapper returning the shared retrieval output."""

    if not isinstance(
        module,
        HazardCrossAttention,
    ):
        raise TypeError(
            "module must be a HazardCrossAttention."
        )

    return module(
        source_urban_memory,
        source_hazard_query,
        parameter_snapshot=parameter_snapshot,
        extra_architecture_metadata=(
            extra_architecture_metadata
        ),
        extra_lineage_metadata=(
            extra_lineage_metadata
        ),
    )


def retrieve_hazard_conditioned_temporal_memory_with_run(
    module: HazardCrossAttention,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    *,
    parameter_snapshot: HazardCrossAttentionParameterSnapshot = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
) -> HazardCrossAttentionRun:
    """Thin functional wrapper returning the completed rich retrieval run."""

    if not isinstance(
        module,
        HazardCrossAttention,
    ):
        raise TypeError(
            "module must be a HazardCrossAttention."
        )

    return module.retrieve_with_run(
        source_urban_memory,
        source_hazard_query,
        parameter_snapshot=parameter_snapshot,
        extra_architecture_metadata=(
            extra_architecture_metadata
        ),
        extra_lineage_metadata=(
            extra_lineage_metadata
        ),
    )


# =============================================================================
# Compact aliases
# =============================================================================


HazardTemporalCrossAttention = HazardCrossAttention
HazardMemoryCrossAttention = HazardCrossAttention
TemporalHazardMemoryRetriever = HazardCrossAttention

build_hazard_temporal_cross_attention = (
    build_hazard_cross_attention
)
build_hazard_memory_cross_attention = (
    build_hazard_cross_attention
)

run_hazard_cross_attention = (
    retrieve_hazard_conditioned_temporal_memory
)
run_hazard_cross_attention_with_run = (
    retrieve_hazard_conditioned_temporal_memory_with_run
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    "HAZARD_CROSS_ATTENTION_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_COMPONENT_NAME",
    "HAZARD_CROSS_ATTENTION_COMPONENT_KIND",
    "HAZARD_CROSS_ATTENTION_EXECUTION_PIPELINE",
    "HAZARD_CROSS_ATTENTION_PUBLIC_FORWARD_POLICY",
    "HAZARD_CROSS_ATTENTION_RICH_RUN_POLICY",
    "HAZARD_CROSS_ATTENTION_EXECUTION_COUNT_POLICY",
    "HAZARD_CROSS_ATTENTION_SOURCE_SEQUENCE_POLICY",
    "HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY",
    "HAZARD_CROSS_ATTENTION_QUERY_ALIGNMENT_POLICY",
    "HAZARD_CROSS_ATTENTION_SNAPSHOT_POLICY",
    "HAZARD_CROSS_ATTENTION_STANDARD_PATH_POLICY",
    "HAZARD_CROSS_ATTENTION_ALL_ZERO_PATH_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY",
    "HAZARD_CROSS_ATTENTION_TRAINING_STATE_POLICY",
    "HAZARD_CROSS_ATTENTION_PARAMETER_POLICY",
    "HAZARD_CROSS_ATTENTION_FUSION_POLICY",
    "HAZARD_CROSS_ATTENTION_SCIENTIFIC_INTERPRETATION",
    "HazardCrossAttentionConfig",
    "HazardCrossAttentionParameterSnapshot",
    "HazardCrossAttentionOutput",
    "build_hazard_cross_attention_execution_metadata",
    "HazardCrossAttention",
    "HazardTemporalCrossAttention",
    "HazardMemoryCrossAttention",
    "TemporalHazardMemoryRetriever",
    "build_hazard_cross_attention",
    "build_hazard_temporal_cross_attention",
    "build_hazard_memory_cross_attention",
    "is_hazard_cross_attention",
    "retrieve_hazard_conditioned_temporal_memory",
    "retrieve_hazard_conditioned_temporal_memory_with_run",
    "run_hazard_cross_attention",
    "run_hazard_cross_attention_with_run",
)
