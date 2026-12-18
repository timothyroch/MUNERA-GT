"""
Separate Phase 10 hazard-memory output fusion.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    output_fusion.py

This module consumes one already-completed ``HazardCrossAttentionRun`` and
constructs the shared public ``HazardQueriedMemory`` output.

The initial Phase 10 implementation supports exactly two policies.

``retrieved_only``
    fused_memory = retrieved_context

    This is a zero-arithmetic identity path:

    - no query projection exists;
    - no residual addition executes;
    - the exact retrieved-context tensor is reused as fused memory;
    - the fusion module owns zero parameters.

``projected_sum``
    projected_hazard_query = Wf(node_hazard_query)
    fused_memory = retrieved_context + projected_hazard_query

    The hazard-query projection is always explicit, even when query and
    retrieval dimensions happen to match. ``Wf`` is one learned linear map
    ``Q -> R`` and is the only parameterized fusion operation.

The ordinary ``forward`` method returns the shared semantic output:

    HazardQueriedMemory

The richer ``fuse_with_run`` method returns:

    HazardMemoryFusionRun

Both methods consume an already-completed retrieval run. Cross-attention is
never re-executed.

Boundary
--------
This module does not:

- accept raw ``UrbanMemory`` and ``HazardQueryEncoding`` independently;
- run hazard-to-memory cross-attention;
- consume optional generic pooled memory;
- consume current node state;
- implement concatenation, gating, FiLM, or hidden fusion MLPs;
- apply dropout;
- force projected-sum zero-history rows back to zero.

The final point is intentional. Retrieval remains exact zero for zero-history
nodes, but ``projected_sum`` may still produce nonzero fused memory from the
hazard query itself.

Provenance and snapshots
------------------------
Parameter snapshots are explicit and optional. Ordinary fusion does not hash
parameters. When supplied, a snapshot is validated before any fusion arithmetic
executes.

Interpretation
--------------
The fused representation is a learned post-retrieval model state. It is not a
causal effect estimate, calibrated uncertainty, or direct raw-feature
importance score.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Final, TypeAlias

import torch
from torch import nn

from ...memory.config import (
    HazardMemoryFusionConfig,
)
from ...memory.schemas.hazard_queried_memory import (
    HazardMemoryFusionPolicy,
    HazardQueriedMemory,
)
from ...memory.schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ._provenance import (
    build_hazard_memory_fusion_computation_provenance,
    build_hazard_memory_fusion_parameter_snapshot_provenance,
    expected_hazard_memory_fusion_parameter_count,
    validate_hazard_memory_fusion_dimensions,
    validate_hazard_memory_fusion_module_source_compatibility,
    validate_hazard_memory_fusion_parameter_snapshot_provenance,
)
from .schemas import (
    HazardCrossAttentionRun,
    HazardMemoryFusionExecutionMetadata,
    HazardMemoryFusionExecutionPath,
    HazardMemoryFusionRun,
)


# =============================================================================
# Implementation identity and frozen policies
# =============================================================================


HAZARD_MEMORY_FUSION_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_MEMORY_FUSION_COMPONENT_NAME: Final[str] = (
    "hazard_memory_fusion"
)

HAZARD_MEMORY_FUSION_COMPONENT_KIND: Final[str] = (
    "post_retrieval_hazard_memory_fusion"
)

HAZARD_MEMORY_FUSION_EXECUTION_PIPELINE: Final[tuple[str, ...]] = (
    "validate_fusion_configuration",
    "validate_completed_cross_attention_run",
    "validate_module_source_compatibility",
    "validate_optional_parameter_snapshot",
    "execute_retrieved_only_or_projected_sum_once",
    "construct_fusion_execution_metadata",
    "construct_fusion_computation_provenance",
    "construct_hazard_queried_memory",
    "construct_optional_rich_run",
)

HAZARD_MEMORY_FUSION_PUBLIC_FORWARD_POLICY: Final[str] = (
    "forward_returns_hazard_queried_memory"
)

HAZARD_MEMORY_FUSION_RICH_RUN_POLICY: Final[str] = (
    "fuse_with_run_returns_completed_run_without_retrieval_reexecution"
)

HAZARD_MEMORY_FUSION_INITIAL_POLICY_SET: Final[tuple[str, ...]] = (
    HazardMemoryFusionPolicy.RETRIEVED_ONLY.value,
    HazardMemoryFusionPolicy.PROJECTED_SUM.value,
)

HAZARD_MEMORY_FUSION_RETRIEVED_ONLY_POLICY: Final[str] = (
    "exact_retrieved_context_tensor_identity_with_zero_arithmetic"
)

HAZARD_MEMORY_FUSION_PROJECTED_SUM_POLICY: Final[str] = (
    "explicit_linear_hazard_query_projection_plus_retrieved_context"
)

HAZARD_MEMORY_FUSION_QUERY_PROJECTION_POLICY: Final[str] = (
    "always_explicit_for_projected_sum_even_when_dimensions_match"
)

HAZARD_MEMORY_FUSION_PARAMETER_POLICY: Final[str] = (
    "zero_parameters_for_retrieved_only_one_linear_query_projection_for_projected_sum"
)

HAZARD_MEMORY_FUSION_SOURCE_POLICY: Final[str] = (
    "consume_one_completed_hazard_cross_attention_run_without_reexecution"
)

HAZARD_MEMORY_FUSION_GENERIC_POOLING_POLICY: Final[str] = (
    "generic_temporal_pooling_not_consumed"
)

HAZARD_MEMORY_FUSION_CURRENT_NODE_POLICY: Final[str] = (
    "current_node_state_not_consumed"
)

HAZARD_MEMORY_FUSION_DROPOUT_POLICY: Final[str] = "disabled"

HAZARD_MEMORY_FUSION_COMPONENT_RETENTION_POLICY: Final[str] = (
    "retain_projected_hazard_query_only_when_diagnostics_preservation_enabled"
)

HAZARD_MEMORY_FUSION_ZERO_HISTORY_POLICY: Final[str] = (
    "retrieval_remains_zero_but_projected_sum_may_add_hazard_query_state"
)

HAZARD_MEMORY_FUSION_SNAPSHOT_POLICY: Final[str] = (
    "explicit_optional_snapshot_validated_before_fusion_arithmetic"
)

HAZARD_MEMORY_FUSION_EXECUTION_COUNT_POLICY: Final[str] = (
    "fusion_arithmetic_executes_at_most_once_per_call"
)

HAZARD_MEMORY_FUSION_TRAINING_STATE_POLICY: Final[str] = (
    "facade_and_registered_query_projection_share_train_eval_state"
)

HAZARD_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_post_retrieval_representation_not_causal_effect"
)

HAZARD_MEMORY_FUSION_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)


# =============================================================================
# Public aliases
# =============================================================================


HazardMemoryFusionParameterSnapshot: TypeAlias = (
    MemoryParameterSnapshotProvenance
    | None
)

HazardMemoryFusionOutput: TypeAlias = HazardQueriedMemory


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
    config: HazardMemoryFusionConfig,
) -> None:
    if not isinstance(
        config,
        HazardMemoryFusionConfig,
    ):
        raise TypeError(
            "config must be a HazardMemoryFusionConfig."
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


def _validate_source_run(
    source_cross_attention_run: HazardCrossAttentionRun,
) -> None:
    if not isinstance(
        source_cross_attention_run,
        HazardCrossAttentionRun,
    ):
        raise TypeError(
            "source_cross_attention_run must be a "
            "HazardCrossAttentionRun."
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
                "HazardMemoryFusion and every registered child must share "
                "one train/eval state; child "
                f"{name!r} has training={child.training}, expected "
                f"{expected}."
            )


def _validate_floating_matrix(
    name: str,
    value: torch.Tensor,
    *,
    node_count: int,
    width: int,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
) -> None:
    if not isinstance(value, torch.Tensor):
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
    if value.ndim != 2:
        raise ValueError(
            f"{name} must have shape [N, D]; observed "
            f"{tuple(value.shape)}."
        )
    if tuple(value.shape) != (
        node_count,
        width,
    ):
        raise ValueError(
            f"{name} must have shape {(node_count, width)}; observed "
            f"{tuple(value.shape)}."
        )
    if value.device != expected_device:
        raise ValueError(
            f"{name} must use device {expected_device}; observed "
            f"{value.device}."
        )
    if value.dtype != expected_dtype:
        raise ValueError(
            f"{name} must use dtype {expected_dtype}; observed "
            f"{value.dtype}."
        )
    if value.dtype not in HAZARD_MEMORY_FUSION_SUPPORTED_DTYPES:
        raise ValueError(
            f"{name} must use torch.float32 or torch.float64."
        )
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(
            f"{name} must contain only finite values."
        )


# =============================================================================
# Query-projection helpers
# =============================================================================


def validate_projected_hazard_query(
    projected_hazard_query: torch.Tensor,
    *,
    node_count: int,
    output_dim: int,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
) -> None:
    """Validate the explicit ``[N,R]`` projected hazard-query state."""

    _require_positive_int(
        "node_count",
        node_count,
    )
    _require_positive_int(
        "output_dim",
        output_dim,
    )

    _validate_floating_matrix(
        "projected_hazard_query",
        projected_hazard_query,
        node_count=node_count,
        width=output_dim,
        expected_device=expected_device,
        expected_dtype=expected_dtype,
    )


def validate_projected_sum_inputs(
    retrieved_context: torch.Tensor,
    projected_hazard_query: torch.Tensor,
) -> None:
    """Validate the two ``[N,R]`` operands of projected residual fusion."""

    if not isinstance(
        retrieved_context,
        torch.Tensor,
    ):
        raise TypeError(
            "retrieved_context must be a tensor."
        )
    if not isinstance(
        projected_hazard_query,
        torch.Tensor,
    ):
        raise TypeError(
            "projected_hazard_query must be a tensor."
        )

    if retrieved_context.ndim != 2:
        raise ValueError(
            "retrieved_context must have shape [N, R]."
        )

    validate_projected_hazard_query(
        projected_hazard_query,
        node_count=int(retrieved_context.shape[0]),
        output_dim=int(retrieved_context.shape[1]),
        expected_device=retrieved_context.device,
        expected_dtype=retrieved_context.dtype,
    )

    if retrieved_context.is_meta:
        raise ValueError(
            "retrieved_context cannot reside on the meta device."
        )
    if retrieved_context.layout != torch.strided:
        raise ValueError(
            "retrieved_context must use strided tensor layout."
        )
    if retrieved_context.dtype not in HAZARD_MEMORY_FUSION_SUPPORTED_DTYPES:
        raise ValueError(
            "retrieved_context must use torch.float32 or torch.float64."
        )
    if not bool(torch.isfinite(retrieved_context).all().item()):
        raise ValueError(
            "retrieved_context must contain only finite values."
        )


def projected_sum_hazard_memory(
    retrieved_context: torch.Tensor,
    projected_hazard_query: torch.Tensor,
) -> torch.Tensor:
    """Return ``retrieved_context + projected_hazard_query`` exactly once."""

    validate_projected_sum_inputs(
        retrieved_context,
        projected_hazard_query,
    )

    fused_memory = (
        retrieved_context
        + projected_hazard_query
    )

    if tuple(fused_memory.shape) != tuple(
        retrieved_context.shape
    ):
        raise RuntimeError(
            "Projected-sum fusion changed the retrieval shape."
        )
    if fused_memory.device != retrieved_context.device:
        raise RuntimeError(
            "Projected-sum fusion changed the tensor device."
        )
    if fused_memory.dtype != retrieved_context.dtype:
        raise RuntimeError(
            "Projected-sum fusion changed the tensor dtype."
        )
    if not bool(torch.isfinite(fused_memory).all().item()):
        raise ValueError(
            "Projected-sum fused memory must remain finite."
        )

    return fused_memory


# =============================================================================
# Execution metadata
# =============================================================================


def build_hazard_memory_fusion_execution_metadata(
    *,
    source_cross_attention_run: HazardCrossAttentionRun,
    config: HazardMemoryFusionConfig,
    training: bool,
) -> HazardMemoryFusionExecutionMetadata:
    """Build immutable metadata for one completed fusion execution."""

    _validate_source_run(
        source_cross_attention_run
    )
    _validate_config(
        config
    )

    validate_hazard_memory_fusion_dimensions(
        config,
        retrieval_dim=source_cross_attention_run.output_dim,
        query_dim=source_cross_attention_run.query_dim,
    )

    projected_sum = (
        config.policy
        == HazardMemoryFusionPolicy.PROJECTED_SUM
    )

    return HazardMemoryFusionExecutionMetadata(
        execution_path=(
            HazardMemoryFusionExecutionPath.PROJECTED_SUM
            if projected_sum
            else HazardMemoryFusionExecutionPath.RETRIEVED_ONLY
        ),
        fusion_policy=config.policy,
        training=training,
        fusion_executed=projected_sum,
        query_projection_executed=projected_sum,
        residual_addition_executed=projected_sum,
        node_count=source_cross_attention_run.node_count,
        zero_history_node_count=(
            source_cross_attention_run
            .execution_metadata
            .zero_history_node_count
        ),
        query_dim=source_cross_attention_run.query_dim,
        retrieval_dim=source_cross_attention_run.output_dim,
        output_dim=config.output_dim,
        preserve_components_for_diagnostics=(
            config.preserve_components_for_diagnostics
        ),
    )


# =============================================================================
# Public fusion module
# =============================================================================


class HazardMemoryFusion(
    nn.Module
):
    """
    Separate Phase 10 post-retrieval hazard-memory fusion module.

    Parameters
    ----------
    config:
        Frozen fusion configuration. Only ``retrieved_only`` and
        ``projected_sum`` are implemented initially.

    query_dim:
        Width ``Q`` of the retained node-aligned hazard query.

    retrieval_dim:
        Width ``R`` of the completed retrieved context.

    query_projection:
        Optional explicitly constructed ``Linear(Q,R)`` module. It is accepted
        only for ``projected_sum``. For ``retrieved_only`` it must be ``None``.

    Registered structure
    --------------------
    ``retrieved_only``
        ``query_projection`` is registered as ``None`` and the module owns no
        parameters.

    ``projected_sum``
        ``query_projection`` is one registered ``nn.Linear`` and owns every
        fusion parameter.
    """

    config: HazardMemoryFusionConfig
    query_dim: int
    retrieval_dim: int
    query_projection: nn.Linear | None

    def __init__(
        self,
        config: HazardMemoryFusionConfig,
        *,
        query_dim: int,
        retrieval_dim: int,
        query_projection: nn.Linear | None = None,
    ) -> None:
        super().__init__()

        _validate_config(
            config
        )
        _require_positive_int(
            "query_dim",
            query_dim,
        )
        _require_positive_int(
            "retrieval_dim",
            retrieval_dim,
        )

        validate_hazard_memory_fusion_dimensions(
            config,
            retrieval_dim=retrieval_dim,
            query_dim=query_dim,
        )

        self.config = config
        self.query_dim = query_dim
        self.retrieval_dim = retrieval_dim

        if (
            config.policy
            == HazardMemoryFusionPolicy.RETRIEVED_ONLY
        ):
            if query_projection is not None:
                raise ValueError(
                    "retrieved_only fusion must not register a "
                    "query_projection."
                )
            self.query_projection = None
        else:
            if query_projection is None:
                query_projection = nn.Linear(
                    query_dim,
                    retrieval_dim,
                    bias=config.use_bias,
                )

            if not isinstance(
                query_projection,
                nn.Linear,
            ):
                raise TypeError(
                    "query_projection must be an nn.Linear or None."
                )

            self.query_projection = query_projection

        self.validate_configuration()

    # ------------------------------------------------------------------
    # Stable architecture inspection
    # ------------------------------------------------------------------

    @property
    def policy(self) -> HazardMemoryFusionPolicy:
        return self.config.policy

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    @property
    def preserves_components(self) -> bool:
        return self.config.preserve_components_for_diagnostics

    @property
    def is_retrieved_only(self) -> bool:
        return (
            self.policy
            == HazardMemoryFusionPolicy.RETRIEVED_ONLY
        )

    @property
    def is_projected_sum(self) -> bool:
        return (
            self.policy
            == HazardMemoryFusionPolicy.PROJECTED_SUM
        )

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
    def parameter_device(self) -> torch.device | None:
        if self.query_projection is None:
            return None
        return self.query_projection.weight.device

    @property
    def parameter_dtype(self) -> torch.dtype | None:
        if self.query_projection is None:
            return None
        return self.query_projection.weight.dtype

    # ------------------------------------------------------------------
    # Configuration and snapshots
    # ------------------------------------------------------------------

    def validate_configuration(self) -> None:
        _validate_config(
            self.config
        )
        _require_positive_int(
            "query_dim",
            self.query_dim,
        )
        _require_positive_int(
            "retrieval_dim",
            self.retrieval_dim,
        )

        validate_hazard_memory_fusion_dimensions(
            self.config,
            retrieval_dim=self.retrieval_dim,
            query_dim=self.query_dim,
        )

        expected_parameter_count = (
            expected_hazard_memory_fusion_parameter_count(
                self.config,
                retrieval_dim=self.retrieval_dim,
                query_dim=self.query_dim,
            )
        )

        if self.is_retrieved_only:
            if self.query_projection is not None:
                raise ValueError(
                    "retrieved_only fusion must keep "
                    "query_projection=None."
                )
        else:
            if not isinstance(
                self.query_projection,
                nn.Linear,
            ):
                raise TypeError(
                    "projected_sum fusion requires one nn.Linear "
                    "query_projection."
                )

            if (
                self.query_projection.in_features
                != self.query_dim
            ):
                raise ValueError(
                    "query_projection.in_features must equal query_dim."
                )
            if (
                self.query_projection.out_features
                != self.retrieval_dim
            ):
                raise ValueError(
                    "query_projection.out_features must equal "
                    "retrieval_dim."
                )

            observed_bias = (
                self.query_projection.bias
                is not None
            )
            if observed_bias != self.config.use_bias:
                raise ValueError(
                    "query_projection bias presence must match "
                    "config.use_bias."
                )

        if self.parameter_count != expected_parameter_count:
            raise ValueError(
                "HazardMemoryFusion parameter count does not match the "
                "frozen initial architecture; expected "
                f"{expected_parameter_count}, observed "
                f"{self.parameter_count}."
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
        """Explicitly hash the current fusion parameters."""

        return (
            build_hazard_memory_fusion_parameter_snapshot_provenance(
                self,
                checkpoint_id=checkpoint_id,
                checkpoint_fingerprint=checkpoint_fingerprint,
                training_step=training_step,
            )
        )

    def validate_parameter_snapshot(
        self,
        parameter_snapshot: HazardMemoryFusionParameterSnapshot,
    ) -> None:
        """Validate one optional explicit snapshot before fusion."""

        _validate_snapshot(
            parameter_snapshot
        )

        validate_hazard_memory_fusion_parameter_snapshot_provenance(
            self,
            parameter_snapshot,
        )

    # ------------------------------------------------------------------
    # Source compatibility
    # ------------------------------------------------------------------

    def validate_source_run(
        self,
        source_cross_attention_run: HazardCrossAttentionRun,
    ) -> None:
        """Validate a completed retrieval run against this fusion module."""

        _validate_source_run(
            source_cross_attention_run
        )

        if (
            source_cross_attention_run.query_dim
            != self.query_dim
        ):
            raise ValueError(
                "source_cross_attention_run query width does not match "
                "fusion query_dim."
            )

        if (
            source_cross_attention_run.output_dim
            != self.retrieval_dim
        ):
            raise ValueError(
                "source_cross_attention_run retrieval width does not match "
                "fusion retrieval_dim."
            )

        validate_hazard_memory_fusion_module_source_compatibility(
            self,
            source_cross_attention_run=source_cross_attention_run,
            config=self.config,
        )

    # ------------------------------------------------------------------
    # Numerical policy implementations
    # ------------------------------------------------------------------

    def project_hazard_query(
        self,
        node_hazard_query: torch.Tensor,
    ) -> torch.Tensor:
        """Execute the explicit ``Q -> R`` projection for projected sum."""

        if not self.is_projected_sum:
            raise RuntimeError(
                "project_hazard_query is available only for "
                "projected_sum fusion."
            )

        if self.query_projection is None:
            raise RuntimeError(
                "projected_sum fusion has no query_projection."
            )

        _validate_floating_matrix(
            "node_hazard_query",
            node_hazard_query,
            node_count=int(node_hazard_query.shape[0]),
            width=self.query_dim,
            expected_device=self.query_projection.weight.device,
            expected_dtype=self.query_projection.weight.dtype,
        )

        projected = self.query_projection(
            node_hazard_query
        )

        validate_projected_hazard_query(
            projected,
            node_count=int(node_hazard_query.shape[0]),
            output_dim=self.output_dim,
            expected_device=node_hazard_query.device,
            expected_dtype=node_hazard_query.dtype,
        )

        return projected

    def _retrieved_only(
        self,
        source_cross_attention_run: HazardCrossAttentionRun,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        """Reuse the exact retrieved-context tensor with zero arithmetic."""

        return (
            source_cross_attention_run.retrieved_context,
            {},
        )

    def _projected_sum(
        self,
        source_cross_attention_run: HazardCrossAttentionRun,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        """Project the aligned query once and add it to retrieval once."""

        projected_hazard_query = self.project_hazard_query(
            source_cross_attention_run.node_hazard_query
        )

        fused_memory = projected_sum_hazard_memory(
            source_cross_attention_run.retrieved_context,
            projected_hazard_query,
        )

        components = (
            {
                "projected_hazard_query": (
                    projected_hazard_query
                ),
            }
            if self.preserves_components
            else {}
        )

        return (
            fused_memory,
            components,
        )

    # ------------------------------------------------------------------
    # Output construction
    # ------------------------------------------------------------------

    def _build_public_output(
        self,
        *,
        source_cross_attention_run: HazardCrossAttentionRun,
        fused_memory: torch.Tensor,
        fusion_components: Mapping[str, torch.Tensor],
        execution_metadata: HazardMemoryFusionExecutionMetadata,
        parameter_snapshot: HazardMemoryFusionParameterSnapshot,
        extra_architecture_metadata: Mapping[str, Any] | None,
        extra_lineage_metadata: Mapping[str, Any] | None,
    ) -> HazardQueriedMemory:
        computation_provenance = (
            build_hazard_memory_fusion_computation_provenance(
                source_cross_attention_run=(
                    source_cross_attention_run
                ),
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

        return HazardQueriedMemory(
            source_urban_memory=(
                source_cross_attention_run
                .source_urban_memory
            ),
            source_hazard_query=(
                source_cross_attention_run
                .source_hazard_query
            ),
            node_hazard_query=(
                source_cross_attention_run
                .node_hazard_query
            ),
            retrieval=(
                source_cross_attention_run
                .public_output
            ),
            fused_memory=fused_memory,
            fusion_policy=self.policy,
            computation_provenance=(
                computation_provenance
            ),
            fusion_components=(
                fusion_components
            ),
        )

    # ------------------------------------------------------------------
    # Public execution
    # ------------------------------------------------------------------

    def fuse_with_run(
        self,
        source_cross_attention_run: HazardCrossAttentionRun,
        *,
        parameter_snapshot: HazardMemoryFusionParameterSnapshot = None,
        extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
    ) -> HazardMemoryFusionRun:
        """
        Fuse one completed retrieval run without rerunning cross-attention.

        Validation order is frozen:

        1. fusion and child configuration;
        2. completed retrieval-run contract;
        3. module/source compatibility;
        4. optional parameter-snapshot freshness;
        5. exactly one selected fusion policy execution;
        6. execution metadata and provenance;
        7. shared public output and rich-run construction.
        """

        self.validate_configuration()

        _validate_source_run(
            source_cross_attention_run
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

        self.validate_source_run(
            source_cross_attention_run
        )

        # Snapshot validation deliberately precedes fusion arithmetic.
        self.validate_parameter_snapshot(
            parameter_snapshot
        )

        if self.is_retrieved_only:
            (
                fused_memory,
                fusion_components,
            ) = self._retrieved_only(
                source_cross_attention_run
            )
        else:
            (
                fused_memory,
                fusion_components,
            ) = self._projected_sum(
                source_cross_attention_run
            )

        execution_metadata = (
            build_hazard_memory_fusion_execution_metadata(
                source_cross_attention_run=(
                    source_cross_attention_run
                ),
                config=self.config,
                training=self.training,
            )
        )

        public_output = self._build_public_output(
            source_cross_attention_run=(
                source_cross_attention_run
            ),
            fused_memory=fused_memory,
            fusion_components=fusion_components,
            execution_metadata=execution_metadata,
            parameter_snapshot=parameter_snapshot,
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        )

        return HazardMemoryFusionRun(
            public_output=public_output,
            source_cross_attention_run=(
                source_cross_attention_run
            ),
            execution_metadata=execution_metadata,
        )

    def forward(
        self,
        source_cross_attention_run: HazardCrossAttentionRun,
        *,
        parameter_snapshot: HazardMemoryFusionParameterSnapshot = None,
        extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
    ) -> HazardQueriedMemory:
        """
        Return the shared fused-memory output without recomputation.

        The rich run is constructed once internally and its completed public
        output is returned.
        """

        return self.fuse_with_run(
            source_cross_attention_run,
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
            f"policy={self.policy.value!r}, "
            f"query_dim={self.query_dim}, "
            f"retrieval_dim={self.retrieval_dim}, "
            f"output_dim={self.output_dim}, "
            f"use_bias={self.config.use_bias}, "
            f"preserve_components_for_diagnostics="
            f"{self.preserves_components}"
        )


# =============================================================================
# Builders, predicates, and thin functional wrappers
# =============================================================================


def build_hazard_memory_fusion(
    config: HazardMemoryFusionConfig,
    *,
    query_dim: int,
    retrieval_dim: int,
    query_projection: nn.Linear | None = None,
) -> HazardMemoryFusion:
    """Build the separate initial Phase 10 fusion module."""

    return HazardMemoryFusion(
        config,
        query_dim=query_dim,
        retrieval_dim=retrieval_dim,
        query_projection=query_projection,
    )


def is_hazard_memory_fusion(
    value: object,
) -> bool:
    """Return whether ``value`` is the canonical Phase 10 fusion module."""

    return isinstance(
        value,
        HazardMemoryFusion,
    )


def fuse_hazard_queried_memory(
    module: HazardMemoryFusion,
    source_cross_attention_run: HazardCrossAttentionRun,
    *,
    parameter_snapshot: HazardMemoryFusionParameterSnapshot = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
) -> HazardQueriedMemory:
    """Thin functional wrapper returning the shared fused-memory output."""

    if not isinstance(
        module,
        HazardMemoryFusion,
    ):
        raise TypeError(
            "module must be a HazardMemoryFusion."
        )

    return module(
        source_cross_attention_run,
        parameter_snapshot=parameter_snapshot,
        extra_architecture_metadata=(
            extra_architecture_metadata
        ),
        extra_lineage_metadata=(
            extra_lineage_metadata
        ),
    )


def fuse_hazard_queried_memory_with_run(
    module: HazardMemoryFusion,
    source_cross_attention_run: HazardCrossAttentionRun,
    *,
    parameter_snapshot: HazardMemoryFusionParameterSnapshot = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
) -> HazardMemoryFusionRun:
    """Thin functional wrapper returning the completed rich fusion run."""

    if not isinstance(
        module,
        HazardMemoryFusion,
    ):
        raise TypeError(
            "module must be a HazardMemoryFusion."
        )

    return module.fuse_with_run(
        source_cross_attention_run,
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


HazardQueriedMemoryFusion = HazardMemoryFusion
PostRetrievalHazardFusion = HazardMemoryFusion
HazardRetrievalOutputFusion = HazardMemoryFusion

build_hazard_queried_memory_fusion = (
    build_hazard_memory_fusion
)
build_post_retrieval_hazard_fusion = (
    build_hazard_memory_fusion
)

run_hazard_memory_fusion = (
    fuse_hazard_queried_memory
)
run_hazard_memory_fusion_with_run = (
    fuse_hazard_queried_memory_with_run
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    "HAZARD_MEMORY_FUSION_IMPLEMENTATION_VERSION",
    "HAZARD_MEMORY_FUSION_COMPONENT_NAME",
    "HAZARD_MEMORY_FUSION_COMPONENT_KIND",
    "HAZARD_MEMORY_FUSION_EXECUTION_PIPELINE",
    "HAZARD_MEMORY_FUSION_PUBLIC_FORWARD_POLICY",
    "HAZARD_MEMORY_FUSION_RICH_RUN_POLICY",
    "HAZARD_MEMORY_FUSION_INITIAL_POLICY_SET",
    "HAZARD_MEMORY_FUSION_RETRIEVED_ONLY_POLICY",
    "HAZARD_MEMORY_FUSION_PROJECTED_SUM_POLICY",
    "HAZARD_MEMORY_FUSION_QUERY_PROJECTION_POLICY",
    "HAZARD_MEMORY_FUSION_PARAMETER_POLICY",
    "HAZARD_MEMORY_FUSION_SOURCE_POLICY",
    "HAZARD_MEMORY_FUSION_GENERIC_POOLING_POLICY",
    "HAZARD_MEMORY_FUSION_CURRENT_NODE_POLICY",
    "HAZARD_MEMORY_FUSION_DROPOUT_POLICY",
    "HAZARD_MEMORY_FUSION_COMPONENT_RETENTION_POLICY",
    "HAZARD_MEMORY_FUSION_ZERO_HISTORY_POLICY",
    "HAZARD_MEMORY_FUSION_SNAPSHOT_POLICY",
    "HAZARD_MEMORY_FUSION_EXECUTION_COUNT_POLICY",
    "HAZARD_MEMORY_FUSION_TRAINING_STATE_POLICY",
    "HAZARD_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION",
    "HAZARD_MEMORY_FUSION_SUPPORTED_DTYPES",
    "HazardMemoryFusionParameterSnapshot",
    "HazardMemoryFusionOutput",
    "validate_projected_hazard_query",
    "validate_projected_sum_inputs",
    "projected_sum_hazard_memory",
    "build_hazard_memory_fusion_execution_metadata",
    "HazardMemoryFusion",
    "HazardQueriedMemoryFusion",
    "PostRetrievalHazardFusion",
    "HazardRetrievalOutputFusion",
    "build_hazard_memory_fusion",
    "build_hazard_queried_memory_fusion",
    "build_post_retrieval_hazard_fusion",
    "is_hazard_memory_fusion",
    "fuse_hazard_queried_memory",
    "fuse_hazard_queried_memory_with_run",
    "run_hazard_memory_fusion",
    "run_hazard_memory_fusion_with_run",
)
