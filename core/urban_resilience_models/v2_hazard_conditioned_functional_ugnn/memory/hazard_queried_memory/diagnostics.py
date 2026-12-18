"""
Detached diagnostics for completed Phase 11 hazard-queried-memory runs.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                hazard_queried_memory/
                    diagnostics.py

Diagnostic boundary
-------------------
Diagnostics consume already-completed rich runs:

    HazardQueriedMemoryRun
        -> HazardQueriedMemoryFusionDiagnostics

    HazardQueriedMemoryOrchestrator
        + HazardQueriedMemoryRun
        -> HazardQueriedMemoryDiagnostics

The complete diagnostic bundle reuses the validated Phase 10 diagnostic
records for:

- temporal hazard cross-attention;
- Phase 10 retrieved-context versus hazard-query fusion.

It adds one Phase 11-specific diagnostic record for generic pooled memory
versus completed hazard-queried memory.

No function in this module calls:

- ``forward``;
- ``retrieve_with_run``;
- either ``fuse_with_run``;
- the cross-attention kernel;
- a projection layer;
- a graph-to-node alignment function;
- the Phase 11 orchestrator.

Diagnostics inspect detached completed tensors, immutable execution metadata,
registered module structure, and stable provenance only.

Phase 11 fusion diagnostics cover:

- ``queried_only``, ``residual_add``, and ``concatenate_project`` routing;
- exact queried-memory identity for ``queried_only``;
- exact residual equation for ``residual_add``;
- retained base-then-queried concatenation validation;
- retained projected-output identity;
- base-memory availability versus consumption;
- final-versus-queried deltas when widths are comparable;
- zero-history row magnitudes;
- non-finite counts and row-norm summaries;
- exact completed source-chain identities;
- alignment, architecture, snapshot, and lineage fingerprints.

Complete diagnostics cover:

- the exact three-stage execution order;
- dimensional compatibility across retrieval, Phase 10 fusion, and Phase 11
  fusion;
- shared node and zero-history counts;
- exact run-lineage references between all diagnostic records;
- total parameter counts and explicit snapshot availability.

All public diagnostic records are:

- frozen;
- tensor-free;
- serializable through ``semantic_dict()``;
- deterministically fingerprinted.

Interpretation
--------------
Norms, deltas, attention concentration, and component magnitudes describe
internal learned representations. They are not causal hazard effects,
calibrated uncertainty, raw-feature importance, or mechanistic evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from hashlib import sha256
import json
import math
from typing import Any, Final, Self

import torch

from ...hazard.cross_attention.diagnostics import (
    HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD,
    HazardCrossAttentionDiagnostics,
    HazardMemoryFusionDiagnostics,
    compute_hazard_cross_attention_diagnostics,
    compute_hazard_memory_fusion_diagnostics,
    validate_hazard_cross_attention_diagnostics_compatibility,
    validate_hazard_memory_fusion_diagnostics_compatibility,
)
from .hazard_queried_memory import (
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER,
    HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION,
    HazardQueriedMemoryOrchestrator,
    hazard_queried_memory_orchestrator_architecture_fingerprint,
    validate_hazard_queried_memory_module_interfaces,
)
from .memory_fusion import (
    HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION,
    HazardQueriedMemoryFusion,
    hazard_queried_memory_fusion_architecture_fingerprint,
)
from .query_alignment import (
    validate_phase11_run_query_alignment,
)
from .schemas import (
    HazardQueriedMemoryBaseSource,
    HazardQueriedMemoryExecutionPath,
    HazardQueriedMemoryFusionPolicy,
    HazardQueriedMemoryRun,
)


# =============================================================================
# Identity and frozen diagnostic policies
# =============================================================================


HAZARD_QUERIED_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"

HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY: Final[str] = (
    "consume_completed_phase11_hazard_queried_memory_run_without_reexecution"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPLETED_RUN_POLICY: Final[str] = (
    "consume_exact_completed_three_stage_run_chain_without_reexecution"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_TENSOR_POLICY: Final[str] = (
    "detached_tensor_free_serializable_records"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ALIGNMENT_POLICY: Final[str] = (
    "validate_authoritative_completed_phase10_alignment_without_regather"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPONENT_POLICY: Final[str] = (
    "inspect_retained_components_only_without_reconstructing_missing_components"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_QUERIED_ONLY_POLICY: Final[str] = (
    "report_exact_python_tensor_identity_and_exact_zero_comparable_delta"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_RESIDUAL_POLICY: Final[str] = (
    "verify_detached_final_equals_base_plus_queried"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_CONCATENATION_POLICY: Final[str] = (
    "verify_retained_component_uses_base_then_queried_order"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PROJECTION_POLICY: Final[str] = (
    "inspect_retained_projected_output_without_reexecuting_projection"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_DELTA_POLICY: Final[str] = (
    "final_minus_queried_only_when_output_and_queried_widths_match"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ZERO_HISTORY_POLICY: Final[str] = (
    "report_exact_completed_tensor_magnitudes_on_phase10_zero_history_rows"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PARAMETER_POLICY: Final[str] = (
    "inspect_current_module_counts_without_implicit_parameter_hashing"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SOURCE_CHAIN_POLICY: Final[str] = (
    "require_exact_completed_run_identity_across_all_three_stages"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SNAPSHOT_POLICY: Final[str] = (
    "report_explicit_snapshot_availability_without_hashing_parameters"
)

HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "internal_hazard_conditioned_representation_behavior_not_causal_effect"
)


# =============================================================================
# Generic helpers
# =============================================================================


def _fingerprint(
    payload: dict[str, Any],
) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return sha256(
        canonical.encode(
            "utf-8"
        )
    ).hexdigest()


def _require_nonempty_string(
    name: str,
    value: str,
) -> None:
    if not isinstance(value, str):
        raise TypeError(
            f"{name} must be a string."
        )
    if not value.strip():
        raise ValueError(
            f"{name} must be nonempty."
        )


def _require_boolean(
    name: str,
    value: bool,
) -> None:
    if not isinstance(value, bool):
        raise TypeError(
            f"{name} must be Boolean."
        )


def _require_optional_boolean(
    name: str,
    value: bool | None,
) -> None:
    if value is not None:
        _require_boolean(
            name,
            value,
        )


def _require_nonnegative_int(
    name: str,
    value: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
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
    _require_nonnegative_int(
        name,
        value,
    )
    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
        )


def _require_optional_positive_int(
    name: str,
    value: int | None,
) -> None:
    if value is not None:
        _require_positive_int(
            name,
            value,
        )


def _require_finite_float(
    name: str,
    value: int | float,
    *,
    nonnegative: bool = False,
) -> None:
    if isinstance(value, bool) or not isinstance(
        value,
        (
            int,
            float,
        ),
    ):
        raise TypeError(
            f"{name} must be numeric."
        )

    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(
            f"{name} must be finite."
        )
    if nonnegative and converted < 0.0:
        raise ValueError(
            f"{name} must be nonnegative."
        )


def _require_optional_finite_float(
    name: str,
    value: float | None,
    *,
    nonnegative: bool = False,
) -> None:
    if value is not None:
        _require_finite_float(
            name,
            value,
            nonnegative=nonnegative,
        )


def _assert_tensor_free(
    value: Any,
) -> None:
    if isinstance(value, torch.Tensor):
        raise TypeError(
            "Phase 11 diagnostics must not retain tensors."
        )

    if isinstance(value, dict):
        for nested in value.values():
            _assert_tensor_free(
                nested
            )
    elif isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        for nested in value:
            _assert_tensor_free(
                nested
            )


def _nonfinite_count(
    tensor: torch.Tensor,
) -> int:
    return int(
        (
            ~torch.isfinite(
                tensor
            )
        )
        .sum()
        .item()
    )


def _mean_and_maximum_norm(
    tensor: torch.Tensor,
) -> tuple[
    float,
    float,
]:
    if tensor.ndim != 2:
        raise ValueError(
            "Diagnostic norm summaries require a rank-2 tensor."
        )

    detached = tensor.detach()
    norms = torch.linalg.vector_norm(
        detached,
        dim=-1,
    )

    if norms.numel() == 0:
        return (
            0.0,
            0.0,
        )

    return (
        float(
            norms.mean().item()
        ),
        float(
            norms.max().item()
        ),
    )


def _maximum_absolute_value(
    tensor: torch.Tensor,
) -> float:
    if tensor.numel() == 0:
        return 0.0

    return float(
        tensor
        .detach()
        .abs()
        .max()
        .item()
    )


def _optional_tensor_statistics(
    tensor: torch.Tensor | None,
) -> tuple[
    int | None,
    float | None,
    float | None,
]:
    if tensor is None:
        return (
            None,
            None,
            None,
        )

    detached = tensor.detach()
    mean_norm, maximum_norm = (
        _mean_and_maximum_norm(
            detached
        )
    )
    return (
        _nonfinite_count(
            detached
        ),
        mean_norm,
        maximum_norm,
    )


def _zero_history_mask(
    run: HazardQueriedMemoryRun,
) -> torch.Tensor:
    indices = (
        run.source_cross_attention_run
        .execution_metadata
        .zero_history_node_indices
    )

    mask = torch.zeros(
        run.node_count,
        dtype=torch.bool,
        device=run.device,
    )
    if indices.numel() > 0:
        mask[
            indices.to(
                device=run.device
            )
        ] = True

    return mask


def _parameter_counts(
    module: torch.nn.Module,
) -> tuple[
    int,
    int,
]:
    return (
        sum(
            int(parameter.numel())
            for parameter in module.parameters()
        ),
        sum(
            int(parameter.numel())
            for parameter in module.parameters()
            if parameter.requires_grad
        ),
    )


def _require_optional_metric_triplet(
    *,
    available: bool,
    nonfinite_count: int | None,
    mean_norm: float | None,
    maximum_norm: float | None,
    name: str,
) -> None:
    _require_boolean(
        f"{name}_available",
        available,
    )

    values = (
        nonfinite_count,
        mean_norm,
        maximum_norm,
    )

    if available:
        if any(
            value is None
            for value in values
        ):
            raise ValueError(
                f"Available {name} requires complete diagnostic metrics."
            )
        assert nonfinite_count is not None
        assert mean_norm is not None
        assert maximum_norm is not None
        _require_nonnegative_int(
            f"nonfinite_{name}_count",
            nonfinite_count,
        )
        _require_finite_float(
            f"mean_{name}_norm",
            mean_norm,
            nonnegative=True,
        )
        _require_finite_float(
            f"maximum_{name}_norm",
            maximum_norm,
            nonnegative=True,
        )
    elif any(
        value is not None
        for value in values
    ):
        raise ValueError(
            f"Unavailable {name} must not expose diagnostic metrics."
        )


# =============================================================================
# Phase 11 memory-fusion diagnostic record
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryFusionDiagnostics:
    """Tensor-free summary of one completed Phase 11 memory-fusion run."""

    execution_path: HazardQueriedMemoryExecutionPath | str
    fusion_policy: HazardQueriedMemoryFusionPolicy | str
    base_memory_source: HazardQueriedMemoryBaseSource | str

    training: bool

    query_alignment_scope: str
    sequence_encoder_kind: str
    cross_attention_execution_path: str
    query_fusion_execution_path: str

    node_count: int
    graph_count: int
    zero_history_node_count: int

    query_dim: int
    sequence_dim: int
    retrieval_dim: int
    queried_dim: int
    base_dim: int | None
    concatenated_dim: int | None
    output_dim: int

    query_alignment_executed: bool
    cross_attention_invoked: bool
    attention_core_executed: bool
    query_fusion_invoked: bool

    memory_fusion_executed: bool
    base_memory_consumed: bool
    concatenation_executed: bool
    projection_executed: bool
    residual_addition_executed: bool
    gate_executed: bool

    generic_pooling_present: bool
    preserve_components_for_diagnostics: bool

    parameter_count: int
    trainable_parameter_count: int
    parameter_snapshot_available: bool

    retained_component_count: int
    retained_component_names: tuple[str, ...]

    base_memory_component_available: bool
    queried_memory_component_available: bool
    concatenated_memory_component_available: bool
    projected_memory_component_available: bool

    queried_only_identity_reused: bool
    base_memory_identity_preserved: bool
    source_query_fusion_run_identity_preserved: bool
    source_cross_attention_run_identity_preserved: bool
    aligned_query_identity_preserved: bool

    residual_equation_exact: bool | None
    concatenation_order_exact: bool | None
    projected_memory_identity_reused: bool | None

    comparable_delta_available: bool

    nonfinite_queried_memory_count: int
    nonfinite_base_memory_count: int | None
    nonfinite_final_memory_count: int
    nonfinite_comparable_delta_count: int | None
    nonfinite_concatenated_memory_component_count: int | None
    nonfinite_projected_memory_component_count: int | None

    mean_queried_memory_norm: float
    maximum_queried_memory_norm: float
    mean_base_memory_norm: float | None
    maximum_base_memory_norm: float | None
    mean_final_memory_norm: float
    maximum_final_memory_norm: float
    mean_comparable_delta_norm: float | None
    maximum_comparable_delta_norm: float | None
    mean_concatenated_memory_component_norm: float | None
    maximum_concatenated_memory_component_norm: float | None
    mean_projected_memory_component_norm: float | None
    maximum_projected_memory_component_norm: float | None

    maximum_zero_history_queried_memory_magnitude: float
    maximum_zero_history_base_memory_magnitude: float | None
    maximum_zero_history_final_memory_magnitude: float
    maximum_zero_history_comparable_delta_magnitude: float | None

    query_alignment_fingerprint: str
    retrieval_architecture_fingerprint: str
    retrieval_run_lineage_fingerprint: str
    query_fusion_architecture_fingerprint: str
    query_fusion_run_lineage_fingerprint: str
    architecture_fingerprint: str
    computation_lineage_fingerprint: str
    run_lineage_fingerprint: str

    schema_version: str = (
        HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION
    )
    implementation_version: str = (
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION
    )
    fusion_implementation_version: str = (
        HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION
    )

    def __post_init__(self) -> None:
        execution_path = HazardQueriedMemoryExecutionPath(
            self.execution_path
        )
        fusion_policy = HazardQueriedMemoryFusionPolicy(
            self.fusion_policy
        )
        base_source = HazardQueriedMemoryBaseSource(
            self.base_memory_source
        )

        object.__setattr__(
            self,
            "execution_path",
            execution_path,
        )
        object.__setattr__(
            self,
            "fusion_policy",
            fusion_policy,
        )
        object.__setattr__(
            self,
            "base_memory_source",
            base_source,
        )

        for name in (
            "training",
            "query_alignment_executed",
            "cross_attention_invoked",
            "attention_core_executed",
            "query_fusion_invoked",
            "memory_fusion_executed",
            "base_memory_consumed",
            "concatenation_executed",
            "projection_executed",
            "residual_addition_executed",
            "gate_executed",
            "generic_pooling_present",
            "preserve_components_for_diagnostics",
            "parameter_snapshot_available",
            "base_memory_component_available",
            "queried_memory_component_available",
            "concatenated_memory_component_available",
            "projected_memory_component_available",
            "queried_only_identity_reused",
            "base_memory_identity_preserved",
            "source_query_fusion_run_identity_preserved",
            "source_cross_attention_run_identity_preserved",
            "aligned_query_identity_preserved",
            "comparable_delta_available",
        ):
            _require_boolean(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "residual_equation_exact",
            "concatenation_order_exact",
            "projected_memory_identity_reused",
        ):
            _require_optional_boolean(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "query_alignment_scope",
            "sequence_encoder_kind",
            "cross_attention_execution_path",
            "query_fusion_execution_path",
            "query_alignment_fingerprint",
            "retrieval_architecture_fingerprint",
            "retrieval_run_lineage_fingerprint",
            "query_fusion_architecture_fingerprint",
            "query_fusion_run_lineage_fingerprint",
            "architecture_fingerprint",
            "computation_lineage_fingerprint",
            "run_lineage_fingerprint",
            "schema_version",
            "implementation_version",
            "fusion_implementation_version",
        ):
            _require_nonempty_string(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "node_count",
            "graph_count",
            "query_dim",
            "sequence_dim",
            "retrieval_dim",
            "queried_dim",
            "output_dim",
        ):
            _require_positive_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        _require_optional_positive_int(
            "base_dim",
            self.base_dim,
        )
        _require_optional_positive_int(
            "concatenated_dim",
            self.concatenated_dim,
        )

        for name in (
            "zero_history_node_count",
            "parameter_count",
            "trainable_parameter_count",
            "retained_component_count",
            "nonfinite_queried_memory_count",
            "nonfinite_final_memory_count",
        ):
            _require_nonnegative_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        if (
            self.zero_history_node_count
            > self.node_count
        ):
            raise ValueError(
                "zero_history_node_count cannot exceed node_count."
            )

        if not isinstance(
            self.retained_component_names,
            tuple,
        ):
            raise TypeError(
                "retained_component_names must be a tuple."
            )
        if (
            len(
                self.retained_component_names
            )
            != self.retained_component_count
        ):
            raise ValueError(
                "retained_component_count must match "
                "retained_component_names."
            )
        if (
            len(
                set(
                    self.retained_component_names
                )
            )
            != len(
                self.retained_component_names
            )
        ):
            raise ValueError(
                "retained_component_names must be duplicate-free."
            )
        for name in self.retained_component_names:
            _require_nonempty_string(
                "retained_component_name",
                name,
            )

        if not self.source_query_fusion_run_identity_preserved:
            raise ValueError(
                "Phase 11 diagnostics require exact Phase 10 query-fusion "
                "run identity."
            )
        if not self.source_cross_attention_run_identity_preserved:
            raise ValueError(
                "Phase 11 diagnostics require exact cross-attention run "
                "identity."
            )
        if not self.aligned_query_identity_preserved:
            raise ValueError(
                "Phase 11 diagnostics require exact aligned-query tensor "
                "identity."
            )
        if not self.base_memory_identity_preserved:
            raise ValueError(
                "Phase 11 diagnostics require exact optional base-memory "
                "identity."
            )

        if (
            fusion_policy.value
            != execution_path.value
        ):
            raise ValueError(
                "fusion_policy and execution_path must identify the same "
                "Phase 11 route."
            )

        expected_base_present = (
            base_source
            == HazardQueriedMemoryBaseSource.GENERIC_POOLED_MEMORY
        )
        if (
            self.generic_pooling_present
            != expected_base_present
        ):
            raise ValueError(
                "generic_pooling_present must match base_memory_source."
            )

        if expected_base_present:
            if self.base_dim is None:
                raise ValueError(
                    "base_dim is required when generic pooled memory is "
                    "present."
                )
        elif self.base_dim is not None:
            raise ValueError(
                "base_dim must be None when generic pooled memory is absent."
            )

        for name in (
            "mean_queried_memory_norm",
            "maximum_queried_memory_norm",
            "mean_final_memory_norm",
            "maximum_final_memory_norm",
            "maximum_zero_history_queried_memory_magnitude",
            "maximum_zero_history_final_memory_magnitude",
        ):
            _require_finite_float(
                name,
                getattr(
                    self,
                    name,
                ),
                nonnegative=True,
            )

        for name in (
            "mean_base_memory_norm",
            "maximum_base_memory_norm",
            "mean_comparable_delta_norm",
            "maximum_comparable_delta_norm",
            "mean_concatenated_memory_component_norm",
            "maximum_concatenated_memory_component_norm",
            "mean_projected_memory_component_norm",
            "maximum_projected_memory_component_norm",
            "maximum_zero_history_base_memory_magnitude",
            "maximum_zero_history_comparable_delta_magnitude",
        ):
            _require_optional_finite_float(
                name,
                getattr(
                    self,
                    name,
                ),
                nonnegative=True,
            )

        for name in (
            "nonfinite_base_memory_count",
            "nonfinite_comparable_delta_count",
            "nonfinite_concatenated_memory_component_count",
            "nonfinite_projected_memory_component_count",
        ):
            value = getattr(
                self,
                name,
            )
            if value is not None:
                _require_nonnegative_int(
                    name,
                    value,
                )

        _require_optional_metric_triplet(
            available=self.generic_pooling_present,
            nonfinite_count=self.nonfinite_base_memory_count,
            mean_norm=self.mean_base_memory_norm,
            maximum_norm=self.maximum_base_memory_norm,
            name="base_memory",
        )
        _require_optional_metric_triplet(
            available=self.comparable_delta_available,
            nonfinite_count=self.nonfinite_comparable_delta_count,
            mean_norm=self.mean_comparable_delta_norm,
            maximum_norm=self.maximum_comparable_delta_norm,
            name="comparable_delta",
        )
        _require_optional_metric_triplet(
            available=self.concatenated_memory_component_available,
            nonfinite_count=(
                self.nonfinite_concatenated_memory_component_count
            ),
            mean_norm=(
                self.mean_concatenated_memory_component_norm
            ),
            maximum_norm=(
                self.maximum_concatenated_memory_component_norm
            ),
            name="concatenated_memory_component",
        )
        _require_optional_metric_triplet(
            available=self.projected_memory_component_available,
            nonfinite_count=(
                self.nonfinite_projected_memory_component_count
            ),
            mean_norm=(
                self.mean_projected_memory_component_norm
            ),
            maximum_norm=(
                self.maximum_projected_memory_component_norm
            ),
            name="projected_memory_component",
        )

        if (
            self.generic_pooling_present
            != (
                self.maximum_zero_history_base_memory_magnitude
                is not None
            )
        ):
            raise ValueError(
                "Base-memory availability must match its zero-history metric."
            )

        if (
            self.comparable_delta_available
            != (
                self.maximum_zero_history_comparable_delta_magnitude
                is not None
            )
        ):
            raise ValueError(
                "Comparable-delta availability must match its zero-history "
                "metric."
            )

        component_availability = {
            "base_memory": self.base_memory_component_available,
            "queried_memory": self.queried_memory_component_available,
            "concatenated_memory": (
                self.concatenated_memory_component_available
            ),
            "projected_memory": (
                self.projected_memory_component_available
            ),
        }
        for name, available in component_availability.items():
            if (
                available
                != (
                    name
                    in self.retained_component_names
                )
            ):
                raise ValueError(
                    f"Component availability for {name!r} must match "
                    "retained_component_names."
                )

        if fusion_policy == HazardQueriedMemoryFusionPolicy.QUERIED_ONLY:
            if self.memory_fusion_executed:
                raise ValueError(
                    "queried_only cannot report Phase 11 arithmetic."
                )
            if self.base_memory_consumed:
                raise ValueError(
                    "queried_only cannot report base-memory consumption."
                )
            if any(
                (
                    self.concatenation_executed,
                    self.projection_executed,
                    self.residual_addition_executed,
                    self.gate_executed,
                )
            ):
                raise ValueError(
                    "queried_only cannot report Phase 11 numerical stages."
                )
            if not self.queried_only_identity_reused:
                raise ValueError(
                    "queried_only diagnostics require exact queried-memory "
                    "tensor identity."
                )
            if not self.comparable_delta_available:
                raise ValueError(
                    "queried_only must expose its exact comparable delta."
                )
            if (
                self.maximum_comparable_delta_norm
                != 0.0
            ):
                raise ValueError(
                    "queried_only requires an exact-zero comparable delta."
                )
            if self.residual_equation_exact is not None:
                raise ValueError(
                    "queried_only must not report a residual equation."
                )
            if self.concatenation_order_exact is not None:
                raise ValueError(
                    "queried_only must not report concatenation validation."
                )
            if self.projected_memory_identity_reused is not None:
                raise ValueError(
                    "queried_only must not report projected identity."
                )

        elif fusion_policy == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD:
            if not self.memory_fusion_executed:
                raise ValueError(
                    "residual_add must report Phase 11 arithmetic."
                )
            if not self.base_memory_consumed:
                raise ValueError(
                    "residual_add must report base-memory consumption."
                )
            if not self.residual_addition_executed:
                raise ValueError(
                    "residual_add must report residual addition."
                )
            if any(
                (
                    self.concatenation_executed,
                    self.projection_executed,
                    self.gate_executed,
                )
            ):
                raise ValueError(
                    "residual_add cannot report concatenation, projection, "
                    "or gating."
                )
            if self.residual_equation_exact is not True:
                raise ValueError(
                    "residual_add diagnostics require the exact residual "
                    "equation."
                )
            if not self.comparable_delta_available:
                raise ValueError(
                    "residual_add must expose a comparable delta."
                )
            if self.concatenation_order_exact is not None:
                raise ValueError(
                    "residual_add must not report concatenation validation."
                )
            if self.projected_memory_identity_reused is not None:
                raise ValueError(
                    "residual_add must not report projected identity."
                )

        elif (
            fusion_policy
            == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        ):
            if not self.memory_fusion_executed:
                raise ValueError(
                    "concatenate_project must report Phase 11 arithmetic."
                )
            if not self.base_memory_consumed:
                raise ValueError(
                    "concatenate_project must report base-memory "
                    "consumption."
                )
            if not self.concatenation_executed:
                raise ValueError(
                    "concatenate_project must report concatenation."
                )
            if not self.projection_executed:
                raise ValueError(
                    "concatenate_project must report projection."
                )
            if (
                self.residual_addition_executed
                or self.gate_executed
            ):
                raise ValueError(
                    "concatenate_project cannot report residual addition "
                    "or gating."
                )
            if self.residual_equation_exact is not None:
                raise ValueError(
                    "concatenate_project must not report a residual "
                    "equation."
                )
            if self.concatenated_memory_component_available:
                if self.concatenation_order_exact is not True:
                    raise ValueError(
                        "A retained concatenated component must match the "
                        "base-then-queried order."
                    )
            elif self.concatenation_order_exact is not None:
                raise ValueError(
                    "A missing concatenated component cannot report order "
                    "validation."
                )
            if self.projected_memory_component_available:
                if self.projected_memory_identity_reused is not True:
                    raise ValueError(
                        "A retained projected component must be the exact "
                        "final-memory tensor."
                    )
            elif self.projected_memory_identity_reused is not None:
                raise ValueError(
                    "A missing projected component cannot report projected "
                    "identity."
                )

        else:
            raise NotImplementedError(
                "learned_sigmoid_blend diagnostics are unavailable until "
                "the execution contract is implemented."
            )

        _assert_tensor_free(
            self.semantic_dict()
        )

    @property
    def includes_base_memory(self) -> bool:
        return self.generic_pooling_present

    @property
    def includes_comparable_delta(self) -> bool:
        return self.comparable_delta_available

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "execution_path": self.execution_path.value,
            "fusion_policy": self.fusion_policy.value,
            "base_memory_source": self.base_memory_source.value,
            "training": self.training,
            "query_alignment_scope": self.query_alignment_scope,
            "sequence_encoder_kind": self.sequence_encoder_kind,
            "cross_attention_execution_path": (
                self.cross_attention_execution_path
            ),
            "query_fusion_execution_path": (
                self.query_fusion_execution_path
            ),
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "zero_history_node_count": self.zero_history_node_count,
            "query_dim": self.query_dim,
            "sequence_dim": self.sequence_dim,
            "retrieval_dim": self.retrieval_dim,
            "queried_dim": self.queried_dim,
            "base_dim": self.base_dim,
            "concatenated_dim": self.concatenated_dim,
            "output_dim": self.output_dim,
            "query_alignment_executed": (
                self.query_alignment_executed
            ),
            "cross_attention_invoked": (
                self.cross_attention_invoked
            ),
            "attention_core_executed": (
                self.attention_core_executed
            ),
            "query_fusion_invoked": (
                self.query_fusion_invoked
            ),
            "memory_fusion_executed": (
                self.memory_fusion_executed
            ),
            "base_memory_consumed": (
                self.base_memory_consumed
            ),
            "concatenation_executed": (
                self.concatenation_executed
            ),
            "projection_executed": (
                self.projection_executed
            ),
            "residual_addition_executed": (
                self.residual_addition_executed
            ),
            "gate_executed": self.gate_executed,
            "generic_pooling_present": (
                self.generic_pooling_present
            ),
            "preserve_components_for_diagnostics": (
                self.preserve_components_for_diagnostics
            ),
            "parameter_count": self.parameter_count,
            "trainable_parameter_count": (
                self.trainable_parameter_count
            ),
            "parameter_snapshot_available": (
                self.parameter_snapshot_available
            ),
            "retained_component_count": (
                self.retained_component_count
            ),
            "retained_component_names": list(
                self.retained_component_names
            ),
            "base_memory_component_available": (
                self.base_memory_component_available
            ),
            "queried_memory_component_available": (
                self.queried_memory_component_available
            ),
            "concatenated_memory_component_available": (
                self.concatenated_memory_component_available
            ),
            "projected_memory_component_available": (
                self.projected_memory_component_available
            ),
            "queried_only_identity_reused": (
                self.queried_only_identity_reused
            ),
            "base_memory_identity_preserved": (
                self.base_memory_identity_preserved
            ),
            "source_query_fusion_run_identity_preserved": (
                self.source_query_fusion_run_identity_preserved
            ),
            "source_cross_attention_run_identity_preserved": (
                self.source_cross_attention_run_identity_preserved
            ),
            "aligned_query_identity_preserved": (
                self.aligned_query_identity_preserved
            ),
            "residual_equation_exact": (
                self.residual_equation_exact
            ),
            "concatenation_order_exact": (
                self.concatenation_order_exact
            ),
            "projected_memory_identity_reused": (
                self.projected_memory_identity_reused
            ),
            "comparable_delta_available": (
                self.comparable_delta_available
            ),
            "nonfinite_queried_memory_count": (
                self.nonfinite_queried_memory_count
            ),
            "nonfinite_base_memory_count": (
                self.nonfinite_base_memory_count
            ),
            "nonfinite_final_memory_count": (
                self.nonfinite_final_memory_count
            ),
            "nonfinite_comparable_delta_count": (
                self.nonfinite_comparable_delta_count
            ),
            "nonfinite_concatenated_memory_component_count": (
                self
                .nonfinite_concatenated_memory_component_count
            ),
            "nonfinite_projected_memory_component_count": (
                self.nonfinite_projected_memory_component_count
            ),
            "mean_queried_memory_norm": float(
                self.mean_queried_memory_norm
            ),
            "maximum_queried_memory_norm": float(
                self.maximum_queried_memory_norm
            ),
            "mean_base_memory_norm": (
                self.mean_base_memory_norm
            ),
            "maximum_base_memory_norm": (
                self.maximum_base_memory_norm
            ),
            "mean_final_memory_norm": float(
                self.mean_final_memory_norm
            ),
            "maximum_final_memory_norm": float(
                self.maximum_final_memory_norm
            ),
            "mean_comparable_delta_norm": (
                self.mean_comparable_delta_norm
            ),
            "maximum_comparable_delta_norm": (
                self.maximum_comparable_delta_norm
            ),
            "mean_concatenated_memory_component_norm": (
                self.mean_concatenated_memory_component_norm
            ),
            "maximum_concatenated_memory_component_norm": (
                self.maximum_concatenated_memory_component_norm
            ),
            "mean_projected_memory_component_norm": (
                self.mean_projected_memory_component_norm
            ),
            "maximum_projected_memory_component_norm": (
                self.maximum_projected_memory_component_norm
            ),
            "maximum_zero_history_queried_memory_magnitude": float(
                self.maximum_zero_history_queried_memory_magnitude
            ),
            "maximum_zero_history_base_memory_magnitude": (
                self.maximum_zero_history_base_memory_magnitude
            ),
            "maximum_zero_history_final_memory_magnitude": float(
                self.maximum_zero_history_final_memory_magnitude
            ),
            "maximum_zero_history_comparable_delta_magnitude": (
                self.maximum_zero_history_comparable_delta_magnitude
            ),
            "query_alignment_fingerprint": (
                self.query_alignment_fingerprint
            ),
            "retrieval_architecture_fingerprint": (
                self.retrieval_architecture_fingerprint
            ),
            "retrieval_run_lineage_fingerprint": (
                self.retrieval_run_lineage_fingerprint
            ),
            "query_fusion_architecture_fingerprint": (
                self.query_fusion_architecture_fingerprint
            ),
            "query_fusion_run_lineage_fingerprint": (
                self.query_fusion_run_lineage_fingerprint
            ),
            "architecture_fingerprint": (
                self.architecture_fingerprint
            ),
            "computation_lineage_fingerprint": (
                self.computation_lineage_fingerprint
            ),
            "run_lineage_fingerprint": (
                self.run_lineage_fingerprint
            ),
            "schema_version": self.schema_version,
            "implementation_version": (
                self.implementation_version
            ),
            "fusion_implementation_version": (
                self.fusion_implementation_version
            ),
            "scientific_interpretation": (
                HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(self) -> str:
        return _fingerprint(
            self.semantic_dict()
        )

    def replace(
        self,
        **changes: Any,
    ) -> Self:
        return dataclass_replace(
            self,
            **changes,
        )


# =============================================================================
# Complete three-stage diagnostic bundle
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryDiagnostics:
    """Tensor-free diagnostics for one complete Phase 10-to-11 run chain."""

    retrieval: HazardCrossAttentionDiagnostics
    query_fusion: HazardMemoryFusionDiagnostics
    memory_fusion: HazardQueriedMemoryFusionDiagnostics

    stage_order: tuple[str, ...]

    orchestrator_architecture_fingerprint: str
    orchestrator_parameter_count: int
    orchestrator_trainable_parameter_count: int

    parameter_snapshot_count: int
    any_parameter_snapshot_available: bool
    all_parameter_snapshots_available: bool

    exact_source_chain_preserved: bool
    final_run_lineage_fingerprint: str

    schema_version: str = (
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION
    )
    implementation_version: str = (
        HAZARD_QUERIED_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION
    )
    orchestrator_implementation_version: str = (
        HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION
    )

    def __post_init__(self) -> None:
        if not isinstance(
            self.retrieval,
            HazardCrossAttentionDiagnostics,
        ):
            raise TypeError(
                "retrieval must be HazardCrossAttentionDiagnostics."
            )
        if not isinstance(
            self.query_fusion,
            HazardMemoryFusionDiagnostics,
        ):
            raise TypeError(
                "query_fusion must be HazardMemoryFusionDiagnostics."
            )
        if not isinstance(
            self.memory_fusion,
            HazardQueriedMemoryFusionDiagnostics,
        ):
            raise TypeError(
                "memory_fusion must be "
                "HazardQueriedMemoryFusionDiagnostics."
            )

        if not isinstance(
            self.stage_order,
            tuple,
        ):
            raise TypeError(
                "stage_order must be a tuple."
            )
        if (
            self.stage_order
            != HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER
        ):
            raise ValueError(
                "stage_order must equal the frozen three-stage order."
            )

        for name in (
            "orchestrator_architecture_fingerprint",
            "final_run_lineage_fingerprint",
            "schema_version",
            "implementation_version",
            "orchestrator_implementation_version",
        ):
            _require_nonempty_string(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "orchestrator_parameter_count",
            "orchestrator_trainable_parameter_count",
            "parameter_snapshot_count",
        ):
            _require_nonnegative_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "any_parameter_snapshot_available",
            "all_parameter_snapshots_available",
            "exact_source_chain_preserved",
        ):
            _require_boolean(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        if not self.exact_source_chain_preserved:
            raise ValueError(
                "Complete Phase 11 diagnostics require the exact completed "
                "source chain."
            )

        snapshot_flags = (
            self.retrieval.parameter_snapshot_available,
            self.query_fusion.parameter_snapshot_available,
            self.memory_fusion.parameter_snapshot_available,
        )
        expected_snapshot_count = sum(
            snapshot_flags
        )
        if (
            self.parameter_snapshot_count
            != expected_snapshot_count
        ):
            raise ValueError(
                "parameter_snapshot_count must equal the number of stage "
                "snapshots."
            )
        if (
            self.any_parameter_snapshot_available
            != (
                expected_snapshot_count > 0
            )
        ):
            raise ValueError(
                "any_parameter_snapshot_available is inconsistent."
            )
        if (
            self.all_parameter_snapshots_available
            != (
                expected_snapshot_count == 3
            )
        ):
            raise ValueError(
                "all_parameter_snapshots_available is inconsistent."
            )

        if (
            self.query_fusion.node_count
            != self.retrieval.node_count
            or self.memory_fusion.node_count
            != self.retrieval.node_count
        ):
            raise ValueError(
                "All three diagnostic stages must share node_count."
            )
        if (
            self.memory_fusion.graph_count
            != self.retrieval.graph_count
        ):
            raise ValueError(
                "Retrieval and Phase 11 diagnostics must share graph_count."
            )
        if (
            self.query_fusion.query_dim
            != self.retrieval.query_dim
            or self.memory_fusion.query_dim
            != self.retrieval.query_dim
        ):
            raise ValueError(
                "All three diagnostic stages must share query_dim."
            )
        if (
            self.query_fusion.retrieval_dim
            != self.retrieval.output_dim
        ):
            raise ValueError(
                "Phase 10 fusion retrieval_dim must match retrieval "
                "output_dim."
            )
        if (
            self.memory_fusion.retrieval_dim
            != self.query_fusion.retrieval_dim
        ):
            raise ValueError(
                "Phase 11 retrieval_dim must match the Phase 10 retrieval "
                "interface."
            )
        if (
            self.memory_fusion.queried_dim
            != self.query_fusion.output_dim
        ):
            raise ValueError(
                "Phase 11 queried_dim must match Phase 10 fusion output_dim."
            )
        if (
            self.query_fusion.zero_history_node_count
            != self.retrieval.zero_history_node_count
            or self.memory_fusion.zero_history_node_count
            != self.retrieval.zero_history_node_count
        ):
            raise ValueError(
                "All three stages must share zero-history counts."
            )

        if (
            self.query_fusion.retrieval_architecture_fingerprint
            != self.retrieval.architecture_fingerprint
        ):
            raise ValueError(
                "Phase 10 fusion diagnostics must reference the retrieval "
                "architecture."
            )
        if (
            self.query_fusion.retrieval_run_lineage_fingerprint
            != self.retrieval.run_lineage_fingerprint
        ):
            raise ValueError(
                "Phase 10 fusion diagnostics must reference the exact "
                "retrieval run."
            )
        if (
            self.memory_fusion.retrieval_architecture_fingerprint
            != self.retrieval.architecture_fingerprint
        ):
            raise ValueError(
                "Phase 11 diagnostics must reference the retrieval "
                "architecture."
            )
        if (
            self.memory_fusion.retrieval_run_lineage_fingerprint
            != self.retrieval.run_lineage_fingerprint
        ):
            raise ValueError(
                "Phase 11 diagnostics must reference the exact retrieval "
                "run."
            )
        if (
            self.memory_fusion.query_fusion_architecture_fingerprint
            != self.query_fusion.architecture_fingerprint
        ):
            raise ValueError(
                "Phase 11 diagnostics must reference the Phase 10 fusion "
                "architecture."
            )
        if (
            self.memory_fusion.query_fusion_run_lineage_fingerprint
            != self.query_fusion.run_lineage_fingerprint
        ):
            raise ValueError(
                "Phase 11 diagnostics must reference the exact Phase 10 "
                "fusion run."
            )
        if (
            self.final_run_lineage_fingerprint
            != self.memory_fusion.run_lineage_fingerprint
        ):
            raise ValueError(
                "final_run_lineage_fingerprint must identify the Phase 11 "
                "completed run."
            )

        _assert_tensor_free(
            self.semantic_dict()
        )

    @property
    def includes_any_snapshot(self) -> bool:
        return self.any_parameter_snapshot_available

    @property
    def includes_all_snapshots(self) -> bool:
        return self.all_parameter_snapshots_available

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "retrieval": self.retrieval.semantic_dict(),
            "query_fusion": self.query_fusion.semantic_dict(),
            "memory_fusion": self.memory_fusion.semantic_dict(),
            "stage_order": list(
                self.stage_order
            ),
            "orchestrator_architecture_fingerprint": (
                self.orchestrator_architecture_fingerprint
            ),
            "orchestrator_parameter_count": (
                self.orchestrator_parameter_count
            ),
            "orchestrator_trainable_parameter_count": (
                self.orchestrator_trainable_parameter_count
            ),
            "parameter_snapshot_count": (
                self.parameter_snapshot_count
            ),
            "any_parameter_snapshot_available": (
                self.any_parameter_snapshot_available
            ),
            "all_parameter_snapshots_available": (
                self.all_parameter_snapshots_available
            ),
            "exact_source_chain_preserved": (
                self.exact_source_chain_preserved
            ),
            "final_run_lineage_fingerprint": (
                self.final_run_lineage_fingerprint
            ),
            "schema_version": self.schema_version,
            "implementation_version": (
                self.implementation_version
            ),
            "orchestrator_implementation_version": (
                self.orchestrator_implementation_version
            ),
            "scientific_interpretation": (
                HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(self) -> str:
        return _fingerprint(
            self.semantic_dict()
        )

    def replace(
        self,
        **changes: Any,
    ) -> Self:
        return dataclass_replace(
            self,
            **changes,
        )


# =============================================================================
# Module/run compatibility
# =============================================================================


def validate_hazard_queried_memory_fusion_diagnostics_compatibility(
    module: HazardQueriedMemoryFusion,
    run: HazardQueriedMemoryRun,
) -> None:
    """Validate the current Phase 11 fusion architecture against a run."""

    if not isinstance(
        module,
        HazardQueriedMemoryFusion,
    ):
        raise TypeError(
            "module must be a HazardQueriedMemoryFusion."
        )
    if not isinstance(
        run,
        HazardQueriedMemoryRun,
    ):
        raise TypeError(
            "run must be a HazardQueriedMemoryRun."
        )

    module.validate_configuration()

    expected_architecture = (
        hazard_queried_memory_fusion_architecture_fingerprint(
            module.config,
            queried_dim=module.queried_dim,
            base_dim=module.base_dim,
        )
    )

    if run.architecture_fingerprint != expected_architecture:
        raise ValueError(
            "The Phase 11 run architecture is incompatible with the "
            "supplied HazardQueriedMemoryFusion module."
        )
    if run.fusion_policy != module.policy:
        raise ValueError(
            "Phase 11 run fusion policy does not match the module."
        )
    if run.queried_dim != module.queried_dim:
        raise ValueError(
            "Phase 11 run queried_dim does not match the module."
        )
    if run.base_dim != module.base_dim:
        raise ValueError(
            "Phase 11 run base_dim does not match the module."
        )
    if run.output_dim != module.output_dim:
        raise ValueError(
            "Phase 11 run output_dim does not match the module."
        )
    if (
        run.execution_metadata.training
        != module.training
    ):
        raise ValueError(
            "Phase 11 run training state does not match the module."
        )
    if (
        run.execution_metadata
        .preserve_components_for_diagnostics
        != module.preserves_components
    ):
        raise ValueError(
            "Phase 11 run component-retention policy does not match the "
            "module."
        )

    for name, parameter in module.named_parameters():
        if parameter.device != run.device:
            raise ValueError(
                f"Phase 11 parameter {name!r} device does not match the "
                "completed run."
            )
        if parameter.dtype != run.dtype:
            raise ValueError(
                f"Phase 11 parameter {name!r} dtype does not match the "
                "completed run."
            )

    validate_phase11_run_query_alignment(
        run
    )


def validate_hazard_queried_memory_diagnostics_compatibility(
    orchestrator: HazardQueriedMemoryOrchestrator,
    run: HazardQueriedMemoryRun,
) -> None:
    """Validate all three registered modules against one completed run."""

    if not isinstance(
        orchestrator,
        HazardQueriedMemoryOrchestrator,
    ):
        raise TypeError(
            "orchestrator must be a HazardQueriedMemoryOrchestrator."
        )
    if not isinstance(
        run,
        HazardQueriedMemoryRun,
    ):
        raise TypeError(
            "run must be a HazardQueriedMemoryRun."
        )

    validate_hazard_queried_memory_module_interfaces(
        cross_attention=orchestrator.cross_attention,
        query_fusion=orchestrator.query_fusion,
        memory_fusion=orchestrator.memory_fusion,
    )

    validate_hazard_cross_attention_diagnostics_compatibility(
        orchestrator.cross_attention,
        run.source_cross_attention_run,
    )
    validate_hazard_memory_fusion_diagnostics_compatibility(
        orchestrator.query_fusion,
        run.source_query_fusion_run,
    )
    validate_hazard_queried_memory_fusion_diagnostics_compatibility(
        orchestrator.memory_fusion,
        run,
    )

    if orchestrator.training != run.execution_metadata.training:
        raise ValueError(
            "Orchestrator training state does not match the completed run."
        )

    orchestrator.validate_completed_run(
        run.source_urban_memory,
        run.source_hazard_query,
        run,
    )


# =============================================================================
# Phase 11 diagnostic computation
# =============================================================================


def compute_hazard_queried_memory_fusion_diagnostics(
    module: HazardQueriedMemoryFusion,
    run: HazardQueriedMemoryRun,
) -> HazardQueriedMemoryFusionDiagnostics:
    """Compute detached diagnostics for one completed Phase 11 fusion run."""

    validate_hazard_queried_memory_fusion_diagnostics_compatibility(
        module,
        run,
    )

    metadata = run.execution_metadata
    source_query_fusion_run = (
        run.source_query_fusion_run
    )
    source_cross_attention_run = (
        run.source_cross_attention_run
    )

    queried = run.queried_memory.detach()
    base = (
        None
        if run.base_memory is None
        else run.base_memory.detach()
    )
    final = run.final_memory.detach()

    comparable_delta = (
        final - queried
        if tuple(
            final.shape
        )
        == tuple(
            queried.shape
        )
        else None
    )

    components = (
        run.public_output
        .fusion_components
    )
    component_names = tuple(
        sorted(
            components
        )
    )

    base_component = components.get(
        "base_memory"
    )
    queried_component = components.get(
        "queried_memory"
    )
    concatenated_component = components.get(
        "concatenated_memory"
    )
    projected_component = components.get(
        "projected_memory"
    )

    (
        nonfinite_base_count,
        mean_base_norm,
        maximum_base_norm,
    ) = _optional_tensor_statistics(
        base
    )
    (
        nonfinite_delta_count,
        mean_delta_norm,
        maximum_delta_norm,
    ) = _optional_tensor_statistics(
        comparable_delta
    )
    (
        nonfinite_concatenated_count,
        mean_concatenated_norm,
        maximum_concatenated_norm,
    ) = _optional_tensor_statistics(
        concatenated_component
    )
    (
        nonfinite_projected_count,
        mean_projected_norm,
        maximum_projected_norm,
    ) = _optional_tensor_statistics(
        projected_component
    )

    mean_queried_norm, maximum_queried_norm = (
        _mean_and_maximum_norm(
            queried
        )
    )
    mean_final_norm, maximum_final_norm = (
        _mean_and_maximum_norm(
            final
        )
    )

    zero_history = _zero_history_mask(
        run
    )

    residual_equation_exact: bool | None = None
    concatenation_order_exact: bool | None = None
    projected_identity: bool | None = None

    if (
        run.fusion_policy
        == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
    ):
        if base is None:
            raise ValueError(
                "Completed residual_add run is missing base memory."
            )
        residual_equation_exact = torch.equal(
            final,
            base + queried,
        )

    if concatenated_component is not None:
        if base is None:
            raise ValueError(
                "A retained concatenated component requires base memory."
            )
        concatenation_order_exact = torch.equal(
            concatenated_component.detach(),
            torch.cat(
                (
                    base,
                    queried,
                ),
                dim=-1,
            ),
        )

    if projected_component is not None:
        projected_identity = (
            projected_component
            is run.final_memory
        )

    parameter_count, trainable_parameter_count = (
        _parameter_counts(
            module
        )
    )

    alignment = validate_phase11_run_query_alignment(
        run
    )

    return HazardQueriedMemoryFusionDiagnostics(
        execution_path=metadata.execution_path,
        fusion_policy=metadata.fusion_policy,
        base_memory_source=metadata.base_memory_source,
        training=metadata.training,
        query_alignment_scope=(
            metadata.query_alignment_scope.value
        ),
        sequence_encoder_kind=(
            metadata.sequence_encoder_kind.value
        ),
        cross_attention_execution_path=(
            metadata
            .cross_attention_execution_path
            .value
        ),
        query_fusion_execution_path=(
            metadata
            .query_fusion_execution_path
            .value
        ),
        node_count=metadata.node_count,
        graph_count=metadata.graph_count,
        zero_history_node_count=(
            metadata.zero_history_node_count
        ),
        query_dim=metadata.query_dim,
        sequence_dim=metadata.sequence_dim,
        retrieval_dim=metadata.retrieval_dim,
        queried_dim=metadata.queried_dim,
        base_dim=metadata.base_dim,
        concatenated_dim=metadata.concatenated_dim,
        output_dim=metadata.output_dim,
        query_alignment_executed=(
            metadata.query_alignment_executed
        ),
        cross_attention_invoked=(
            metadata.cross_attention_invoked
        ),
        attention_core_executed=(
            metadata.attention_core_executed
        ),
        query_fusion_invoked=(
            metadata.query_fusion_invoked
        ),
        memory_fusion_executed=(
            metadata.memory_fusion_executed
        ),
        base_memory_consumed=(
            metadata.base_memory_consumed
        ),
        concatenation_executed=(
            metadata.concatenation_executed
        ),
        projection_executed=(
            metadata.projection_executed
        ),
        residual_addition_executed=(
            metadata.residual_addition_executed
        ),
        gate_executed=metadata.gate_executed,
        generic_pooling_present=(
            metadata.generic_pooling_present
        ),
        preserve_components_for_diagnostics=(
            metadata.preserve_components_for_diagnostics
        ),
        parameter_count=parameter_count,
        trainable_parameter_count=(
            trainable_parameter_count
        ),
        parameter_snapshot_available=(
            run.parameter_snapshot_fingerprint
            is not None
        ),
        retained_component_count=len(
            component_names
        ),
        retained_component_names=component_names,
        base_memory_component_available=(
            base_component is not None
        ),
        queried_memory_component_available=(
            queried_component is not None
        ),
        concatenated_memory_component_available=(
            concatenated_component is not None
        ),
        projected_memory_component_available=(
            projected_component is not None
        ),
        queried_only_identity_reused=(
            run.final_memory
            is run.queried_memory
        ),
        base_memory_identity_preserved=(
            run.public_output.base_memory
            is run.source_urban_memory.generic_pooled_memory
        ),
        source_query_fusion_run_identity_preserved=(
            run.public_output.source_queried_memory
            is source_query_fusion_run.public_output
        ),
        source_cross_attention_run_identity_preserved=(
            source_query_fusion_run
            .source_cross_attention_run
            is source_cross_attention_run
        ),
        aligned_query_identity_preserved=(
            run.node_hazard_query
            is source_cross_attention_run.node_hazard_query
        ),
        residual_equation_exact=(
            residual_equation_exact
        ),
        concatenation_order_exact=(
            concatenation_order_exact
        ),
        projected_memory_identity_reused=(
            projected_identity
        ),
        comparable_delta_available=(
            comparable_delta is not None
        ),
        nonfinite_queried_memory_count=(
            _nonfinite_count(
                queried
            )
        ),
        nonfinite_base_memory_count=(
            nonfinite_base_count
        ),
        nonfinite_final_memory_count=(
            _nonfinite_count(
                final
            )
        ),
        nonfinite_comparable_delta_count=(
            nonfinite_delta_count
        ),
        nonfinite_concatenated_memory_component_count=(
            nonfinite_concatenated_count
        ),
        nonfinite_projected_memory_component_count=(
            nonfinite_projected_count
        ),
        mean_queried_memory_norm=(
            mean_queried_norm
        ),
        maximum_queried_memory_norm=(
            maximum_queried_norm
        ),
        mean_base_memory_norm=(
            mean_base_norm
        ),
        maximum_base_memory_norm=(
            maximum_base_norm
        ),
        mean_final_memory_norm=(
            mean_final_norm
        ),
        maximum_final_memory_norm=(
            maximum_final_norm
        ),
        mean_comparable_delta_norm=(
            mean_delta_norm
        ),
        maximum_comparable_delta_norm=(
            maximum_delta_norm
        ),
        mean_concatenated_memory_component_norm=(
            mean_concatenated_norm
        ),
        maximum_concatenated_memory_component_norm=(
            maximum_concatenated_norm
        ),
        mean_projected_memory_component_norm=(
            mean_projected_norm
        ),
        maximum_projected_memory_component_norm=(
            maximum_projected_norm
        ),
        maximum_zero_history_queried_memory_magnitude=(
            _maximum_absolute_value(
                queried[
                    zero_history
                ]
            )
        ),
        maximum_zero_history_base_memory_magnitude=(
            None
            if base is None
            else _maximum_absolute_value(
                base[
                    zero_history
                ]
            )
        ),
        maximum_zero_history_final_memory_magnitude=(
            _maximum_absolute_value(
                final[
                    zero_history
                ]
            )
        ),
        maximum_zero_history_comparable_delta_magnitude=(
            None
            if comparable_delta is None
            else _maximum_absolute_value(
                comparable_delta[
                    zero_history
                ]
            )
        ),
        query_alignment_fingerprint=(
            alignment.alignment_fingerprint
        ),
        retrieval_architecture_fingerprint=(
            source_cross_attention_run
            .architecture_fingerprint
        ),
        retrieval_run_lineage_fingerprint=(
            source_cross_attention_run
            .lineage_fingerprint()
        ),
        query_fusion_architecture_fingerprint=(
            source_query_fusion_run
            .architecture_fingerprint
        ),
        query_fusion_run_lineage_fingerprint=(
            source_query_fusion_run
            .lineage_fingerprint()
        ),
        architecture_fingerprint=(
            run.architecture_fingerprint
        ),
        computation_lineage_fingerprint=(
            run.computation_lineage_fingerprint
        ),
        run_lineage_fingerprint=(
            run.lineage_fingerprint()
        ),
    )


def compute_hazard_queried_memory_diagnostics(
    orchestrator: HazardQueriedMemoryOrchestrator,
    run: HazardQueriedMemoryRun,
    *,
    near_one_hot_threshold: float = (
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD
    ),
) -> HazardQueriedMemoryDiagnostics:
    """Compute one complete detached three-stage diagnostic bundle."""

    validate_hazard_queried_memory_diagnostics_compatibility(
        orchestrator,
        run,
    )

    retrieval = (
        compute_hazard_cross_attention_diagnostics(
            orchestrator.cross_attention,
            run.source_cross_attention_run,
            near_one_hot_threshold=(
                near_one_hot_threshold
            ),
        )
    )
    query_fusion = (
        compute_hazard_memory_fusion_diagnostics(
            orchestrator.query_fusion,
            run.source_query_fusion_run,
        )
    )
    memory_fusion = (
        compute_hazard_queried_memory_fusion_diagnostics(
            orchestrator.memory_fusion,
            run,
        )
    )

    parameter_count, trainable_parameter_count = (
        _parameter_counts(
            orchestrator
        )
    )

    snapshot_flags = (
        retrieval.parameter_snapshot_available,
        query_fusion.parameter_snapshot_available,
        memory_fusion.parameter_snapshot_available,
    )
    snapshot_count = sum(
        snapshot_flags
    )

    exact_source_chain = (
        run.public_output.source_queried_memory
        is run.source_query_fusion_run.public_output
        and run.source_query_fusion_run.source_cross_attention_run
        is run.source_cross_attention_run
        and run.source_cross_attention_run.source_urban_memory
        is run.source_urban_memory
        and run.source_cross_attention_run.source_hazard_query
        is run.source_hazard_query
    )

    return HazardQueriedMemoryDiagnostics(
        retrieval=retrieval,
        query_fusion=query_fusion,
        memory_fusion=memory_fusion,
        stage_order=(
            HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER
        ),
        orchestrator_architecture_fingerprint=(
            hazard_queried_memory_orchestrator_architecture_fingerprint(
                cross_attention=(
                    orchestrator.cross_attention
                ),
                query_fusion=(
                    orchestrator.query_fusion
                ),
                memory_fusion=(
                    orchestrator.memory_fusion
                ),
            )
        ),
        orchestrator_parameter_count=(
            parameter_count
        ),
        orchestrator_trainable_parameter_count=(
            trainable_parameter_count
        ),
        parameter_snapshot_count=(
            snapshot_count
        ),
        any_parameter_snapshot_available=(
            snapshot_count > 0
        ),
        all_parameter_snapshots_available=(
            snapshot_count == 3
        ),
        exact_source_chain_preserved=(
            exact_source_chain
        ),
        final_run_lineage_fingerprint=(
            run.lineage_fingerprint()
        ),
    )


# =============================================================================
# Compact aliases
# =============================================================================


HazardQueriedMemoryFusionDiagnosticReport = (
    HazardQueriedMemoryFusionDiagnostics
)

HazardQueriedMemoryDiagnosticReport = (
    HazardQueriedMemoryDiagnostics
)

Phase11HazardMemoryDiagnostics = (
    HazardQueriedMemoryDiagnostics
)

collect_hazard_queried_memory_fusion_diagnostics = (
    compute_hazard_queried_memory_fusion_diagnostics
)

diagnose_hazard_queried_memory_fusion = (
    compute_hazard_queried_memory_fusion_diagnostics
)

diagnose_hazard_queried_memory_fusion_run = (
    compute_hazard_queried_memory_fusion_diagnostics
)

collect_hazard_queried_memory_diagnostics = (
    compute_hazard_queried_memory_diagnostics
)

diagnose_hazard_queried_memory = (
    compute_hazard_queried_memory_diagnostics
)

diagnose_hazard_queried_memory_run = (
    compute_hazard_queried_memory_diagnostics
)

validate_phase11_fusion_diagnostics_compatibility = (
    validate_hazard_queried_memory_fusion_diagnostics_compatibility
)

validate_phase11_diagnostics_compatibility = (
    validate_hazard_queried_memory_diagnostics_compatibility
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION",
    "HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_TENSOR_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ALIGNMENT_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPONENT_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_QUERIED_ONLY_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_RESIDUAL_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_CONCATENATION_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PROJECTION_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_DELTA_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ZERO_HISTORY_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PARAMETER_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SOURCE_CHAIN_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SNAPSHOT_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",

    # Immutable records.
    "HazardQueriedMemoryFusionDiagnostics",
    "HazardQueriedMemoryFusionDiagnosticReport",
    "HazardQueriedMemoryDiagnostics",
    "HazardQueriedMemoryDiagnosticReport",
    "Phase11HazardMemoryDiagnostics",

    # Compatibility.
    "validate_hazard_queried_memory_fusion_diagnostics_compatibility",
    "validate_hazard_queried_memory_diagnostics_compatibility",
    "validate_phase11_fusion_diagnostics_compatibility",
    "validate_phase11_diagnostics_compatibility",

    # Computation.
    "compute_hazard_queried_memory_fusion_diagnostics",
    "compute_hazard_queried_memory_diagnostics",

    # Collection and diagnostic aliases.
    "collect_hazard_queried_memory_fusion_diagnostics",
    "diagnose_hazard_queried_memory_fusion",
    "diagnose_hazard_queried_memory_fusion_run",
    "collect_hazard_queried_memory_diagnostics",
    "diagnose_hazard_queried_memory",
    "diagnose_hazard_queried_memory_run",
)
