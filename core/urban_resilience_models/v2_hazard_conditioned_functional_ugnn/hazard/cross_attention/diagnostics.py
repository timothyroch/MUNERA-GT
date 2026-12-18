"""
Detached diagnostics for completed Phase 10 hazard-memory retrieval and fusion.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    diagnostics.py

Diagnostic boundary
-------------------
Diagnostics consume already-completed rich runs:

    HazardCrossAttentionRun
        -> HazardCrossAttentionDiagnostics

    HazardMemoryFusionRun
        -> HazardMemoryFusionDiagnostics

    completed retrieval run + optional completed fusion run
        -> HazardConditionedMemoryDiagnostics

No function in this module calls ``forward``, ``retrieve_with_run``,
``fuse_with_run``, the numerical kernel, any projection layer, or the temporal
normalizer. Diagnostics inspect detached completed tensors and immutable
execution metadata only.

Retrieval diagnostics cover:

- standard versus all-zero execution routing;
- exact temporal-mask and zero-history behavior;
- attention row mass and invalid-timestep leakage;
- temporal entropy, normalized entropy, and concentration;
- retrieved-context norms;
- parameter counts and explicit snapshot availability;
- exact source, architecture, alignment, and lineage identities.

Fusion diagnostics cover:

- retrieved-only versus projected-sum execution routing;
- exact retrieved-context tensor reuse for ``retrieved_only``;
- residual change magnitude for ``projected_sum``;
- optional retained projected-query components;
- zero-history retrieval and fused-state magnitudes;
- parameter counts, snapshot availability, source identity, and lineage.

All public diagnostic records are frozen, tensor-free, serializable through
``semantic_dict()``, and deterministically fingerprinted.

Interpretation
--------------
Attention concentration and fusion deltas describe internal model behavior.
They are not causal attribution, calibrated uncertainty, raw-feature
importance, or mechanistic evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from hashlib import sha256
import json
import math
from typing import Any, Final, Self

import torch

from ._provenance import (
    count_module_parameters,
    hazard_cross_attention_architecture_fingerprint,
    hazard_memory_fusion_architecture_fingerprint,
)
from .cross_attention import (
    HAZARD_CROSS_ATTENTION_IMPLEMENTATION_VERSION,
    HazardCrossAttention,
)
from .output_fusion import (
    HAZARD_MEMORY_FUSION_IMPLEMENTATION_VERSION,
    HazardMemoryFusion,
)
from .schemas import (
    HazardCrossAttentionExecutionPath,
    HazardCrossAttentionRun,
    HazardMemoryFusionExecutionPath,
    HazardMemoryFusionRun,
)


# =============================================================================
# Identity and frozen diagnostic policies
# =============================================================================


HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION: Final[str] = "0.1"
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"
HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"
HAZARD_CONDITIONED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_DIAGNOSTICS_COMPLETED_RUN_POLICY: Final[str] = (
    "consume_completed_hazard_cross_attention_run_without_reexecution"
)
HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY: Final[str] = (
    "consume_completed_hazard_memory_fusion_run_without_reexecution"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_TENSOR_POLICY: Final[str] = (
    "detached_tensor_free_serializable_records"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY: Final[str] = (
    "consume_public_source_aligned_attention_weights"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY: Final[str] = (
    "shannon_entropy_over_valid_temporal_positions"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY: Final[str] = (
    "entropy_divided_by_log_valid_length_with_singleton_zero"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD: Final[float] = 0.99
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY: Final[str] = (
    "concentration_means_are_none"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCORE_POLICY: Final[str] = (
    "scores_are_not_retained_successful_executed_scoring_implies_finite_scores"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY: Final[str] = (
    "inspect_current_module_counts_without_implicit_parameter_hashing"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_GENERIC_POOLING_POLICY: Final[str] = (
    "report_presence_but_never_treat_generic_pooling_as_consumed"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ZERO_HISTORY_POLICY: Final[str] = (
    "report_exact_attention_and_retrieval_magnitudes_for_empty_histories"
)
HAZARD_MEMORY_FUSION_DIAGNOSTICS_DELTA_POLICY: Final[str] = (
    "fused_memory_minus_retrieved_context_from_completed_outputs"
)
HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPONENT_POLICY: Final[str] = (
    "inspect_retained_components_only_without_reconstructing_missing_components"
)
HAZARD_MEMORY_FUSION_DIAGNOSTICS_RETRIEVED_ONLY_POLICY: Final[str] = (
    "report_exact_python_tensor_identity_between_fused_and_retrieved_context"
)
HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "temporal_retrieval_concentration_not_causal_importance"
)
HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "post_retrieval_representation_change_not_causal_effect"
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
        canonical.encode("utf-8")
    ).hexdigest()


def _require_nonempty_string(
    name: str,
    value: str,
) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def _require_nonnegative_int(
    name: str,
    value: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    _require_nonnegative_int(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive.")


def _require_boolean(
    name: str,
    value: bool,
) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be Boolean.")


def _require_finite_float(
    name: str,
    value: int | float,
    *,
    nonnegative: bool = False,
    unit_interval: bool = False,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")

    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite.")
    if nonnegative and converted < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    if unit_interval and not (0.0 <= converted <= 1.0 + 1e-7):
        raise ValueError(f"{name} must lie in [0, 1].")


def _require_optional_finite_float(
    name: str,
    value: float | None,
    *,
    nonnegative: bool = False,
    unit_interval: bool = False,
) -> None:
    if value is None:
        return
    _require_finite_float(
        name,
        value,
        nonnegative=nonnegative,
        unit_interval=unit_interval,
    )


def _assert_tensor_free(
    value: Any,
) -> None:
    if isinstance(value, torch.Tensor):
        raise TypeError(
            "Phase 10 diagnostics must not retain tensors."
        )

    if isinstance(value, dict):
        for nested in value.values():
            _assert_tensor_free(nested)
    elif isinstance(value, (tuple, list)):
        for nested in value:
            _assert_tensor_free(nested)


def _nonfinite_count(
    tensor: torch.Tensor,
) -> int:
    return int(
        (~torch.isfinite(tensor)).sum().item()
    )


def _maximum_absolute_value(
    tensor: torch.Tensor,
) -> float:
    if tensor.numel() == 0:
        return 0.0
    return float(
        tensor.abs().max().item()
    )


def _mean_and_maximum_norm(
    tensor: torch.Tensor,
    *,
    dim: int = -1,
) -> tuple[float, float]:
    if tensor.numel() == 0:
        return (0.0, 0.0)

    norms = torch.linalg.vector_norm(
        tensor,
        ord=2,
        dim=dim,
    )
    if norms.numel() == 0:
        return (0.0, 0.0)

    return (
        float(norms.mean().item()),
        float(norms.max().item()),
    )


def _mean_norm_over_selected_rows(
    tensor: torch.Tensor,
    row_mask: torch.Tensor,
) -> float | None:
    selected = tensor[row_mask]
    if selected.numel() == 0:
        return None
    norms = torch.linalg.vector_norm(
        selected,
        ord=2,
        dim=-1,
    )
    return float(norms.mean().item())


def _validate_threshold(
    value: float,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not (0.0 < float(value) <= 1.0)
    ):
        raise ValueError(
            "near_one_hot_threshold must be finite and lie in (0, 1]."
        )
    return float(value)


def _weight_concentration(
    weights: torch.Tensor,
    timestep_mask: torch.Tensor,
    *,
    near_one_hot_threshold: float,
) -> tuple[
    int,
    float | None,
    float | None,
    float | None,
    float | None,
    tuple[float | None, ...],
    tuple[float | None, ...],
]:
    """Compute detached concentration summaries over valid node-head rows."""

    if weights.ndim != 3:
        raise ValueError(
            "weights must have shape [N, A, T]."
        )
    if timestep_mask.ndim != 2:
        raise ValueError(
            "timestep_mask must have shape [N, T]."
        )
    if tuple(weights.shape[::2]) != tuple(timestep_mask.shape):
        # weights.shape[::2] is (N, T).
        raise ValueError(
            "weights and timestep_mask must share N and T."
        )

    num_heads = int(weights.shape[1])
    valid_lengths = timestep_mask.sum(dim=-1)
    nonempty = valid_lengths > 0

    if not bool(nonempty.any().item()):
        empty = tuple(None for _ in range(num_heads))
        return (
            0,
            None,
            None,
            None,
            None,
            empty,
            empty,
        )

    detached = weights.detach()
    entropy_rows: list[torch.Tensor] = []
    normalized_rows: list[torch.Tensor] = []
    maximum_rows: list[torch.Tensor] = []
    entropy_by_head: list[float | None] = []
    maximum_by_head: list[float | None] = []

    node_indices = torch.nonzero(
        nonempty,
        as_tuple=False,
    ).flatten().tolist()

    for head_index in range(num_heads):
        head_entropies: list[torch.Tensor] = []
        head_maxima: list[torch.Tensor] = []

        for node_index in node_indices:
            valid = timestep_mask[node_index]
            row = detached[
                node_index,
                head_index,
                valid,
            ]
            positive = row > 0
            entropy = -(
                row[positive]
                * torch.log(row[positive])
            ).sum()

            length = int(valid_lengths[node_index].item())
            normalized = (
                torch.zeros_like(entropy)
                if length == 1
                else entropy / math.log(float(length))
            )
            maximum = row.max()

            entropy_rows.append(entropy)
            normalized_rows.append(normalized)
            maximum_rows.append(maximum)
            head_entropies.append(entropy)
            head_maxima.append(maximum)

        entropy_by_head.append(
            float(torch.stack(head_entropies).mean().item())
        )
        maximum_by_head.append(
            float(torch.stack(head_maxima).mean().item())
        )

    entropy_tensor = torch.stack(entropy_rows)
    normalized_tensor = torch.stack(normalized_rows)
    maximum_tensor = torch.stack(maximum_rows)

    return (
        int(entropy_tensor.numel()),
        float(entropy_tensor.mean().item()),
        float(normalized_tensor.mean().item()),
        float(maximum_tensor.mean().item()),
        float(
            (
                maximum_tensor >= near_one_hot_threshold
            )
            .to(dtype=torch.float64)
            .mean()
            .item()
        ),
        tuple(entropy_by_head),
        tuple(maximum_by_head),
    )


# =============================================================================
# Retrieval diagnostic record
# =============================================================================


@dataclass(slots=True, frozen=True)
class HazardCrossAttentionDiagnostics:
    """Tensor-free summary of one completed Phase 10 retrieval run."""

    execution_path: HazardCrossAttentionExecutionPath | str
    training: bool
    query_alignment_scope: str
    source_padding_direction: str
    retrieval_kind: str
    score_kind: str
    head_reduction: str
    zero_history_policy: str

    node_count: int
    graph_count: int
    storage_sequence_length: int
    query_dim: int
    sequence_dim: int
    key_dim: int
    value_dim: int
    key_head_dim: int
    value_head_dim: int
    num_heads: int
    output_dim: int

    nonempty_node_count: int
    zero_history_node_count: int
    minimum_valid_length: int
    mean_valid_length: float
    maximum_valid_length: int
    valid_timestep_count: int

    generic_pooling_present: bool
    generic_pooling_consumed: bool

    query_projection_executed: bool
    key_projection_executed: bool
    value_projection_executed: bool
    scoring_executed: bool
    normalization_executed: bool
    aggregation_executed: bool
    output_projection_executed: bool

    parameter_count: int
    trainable_parameter_count: int
    parameter_snapshot_available: bool

    scores_retained: bool
    nonfinite_score_count: int
    nonfinite_weight_count: int
    nonfinite_retrieved_context_count: int

    maximum_invalid_timestep_mass: float
    maximum_row_normalization_error: float
    maximum_zero_history_weight_magnitude: float
    maximum_zero_history_retrieved_context_magnitude: float

    mean_retrieved_context_norm: float
    maximum_retrieved_context_norm: float
    mean_nonempty_retrieved_context_norm: float | None
    mean_node_hazard_query_norm: float
    maximum_node_hazard_query_norm: float
    mean_valid_encoded_state_norm: float | None
    maximum_valid_encoded_state_norm: float

    valid_node_head_row_count: int
    mean_attention_entropy: float | None
    mean_normalized_attention_entropy: float | None
    mean_maximum_attention_weight: float | None
    near_one_hot_fraction: float | None
    near_one_hot_threshold: float
    mean_attention_entropy_by_head: tuple[float | None, ...]
    mean_maximum_attention_weight_by_head: tuple[float | None, ...]

    architecture_fingerprint: str
    computation_lineage_fingerprint: str
    run_lineage_fingerprint: str
    source_sequence_lineage_fingerprint: str
    query_lineage_fingerprint: str
    query_alignment_fingerprint: str

    schema_version: str = (
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION
    )
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION
    )
    retrieval_implementation_version: str = (
        HAZARD_CROSS_ATTENTION_IMPLEMENTATION_VERSION
    )

    def __post_init__(self) -> None:
        execution_path = HazardCrossAttentionExecutionPath(
            self.execution_path
        )
        object.__setattr__(self, "execution_path", execution_path)

        for name in (
            "training",
            "generic_pooling_present",
            "generic_pooling_consumed",
            "query_projection_executed",
            "key_projection_executed",
            "value_projection_executed",
            "scoring_executed",
            "normalization_executed",
            "aggregation_executed",
            "output_projection_executed",
            "parameter_snapshot_available",
            "scores_retained",
        ):
            _require_boolean(name, getattr(self, name))

        for name in (
            "query_alignment_scope",
            "source_padding_direction",
            "retrieval_kind",
            "score_kind",
            "head_reduction",
            "zero_history_policy",
            "architecture_fingerprint",
            "computation_lineage_fingerprint",
            "run_lineage_fingerprint",
            "source_sequence_lineage_fingerprint",
            "query_lineage_fingerprint",
            "query_alignment_fingerprint",
            "schema_version",
            "implementation_version",
            "retrieval_implementation_version",
        ):
            _require_nonempty_string(name, getattr(self, name))

        for name in (
            "node_count",
            "graph_count",
            "storage_sequence_length",
            "query_dim",
            "sequence_dim",
            "key_dim",
            "value_dim",
            "key_head_dim",
            "value_head_dim",
            "num_heads",
            "output_dim",
        ):
            _require_positive_int(name, getattr(self, name))

        for name in (
            "nonempty_node_count",
            "zero_history_node_count",
            "minimum_valid_length",
            "maximum_valid_length",
            "valid_timestep_count",
            "parameter_count",
            "trainable_parameter_count",
            "nonfinite_score_count",
            "nonfinite_weight_count",
            "nonfinite_retrieved_context_count",
            "valid_node_head_row_count",
        ):
            _require_nonnegative_int(name, getattr(self, name))

        if self.nonempty_node_count + self.zero_history_node_count != self.node_count:
            raise ValueError(
                "Nonempty and zero-history node counts must partition nodes."
            )
        if self.key_head_dim * self.num_heads != self.key_dim:
            raise ValueError(
                "key_head_dim * num_heads must equal key_dim."
            )
        if self.value_head_dim * self.num_heads != self.value_dim:
            raise ValueError(
                "value_head_dim * num_heads must equal value_dim."
            )
        if self.valid_node_head_row_count != self.nonempty_node_count * self.num_heads:
            raise ValueError(
                "valid_node_head_row_count must equal nonempty_node_count * num_heads."
            )
        if self.generic_pooling_consumed:
            raise ValueError(
                "Phase 10 retrieval diagnostics cannot report generic pooling as consumed."
            )
        if self.scores_retained:
            raise ValueError(
                "Phase 10 public retrieval runs do not retain score tensors."
            )

        _require_finite_float(
            "mean_valid_length",
            self.mean_valid_length,
            nonnegative=True,
        )

        for name in (
            "maximum_invalid_timestep_mass",
            "maximum_row_normalization_error",
            "maximum_zero_history_weight_magnitude",
            "maximum_zero_history_retrieved_context_magnitude",
            "mean_retrieved_context_norm",
            "maximum_retrieved_context_norm",
            "mean_node_hazard_query_norm",
            "maximum_node_hazard_query_norm",
            "maximum_valid_encoded_state_norm",
        ):
            _require_finite_float(
                name,
                getattr(self, name),
                nonnegative=True,
            )

        _require_optional_finite_float(
            "mean_nonempty_retrieved_context_norm",
            self.mean_nonempty_retrieved_context_norm,
            nonnegative=True,
        )
        _require_optional_finite_float(
            "mean_valid_encoded_state_norm",
            self.mean_valid_encoded_state_norm,
            nonnegative=True,
        )
        _require_optional_finite_float(
            "mean_attention_entropy",
            self.mean_attention_entropy,
            nonnegative=True,
        )
        _require_optional_finite_float(
            "mean_normalized_attention_entropy",
            self.mean_normalized_attention_entropy,
            unit_interval=True,
        )
        _require_optional_finite_float(
            "mean_maximum_attention_weight",
            self.mean_maximum_attention_weight,
            unit_interval=True,
        )
        _require_optional_finite_float(
            "near_one_hot_fraction",
            self.near_one_hot_fraction,
            unit_interval=True,
        )
        _require_finite_float(
            "near_one_hot_threshold",
            self.near_one_hot_threshold,
            unit_interval=True,
        )
        if self.near_one_hot_threshold <= 0.0:
            raise ValueError(
                "near_one_hot_threshold must be strictly positive."
            )

        for name in (
            "mean_attention_entropy_by_head",
            "mean_maximum_attention_weight_by_head",
        ):
            values = getattr(self, name)
            if not isinstance(values, tuple):
                raise TypeError(f"{name} must be a tuple.")
            if len(values) != self.num_heads:
                raise ValueError(
                    f"{name} must contain one entry per head."
                )
            for value in values:
                _require_optional_finite_float(
                    name,
                    value,
                    nonnegative=True,
                )

        if self.valid_node_head_row_count == 0:
            for value in (
                self.mean_attention_entropy,
                self.mean_normalized_attention_entropy,
                self.mean_maximum_attention_weight,
                self.near_one_hot_fraction,
            ):
                if value is not None:
                    raise ValueError(
                        "Attention concentration means must be None when no valid node-head rows exist."
                    )

        stage_flags = (
            self.query_projection_executed,
            self.key_projection_executed,
            self.value_projection_executed,
            self.scoring_executed,
            self.normalization_executed,
            self.aggregation_executed,
            self.output_projection_executed,
        )
        if execution_path == HazardCrossAttentionExecutionPath.STANDARD:
            if not all(stage_flags):
                raise ValueError(
                    "Standard retrieval diagnostics require every numerical stage to be executed."
                )
        else:
            if any(stage_flags):
                raise ValueError(
                    "All-zero retrieval diagnostics require every numerical stage to be skipped."
                )
            if self.nonempty_node_count != 0:
                raise ValueError(
                    "All-zero retrieval diagnostics cannot contain nonempty nodes."
                )

        _assert_tensor_free(self.semantic_dict())

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "execution_path": self.execution_path.value,
            "training": self.training,
            "query_alignment_scope": self.query_alignment_scope,
            "source_padding_direction": self.source_padding_direction,
            "retrieval_kind": self.retrieval_kind,
            "score_kind": self.score_kind,
            "head_reduction": self.head_reduction,
            "zero_history_policy": self.zero_history_policy,
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "storage_sequence_length": self.storage_sequence_length,
            "query_dim": self.query_dim,
            "sequence_dim": self.sequence_dim,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "key_head_dim": self.key_head_dim,
            "value_head_dim": self.value_head_dim,
            "num_heads": self.num_heads,
            "output_dim": self.output_dim,
            "nonempty_node_count": self.nonempty_node_count,
            "zero_history_node_count": self.zero_history_node_count,
            "minimum_valid_length": self.minimum_valid_length,
            "mean_valid_length": float(self.mean_valid_length),
            "maximum_valid_length": self.maximum_valid_length,
            "valid_timestep_count": self.valid_timestep_count,
            "generic_pooling_present": self.generic_pooling_present,
            "generic_pooling_consumed": self.generic_pooling_consumed,
            "query_projection_executed": self.query_projection_executed,
            "key_projection_executed": self.key_projection_executed,
            "value_projection_executed": self.value_projection_executed,
            "scoring_executed": self.scoring_executed,
            "normalization_executed": self.normalization_executed,
            "aggregation_executed": self.aggregation_executed,
            "output_projection_executed": self.output_projection_executed,
            "parameter_count": self.parameter_count,
            "trainable_parameter_count": self.trainable_parameter_count,
            "parameter_snapshot_available": self.parameter_snapshot_available,
            "scores_retained": self.scores_retained,
            "nonfinite_score_count": self.nonfinite_score_count,
            "nonfinite_weight_count": self.nonfinite_weight_count,
            "nonfinite_retrieved_context_count": self.nonfinite_retrieved_context_count,
            "maximum_invalid_timestep_mass": float(self.maximum_invalid_timestep_mass),
            "maximum_row_normalization_error": float(self.maximum_row_normalization_error),
            "maximum_zero_history_weight_magnitude": float(self.maximum_zero_history_weight_magnitude),
            "maximum_zero_history_retrieved_context_magnitude": float(
                self.maximum_zero_history_retrieved_context_magnitude
            ),
            "mean_retrieved_context_norm": float(self.mean_retrieved_context_norm),
            "maximum_retrieved_context_norm": float(self.maximum_retrieved_context_norm),
            "mean_nonempty_retrieved_context_norm": self.mean_nonempty_retrieved_context_norm,
            "mean_node_hazard_query_norm": float(self.mean_node_hazard_query_norm),
            "maximum_node_hazard_query_norm": float(self.maximum_node_hazard_query_norm),
            "mean_valid_encoded_state_norm": self.mean_valid_encoded_state_norm,
            "maximum_valid_encoded_state_norm": float(self.maximum_valid_encoded_state_norm),
            "valid_node_head_row_count": self.valid_node_head_row_count,
            "mean_attention_entropy": self.mean_attention_entropy,
            "mean_normalized_attention_entropy": self.mean_normalized_attention_entropy,
            "mean_maximum_attention_weight": self.mean_maximum_attention_weight,
            "near_one_hot_fraction": self.near_one_hot_fraction,
            "near_one_hot_threshold": float(self.near_one_hot_threshold),
            "mean_attention_entropy_by_head": list(self.mean_attention_entropy_by_head),
            "mean_maximum_attention_weight_by_head": list(
                self.mean_maximum_attention_weight_by_head
            ),
            "architecture_fingerprint": self.architecture_fingerprint,
            "computation_lineage_fingerprint": self.computation_lineage_fingerprint,
            "run_lineage_fingerprint": self.run_lineage_fingerprint,
            "source_sequence_lineage_fingerprint": self.source_sequence_lineage_fingerprint,
            "query_lineage_fingerprint": self.query_lineage_fingerprint,
            "query_alignment_fingerprint": self.query_alignment_fingerprint,
            "schema_version": self.schema_version,
            "implementation_version": self.implementation_version,
            "retrieval_implementation_version": self.retrieval_implementation_version,
            "scientific_interpretation": (
                HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(self) -> str:
        return _fingerprint(self.semantic_dict())

    def replace(self, **changes: Any) -> Self:
        return dataclass_replace(self, **changes)


# =============================================================================
# Fusion diagnostic record
# =============================================================================


@dataclass(slots=True, frozen=True)
class HazardMemoryFusionDiagnostics:
    """Tensor-free summary of one completed Phase 10 fusion run."""

    execution_path: HazardMemoryFusionExecutionPath | str
    fusion_policy: str
    training: bool

    node_count: int
    query_dim: int
    retrieval_dim: int
    output_dim: int
    zero_history_node_count: int

    fusion_executed: bool
    query_projection_executed: bool
    residual_addition_executed: bool
    preserve_components_for_diagnostics: bool

    parameter_count: int
    trainable_parameter_count: int
    parameter_snapshot_available: bool

    retained_component_count: int
    retained_component_names: tuple[str, ...]
    projected_hazard_query_component_available: bool
    retrieved_context_identity_reused: bool
    source_cross_attention_run_identity_preserved: bool

    nonfinite_retrieved_context_count: int
    nonfinite_fused_memory_count: int
    nonfinite_fusion_delta_count: int
    nonfinite_projected_hazard_query_component_count: int | None

    mean_retrieved_context_norm: float
    maximum_retrieved_context_norm: float
    mean_fused_memory_norm: float
    maximum_fused_memory_norm: float
    mean_fusion_delta_norm: float
    maximum_fusion_delta_norm: float
    mean_projected_hazard_query_component_norm: float | None
    maximum_projected_hazard_query_component_norm: float | None

    maximum_zero_history_retrieved_context_magnitude: float
    maximum_zero_history_fused_memory_magnitude: float
    maximum_zero_history_fusion_delta_magnitude: float

    retrieval_architecture_fingerprint: str
    retrieval_run_lineage_fingerprint: str
    architecture_fingerprint: str
    computation_lineage_fingerprint: str
    run_lineage_fingerprint: str

    schema_version: str = (
        HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION
    )
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION
    )
    fusion_implementation_version: str = (
        HAZARD_MEMORY_FUSION_IMPLEMENTATION_VERSION
    )

    def __post_init__(self) -> None:
        execution_path = HazardMemoryFusionExecutionPath(
            self.execution_path
        )
        object.__setattr__(self, "execution_path", execution_path)

        for name in (
            "fusion_policy",
            "retrieval_architecture_fingerprint",
            "retrieval_run_lineage_fingerprint",
            "architecture_fingerprint",
            "computation_lineage_fingerprint",
            "run_lineage_fingerprint",
            "schema_version",
            "implementation_version",
            "fusion_implementation_version",
        ):
            _require_nonempty_string(name, getattr(self, name))

        for name in (
            "training",
            "fusion_executed",
            "query_projection_executed",
            "residual_addition_executed",
            "preserve_components_for_diagnostics",
            "parameter_snapshot_available",
            "projected_hazard_query_component_available",
            "retrieved_context_identity_reused",
            "source_cross_attention_run_identity_preserved",
        ):
            _require_boolean(name, getattr(self, name))

        for name in (
            "node_count",
            "query_dim",
            "retrieval_dim",
            "output_dim",
        ):
            _require_positive_int(name, getattr(self, name))

        for name in (
            "zero_history_node_count",
            "parameter_count",
            "trainable_parameter_count",
            "retained_component_count",
            "nonfinite_retrieved_context_count",
            "nonfinite_fused_memory_count",
            "nonfinite_fusion_delta_count",
        ):
            _require_nonnegative_int(name, getattr(self, name))

        if self.zero_history_node_count > self.node_count:
            raise ValueError(
                "zero_history_node_count cannot exceed node_count."
            )
        if self.output_dim != self.retrieval_dim:
            raise ValueError(
                "Initial Phase 10 fusion requires output_dim == retrieval_dim."
            )

        if not isinstance(self.retained_component_names, tuple):
            raise TypeError(
                "retained_component_names must be a tuple."
            )
        if len(self.retained_component_names) != self.retained_component_count:
            raise ValueError(
                "retained_component_count must match retained_component_names."
            )
        if len(set(self.retained_component_names)) != len(self.retained_component_names):
            raise ValueError(
                "retained_component_names must be duplicate-free."
            )
        for name in self.retained_component_names:
            _require_nonempty_string("retained_component_name", name)

        if self.nonfinite_projected_hazard_query_component_count is not None:
            _require_nonnegative_int(
                "nonfinite_projected_hazard_query_component_count",
                self.nonfinite_projected_hazard_query_component_count,
            )

        for name in (
            "mean_retrieved_context_norm",
            "maximum_retrieved_context_norm",
            "mean_fused_memory_norm",
            "maximum_fused_memory_norm",
            "mean_fusion_delta_norm",
            "maximum_fusion_delta_norm",
            "maximum_zero_history_retrieved_context_magnitude",
            "maximum_zero_history_fused_memory_magnitude",
            "maximum_zero_history_fusion_delta_magnitude",
        ):
            _require_finite_float(
                name,
                getattr(self, name),
                nonnegative=True,
            )

        _require_optional_finite_float(
            "mean_projected_hazard_query_component_norm",
            self.mean_projected_hazard_query_component_norm,
            nonnegative=True,
        )
        _require_optional_finite_float(
            "maximum_projected_hazard_query_component_norm",
            self.maximum_projected_hazard_query_component_norm,
            nonnegative=True,
        )

        if self.projected_hazard_query_component_available:
            if "projected_hazard_query" not in self.retained_component_names:
                raise ValueError(
                    "Available projected query component must be listed by name."
                )
            if self.nonfinite_projected_hazard_query_component_count is None:
                raise ValueError(
                    "Available projected query component requires a nonfinite count."
                )
            if self.mean_projected_hazard_query_component_norm is None:
                raise ValueError(
                    "Available projected query component requires a mean norm."
                )
            if self.maximum_projected_hazard_query_component_norm is None:
                raise ValueError(
                    "Available projected query component requires a maximum norm."
                )
        else:
            if self.nonfinite_projected_hazard_query_component_count is not None:
                raise ValueError(
                    "Missing projected query component must have no nonfinite count."
                )
            if self.mean_projected_hazard_query_component_norm is not None:
                raise ValueError(
                    "Missing projected query component must have no mean norm."
                )
            if self.maximum_projected_hazard_query_component_norm is not None:
                raise ValueError(
                    "Missing projected query component must have no maximum norm."
                )

        if execution_path == HazardMemoryFusionExecutionPath.RETRIEVED_ONLY:
            if self.fusion_executed:
                raise ValueError(
                    "retrieved_only diagnostics cannot report fusion arithmetic."
                )
            if self.query_projection_executed or self.residual_addition_executed:
                raise ValueError(
                    "retrieved_only diagnostics cannot report projection or addition."
                )
            if not self.retrieved_context_identity_reused:
                raise ValueError(
                    "retrieved_only diagnostics require exact retrieval tensor identity."
                )
            if self.maximum_fusion_delta_norm != 0.0:
                raise ValueError(
                    "retrieved_only diagnostics require an exact-zero fusion delta."
                )
        else:
            if not all(
                (
                    self.fusion_executed,
                    self.query_projection_executed,
                    self.residual_addition_executed,
                )
            ):
                raise ValueError(
                    "projected_sum diagnostics require projection, addition, and fusion execution."
                )

        if not self.source_cross_attention_run_identity_preserved:
            raise ValueError(
                "Fusion diagnostics require the exact completed retrieval run to be preserved."
            )

        _assert_tensor_free(self.semantic_dict())

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "execution_path": self.execution_path.value,
            "fusion_policy": self.fusion_policy,
            "training": self.training,
            "node_count": self.node_count,
            "query_dim": self.query_dim,
            "retrieval_dim": self.retrieval_dim,
            "output_dim": self.output_dim,
            "zero_history_node_count": self.zero_history_node_count,
            "fusion_executed": self.fusion_executed,
            "query_projection_executed": self.query_projection_executed,
            "residual_addition_executed": self.residual_addition_executed,
            "preserve_components_for_diagnostics": self.preserve_components_for_diagnostics,
            "parameter_count": self.parameter_count,
            "trainable_parameter_count": self.trainable_parameter_count,
            "parameter_snapshot_available": self.parameter_snapshot_available,
            "retained_component_count": self.retained_component_count,
            "retained_component_names": list(self.retained_component_names),
            "projected_hazard_query_component_available": (
                self.projected_hazard_query_component_available
            ),
            "retrieved_context_identity_reused": self.retrieved_context_identity_reused,
            "source_cross_attention_run_identity_preserved": (
                self.source_cross_attention_run_identity_preserved
            ),
            "nonfinite_retrieved_context_count": self.nonfinite_retrieved_context_count,
            "nonfinite_fused_memory_count": self.nonfinite_fused_memory_count,
            "nonfinite_fusion_delta_count": self.nonfinite_fusion_delta_count,
            "nonfinite_projected_hazard_query_component_count": (
                self.nonfinite_projected_hazard_query_component_count
            ),
            "mean_retrieved_context_norm": float(self.mean_retrieved_context_norm),
            "maximum_retrieved_context_norm": float(self.maximum_retrieved_context_norm),
            "mean_fused_memory_norm": float(self.mean_fused_memory_norm),
            "maximum_fused_memory_norm": float(self.maximum_fused_memory_norm),
            "mean_fusion_delta_norm": float(self.mean_fusion_delta_norm),
            "maximum_fusion_delta_norm": float(self.maximum_fusion_delta_norm),
            "mean_projected_hazard_query_component_norm": (
                self.mean_projected_hazard_query_component_norm
            ),
            "maximum_projected_hazard_query_component_norm": (
                self.maximum_projected_hazard_query_component_norm
            ),
            "maximum_zero_history_retrieved_context_magnitude": float(
                self.maximum_zero_history_retrieved_context_magnitude
            ),
            "maximum_zero_history_fused_memory_magnitude": float(
                self.maximum_zero_history_fused_memory_magnitude
            ),
            "maximum_zero_history_fusion_delta_magnitude": float(
                self.maximum_zero_history_fusion_delta_magnitude
            ),
            "retrieval_architecture_fingerprint": self.retrieval_architecture_fingerprint,
            "retrieval_run_lineage_fingerprint": self.retrieval_run_lineage_fingerprint,
            "architecture_fingerprint": self.architecture_fingerprint,
            "computation_lineage_fingerprint": self.computation_lineage_fingerprint,
            "run_lineage_fingerprint": self.run_lineage_fingerprint,
            "schema_version": self.schema_version,
            "implementation_version": self.implementation_version,
            "fusion_implementation_version": self.fusion_implementation_version,
            "scientific_interpretation": (
                HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(self) -> str:
        return _fingerprint(self.semantic_dict())

    def replace(self, **changes: Any) -> Self:
        return dataclass_replace(self, **changes)


# =============================================================================
# Combined diagnostic bundle
# =============================================================================


@dataclass(slots=True, frozen=True)
class HazardConditionedMemoryDiagnostics:
    """Tensor-free bundle joining completed retrieval and optional fusion."""

    retrieval: HazardCrossAttentionDiagnostics
    fusion: HazardMemoryFusionDiagnostics | None = None
    schema_version: str = (
        HAZARD_CONDITIONED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION
    )
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION
    )

    def __post_init__(self) -> None:
        if not isinstance(
            self.retrieval,
            HazardCrossAttentionDiagnostics,
        ):
            raise TypeError(
                "retrieval must be a HazardCrossAttentionDiagnostics."
            )
        if self.fusion is not None and not isinstance(
            self.fusion,
            HazardMemoryFusionDiagnostics,
        ):
            raise TypeError(
                "fusion must be a HazardMemoryFusionDiagnostics or None."
            )

        _require_nonempty_string("schema_version", self.schema_version)
        _require_nonempty_string(
            "implementation_version",
            self.implementation_version,
        )

        if self.fusion is not None:
            if self.fusion.node_count != self.retrieval.node_count:
                raise ValueError(
                    "Retrieval and fusion diagnostics must share node_count."
                )
            if self.fusion.query_dim != self.retrieval.query_dim:
                raise ValueError(
                    "Retrieval and fusion diagnostics must share query_dim."
                )
            if self.fusion.retrieval_dim != self.retrieval.output_dim:
                raise ValueError(
                    "Fusion retrieval_dim must match retrieval output_dim."
                )
            if self.fusion.zero_history_node_count != self.retrieval.zero_history_node_count:
                raise ValueError(
                    "Retrieval and fusion diagnostics must share zero-history counts."
                )
            if self.fusion.retrieval_architecture_fingerprint != self.retrieval.architecture_fingerprint:
                raise ValueError(
                    "Fusion diagnostics must reference the same retrieval architecture."
                )
            if self.fusion.retrieval_run_lineage_fingerprint != self.retrieval.run_lineage_fingerprint:
                raise ValueError(
                    "Fusion diagnostics must reference the same completed retrieval run."
                )

        _assert_tensor_free(self.semantic_dict())

    @property
    def includes_fusion(self) -> bool:
        return self.fusion is not None

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "retrieval": self.retrieval.semantic_dict(),
            "fusion": (
                None
                if self.fusion is None
                else self.fusion.semantic_dict()
            ),
            "includes_fusion": self.includes_fusion,
            "schema_version": self.schema_version,
            "implementation_version": self.implementation_version,
        }

    def fingerprint(self) -> str:
        return _fingerprint(self.semantic_dict())

    def replace(self, **changes: Any) -> Self:
        return dataclass_replace(self, **changes)


# =============================================================================
# Module/run compatibility
# =============================================================================


def validate_hazard_cross_attention_diagnostics_compatibility(
    module: HazardCrossAttention,
    run: HazardCrossAttentionRun,
) -> None:
    """Validate current retrieval architecture against a completed run."""

    if not isinstance(module, HazardCrossAttention):
        raise TypeError(
            "module must be a HazardCrossAttention."
        )
    if not isinstance(run, HazardCrossAttentionRun):
        raise TypeError(
            "run must be a HazardCrossAttentionRun."
        )

    expected_architecture = hazard_cross_attention_architecture_fingerprint(
        module.config,
        sequence_dim=module.sequence_dim,
    )

    if run.architecture_fingerprint != expected_architecture:
        raise ValueError(
            "The retrieval run architecture is incompatible with the supplied HazardCrossAttention module."
        )
    if run.query_dim != module.query_dim:
        raise ValueError(
            "Retrieval run query dimension does not match the module."
        )
    if run.sequence_dim != module.sequence_dim:
        raise ValueError(
            "Retrieval run sequence dimension does not match the module."
        )
    if run.num_heads != module.num_heads:
        raise ValueError(
            "Retrieval run head count does not match the module."
        )
    if run.output_dim != module.output_dim:
        raise ValueError(
            "Retrieval run output dimension does not match the module."
        )
    if run.execution_metadata.key_dim != module.key_dim:
        raise ValueError(
            "Retrieval run key dimension does not match the module."
        )
    if run.execution_metadata.value_dim != module.value_dim:
        raise ValueError(
            "Retrieval run value dimension does not match the module."
        )
    if run.execution_metadata.training != module.training:
        raise ValueError(
            "Retrieval run training state does not match the current module."
        )


def validate_hazard_memory_fusion_diagnostics_compatibility(
    module: HazardMemoryFusion,
    run: HazardMemoryFusionRun,
) -> None:
    """Validate current fusion architecture against a completed fusion run."""

    if not isinstance(module, HazardMemoryFusion):
        raise TypeError(
            "module must be a HazardMemoryFusion."
        )
    if not isinstance(run, HazardMemoryFusionRun):
        raise TypeError(
            "run must be a HazardMemoryFusionRun."
        )

    expected_architecture = hazard_memory_fusion_architecture_fingerprint(
        module.config,
        retrieval_dim=module.retrieval_dim,
        query_dim=module.query_dim,
    )

    if run.architecture_fingerprint != expected_architecture:
        raise ValueError(
            "The fusion run architecture is incompatible with the supplied HazardMemoryFusion module."
        )
    if run.query_dim != module.query_dim:
        raise ValueError(
            "Fusion run query dimension does not match the module."
        )
    if run.retrieval_dim != module.retrieval_dim:
        raise ValueError(
            "Fusion run retrieval dimension does not match the module."
        )
    if run.output_dim != module.output_dim:
        raise ValueError(
            "Fusion run output dimension does not match the module."
        )
    if run.execution_metadata.fusion_policy != module.policy:
        raise ValueError(
            "Fusion run policy does not match the module."
        )
    if run.execution_metadata.training != module.training:
        raise ValueError(
            "Fusion run training state does not match the current module."
        )


def validate_hazard_conditioned_memory_diagnostics_compatibility(
    retrieval_run: HazardCrossAttentionRun,
    fusion_run: HazardMemoryFusionRun | None,
) -> None:
    """Validate that optional fusion was produced from the exact retrieval run."""

    if not isinstance(retrieval_run, HazardCrossAttentionRun):
        raise TypeError(
            "retrieval_run must be a HazardCrossAttentionRun."
        )
    if fusion_run is None:
        return
    if not isinstance(fusion_run, HazardMemoryFusionRun):
        raise TypeError(
            "fusion_run must be a HazardMemoryFusionRun or None."
        )
    if fusion_run.source_cross_attention_run is not retrieval_run:
        raise ValueError(
            "fusion_run must retain the exact supplied retrieval_run object."
        )


# =============================================================================
# Retrieval computation
# =============================================================================


def compute_hazard_cross_attention_diagnostics(
    module: HazardCrossAttention,
    run: HazardCrossAttentionRun,
    *,
    near_one_hot_threshold: float = (
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD
    ),
) -> HazardCrossAttentionDiagnostics:
    """Compute detached retrieval diagnostics without rerunning retrieval."""

    validate_hazard_cross_attention_diagnostics_compatibility(
        module,
        run,
    )
    threshold = _validate_threshold(
        near_one_hot_threshold
    )

    metadata = run.execution_metadata
    source_memory = run.source_urban_memory
    source_sequence = run.source_sequence
    timestep_mask = source_sequence.timestep_mask

    weights = run.attention_weights.detach()
    retrieved = run.retrieved_context.detach()
    node_query = run.node_hazard_query.detach()
    encoded = source_sequence.encoded_sequence.detach()
    lengths = metadata.history_lengths.detach()

    nonempty = lengths > 0
    zero_history = ~nonempty

    minimum_valid_length = int(lengths.min().item())
    mean_valid_length = float(
        lengths.to(dtype=torch.float64).mean().item()
    )
    maximum_valid_length = int(lengths.max().item())
    valid_timestep_count = int(lengths.sum().item())

    nonfinite_weight_count = _nonfinite_count(weights)
    nonfinite_retrieved_count = _nonfinite_count(retrieved)

    expanded_mask = timestep_mask.unsqueeze(1).expand_as(weights)
    maximum_invalid_mass = _maximum_absolute_value(
        weights[~expanded_mask]
    )

    row_mass = weights.sum(dim=-1)
    maximum_row_error = (
        0.0
        if not bool(nonempty.any().item())
        else float(
            (row_mass[nonempty] - 1.0).abs().max().item()
        )
    )

    maximum_zero_weight = _maximum_absolute_value(
        weights[zero_history]
    )
    maximum_zero_retrieved = _maximum_absolute_value(
        retrieved[zero_history]
    )

    (
        mean_retrieved_norm,
        maximum_retrieved_norm,
    ) = _mean_and_maximum_norm(retrieved)

    mean_nonempty_retrieved_norm = _mean_norm_over_selected_rows(
        retrieved,
        nonempty,
    )

    (
        mean_query_norm,
        maximum_query_norm,
    ) = _mean_and_maximum_norm(node_query)

    valid_encoded = encoded[timestep_mask]
    if valid_encoded.numel() == 0:
        mean_valid_encoded_norm = None
        maximum_valid_encoded_norm = 0.0
    else:
        valid_encoded_norms = torch.linalg.vector_norm(
            valid_encoded,
            ord=2,
            dim=-1,
        )
        mean_valid_encoded_norm = float(
            valid_encoded_norms.mean().item()
        )
        maximum_valid_encoded_norm = float(
            valid_encoded_norms.max().item()
        )

    (
        valid_row_count,
        mean_entropy,
        mean_normalized_entropy,
        mean_maximum_weight,
        near_one_hot_fraction,
        entropy_by_head,
        maximum_by_head,
    ) = _weight_concentration(
        weights,
        timestep_mask,
        near_one_hot_threshold=threshold,
    )

    parameter_count, trainable_parameter_count = count_module_parameters(
        module
    )

    # Public runs intentionally do not retain scores. The score function and
    # kernel validate complete score finiteness before normalization whenever
    # scoring executes; the all-zero path skips scoring entirely.
    nonfinite_score_count = 0

    return HazardCrossAttentionDiagnostics(
        execution_path=metadata.execution_path,
        training=metadata.training,
        query_alignment_scope=metadata.query_alignment_scope.value,
        source_padding_direction=metadata.source_padding_direction.value,
        retrieval_kind=metadata.retrieval_kind.value,
        score_kind=metadata.score_kind.value,
        head_reduction=metadata.head_reduction.value,
        zero_history_policy=metadata.zero_history_policy.value,
        node_count=run.node_count,
        graph_count=run.graph_count,
        storage_sequence_length=run.storage_sequence_length,
        query_dim=run.query_dim,
        sequence_dim=run.sequence_dim,
        key_dim=metadata.key_dim,
        value_dim=metadata.value_dim,
        key_head_dim=metadata.key_head_dim,
        value_head_dim=metadata.value_head_dim,
        num_heads=run.num_heads,
        output_dim=run.output_dim,
        nonempty_node_count=metadata.nonempty_node_count,
        zero_history_node_count=metadata.zero_history_node_count,
        minimum_valid_length=minimum_valid_length,
        mean_valid_length=mean_valid_length,
        maximum_valid_length=maximum_valid_length,
        valid_timestep_count=valid_timestep_count,
        generic_pooling_present=(
            source_memory.temporal_pooling is not None
        ),
        generic_pooling_consumed=False,
        query_projection_executed=metadata.query_projection_executed,
        key_projection_executed=metadata.key_projection_executed,
        value_projection_executed=metadata.value_projection_executed,
        scoring_executed=metadata.scoring_executed,
        normalization_executed=metadata.normalization_executed,
        aggregation_executed=metadata.aggregation_executed,
        output_projection_executed=metadata.output_projection_executed,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
        parameter_snapshot_available=(
            run.parameter_snapshot_fingerprint is not None
        ),
        scores_retained=False,
        nonfinite_score_count=nonfinite_score_count,
        nonfinite_weight_count=nonfinite_weight_count,
        nonfinite_retrieved_context_count=nonfinite_retrieved_count,
        maximum_invalid_timestep_mass=maximum_invalid_mass,
        maximum_row_normalization_error=maximum_row_error,
        maximum_zero_history_weight_magnitude=maximum_zero_weight,
        maximum_zero_history_retrieved_context_magnitude=(
            maximum_zero_retrieved
        ),
        mean_retrieved_context_norm=mean_retrieved_norm,
        maximum_retrieved_context_norm=maximum_retrieved_norm,
        mean_nonempty_retrieved_context_norm=(
            mean_nonempty_retrieved_norm
        ),
        mean_node_hazard_query_norm=mean_query_norm,
        maximum_node_hazard_query_norm=maximum_query_norm,
        mean_valid_encoded_state_norm=mean_valid_encoded_norm,
        maximum_valid_encoded_state_norm=maximum_valid_encoded_norm,
        valid_node_head_row_count=valid_row_count,
        mean_attention_entropy=mean_entropy,
        mean_normalized_attention_entropy=mean_normalized_entropy,
        mean_maximum_attention_weight=mean_maximum_weight,
        near_one_hot_fraction=near_one_hot_fraction,
        near_one_hot_threshold=threshold,
        mean_attention_entropy_by_head=entropy_by_head,
        mean_maximum_attention_weight_by_head=maximum_by_head,
        architecture_fingerprint=run.architecture_fingerprint,
        computation_lineage_fingerprint=(
            run.computation_lineage_fingerprint
        ),
        run_lineage_fingerprint=run.lineage_fingerprint(),
        source_sequence_lineage_fingerprint=(
            run.source_sequence.lineage_fingerprint()
        ),
        query_lineage_fingerprint=(
            run.source_hazard_query.lineage_fingerprint
        ),
        query_alignment_fingerprint=(
            run.public_output.query_alignment_fingerprint
        ),
    )


# =============================================================================
# Fusion computation
# =============================================================================


def compute_hazard_memory_fusion_diagnostics(
    module: HazardMemoryFusion,
    run: HazardMemoryFusionRun,
) -> HazardMemoryFusionDiagnostics:
    """Compute detached fusion diagnostics without rerunning fusion."""

    validate_hazard_memory_fusion_diagnostics_compatibility(
        module,
        run,
    )

    metadata = run.execution_metadata
    retrieval_run = run.source_cross_attention_run

    retrieved = run.retrieved_context.detach()
    fused = run.fused_memory.detach()
    delta = fused - retrieved

    zero_indices = (
        retrieval_run.execution_metadata.zero_history_node_indices
    )
    zero_history = torch.zeros(
        run.node_count,
        dtype=torch.bool,
        device=run.device,
    )
    if zero_indices.numel() > 0:
        zero_history[zero_indices] = True

    component_names = tuple(
        sorted(run.public_output.fusion_components)
    )
    projected_component = run.public_output.fusion_components.get(
        "projected_hazard_query"
    )

    projected_available = projected_component is not None
    projected_nonfinite_count: int | None = None
    mean_projected_norm: float | None = None
    maximum_projected_norm: float | None = None

    if projected_component is not None:
        projected_detached = projected_component.detach()
        projected_nonfinite_count = _nonfinite_count(
            projected_detached
        )
        (
            mean_projected_norm,
            maximum_projected_norm,
        ) = _mean_and_maximum_norm(
            projected_detached
        )

    (
        mean_retrieved_norm,
        maximum_retrieved_norm,
    ) = _mean_and_maximum_norm(retrieved)
    (
        mean_fused_norm,
        maximum_fused_norm,
    ) = _mean_and_maximum_norm(fused)
    (
        mean_delta_norm,
        maximum_delta_norm,
    ) = _mean_and_maximum_norm(delta)

    parameter_count, trainable_parameter_count = count_module_parameters(
        module
    )

    return HazardMemoryFusionDiagnostics(
        execution_path=metadata.execution_path,
        fusion_policy=metadata.fusion_policy.value,
        training=metadata.training,
        node_count=run.node_count,
        query_dim=run.query_dim,
        retrieval_dim=run.retrieval_dim,
        output_dim=run.output_dim,
        zero_history_node_count=metadata.zero_history_node_count,
        fusion_executed=metadata.fusion_executed,
        query_projection_executed=(
            metadata.query_projection_executed
        ),
        residual_addition_executed=(
            metadata.residual_addition_executed
        ),
        preserve_components_for_diagnostics=(
            metadata.preserve_components_for_diagnostics
        ),
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
        parameter_snapshot_available=(
            run.parameter_snapshot_fingerprint is not None
        ),
        retained_component_count=len(component_names),
        retained_component_names=component_names,
        projected_hazard_query_component_available=(
            projected_available
        ),
        retrieved_context_identity_reused=(
            run.fused_memory is run.retrieved_context
        ),
        source_cross_attention_run_identity_preserved=(
            run.source_cross_attention_run is retrieval_run
        ),
        nonfinite_retrieved_context_count=_nonfinite_count(retrieved),
        nonfinite_fused_memory_count=_nonfinite_count(fused),
        nonfinite_fusion_delta_count=_nonfinite_count(delta),
        nonfinite_projected_hazard_query_component_count=(
            projected_nonfinite_count
        ),
        mean_retrieved_context_norm=mean_retrieved_norm,
        maximum_retrieved_context_norm=maximum_retrieved_norm,
        mean_fused_memory_norm=mean_fused_norm,
        maximum_fused_memory_norm=maximum_fused_norm,
        mean_fusion_delta_norm=mean_delta_norm,
        maximum_fusion_delta_norm=maximum_delta_norm,
        mean_projected_hazard_query_component_norm=(
            mean_projected_norm
        ),
        maximum_projected_hazard_query_component_norm=(
            maximum_projected_norm
        ),
        maximum_zero_history_retrieved_context_magnitude=(
            _maximum_absolute_value(retrieved[zero_history])
        ),
        maximum_zero_history_fused_memory_magnitude=(
            _maximum_absolute_value(fused[zero_history])
        ),
        maximum_zero_history_fusion_delta_magnitude=(
            _maximum_absolute_value(delta[zero_history])
        ),
        retrieval_architecture_fingerprint=(
            retrieval_run.architecture_fingerprint
        ),
        retrieval_run_lineage_fingerprint=(
            retrieval_run.lineage_fingerprint()
        ),
        architecture_fingerprint=run.architecture_fingerprint,
        computation_lineage_fingerprint=(
            run.computation_lineage_fingerprint
        ),
        run_lineage_fingerprint=run.lineage_fingerprint(),
    )


# =============================================================================
# Combined computation
# =============================================================================


def compute_hazard_conditioned_memory_diagnostics(
    retrieval_module: HazardCrossAttention,
    retrieval_run: HazardCrossAttentionRun,
    *,
    fusion_module: HazardMemoryFusion | None = None,
    fusion_run: HazardMemoryFusionRun | None = None,
    near_one_hot_threshold: float = (
        HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD
    ),
) -> HazardConditionedMemoryDiagnostics:
    """Compute one retrieval diagnostic and optional matching fusion diagnostic."""

    if (fusion_module is None) != (fusion_run is None):
        raise ValueError(
            "fusion_module and fusion_run must either both be supplied or both be None."
        )

    validate_hazard_conditioned_memory_diagnostics_compatibility(
        retrieval_run,
        fusion_run,
    )

    retrieval = compute_hazard_cross_attention_diagnostics(
        retrieval_module,
        retrieval_run,
        near_one_hot_threshold=near_one_hot_threshold,
    )

    fusion = (
        None
        if fusion_module is None or fusion_run is None
        else compute_hazard_memory_fusion_diagnostics(
            fusion_module,
            fusion_run,
        )
    )

    return HazardConditionedMemoryDiagnostics(
        retrieval=retrieval,
        fusion=fusion,
    )


# =============================================================================
# Aliases
# =============================================================================


HazardCrossAttentionDiagnosticReport = HazardCrossAttentionDiagnostics
HazardMemoryFusionDiagnosticReport = HazardMemoryFusionDiagnostics
HazardConditionedMemoryDiagnosticReport = HazardConditionedMemoryDiagnostics

collect_hazard_cross_attention_diagnostics = (
    compute_hazard_cross_attention_diagnostics
)
diagnose_hazard_cross_attention = (
    compute_hazard_cross_attention_diagnostics
)
diagnose_hazard_cross_attention_run = (
    compute_hazard_cross_attention_diagnostics
)

collect_hazard_memory_fusion_diagnostics = (
    compute_hazard_memory_fusion_diagnostics
)
diagnose_hazard_memory_fusion = (
    compute_hazard_memory_fusion_diagnostics
)
diagnose_hazard_memory_fusion_run = (
    compute_hazard_memory_fusion_diagnostics
)

collect_hazard_conditioned_memory_diagnostics = (
    compute_hazard_conditioned_memory_diagnostics
)
diagnose_hazard_conditioned_memory = (
    compute_hazard_conditioned_memory_diagnostics
)

validate_retrieval_diagnostics_compatibility = (
    validate_hazard_cross_attention_diagnostics_compatibility
)
validate_fusion_diagnostics_compatibility = (
    validate_hazard_memory_fusion_diagnostics_compatibility
)
validate_diagnostics_compatibility = (
    validate_hazard_cross_attention_diagnostics_compatibility
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_CONDITIONED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_TENSOR_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCORE_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_GENERIC_POOLING_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ZERO_HISTORY_POLICY",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_DELTA_POLICY",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPONENT_POLICY",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_RETRIEVED_ONLY_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",

    # Immutable records.
    "HazardCrossAttentionDiagnostics",
    "HazardCrossAttentionDiagnosticReport",
    "HazardMemoryFusionDiagnostics",
    "HazardMemoryFusionDiagnosticReport",
    "HazardConditionedMemoryDiagnostics",
    "HazardConditionedMemoryDiagnosticReport",

    # Compatibility.
    "validate_hazard_cross_attention_diagnostics_compatibility",
    "validate_hazard_memory_fusion_diagnostics_compatibility",
    "validate_hazard_conditioned_memory_diagnostics_compatibility",
    "validate_retrieval_diagnostics_compatibility",
    "validate_fusion_diagnostics_compatibility",
    "validate_diagnostics_compatibility",

    # Computation.
    "compute_hazard_cross_attention_diagnostics",
    "compute_hazard_memory_fusion_diagnostics",
    "compute_hazard_conditioned_memory_diagnostics",

    # Public aliases.
    "collect_hazard_cross_attention_diagnostics",
    "diagnose_hazard_cross_attention",
    "diagnose_hazard_cross_attention_run",
    "collect_hazard_memory_fusion_diagnostics",
    "diagnose_hazard_memory_fusion",
    "diagnose_hazard_memory_fusion_run",
    "collect_hazard_conditioned_memory_diagnostics",
    "diagnose_hazard_conditioned_memory",
)
