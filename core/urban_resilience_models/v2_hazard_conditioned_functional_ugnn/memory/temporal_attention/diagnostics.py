"""
Detached diagnostics for completed Phase 8 temporal-attention runs.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    diagnostics.py

The diagnostic boundary is intentionally post hoc:

    TemporalAttentionPooler + TemporalAttentionRun
        -> TemporalAttentionDiagnostics

The module never reruns the pooler and never reconstructs temporal scores.
It consumes the completed run, its source-aligned pooling weights, public
pooled output, and immutable execution metadata.

Diagnostics are tensor-free and detached. They describe numerical integrity
and model-assigned temporal concentration. They are not causal explanations,
feature importance, calibrated uncertainty, or mechanistic evidence.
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
    temporal_attention_architecture_fingerprint,
)
from .schemas import (
    TemporalAttentionExecutionPath,
    TemporalAttentionRun,
)
from .temporal_attention import (
    TEMPORAL_ATTENTION_IMPLEMENTATION_VERSION,
    TemporalAttentionPooler,
)


# =============================================================================
# Identity and frozen policies
# =============================================================================


TEMPORAL_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION: Final[str] = "0.1"
TEMPORAL_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_DIAGNOSTICS_SCORE_FINITE_POLICY: Final[str] = (
    "successful_executed_score_stage_guarantees_zero_nonfinite_scores"
)
TEMPORAL_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY: Final[str] = (
    "consume_public_source_aligned_normalized_pooling_weights"
)
TEMPORAL_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY: Final[str] = (
    "shannon_entropy_over_valid_temporal_positions"
)
TEMPORAL_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY: Final[str] = (
    "entropy_divided_by_log_valid_length_with_singleton_zero"
)
TEMPORAL_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD: Final[float] = 0.99
TEMPORAL_ATTENTION_DIAGNOSTICS_PER_HEAD_POLICY: Final[str] = (
    "detached_python_tuple_means_over_nonempty_nodes"
)
TEMPORAL_ATTENTION_DIAGNOSTICS_OUTPUT_NORM_POLICY: Final[str] = (
    "euclidean_norm_per_node_pooled_output"
)
TEMPORAL_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY: Final[str] = (
    "concentration_means_are_none"
)
TEMPORAL_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY: Final[str] = (
    "current_module_counts_without_parameter_value_equality"
)
TEMPORAL_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "normalized_temporal_pooling_concentration_not_causal_importance"
)


# =============================================================================
# Helpers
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
    _require_nonnegative_int(
        name,
        value,
    )
    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
        )


def _require_finite_optional(
    name: str,
    value: float | None,
    *,
    nonnegative: bool = False,
    unit_interval: bool = False,
) -> None:
    if value is None:
        return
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
            f"{name} must be numeric or None."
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
    if nonnegative and converted < 0.0:
        raise ValueError(
            f"{name} must be nonnegative."
        )
    if unit_interval and not (
        0.0 <= converted <= 1.0 + 1e-7
    ):
        raise ValueError(
            f"{name} must lie in [0, 1]."
        )


def _tuple_to_list(
    values: tuple[float | None, ...],
) -> list[float | None]:
    return [
        (
            None
            if value is None
            else float(
                value
            )
        )
        for value in values
    ]


def _assert_tensor_free(
    value: Any,
) -> None:
    if isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            "Temporal-attention diagnostics must not retain tensors."
        )
    if isinstance(
        value,
        dict,
    ):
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


# =============================================================================
# Immutable diagnostic record
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TemporalAttentionDiagnostics:
    """Tensor-free summary of one completed temporal-attention run."""

    score_mode: str
    execution_path: TemporalAttentionExecutionPath | str
    training: bool

    num_nodes: int
    num_attention_heads: int
    storage_sequence_length: int
    sequence_dim: int
    output_dim: int

    num_nonempty_nodes: int
    num_zero_history_nodes: int
    minimum_valid_length: int
    mean_valid_length: float
    maximum_valid_length: int
    valid_timestep_count: int

    feature_observation_mask_available: bool
    all_features_missing_valid_timestep_count: int

    parameter_count: int
    trainable_parameter_count: int

    nonfinite_score_count: int
    nonfinite_weight_count: int
    nonfinite_pooled_output_count: int

    maximum_invalid_timestep_mass: float
    maximum_row_normalization_error: float
    maximum_zero_history_output_magnitude: float

    mean_pooled_output_norm: float
    maximum_pooled_output_norm: float

    valid_node_head_row_count: int
    mean_entropy: float | None
    mean_normalized_entropy: float | None
    mean_maximum_weight: float | None
    near_one_hot_fraction: float | None
    near_one_hot_threshold: float

    mean_entropy_by_head: tuple[float | None, ...]
    mean_maximum_weight_by_head: tuple[float | None, ...]
    mean_pooled_state_norm_by_head: tuple[float | None, ...]

    architecture_fingerprint: str
    run_lineage_fingerprint: str

    schema_version: str = TEMPORAL_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION
    implementation_version: str = (
        TEMPORAL_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION
    )
    pooler_implementation_version: str = (
        TEMPORAL_ATTENTION_IMPLEMENTATION_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        execution_path = TemporalAttentionExecutionPath(
            self.execution_path
        )
        object.__setattr__(
            self,
            "execution_path",
            execution_path,
        )

        if not isinstance(
            self.score_mode,
            str,
        ) or not self.score_mode:
            raise ValueError(
                "score_mode must be a nonempty string."
            )
        if not isinstance(
            self.training,
            bool,
        ):
            raise TypeError(
                "training must be Boolean."
            )

        for name in (
            "num_nodes",
            "num_attention_heads",
            "storage_sequence_length",
            "sequence_dim",
            "output_dim",
        ):
            _require_positive_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "num_nonempty_nodes",
            "num_zero_history_nodes",
            "minimum_valid_length",
            "maximum_valid_length",
            "valid_timestep_count",
            "all_features_missing_valid_timestep_count",
            "parameter_count",
            "trainable_parameter_count",
            "nonfinite_score_count",
            "nonfinite_weight_count",
            "nonfinite_pooled_output_count",
            "valid_node_head_row_count",
        ):
            _require_nonnegative_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        if (
            self.num_nonempty_nodes
            + self.num_zero_history_nodes
            != self.num_nodes
        ):
            raise ValueError(
                "Nonempty and zero-history node counts must partition nodes."
            )

        if (
            isinstance(
                self.mean_valid_length,
                bool,
            )
            or not isinstance(
                self.mean_valid_length,
                (
                    int,
                    float,
                ),
            )
            or not math.isfinite(
                float(
                    self.mean_valid_length
                )
            )
            or self.mean_valid_length < 0.0
        ):
            raise ValueError(
                "mean_valid_length must be finite and nonnegative."
            )

        if not isinstance(
            self.feature_observation_mask_available,
            bool,
        ):
            raise TypeError(
                "feature_observation_mask_available must be Boolean."
            )

        for name in (
            "maximum_invalid_timestep_mass",
            "maximum_row_normalization_error",
            "maximum_zero_history_output_magnitude",
            "mean_pooled_output_norm",
            "maximum_pooled_output_norm",
        ):
            _require_finite_optional(
                name,
                float(
                    getattr(
                        self,
                        name,
                    )
                ),
                nonnegative=True,
            )

        _require_finite_optional(
            "mean_entropy",
            self.mean_entropy,
            nonnegative=True,
        )
        _require_finite_optional(
            "mean_normalized_entropy",
            self.mean_normalized_entropy,
            unit_interval=True,
        )
        _require_finite_optional(
            "mean_maximum_weight",
            self.mean_maximum_weight,
            unit_interval=True,
        )
        _require_finite_optional(
            "near_one_hot_fraction",
            self.near_one_hot_fraction,
            unit_interval=True,
        )
        _require_finite_optional(
            "near_one_hot_threshold",
            self.near_one_hot_threshold,
            unit_interval=True,
        )

        for name in (
            "mean_entropy_by_head",
            "mean_maximum_weight_by_head",
            "mean_pooled_state_norm_by_head",
        ):
            values = getattr(
                self,
                name,
            )
            if not isinstance(
                values,
                tuple,
            ):
                raise TypeError(
                    f"{name} must be a tuple."
                )
            if len(
                values
            ) != self.num_attention_heads:
                raise ValueError(
                    f"{name} must have one entry per head."
                )
            for value in values:
                _require_finite_optional(
                    name,
                    value,
                    nonnegative=True,
                )

        if self.valid_node_head_row_count == 0:
            for value in (
                self.mean_entropy,
                self.mean_normalized_entropy,
                self.mean_maximum_weight,
                self.near_one_hot_fraction,
            ):
                if value is not None:
                    raise ValueError(
                        "Concentration means must be None when no valid "
                        "node-head rows exist."
                    )

        for name in (
            "architecture_fingerprint",
            "run_lineage_fingerprint",
            "schema_version",
            "implementation_version",
            "pooler_implementation_version",
        ):
            value = getattr(
                self,
                name,
            )
            if not isinstance(
                value,
                str,
            ) or not value:
                raise ValueError(
                    f"{name} must be a nonempty string."
                )

        _assert_tensor_free(
            self.semantic_dict()
        )

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "score_mode": self.score_mode,
            "execution_path": self.execution_path.value,
            "training": self.training,
            "num_nodes": self.num_nodes,
            "num_attention_heads": self.num_attention_heads,
            "storage_sequence_length": self.storage_sequence_length,
            "sequence_dim": self.sequence_dim,
            "output_dim": self.output_dim,
            "num_nonempty_nodes": self.num_nonempty_nodes,
            "num_zero_history_nodes": self.num_zero_history_nodes,
            "minimum_valid_length": self.minimum_valid_length,
            "mean_valid_length": float(
                self.mean_valid_length
            ),
            "maximum_valid_length": self.maximum_valid_length,
            "valid_timestep_count": self.valid_timestep_count,
            "feature_observation_mask_available": (
                self.feature_observation_mask_available
            ),
            "all_features_missing_valid_timestep_count": (
                self.all_features_missing_valid_timestep_count
            ),
            "parameter_count": self.parameter_count,
            "trainable_parameter_count": self.trainable_parameter_count,
            "nonfinite_score_count": self.nonfinite_score_count,
            "nonfinite_weight_count": self.nonfinite_weight_count,
            "nonfinite_pooled_output_count": (
                self.nonfinite_pooled_output_count
            ),
            "maximum_invalid_timestep_mass": float(
                self.maximum_invalid_timestep_mass
            ),
            "maximum_row_normalization_error": float(
                self.maximum_row_normalization_error
            ),
            "maximum_zero_history_output_magnitude": float(
                self.maximum_zero_history_output_magnitude
            ),
            "mean_pooled_output_norm": float(
                self.mean_pooled_output_norm
            ),
            "maximum_pooled_output_norm": float(
                self.maximum_pooled_output_norm
            ),
            "valid_node_head_row_count": (
                self.valid_node_head_row_count
            ),
            "mean_entropy": self.mean_entropy,
            "mean_normalized_entropy": self.mean_normalized_entropy,
            "mean_maximum_weight": self.mean_maximum_weight,
            "near_one_hot_fraction": self.near_one_hot_fraction,
            "near_one_hot_threshold": float(
                self.near_one_hot_threshold
            ),
            "mean_entropy_by_head": _tuple_to_list(
                self.mean_entropy_by_head
            ),
            "mean_maximum_weight_by_head": _tuple_to_list(
                self.mean_maximum_weight_by_head
            ),
            "mean_pooled_state_norm_by_head": _tuple_to_list(
                self.mean_pooled_state_norm_by_head
            ),
            "architecture_fingerprint": self.architecture_fingerprint,
            "run_lineage_fingerprint": self.run_lineage_fingerprint,
            "schema_version": self.schema_version,
            "implementation_version": self.implementation_version,
            "pooler_implementation_version": (
                self.pooler_implementation_version
            ),
        }

    def fingerprint(
        self,
    ) -> str:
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
# Compatibility
# =============================================================================


def validate_temporal_attention_diagnostics_compatibility(
    module: TemporalAttentionPooler,
    run: TemporalAttentionRun,
) -> None:
    """
    Validate architecture and execution compatibility without comparing
    current parameter values with historical run parameters.
    """

    if not isinstance(
        module,
        TemporalAttentionPooler,
    ):
        raise TypeError(
            "module must be a TemporalAttentionPooler."
        )
    if not isinstance(
        run,
        TemporalAttentionRun,
    ):
        raise TypeError(
            "run must be a TemporalAttentionRun."
        )

    expected_architecture = temporal_attention_architecture_fingerprint(
        module.config
    )

    if run.architecture_fingerprint != expected_architecture:
        raise ValueError(
            "The run architecture is incompatible with the supplied "
            "temporal-attention module."
        )

    if run.sequence_dim != module.sequence_dim:
        raise ValueError(
            "Run sequence dimension does not match the module."
        )
    if run.num_heads != module.num_heads:
        raise ValueError(
            "Run head count does not match the module."
        )
    if run.output_dim != module.output_dim:
        raise ValueError(
            "Run output dimension does not match the module."
        )
    if run.score_mode != module.score_mode:
        raise ValueError(
            "Run score mode does not match the module."
        )
    if run.head_reduction != module.head_reduction_kind:
        raise ValueError(
            "Run head reduction does not match the module."
        )


# =============================================================================
# Computation
# =============================================================================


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
    num_heads = int(
        weights.shape[
            1
        ]
    )
    valid_lengths = timestep_mask.sum(
        dim=-1
    )
    nonempty = valid_lengths > 0

    if not bool(
        nonempty.any().item()
    ):
        empty = tuple(
            None
            for _ in range(
                num_heads
            )
        )
        return (
            0,
            None,
            None,
            None,
            None,
            empty,
            empty,
        )

    entropy_rows: list[torch.Tensor] = []
    normalized_rows: list[torch.Tensor] = []
    max_rows: list[torch.Tensor] = []

    entropy_by_head: list[float | None] = []
    max_by_head: list[float | None] = []

    detached = weights.detach()

    for head_index in range(
        num_heads
    ):
        head_entropy: list[torch.Tensor] = []
        head_maximum: list[torch.Tensor] = []

        for node_index in torch.nonzero(
            nonempty,
            as_tuple=False,
        ).flatten().tolist():
            valid = timestep_mask[
                node_index
            ]
            row = detached[
                node_index,
                head_index,
                valid,
            ]
            positive = row > 0
            entropy = -(
                row[
                    positive
                ]
                * torch.log(
                    row[
                        positive
                    ]
                )
            ).sum()
            length = int(
                valid_lengths[
                    node_index
                ].item()
            )
            normalized = (
                torch.zeros_like(
                    entropy
                )
                if length == 1
                else entropy / math.log(
                    float(
                        length
                    )
                )
            )
            maximum = row.max()

            entropy_rows.append(
                entropy
            )
            normalized_rows.append(
                normalized
            )
            max_rows.append(
                maximum
            )
            head_entropy.append(
                entropy
            )
            head_maximum.append(
                maximum
            )

        entropy_by_head.append(
            float(
                torch.stack(
                    head_entropy
                ).mean().item()
            )
        )
        max_by_head.append(
            float(
                torch.stack(
                    head_maximum
                ).mean().item()
            )
        )

    entropy_tensor = torch.stack(
        entropy_rows
    )
    normalized_tensor = torch.stack(
        normalized_rows
    )
    maximum_tensor = torch.stack(
        max_rows
    )

    return (
        int(
            entropy_tensor.numel()
        ),
        float(
            entropy_tensor.mean().item()
        ),
        float(
            normalized_tensor.mean().item()
        ),
        float(
            maximum_tensor.mean().item()
        ),
        float(
            (
                maximum_tensor
                >= near_one_hot_threshold
            ).to(
                dtype=torch.float64
            ).mean().item()
        ),
        tuple(
            entropy_by_head
        ),
        tuple(
            max_by_head
        ),
    )


def compute_temporal_attention_diagnostics(
    module: TemporalAttentionPooler,
    run: TemporalAttentionRun,
    *,
    near_one_hot_threshold: float = (
        TEMPORAL_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD
    ),
) -> TemporalAttentionDiagnostics:
    """Compute detached diagnostics without rerunning the module."""

    validate_temporal_attention_diagnostics_compatibility(
        module,
        run,
    )

    if (
        isinstance(
            near_one_hot_threshold,
            bool,
        )
        or not isinstance(
            near_one_hot_threshold,
            (
                int,
                float,
            ),
        )
        or not math.isfinite(
            float(
                near_one_hot_threshold
            )
        )
        or not (
            0.0
            < float(
                near_one_hot_threshold
            )
            <= 1.0
        )
    ):
        raise ValueError(
            "near_one_hot_threshold must be finite and lie in (0, 1]."
        )

    threshold = float(
        near_one_hot_threshold
    )

    metadata = run.execution_metadata
    source = run.source_encoding
    history = source.source_history
    timestep_mask = source.timestep_mask

    weights = run.pooling_weights.detach()
    pooled = run.pooled_memory.detach()

    lengths = metadata.history_lengths.detach()
    nonempty = lengths > 0
    zero_history = ~nonempty

    minimum_length = int(
        lengths.min().item()
    )
    mean_length = float(
        lengths.to(
            dtype=torch.float64
        ).mean().item()
    )
    maximum_length = int(
        lengths.max().item()
    )
    valid_timestep_count = int(
        lengths.sum().item()
    )

    observed = history.feature_observed_mask
    observed_available = observed is not None
    all_missing_count = 0

    if observed is not None:
        all_missing_valid = (
            timestep_mask
            & ~observed.any(
                dim=-1
            )
        )
        all_missing_count = int(
            all_missing_valid.sum().item()
        )

    nonfinite_weight_count = int(
        (~torch.isfinite(
            weights
        )).sum().item()
    )
    nonfinite_output_count = int(
        (~torch.isfinite(
            pooled
        )).sum().item()
    )

    expanded_mask = timestep_mask.unsqueeze(
        1
    ).expand_as(
        weights
    )
    invalid_weights = weights[
        ~expanded_mask
    ]
    maximum_invalid_mass = (
        0.0
        if invalid_weights.numel() == 0
        else float(
            invalid_weights.abs().max().item()
        )
    )

    row_mass = weights.sum(
        dim=-1
    )
    maximum_row_error = (
        0.0
        if not bool(
            nonempty.any().item()
        )
        else float(
            (
                row_mass[
                    nonempty
                ]
                - 1.0
            ).abs().max().item()
        )
    )

    zero_outputs = pooled[
        zero_history
    ]
    maximum_zero_output = (
        0.0
        if zero_outputs.numel() == 0
        else float(
            zero_outputs.abs().max().item()
        )
    )

    pooled_norms = torch.linalg.vector_norm(
        pooled,
        ord=2,
        dim=-1,
    )
    mean_pooled_norm = float(
        pooled_norms.mean().item()
    )
    maximum_pooled_norm = float(
        pooled_norms.max().item()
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

    per_head_states = torch.einsum(
        "nat,nth->nah",
        weights,
        source.encoded_sequence.detach(),
    )
    per_head_norms = torch.linalg.vector_norm(
        per_head_states,
        ord=2,
        dim=-1,
    )

    if bool(
        nonempty.any().item()
    ):
        pooled_norm_by_head = tuple(
            float(
                per_head_norms[
                    nonempty,
                    head_index,
                ].mean().item()
            )
            for head_index in range(
                run.num_heads
            )
        )
    else:
        pooled_norm_by_head = tuple(
            None
            for _ in range(
                run.num_heads
            )
        )

    parameter_count, trainable_parameter_count = count_module_parameters(
        module
    )

    # Score functions validate complete score finiteness whenever scoring
    # executes. All-zero runs skip scoring and therefore also have zero
    # observed nonfinite score values.
    nonfinite_score_count = 0

    return TemporalAttentionDiagnostics(
        score_mode=run.score_mode.value,
        execution_path=run.execution_path,
        training=metadata.training,
        num_nodes=run.node_count,
        num_attention_heads=run.num_heads,
        storage_sequence_length=run.sequence_length,
        sequence_dim=run.sequence_dim,
        output_dim=run.output_dim,
        num_nonempty_nodes=metadata.nonempty_node_count,
        num_zero_history_nodes=metadata.zero_history_node_count,
        minimum_valid_length=minimum_length,
        mean_valid_length=mean_length,
        maximum_valid_length=maximum_length,
        valid_timestep_count=valid_timestep_count,
        feature_observation_mask_available=observed_available,
        all_features_missing_valid_timestep_count=all_missing_count,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
        nonfinite_score_count=nonfinite_score_count,
        nonfinite_weight_count=nonfinite_weight_count,
        nonfinite_pooled_output_count=nonfinite_output_count,
        maximum_invalid_timestep_mass=maximum_invalid_mass,
        maximum_row_normalization_error=maximum_row_error,
        maximum_zero_history_output_magnitude=maximum_zero_output,
        mean_pooled_output_norm=mean_pooled_norm,
        maximum_pooled_output_norm=maximum_pooled_norm,
        valid_node_head_row_count=valid_row_count,
        mean_entropy=mean_entropy,
        mean_normalized_entropy=mean_normalized_entropy,
        mean_maximum_weight=mean_maximum_weight,
        near_one_hot_fraction=near_one_hot_fraction,
        near_one_hot_threshold=threshold,
        mean_entropy_by_head=entropy_by_head,
        mean_maximum_weight_by_head=maximum_by_head,
        mean_pooled_state_norm_by_head=pooled_norm_by_head,
        architecture_fingerprint=run.architecture_fingerprint,
        run_lineage_fingerprint=run.lineage_fingerprint(),
    )


# =============================================================================
# Aliases
# =============================================================================


TemporalAttentionDiagnosticReport = TemporalAttentionDiagnostics

compute_temporal_attention_pooling_diagnostics = (
    compute_temporal_attention_diagnostics
)
diagnose_temporal_attention_run = compute_temporal_attention_diagnostics
diagnose_temporal_attention = compute_temporal_attention_diagnostics
validate_diagnostics_compatibility = (
    validate_temporal_attention_diagnostics_compatibility
)


__all__ = (
    "TEMPORAL_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_SCORE_FINITE_POLICY",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_PER_HEAD_POLICY",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_OUTPUT_NORM_POLICY",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY",
    "TEMPORAL_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",
    "TemporalAttentionDiagnostics",
    "TemporalAttentionDiagnosticReport",
    "validate_temporal_attention_diagnostics_compatibility",
    "compute_temporal_attention_diagnostics",
    "compute_temporal_attention_pooling_diagnostics",
    "diagnose_temporal_attention_run",
    "diagnose_temporal_attention",
    "validate_diagnostics_compatibility",
)
