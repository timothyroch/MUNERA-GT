"""
Detached diagnostics for completed Phase 9 urban-memory outputs.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                urban_memory_encoder/
                    diagnostics.py

Diagnostic boundary
-------------------
Diagnostics consume an already completed public output:

    UrbanMemory
        or
    UrbanMemoryAssemblyRun
        -> UrbanMemoryDiagnostics

The sequence encoder, temporal pooler, and output assembly are never rerun.
When an ``UrbanMemoryEncoder`` module is supplied, it is used only for
compatibility checks and parameter counts.

The diagnostic report is frozen, detached, tensor-free, and JSON-compatible.
It summarizes:

- exact encoder and pooling identity when a rich assembly run is available;
- sequence, pooling, and assembly structure;
- history-length and missingness statistics;
- sequence-padding and zero-history numerical integrity;
- optional generic-pooling normalization and concentration;
- optional module parameter counts;
- preserved architecture, alignment, and lineage fingerprints.

Boundary
-------------------
These diagnostics describe software execution, numerical integrity, and
model-assigned generic temporal concentration. They are not causal historical
importance, mechanistic memory, feature attribution, calibrated uncertainty,
or proof that the source history is sufficient for an urban decision.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from hashlib import sha256
import json
import math
from typing import Any, Final, Self, TypeAlias

import torch
from torch import nn

from ..schemas.temporal_pooling import (
    TemporalPoolingOutput,
)
from ..schemas.urban_memory import (
    UrbanMemory,
)
from .output_assembly import (
    UrbanMemoryAssemblyRun,
)
from .pooling_policy import (
    expected_schema_pooling_kind,
)
from .urban_memory_encoder import (
    URBAN_MEMORY_ENCODER_IMPLEMENTATION_VERSION,
    UrbanMemoryEncoder,
)


# =============================================================================
# Diagnostic identity and frozen policies
# =============================================================================


URBAN_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION: Final[str] = "0.1"

URBAN_MEMORY_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"

URBAN_MEMORY_DIAGNOSTICS_COMPLETED_OUTPUT_POLICY: Final[str] = (
    "consume_completed_urban_memory_without_rerunning_any_model_stage"
)

URBAN_MEMORY_DIAGNOSTICS_TENSOR_POLICY: Final[str] = (
    "frozen_detached_tensor_free_json_compatible_report"
)

URBAN_MEMORY_DIAGNOSTICS_PARAMETER_POLICY: Final[str] = (
    "optional_current_module_counts_without_parameter_value_comparison"
)

URBAN_MEMORY_DIAGNOSTICS_SEQUENCE_POLICY: Final[str] = (
    "inspect_public_source_aligned_sequence_and_exact_zero_padding"
)

URBAN_MEMORY_DIAGNOSTICS_POOLING_POLICY: Final[str] = (
    "inspect_optional_public_pooling_output_and_source_aligned_weights"
)

URBAN_MEMORY_DIAGNOSTICS_ENTROPY_POLICY: Final[str] = (
    "shannon_entropy_over_valid_temporal_positions"
)

URBAN_MEMORY_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY: Final[str] = (
    "entropy_divided_by_log_valid_length_with_singleton_zero"
)

URBAN_MEMORY_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD: Final[float] = 0.99

URBAN_MEMORY_DIAGNOSTICS_NO_VALID_ROW_POLICY: Final[str] = (
    "concentration_statistics_are_none"
)

URBAN_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "numerical_and_structural_model_diagnostics_not_causal_explanation"
)


# =============================================================================
# Public input alias
# =============================================================================


UrbanMemoryDiagnosticSource: TypeAlias = (
    UrbanMemory
    | UrbanMemoryAssemblyRun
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
        separators=(
            ",",
            ":",
        ),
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
    if not isinstance(
        value,
        str,
    ):
        raise TypeError(
            f"{name} must be a string."
        )

    if not value:
        raise ValueError(
            f"{name} must be nonempty."
        )


def _require_optional_nonempty_string(
    name: str,
    value: str | None,
) -> None:
    if value is None:
        return

    _require_nonempty_string(
        name,
        value,
    )


def _require_nonnegative_int(
    name: str,
    value: int,
) -> None:
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            int,
        )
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


def _require_optional_nonnegative_int(
    name: str,
    value: int | None,
) -> None:
    if value is None:
        return

    _require_nonnegative_int(
        name,
        value,
    )


def _require_optional_positive_int(
    name: str,
    value: int | None,
) -> None:
    if value is None:
        return

    _require_positive_int(
        name,
        value,
    )


def _require_finite_float(
    name: str,
    value: float,
    *,
    nonnegative: bool = False,
) -> None:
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

    if nonnegative and converted < 0.0:
        raise ValueError(
            f"{name} must be nonnegative."
        )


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
    )

    converted = float(
        value
    )

    if (
        unit_interval
        and not (
            0.0
            <= converted
            <= 1.0 + 1e-7
        )
    ):
        raise ValueError(
            f"{name} must lie in [0, 1]."
        )


def _assert_tensor_free(
    value: Any,
) -> None:
    if isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            "Urban-memory diagnostics must not retain tensors."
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


def _count_parameters(
    module: nn.Module,
) -> tuple[int, int]:
    if not isinstance(
        module,
        nn.Module,
    ):
        raise TypeError(
            "module must be a torch.nn.Module."
        )

    total = 0
    trainable = 0

    for parameter in module.parameters():
        count = int(
            parameter.numel()
        )
        total += count

        if parameter.requires_grad:
            trainable += count

    return total, trainable


def _maximum_absolute_value(
    value: torch.Tensor,
) -> float:
    if value.numel() == 0:
        return 0.0

    return float(
        value.abs().max().item()
    )


def _nonfinite_count(
    value: torch.Tensor,
) -> int:
    return int(
        (
            ~torch.isfinite(
                value
            )
        )
        .sum()
        .item()
    )


def _mean_and_maximum_norm(
    value: torch.Tensor,
    *,
    dim: int,
) -> tuple[float, float]:
    norms = torch.linalg.vector_norm(
        value,
        ord=2,
        dim=dim,
    )

    if norms.numel() == 0:
        return 0.0, 0.0

    return (
        float(
            norms.mean().item()
        ),
        float(
            norms.max().item()
        ),
    )


def _resolve_source(
    source: UrbanMemoryDiagnosticSource,
) -> tuple[
    UrbanMemory,
    UrbanMemoryAssemblyRun | None,
]:
    if isinstance(
        source,
        UrbanMemoryAssemblyRun,
    ):
        return (
            source.public_output,
            source,
        )

    if isinstance(
        source,
        UrbanMemory,
    ):
        return (
            source,
            None,
        )

    raise TypeError(
        "source must be an UrbanMemory or UrbanMemoryAssemblyRun."
    )


def _lineage_training_state(
    memory: UrbanMemory,
) -> bool | None:
    metadata = (
        memory
        .computation_provenance
        .lineage
        .lineage_metadata
    )

    observed = metadata.get(
        "urban_memory_encoder_training"
    )

    if isinstance(
        observed,
        bool,
    ):
        return observed

    return None


def _pooling_concentration(
    pooling: TemporalPoolingOutput,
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
    weights = pooling.pooling_weights.detach()
    mask = pooling.timestep_mask
    lengths = pooling.valid_lengths.detach()
    nonempty = lengths > 0

    num_heads = pooling.num_heads
    valid_row_count = int(
        nonempty.sum().item()
    ) * num_heads

    if valid_row_count == 0:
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

    expanded_mask = mask.unsqueeze(
        1
    ).expand_as(
        weights
    )

    safe_weights = torch.where(
        expanded_mask,
        weights,
        torch.zeros_like(
            weights
        ),
    )

    entropy_terms = torch.where(
        safe_weights > 0,
        (
            -safe_weights
            * torch.log(
                safe_weights
            )
        ),
        torch.zeros_like(
            safe_weights
        ),
    )
    entropy = entropy_terms.sum(
        dim=-1
    )

    normalizers = torch.log(
        lengths.clamp_min(
            1
        ).to(
            dtype=weights.dtype
        )
    )
    normalized_entropy = torch.where(
        lengths.unsqueeze(
            1
        ) > 1,
        entropy
        / normalizers.unsqueeze(
            1
        ),
        torch.zeros_like(
            entropy
        ),
    )

    maximum_weight = safe_weights.max(
        dim=-1
    ).values

    valid_entropy = entropy[
        nonempty
    ]
    valid_normalized_entropy = normalized_entropy[
        nonempty
    ]
    valid_maximum_weight = maximum_weight[
        nonempty
    ]

    near_one_hot = (
        valid_maximum_weight
        >= near_one_hot_threshold
    )

    entropy_by_head = tuple(
        float(
            entropy[
                nonempty,
                head_index,
            ].mean().item()
        )
        for head_index in range(
            num_heads
        )
    )

    maximum_by_head = tuple(
        float(
            maximum_weight[
                nonempty,
                head_index,
            ].mean().item()
        )
        for head_index in range(
            num_heads
        )
    )

    return (
        valid_row_count,
        float(
            valid_entropy.mean().item()
        ),
        float(
            valid_normalized_entropy.mean().item()
        ),
        float(
            valid_maximum_weight.mean().item()
        ),
        float(
            near_one_hot.to(
                dtype=torch.float64
            ).mean().item()
        ),
        entropy_by_head,
        maximum_by_head,
    )


# =============================================================================
# Immutable public report
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class UrbanMemoryDiagnostics:
    """Tensor-free summary of one completed Phase 9 urban-memory output."""

    memory_name: str
    assembly_policy: str

    encoder_schema_kind: str
    encoder_implementation_kind: str | None
    encoder_family: str | None

    pooling_schema_kind: str | None
    pooling_implementation_kind: str | None
    pooling_family: str | None
    pooling_head_reduction: str | None
    pooling_zero_history_policy: str | None

    training: bool | None

    retains_encoder_dispatch_run: bool
    retains_pooling_policy_run: bool
    retains_transformer_run: bool
    retains_temporal_attention_run: bool

    node_count: int
    graph_count: int
    storage_sequence_length: int
    source_feature_dim: int
    sequence_dim: int
    pooled_dim: int | None
    num_pooling_heads: int | None

    nonempty_node_count: int
    zero_history_node_count: int
    minimum_valid_length: int
    mean_valid_length: float
    maximum_valid_length: int
    valid_timestep_count: int

    feature_observation_mask_available: bool
    all_features_missing_valid_timestep_count: int

    parameter_count: int | None
    trainable_parameter_count: int | None
    sequence_parameter_count: int | None
    sequence_trainable_parameter_count: int | None
    pooling_parameter_count: int | None
    pooling_trainable_parameter_count: int | None

    sequence_parameter_snapshot_available: bool
    pooling_parameter_snapshot_available: bool

    nonfinite_sequence_value_count: int
    maximum_sequence_padding_magnitude: float
    maximum_zero_history_sequence_magnitude: float
    mean_valid_timestep_sequence_norm: float | None
    maximum_valid_timestep_sequence_norm: float | None

    nonfinite_pooled_value_count: int | None
    nonfinite_pooling_weight_count: int | None
    maximum_invalid_timestep_weight_mass: float | None
    maximum_pooling_row_normalization_error: float | None
    maximum_zero_history_pooled_magnitude: float | None
    mean_pooled_memory_norm: float | None
    maximum_pooled_memory_norm: float | None

    valid_node_head_row_count: int
    mean_pooling_entropy: float | None
    mean_normalized_pooling_entropy: float | None
    mean_maximum_pooling_weight: float | None
    near_one_hot_fraction: float | None
    near_one_hot_threshold: float
    mean_pooling_entropy_by_head: tuple[float | None, ...]
    mean_maximum_pooling_weight_by_head: tuple[float | None, ...]

    memory_architecture_fingerprint: str
    memory_computation_lineage_fingerprint: str
    memory_semantic_fingerprint: str
    memory_lineage_fingerprint: str
    sequence_lineage_fingerprint: str
    pooling_lineage_fingerprint: str | None
    alignment_fingerprint: str
    temporal_alignment_fingerprint: str

    schema_version: str = (
        URBAN_MEMORY_DIAGNOSTICS_SCHEMA_VERSION
    )
    implementation_version: str = (
        URBAN_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION
    )
    encoder_implementation_version: str = (
        URBAN_MEMORY_ENCODER_IMPLEMENTATION_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        for name in (
            "memory_name",
            "assembly_policy",
            "encoder_schema_kind",
            "memory_architecture_fingerprint",
            "memory_computation_lineage_fingerprint",
            "memory_semantic_fingerprint",
            "memory_lineage_fingerprint",
            "sequence_lineage_fingerprint",
            "alignment_fingerprint",
            "temporal_alignment_fingerprint",
            "schema_version",
            "implementation_version",
            "encoder_implementation_version",
        ):
            _require_nonempty_string(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "encoder_implementation_kind",
            "encoder_family",
            "pooling_schema_kind",
            "pooling_implementation_kind",
            "pooling_family",
            "pooling_head_reduction",
            "pooling_zero_history_policy",
            "pooling_lineage_fingerprint",
        ):
            _require_optional_nonempty_string(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        if (
            self.training is not None
            and not isinstance(
                self.training,
                bool,
            )
        ):
            raise TypeError(
                "training must be Boolean or None."
            )

        for name in (
            "retains_encoder_dispatch_run",
            "retains_pooling_policy_run",
            "retains_transformer_run",
            "retains_temporal_attention_run",
            "feature_observation_mask_available",
            "sequence_parameter_snapshot_available",
            "pooling_parameter_snapshot_available",
        ):
            if not isinstance(
                getattr(
                    self,
                    name,
                ),
                bool,
            ):
                raise TypeError(
                    f"{name} must be Boolean."
                )

        for name in (
            "node_count",
            "graph_count",
            "storage_sequence_length",
            "source_feature_dim",
            "sequence_dim",
        ):
            _require_positive_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "pooled_dim",
            "num_pooling_heads",
        ):
            _require_optional_positive_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "nonempty_node_count",
            "zero_history_node_count",
            "minimum_valid_length",
            "maximum_valid_length",
            "valid_timestep_count",
            "all_features_missing_valid_timestep_count",
            "nonfinite_sequence_value_count",
            "valid_node_head_row_count",
        ):
            _require_nonnegative_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        for name in (
            "parameter_count",
            "trainable_parameter_count",
            "sequence_parameter_count",
            "sequence_trainable_parameter_count",
            "pooling_parameter_count",
            "pooling_trainable_parameter_count",
            "nonfinite_pooled_value_count",
            "nonfinite_pooling_weight_count",
        ):
            _require_optional_nonnegative_int(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        if (
            self.nonempty_node_count
            + self.zero_history_node_count
            != self.node_count
        ):
            raise ValueError(
                "nonempty_node_count + zero_history_node_count must equal "
                "node_count."
            )

        if (
            self.minimum_valid_length
            > self.maximum_valid_length
        ):
            raise ValueError(
                "minimum_valid_length cannot exceed maximum_valid_length."
            )

        if (
            self.maximum_valid_length
            > self.storage_sequence_length
        ):
            raise ValueError(
                "maximum_valid_length cannot exceed storage_sequence_length."
            )

        _require_finite_float(
            "mean_valid_length",
            self.mean_valid_length,
            nonnegative=True,
        )

        for name in (
            "maximum_sequence_padding_magnitude",
            "maximum_zero_history_sequence_magnitude",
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
            "mean_valid_timestep_sequence_norm",
            "maximum_valid_timestep_sequence_norm",
            "maximum_invalid_timestep_weight_mass",
            "maximum_pooling_row_normalization_error",
            "maximum_zero_history_pooled_magnitude",
            "mean_pooled_memory_norm",
            "maximum_pooled_memory_norm",
            "mean_pooling_entropy",
            "mean_normalized_pooling_entropy",
            "mean_maximum_pooling_weight",
            "near_one_hot_fraction",
        ):
            _require_optional_finite_float(
                name,
                getattr(
                    self,
                    name,
                ),
                nonnegative=True,
                unit_interval=(
                    name
                    in {
                        "mean_normalized_pooling_entropy",
                        "mean_maximum_pooling_weight",
                        "near_one_hot_fraction",
                    }
                ),
            )

        _require_finite_float(
            "near_one_hot_threshold",
            self.near_one_hot_threshold,
            nonnegative=True,
        )
        if not (
            0.0
            < self.near_one_hot_threshold
            <= 1.0
        ):
            raise ValueError(
                "near_one_hot_threshold must lie in (0, 1]."
            )

        if len(
            self.mean_pooling_entropy_by_head
        ) != len(
            self.mean_maximum_pooling_weight_by_head
        ):
            raise ValueError(
                "Per-head pooling diagnostic tuples must have equal length."
            )

        if self.num_pooling_heads is None:
            if self.pooled_dim is not None:
                raise ValueError(
                    "pooled_dim requires num_pooling_heads."
                )

            if self.valid_node_head_row_count != 0:
                raise ValueError(
                    "No pooling requires valid_node_head_row_count=0."
                )

            if (
                self.mean_pooling_entropy_by_head
                or self.mean_maximum_pooling_weight_by_head
            ):
                raise ValueError(
                    "No pooling requires empty per-head diagnostic tuples."
                )

        else:
            if len(
                self.mean_pooling_entropy_by_head
            ) != self.num_pooling_heads:
                raise ValueError(
                    "Per-head diagnostic tuple length must equal "
                    "num_pooling_heads."
                )

        for index, value in enumerate(
            self.mean_pooling_entropy_by_head
        ):
            _require_optional_finite_float(
                f"mean_pooling_entropy_by_head[{index}]",
                value,
                nonnegative=True,
            )

        for index, value in enumerate(
            self.mean_maximum_pooling_weight_by_head
        ):
            _require_optional_finite_float(
                f"mean_maximum_pooling_weight_by_head[{index}]",
                value,
                nonnegative=True,
                unit_interval=True,
            )

        _assert_tensor_free(
            self.to_dict()
        )

    @property
    def has_generic_pooling(
        self,
    ) -> bool:
        return self.pooled_dim is not None

    @property
    def has_module_parameter_counts(
        self,
    ) -> bool:
        return self.parameter_count is not None

    @property
    def numerical_integrity_ok(
        self,
    ) -> bool:
        pooling_ok = (
            self.nonfinite_pooled_value_count
            in (
                None,
                0,
            )
            and self.nonfinite_pooling_weight_count
            in (
                None,
                0,
            )
            and (
                self.maximum_invalid_timestep_weight_mass
                in (
                    None,
                    0.0,
                )
            )
            and (
                self.maximum_zero_history_pooled_magnitude
                in (
                    None,
                    0.0,
                )
            )
        )

        return (
            self.nonfinite_sequence_value_count == 0
            and self.maximum_sequence_padding_magnitude == 0.0
            and self.maximum_zero_history_sequence_magnitude == 0.0
            and pooling_ok
        )

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return asdict(
            self
        )

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.to_dict()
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
# Compatibility validation
# =============================================================================


def validate_urban_memory_diagnostics_compatibility(
    source: UrbanMemoryDiagnosticSource,
    encoder: UrbanMemoryEncoder | None = None,
) -> None:
    """
    Validate a completed diagnostic source and optional facade without execution.
    """

    memory, assembly_run = _resolve_source(
        source
    )

    if (
        encoder is not None
        and not isinstance(
            encoder,
            UrbanMemoryEncoder,
        )
    ):
        raise TypeError(
            "encoder must be an UrbanMemoryEncoder or None."
        )

    if assembly_run is not None:
        if (
            assembly_run.public_output
            is not memory
        ):
            raise ValueError(
                "assembly_run.public_output must be the exact diagnostic "
                "memory."
            )

        if (
            assembly_run.encoder_run.public_output
            is not memory.sequence_encoding
        ):
            raise ValueError(
                "assembly_run.encoder_run must retain the exact public "
                "sequence encoding."
            )

        if (
            assembly_run.pooling_run.source_encoding
            is not memory.sequence_encoding
        ):
            raise ValueError(
                "assembly_run.pooling_run must retain the exact public "
                "sequence encoding."
            )

        if (
            assembly_run.pooling_run.public_output
            is not memory.temporal_pooling
        ):
            raise ValueError(
                "assembly_run.pooling_run must retain the exact optional "
                "pooling output."
            )

    if memory.temporal_pooling is not None:
        if (
            memory.temporal_pooling.source_encoding
            is not memory.sequence_encoding
        ):
            raise ValueError(
                "memory.temporal_pooling must reference the exact public "
                "sequence encoding."
            )

    if encoder is None:
        return

    if memory.sequence_hidden_dim != encoder.sequence_dim:
        raise ValueError(
            "memory sequence dimension does not match encoder.sequence_dim."
        )

    if memory.pooled_dim != encoder.generic_memory_dim:
        raise ValueError(
            "memory pooled dimension does not match "
            "encoder.generic_memory_dim."
        )

    if (
        memory.sequence_encoding.encoder_kind
        != encoder.config.sequence_encoder.encoder_kind
    ):
        raise ValueError(
            "memory sequence encoder kind does not match encoder config."
        )

    expected_pooling_kind = expected_schema_pooling_kind(
        encoder.config.temporal_pooling
    )
    observed_pooling_kind = (
        None
        if memory.temporal_pooling is None
        else memory.temporal_pooling.pooling_kind
    )

    if observed_pooling_kind != expected_pooling_kind:
        raise ValueError(
            "memory pooling kind does not match encoder config."
        )

    if assembly_run is not None:
        if (
            assembly_run.encoder_run.implementation_kind
            != encoder.encoder_implementation_kind
        ):
            raise ValueError(
                "assembly-run exact encoder implementation does not match "
                "the supplied encoder."
            )

        if (
            assembly_run.pooling_run.implementation_kind
            != encoder.pooling_implementation_kind
        ):
            raise ValueError(
                "assembly-run exact pooling implementation does not match "
                "the supplied encoder."
            )


# =============================================================================
# Diagnostic computation
# =============================================================================


def compute_urban_memory_diagnostics(
    source: UrbanMemoryDiagnosticSource,
    encoder: UrbanMemoryEncoder | None = None,
    *,
    near_one_hot_threshold: float = (
        URBAN_MEMORY_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD
    ),
) -> UrbanMemoryDiagnostics:
    """
    Compute detached diagnostics from completed outputs without rerunning stages.
    """

    validate_urban_memory_diagnostics_compatibility(
        source,
        encoder,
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

    memory, assembly_run = _resolve_source(
        source
    )

    sequence = memory.sequence_encoding
    source_history = sequence.source_history

    encoded = sequence.encoded_sequence.detach()
    timestep_mask = sequence.timestep_mask
    lengths = sequence.valid_lengths.detach()

    nonempty = lengths > 0
    zero_history = ~nonempty

    nonempty_count = int(
        nonempty.sum().item()
    )
    zero_history_count = int(
        zero_history.sum().item()
    )

    minimum_valid_length = int(
        lengths.min().item()
    )
    mean_valid_length = float(
        lengths.to(
            dtype=torch.float64
        ).mean().item()
    )
    maximum_valid_length = int(
        lengths.max().item()
    )
    valid_timestep_count = int(
        lengths.sum().item()
    )

    feature_observed_mask = (
        source_history.feature_observed_mask
    )
    feature_observation_mask_available = (
        feature_observed_mask is not None
    )
    all_features_missing_valid_timestep_count = 0

    if feature_observed_mask is not None:
        all_features_missing_valid = (
            timestep_mask
            & ~feature_observed_mask.any(
                dim=-1
            )
        )
        all_features_missing_valid_timestep_count = int(
            all_features_missing_valid.sum().item()
        )

    invalid_sequence_values = encoded.masked_select(
        (
            ~timestep_mask
        )
        .unsqueeze(
            -1
        )
        .expand_as(
            encoded
        )
    )

    zero_history_sequence_values = encoded[
        zero_history
    ]

    valid_sequence_values = encoded[
        timestep_mask
    ]

    if valid_sequence_values.numel() == 0:
        mean_valid_timestep_sequence_norm = None
        maximum_valid_timestep_sequence_norm = None
    else:
        valid_norms = torch.linalg.vector_norm(
            valid_sequence_values,
            ord=2,
            dim=-1,
        )
        mean_valid_timestep_sequence_norm = float(
            valid_norms.mean().item()
        )
        maximum_valid_timestep_sequence_norm = float(
            valid_norms.max().item()
        )

    exact_encoder_implementation: str | None = None
    exact_encoder_family: str | None = None
    exact_pooling_implementation: str | None = None
    exact_pooling_family: str | None = None

    retains_encoder_dispatch_run = assembly_run is not None
    retains_pooling_policy_run = assembly_run is not None
    retains_transformer_run = False
    retains_temporal_attention_run = False

    if assembly_run is not None:
        exact_encoder_implementation = (
            assembly_run
            .encoder_run
            .implementation_kind
            .value
        )
        exact_encoder_family = (
            assembly_run
            .encoder_run
            .encoder_family
            .value
        )
        exact_pooling_implementation = (
            assembly_run
            .pooling_run
            .implementation_kind
            .value
        )
        exact_pooling_family = (
            assembly_run
            .pooling_run
            .pooling_family
            .value
        )
        retains_transformer_run = (
            assembly_run.encoder_run.transformer_run
            is not None
        )
        retains_temporal_attention_run = (
            assembly_run.pooling_run.temporal_attention_run
            is not None
        )

    training = (
        encoder.training
        if encoder is not None
        else _lineage_training_state(
            memory
        )
    )

    parameter_count: int | None = None
    trainable_parameter_count: int | None = None
    sequence_parameter_count: int | None = None
    sequence_trainable_parameter_count: int | None = None
    pooling_parameter_count: int | None = None
    pooling_trainable_parameter_count: int | None = None

    if encoder is not None:
        (
            parameter_count,
            trainable_parameter_count,
        ) = _count_parameters(
            encoder
        )
        (
            sequence_parameter_count,
            sequence_trainable_parameter_count,
        ) = _count_parameters(
            encoder.sequence_encoder
        )

        if encoder.temporal_pooler is None:
            pooling_parameter_count = 0
            pooling_trainable_parameter_count = 0
        else:
            (
                pooling_parameter_count,
                pooling_trainable_parameter_count,
            ) = _count_parameters(
                encoder.temporal_pooler
            )

    pooling = memory.temporal_pooling

    pooling_schema_kind: str | None = None
    pooling_head_reduction: str | None = None
    pooling_zero_history_policy: str | None = None
    pooled_dim: int | None = None
    num_pooling_heads: int | None = None
    pooling_lineage_fingerprint: str | None = None

    nonfinite_pooled_value_count: int | None = None
    nonfinite_pooling_weight_count: int | None = None
    maximum_invalid_timestep_weight_mass: float | None = None
    maximum_pooling_row_normalization_error: float | None = None
    maximum_zero_history_pooled_magnitude: float | None = None
    mean_pooled_memory_norm: float | None = None
    maximum_pooled_memory_norm: float | None = None

    valid_node_head_row_count = 0
    mean_pooling_entropy: float | None = None
    mean_normalized_pooling_entropy: float | None = None
    mean_maximum_pooling_weight: float | None = None
    near_one_hot_fraction: float | None = None
    mean_pooling_entropy_by_head: tuple[
        float | None,
        ...
    ] = ()
    mean_maximum_pooling_weight_by_head: tuple[
        float | None,
        ...
    ] = ()

    if pooling is not None:
        pooling_schema_kind = pooling.pooling_kind.value
        pooling_head_reduction = pooling.head_reduction.value
        pooling_zero_history_policy = (
            pooling.zero_history_policy.value
        )
        pooled_dim = pooling.pooled_dim
        num_pooling_heads = pooling.num_heads
        pooling_lineage_fingerprint = (
            pooling.lineage_fingerprint()
        )

        pooled = pooling.pooled_memory.detach()
        weights = pooling.pooling_weights.detach()

        nonfinite_pooled_value_count = _nonfinite_count(
            pooled
        )
        nonfinite_pooling_weight_count = _nonfinite_count(
            weights
        )

        expanded_mask = timestep_mask.unsqueeze(
            1
        ).expand_as(
            weights
        )
        invalid_weights = weights[
            ~expanded_mask
        ]
        maximum_invalid_timestep_weight_mass = (
            _maximum_absolute_value(
                invalid_weights
            )
        )

        row_mass = weights.sum(
            dim=-1
        )
        if nonempty_count == 0:
            maximum_pooling_row_normalization_error = 0.0
        else:
            maximum_pooling_row_normalization_error = float(
                (
                    row_mass[
                        nonempty
                    ]
                    - 1.0
                )
                .abs()
                .max()
                .item()
            )

        maximum_zero_history_pooled_magnitude = (
            _maximum_absolute_value(
                pooled[
                    zero_history
                ]
            )
        )

        (
            mean_pooled_memory_norm,
            maximum_pooled_memory_norm,
        ) = _mean_and_maximum_norm(
            pooled,
            dim=-1,
        )

        (
            valid_node_head_row_count,
            mean_pooling_entropy,
            mean_normalized_pooling_entropy,
            mean_maximum_pooling_weight,
            near_one_hot_fraction,
            mean_pooling_entropy_by_head,
            mean_maximum_pooling_weight_by_head,
        ) = _pooling_concentration(
            pooling,
            near_one_hot_threshold=threshold,
        )

    sequence_snapshot_available = (
        sequence.parameter_snapshot_fingerprint
        is not None
    )
    pooling_snapshot_available = (
        pooling is not None
        and pooling.parameter_snapshot_fingerprint
        is not None
    )

    return UrbanMemoryDiagnostics(
        memory_name=memory.memory_name,
        assembly_policy=memory.assembly_policy.value,
        encoder_schema_kind=sequence.encoder_kind.value,
        encoder_implementation_kind=(
            exact_encoder_implementation
        ),
        encoder_family=exact_encoder_family,
        pooling_schema_kind=pooling_schema_kind,
        pooling_implementation_kind=(
            exact_pooling_implementation
        ),
        pooling_family=exact_pooling_family,
        pooling_head_reduction=pooling_head_reduction,
        pooling_zero_history_policy=(
            pooling_zero_history_policy
        ),
        training=training,
        retains_encoder_dispatch_run=(
            retains_encoder_dispatch_run
        ),
        retains_pooling_policy_run=(
            retains_pooling_policy_run
        ),
        retains_transformer_run=(
            retains_transformer_run
        ),
        retains_temporal_attention_run=(
            retains_temporal_attention_run
        ),
        node_count=memory.node_count,
        graph_count=memory.graph_count,
        storage_sequence_length=memory.sequence_length,
        source_feature_dim=source_history.feature_dim,
        sequence_dim=memory.sequence_hidden_dim,
        pooled_dim=pooled_dim,
        num_pooling_heads=num_pooling_heads,
        nonempty_node_count=nonempty_count,
        zero_history_node_count=zero_history_count,
        minimum_valid_length=minimum_valid_length,
        mean_valid_length=mean_valid_length,
        maximum_valid_length=maximum_valid_length,
        valid_timestep_count=valid_timestep_count,
        feature_observation_mask_available=(
            feature_observation_mask_available
        ),
        all_features_missing_valid_timestep_count=(
            all_features_missing_valid_timestep_count
        ),
        parameter_count=parameter_count,
        trainable_parameter_count=(
            trainable_parameter_count
        ),
        sequence_parameter_count=(
            sequence_parameter_count
        ),
        sequence_trainable_parameter_count=(
            sequence_trainable_parameter_count
        ),
        pooling_parameter_count=(
            pooling_parameter_count
        ),
        pooling_trainable_parameter_count=(
            pooling_trainable_parameter_count
        ),
        sequence_parameter_snapshot_available=(
            sequence_snapshot_available
        ),
        pooling_parameter_snapshot_available=(
            pooling_snapshot_available
        ),
        nonfinite_sequence_value_count=(
            _nonfinite_count(
                encoded
            )
        ),
        maximum_sequence_padding_magnitude=(
            _maximum_absolute_value(
                invalid_sequence_values
            )
        ),
        maximum_zero_history_sequence_magnitude=(
            _maximum_absolute_value(
                zero_history_sequence_values
            )
        ),
        mean_valid_timestep_sequence_norm=(
            mean_valid_timestep_sequence_norm
        ),
        maximum_valid_timestep_sequence_norm=(
            maximum_valid_timestep_sequence_norm
        ),
        nonfinite_pooled_value_count=(
            nonfinite_pooled_value_count
        ),
        nonfinite_pooling_weight_count=(
            nonfinite_pooling_weight_count
        ),
        maximum_invalid_timestep_weight_mass=(
            maximum_invalid_timestep_weight_mass
        ),
        maximum_pooling_row_normalization_error=(
            maximum_pooling_row_normalization_error
        ),
        maximum_zero_history_pooled_magnitude=(
            maximum_zero_history_pooled_magnitude
        ),
        mean_pooled_memory_norm=(
            mean_pooled_memory_norm
        ),
        maximum_pooled_memory_norm=(
            maximum_pooled_memory_norm
        ),
        valid_node_head_row_count=(
            valid_node_head_row_count
        ),
        mean_pooling_entropy=mean_pooling_entropy,
        mean_normalized_pooling_entropy=(
            mean_normalized_pooling_entropy
        ),
        mean_maximum_pooling_weight=(
            mean_maximum_pooling_weight
        ),
        near_one_hot_fraction=near_one_hot_fraction,
        near_one_hot_threshold=threshold,
        mean_pooling_entropy_by_head=(
            mean_pooling_entropy_by_head
        ),
        mean_maximum_pooling_weight_by_head=(
            mean_maximum_pooling_weight_by_head
        ),
        memory_architecture_fingerprint=(
            memory.architecture_fingerprint
        ),
        memory_computation_lineage_fingerprint=(
            memory.computation_lineage_fingerprint
        ),
        memory_semantic_fingerprint=(
            memory.semantic_fingerprint()
        ),
        memory_lineage_fingerprint=(
            memory.lineage_fingerprint()
        ),
        sequence_lineage_fingerprint=(
            sequence.lineage_fingerprint()
        ),
        pooling_lineage_fingerprint=(
            pooling_lineage_fingerprint
        ),
        alignment_fingerprint=(
            memory.alignment_fingerprint()
        ),
        temporal_alignment_fingerprint=(
            memory.temporal_alignment_fingerprint()
        ),
    )


# =============================================================================
# Public aliases
# =============================================================================


UrbanMemoryDiagnosticReport = UrbanMemoryDiagnostics

collect_urban_memory_diagnostics = (
    compute_urban_memory_diagnostics
)

diagnose_urban_memory = (
    compute_urban_memory_diagnostics
)

diagnose_urban_memory_run = (
    compute_urban_memory_diagnostics
)

diagnose_completed_urban_memory = (
    compute_urban_memory_diagnostics
)

validate_diagnostics_compatibility = (
    validate_urban_memory_diagnostics_compatibility
)


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "URBAN_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION",
    "URBAN_MEMORY_DIAGNOSTICS_SCHEMA_VERSION",
    "URBAN_MEMORY_DIAGNOSTICS_COMPLETED_OUTPUT_POLICY",
    "URBAN_MEMORY_DIAGNOSTICS_TENSOR_POLICY",
    "URBAN_MEMORY_DIAGNOSTICS_PARAMETER_POLICY",
    "URBAN_MEMORY_DIAGNOSTICS_SEQUENCE_POLICY",
    "URBAN_MEMORY_DIAGNOSTICS_POOLING_POLICY",
    "URBAN_MEMORY_DIAGNOSTICS_ENTROPY_POLICY",
    "URBAN_MEMORY_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY",
    "URBAN_MEMORY_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD",
    "URBAN_MEMORY_DIAGNOSTICS_NO_VALID_ROW_POLICY",
    "URBAN_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",

    # Public input and output contracts.
    "UrbanMemoryDiagnosticSource",
    "UrbanMemoryDiagnostics",
    "UrbanMemoryDiagnosticReport",

    # Validation and computation.
    "validate_urban_memory_diagnostics_compatibility",
    "compute_urban_memory_diagnostics",

    # Public aliases.
    "collect_urban_memory_diagnostics",
    "diagnose_urban_memory",
    "diagnose_urban_memory_run",
    "diagnose_completed_urban_memory",
    "validate_diagnostics_compatibility",
)
