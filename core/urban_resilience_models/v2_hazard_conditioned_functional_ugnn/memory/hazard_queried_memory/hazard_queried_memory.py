"""
Public Phase 11 hazard-queried-memory orchestration.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                hazard_queried_memory/
                    hazard_queried_memory.py

Purpose
-------
This module is the single public execution boundary that turns a validated
``UrbanMemory`` and ``HazardQueryEncoding`` into the final Phase 11
``HazardQueriedMemoryOutput`` or rich ``HazardQueriedMemoryRun``.

The orchestrator owns exactly three validated modules:

1. Phase 10 ``HazardCrossAttention``;
2. Phase 10 ``HazardMemoryFusion``;
3. Phase 11 ``HazardQueriedMemoryFusion``.

For one call, the frozen execution order is:

    UrbanMemory + HazardQueryEncoding
        -> HazardCrossAttention.retrieve_with_run(...) exactly once
        -> HazardMemoryFusion.fuse_with_run(...) exactly once
        -> HazardQueriedMemoryFusion.fuse_with_run(...) exactly once
        -> HazardQueriedMemoryRun

The rich final run retains the exact completed source chain:

    HazardQueriedMemoryRun
        .source_query_fusion_run
            .source_cross_attention_run

No stage is rerun for output construction, provenance, or diagnostics.

Encoder neutrality
------------------
The orchestrator consumes only the shared ``UrbanMemory`` interface. It does
not branch on the implementation that produced the temporal sequence.
Identity/baseline, GRU, LSTM, and Transformer encoders therefore share one
validated hazard-query API.

Validation order
----------------
Before the first numerical stage executes, the orchestrator validates:

- registered module types and dimensional interfaces;
- one shared train/eval state;
- parameter device and dtype compatibility;
- source ``UrbanMemory`` and ``HazardQueryEncoding`` dimensions;
- source device and dtype;
- optional explicit parameter snapshots for all three stages;
- optional stage-specific metadata containers.

After each stage, exact source identity and completed-run linkage are checked.
The Phase 11 fusion module then validates the authoritative completed Phase 10
query alignment without performing a second graph-to-node gather.

Parameter snapshots
-------------------
Parameter hashing is explicit and optional. Ordinary forward execution does
not hash parameters. ``HazardQueriedMemoryOrchestrationSnapshots`` can carry
one snapshot per numerical stage. When supplied, all three snapshots are
validated before cross-attention executes.

Metadata
--------
``HazardQueriedMemoryOrchestrationMetadata`` carries optional architecture and
lineage metadata for each stage. It does not replace frozen keys owned by the
individual modules.

Boundary
--------
This module does not:

- encode raw historical inputs into ``UrbanMemory``;
- encode raw hazard IDs into ``HazardQueryEncoding``;
- duplicate graph-to-node query alignment;
- duplicate temporal attention or either fusion policy;
- perform diagnostics;
- implement prediction, uncertainty, or reporting-bias heads.

Interpretation
--------------
The returned memory is a learned model representation. It is not a causal
hazard effect, calibrated uncertainty, or direct raw-feature importance score.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from enum import Enum
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Any, Final, TypeAlias

import torch
from torch import nn

from ...hazard.cross_attention.cross_attention import (
    HazardCrossAttention,
    HazardCrossAttentionParameterSnapshot,
    build_hazard_cross_attention,
)
from ...hazard.cross_attention.multihead import (
    HazardCrossAttentionMultiheadKernel,
)
from ...hazard.cross_attention.output_fusion import (
    HazardMemoryFusion,
    HazardMemoryFusionParameterSnapshot,
    build_hazard_memory_fusion,
)
from ...hazard.cross_attention.schemas import (
    HazardCrossAttentionRun,
    HazardMemoryFusionRun,
)
from ...hazard.hazard_query_encoder import (
    HazardQueryEncoding,
)
from ..config import (
    HazardMemoryFusionConfig,
    TemporalCrossAttentionConfig,
)
from ..schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..schemas.urban_memory import (
    UrbanMemory,
)
from .memory_fusion import (
    HazardQueriedMemoryFusion,
    HazardQueriedMemoryFusionConfig,
    HazardQueriedMemoryFusionParameterSnapshot,
    build_hazard_queried_memory_fusion,
)
from .schemas import (
    HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY,
    HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES,
    HazardQueriedMemoryOutput,
    HazardQueriedMemoryRun,
)


# =============================================================================
# Implementation identity and frozen orchestration semantics
# =============================================================================


HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_NAME: Final[str] = (
    "hazard_queried_memory_orchestrator"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_KIND: Final[str] = (
    "phase11_hazard_queried_memory_orchestration"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER: Final[
    tuple[str, ...]
] = (
    "cross_attention",
    "query_fusion",
    "memory_fusion",
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_PIPELINE: Final[
    tuple[str, ...]
] = (
    "validate_registered_modules",
    "validate_module_interfaces",
    "validate_shared_training_state",
    "validate_source_memory_and_query",
    "validate_all_optional_parameter_snapshots",
    "execute_cross_attention_once",
    "validate_cross_attention_run_identity",
    "execute_phase10_query_fusion_once",
    "validate_phase10_query_fusion_run_identity",
    "execute_phase11_memory_fusion_once",
    "validate_complete_phase11_run_identity",
    "return_public_output_or_rich_run",
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_SOURCE_POLICY: Final[str] = (
    "consume_exact_urban_memory_and_hazard_query_encoding"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_RUN_POLICY: Final[str] = (
    "retain_exact_completed_runs_from_all_three_stages"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_COUNT_POLICY: Final[str] = (
    "cross_attention_query_fusion_and_memory_fusion_each_execute_exactly_once"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_ALIGNMENT_POLICY: Final[str] = (
    "phase10_aligns_once_phase11_validates_without_regather"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOT_POLICY: Final[str] = (
    "all_supplied_stage_snapshots_validate_before_cross_attention_arithmetic"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_TRAINING_POLICY: Final[str] = (
    "orchestrator_and_all_registered_children_share_one_train_eval_state"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_DEVICE_POLICY: Final[str] = (
    "all_parameterized_stages_and_source_tensors_share_one_device_and_dtype"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_PARAMETER_OWNERSHIP_POLICY: Final[str] = (
    "orchestrator_owns_no_direct_parameters_children_own_all_parameters"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA_POLICY: Final[str] = (
    "stage_specific_optional_metadata_cannot_replace_frozen_child_keys"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_DIAGNOSTICS_POLICY: Final[str] = (
    "diagnostics_consume_completed_run_without_reexecution"
)

HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_hazard_conditioned_memory_not_causal_effect_or_explanation"
)


# =============================================================================
# Public aliases
# =============================================================================


CompletedHazardQueriedMemoryRun: TypeAlias = HazardQueriedMemoryRun
PublicHazardQueriedMemoryOutput: TypeAlias = HazardQueriedMemoryOutput


# =============================================================================
# Generic helpers
# =============================================================================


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
            f"{name} must be a non-empty string."
        )


def _require_optional_nonempty_string(
    name: str,
    value: str | None,
) -> None:
    if value is not None:
        _require_nonempty_string(
            name,
            value,
        )


def _require_optional_nonnegative_int(
    name: str,
    value: int | None,
) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer or None."
        )
    if value < 0:
        raise ValueError(
            f"{name} must be nonnegative."
        )


def _validate_json_value(
    name: str,
    value: Any,
) -> None:
    if value is None or isinstance(
        value,
        (
            bool,
            int,
            str,
        ),
    ):
        return

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"{name} must not contain NaN or infinity."
            )
        return

    if isinstance(value, Mapping):
        for key, child in value.items():
            _require_nonempty_string(
                f"{name} key",
                key,
            )
            _validate_json_value(
                f"{name}[{key!r}]",
                child,
            )
        return

    if isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        for index, child in enumerate(value):
            _validate_json_value(
                f"{name}[{index}]",
                child,
            )
        return

    raise TypeError(
        f"{name} contains unsupported value type "
        f"{type(value).__name__!r}."
    )


def _immutable_metadata(
    name: str,
    value: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})

    if not isinstance(value, Mapping):
        raise TypeError(
            f"{name} must be a mapping or None."
        )

    _validate_json_value(
        name,
        value,
    )
    return MappingProxyType(
        dict(value)
    )


def _semantic_value(
    value: Any,
) -> Any:
    if isinstance(value, Enum):
        return value.value

    if isinstance(value, torch.dtype):
        return str(value)

    if isinstance(value, torch.device):
        return str(value)

    if is_dataclass(value):
        return {
            field.name: _semantic_value(
                getattr(value, field.name)
            )
            for field in dataclass_fields(value)
        }

    if isinstance(value, Mapping):
        return {
            str(key): _semantic_value(child)
            for key, child in value.items()
        }

    if isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        return [
            _semantic_value(child)
            for child in value
        ]

    if value is None or isinstance(
        value,
        (
            bool,
            int,
            float,
            str,
        ),
    ):
        return value

    return repr(value)


def _canonical_json(
    payload: Mapping[str, Any],
) -> str:
    return json.dumps(
        _semantic_value(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(
    payload: Mapping[str, Any],
) -> str:
    return sha256(
        _canonical_json(payload).encode(
            "utf-8"
        )
    ).hexdigest()


def _validate_snapshot_value(
    name: str,
    value: (
        MemoryParameterSnapshotProvenance
        | None
    ),
) -> None:
    if value is not None and not isinstance(
        value,
        MemoryParameterSnapshotProvenance,
    ):
        raise TypeError(
            f"{name} must be a MemoryParameterSnapshotProvenance or None."
        )


def _validate_module_type(
    name: str,
    value: nn.Module,
    expected_type: type[nn.Module],
) -> None:
    if not isinstance(
        value,
        expected_type,
    ):
        raise TypeError(
            f"{name} must be a {expected_type.__name__}."
        )


def _module_parameter_device_dtype(
    module: nn.Module,
) -> tuple[
    torch.device | None,
    torch.dtype | None,
]:
    first: torch.Tensor | None = None

    for parameter in module.parameters():
        first = parameter
        break

    if first is None:
        return (
            None,
            None,
        )

    return (
        first.device,
        first.dtype,
    )


def _validate_module_parameters_share_runtime(
    *,
    name: str,
    module: nn.Module,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
) -> None:
    for parameter_name, parameter in module.named_parameters():
        if parameter.is_meta:
            raise ValueError(
                f"{name} parameter {parameter_name!r} cannot reside on "
                "the meta device."
            )
        if parameter.device != expected_device:
            raise ValueError(
                f"{name} parameter {parameter_name!r} uses device "
                f"{parameter.device}; expected {expected_device}."
            )
        if parameter.dtype != expected_dtype:
            raise ValueError(
                f"{name} parameter {parameter_name!r} uses dtype "
                f"{parameter.dtype}; expected {expected_dtype}."
            )


# =============================================================================
# Immutable orchestration argument records
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryOrchestrationSnapshots:
    """
    Optional explicit parameter snapshots for all three numerical stages.

    All non-``None`` snapshots are validated before cross-attention executes.
    """

    cross_attention: HazardCrossAttentionParameterSnapshot = None
    query_fusion: HazardMemoryFusionParameterSnapshot = None
    memory_fusion: HazardQueriedMemoryFusionParameterSnapshot = None

    def __post_init__(self) -> None:
        _validate_snapshot_value(
            "cross_attention",
            self.cross_attention,
        )
        _validate_snapshot_value(
            "query_fusion",
            self.query_fusion,
        )
        _validate_snapshot_value(
            "memory_fusion",
            self.memory_fusion,
        )

    @property
    def supplied_count(self) -> int:
        return sum(
            snapshot is not None
            for snapshot in (
                self.cross_attention,
                self.query_fusion,
                self.memory_fusion,
            )
        )

    @property
    def has_any(self) -> bool:
        return self.supplied_count > 0

    @property
    def has_all(self) -> bool:
        return self.supplied_count == 3

    def semantic_dict(self) -> dict[str, Any]:
        def describe(
            snapshot: (
                MemoryParameterSnapshotProvenance
                | None
            ),
        ) -> dict[str, Any] | None:
            if snapshot is None:
                return None

            return {
                "parameter_snapshot_fingerprint": (
                    snapshot
                    .parameter_snapshot_fingerprint
                ),
                "checkpoint_id": snapshot.checkpoint_id,
                "checkpoint_fingerprint": (
                    snapshot.checkpoint_fingerprint
                ),
                "training_step": snapshot.training_step,
                "parameter_count": snapshot.parameter_count,
                "trainable_parameter_count": (
                    snapshot.trainable_parameter_count
                ),
            }

        return {
            "cross_attention": describe(
                self.cross_attention
            ),
            "query_fusion": describe(
                self.query_fusion
            ),
            "memory_fusion": describe(
                self.memory_fusion
            ),
        }

    def fingerprint(self) -> str:
        return _fingerprint(
            self.semantic_dict()
        )


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryOrchestrationMetadata:
    """
    Optional stage-specific metadata forwarded to the three child modules.

    Each mapping is copied and exposed through ``MappingProxyType``.
    """

    cross_attention_architecture: Mapping[str, Any] | None = None
    cross_attention_lineage: Mapping[str, Any] | None = None

    query_fusion_architecture: Mapping[str, Any] | None = None
    query_fusion_lineage: Mapping[str, Any] | None = None

    memory_fusion_architecture: Mapping[str, Any] | None = None
    memory_fusion_lineage: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in (
            "cross_attention_architecture",
            "cross_attention_lineage",
            "query_fusion_architecture",
            "query_fusion_lineage",
            "memory_fusion_architecture",
            "memory_fusion_lineage",
        ):
            object.__setattr__(
                self,
                name,
                _immutable_metadata(
                    name,
                    getattr(self, name),
                ),
            )

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.cross_attention_architecture,
                self.cross_attention_lineage,
                self.query_fusion_architecture,
                self.query_fusion_lineage,
                self.memory_fusion_architecture,
                self.memory_fusion_lineage,
            )
        )

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "cross_attention": {
                "architecture": dict(
                    self.cross_attention_architecture
                ),
                "lineage": dict(
                    self.cross_attention_lineage
                ),
            },
            "query_fusion": {
                "architecture": dict(
                    self.query_fusion_architecture
                ),
                "lineage": dict(
                    self.query_fusion_lineage
                ),
            },
            "memory_fusion": {
                "architecture": dict(
                    self.memory_fusion_architecture
                ),
                "lineage": dict(
                    self.memory_fusion_lineage
                ),
            },
        }

    def fingerprint(self) -> str:
        return _fingerprint(
            self.semantic_dict()
        )


EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOTS: Final[
    HazardQueriedMemoryOrchestrationSnapshots
] = HazardQueriedMemoryOrchestrationSnapshots()

EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA: Final[
    HazardQueriedMemoryOrchestrationMetadata
] = HazardQueriedMemoryOrchestrationMetadata()


def _normalize_snapshots(
    value: (
        HazardQueriedMemoryOrchestrationSnapshots
        | None
    ),
) -> HazardQueriedMemoryOrchestrationSnapshots:
    if value is None:
        return (
            EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOTS
        )
    if not isinstance(
        value,
        HazardQueriedMemoryOrchestrationSnapshots,
    ):
        raise TypeError(
            "snapshots must be a "
            "HazardQueriedMemoryOrchestrationSnapshots or None."
        )
    return value


def _normalize_metadata(
    value: (
        HazardQueriedMemoryOrchestrationMetadata
        | None
    ),
) -> HazardQueriedMemoryOrchestrationMetadata:
    if value is None:
        return (
            EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA
        )
    if not isinstance(
        value,
        HazardQueriedMemoryOrchestrationMetadata,
    ):
        raise TypeError(
            "metadata must be a "
            "HazardQueriedMemoryOrchestrationMetadata or None."
        )
    return value


# =============================================================================
# Composite architecture contracts
# =============================================================================


def hazard_queried_memory_orchestrator_architecture_metadata(
    *,
    cross_attention: HazardCrossAttention,
    query_fusion: HazardMemoryFusion,
    memory_fusion: HazardQueriedMemoryFusion,
) -> dict[str, Any]:
    """Return the stable composite module-interface description."""

    _validate_module_type(
        "cross_attention",
        cross_attention,
        HazardCrossAttention,
    )
    _validate_module_type(
        "query_fusion",
        query_fusion,
        HazardMemoryFusion,
    )
    _validate_module_type(
        "memory_fusion",
        memory_fusion,
        HazardQueriedMemoryFusion,
    )

    return {
        "component_name": (
            HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_NAME
        ),
        "component_kind": (
            HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_KIND
        ),
        "implementation_version": (
            HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION
        ),
        "stage_order": list(
            HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER
        ),
        "cross_attention": {
            "class_name": type(
                cross_attention
            ).__name__,
            "sequence_dim": (
                cross_attention.sequence_dim
            ),
            "query_dim": cross_attention.query_dim,
            "output_dim": cross_attention.output_dim,
            "config": _semantic_value(
                cross_attention.config
            ),
        },
        "query_fusion": {
            "class_name": type(
                query_fusion
            ).__name__,
            "query_dim": query_fusion.query_dim,
            "retrieval_dim": (
                query_fusion.retrieval_dim
            ),
            "output_dim": query_fusion.output_dim,
            "config": _semantic_value(
                query_fusion.config
            ),
        },
        "memory_fusion": {
            "class_name": type(
                memory_fusion
            ).__name__,
            "queried_dim": (
                memory_fusion.queried_dim
            ),
            "base_dim": memory_fusion.base_dim,
            "output_dim": memory_fusion.output_dim,
            "config": _semantic_value(
                memory_fusion.config
            ),
        },
        "encoder_neutrality_policy": (
            HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY
        ),
        "execution_count_policy": (
            HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_COUNT_POLICY
        ),
        "alignment_policy": (
            HAZARD_QUERIED_MEMORY_ORCHESTRATION_ALIGNMENT_POLICY
        ),
        "parameter_ownership_policy": (
            HAZARD_QUERIED_MEMORY_ORCHESTRATION_PARAMETER_OWNERSHIP_POLICY
        ),
        "scientific_interpretation": (
            HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCIENTIFIC_INTERPRETATION
        ),
    }


def hazard_queried_memory_orchestrator_architecture_fingerprint(
    *,
    cross_attention: HazardCrossAttention,
    query_fusion: HazardMemoryFusion,
    memory_fusion: HazardQueriedMemoryFusion,
) -> str:
    """Return the stable composite architecture fingerprint."""

    return _fingerprint(
        hazard_queried_memory_orchestrator_architecture_metadata(
            cross_attention=cross_attention,
            query_fusion=query_fusion,
            memory_fusion=memory_fusion,
        )
    )


def expected_hazard_queried_memory_orchestrator_parameter_count(
    *,
    cross_attention: HazardCrossAttention,
    query_fusion: HazardMemoryFusion,
    memory_fusion: HazardQueriedMemoryFusion,
) -> int:
    """Return the exact sum of child-owned parameters."""

    return (
        cross_attention.parameter_count
        + query_fusion.parameter_count
        + memory_fusion.parameter_count
    )


def validate_hazard_queried_memory_module_interfaces(
    *,
    cross_attention: HazardCrossAttention,
    query_fusion: HazardMemoryFusion,
    memory_fusion: HazardQueriedMemoryFusion,
) -> None:
    """Validate the frozen dimension interfaces between all three stages."""

    _validate_module_type(
        "cross_attention",
        cross_attention,
        HazardCrossAttention,
    )
    _validate_module_type(
        "query_fusion",
        query_fusion,
        HazardMemoryFusion,
    )
    _validate_module_type(
        "memory_fusion",
        memory_fusion,
        HazardQueriedMemoryFusion,
    )

    cross_attention.validate_configuration()
    query_fusion.validate_configuration()
    memory_fusion.validate_configuration()

    if (
        query_fusion.query_dim
        != cross_attention.query_dim
    ):
        raise ValueError(
            "Phase 10 query_fusion.query_dim must equal "
            "cross_attention.query_dim."
        )

    if (
        query_fusion.retrieval_dim
        != cross_attention.output_dim
    ):
        raise ValueError(
            "Phase 10 query_fusion.retrieval_dim must equal "
            "cross_attention.output_dim."
        )

    if (
        memory_fusion.queried_dim
        != query_fusion.output_dim
    ):
        raise ValueError(
            "Phase 11 memory_fusion.queried_dim must equal the Phase 10 "
            "query_fusion.output_dim."
        )

    training = cross_attention.training
    if query_fusion.training != training:
        raise ValueError(
            "cross_attention and query_fusion must share one train/eval "
            "state."
        )
    if memory_fusion.training != training:
        raise ValueError(
            "cross_attention and memory_fusion must share one train/eval "
            "state."
        )

    expected_device = cross_attention.device
    expected_dtype = cross_attention.dtype

    for name, module in (
        ("query_fusion", query_fusion),
        ("memory_fusion", memory_fusion),
    ):
        device, dtype = _module_parameter_device_dtype(
            module
        )
        if device is not None and device != expected_device:
            raise ValueError(
                f"{name} parameters must use device "
                f"{expected_device}; observed {device}."
            )
        if dtype is not None and dtype != expected_dtype:
            raise ValueError(
                f"{name} parameters must use dtype "
                f"{expected_dtype}; observed {dtype}."
            )


# =============================================================================
# Canonical public orchestrator
# =============================================================================


class HazardQueriedMemoryOrchestrator(
    nn.Module
):
    """
    Execute the complete validated Phase 10-to-11 memory-query pipeline.

    The module registers exactly three direct child modules and owns no direct
    parameters.
    """

    cross_attention: HazardCrossAttention
    query_fusion: HazardMemoryFusion
    memory_fusion: HazardQueriedMemoryFusion

    def __init__(
        self,
        cross_attention: HazardCrossAttention,
        query_fusion: HazardMemoryFusion,
        memory_fusion: HazardQueriedMemoryFusion,
    ) -> None:
        super().__init__()

        _validate_module_type(
            "cross_attention",
            cross_attention,
            HazardCrossAttention,
        )
        _validate_module_type(
            "query_fusion",
            query_fusion,
            HazardMemoryFusion,
        )
        _validate_module_type(
            "memory_fusion",
            memory_fusion,
            HazardQueriedMemoryFusion,
        )

        self.cross_attention = cross_attention
        self.query_fusion = query_fusion
        self.memory_fusion = memory_fusion

        self.validate_configuration()

    # ------------------------------------------------------------------
    # Stable architecture inspection
    # ------------------------------------------------------------------

    @property
    def sequence_dim(self) -> int:
        return self.cross_attention.sequence_dim

    @property
    def query_dim(self) -> int:
        return self.cross_attention.query_dim

    @property
    def retrieval_dim(self) -> int:
        return self.cross_attention.output_dim

    @property
    def phase10_queried_dim(self) -> int:
        return self.query_fusion.output_dim

    @property
    def base_dim(self) -> int | None:
        return self.memory_fusion.base_dim

    @property
    def output_dim(self) -> int:
        return self.memory_fusion.output_dim

    @property
    def device(self) -> torch.device:
        return self.cross_attention.device

    @property
    def dtype(self) -> torch.dtype:
        return self.cross_attention.dtype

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
    def expected_parameter_count(self) -> int:
        return (
            expected_hazard_queried_memory_orchestrator_parameter_count(
                cross_attention=self.cross_attention,
                query_fusion=self.query_fusion,
                memory_fusion=self.memory_fusion,
            )
        )

    @property
    def architecture_fingerprint(self) -> str:
        return (
            hazard_queried_memory_orchestrator_architecture_fingerprint(
                cross_attention=self.cross_attention,
                query_fusion=self.query_fusion,
                memory_fusion=self.memory_fusion,
            )
        )

    def architecture_metadata(self) -> dict[str, Any]:
        return (
            hazard_queried_memory_orchestrator_architecture_metadata(
                cross_attention=self.cross_attention,
                query_fusion=self.query_fusion,
                memory_fusion=self.memory_fusion,
            )
        )

    # ------------------------------------------------------------------
    # Module and source validation
    # ------------------------------------------------------------------

    def validate_configuration(self) -> None:
        validate_hazard_queried_memory_module_interfaces(
            cross_attention=self.cross_attention,
            query_fusion=self.query_fusion,
            memory_fusion=self.memory_fusion,
        )

        if self.parameter_count != self.expected_parameter_count:
            raise ValueError(
                "The orchestrator parameter count must equal the exact sum "
                "of its three child modules."
            )

        direct_parameter_names = tuple(
            self._parameters
        )
        if direct_parameter_names:
            raise ValueError(
                "HazardQueriedMemoryOrchestrator must own no direct "
                f"parameters; observed {direct_parameter_names}."
            )

        expected_children = (
            "cross_attention",
            "query_fusion",
            "memory_fusion",
        )
        if tuple(self._modules) != expected_children:
            raise ValueError(
                "HazardQueriedMemoryOrchestrator must register exactly the "
                "three canonical child modules in execution order."
            )

        if self.dtype not in HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES:
            raise ValueError(
                "The orchestrator must use torch.float32 or torch.float64."
            )

    def validate_sources(
        self,
        source_urban_memory: UrbanMemory,
        source_hazard_query: HazardQueryEncoding,
    ) -> None:
        """Validate source interfaces before any numerical stage executes."""

        self.validate_configuration()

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

        if (
            source_urban_memory.sequence_hidden_dim
            != self.sequence_dim
        ):
            raise ValueError(
                "UrbanMemory sequence width does not match "
                "cross_attention.sequence_dim."
            )

        if (
            source_hazard_query.query_dim
            != self.query_dim
        ):
            raise ValueError(
                "HazardQueryEncoding width does not match "
                "cross_attention.query_dim."
            )

        if source_urban_memory.device != self.device:
            raise ValueError(
                "UrbanMemory and orchestrator parameters must share one "
                f"device; observed {source_urban_memory.device} and "
                f"{self.device}."
            )

        if source_urban_memory.dtype != self.dtype:
            raise ValueError(
                "UrbanMemory and orchestrator parameters must share one "
                f"dtype; observed {source_urban_memory.dtype} and "
                f"{self.dtype}."
            )

        if (
            source_hazard_query.query.device
            != source_urban_memory.device
        ):
            raise ValueError(
                "HazardQueryEncoding and UrbanMemory must share one device."
            )

        if (
            source_hazard_query.query.dtype
            != source_urban_memory.dtype
        ):
            raise ValueError(
                "HazardQueryEncoding and UrbanMemory must share one dtype."
            )

        base_memory = (
            source_urban_memory.generic_pooled_memory
        )
        observed_base_dim = (
            int(base_memory.shape[1])
            if base_memory is not None
            else None
        )
        if observed_base_dim != self.base_dim:
            raise ValueError(
                "UrbanMemory generic pooled-memory availability/width must "
                "match memory_fusion.base_dim."
            )

        _validate_module_parameters_share_runtime(
            name="cross_attention",
            module=self.cross_attention,
            expected_device=source_urban_memory.device,
            expected_dtype=source_urban_memory.dtype,
        )
        _validate_module_parameters_share_runtime(
            name="query_fusion",
            module=self.query_fusion,
            expected_device=source_urban_memory.device,
            expected_dtype=source_urban_memory.dtype,
        )
        _validate_module_parameters_share_runtime(
            name="memory_fusion",
            module=self.memory_fusion,
            expected_device=source_urban_memory.device,
            expected_dtype=source_urban_memory.dtype,
        )

    # ------------------------------------------------------------------
    # Explicit snapshots
    # ------------------------------------------------------------------

    def build_parameter_snapshots(
        self,
        *,
        checkpoint_id: str | None = None,
        checkpoint_fingerprint: str | None = None,
        training_step: int | None = None,
    ) -> HazardQueriedMemoryOrchestrationSnapshots:
        """Explicitly hash parameters for all three registered stages."""

        _require_optional_nonempty_string(
            "checkpoint_id",
            checkpoint_id,
        )
        _require_optional_nonempty_string(
            "checkpoint_fingerprint",
            checkpoint_fingerprint,
        )
        _require_optional_nonnegative_int(
            "training_step",
            training_step,
        )

        return HazardQueriedMemoryOrchestrationSnapshots(
            cross_attention=(
                self.cross_attention
                .build_parameter_snapshot(
                    checkpoint_id=checkpoint_id,
                    checkpoint_fingerprint=(
                        checkpoint_fingerprint
                    ),
                    training_step=training_step,
                )
            ),
            query_fusion=(
                self.query_fusion
                .build_parameter_snapshot(
                    checkpoint_id=checkpoint_id,
                    checkpoint_fingerprint=(
                        checkpoint_fingerprint
                    ),
                    training_step=training_step,
                )
            ),
            memory_fusion=(
                self.memory_fusion
                .build_parameter_snapshot(
                    checkpoint_id=checkpoint_id,
                    checkpoint_fingerprint=(
                        checkpoint_fingerprint
                    ),
                    training_step=training_step,
                )
            ),
        )

    def validate_parameter_snapshots(
        self,
        snapshots: (
            HazardQueriedMemoryOrchestrationSnapshots
            | None
        ),
    ) -> HazardQueriedMemoryOrchestrationSnapshots:
        """
        Validate all supplied snapshots before the first numerical stage.
        """

        normalized = _normalize_snapshots(
            snapshots
        )

        self.cross_attention.validate_parameter_snapshot(
            normalized.cross_attention
        )
        self.query_fusion.validate_parameter_snapshot(
            normalized.query_fusion
        )
        self.memory_fusion.validate_parameter_snapshot(
            normalized.memory_fusion
        )

        return normalized

    # ------------------------------------------------------------------
    # Completed-run validation
    # ------------------------------------------------------------------

    def validate_completed_run(
        self,
        source_urban_memory: UrbanMemory,
        source_hazard_query: HazardQueryEncoding,
        run: HazardQueriedMemoryRun,
    ) -> None:
        """Validate exact source retention across the completed three stages."""

        if not isinstance(
            run,
            HazardQueriedMemoryRun,
        ):
            raise TypeError(
                "run must be a HazardQueriedMemoryRun."
            )

        query_fusion_run = (
            run.source_query_fusion_run
        )
        cross_attention_run = (
            query_fusion_run
            .source_cross_attention_run
        )

        if (
            cross_attention_run.source_urban_memory
            is not source_urban_memory
        ):
            raise ValueError(
                "Completed cross-attention run must preserve the exact "
                "source UrbanMemory."
            )

        if (
            cross_attention_run.source_hazard_query
            is not source_hazard_query
        ):
            raise ValueError(
                "Completed cross-attention run must preserve the exact "
                "source HazardQueryEncoding."
            )

        if (
            query_fusion_run.source_cross_attention_run
            is not cross_attention_run
        ):
            raise ValueError(
                "Completed Phase 10 query-fusion run must preserve the exact "
                "cross-attention run."
            )

        if (
            run.public_output.source_queried_memory
            is not query_fusion_run.public_output
        ):
            raise ValueError(
                "Completed Phase 11 output must preserve the exact Phase 10 "
                "HazardQueriedMemory."
            )

        if run.source_urban_memory is not source_urban_memory:
            raise ValueError(
                "Completed Phase 11 run must expose the exact source "
                "UrbanMemory."
            )

        if run.source_hazard_query is not source_hazard_query:
            raise ValueError(
                "Completed Phase 11 run must expose the exact source "
                "HazardQueryEncoding."
            )

        if (
            run.execution_metadata.training
            != self.training
        ):
            raise ValueError(
                "Completed Phase 11 run training metadata must match the "
                "orchestrator state."
            )

        if (
            cross_attention_run
            .execution_metadata
            .training
            != self.training
        ):
            raise ValueError(
                "Completed cross-attention run training metadata must match "
                "the orchestrator state."
            )

        if (
            query_fusion_run
            .execution_metadata
            .training
            != self.training
        ):
            raise ValueError(
                "Completed Phase 10 query-fusion metadata must match the "
                "orchestrator state."
            )

        if run.output_dim != self.output_dim:
            raise ValueError(
                "Completed Phase 11 output width must match the configured "
                "memory_fusion.output_dim."
            )

        if run.queried_dim != self.phase10_queried_dim:
            raise ValueError(
                "Completed Phase 10 queried-memory width must match the "
                "configured query-fusion output width."
            )

        if run.base_dim != self.base_dim:
            raise ValueError(
                "Completed Phase 11 base-memory width must match the "
                "configured memory_fusion.base_dim."
            )

    # ------------------------------------------------------------------
    # Public orchestration
    # ------------------------------------------------------------------

    def orchestrate_with_run(
        self,
        source_urban_memory: UrbanMemory,
        source_hazard_query: HazardQueryEncoding,
        *,
        snapshots: (
            HazardQueriedMemoryOrchestrationSnapshots
            | None
        ) = None,
        metadata: (
            HazardQueriedMemoryOrchestrationMetadata
            | None
        ) = None,
    ) -> HazardQueriedMemoryRun:
        """
        Execute retrieval, Phase 10 fusion, and Phase 11 fusion exactly once.
        """

        self.validate_sources(
            source_urban_memory,
            source_hazard_query,
        )
        normalized_snapshots = (
            self.validate_parameter_snapshots(
                snapshots
            )
        )
        normalized_metadata = _normalize_metadata(
            metadata
        )

        cross_attention_run = (
            self.cross_attention.retrieve_with_run(
                source_urban_memory,
                source_hazard_query,
                parameter_snapshot=(
                    normalized_snapshots
                    .cross_attention
                ),
                extra_architecture_metadata=(
                    normalized_metadata
                    .cross_attention_architecture
                ),
                extra_lineage_metadata=(
                    normalized_metadata
                    .cross_attention_lineage
                ),
            )
        )

        if not isinstance(
            cross_attention_run,
            HazardCrossAttentionRun,
        ):
            raise TypeError(
                "cross_attention.retrieve_with_run must return a "
                "HazardCrossAttentionRun."
            )
        if (
            cross_attention_run.source_urban_memory
            is not source_urban_memory
        ):
            raise RuntimeError(
                "Cross-attention did not preserve the exact source "
                "UrbanMemory."
            )
        if (
            cross_attention_run.source_hazard_query
            is not source_hazard_query
        ):
            raise RuntimeError(
                "Cross-attention did not preserve the exact source "
                "HazardQueryEncoding."
            )

        query_fusion_run = (
            self.query_fusion.fuse_with_run(
                cross_attention_run,
                parameter_snapshot=(
                    normalized_snapshots
                    .query_fusion
                ),
                extra_architecture_metadata=(
                    normalized_metadata
                    .query_fusion_architecture
                ),
                extra_lineage_metadata=(
                    normalized_metadata
                    .query_fusion_lineage
                ),
            )
        )

        if not isinstance(
            query_fusion_run,
            HazardMemoryFusionRun,
        ):
            raise TypeError(
                "query_fusion.fuse_with_run must return a "
                "HazardMemoryFusionRun."
            )
        if (
            query_fusion_run.source_cross_attention_run
            is not cross_attention_run
        ):
            raise RuntimeError(
                "Phase 10 query fusion did not preserve the exact completed "
                "cross-attention run."
            )

        run = self.memory_fusion.fuse_with_run(
            query_fusion_run,
            parameter_snapshot=(
                normalized_snapshots
                .memory_fusion
            ),
            extra_architecture_metadata=(
                normalized_metadata
                .memory_fusion_architecture
            ),
            extra_lineage_metadata=(
                normalized_metadata
                .memory_fusion_lineage
            ),
        )

        self.validate_completed_run(
            source_urban_memory,
            source_hazard_query,
            run,
        )
        return run

    def forward(
        self,
        source_urban_memory: UrbanMemory,
        source_hazard_query: HazardQueryEncoding,
        *,
        snapshots: (
            HazardQueriedMemoryOrchestrationSnapshots
            | None
        ) = None,
        metadata: (
            HazardQueriedMemoryOrchestrationMetadata
            | None
        ) = None,
    ) -> HazardQueriedMemoryOutput:
        """Return the final public memory from one completed rich run."""

        return self.orchestrate_with_run(
            source_urban_memory,
            source_hazard_query,
            snapshots=snapshots,
            metadata=metadata,
        ).public_output

    def extra_repr(self) -> str:
        return (
            f"sequence_dim={self.sequence_dim}, "
            f"query_dim={self.query_dim}, "
            f"retrieval_dim={self.retrieval_dim}, "
            f"phase10_queried_dim={self.phase10_queried_dim}, "
            f"base_dim={self.base_dim}, "
            f"output_dim={self.output_dim}, "
            f"query_fusion_policy={self.query_fusion.policy.value!r}, "
            f"memory_fusion_policy={self.memory_fusion.policy.value!r}"
        )


# =============================================================================
# Builders
# =============================================================================


def build_hazard_queried_memory_orchestrator(
    cross_attention: HazardCrossAttention,
    query_fusion: HazardMemoryFusion,
    memory_fusion: HazardQueriedMemoryFusion,
) -> HazardQueriedMemoryOrchestrator:
    """Build the canonical orchestrator from three validated modules."""

    return HazardQueriedMemoryOrchestrator(
        cross_attention,
        query_fusion,
        memory_fusion,
    )


def build_hazard_queried_memory_orchestrator_from_configs(
    *,
    cross_attention_config: TemporalCrossAttentionConfig,
    query_fusion_config: HazardMemoryFusionConfig,
    memory_fusion_config: HazardQueriedMemoryFusionConfig,
    sequence_dim: int,
    base_dim: int | None,
    cross_attention_kernel: (
        HazardCrossAttentionMultiheadKernel
        | None
    ) = None,
    query_projection: nn.Linear | None = None,
    memory_projection: nn.Linear | None = None,
) -> HazardQueriedMemoryOrchestrator:
    """
    Build all three stages from frozen configs and interface dimensions.

    ``cross_attention_kernel`` may supply one already validated canonical
    Phase 10 numerical kernel.
    """

    cross_attention = build_hazard_cross_attention(
        cross_attention_config,
        sequence_dim=sequence_dim,
        kernel=cross_attention_kernel,
    )

    query_fusion = build_hazard_memory_fusion(
        query_fusion_config,
        query_dim=cross_attention.query_dim,
        retrieval_dim=cross_attention.output_dim,
        query_projection=query_projection,
    )

    memory_fusion = build_hazard_queried_memory_fusion(
        memory_fusion_config,
        queried_dim=query_fusion.output_dim,
        base_dim=base_dim,
        projection=memory_projection,
    )

    return build_hazard_queried_memory_orchestrator(
        cross_attention,
        query_fusion,
        memory_fusion,
    )


def build_hazard_queried_memory_orchestrator_for_sources(
    *,
    cross_attention_config: TemporalCrossAttentionConfig,
    query_fusion_config: HazardMemoryFusionConfig,
    memory_fusion_config: HazardQueriedMemoryFusionConfig,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    cross_attention_kernel: (
        HazardCrossAttentionMultiheadKernel
        | None
    ) = None,
    query_projection: nn.Linear | None = None,
    memory_projection: nn.Linear | None = None,
    training: bool = True,
) -> HazardQueriedMemoryOrchestrator:
    """
    Build and immediately align an orchestrator to concrete source runtime.

    Construction does not execute retrieval or fusion.
    """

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
    if not isinstance(training, bool):
        raise TypeError(
            "training must be a Boolean."
        )

    base_memory = (
        source_urban_memory.generic_pooled_memory
    )

    orchestrator = (
        build_hazard_queried_memory_orchestrator_from_configs(
            cross_attention_config=(
                cross_attention_config
            ),
            query_fusion_config=(
                query_fusion_config
            ),
            memory_fusion_config=(
                memory_fusion_config
            ),
            sequence_dim=(
                source_urban_memory
                .sequence_hidden_dim
            ),
            base_dim=(
                int(base_memory.shape[1])
                if base_memory is not None
                else None
            ),
            cross_attention_kernel=(
                cross_attention_kernel
            ),
            query_projection=query_projection,
            memory_projection=memory_projection,
        )
    )

    orchestrator.to(
        device=source_urban_memory.device,
        dtype=source_urban_memory.dtype,
    )
    orchestrator.train(
        training
    )
    orchestrator.validate_sources(
        source_urban_memory,
        source_hazard_query,
    )
    return orchestrator


# =============================================================================
# Predicates and thin functional wrappers
# =============================================================================


def is_hazard_queried_memory_orchestrator(
    value: object,
) -> bool:
    """Return whether ``value`` is the canonical Phase 11 orchestrator."""

    return isinstance(
        value,
        HazardQueriedMemoryOrchestrator,
    )


def orchestrate_hazard_queried_memory(
    module: HazardQueriedMemoryOrchestrator,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    *,
    snapshots: (
        HazardQueriedMemoryOrchestrationSnapshots
        | None
    ) = None,
    metadata: (
        HazardQueriedMemoryOrchestrationMetadata
        | None
    ) = None,
) -> HazardQueriedMemoryOutput:
    """Thin functional wrapper returning the public Phase 11 output."""

    if not isinstance(
        module,
        HazardQueriedMemoryOrchestrator,
    ):
        raise TypeError(
            "module must be a HazardQueriedMemoryOrchestrator."
        )

    return module(
        source_urban_memory,
        source_hazard_query,
        snapshots=snapshots,
        metadata=metadata,
    )


def orchestrate_hazard_queried_memory_with_run(
    module: HazardQueriedMemoryOrchestrator,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    *,
    snapshots: (
        HazardQueriedMemoryOrchestrationSnapshots
        | None
    ) = None,
    metadata: (
        HazardQueriedMemoryOrchestrationMetadata
        | None
    ) = None,
) -> HazardQueriedMemoryRun:
    """Thin functional wrapper returning the complete rich Phase 11 run."""

    if not isinstance(
        module,
        HazardQueriedMemoryOrchestrator,
    ):
        raise TypeError(
            "module must be a HazardQueriedMemoryOrchestrator."
        )

    return module.orchestrate_with_run(
        source_urban_memory,
        source_hazard_query,
        snapshots=snapshots,
        metadata=metadata,
    )


# =============================================================================
# Compact aliases
# =============================================================================


HazardQueriedMemoryPipeline = (
    HazardQueriedMemoryOrchestrator
)
HazardQueriedMemoryAssembler = (
    HazardQueriedMemoryOrchestrator
)
HazardConditionedMemoryOrchestrator = (
    HazardQueriedMemoryOrchestrator
)

HazardQueriedMemorySnapshots = (
    HazardQueriedMemoryOrchestrationSnapshots
)
HazardQueriedMemoryMetadataOverrides = (
    HazardQueriedMemoryOrchestrationMetadata
)

build_hazard_queried_memory_pipeline = (
    build_hazard_queried_memory_orchestrator
)
build_hazard_conditioned_memory_orchestrator = (
    build_hazard_queried_memory_orchestrator
)

run_hazard_queried_memory_pipeline = (
    orchestrate_hazard_queried_memory
)
run_hazard_queried_memory_pipeline_with_run = (
    orchestrate_hazard_queried_memory_with_run
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Implementation identity and frozen orchestration semantics.
    "HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_NAME",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_KIND",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_PIPELINE",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_RUN_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_COUNT_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_ALIGNMENT_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOT_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_TRAINING_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_DEVICE_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_PARAMETER_OWNERSHIP_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_DIAGNOSTICS_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCIENTIFIC_INTERPRETATION",

    # Public aliases.
    "CompletedHazardQueriedMemoryRun",
    "PublicHazardQueriedMemoryOutput",

    # Immutable orchestration argument records.
    "HazardQueriedMemoryOrchestrationSnapshots",
    "HazardQueriedMemoryOrchestrationMetadata",
    "EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOTS",
    "EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA",

    # Composite architecture contracts.
    "hazard_queried_memory_orchestrator_architecture_metadata",
    "hazard_queried_memory_orchestrator_architecture_fingerprint",
    "expected_hazard_queried_memory_orchestrator_parameter_count",
    "validate_hazard_queried_memory_module_interfaces",

    # Canonical orchestrator.
    "HazardQueriedMemoryOrchestrator",

    # Builders.
    "build_hazard_queried_memory_orchestrator",
    "build_hazard_queried_memory_orchestrator_from_configs",
    "build_hazard_queried_memory_orchestrator_for_sources",

    # Predicates and wrappers.
    "is_hazard_queried_memory_orchestrator",
    "orchestrate_hazard_queried_memory",
    "orchestrate_hazard_queried_memory_with_run",

    # Compact aliases.
    "HazardQueriedMemoryPipeline",
    "HazardQueriedMemoryAssembler",
    "HazardConditionedMemoryOrchestrator",
    "HazardQueriedMemorySnapshots",
    "HazardQueriedMemoryMetadataOverrides",
    "build_hazard_queried_memory_pipeline",
    "build_hazard_conditioned_memory_orchestrator",
    "run_hazard_queried_memory_pipeline",
    "run_hazard_queried_memory_pipeline_with_run",
)
