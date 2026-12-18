"""
Immutable Phase 11 hazard-queried-memory orchestration schemas.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                hazard_queried_memory/
                    schemas.py

Phase 11 sits above the completed Phase 10 retrieval and query-fusion stages.

The frozen execution chain is:

    UrbanMemory
        + HazardQueryEncoding
        -> Phase 10 HazardCrossAttentionRun
        -> Phase 10 HazardMemoryFusionRun
        -> hazard-queried representation [N, P]

    optional exact UrbanMemory.generic_pooled_memory [N, B]
        + hazard-queried representation [N, P]
        -> Phase 11 memory fusion
        -> final memory [N, F]

This module introduces no competing temporal-retrieval or Phase 10
``HazardQueriedMemory`` schema. Instead, it defines:

``HazardQueriedMemoryOutput``
    The public Phase 11 result. It preserves the exact Phase 10
    ``HazardQueriedMemory`` object, the exact optional generic pooled-memory
    tensor from its source ``UrbanMemory``, the final memory, the declared
    Phase 11 fusion policy, named fusion intermediates, and computation
    provenance.

``HazardQueriedMemoryRun``
    The richer completed-run contract. It retains the exact Phase 10
    ``HazardMemoryFusionRun`` and immutable Phase 11 execution metadata.

The Phase 10 and Phase 11 fusion stages are intentionally distinct.

Phase 10 query fusion
    Combines the retrieved temporal context with hazard-query state. Its
    initial policies are ``retrieved_only`` and ``projected_sum``.

Phase 11 memory fusion
    Optionally combines the already hazard-queried representation with generic
    hazard-independent pooled urban memory. Its bounded policy vocabulary is:

    - ``queried_only``;
    - ``residual_add``;
    - ``concatenate_project``;
    - ``learned_sigmoid_blend``.

Only the first three have frozen dimensional and identifiability contracts.
``learned_sigmoid_blend`` is recognized but deliberately rejected until gate
granularity, gate inputs, branch projections, and diagnostic exposure are
specified.

Frozen initial policy semantics
-------------------------------
``queried_only``
    final_memory is the exact hazard-queried tensor. No arithmetic and no
    parameters are permitted.

``residual_add``
    final_memory = generic_pooled_memory + queried_memory

    The two inputs and output must have exactly the same width. Silent
    projection is forbidden.

``concatenate_project``
    concatenated_memory = cat(
        [generic_pooled_memory, queried_memory],
        dim=-1,
    )
    final_memory = Linear(B + P, F)(concatenated_memory)

    Concatenation order is base memory first, queried memory second.

Source and identity rules
-------------------------
The optional ``base_memory`` field always records availability, not
consumption. When generic pooling exists, it must be the exact
``UrbanMemory.generic_pooled_memory`` tensor. For ``queried_only`` it may be
present but remains unconsumed. The execution metadata records this
distinction explicitly.

A completed Phase 11 run must retain:

- the exact Phase 10 fusion run;
- the exact Phase 10 public ``HazardQueriedMemory`` object;
- the exact underlying ``UrbanMemory`` and ``HazardQueryEncoding``;
- the exact node-aligned hazard query;
- the exact Phase 10 retrieval result;
- the exact optional generic pooled-memory tensor;
- Phase 11 architecture, parameter-snapshot, and execution lineage.

Encoder neutrality
------------------
Phase 11 depends only on the shared ``UrbanMemory`` contract and therefore
accepts identity/baseline, GRU, LSTM, and Transformer sequence encoders without
encoder-specific branches. The source encoder family is retained only as
execution metadata.

Interpretation
--------------
The final memory is a learned model representation. Neither its components nor
their norm differences establish causal hazard effects, faithful mechanistic
explanation, calibrated uncertainty, or direct raw-feature importance.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace as dataclass_replace
from enum import StrEnum
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Any, Final, Mapping, Self, TypeAlias

import torch

from ...hazard.cross_attention.schemas import (
    HazardCrossAttentionExecutionPath,
    HazardCrossAttentionRun,
    HazardMemoryFusionExecutionPath,
    HazardMemoryFusionRun,
)
from ..schemas.hazard_queried_memory import (
    HazardQueriedMemory as Phase10HazardQueriedMemory,
    HazardQueryAlignmentScope,
    TemporalQueryRetrievalOutput,
)
from ..schemas.provenance import (
    MemoryComputationProvenance,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoderKind,
)
from ..schemas.urban_memory import (
    UrbanMemory,
)


# =============================================================================
# Schema identity and boundary
# =============================================================================


HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCHEMAS_VERSION: Final[str] = "0.1"

HAZARD_QUERIED_MEMORY_EXECUTION_METADATA_SCHEMA_VERSION: Final[str] = "0.1"
HAZARD_QUERIED_MEMORY_OUTPUT_SCHEMA_VERSION: Final[str] = "0.1"
HAZARD_QUERIED_MEMORY_RUN_SCHEMA_VERSION: Final[str] = "0.1"

HAZARD_QUERIED_MEMORY_SOURCE_POLICY: Final[str] = (
    "consume_one_completed_phase10_hazard_memory_fusion_run"
)

HAZARD_QUERIED_MEMORY_QUERIED_SOURCE_POLICY: Final[str] = (
    "phase10_hazard_queried_memory_fused_memory"
)

HAZARD_QUERIED_MEMORY_BASE_SOURCE_POLICY: Final[str] = (
    "exact_optional_urban_memory_generic_pooled_memory"
)

HAZARD_QUERIED_MEMORY_BASE_AVAILABILITY_POLICY: Final[str] = (
    "preserve_base_availability_independently_from_consumption"
)

HAZARD_QUERIED_MEMORY_INITIAL_FUSION_POLICY: Final[str] = (
    "queried_only_residual_add_or_base_then_queried_concatenate_project"
)

HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER: Final[str] = (
    "generic_pooled_memory_then_hazard_queried_memory"
)

HAZARD_QUERIED_MEMORY_RESIDUAL_POLICY: Final[str] = (
    "exact_width_equality_without_silent_projection"
)

HAZARD_QUERIED_MEMORY_BLEND_POLICY: Final[str] = (
    "recognized_but_not_implemented_until_gate_contract_is_frozen"
)

HAZARD_QUERIED_MEMORY_PARAMETER_POLICY: Final[str] = (
    "zero_parameters_for_queried_only_and_residual_add_one_linear_for_concatenate_project"
)

HAZARD_QUERIED_MEMORY_EXECUTION_COUNT_POLICY: Final[str] = (
    "phase10_retrieval_query_fusion_and_phase11_memory_fusion_execute_at_most_once"
)

HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY: Final[str] = (
    "consume_shared_urban_memory_without_encoder_specific_branching"
)

HAZARD_QUERIED_MEMORY_COMPONENT_RETENTION_POLICY: Final[str] = (
    "optional_named_node_aligned_intermediates_for_diagnostics"
)

HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_hazard_conditioned_memory_not_causal_effect_or_explanation"
)

HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES: Final[
    tuple[torch.dtype, ...]
] = (
    torch.float32,
    torch.float64,
)


# =============================================================================
# Controlled vocabularies
# =============================================================================


class HazardQueriedMemoryFusionPolicy(StrEnum):
    """Phase 11 policy combining generic and hazard-queried memory."""

    QUERIED_ONLY = "queried_only"
    RESIDUAL_ADD = "residual_add"
    CONCATENATE_PROJECT = "concatenate_project"
    LEARNED_SIGMOID_BLEND = "learned_sigmoid_blend"


CANONICAL_HAZARD_QUERIED_MEMORY_FUSION_POLICIES: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in HazardQueriedMemoryFusionPolicy
)

IMPLEMENTED_HAZARD_QUERIED_MEMORY_FUSION_POLICIES: Final[
    tuple[str, ...]
] = (
    HazardQueriedMemoryFusionPolicy.QUERIED_ONLY.value,
    HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD.value,
    HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT.value,
)


class HazardQueriedMemoryExecutionPath(StrEnum):
    """Numerical Phase 11 memory-fusion route."""

    QUERIED_ONLY = "queried_only"
    RESIDUAL_ADD = "residual_add"
    CONCATENATE_PROJECT = "concatenate_project"
    LEARNED_SIGMOID_BLEND = "learned_sigmoid_blend"


CANONICAL_HAZARD_QUERIED_MEMORY_EXECUTION_PATHS: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in HazardQueriedMemoryExecutionPath
)


class HazardQueriedMemoryBaseSource(StrEnum):
    """Availability source of the optional Phase 11 base representation."""

    NONE = "none"
    GENERIC_POOLED_MEMORY = "generic_pooled_memory"


CANONICAL_HAZARD_QUERIED_MEMORY_BASE_SOURCES: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in HazardQueriedMemoryBaseSource
)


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


def _require_boolean(
    name: str,
    value: bool,
) -> None:
    if not isinstance(value, bool):
        raise TypeError(
            f"{name} must be a Boolean."
        )


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer."
        )
    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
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


def _normalize_fusion_policy(
    value: (
        HazardQueriedMemoryFusionPolicy
        | str
    ),
) -> HazardQueriedMemoryFusionPolicy:
    if isinstance(
        value,
        HazardQueriedMemoryFusionPolicy,
    ):
        return value

    try:
        return HazardQueriedMemoryFusionPolicy(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown Phase 11 hazard-queried-memory fusion policy "
            f"{value!r}."
        ) from error


def _normalize_execution_path(
    value: (
        HazardQueriedMemoryExecutionPath
        | str
    ),
) -> HazardQueriedMemoryExecutionPath:
    if isinstance(
        value,
        HazardQueriedMemoryExecutionPath,
    ):
        return value

    try:
        return HazardQueriedMemoryExecutionPath(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown Phase 11 hazard-queried-memory execution path "
            f"{value!r}."
        ) from error


def _normalize_base_source(
    value: HazardQueriedMemoryBaseSource | str,
) -> HazardQueriedMemoryBaseSource:
    if isinstance(
        value,
        HazardQueriedMemoryBaseSource,
    ):
        return value

    try:
        return HazardQueriedMemoryBaseSource(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown Phase 11 base-memory source {value!r}."
        ) from error


def _normalize_alignment_scope(
    value: HazardQueryAlignmentScope | str,
) -> HazardQueryAlignmentScope:
    if isinstance(
        value,
        HazardQueryAlignmentScope,
    ):
        return value

    try:
        return HazardQueryAlignmentScope(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown hazard-query alignment scope {value!r}."
        ) from error


def _normalize_encoder_kind(
    value: TemporalSequenceEncoderKind | str,
) -> TemporalSequenceEncoderKind:
    if isinstance(
        value,
        TemporalSequenceEncoderKind,
    ):
        return value

    try:
        return TemporalSequenceEncoderKind(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown temporal sequence encoder kind {value!r}."
        ) from error


def _normalize_cross_attention_path(
    value: HazardCrossAttentionExecutionPath | str,
) -> HazardCrossAttentionExecutionPath:
    if isinstance(
        value,
        HazardCrossAttentionExecutionPath,
    ):
        return value

    try:
        return HazardCrossAttentionExecutionPath(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown Phase 10 cross-attention execution path "
            f"{value!r}."
        ) from error


def _normalize_query_fusion_path(
    value: HazardMemoryFusionExecutionPath | str,
) -> HazardMemoryFusionExecutionPath:
    if isinstance(
        value,
        HazardMemoryFusionExecutionPath,
    ):
        return value

    try:
        return HazardMemoryFusionExecutionPath(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown Phase 10 query-fusion execution path "
            f"{value!r}."
        ) from error


def _canonical_json(
    payload: Any,
) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(
    payload: Any,
) -> str:
    return sha256(
        _canonical_json(
            payload
        ).encode(
            "utf-8"
        )
    ).hexdigest()


def _tensor_fingerprint(
    tensors: Mapping[str, torch.Tensor],
) -> str:
    digest = sha256()

    for name in sorted(tensors):
        tensor = tensors[name]

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a tensor."
            )
        if tensor.is_meta:
            raise ValueError(
                f"{name} cannot reside on the meta device."
            )
        if tensor.layout != torch.strided:
            raise ValueError(
                f"{name} must use strided tensor layout."
            )

        canonical = (
            tensor
            .detach()
            .cpu()
            .contiguous()
        )

        digest.update(
            name.encode(
                "utf-8"
            )
        )
        digest.update(
            str(
                canonical.dtype
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            _canonical_json(
                list(
                    canonical.shape
                )
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            canonical
            .view(
                torch.uint8
            )
            .numpy()
            .tobytes()
        )

    return digest.hexdigest()


def _require_float_matrix(
    name: str,
    value: torch.Tensor,
    *,
    node_count: int | None = None,
    width: int | None = None,
    expected_device: torch.device | None = None,
    expected_dtype: torch.dtype | None = None,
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
    if any(
        int(dimension) <= 0
        for dimension in value.shape
    ):
        raise ValueError(
            f"{name} dimensions N and D must be strictly positive."
        )
    if value.dtype not in HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES:
        raise ValueError(
            f"{name} must use torch.float32 or torch.float64; "
            f"observed {value.dtype}."
        )
    if not bool(
        torch.isfinite(
            value
        ).all().item()
    ):
        raise ValueError(
            f"{name} must contain only finite values."
        )

    if (
        node_count is not None
        and int(value.shape[0]) != node_count
    ):
        raise ValueError(
            f"{name} must contain exactly {node_count} node rows; "
            f"observed {int(value.shape[0])}."
        )

    if (
        width is not None
        and int(value.shape[1]) != width
    ):
        raise ValueError(
            f"{name} width must equal {width}; observed "
            f"{int(value.shape[1])}."
        )

    if (
        expected_device is not None
        and value.device != expected_device
    ):
        raise ValueError(
            f"{name} must use device {expected_device}; observed "
            f"{value.device}."
        )

    if (
        expected_dtype is not None
        and value.dtype != expected_dtype
    ):
        raise ValueError(
            f"{name} must use dtype {expected_dtype}; observed "
            f"{value.dtype}."
        )


def _immutable_tensor_mapping(
    name: str,
    values: Mapping[str, torch.Tensor],
    *,
    node_count: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Mapping[str, torch.Tensor]:
    if not isinstance(values, Mapping):
        raise TypeError(
            f"{name} must be a mapping."
        )

    copied: dict[str, torch.Tensor] = {}

    for component_name, tensor in values.items():
        _require_nonempty_string(
            f"{name} key",
            component_name,
        )
        _require_float_matrix(
            f"{name}[{component_name!r}]",
            tensor,
            node_count=node_count,
            expected_device=device,
            expected_dtype=dtype,
        )
        copied[component_name] = tensor

    return MappingProxyType(
        copied
    )


# =============================================================================
# Phase 11 execution metadata
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryExecutionMetadata:
    """
    Immutable execution metadata for one complete Phase 11 memory assembly.

    This record summarizes, but does not duplicate, the completed Phase 10
    retrieval and query-fusion runs.
    """

    query_alignment_scope: HazardQueryAlignmentScope | str
    sequence_encoder_kind: TemporalSequenceEncoderKind | str

    cross_attention_execution_path: (
        HazardCrossAttentionExecutionPath
        | str
    )
    query_fusion_execution_path: (
        HazardMemoryFusionExecutionPath
        | str
    )

    fusion_policy: HazardQueriedMemoryFusionPolicy | str
    execution_path: HazardQueriedMemoryExecutionPath | str
    base_memory_source: HazardQueriedMemoryBaseSource | str

    training: bool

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

    preserve_components_for_diagnostics: bool

    generic_pooling_present: bool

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

    schema_version: str = (
        HAZARD_QUERIED_MEMORY_EXECUTION_METADATA_SCHEMA_VERSION
    )

    def __post_init__(self) -> None:
        alignment_scope = _normalize_alignment_scope(
            self.query_alignment_scope
        )
        encoder_kind = _normalize_encoder_kind(
            self.sequence_encoder_kind
        )
        cross_attention_path = (
            _normalize_cross_attention_path(
                self.cross_attention_execution_path
            )
        )
        query_fusion_path = (
            _normalize_query_fusion_path(
                self.query_fusion_execution_path
            )
        )
        fusion_policy = _normalize_fusion_policy(
            self.fusion_policy
        )
        execution_path = _normalize_execution_path(
            self.execution_path
        )
        base_source = _normalize_base_source(
            self.base_memory_source
        )

        for name, value in (
            ("training", self.training),
            (
                "query_alignment_executed",
                self.query_alignment_executed,
            ),
            (
                "cross_attention_invoked",
                self.cross_attention_invoked,
            ),
            (
                "attention_core_executed",
                self.attention_core_executed,
            ),
            (
                "query_fusion_invoked",
                self.query_fusion_invoked,
            ),
            (
                "memory_fusion_executed",
                self.memory_fusion_executed,
            ),
            (
                "base_memory_consumed",
                self.base_memory_consumed,
            ),
            (
                "concatenation_executed",
                self.concatenation_executed,
            ),
            (
                "projection_executed",
                self.projection_executed,
            ),
            (
                "residual_addition_executed",
                self.residual_addition_executed,
            ),
            (
                "gate_executed",
                self.gate_executed,
            ),
            (
                "preserve_components_for_diagnostics",
                self.preserve_components_for_diagnostics,
            ),
            (
                "generic_pooling_present",
                self.generic_pooling_present,
            ),
        ):
            _require_boolean(
                name,
                value,
            )

        for name, value in (
            ("node_count", self.node_count),
            ("graph_count", self.graph_count),
            ("query_dim", self.query_dim),
            ("sequence_dim", self.sequence_dim),
            ("retrieval_dim", self.retrieval_dim),
            ("queried_dim", self.queried_dim),
            ("output_dim", self.output_dim),
        ):
            _require_positive_int(
                name,
                value,
            )

        _require_nonnegative_int(
            "zero_history_node_count",
            self.zero_history_node_count,
        )
        if (
            self.zero_history_node_count
            > self.node_count
        ):
            raise ValueError(
                "zero_history_node_count cannot exceed node_count."
            )

        _require_optional_positive_int(
            "base_dim",
            self.base_dim,
        )
        _require_optional_positive_int(
            "concatenated_dim",
            self.concatenated_dim,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        if not self.query_alignment_executed:
            raise ValueError(
                "A completed Phase 11 execution must explicitly align or "
                "validate the hazard query."
            )
        if not self.cross_attention_invoked:
            raise ValueError(
                "A completed Phase 11 execution must invoke the Phase 10 "
                "cross-attention facade."
            )
        if not self.query_fusion_invoked:
            raise ValueError(
                "A completed Phase 11 execution must invoke the Phase 10 "
                "query-fusion stage."
            )

        expected_attention_core = (
            cross_attention_path
            == HazardCrossAttentionExecutionPath.STANDARD
        )
        if (
            self.attention_core_executed
            != expected_attention_core
        ):
            raise ValueError(
                "attention_core_executed must match the Phase 10 "
                "cross-attention execution path."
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

        if fusion_policy.value != execution_path.value:
            raise ValueError(
                "fusion_policy and execution_path must identify the same "
                "Phase 11 route."
            )

        if (
            fusion_policy
            == HazardQueriedMemoryFusionPolicy.LEARNED_SIGMOID_BLEND
        ):
            raise NotImplementedError(
                "learned_sigmoid_blend is recognized but not implemented "
                "until its gate contract is frozen."
            )

        if (
            fusion_policy
            == HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        ):
            if self.memory_fusion_executed:
                raise ValueError(
                    "queried_only must not execute memory-fusion arithmetic."
                )
            if self.base_memory_consumed:
                raise ValueError(
                    "queried_only must not consume generic pooled memory."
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
                    "queried_only must skip every Phase 11 numerical stage."
                )
            if self.concatenated_dim is not None:
                raise ValueError(
                    "queried_only requires concatenated_dim=None."
                )
            if self.output_dim != self.queried_dim:
                raise ValueError(
                    "queried_only requires output_dim == queried_dim."
                )

        elif (
            fusion_policy
            == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
        ):
            if not self.generic_pooling_present:
                raise ValueError(
                    "residual_add requires generic pooled memory."
                )
            if not self.memory_fusion_executed:
                raise ValueError(
                    "residual_add must execute memory fusion."
                )
            if not self.base_memory_consumed:
                raise ValueError(
                    "residual_add must consume generic pooled memory."
                )
            if not self.residual_addition_executed:
                raise ValueError(
                    "residual_add must execute residual addition."
                )
            if any(
                (
                    self.concatenation_executed,
                    self.projection_executed,
                    self.gate_executed,
                )
            ):
                raise ValueError(
                    "residual_add must not execute concatenation, "
                    "projection, or gating."
                )
            if self.concatenated_dim is not None:
                raise ValueError(
                    "residual_add requires concatenated_dim=None."
                )
            if (
                self.base_dim != self.queried_dim
                or self.output_dim != self.queried_dim
            ):
                raise ValueError(
                    "residual_add requires "
                    "base_dim == queried_dim == output_dim."
                )

        else:
            if not self.generic_pooling_present:
                raise ValueError(
                    "concatenate_project requires generic pooled memory."
                )
            if not self.memory_fusion_executed:
                raise ValueError(
                    "concatenate_project must execute memory fusion."
                )
            if not self.base_memory_consumed:
                raise ValueError(
                    "concatenate_project must consume generic pooled memory."
                )
            if not self.concatenation_executed:
                raise ValueError(
                    "concatenate_project must execute concatenation."
                )
            if not self.projection_executed:
                raise ValueError(
                    "concatenate_project must execute projection."
                )
            if any(
                (
                    self.residual_addition_executed,
                    self.gate_executed,
                )
            ):
                raise ValueError(
                    "concatenate_project must not execute residual addition "
                    "or gating."
                )
            expected_concat_dim = (
                int(self.base_dim)
                + self.queried_dim
            )
            if self.concatenated_dim != expected_concat_dim:
                raise ValueError(
                    "concatenated_dim must equal base_dim + queried_dim."
                )

        object.__setattr__(
            self,
            "query_alignment_scope",
            alignment_scope,
        )
        object.__setattr__(
            self,
            "sequence_encoder_kind",
            encoder_kind,
        )
        object.__setattr__(
            self,
            "cross_attention_execution_path",
            cross_attention_path,
        )
        object.__setattr__(
            self,
            "query_fusion_execution_path",
            query_fusion_path,
        )
        object.__setattr__(
            self,
            "fusion_policy",
            fusion_policy,
        )
        object.__setattr__(
            self,
            "execution_path",
            execution_path,
        )
        object.__setattr__(
            self,
            "base_memory_source",
            base_source,
        )

    @property
    def base_memory_available(self) -> bool:
        return self.generic_pooling_present

    @property
    def all_zero_history(self) -> bool:
        return (
            self.zero_history_node_count
            == self.node_count
        )

    @property
    def standard_attention_path(self) -> bool:
        return (
            self.cross_attention_execution_path
            == HazardCrossAttentionExecutionPath.STANDARD
        )

    @property
    def all_zero_attention_shortcut(self) -> bool:
        return (
            self.cross_attention_execution_path
            == HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
        )

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "query_alignment_scope": (
                self.query_alignment_scope.value
            ),
            "sequence_encoder_kind": (
                self.sequence_encoder_kind.value
            ),
            "cross_attention_execution_path": (
                self.cross_attention_execution_path.value
            ),
            "query_fusion_execution_path": (
                self.query_fusion_execution_path.value
            ),
            "fusion_policy": self.fusion_policy.value,
            "execution_path": self.execution_path.value,
            "base_memory_source": self.base_memory_source.value,
            "training": self.training,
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
            "preserve_components_for_diagnostics": (
                self.preserve_components_for_diagnostics
            ),
            "generic_pooling_present": (
                self.generic_pooling_present
            ),
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "zero_history_node_count": (
                self.zero_history_node_count
            ),
            "query_dim": self.query_dim,
            "sequence_dim": self.sequence_dim,
            "retrieval_dim": self.retrieval_dim,
            "queried_dim": self.queried_dim,
            "base_dim": self.base_dim,
            "concatenated_dim": self.concatenated_dim,
            "output_dim": self.output_dim,
            "encoder_neutrality_policy": (
                HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY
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
# Public Phase 11 output
# =============================================================================


def _expected_base_memory(
    source_queried_memory: Phase10HazardQueriedMemory,
) -> torch.Tensor | None:
    return (
        source_queried_memory
        .source_urban_memory
        .generic_pooled_memory
    )


def _expected_direct_source_lineages(
    source_queried_memory: Phase10HazardQueriedMemory,
    fusion_policy: HazardQueriedMemoryFusionPolicy,
) -> tuple[str, ...]:
    source_lineages = [
        source_queried_memory.lineage_fingerprint(),
    ]

    if (
        fusion_policy
        in {
            HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        }
    ):
        temporal_pooling = (
            source_queried_memory
            .source_urban_memory
            .temporal_pooling
        )
        if temporal_pooling is None:
            raise ValueError(
                "The selected Phase 11 policy requires generic temporal "
                "pooling."
            )
        source_lineages.append(
            temporal_pooling.lineage_fingerprint()
        )

    return tuple(
        source_lineages
    )


def _validate_computation_alignment(
    *,
    computation_provenance: MemoryComputationProvenance,
    source_queried_memory: Phase10HazardQueriedMemory,
    fusion_policy: HazardQueriedMemoryFusionPolicy,
) -> None:
    lineage = computation_provenance.lineage

    expected_sources = _expected_direct_source_lineages(
        source_queried_memory,
        fusion_policy,
    )
    if (
        lineage.source_lineage_fingerprints
        != expected_sources
    ):
        raise ValueError(
            "Phase 11 computation lineage must list the exact direct "
            "source lineages in canonical order."
        )

    expected_node_axis = (
        source_queried_memory
        .source_urban_memory
        .alignment_fingerprint()
    )
    if (
        lineage.node_axis_fingerprint
        != expected_node_axis
    ):
        raise ValueError(
            "Phase 11 lineage.node_axis_fingerprint must match the exact "
            "UrbanMemory node axis."
        )

    expected_temporal_axis = (
        source_queried_memory
        .source_urban_memory
        .temporal_alignment_fingerprint()
    )
    if (
        lineage.temporal_axis_fingerprint
        != expected_temporal_axis
    ):
        raise ValueError(
            "Phase 11 lineage.temporal_axis_fingerprint must match the "
            "exact UrbanMemory temporal alignment."
        )

    expected_feature_axis = (
        source_queried_memory
        .source_urban_memory
        .feature_axis
        .fingerprint()
    )
    if (
        lineage.feature_axis_fingerprint
        is not None
        and lineage.feature_axis_fingerprint
        != expected_feature_axis
    ):
        raise ValueError(
            "Phase 11 lineage.feature_axis_fingerprint must match the "
            "source historical feature axis when supplied."
        )


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryOutput:
    """
    Final encoder-neutral Phase 11 memory representation.

    ``source_queried_memory`` is the exact public output of the completed
    Phase 10 query-fusion run.

    ``base_memory`` preserves availability of generic pooled memory. When
    present, it must be the exact tensor attached to the same source
    ``UrbanMemory``. Presence does not imply that the selected policy consumes
    it.
    """

    source_queried_memory: Phase10HazardQueriedMemory

    base_memory: torch.Tensor | None
    final_memory: torch.Tensor

    fusion_policy: HazardQueriedMemoryFusionPolicy | str
    computation_provenance: MemoryComputationProvenance

    fusion_components: Mapping[
        str,
        torch.Tensor,
    ] = field(
        default_factory=dict
    )

    memory_name: str = (
        "orchestrated_hazard_queried_memory"
    )

    schema_version: str = (
        HAZARD_QUERIED_MEMORY_OUTPUT_SCHEMA_VERSION
    )

    def __post_init__(self) -> None:
        if not isinstance(
            self.source_queried_memory,
            Phase10HazardQueriedMemory,
        ):
            raise TypeError(
                "source_queried_memory must be the shared Phase 10 "
                "HazardQueriedMemory."
            )

        fusion_policy = _normalize_fusion_policy(
            self.fusion_policy
        )
        if (
            fusion_policy
            == HazardQueriedMemoryFusionPolicy.LEARNED_SIGMOID_BLEND
        ):
            raise NotImplementedError(
                "learned_sigmoid_blend is recognized but not implemented "
                "until its gate contract is frozen."
            )

        expected_base = _expected_base_memory(
            self.source_queried_memory
        )

        if expected_base is None:
            if self.base_memory is not None:
                raise ValueError(
                    "base_memory must be None when source UrbanMemory has no "
                    "generic temporal pooling."
                )
        elif self.base_memory is not expected_base:
            raise ValueError(
                "base_memory must be the exact generic_pooled_memory tensor "
                "preserved by source UrbanMemory."
            )

        if self.base_memory is not None:
            _require_float_matrix(
                "base_memory",
                self.base_memory,
                node_count=self.node_count,
                expected_device=self.device,
                expected_dtype=self.dtype,
            )

        _require_float_matrix(
            "final_memory",
            self.final_memory,
            node_count=self.node_count,
            expected_device=self.device,
            expected_dtype=self.dtype,
        )

        if not isinstance(
            self.computation_provenance,
            MemoryComputationProvenance,
        ):
            raise TypeError(
                "computation_provenance must be a "
                "MemoryComputationProvenance."
            )

        frozen_components = _immutable_tensor_mapping(
            "fusion_components",
            self.fusion_components,
            node_count=self.node_count,
            device=self.device,
            dtype=self.dtype,
        )

        if (
            fusion_policy
            == HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        ):
            if (
                self.final_memory
                is not self.queried_memory
            ):
                raise ValueError(
                    "queried_only requires final_memory to preserve the "
                    "exact queried-memory tensor identity."
                )
            if frozen_components:
                raise ValueError(
                    "queried_only must not retain synthetic fusion "
                    "components."
                )

        elif (
            fusion_policy
            == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
        ):
            if self.base_memory is None:
                raise ValueError(
                    "residual_add requires generic pooled base memory."
                )
            if (
                self.base_dim != self.queried_dim
                or self.output_dim != self.queried_dim
            ):
                raise ValueError(
                    "residual_add requires "
                    "base_dim == queried_dim == output_dim."
                )

            expected_final = (
                self.base_memory
                + self.queried_memory
            )
            if not torch.equal(
                self.final_memory,
                expected_final,
            ):
                raise ValueError(
                    "residual_add final_memory must equal "
                    "base_memory + queried_memory exactly."
                )

        else:
            if self.base_memory is None:
                raise ValueError(
                    "concatenate_project requires generic pooled base memory."
                )

            concatenated = frozen_components.get(
                "concatenated_memory"
            )
            if concatenated is not None:
                expected_concatenated = torch.cat(
                    (
                        self.base_memory,
                        self.queried_memory,
                    ),
                    dim=-1,
                )
                if not torch.equal(
                    concatenated,
                    expected_concatenated,
                ):
                    raise ValueError(
                        "fusion_components['concatenated_memory'] must use "
                        "base-then-queried concatenation order."
                    )

            projected = frozen_components.get(
                "projected_memory"
            )
            if (
                projected is not None
                and projected is not self.final_memory
            ):
                raise ValueError(
                    "fusion_components['projected_memory'] must preserve "
                    "the exact final_memory tensor identity."
                )

        _validate_computation_alignment(
            computation_provenance=(
                self.computation_provenance
            ),
            source_queried_memory=(
                self.source_queried_memory
            ),
            fusion_policy=fusion_policy,
        )

        _require_nonempty_string(
            "memory_name",
            self.memory_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        object.__setattr__(
            self,
            "fusion_policy",
            fusion_policy,
        )
        object.__setattr__(
            self,
            "fusion_components",
            frozen_components,
        )

    # ------------------------------------------------------------------
    # Exact source access
    # ------------------------------------------------------------------

    @property
    def source_urban_memory(self) -> UrbanMemory:
        return (
            self.source_queried_memory
            .source_urban_memory
        )

    @property
    def source_hazard_query(self):
        return (
            self.source_queried_memory
            .source_hazard_query
        )

    @property
    def node_hazard_query(self) -> torch.Tensor:
        return (
            self.source_queried_memory
            .node_hazard_query
        )

    @property
    def retrieval(self) -> TemporalQueryRetrievalOutput:
        return (
            self.source_queried_memory
            .retrieval
        )

    @property
    def queried_memory(self) -> torch.Tensor:
        return (
            self.source_queried_memory
            .fused_memory
        )

    @property
    def retrieved_context(self) -> torch.Tensor:
        return (
            self.source_queried_memory
            .retrieved_context
        )

    @property
    def sequence_encoding(self):
        return (
            self.source_urban_memory
            .sequence_encoding
        )

    @property
    def temporal_pooling(self):
        return (
            self.source_urban_memory
            .temporal_pooling
        )

    # ------------------------------------------------------------------
    # Dimensions and alignment
    # ------------------------------------------------------------------

    @property
    def node_count(self) -> int:
        return (
            self.source_queried_memory
            .node_count
        )

    @property
    def item_count(self) -> int:
        return self.node_count

    @property
    def query_dim(self) -> int:
        return (
            self.source_queried_memory
            .query_dim
        )

    @property
    def retrieval_dim(self) -> int:
        return (
            self.source_queried_memory
            .retrieval_dim
        )

    @property
    def queried_dim(self) -> int:
        return (
            self.source_queried_memory
            .fused_dim
        )

    @property
    def base_dim(self) -> int | None:
        if self.base_memory is None:
            return None

        return int(
            self.base_memory.shape[1]
        )

    @property
    def output_dim(self) -> int:
        return int(
            self.final_memory.shape[1]
        )

    @property
    def final_dim(self) -> int:
        return self.output_dim

    @property
    def device(self) -> torch.device:
        return (
            self.source_queried_memory
            .device
        )

    @property
    def dtype(self) -> torch.dtype:
        return (
            self.source_queried_memory
            .dtype
        )

    @property
    def node_axis(self):
        return (
            self.source_urban_memory
            .node_axis
        )

    @property
    def feature_axis(self):
        return (
            self.source_urban_memory
            .feature_axis
        )

    @property
    def temporal_coordinates(self):
        return (
            self.source_urban_memory
            .temporal_coordinates
        )

    @property
    def node_batch_index(self) -> torch.Tensor:
        return (
            self.source_urban_memory
            .node_batch_index
        )

    @property
    def graph_count(self) -> int:
        return (
            self.source_urban_memory
            .graph_count
        )

    @property
    def alignment_scope(self) -> HazardQueryAlignmentScope:
        return (
            self.source_queried_memory
            .alignment_scope
        )

    @property
    def sequence_encoder_kind(self) -> TemporalSequenceEncoderKind:
        return (
            self.source_urban_memory
            .sequence_encoding
            .encoder_kind
        )

    @property
    def has_base_memory(self) -> bool:
        return self.base_memory is not None

    @property
    def base_memory_consumed(self) -> bool:
        return (
            self.fusion_policy
            in {
                HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
                HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
            }
        )

    # ------------------------------------------------------------------
    # Provenance convenience
    # ------------------------------------------------------------------

    @property
    def architecture_fingerprint(self) -> str:
        return (
            self.computation_provenance
            .architecture_fingerprint
        )

    @property
    def parameter_snapshot_fingerprint(
        self,
    ) -> str | None:
        return (
            self.computation_provenance
            .parameter_snapshot_fingerprint
        )

    @property
    def computation_lineage_fingerprint(self) -> str:
        return (
            self.computation_provenance
            .lineage_fingerprint
        )

    def alignment_fingerprint(self) -> str:
        return (
            self.source_urban_memory
            .alignment_fingerprint()
        )

    def temporal_alignment_fingerprint(self) -> str:
        return (
            self.source_urban_memory
            .temporal_alignment_fingerprint()
        )

    def query_alignment_fingerprint(self) -> str:
        return (
            self.source_queried_memory
            .query_alignment_fingerprint()
        )

    # ------------------------------------------------------------------
    # Deterministic identities
    # ------------------------------------------------------------------

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "memory_name": self.memory_name,
            "fusion_policy": self.fusion_policy.value,
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "query_dim": self.query_dim,
            "retrieval_dim": self.retrieval_dim,
            "queried_dim": self.queried_dim,
            "base_dim": self.base_dim,
            "output_dim": self.output_dim,
            "has_base_memory": self.has_base_memory,
            "base_memory_consumed": (
                self.base_memory_consumed
            ),
            "sequence_encoder_kind": (
                self.sequence_encoder_kind.value
            ),
            "alignment_scope": (
                self.alignment_scope.value
            ),
            "fusion_component_names": sorted(
                self.fusion_components
            ),
            "source_queried_memory_lineage_fingerprint": (
                self.source_queried_memory
                .lineage_fingerprint()
            ),
            "base_memory_source_lineage_fingerprint": (
                self.temporal_pooling.lineage_fingerprint()
                if self.temporal_pooling is not None
                else None
            ),
            "architecture_fingerprint": (
                self.architecture_fingerprint
            ),
            "parameter_snapshot_fingerprint": (
                self.parameter_snapshot_fingerprint
            ),
            "computation_lineage_fingerprint": (
                self.computation_lineage_fingerprint
            ),
            "concatenation_order": (
                HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER
            ),
            "scientific_interpretation": (
                HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION
            ),
        }

    def semantic_fingerprint(self) -> str:
        return _fingerprint(
            self.semantic_dict()
        )

    def value_fingerprint(self) -> str:
        tensors: dict[str, torch.Tensor] = {
            "final_memory": self.final_memory,
        }

        if self.base_memory is not None:
            tensors["base_memory"] = self.base_memory

        for name, tensor in self.fusion_components.items():
            tensors[
                f"fusion_component::{name}"
            ] = tensor

        return _fingerprint(
            {
                "source_queried_memory_value_fingerprint": (
                    self.source_queried_memory
                    .value_fingerprint()
                ),
                "local_tensor_fingerprint": (
                    _tensor_fingerprint(
                        tensors
                    )
                ),
            }
        )

    def lineage_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_queried_memory_lineage_fingerprint": (
                self.source_queried_memory
                .lineage_fingerprint()
            ),
            "computation_provenance_fingerprint": (
                self.computation_provenance
                .fingerprint()
            ),
            "query_alignment_fingerprint": (
                self.query_alignment_fingerprint()
            ),
            "alignment_fingerprint": (
                self.alignment_fingerprint()
            ),
            "semantic_fingerprint": (
                self.semantic_fingerprint()
            ),
            "value_fingerprint": (
                self.value_fingerprint()
            ),
        }

    def lineage_fingerprint(self) -> str:
        return _fingerprint(
            self.lineage_dict()
        )

    def fingerprint(self) -> str:
        return self.lineage_fingerprint()

    # ------------------------------------------------------------------
    # Validated reconstruction
    # ------------------------------------------------------------------

    def to(
        self,
        device: torch.device | str,
        *,
        source_queried_memory: (
            Phase10HazardQueriedMemory
            | None
        ) = None,
        non_blocking: bool = False,
    ) -> Self:
        """
        Move the complete Phase 11 public output.

        A rich run should pass the already moved Phase 10 public output through
        ``source_queried_memory`` so exact source identities are reconstructed
        once.

        When no replacement is supplied, this method delegates movement to the
        shared Phase 10 schema, which may require the metadata-preserving hazard
        query to have been moved upstream first.

        A device request such as ``"cuda"`` does not specify a CUDA index.
        PyTorch resolves it to a concrete device such as ``cuda:0``. Therefore,
        an unspecified requested index accepts the concrete index selected by
        PyTorch, while an explicitly requested index must match exactly.
        """

        requested_device = torch.device(
            device
        )

        moved_source = source_queried_memory

        if moved_source is None:
            moved_source = (
                self.source_queried_memory.to(
                    requested_device,
                    non_blocking=non_blocking,
                )
            )
        elif not isinstance(
            moved_source,
            Phase10HazardQueriedMemory,
        ):
            raise TypeError(
                "source_queried_memory must be a Phase 10 "
                "HazardQueriedMemory or None."
            )

        observed_device = moved_source.device

        device_type_matches = (
            observed_device.type
            == requested_device.type
        )
        device_index_matches = (
            requested_device.index is None
            or observed_device.index
            == requested_device.index
        )

        if not (
            device_type_matches
            and device_index_matches
        ):
            raise ValueError(
                "The supplied moved source_queried_memory is not on the "
                "requested device. "
                f"Requested {requested_device}; observed {observed_device}."
            )

        # Use the concrete device selected by PyTorch. For a request such as
        # ``cuda``, this will normally be ``cuda:0``.
        resolved_device = observed_device

        moved_base = (
            moved_source
            .source_urban_memory
            .generic_pooled_memory
        )

        moved_components = {
            name: tensor.to(
                device=resolved_device,
                non_blocking=non_blocking,
            )
            for name, tensor in (
                self.fusion_components.items()
            )
        }

        if (
            self.fusion_policy
            == HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        ):
            moved_final = (
                moved_source.fused_memory
            )
        else:
            moved_final = self.final_memory.to(
                device=resolved_device,
                non_blocking=non_blocking,
            )

        if (
            "projected_memory"
            in moved_components
            and self.fusion_components[
                "projected_memory"
            ] is self.final_memory
        ):
            moved_components[
                "projected_memory"
            ] = moved_final

        return type(self)(
            source_queried_memory=moved_source,
            base_memory=moved_base,
            final_memory=moved_final,
            fusion_policy=self.fusion_policy,
            computation_provenance=(
                self.computation_provenance
            ),
            fusion_components=moved_components,
            memory_name=self.memory_name,
            schema_version=self.schema_version,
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
# Rich completed Phase 11 run
# =============================================================================


def _validate_run_metadata_alignment(
    *,
    public_output: HazardQueriedMemoryOutput,
    source_query_fusion_run: HazardMemoryFusionRun,
    execution_metadata: HazardQueriedMemoryExecutionMetadata,
) -> None:
    source_cross_attention_run = (
        source_query_fusion_run
        .source_cross_attention_run
    )

    if (
        execution_metadata.query_alignment_scope
        != source_cross_attention_run
        .execution_metadata
        .query_alignment_scope
    ):
        raise ValueError(
            "Phase 11 metadata query alignment scope must match the "
            "completed Phase 10 retrieval run."
        )

    if (
        execution_metadata.sequence_encoder_kind
        != public_output.sequence_encoder_kind
    ):
        raise ValueError(
            "Phase 11 metadata sequence encoder kind must match the source "
            "UrbanMemory."
        )

    if (
        execution_metadata.cross_attention_execution_path
        != source_cross_attention_run
        .execution_metadata
        .execution_path
    ):
        raise ValueError(
            "Phase 11 metadata cross-attention path must match the source "
            "retrieval run."
        )

    if (
        execution_metadata.query_fusion_execution_path
        != source_query_fusion_run
        .execution_metadata
        .execution_path
    ):
        raise ValueError(
            "Phase 11 metadata query-fusion path must match the source "
            "Phase 10 fusion run."
        )

    if (
        execution_metadata.training
        != source_cross_attention_run
        .execution_metadata
        .training
        or execution_metadata.training
        != source_query_fusion_run
        .execution_metadata
        .training
    ):
        raise ValueError(
            "Phase 11 and both completed Phase 10 stages must share one "
            "training state."
        )

    expected_base_source = (
        HazardQueriedMemoryBaseSource.GENERIC_POOLED_MEMORY
        if public_output.has_base_memory
        else HazardQueriedMemoryBaseSource.NONE
    )
    if (
        execution_metadata.base_memory_source
        != expected_base_source
    ):
        raise ValueError(
            "Phase 11 metadata base-memory source must match public output."
        )

    if (
        execution_metadata.fusion_policy
        != public_output.fusion_policy
    ):
        raise ValueError(
            "Phase 11 metadata fusion policy must match public output."
        )

    if (
        execution_metadata.node_count
        != public_output.node_count
    ):
        raise ValueError(
            "Phase 11 metadata node_count must match public output."
        )
    if (
        execution_metadata.graph_count
        != public_output.graph_count
    ):
        raise ValueError(
            "Phase 11 metadata graph_count must match public output."
        )
    if (
        execution_metadata.zero_history_node_count
        != source_cross_attention_run
        .execution_metadata
        .zero_history_node_count
    ):
        raise ValueError(
            "Phase 11 zero-history count must match Phase 10 retrieval."
        )

    expected_dimensions = {
        "query_dim": public_output.query_dim,
        "sequence_dim": (
            public_output
            .source_urban_memory
            .sequence_hidden_dim
        ),
        "retrieval_dim": public_output.retrieval_dim,
        "queried_dim": public_output.queried_dim,
        "base_dim": public_output.base_dim,
        "output_dim": public_output.output_dim,
    }

    for name, expected in expected_dimensions.items():
        observed = getattr(
            execution_metadata,
            name,
        )
        if observed != expected:
            raise ValueError(
                f"Phase 11 metadata {name} must match public output; "
                f"expected {expected}, observed {observed}."
            )

    expected_concat_dim = (
        (
            int(public_output.base_dim)
            + public_output.queried_dim
        )
        if (
            public_output.fusion_policy
            == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        )
        else None
    )
    if (
        execution_metadata.concatenated_dim
        != expected_concat_dim
    ):
        raise ValueError(
            "Phase 11 metadata concatenated_dim does not match public "
            "output."
        )


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryRun:
    """
    Rich completed Phase 11 orchestration run.

    The exact Phase 10 ``HazardMemoryFusionRun`` is retained. Diagnostics and
    downstream stages must consume this completed run instead of rerunning
    retrieval or either fusion stage.
    """

    public_output: HazardQueriedMemoryOutput
    source_query_fusion_run: HazardMemoryFusionRun
    execution_metadata: HazardQueriedMemoryExecutionMetadata

    run_name: str = (
        "hazard_queried_memory_run"
    )

    schema_version: str = (
        HAZARD_QUERIED_MEMORY_RUN_SCHEMA_VERSION
    )

    def __post_init__(self) -> None:
        if not isinstance(
            self.public_output,
            HazardQueriedMemoryOutput,
        ):
            raise TypeError(
                "public_output must be a HazardQueriedMemoryOutput."
            )

        if not isinstance(
            self.source_query_fusion_run,
            HazardMemoryFusionRun,
        ):
            raise TypeError(
                "source_query_fusion_run must be a completed Phase 10 "
                "HazardMemoryFusionRun."
            )

        if not isinstance(
            self.execution_metadata,
            HazardQueriedMemoryExecutionMetadata,
        ):
            raise TypeError(
                "execution_metadata must be "
                "HazardQueriedMemoryExecutionMetadata."
            )

        _require_nonempty_string(
            "run_name",
            self.run_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        if (
            self.public_output
            .source_queried_memory
            is not self
            .source_query_fusion_run
            .public_output
        ):
            raise ValueError(
                "HazardQueriedMemoryOutput must preserve the exact public "
                "output from source_query_fusion_run."
            )

        _validate_run_metadata_alignment(
            public_output=self.public_output,
            source_query_fusion_run=(
                self.source_query_fusion_run
            ),
            execution_metadata=(
                self.execution_metadata
            ),
        )

    # ------------------------------------------------------------------
    # Exact completed source chain
    # ------------------------------------------------------------------

    @property
    def source_cross_attention_run(
        self,
    ) -> HazardCrossAttentionRun:
        return (
            self.source_query_fusion_run
            .source_cross_attention_run
        )

    @property
    def source_queried_memory(
        self,
    ) -> Phase10HazardQueriedMemory:
        return (
            self.public_output
            .source_queried_memory
        )

    @property
    def source_urban_memory(self) -> UrbanMemory:
        return (
            self.public_output
            .source_urban_memory
        )

    @property
    def source_hazard_query(self):
        return (
            self.public_output
            .source_hazard_query
        )

    @property
    def node_hazard_query(self) -> torch.Tensor:
        return (
            self.public_output
            .node_hazard_query
        )

    @property
    def retrieval(self) -> TemporalQueryRetrievalOutput:
        return (
            self.public_output
            .retrieval
        )

    @property
    def queried_memory(self) -> torch.Tensor:
        return (
            self.public_output
            .queried_memory
        )

    @property
    def base_memory(self) -> torch.Tensor | None:
        return (
            self.public_output
            .base_memory
        )

    @property
    def final_memory(self) -> torch.Tensor:
        return (
            self.public_output
            .final_memory
        )

    # ------------------------------------------------------------------
    # Dimensions and runtime
    # ------------------------------------------------------------------

    @property
    def node_count(self) -> int:
        return (
            self.public_output
            .node_count
        )

    @property
    def graph_count(self) -> int:
        return (
            self.public_output
            .graph_count
        )

    @property
    def query_dim(self) -> int:
        return (
            self.public_output
            .query_dim
        )

    @property
    def retrieval_dim(self) -> int:
        return (
            self.public_output
            .retrieval_dim
        )

    @property
    def queried_dim(self) -> int:
        return (
            self.public_output
            .queried_dim
        )

    @property
    def base_dim(self) -> int | None:
        return (
            self.public_output
            .base_dim
        )

    @property
    def output_dim(self) -> int:
        return (
            self.public_output
            .output_dim
        )

    @property
    def device(self) -> torch.device:
        return (
            self.public_output
            .device
        )

    @property
    def dtype(self) -> torch.dtype:
        return (
            self.public_output
            .dtype
        )

    @property
    def fusion_policy(
        self,
    ) -> HazardQueriedMemoryFusionPolicy:
        return (
            self.public_output
            .fusion_policy
        )

    @property
    def sequence_encoder_kind(
        self,
    ) -> TemporalSequenceEncoderKind:
        return (
            self.public_output
            .sequence_encoder_kind
        )

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------

    @property
    def architecture_fingerprint(self) -> str:
        return (
            self.public_output
            .architecture_fingerprint
        )

    @property
    def parameter_snapshot_fingerprint(
        self,
    ) -> str | None:
        return (
            self.public_output
            .parameter_snapshot_fingerprint
        )

    @property
    def computation_lineage_fingerprint(self) -> str:
        return (
            self.public_output
            .computation_lineage_fingerprint
        )

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "query_dim": self.query_dim,
            "retrieval_dim": self.retrieval_dim,
            "queried_dim": self.queried_dim,
            "base_dim": self.base_dim,
            "output_dim": self.output_dim,
            "fusion_policy": self.fusion_policy.value,
            "sequence_encoder_kind": (
                self.sequence_encoder_kind.value
            ),
            "execution_metadata_fingerprint": (
                self.execution_metadata
                .fingerprint()
            ),
            "source_query_fusion_run_lineage_fingerprint": (
                self.source_query_fusion_run
                .lineage_fingerprint()
            ),
            "public_output_lineage_fingerprint": (
                self.public_output
                .lineage_fingerprint()
            ),
            "scientific_interpretation": (
                HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION
            ),
        }

    def semantic_fingerprint(self) -> str:
        return _fingerprint(
            self.semantic_dict()
        )

    def value_fingerprint(self) -> str:
        return (
            self.public_output
            .value_fingerprint()
        )

    def lineage_dict(self) -> dict[str, Any]:
        return {
            "semantic": self.semantic_dict(),
            "architecture_fingerprint": (
                self.architecture_fingerprint
            ),
            "parameter_snapshot_fingerprint": (
                self.parameter_snapshot_fingerprint
            ),
            "computation_lineage_fingerprint": (
                self.computation_lineage_fingerprint
            ),
            "value_fingerprint": (
                self.value_fingerprint()
            ),
        }

    def lineage_fingerprint(self) -> str:
        return _fingerprint(
            self.lineage_dict()
        )

    def fingerprint(self) -> str:
        return self.lineage_fingerprint()

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> Self:
        moved_query_fusion_run = (
            self.source_query_fusion_run
            .to(
                device,
                non_blocking=non_blocking,
            )
        )

        moved_public_output = (
            self.public_output
            .to(
                device,
                source_queried_memory=(
                    moved_query_fusion_run
                    .public_output
                ),
                non_blocking=non_blocking,
            )
        )

        return type(self)(
            public_output=moved_public_output,
            source_query_fusion_run=(
                moved_query_fusion_run
            ),
            execution_metadata=(
                self.execution_metadata
            ),
            run_name=self.run_name,
            schema_version=self.schema_version,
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
# Compact aliases
# =============================================================================


HazardConditionedMemoryOutput = HazardQueriedMemoryOutput
FinalHazardQueriedMemory = HazardQueriedMemoryOutput

HazardQueriedMemoryMetadata = (
    HazardQueriedMemoryExecutionMetadata
)
HazardQueriedMemoryResult = HazardQueriedMemoryRun
HazardConditionedMemoryRun = HazardQueriedMemoryRun

Phase11HazardMemoryFusionPolicy = (
    HazardQueriedMemoryFusionPolicy
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Schema identity and boundary.
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCHEMAS_VERSION",
    "HAZARD_QUERIED_MEMORY_EXECUTION_METADATA_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_OUTPUT_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_RUN_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERIED_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_BASE_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_BASE_AVAILABILITY_POLICY",
    "HAZARD_QUERIED_MEMORY_INITIAL_FUSION_POLICY",
    "HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER",
    "HAZARD_QUERIED_MEMORY_RESIDUAL_POLICY",
    "HAZARD_QUERIED_MEMORY_BLEND_POLICY",
    "HAZARD_QUERIED_MEMORY_PARAMETER_POLICY",
    "HAZARD_QUERIED_MEMORY_EXECUTION_COUNT_POLICY",
    "HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY",
    "HAZARD_QUERIED_MEMORY_COMPONENT_RETENTION_POLICY",
    "HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION",
    "HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES",

    # Controlled vocabularies.
    "HazardQueriedMemoryFusionPolicy",
    "CANONICAL_HAZARD_QUERIED_MEMORY_FUSION_POLICIES",
    "IMPLEMENTED_HAZARD_QUERIED_MEMORY_FUSION_POLICIES",
    "HazardQueriedMemoryExecutionPath",
    "CANONICAL_HAZARD_QUERIED_MEMORY_EXECUTION_PATHS",
    "HazardQueriedMemoryBaseSource",
    "CANONICAL_HAZARD_QUERIED_MEMORY_BASE_SOURCES",

    # Main schemas.
    "HazardQueriedMemoryExecutionMetadata",
    "HazardQueriedMemoryOutput",
    "HazardQueriedMemoryRun",

    # Compact aliases.
    "HazardConditionedMemoryOutput",
    "FinalHazardQueriedMemory",
    "HazardQueriedMemoryMetadata",
    "HazardQueriedMemoryResult",
    "HazardConditionedMemoryRun",
    "Phase11HazardMemoryFusionPolicy",
)
