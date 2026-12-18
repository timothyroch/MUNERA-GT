"""
Phase 11 generic-memory versus hazard-queried-memory fusion.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                hazard_queried_memory/
                    memory_fusion.py

This module consumes exactly one already-completed Phase 10
``HazardMemoryFusionRun`` and constructs the final Phase 11
``HazardQueriedMemoryOutput`` and optional rich ``HazardQueriedMemoryRun``.

The Phase 10 and Phase 11 fusion stages are different abstraction levels.

Phase 10 query fusion
    Combines the retrieved temporal context with the node-aligned hazard
    query, producing the shared Phase 10 ``HazardQueriedMemory``.

Phase 11 memory fusion
    Optionally combines that completed hazard-queried representation with the
    exact generic pooled memory retained by the same ``UrbanMemory``.

Frozen initial policies
-----------------------
``queried_only``
    final_memory is queried_memory

    This is a zero-arithmetic, zero-parameter identity route. The exact Phase
    10 fused-memory tensor is reused.

``residual_add``
    final_memory = base_memory + queried_memory

    This route owns zero parameters. It requires:

        base_dim == queried_dim == output_dim

    Silent projection is forbidden.

``concatenate_project``
    concatenated_memory = cat(
        [base_memory, queried_memory],
        dim=-1,
    )
    final_memory = projection(concatenated_memory)

    Concatenation order is always base memory first and queried memory second.
    The only learned operation is one explicit ``Linear(B + P, F)``.

``learned_sigmoid_blend``
    The vocabulary value is recognized by the schemas but deliberately
    rejected here until gate granularity, gate inputs, branch projections,
    identifiability, and diagnostic exposure are frozen.

Execution and provenance
------------------------
Validation order is frozen:

1. validate module configuration and registered structure;
2. validate one completed Phase 10 fusion run;
3. validate its existing query alignment without a second gather;
4. validate module/source dimensions, device, dtype, and training state;
5. validate an optional explicit parameter snapshot;
6. execute exactly one Phase 11 policy;
7. build immutable execution metadata and computation provenance;
8. build the public output and rich run.

Parameter snapshots are explicit and optional. Ordinary forward execution does
not hash parameters. When a snapshot is supplied, it is checked before any
Phase 11 arithmetic.

Boundary
--------
This module does not:

- accept raw ``UrbanMemory`` and ``HazardQueryEncoding`` independently;
- encode hazards;
- perform graph-to-node query alignment;
- run temporal cross-attention;
- rerun Phase 10 query fusion;
- implement hidden residual projections;
- implement gating, FiLM, or a fusion MLP;
- apply dropout;
- alter zero-history rows beyond the selected explicit fusion policy.

Interpretation
--------------
The final tensor is a learned model representation. It is not a causal hazard
effect, calibrated uncertainty, or direct raw-feature importance score.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Any, Final, TypeAlias

import torch
from torch import nn

from ...hazard.cross_attention.schemas import (
    HazardCrossAttentionExecutionPath,
    HazardMemoryFusionRun,
)
from ..schemas.provenance import (
    MemoryArchitectureProvenance,
    MemoryComputationProvenance,
    MemoryExecutionLineage,
    MemoryParameterSnapshotProvenance,
)
from .query_alignment import (
    HazardQueriedMemoryQueryAlignment,
    build_hazard_queried_memory_query_alignment,
)
from .schemas import (
    HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER,
    HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY,
    HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION,
    HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES,
    HazardQueriedMemoryBaseSource,
    HazardQueriedMemoryExecutionMetadata,
    HazardQueriedMemoryExecutionPath,
    HazardQueriedMemoryFusionPolicy,
    HazardQueriedMemoryOutput,
    HazardQueriedMemoryRun,
)


# =============================================================================
# Implementation identity and frozen policies
# =============================================================================


HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME: Final[str] = (
    "hazard_queried_memory_fusion"
)

HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_KIND: Final[str] = (
    "phase11_generic_and_hazard_queried_memory_fusion"
)

HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_PIPELINE: Final[
    tuple[str, ...]
] = (
    "validate_module_configuration",
    "validate_completed_phase10_query_fusion_run",
    "validate_existing_query_alignment_without_regather",
    "validate_module_source_compatibility",
    "validate_optional_parameter_snapshot",
    "execute_exactly_one_phase11_fusion_policy",
    "construct_execution_metadata",
    "construct_computation_provenance",
    "construct_public_output",
    "construct_optional_rich_run",
)

HAZARD_QUERIED_MEMORY_FUSION_INITIAL_POLICY_SET: Final[
    tuple[str, ...]
] = (
    HazardQueriedMemoryFusionPolicy.QUERIED_ONLY.value,
    HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD.value,
    HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT.value,
)

HAZARD_QUERIED_MEMORY_FUSION_QUERIED_ONLY_POLICY: Final[str] = (
    "exact_phase10_queried_memory_tensor_identity_with_zero_arithmetic"
)

HAZARD_QUERIED_MEMORY_FUSION_RESIDUAL_POLICY: Final[str] = (
    "exact_base_plus_queried_with_equal_widths_and_no_projection"
)

HAZARD_QUERIED_MEMORY_FUSION_CONCATENATE_POLICY: Final[str] = (
    "base_then_queried_concatenation_followed_by_one_explicit_linear"
)

HAZARD_QUERIED_MEMORY_FUSION_BLEND_POLICY: Final[str] = (
    "recognized_but_rejected_until_gate_contract_is_frozen"
)

HAZARD_QUERIED_MEMORY_FUSION_PARAMETER_POLICY: Final[str] = (
    "zero_parameters_for_queried_only_and_residual_add_one_linear_for_concatenate_project"
)

HAZARD_QUERIED_MEMORY_FUSION_SOURCE_POLICY: Final[str] = (
    "consume_one_completed_phase10_hazard_memory_fusion_run_without_reexecution"
)

HAZARD_QUERIED_MEMORY_FUSION_ALIGNMENT_POLICY: Final[str] = (
    "validate_existing_phase10_alignment_without_second_graph_to_node_gather"
)

HAZARD_QUERIED_MEMORY_FUSION_BASE_SOURCE_POLICY: Final[str] = (
    "exact_optional_urban_memory_generic_pooled_memory"
)

HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_RETENTION_POLICY: Final[str] = (
    "queried_only_retains_no_components_residual_may_retain_inputs_concat_may_retain_concatenated_and_projected"
)

HAZARD_QUERIED_MEMORY_FUSION_SNAPSHOT_POLICY: Final[str] = (
    "explicit_optional_snapshot_validated_before_phase11_arithmetic"
)

HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_COUNT_POLICY: Final[str] = (
    "phase11_fusion_arithmetic_executes_at_most_once_per_call"
)

HAZARD_QUERIED_MEMORY_FUSION_TRAINING_STATE_POLICY: Final[str] = (
    "phase11_module_and_completed_phase10_runs_share_one_train_eval_state"
)

HAZARD_QUERIED_MEMORY_FUSION_DROPOUT_POLICY: Final[str] = "disabled"

HAZARD_QUERIED_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_hazard_conditioned_memory_not_causal_effect_or_explanation"
)


# =============================================================================
# Public aliases
# =============================================================================


HazardQueriedMemoryFusionParameterSnapshot: TypeAlias = (
    MemoryParameterSnapshotProvenance
    | None
)

HazardQueriedMemoryFusionOutput: TypeAlias = (
    HazardQueriedMemoryOutput
)


# =============================================================================
# Generic validation and fingerprint helpers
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


def _require_optional_positive_int(
    name: str,
    value: int | None,
) -> None:
    if value is not None:
        _require_positive_int(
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


def _normalize_policy(
    value: HazardQueriedMemoryFusionPolicy | str,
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
            f"Unknown Phase 11 fusion policy {value!r}."
        ) from error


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
    _validate_json_value(
        name,
        value,
    )


def _merge_metadata(
    base: Mapping[str, Any],
    extra: Mapping[str, Any] | None,
    *,
    name: str,
) -> dict[str, Any]:
    _validate_metadata_mapping(
        name,
        extra,
    )

    merged = dict(base)
    if extra is None:
        return merged

    collisions = set(merged).intersection(extra)
    if collisions:
        raise ValueError(
            f"{name} cannot replace frozen metadata keys: "
            f"{sorted(collisions)}."
        )

    merged.update(extra)
    return merged


def _to_plain_json_value(
    value: Any,
) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _to_plain_json_value(child)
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
            _to_plain_json_value(child)
            for child in value
        ]
    return value


def _canonical_json(
    payload: Mapping[str, Any],
) -> str:
    return json.dumps(
        _to_plain_json_value(payload),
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


def _tensor_bytes(
    tensor: torch.Tensor,
) -> bytes:
    if tensor.is_meta:
        raise ValueError(
            "Parameter snapshots cannot include meta tensors."
        )
    if tensor.layout != torch.strided:
        raise ValueError(
            "Parameter snapshots require strided tensors."
        )

    canonical = (
        tensor
        .detach()
        .cpu()
        .contiguous()
    )
    return (
        canonical
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )


def _module_parameter_snapshot_fingerprint(
    module: nn.Module,
    *,
    architecture_fingerprint: str,
) -> str:
    digest = sha256()
    digest.update(
        architecture_fingerprint.encode(
            "utf-8"
        )
    )

    for name, tensor in sorted(
        module.state_dict().items()
    ):
        digest.update(
            name.encode(
                "utf-8"
            )
        )
        digest.update(
            str(tensor.dtype).encode(
                "utf-8"
            )
        )
        digest.update(
            _canonical_json(
                {
                    "shape": list(tensor.shape),
                }
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            _tensor_bytes(tensor)
        )

    return digest.hexdigest()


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
    if value.dtype not in HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES:
        raise ValueError(
            f"{name} must use torch.float32 or torch.float64."
        )
    if not bool(
        torch.isfinite(value).all().item()
    ):
        raise ValueError(
            f"{name} must contain only finite values."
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
                "HazardQueriedMemoryFusion and every registered child must "
                "share one train/eval state; child "
                f"{name!r} has training={child.training}, expected "
                f"{expected}."
            )


def _validate_source_run(
    source_query_fusion_run: HazardMemoryFusionRun,
) -> None:
    if not isinstance(
        source_query_fusion_run,
        HazardMemoryFusionRun,
    ):
        raise TypeError(
            "source_query_fusion_run must be a completed Phase 10 "
            "HazardMemoryFusionRun."
        )


# =============================================================================
# Frozen configuration
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryFusionConfig:
    """
    Frozen Phase 11 memory-fusion configuration.

    ``queried_dim`` and ``base_dim`` remain module construction arguments
    because they are source-interface dimensions. ``output_dim`` and policy
    behavior belong to the frozen configuration.
    """

    policy: HazardQueriedMemoryFusionPolicy | str
    output_dim: int

    preserve_components_for_diagnostics: bool = True
    use_bias: bool = True

    implementation_version: str = (
        HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION
    )

    def __post_init__(self) -> None:
        policy = _normalize_policy(
            self.policy
        )
        _require_positive_int(
            "output_dim",
            self.output_dim,
        )
        _require_boolean(
            "preserve_components_for_diagnostics",
            self.preserve_components_for_diagnostics,
        )
        _require_boolean(
            "use_bias",
            self.use_bias,
        )
        _require_nonempty_string(
            "implementation_version",
            self.implementation_version,
        )

        if (
            policy
            == HazardQueriedMemoryFusionPolicy.LEARNED_SIGMOID_BLEND
        ):
            raise NotImplementedError(
                "learned_sigmoid_blend is recognized but not implemented "
                "until its gate contract is frozen."
            )

        object.__setattr__(
            self,
            "policy",
            policy,
        )

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.value,
            "output_dim": self.output_dim,
            "preserve_components_for_diagnostics": (
                self.preserve_components_for_diagnostics
            ),
            "use_bias": self.use_bias,
            "implementation_version": (
                self.implementation_version
            ),
            "dropout_policy": (
                HAZARD_QUERIED_MEMORY_FUSION_DROPOUT_POLICY
            ),
            "encoder_neutrality_policy": (
                HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY
            ),
        }

    def fingerprint(self) -> str:
        return _fingerprint(
            self.semantic_dict()
        )


# =============================================================================
# Dimension and parameter contracts
# =============================================================================


def validate_hazard_queried_memory_fusion_dimensions(
    config: HazardQueriedMemoryFusionConfig,
    *,
    queried_dim: int,
    base_dim: int | None,
) -> None:
    """Validate the complete frozen dimension contract."""

    if not isinstance(
        config,
        HazardQueriedMemoryFusionConfig,
    ):
        raise TypeError(
            "config must be a HazardQueriedMemoryFusionConfig."
        )

    _require_positive_int(
        "queried_dim",
        queried_dim,
    )
    _require_optional_positive_int(
        "base_dim",
        base_dim,
    )

    if (
        config.policy
        == HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
    ):
        if config.output_dim != queried_dim:
            raise ValueError(
                "queried_only requires output_dim == queried_dim."
            )
        return

    if base_dim is None:
        raise ValueError(
            f"{config.policy.value} requires generic pooled base memory."
        )

    if (
        config.policy
        == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
    ):
        if not (
            base_dim
            == queried_dim
            == config.output_dim
        ):
            raise ValueError(
                "residual_add requires "
                "base_dim == queried_dim == output_dim."
            )
        return

    if (
        config.policy
        == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    ):
        return

    raise NotImplementedError(
        f"Unsupported Phase 11 fusion policy "
        f"{config.policy.value!r}."
    )


def expected_hazard_queried_memory_fusion_parameter_count(
    config: HazardQueriedMemoryFusionConfig,
    *,
    queried_dim: int,
    base_dim: int | None,
) -> int:
    """Return the exact parameter count for the frozen Phase 11 policy."""

    validate_hazard_queried_memory_fusion_dimensions(
        config,
        queried_dim=queried_dim,
        base_dim=base_dim,
    )

    if (
        config.policy
        != HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    ):
        return 0

    assert base_dim is not None
    input_dim = base_dim + queried_dim
    return (
        config.output_dim * input_dim
        + (
            config.output_dim
            if config.use_bias
            else 0
        )
    )


def hazard_queried_memory_fusion_architecture_metadata(
    config: HazardQueriedMemoryFusionConfig,
    *,
    queried_dim: int,
    base_dim: int | None,
) -> dict[str, Any]:
    """Return the frozen architecture payload used for fingerprints."""

    validate_hazard_queried_memory_fusion_dimensions(
        config,
        queried_dim=queried_dim,
        base_dim=base_dim,
    )

    return {
        "component_name": (
            HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME
        ),
        "component_kind": (
            HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_KIND
        ),
        "implementation_version": (
            config.implementation_version
        ),
        "policy": config.policy.value,
        "queried_dim": queried_dim,
        "base_dim": base_dim,
        "output_dim": config.output_dim,
        "concatenated_dim": (
            (
                int(base_dim)
                + queried_dim
            )
            if (
                config.policy
                == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
            )
            else None
        ),
        "use_bias": config.use_bias,
        "preserve_components_for_diagnostics": (
            config.preserve_components_for_diagnostics
        ),
        "expected_parameter_count": (
            expected_hazard_queried_memory_fusion_parameter_count(
                config,
                queried_dim=queried_dim,
                base_dim=base_dim,
            )
        ),
        "concatenation_order": (
            HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER
        ),
        "queried_only_policy": (
            HAZARD_QUERIED_MEMORY_FUSION_QUERIED_ONLY_POLICY
        ),
        "residual_policy": (
            HAZARD_QUERIED_MEMORY_FUSION_RESIDUAL_POLICY
        ),
        "concatenate_policy": (
            HAZARD_QUERIED_MEMORY_FUSION_CONCATENATE_POLICY
        ),
        "dropout_policy": (
            HAZARD_QUERIED_MEMORY_FUSION_DROPOUT_POLICY
        ),
        "scientific_interpretation": (
            HAZARD_QUERIED_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION
        ),
    }


def hazard_queried_memory_fusion_architecture_fingerprint(
    config: HazardQueriedMemoryFusionConfig,
    *,
    queried_dim: int,
    base_dim: int | None,
) -> str:
    """Return the stable architecture fingerprint."""

    return _fingerprint(
        hazard_queried_memory_fusion_architecture_metadata(
            config,
            queried_dim=queried_dim,
            base_dim=base_dim,
        )
    )


# =============================================================================
# Tensor-level policy helpers
# =============================================================================


def validate_residual_add_inputs(
    base_memory: torch.Tensor,
    queried_memory: torch.Tensor,
) -> None:
    """Validate exact ``[N,D] + [N,D]`` Phase 11 residual operands."""

    if not isinstance(base_memory, torch.Tensor):
        raise TypeError(
            "base_memory must be a tensor."
        )
    if not isinstance(queried_memory, torch.Tensor):
        raise TypeError(
            "queried_memory must be a tensor."
        )
    if queried_memory.ndim != 2:
        raise ValueError(
            "queried_memory must have shape [N,D]."
        )

    _validate_floating_matrix(
        "base_memory",
        base_memory,
        node_count=int(queried_memory.shape[0]),
        width=int(queried_memory.shape[1]),
        expected_device=queried_memory.device,
        expected_dtype=queried_memory.dtype,
    )
    _validate_floating_matrix(
        "queried_memory",
        queried_memory,
        node_count=int(queried_memory.shape[0]),
        width=int(queried_memory.shape[1]),
        expected_device=queried_memory.device,
        expected_dtype=queried_memory.dtype,
    )


def residual_add_hazard_queried_memory(
    base_memory: torch.Tensor,
    queried_memory: torch.Tensor,
) -> torch.Tensor:
    """Return ``base_memory + queried_memory`` exactly once."""

    validate_residual_add_inputs(
        base_memory,
        queried_memory,
    )

    final_memory = (
        base_memory
        + queried_memory
    )

    if tuple(final_memory.shape) != tuple(
        queried_memory.shape
    ):
        raise RuntimeError(
            "Residual fusion changed the queried-memory shape."
        )
    if final_memory.device != queried_memory.device:
        raise RuntimeError(
            "Residual fusion changed the tensor device."
        )
    if final_memory.dtype != queried_memory.dtype:
        raise RuntimeError(
            "Residual fusion changed the tensor dtype."
        )
    if not bool(
        torch.isfinite(final_memory).all().item()
    ):
        raise ValueError(
            "Residual fused memory must remain finite."
        )

    return final_memory


def validate_concatenate_inputs(
    base_memory: torch.Tensor,
    queried_memory: torch.Tensor,
) -> None:
    """Validate base and queried tensors before canonical concatenation."""

    if not isinstance(base_memory, torch.Tensor):
        raise TypeError(
            "base_memory must be a tensor."
        )
    if not isinstance(queried_memory, torch.Tensor):
        raise TypeError(
            "queried_memory must be a tensor."
        )
    if queried_memory.ndim != 2:
        raise ValueError(
            "queried_memory must have shape [N,P]."
        )
    if base_memory.ndim != 2:
        raise ValueError(
            "base_memory must have shape [N,B]."
        )

    _validate_floating_matrix(
        "queried_memory",
        queried_memory,
        node_count=int(queried_memory.shape[0]),
        width=int(queried_memory.shape[1]),
        expected_device=queried_memory.device,
        expected_dtype=queried_memory.dtype,
    )
    _validate_floating_matrix(
        "base_memory",
        base_memory,
        node_count=int(queried_memory.shape[0]),
        width=int(base_memory.shape[1]),
        expected_device=queried_memory.device,
        expected_dtype=queried_memory.dtype,
    )


def concatenate_hazard_queried_memory_inputs(
    base_memory: torch.Tensor,
    queried_memory: torch.Tensor,
) -> torch.Tensor:
    """Concatenate in the frozen base-then-queried order."""

    validate_concatenate_inputs(
        base_memory,
        queried_memory,
    )

    concatenated = torch.cat(
        (
            base_memory,
            queried_memory,
        ),
        dim=-1,
    )

    expected_width = (
        int(base_memory.shape[1])
        + int(queried_memory.shape[1])
    )
    if tuple(concatenated.shape) != (
        int(queried_memory.shape[0]),
        expected_width,
    ):
        raise RuntimeError(
            "Canonical Phase 11 concatenation produced an invalid shape."
        )
    if concatenated.device != queried_memory.device:
        raise RuntimeError(
            "Canonical Phase 11 concatenation changed the tensor device."
        )
    if concatenated.dtype != queried_memory.dtype:
        raise RuntimeError(
            "Canonical Phase 11 concatenation changed the tensor dtype."
        )
    if not bool(
        torch.isfinite(concatenated).all().item()
    ):
        raise ValueError(
            "Concatenated Phase 11 memory must remain finite."
        )

    return concatenated


def validate_projected_memory(
    projected_memory: torch.Tensor,
    *,
    node_count: int,
    output_dim: int,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
) -> None:
    """Validate the explicit ``[N,F]`` concatenate-projection output."""

    _require_positive_int(
        "node_count",
        node_count,
    )
    _require_positive_int(
        "output_dim",
        output_dim,
    )
    _validate_floating_matrix(
        "projected_memory",
        projected_memory,
        node_count=node_count,
        width=output_dim,
        expected_device=expected_device,
        expected_dtype=expected_dtype,
    )


# =============================================================================
# Execution metadata and provenance
# =============================================================================


def build_hazard_queried_memory_fusion_execution_metadata(
    *,
    source_query_fusion_run: HazardMemoryFusionRun,
    alignment: HazardQueriedMemoryQueryAlignment,
    config: HazardQueriedMemoryFusionConfig,
    queried_dim: int,
    base_dim: int | None,
    training: bool,
) -> HazardQueriedMemoryExecutionMetadata:
    """Build immutable metadata for one completed Phase 11 fusion call."""

    _validate_source_run(
        source_query_fusion_run
    )
    if not isinstance(
        alignment,
        HazardQueriedMemoryQueryAlignment,
    ):
        raise TypeError(
            "alignment must be a HazardQueriedMemoryQueryAlignment."
        )
    if (
        alignment.source_query_fusion_run
        is not source_query_fusion_run
    ):
        raise ValueError(
            "alignment must retain the exact supplied Phase 10 fusion run."
        )
    _require_boolean(
        "training",
        training,
    )

    validate_hazard_queried_memory_fusion_dimensions(
        config,
        queried_dim=queried_dim,
        base_dim=base_dim,
    )

    source_cross_attention_run = (
        source_query_fusion_run
        .source_cross_attention_run
    )

    observed_queried_dim = (
        source_query_fusion_run
        .public_output
        .fused_dim
    )
    if observed_queried_dim != queried_dim:
        raise ValueError(
            "queried_dim must match the completed Phase 10 fused-memory "
            "width."
        )

    source_base_memory = (
        source_query_fusion_run
        .source_urban_memory
        .generic_pooled_memory
    )
    observed_base_dim = (
        int(source_base_memory.shape[1])
        if source_base_memory is not None
        else None
    )
    if observed_base_dim != base_dim:
        raise ValueError(
            "base_dim must match the exact optional generic pooled-memory "
            "width preserved by the completed Phase 10 source."
        )

    source_training = (
        source_query_fusion_run
        .execution_metadata
        .training
    )
    retrieval_training = (
        source_cross_attention_run
        .execution_metadata
        .training
    )
    if source_training != retrieval_training:
        raise ValueError(
            "The completed Phase 10 retrieval and query-fusion runs must "
            "share one training state."
        )
    if training != source_training:
        raise ValueError(
            "training must match the completed Phase 10 run state."
        )

    policy = config.policy
    residual = (
        policy
        == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
    )
    concatenate = (
        policy
        == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
    )
    base_present = base_dim is not None

    return HazardQueriedMemoryExecutionMetadata(
        query_alignment_scope=(
            alignment.alignment_scope
        ),
        sequence_encoder_kind=(
            source_query_fusion_run
            .source_urban_memory
            .sequence_encoding
            .encoder_kind
        ),
        cross_attention_execution_path=(
            source_cross_attention_run
            .execution_metadata
            .execution_path
        ),
        query_fusion_execution_path=(
            source_query_fusion_run
            .execution_metadata
            .execution_path
        ),
        fusion_policy=policy,
        execution_path=(
            HazardQueriedMemoryExecutionPath(
                policy.value
            )
        ),
        base_memory_source=(
            HazardQueriedMemoryBaseSource.GENERIC_POOLED_MEMORY
            if base_present
            else HazardQueriedMemoryBaseSource.NONE
        ),
        training=training,
        query_alignment_executed=True,
        cross_attention_invoked=True,
        attention_core_executed=(
            source_cross_attention_run
            .execution_metadata
            .execution_path
            == HazardCrossAttentionExecutionPath.STANDARD
        ),
        query_fusion_invoked=True,
        memory_fusion_executed=(
            residual
            or concatenate
        ),
        base_memory_consumed=(
            residual
            or concatenate
        ),
        concatenation_executed=concatenate,
        projection_executed=concatenate,
        residual_addition_executed=residual,
        gate_executed=False,
        preserve_components_for_diagnostics=(
            config.preserve_components_for_diagnostics
        ),
        generic_pooling_present=base_present,
        node_count=alignment.node_count,
        graph_count=alignment.graph_count,
        zero_history_node_count=(
            source_cross_attention_run
            .execution_metadata
            .zero_history_node_count
        ),
        query_dim=alignment.query_dim,
        sequence_dim=(
            source_query_fusion_run
            .source_urban_memory
            .sequence_hidden_dim
        ),
        retrieval_dim=(
            source_query_fusion_run
            .retrieval_dim
        ),
        queried_dim=queried_dim,
        base_dim=base_dim,
        concatenated_dim=(
            (
                int(base_dim)
                + queried_dim
            )
            if concatenate
            else None
        ),
        output_dim=config.output_dim,
    )


def build_hazard_queried_memory_fusion_computation_provenance(
    *,
    source_query_fusion_run: HazardMemoryFusionRun,
    alignment: HazardQueriedMemoryQueryAlignment,
    config: HazardQueriedMemoryFusionConfig,
    queried_dim: int,
    base_dim: int | None,
    execution_metadata: HazardQueriedMemoryExecutionMetadata,
    parameter_snapshot: HazardQueriedMemoryFusionParameterSnapshot,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
) -> MemoryComputationProvenance:
    """Construct the validated Phase 11 computation-provenance bundle."""

    _validate_source_run(
        source_query_fusion_run
    )
    if not isinstance(
        alignment,
        HazardQueriedMemoryQueryAlignment,
    ):
        raise TypeError(
            "alignment must be a HazardQueriedMemoryQueryAlignment."
        )
    if not isinstance(
        execution_metadata,
        HazardQueriedMemoryExecutionMetadata,
    ):
        raise TypeError(
            "execution_metadata must be "
            "HazardQueriedMemoryExecutionMetadata."
        )
    if (
        alignment.source_query_fusion_run
        is not source_query_fusion_run
    ):
        raise ValueError(
            "alignment must retain the exact supplied Phase 10 fusion run."
        )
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

    expected_path = HazardQueriedMemoryExecutionPath(
        config.policy.value
    )
    comparisons = (
        (
            "fusion_policy",
            execution_metadata.fusion_policy,
            config.policy,
        ),
        (
            "execution_path",
            execution_metadata.execution_path,
            expected_path,
        ),
        (
            "queried_dim",
            execution_metadata.queried_dim,
            queried_dim,
        ),
        (
            "base_dim",
            execution_metadata.base_dim,
            base_dim,
        ),
        (
            "output_dim",
            execution_metadata.output_dim,
            config.output_dim,
        ),
        (
            "preserve_components_for_diagnostics",
            execution_metadata
            .preserve_components_for_diagnostics,
            config.preserve_components_for_diagnostics,
        ),
    )
    for name, observed, expected in comparisons:
        if observed != expected:
            raise ValueError(
                f"execution_metadata.{name} does not match the Phase 11 "
                "fusion configuration or source dimensions."
            )

    architecture_payload = (
        hazard_queried_memory_fusion_architecture_metadata(
            config,
            queried_dim=queried_dim,
            base_dim=base_dim,
        )
    )
    architecture_fingerprint = _fingerprint(
        architecture_payload
    )
    configuration_fingerprint = (
        config.fingerprint()
    )

    architecture_metadata = _merge_metadata(
        architecture_payload,
        extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    source_lineages = [
        source_query_fusion_run
        .public_output
        .lineage_fingerprint()
    ]
    if (
        config.policy
        in {
            HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
            HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
        }
    ):
        temporal_pooling = (
            source_query_fusion_run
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

    lineage_payload = {
        "fusion_policy": config.policy.value,
        "execution_path": (
            execution_metadata.execution_path.value
        ),
        "query_alignment_scope": (
            execution_metadata.query_alignment_scope.value
        ),
        "query_alignment_fingerprint": (
            alignment.alignment_fingerprint
        ),
        "cross_attention_execution_path": (
            execution_metadata
            .cross_attention_execution_path
            .value
        ),
        "query_fusion_execution_path": (
            execution_metadata
            .query_fusion_execution_path
            .value
        ),
        "training": execution_metadata.training,
        "base_memory_present": (
            execution_metadata.generic_pooling_present
        ),
        "base_memory_consumed": (
            execution_metadata.base_memory_consumed
        ),
        "memory_fusion_executed": (
            execution_metadata.memory_fusion_executed
        ),
        "concatenation_executed": (
            execution_metadata.concatenation_executed
        ),
        "projection_executed": (
            execution_metadata.projection_executed
        ),
        "residual_addition_executed": (
            execution_metadata.residual_addition_executed
        ),
        "gate_executed": (
            execution_metadata.gate_executed
        ),
        "node_count": execution_metadata.node_count,
        "graph_count": execution_metadata.graph_count,
        "zero_history_node_count": (
            execution_metadata.zero_history_node_count
        ),
        "queried_dim": queried_dim,
        "base_dim": base_dim,
        "output_dim": config.output_dim,
        "concatenation_order": (
            HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER
        ),
        "scientific_interpretation": (
            HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION
        ),
    }
    lineage_metadata = _merge_metadata(
        lineage_payload,
        extra_lineage_metadata,
        name="extra_lineage_metadata",
    )

    source_memory = (
        source_query_fusion_run
        .source_urban_memory
    )

    architecture = MemoryArchitectureProvenance(
        component_name=(
            HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME
        ),
        component_kind=(
            HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_KIND
        ),
        architecture_fingerprint=(
            architecture_fingerprint
        ),
        configuration_fingerprint=(
            configuration_fingerprint
        ),
        implementation_version=(
            config.implementation_version
        ),
        architecture_metadata=(
            architecture_metadata
        ),
    )

    lineage = MemoryExecutionLineage(
        operation_name=(
            HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME
        ),
        source_lineage_fingerprints=tuple(
            source_lineages
        ),
        architecture_fingerprint=(
            architecture_fingerprint
        ),
        parameter_snapshot_fingerprint=(
            parameter_snapshot
            .parameter_snapshot_fingerprint
            if parameter_snapshot is not None
            else None
        ),
        configuration_fingerprint=(
            configuration_fingerprint
        ),
        node_axis_fingerprint=(
            source_memory.alignment_fingerprint()
        ),
        temporal_axis_fingerprint=(
            source_memory
            .temporal_alignment_fingerprint()
        ),
        feature_axis_fingerprint=(
            source_memory
            .feature_axis
            .fingerprint()
        ),
        lineage_metadata=(
            lineage_metadata
        ),
    )

    return MemoryComputationProvenance(
        architecture=architecture,
        lineage=lineage,
        parameter_snapshot=parameter_snapshot,
    )


# =============================================================================
# Public Phase 11 fusion module
# =============================================================================


class HazardQueriedMemoryFusion(
    nn.Module
):
    """
    Separate Phase 11 generic-memory versus queried-memory fusion module.

    Parameters
    ----------
    config:
        Frozen Phase 11 fusion configuration.

    queried_dim:
        Width ``P`` of the completed Phase 10 fused memory.

    base_dim:
        Width ``B`` of optional generic pooled memory. It may be ``None`` only
        for ``queried_only``.

    projection:
        Optional explicitly supplied ``Linear(B + P, F)``. It is accepted only
        for ``concatenate_project``. Other policies require ``None``.
    """

    config: HazardQueriedMemoryFusionConfig
    queried_dim: int
    base_dim: int | None
    projection: nn.Linear | None

    def __init__(
        self,
        config: HazardQueriedMemoryFusionConfig,
        *,
        queried_dim: int,
        base_dim: int | None,
        projection: nn.Linear | None = None,
    ) -> None:
        super().__init__()

        if not isinstance(
            config,
            HazardQueriedMemoryFusionConfig,
        ):
            raise TypeError(
                "config must be a HazardQueriedMemoryFusionConfig."
            )
        _require_positive_int(
            "queried_dim",
            queried_dim,
        )
        _require_optional_positive_int(
            "base_dim",
            base_dim,
        )

        validate_hazard_queried_memory_fusion_dimensions(
            config,
            queried_dim=queried_dim,
            base_dim=base_dim,
        )

        self.config = config
        self.queried_dim = queried_dim
        self.base_dim = base_dim

        if (
            config.policy
            == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
        ):
            assert base_dim is not None
            expected_input_dim = (
                base_dim
                + queried_dim
            )

            if projection is None:
                projection = nn.Linear(
                    expected_input_dim,
                    config.output_dim,
                    bias=config.use_bias,
                )

            if not isinstance(
                projection,
                nn.Linear,
            ):
                raise TypeError(
                    "projection must be an nn.Linear or None."
                )

            self.projection = projection
        else:
            if projection is not None:
                raise ValueError(
                    f"{config.policy.value} must not register a projection."
                )
            self.projection = None

        self.validate_configuration()

    # ------------------------------------------------------------------
    # Stable architecture inspection
    # ------------------------------------------------------------------

    @property
    def policy(
        self,
    ) -> HazardQueriedMemoryFusionPolicy:
        return self.config.policy

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    @property
    def concatenated_dim(self) -> int | None:
        if not self.is_concatenate_project:
            return None

        assert self.base_dim is not None
        return (
            self.base_dim
            + self.queried_dim
        )

    @property
    def preserves_components(self) -> bool:
        return (
            self.config
            .preserve_components_for_diagnostics
        )

    @property
    def is_queried_only(self) -> bool:
        return (
            self.policy
            == HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        )

    @property
    def is_residual_add(self) -> bool:
        return (
            self.policy
            == HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD
        )

    @property
    def is_concatenate_project(self) -> bool:
        return (
            self.policy
            == HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT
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
    def parameter_device(
        self,
    ) -> torch.device | None:
        if self.projection is None:
            return None
        return self.projection.weight.device

    @property
    def parameter_dtype(
        self,
    ) -> torch.dtype | None:
        if self.projection is None:
            return None
        return self.projection.weight.dtype

    @property
    def architecture_fingerprint(self) -> str:
        return (
            hazard_queried_memory_fusion_architecture_fingerprint(
                self.config,
                queried_dim=self.queried_dim,
                base_dim=self.base_dim,
            )
        )

    # ------------------------------------------------------------------
    # Configuration and parameter snapshots
    # ------------------------------------------------------------------

    def validate_configuration(self) -> None:
        validate_hazard_queried_memory_fusion_dimensions(
            self.config,
            queried_dim=self.queried_dim,
            base_dim=self.base_dim,
        )

        expected_parameter_count = (
            expected_hazard_queried_memory_fusion_parameter_count(
                self.config,
                queried_dim=self.queried_dim,
                base_dim=self.base_dim,
            )
        )

        if self.is_concatenate_project:
            if not isinstance(
                self.projection,
                nn.Linear,
            ):
                raise TypeError(
                    "concatenate_project requires one nn.Linear projection."
                )

            assert self.concatenated_dim is not None
            if (
                self.projection.in_features
                != self.concatenated_dim
            ):
                raise ValueError(
                    "projection.in_features must equal "
                    "base_dim + queried_dim."
                )
            if (
                self.projection.out_features
                != self.output_dim
            ):
                raise ValueError(
                    "projection.out_features must equal output_dim."
                )
            if (
                (self.projection.bias is not None)
                != self.config.use_bias
            ):
                raise ValueError(
                    "projection bias presence must match config.use_bias."
                )
        elif self.projection is not None:
            raise ValueError(
                f"{self.policy.value} must keep projection=None."
            )

        if self.parameter_count != expected_parameter_count:
            raise ValueError(
                "HazardQueriedMemoryFusion parameter count does not match "
                "the frozen architecture; expected "
                f"{expected_parameter_count}, observed "
                f"{self.parameter_count}."
            )

        _validate_uniform_training_state(
            self
        )

    def parameter_snapshot_fingerprint(self) -> str:
        return _module_parameter_snapshot_fingerprint(
            self,
            architecture_fingerprint=(
                self.architecture_fingerprint
            ),
        )

    def build_parameter_snapshot(
        self,
        *,
        checkpoint_id: str | None = None,
        checkpoint_fingerprint: str | None = None,
        training_step: int | None = None,
    ) -> MemoryParameterSnapshotProvenance:
        """Explicitly hash the current Phase 11 fusion parameters."""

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

        return MemoryParameterSnapshotProvenance(
            parameter_snapshot_fingerprint=(
                self.parameter_snapshot_fingerprint()
            ),
            checkpoint_id=checkpoint_id,
            checkpoint_fingerprint=(
                checkpoint_fingerprint
            ),
            training_step=training_step,
            parameter_count=self.parameter_count,
            trainable_parameter_count=(
                self.trainable_parameter_count
            ),
        )

    def validate_parameter_snapshot(
        self,
        parameter_snapshot: (
            HazardQueriedMemoryFusionParameterSnapshot
        ),
    ) -> None:
        """Validate one optional explicit snapshot before arithmetic."""

        if parameter_snapshot is None:
            return
        if not isinstance(
            parameter_snapshot,
            MemoryParameterSnapshotProvenance,
        ):
            raise TypeError(
                "parameter_snapshot must be a "
                "MemoryParameterSnapshotProvenance or None."
            )

        if (
            parameter_snapshot.parameter_count
            is not None
            and parameter_snapshot.parameter_count
            != self.parameter_count
        ):
            raise ValueError(
                "parameter_snapshot.parameter_count does not match the "
                "current Phase 11 fusion module."
            )

        if (
            parameter_snapshot.trainable_parameter_count
            is not None
            and parameter_snapshot.trainable_parameter_count
            != self.trainable_parameter_count
        ):
            raise ValueError(
                "parameter_snapshot.trainable_parameter_count does not "
                "match the current Phase 11 fusion module."
            )

        if (
            parameter_snapshot
            .parameter_snapshot_fingerprint
            != self.parameter_snapshot_fingerprint()
        ):
            raise ValueError(
                "parameter_snapshot is stale or belongs to a different "
                "Phase 11 fusion module."
            )

    # ------------------------------------------------------------------
    # Completed source compatibility
    # ------------------------------------------------------------------

    def validate_source_run(
        self,
        source_query_fusion_run: HazardMemoryFusionRun,
    ) -> HazardQueriedMemoryQueryAlignment:
        """
        Validate one completed Phase 10 source and return its alignment record.
        """

        _validate_source_run(
            source_query_fusion_run
        )
        self.validate_configuration()

        alignment = (
            build_hazard_queried_memory_query_alignment(
                source_query_fusion_run
            )
        )

        queried_memory = (
            source_query_fusion_run
            .public_output
            .fused_memory
        )
        base_memory = (
            source_query_fusion_run
            .source_urban_memory
            .generic_pooled_memory
        )

        _validate_floating_matrix(
            "queried_memory",
            queried_memory,
            node_count=alignment.node_count,
            width=self.queried_dim,
            expected_device=alignment.device,
            expected_dtype=alignment.dtype,
        )

        observed_base_dim = (
            int(base_memory.shape[1])
            if base_memory is not None
            else None
        )
        if observed_base_dim != self.base_dim:
            raise ValueError(
                "The source generic pooled-memory width does not match "
                "the configured base_dim."
            )

        if base_memory is not None:
            assert self.base_dim is not None
            _validate_floating_matrix(
                "base_memory",
                base_memory,
                node_count=alignment.node_count,
                width=self.base_dim,
                expected_device=alignment.device,
                expected_dtype=alignment.dtype,
            )

        if (
            self.policy
            in {
                HazardQueriedMemoryFusionPolicy.RESIDUAL_ADD,
                HazardQueriedMemoryFusionPolicy.CONCATENATE_PROJECT,
            }
            and base_memory is None
        ):
            raise ValueError(
                f"{self.policy.value} requires generic pooled base memory."
            )

        source_training = (
            source_query_fusion_run
            .execution_metadata
            .training
        )
        retrieval_training = (
            source_query_fusion_run
            .source_cross_attention_run
            .execution_metadata
            .training
        )
        if source_training != retrieval_training:
            raise ValueError(
                "The completed Phase 10 retrieval and query-fusion runs "
                "must share one training state."
            )
        if self.training != source_training:
            raise ValueError(
                "HazardQueriedMemoryFusion training state must match the "
                "completed Phase 10 run."
            )

        for name, parameter in self.named_parameters():
            if parameter.is_meta:
                raise ValueError(
                    f"Phase 11 fusion parameter {name!r} is on the meta "
                    "device."
                )
            if parameter.device != alignment.device:
                raise ValueError(
                    "Phase 11 fusion parameters and source tensors must "
                    f"share one device; parameter {name!r} uses "
                    f"{parameter.device}, expected {alignment.device}."
                )
            if parameter.dtype != alignment.dtype:
                raise ValueError(
                    "Phase 11 fusion parameters and source tensors must "
                    f"share one dtype; parameter {name!r} uses "
                    f"{parameter.dtype}, expected {alignment.dtype}."
                )

        return alignment

    # ------------------------------------------------------------------
    # Numerical policy implementations
    # ------------------------------------------------------------------

    def project_concatenated_memory(
        self,
        concatenated_memory: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the only learned Phase 11 fusion operation."""

        if not self.is_concatenate_project:
            raise RuntimeError(
                "project_concatenated_memory is available only for "
                "concatenate_project."
            )
        if not isinstance(
            concatenated_memory,
            torch.Tensor,
        ):
            raise TypeError(
                "concatenated_memory must be a tensor."
            )
        if concatenated_memory.ndim != 2:
            raise ValueError(
                "concatenated_memory must have shape [N,B+P]."
            )
        if self.projection is None:
            raise RuntimeError(
                "concatenate_project has no registered projection."
            )
        assert self.concatenated_dim is not None

        _validate_floating_matrix(
            "concatenated_memory",
            concatenated_memory,
            node_count=int(
                concatenated_memory.shape[0]
            ),
            width=self.concatenated_dim,
            expected_device=self.projection.weight.device,
            expected_dtype=self.projection.weight.dtype,
        )

        projected = self.projection(
            concatenated_memory
        )
        validate_projected_memory(
            projected,
            node_count=int(
                concatenated_memory.shape[0]
            ),
            output_dim=self.output_dim,
            expected_device=(
                concatenated_memory.device
            ),
            expected_dtype=(
                concatenated_memory.dtype
            ),
        )
        return projected

    def _queried_only(
        self,
        source_query_fusion_run: HazardMemoryFusionRun,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        queried_memory = (
            source_query_fusion_run
            .public_output
            .fused_memory
        )

        # Exact identity and no component duplication are frozen.
        return (
            queried_memory,
            {},
        )

    def _residual_add(
        self,
        source_query_fusion_run: HazardMemoryFusionRun,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        base_memory = (
            source_query_fusion_run
            .source_urban_memory
            .generic_pooled_memory
        )
        queried_memory = (
            source_query_fusion_run
            .public_output
            .fused_memory
        )

        if base_memory is None:
            raise ValueError(
                "residual_add requires generic pooled base memory."
            )

        final_memory = (
            residual_add_hazard_queried_memory(
                base_memory,
                queried_memory,
            )
        )

        components = (
            {
                "base_memory": base_memory,
                "queried_memory": queried_memory,
            }
            if self.preserves_components
            else {}
        )

        return (
            final_memory,
            components,
        )

    def _concatenate_project(
        self,
        source_query_fusion_run: HazardMemoryFusionRun,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        base_memory = (
            source_query_fusion_run
            .source_urban_memory
            .generic_pooled_memory
        )
        queried_memory = (
            source_query_fusion_run
            .public_output
            .fused_memory
        )

        if base_memory is None:
            raise ValueError(
                "concatenate_project requires generic pooled base memory."
            )

        concatenated_memory = (
            concatenate_hazard_queried_memory_inputs(
                base_memory,
                queried_memory,
            )
        )
        projected_memory = (
            self.project_concatenated_memory(
                concatenated_memory
            )
        )

        components = (
            {
                "concatenated_memory": (
                    concatenated_memory
                ),
                "projected_memory": (
                    projected_memory
                ),
            }
            if self.preserves_components
            else {}
        )

        return (
            projected_memory,
            components,
        )

    # ------------------------------------------------------------------
    # Output and rich-run construction
    # ------------------------------------------------------------------

    def _build_public_output(
        self,
        *,
        source_query_fusion_run: HazardMemoryFusionRun,
        alignment: HazardQueriedMemoryQueryAlignment,
        final_memory: torch.Tensor,
        fusion_components: Mapping[str, torch.Tensor],
        execution_metadata: HazardQueriedMemoryExecutionMetadata,
        parameter_snapshot: (
            HazardQueriedMemoryFusionParameterSnapshot
        ),
        extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ),
        extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ),
    ) -> HazardQueriedMemoryOutput:
        computation_provenance = (
            build_hazard_queried_memory_fusion_computation_provenance(
                source_query_fusion_run=(
                    source_query_fusion_run
                ),
                alignment=alignment,
                config=self.config,
                queried_dim=self.queried_dim,
                base_dim=self.base_dim,
                execution_metadata=(
                    execution_metadata
                ),
                parameter_snapshot=(
                    parameter_snapshot
                ),
                extra_architecture_metadata=(
                    extra_architecture_metadata
                ),
                extra_lineage_metadata=(
                    extra_lineage_metadata
                ),
            )
        )

        return HazardQueriedMemoryOutput(
            source_queried_memory=(
                source_query_fusion_run
                .public_output
            ),
            base_memory=(
                source_query_fusion_run
                .source_urban_memory
                .generic_pooled_memory
            ),
            final_memory=final_memory,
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
        source_query_fusion_run: HazardMemoryFusionRun,
        *,
        parameter_snapshot: (
            HazardQueriedMemoryFusionParameterSnapshot
        ) = None,
        extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
    ) -> HazardQueriedMemoryRun:
        """
        Execute one Phase 11 policy over one completed Phase 10 fusion run.

        No Phase 10 numerical stage is rerun.
        """

        self.validate_configuration()
        _validate_source_run(
            source_query_fusion_run
        )
        _validate_metadata_mapping(
            "extra_architecture_metadata",
            extra_architecture_metadata,
        )
        _validate_metadata_mapping(
            "extra_lineage_metadata",
            extra_lineage_metadata,
        )

        alignment = self.validate_source_run(
            source_query_fusion_run
        )

        # Snapshot freshness is deliberately checked before arithmetic.
        self.validate_parameter_snapshot(
            parameter_snapshot
        )

        if self.is_queried_only:
            (
                final_memory,
                fusion_components,
            ) = self._queried_only(
                source_query_fusion_run
            )
        elif self.is_residual_add:
            (
                final_memory,
                fusion_components,
            ) = self._residual_add(
                source_query_fusion_run
            )
        elif self.is_concatenate_project:
            (
                final_memory,
                fusion_components,
            ) = self._concatenate_project(
                source_query_fusion_run
            )
        else:
            raise NotImplementedError(
                f"Unsupported Phase 11 fusion policy "
                f"{self.policy.value!r}."
            )

        execution_metadata = (
            build_hazard_queried_memory_fusion_execution_metadata(
                source_query_fusion_run=(
                    source_query_fusion_run
                ),
                alignment=alignment,
                config=self.config,
                queried_dim=self.queried_dim,
                base_dim=self.base_dim,
                training=self.training,
            )
        )

        public_output = self._build_public_output(
            source_query_fusion_run=(
                source_query_fusion_run
            ),
            alignment=alignment,
            final_memory=final_memory,
            fusion_components=fusion_components,
            execution_metadata=(
                execution_metadata
            ),
            parameter_snapshot=(
                parameter_snapshot
            ),
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        )

        return HazardQueriedMemoryRun(
            public_output=public_output,
            source_query_fusion_run=(
                source_query_fusion_run
            ),
            execution_metadata=(
                execution_metadata
            ),
        )

    def forward(
        self,
        source_query_fusion_run: HazardMemoryFusionRun,
        *,
        parameter_snapshot: (
            HazardQueriedMemoryFusionParameterSnapshot
        ) = None,
        extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
    ) -> HazardQueriedMemoryOutput:
        """Return the public Phase 11 output from one completed rich run."""

        return self.fuse_with_run(
            source_query_fusion_run,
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
            f"queried_dim={self.queried_dim}, "
            f"base_dim={self.base_dim}, "
            f"output_dim={self.output_dim}, "
            f"use_bias={self.config.use_bias}, "
            f"preserve_components_for_diagnostics="
            f"{self.preserves_components}"
        )


# =============================================================================
# Builders, predicates, and thin functional wrappers
# =============================================================================


def build_hazard_queried_memory_fusion(
    config: HazardQueriedMemoryFusionConfig,
    *,
    queried_dim: int,
    base_dim: int | None,
    projection: nn.Linear | None = None,
) -> HazardQueriedMemoryFusion:
    """Build the canonical Phase 11 fusion module."""

    return HazardQueriedMemoryFusion(
        config,
        queried_dim=queried_dim,
        base_dim=base_dim,
        projection=projection,
    )


def build_hazard_queried_memory_fusion_for_run(
    config: HazardQueriedMemoryFusionConfig,
    source_query_fusion_run: HazardMemoryFusionRun,
    *,
    projection: nn.Linear | None = None,
) -> HazardQueriedMemoryFusion:
    """
    Build a Phase 11 module from one completed Phase 10 source interface.

    Construction does not execute fusion. The returned module is moved to the
    source run's concrete device and dtype and adopts the source run's exact
    train/eval state, making it immediately source-compatible.
    """

    _validate_source_run(
        source_query_fusion_run
    )

    base_memory = (
        source_query_fusion_run
        .source_urban_memory
        .generic_pooled_memory
    )

    module = build_hazard_queried_memory_fusion(
        config,
        queried_dim=(
            source_query_fusion_run
            .public_output
            .fused_dim
        ),
        base_dim=(
            int(base_memory.shape[1])
            if base_memory is not None
            else None
        ),
        projection=projection,
    )
    module.to(
        device=source_query_fusion_run.device,
        dtype=source_query_fusion_run.dtype,
    )
    module.train(
        source_query_fusion_run
        .execution_metadata
        .training
    )
    module.validate_source_run(
        source_query_fusion_run
    )
    return module


def is_hazard_queried_memory_fusion(
    value: object,
) -> bool:
    """Return whether ``value`` is the canonical Phase 11 fusion module."""

    return isinstance(
        value,
        HazardQueriedMemoryFusion,
    )


def fuse_hazard_queried_memory(
    module: HazardQueriedMemoryFusion,
    source_query_fusion_run: HazardMemoryFusionRun,
    *,
    parameter_snapshot: (
        HazardQueriedMemoryFusionParameterSnapshot
    ) = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
) -> HazardQueriedMemoryOutput:
    """Thin functional wrapper returning the public Phase 11 output."""

    if not isinstance(
        module,
        HazardQueriedMemoryFusion,
    ):
        raise TypeError(
            "module must be a HazardQueriedMemoryFusion."
        )

    return module(
        source_query_fusion_run,
        parameter_snapshot=parameter_snapshot,
        extra_architecture_metadata=(
            extra_architecture_metadata
        ),
        extra_lineage_metadata=(
            extra_lineage_metadata
        ),
    )


def fuse_hazard_queried_memory_with_run(
    module: HazardQueriedMemoryFusion,
    source_query_fusion_run: HazardMemoryFusionRun,
    *,
    parameter_snapshot: (
        HazardQueriedMemoryFusionParameterSnapshot
    ) = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
) -> HazardQueriedMemoryRun:
    """Thin functional wrapper returning the rich Phase 11 run."""

    if not isinstance(
        module,
        HazardQueriedMemoryFusion,
    ):
        raise TypeError(
            "module must be a HazardQueriedMemoryFusion."
        )

    return module.fuse_with_run(
        source_query_fusion_run,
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


Phase11HazardQueriedMemoryFusion = (
    HazardQueriedMemoryFusion
)
GenericAndQueriedMemoryFusion = (
    HazardQueriedMemoryFusion
)
FinalHazardMemoryFusion = (
    HazardQueriedMemoryFusion
)

Phase11HazardQueriedMemoryFusionConfig = (
    HazardQueriedMemoryFusionConfig
)

build_phase11_hazard_queried_memory_fusion = (
    build_hazard_queried_memory_fusion
)
build_final_hazard_memory_fusion = (
    build_hazard_queried_memory_fusion
)

run_hazard_queried_memory_fusion = (
    fuse_hazard_queried_memory
)
run_hazard_queried_memory_fusion_with_run = (
    fuse_hazard_queried_memory_with_run
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Implementation identity and frozen policies.
    "HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION",
    "HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME",
    "HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_KIND",
    "HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_PIPELINE",
    "HAZARD_QUERIED_MEMORY_FUSION_INITIAL_POLICY_SET",
    "HAZARD_QUERIED_MEMORY_FUSION_QUERIED_ONLY_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_RESIDUAL_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_CONCATENATE_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_BLEND_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_PARAMETER_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_ALIGNMENT_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_BASE_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_RETENTION_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_SNAPSHOT_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_COUNT_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_TRAINING_STATE_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_DROPOUT_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION",

    # Public aliases.
    "HazardQueriedMemoryFusionParameterSnapshot",
    "HazardQueriedMemoryFusionOutput",

    # Frozen configuration.
    "HazardQueriedMemoryFusionConfig",

    # Dimension, parameter, and architecture contracts.
    "validate_hazard_queried_memory_fusion_dimensions",
    "expected_hazard_queried_memory_fusion_parameter_count",
    "hazard_queried_memory_fusion_architecture_metadata",
    "hazard_queried_memory_fusion_architecture_fingerprint",

    # Tensor-level policy helpers.
    "validate_residual_add_inputs",
    "residual_add_hazard_queried_memory",
    "validate_concatenate_inputs",
    "concatenate_hazard_queried_memory_inputs",
    "validate_projected_memory",

    # Metadata and provenance.
    "build_hazard_queried_memory_fusion_execution_metadata",
    "build_hazard_queried_memory_fusion_computation_provenance",

    # Canonical module.
    "HazardQueriedMemoryFusion",

    # Builders, predicates, and wrappers.
    "build_hazard_queried_memory_fusion",
    "build_hazard_queried_memory_fusion_for_run",
    "is_hazard_queried_memory_fusion",
    "fuse_hazard_queried_memory",
    "fuse_hazard_queried_memory_with_run",

    # Compact aliases.
    "Phase11HazardQueriedMemoryFusion",
    "GenericAndQueriedMemoryFusion",
    "FinalHazardMemoryFusion",
    "Phase11HazardQueriedMemoryFusionConfig",
    "build_phase11_hazard_queried_memory_fusion",
    "build_final_hazard_memory_fusion",
    "run_hazard_queried_memory_fusion",
    "run_hazard_queried_memory_fusion_with_run",
)
