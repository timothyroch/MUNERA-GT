"""
Urban-memory output assembly for Phase 9.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                urban_memory_encoder/
                    output_assembly.py

Purpose
-------
This module combines one completed temporal sequence encoding and an optional
completed generic temporal-pooling output into the existing shared
``UrbanMemory`` contract:

    TemporalSequenceEncoding [N, T, H]
        + optional TemporalPoolingOutput [N, P]
        -> UrbanMemory

The encoded sequence is always preserved. Generic pooling is retained only
under ``sequence_with_generic_pooling`` and must reference the exact same
``TemporalSequenceEncoding`` object.

This module introduces no competing public memory schema. It constructs the
Phase 4 ``UrbanMemory`` object and records explicit assembly provenance.

Assembly inputs
---------------
Two entry points are provided:

``assemble_urban_memory``
    Assemble directly from the shared sequence and pooling contracts.

``assemble_urban_memory_from_runs``
    Assemble from the completed Phase 9 encoder-dispatch and pooling-policy
    runs. The richer ``UrbanMemoryAssemblyRun`` retains those exact runs
    without rerunning either stage.

Provenance boundary
-------------------
Urban-memory assembly has no trainable parameters. Its computation provenance
therefore contains:

- an assembly architecture identity;
- no assembly parameter snapshot;
- execution lineage that includes the sequence lineage;
- pooling lineage when generic pooling is present;
- exact source-axis fingerprints from the preserved sequence.

Upstream parameter snapshots remain preserved inside the sequence and pooling
provenance objects. They are not copied or relabeled as assembly parameters.

Boundary
-------------------
Assembly is a software-retention and lineage operation. It does not:

- create a new temporal representation;
- perform temporal pooling;
- perform hazard-conditioned retrieval;
- mix nodes;
- perform graph message passing;
- establish causal or mechanistic memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
import math
from typing import Any, Final, Mapping

import torch

from ..config import (
    UrbanMemoryConfig,
)
from ..schemas.provenance import (
    MemoryArchitectureProvenance,
    MemoryComputationProvenance,
    MemoryExecutionLineage,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoding,
)
from ..schemas.temporal_pooling import (
    TemporalPoolingOutput,
)
from ..schemas.urban_memory import (
    URBAN_MEMORY_POOLING_SCOPE,
    URBAN_MEMORY_SCHEMA_VERSION,
    URBAN_MEMORY_SCIENTIFIC_INTERPRETATION,
    URBAN_MEMORY_SEQUENCE_PRESERVATION_POLICY,
    UrbanMemory,
    UrbanMemoryAssemblyPolicy,
)
from .encoder_dispatch import (
    URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION,
    UrbanSequenceEncoderDispatchRun,
    resolve_urban_sequence_encoder_implementation_kind,
)
from .pooling_policy import (
    UrbanTemporalPoolingPolicyRun,
    expected_schema_pooling_kind,
)


# =============================================================================
# Module identity and frozen policies
# =============================================================================


URBAN_MEMORY_OUTPUT_ASSEMBLY_IMPLEMENTATION_VERSION: Final[str] = "0.1"

URBAN_MEMORY_ASSEMBLY_RUN_SCHEMA_VERSION: Final[str] = "0.1"

URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_NAME: Final[str] = (
    "urban_memory_output_assembly"
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_KIND: Final[str] = (
    "sequence_preserving_optional_generic_pooling_assembly"
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_OPERATION_NAME: Final[str] = (
    "assemble_urban_memory"
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_PROVENANCE_SCOPE: Final[str] = (
    "phase9_urban_memory_output_assembly"
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_PARAMETER_POLICY: Final[str] = (
    "assembly_has_no_trainable_parameters_or_parameter_snapshot"
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_SEQUENCE_POLICY: Final[str] = (
    URBAN_MEMORY_SEQUENCE_PRESERVATION_POLICY
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_POOLING_POLICY: Final[str] = (
    "retain_optional_generic_pooling_with_exact_sequence_source_identity"
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_LINEAGE_POLICY: Final[str] = (
    "include_sequence_lineage_and_optional_pooling_lineage"
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_FALLBACK_POLICY: Final[str] = (
    "reject_policy_or_source_mismatch_without_substitution"
)

URBAN_MEMORY_OUTPUT_ASSEMBLY_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "software_retention_and_lineage_assembly_not_new_memory_computation"
)


# =============================================================================
# Generic validation and canonical JSON helpers
# =============================================================================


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

    if not value.strip():
        raise ValueError(
            f"{name} must be a non-empty string."
        )


def _normalize_assembly_policy(
    value: UrbanMemoryAssemblyPolicy | str,
) -> UrbanMemoryAssemblyPolicy:
    if isinstance(
        value,
        UrbanMemoryAssemblyPolicy,
    ):
        return value

    try:
        return UrbanMemoryAssemblyPolicy(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in UrbanMemoryAssemblyPolicy
        )
        raise ValueError(
            "Unknown urban-memory assembly policy "
            f"{value!r}; expected one of {allowed}."
        ) from error


def _to_json_value(
    name: str,
    value: Any,
) -> Any:
    """
    Convert a metadata value to a stable JSON-compatible representation.

    Tensors and arbitrary runtime objects are rejected so fingerprints do not
    accidentally depend on mutable device state or object repr strings.
    """

    if isinstance(
        value,
        Enum,
    ):
        return _to_json_value(
            name,
            value.value,
        )

    if value is None or isinstance(
        value,
        (
            str,
            bool,
            int,
        ),
    ):
        return value

    if isinstance(
        value,
        float,
    ):
        if not math.isfinite(
            value
        ):
            raise ValueError(
                f"{name} must not contain non-finite floating values."
            )

        return value

    if isinstance(
        value,
        Mapping,
    ):
        converted: dict[str, Any] = {}

        for key, nested in value.items():
            if not isinstance(
                key,
                str,
            ):
                raise TypeError(
                    f"{name} keys must be strings."
                )

            if not key.strip():
                raise ValueError(
                    f"{name} keys must be non-empty strings."
                )

            converted[key] = _to_json_value(
                f"{name}[{key!r}]",
                nested,
            )

        return converted

    if isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        return [
            _to_json_value(
                f"{name}[{index}]",
                nested,
            )
            for index, nested in enumerate(
                value
            )
        ]

    if isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{name} must not contain tensors."
        )

    raise TypeError(
        f"{name} contains unsupported value type "
        f"{type(value).__name__!r}."
    )


def _normalize_metadata(
    name: str,
    value: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if value is None:
        return {}

    if not isinstance(
        value,
        Mapping,
    ):
        raise TypeError(
            f"{name} must be a mapping or None."
        )

    converted = _to_json_value(
        name,
        value,
    )
    assert isinstance(
        converted,
        dict,
    )
    return converted


def _merge_metadata(
    *,
    base: Mapping[str, Any],
    extra: Mapping[str, Any] | None,
    name: str,
) -> dict[str, Any]:
    base_payload = _normalize_metadata(
        "base_metadata",
        base,
    )
    extra_payload = _normalize_metadata(
        name,
        extra,
    )

    overlap = sorted(
        set(
            base_payload
        )
        & set(
            extra_payload
        )
    )
    if overlap:
        raise ValueError(
            f"{name} must not override canonical assembly metadata keys: "
            f"{tuple(overlap)}."
        )

    return {
        **base_payload,
        **extra_payload,
    }


def _canonical_json(
    payload: Mapping[str, Any],
) -> str:
    normalized = _normalize_metadata(
        "fingerprint_payload",
        payload,
    )

    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(
            ",",
            ":",
        ),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(
    payload: Mapping[str, Any],
) -> str:
    return sha256(
        _canonical_json(
            payload
        ).encode(
            "utf-8"
        )
    ).hexdigest()


# =============================================================================
# Assembly-policy resolution and input validation
# =============================================================================


def infer_urban_memory_assembly_policy(
    temporal_pooling: TemporalPoolingOutput | None,
) -> UrbanMemoryAssemblyPolicy:
    """Infer assembly policy solely from whether generic pooling is present."""

    if temporal_pooling is None:
        return UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY

    if not isinstance(
        temporal_pooling,
        TemporalPoolingOutput,
    ):
        raise TypeError(
            "temporal_pooling must be a TemporalPoolingOutput or None."
        )

    return (
        UrbanMemoryAssemblyPolicy
        .SEQUENCE_WITH_GENERIC_POOLING
    )


def resolve_urban_memory_assembly_policy(
    *,
    temporal_pooling: TemporalPoolingOutput | None,
    assembly_policy: (
        UrbanMemoryAssemblyPolicy
        | str
        | None
    ) = None,
) -> UrbanMemoryAssemblyPolicy:
    """
    Resolve and validate the declared assembly policy.

    An omitted policy is inferred from pooling presence. An explicit policy
    must agree exactly with that presence.
    """

    inferred = infer_urban_memory_assembly_policy(
        temporal_pooling
    )

    if assembly_policy is None:
        return inferred

    declared = _normalize_assembly_policy(
        assembly_policy
    )

    if declared != inferred:
        raise ValueError(
            "assembly_policy does not match temporal_pooling presence; "
            f"declared {declared.value!r}, inferred {inferred.value!r}."
        )

    return declared


def validate_urban_memory_assembly_inputs(
    sequence_encoding: TemporalSequenceEncoding,
    temporal_pooling: TemporalPoolingOutput | None,
    *,
    assembly_policy: (
        UrbanMemoryAssemblyPolicy
        | str
        | None
    ) = None,
) -> UrbanMemoryAssemblyPolicy:
    """
    Validate shared output contracts and return the resolved assembly policy.
    """

    if not isinstance(
        sequence_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "sequence_encoding must be a TemporalSequenceEncoding."
        )

    if (
        temporal_pooling is not None
        and not isinstance(
            temporal_pooling,
            TemporalPoolingOutput,
        )
    ):
        raise TypeError(
            "temporal_pooling must be a TemporalPoolingOutput or None."
        )

    resolved_policy = resolve_urban_memory_assembly_policy(
        temporal_pooling=temporal_pooling,
        assembly_policy=assembly_policy,
    )

    if temporal_pooling is not None:
        if (
            temporal_pooling.source_encoding
            is not sequence_encoding
        ):
            raise ValueError(
                "temporal_pooling.source_encoding must be the exact same "
                "TemporalSequenceEncoding object as sequence_encoding."
            )

        if temporal_pooling.node_count != sequence_encoding.node_count:
            raise ValueError(
                "temporal_pooling and sequence_encoding must contain the "
                "same node count."
            )

        if temporal_pooling.device != sequence_encoding.device:
            raise ValueError(
                "temporal_pooling and sequence_encoding must share one "
                "device."
            )

        if temporal_pooling.dtype != sequence_encoding.dtype:
            raise ValueError(
                "temporal_pooling and sequence_encoding must share one "
                "dtype."
            )

    return resolved_policy


def validate_urban_memory_config_outputs(
    config: UrbanMemoryConfig,
    sequence_encoding: TemporalSequenceEncoding,
    temporal_pooling: TemporalPoolingOutput | None,
) -> None:
    """
    Validate completed sequence/pooling outputs against ``UrbanMemoryConfig``.

    Exact concrete encoder and pooling implementation identity is additionally
    validated by ``assemble_urban_memory_from_runs`` because raw shared output
    contracts intentionally abstract over some implementation details.
    """

    if not isinstance(
        config,
        UrbanMemoryConfig,
    ):
        raise TypeError(
            "config must be an UrbanMemoryConfig."
        )

    resolved_policy = validate_urban_memory_assembly_inputs(
        sequence_encoding,
        temporal_pooling,
        assembly_policy=config.assembly_policy,
    )

    if resolved_policy != config.assembly_policy:
        raise ValueError(
            "Completed outputs do not match config.assembly_policy."
        )

    if sequence_encoding.hidden_dim != config.sequence_dim:
        raise ValueError(
            "sequence_encoding hidden dimension does not match the configured "
            f"sequence dimension; expected {config.sequence_dim}, observed "
            f"{sequence_encoding.hidden_dim}."
        )

    configured_implementation = (
        resolve_urban_sequence_encoder_implementation_kind(
            config.sequence_encoder
        )
    )
    expected_encoder_kind = (
        URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION[
            configured_implementation
        ]
    )

    if sequence_encoding.encoder_kind != expected_encoder_kind:
        raise ValueError(
            "sequence_encoding.encoder_kind does not match the configured "
            f"encoder; expected {expected_encoder_kind.value!r}, observed "
            f"{sequence_encoding.encoder_kind.value!r}."
        )

    if config.temporal_pooling is None:
        if temporal_pooling is not None:
            raise ValueError(
                "config.temporal_pooling=None requires no pooling output."
            )

        return

    if temporal_pooling is None:
        raise ValueError(
            "Configured generic pooling requires a TemporalPoolingOutput."
        )

    expected_output_dim = config.generic_memory_dim
    if expected_output_dim is None:
        raise RuntimeError(
            "Configured pooling did not expose generic_memory_dim."
        )

    if temporal_pooling.output_dim != expected_output_dim:
        raise ValueError(
            "temporal_pooling output dimension does not match configuration; "
            f"expected {expected_output_dim}, observed "
            f"{temporal_pooling.output_dim}."
        )

    expected_kind = expected_schema_pooling_kind(
        config.temporal_pooling
    )
    if expected_kind is None:
        raise RuntimeError(
            "Configured pooling unexpectedly resolved to no schema kind."
        )

    if temporal_pooling.pooling_kind != expected_kind:
        raise ValueError(
            "temporal_pooling.pooling_kind does not match configuration; "
            f"expected {expected_kind.value!r}, observed "
            f"{temporal_pooling.pooling_kind.value!r}."
        )


# =============================================================================
# Architecture identity
# =============================================================================


def urban_memory_assembly_architecture_metadata(
    *,
    assembly_policy: UrbanMemoryAssemblyPolicy | str,
    sequence_dim: int,
    generic_memory_dim: int | None,
) -> dict[str, Any]:
    """Return canonical architecture metadata for urban-memory assembly."""

    policy = _normalize_assembly_policy(
        assembly_policy
    )

    if (
        isinstance(
            sequence_dim,
            bool,
        )
        or not isinstance(
            sequence_dim,
            int,
        )
        or sequence_dim <= 0
    ):
        raise ValueError(
            "sequence_dim must be a strictly positive integer."
        )

    if generic_memory_dim is not None:
        if (
            isinstance(
                generic_memory_dim,
                bool,
            )
            or not isinstance(
                generic_memory_dim,
                int,
            )
            or generic_memory_dim <= 0
        ):
            raise ValueError(
                "generic_memory_dim must be a strictly positive integer "
                "or None."
            )

    has_generic_pooling = generic_memory_dim is not None

    if (
        policy
        == UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        and has_generic_pooling
    ):
        raise ValueError(
            "sequence_only architecture requires generic_memory_dim=None."
        )

    if (
        policy
        == UrbanMemoryAssemblyPolicy.SEQUENCE_WITH_GENERIC_POOLING
        and not has_generic_pooling
    ):
        raise ValueError(
            "sequence_with_generic_pooling architecture requires "
            "generic_memory_dim."
        )

    return {
        "assembly_policy": policy.value,
        "sequence_preservation_policy": (
            URBAN_MEMORY_OUTPUT_ASSEMBLY_SEQUENCE_POLICY
        ),
        "pooling_retention_policy": (
            URBAN_MEMORY_OUTPUT_ASSEMBLY_POOLING_POLICY
        ),
        "lineage_policy": (
            URBAN_MEMORY_OUTPUT_ASSEMBLY_LINEAGE_POLICY
        ),
        "parameter_policy": (
            URBAN_MEMORY_OUTPUT_ASSEMBLY_PARAMETER_POLICY
        ),
        "urban_memory_schema_version": URBAN_MEMORY_SCHEMA_VERSION,
        "urban_memory_pooling_scope": URBAN_MEMORY_POOLING_SCOPE,
        "sequence_dim": sequence_dim,
        "generic_memory_dim": generic_memory_dim,
        "has_generic_pooling": has_generic_pooling,
        "sequence_always_public": True,
        "generic_pooling_optional": True,
        "exact_pooling_source_identity_required": True,
    }


def urban_memory_assembly_configuration_fingerprint(
    *,
    assembly_policy: UrbanMemoryAssemblyPolicy | str,
    sequence_dim: int,
    generic_memory_dim: int | None,
) -> str:
    """Fingerprint the canonical assembly configuration only."""

    metadata = urban_memory_assembly_architecture_metadata(
        assembly_policy=assembly_policy,
        sequence_dim=sequence_dim,
        generic_memory_dim=generic_memory_dim,
    )

    return _fingerprint(
        {
            "scope": (
                "urban_memory_assembly_configuration"
            ),
            "assembly": metadata,
        }
    )


def urban_memory_assembly_architecture_fingerprint(
    *,
    assembly_policy: UrbanMemoryAssemblyPolicy | str,
    sequence_dim: int,
    generic_memory_dim: int | None,
    configuration_fingerprint: str | None = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    implementation_version: str = (
        URBAN_MEMORY_OUTPUT_ASSEMBLY_IMPLEMENTATION_VERSION
    ),
) -> str:
    """Return the execution-independent assembly architecture fingerprint."""

    _require_nonempty_string(
        "implementation_version",
        implementation_version,
    )

    if configuration_fingerprint is None:
        configuration_fingerprint = (
            urban_memory_assembly_configuration_fingerprint(
                assembly_policy=assembly_policy,
                sequence_dim=sequence_dim,
                generic_memory_dim=generic_memory_dim,
            )
        )
    else:
        _require_nonempty_string(
            "configuration_fingerprint",
            configuration_fingerprint,
        )

    metadata = _merge_metadata(
        base=urban_memory_assembly_architecture_metadata(
            assembly_policy=assembly_policy,
            sequence_dim=sequence_dim,
            generic_memory_dim=generic_memory_dim,
        ),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    return _fingerprint(
        {
            "provenance_scope": (
                URBAN_MEMORY_OUTPUT_ASSEMBLY_PROVENANCE_SCOPE
            ),
            "component_name": (
                URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_NAME
            ),
            "component_kind": (
                URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_KIND
            ),
            "implementation_version": implementation_version,
            "configuration_fingerprint": configuration_fingerprint,
            "architecture_metadata": metadata,
        }
    )


def build_urban_memory_assembly_architecture_provenance(
    *,
    assembly_policy: UrbanMemoryAssemblyPolicy | str,
    sequence_dim: int,
    generic_memory_dim: int | None,
    configuration_fingerprint: str | None = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    implementation_version: str = (
        URBAN_MEMORY_OUTPUT_ASSEMBLY_IMPLEMENTATION_VERSION
    ),
) -> MemoryArchitectureProvenance:
    """Build shared architecture provenance for the assembly operation."""

    policy = _normalize_assembly_policy(
        assembly_policy
    )

    if configuration_fingerprint is None:
        configuration_fingerprint = (
            urban_memory_assembly_configuration_fingerprint(
                assembly_policy=policy,
                sequence_dim=sequence_dim,
                generic_memory_dim=generic_memory_dim,
            )
        )
    else:
        _require_nonempty_string(
            "configuration_fingerprint",
            configuration_fingerprint,
        )

    metadata = _merge_metadata(
        base=urban_memory_assembly_architecture_metadata(
            assembly_policy=policy,
            sequence_dim=sequence_dim,
            generic_memory_dim=generic_memory_dim,
        ),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    return MemoryArchitectureProvenance(
        component_name=(
            URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_NAME
        ),
        component_kind=(
            URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_KIND
        ),
        architecture_fingerprint=(
            urban_memory_assembly_architecture_fingerprint(
                assembly_policy=policy,
                sequence_dim=sequence_dim,
                generic_memory_dim=generic_memory_dim,
                configuration_fingerprint=(
                    configuration_fingerprint
                ),
                extra_architecture_metadata=(
                    extra_architecture_metadata
                ),
                implementation_version=(
                    implementation_version
                ),
            )
        ),
        configuration_fingerprint=configuration_fingerprint,
        implementation_version=implementation_version,
        architecture_metadata={
            **metadata,
            "provenance_scope": (
                URBAN_MEMORY_OUTPUT_ASSEMBLY_PROVENANCE_SCOPE
            ),
        },
    )


# =============================================================================
# Execution lineage and computation provenance
# =============================================================================


def urban_memory_assembly_lineage_metadata(
    sequence_encoding: TemporalSequenceEncoding,
    temporal_pooling: TemporalPoolingOutput | None,
    *,
    assembly_policy: UrbanMemoryAssemblyPolicy | str,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
) -> dict[str, Any]:
    """Build the tensor-free execution-lineage payload for one assembly."""

    policy = validate_urban_memory_assembly_inputs(
        sequence_encoding,
        temporal_pooling,
        assembly_policy=assembly_policy,
    )

    valid_lengths = sequence_encoding.valid_lengths
    zero_history_count = int(
        (
            valid_lengths
            == 0
        )
        .sum()
        .item()
    )
    nonempty_node_count = (
        sequence_encoding.node_count
        - zero_history_count
    )

    base: dict[str, Any] = {
        "assembly_policy": policy.value,
        "sequence_encoder_kind": (
            sequence_encoding.encoder_kind.value
        ),
        "sequence_lineage_fingerprint": (
            sequence_encoding.lineage_fingerprint()
        ),
        "sequence_hidden_dim": (
            sequence_encoding.hidden_dim
        ),
        "node_count": sequence_encoding.node_count,
        "storage_sequence_length": (
            sequence_encoding.sequence_length
        ),
        "nonempty_node_count": nonempty_node_count,
        "zero_history_count": zero_history_count,
        "has_generic_pooling": (
            temporal_pooling is not None
        ),
        "exact_pooling_source_identity_validated": (
            temporal_pooling is None
            or (
                temporal_pooling.source_encoding
                is sequence_encoding
            )
        ),
        "urban_memory_scientific_interpretation": (
            URBAN_MEMORY_SCIENTIFIC_INTERPRETATION
        ),
    }

    if temporal_pooling is None:
        base.update(
            {
                "pooling_lineage_fingerprint": None,
                "pooling_kind": None,
                "pooling_head_reduction": None,
                "pooling_zero_history_policy": None,
                "generic_memory_dim": None,
            }
        )
    else:
        base.update(
            {
                "pooling_lineage_fingerprint": (
                    temporal_pooling.lineage_fingerprint()
                ),
                "pooling_kind": (
                    temporal_pooling.pooling_kind.value
                ),
                "pooling_head_reduction": (
                    temporal_pooling.head_reduction.value
                ),
                "pooling_zero_history_policy": (
                    temporal_pooling.zero_history_policy.value
                ),
                "generic_memory_dim": (
                    temporal_pooling.output_dim
                ),
            }
        )

    return _merge_metadata(
        base=base,
        extra=extra_lineage_metadata,
        name="extra_lineage_metadata",
    )


def build_urban_memory_computation_provenance(
    sequence_encoding: TemporalSequenceEncoding,
    temporal_pooling: TemporalPoolingOutput | None,
    *,
    assembly_policy: (
        UrbanMemoryAssemblyPolicy
        | str
        | None
    ) = None,
    configuration_fingerprint: str | None = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    operation_name: str = (
        URBAN_MEMORY_OUTPUT_ASSEMBLY_OPERATION_NAME
    ),
    implementation_version: str = (
        URBAN_MEMORY_OUTPUT_ASSEMBLY_IMPLEMENTATION_VERSION
    ),
) -> MemoryComputationProvenance:
    """
    Build complete no-parameter provenance for one assembly operation.
    """

    policy = validate_urban_memory_assembly_inputs(
        sequence_encoding,
        temporal_pooling,
        assembly_policy=assembly_policy,
    )
    _require_nonempty_string(
        "operation_name",
        operation_name,
    )
    _require_nonempty_string(
        "implementation_version",
        implementation_version,
    )

    generic_memory_dim = (
        None
        if temporal_pooling is None
        else temporal_pooling.output_dim
    )

    architecture = (
        build_urban_memory_assembly_architecture_provenance(
            assembly_policy=policy,
            sequence_dim=sequence_encoding.hidden_dim,
            generic_memory_dim=generic_memory_dim,
            configuration_fingerprint=configuration_fingerprint,
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            implementation_version=implementation_version,
        )
    )

    source_lineages = [
        sequence_encoding.lineage_fingerprint(),
    ]
    if temporal_pooling is not None:
        source_lineages.append(
            temporal_pooling.lineage_fingerprint()
        )

    lineage = MemoryExecutionLineage(
        operation_name=operation_name,
        source_lineage_fingerprints=tuple(
            source_lineages
        ),
        architecture_fingerprint=(
            architecture.architecture_fingerprint
        ),
        parameter_snapshot_fingerprint=None,
        configuration_fingerprint=(
            architecture.configuration_fingerprint
        ),
        node_axis_fingerprint=(
            sequence_encoding
            .node_axis
            .fingerprint()
        ),
        temporal_axis_fingerprint=(
            sequence_encoding
            .temporal_alignment_fingerprint()
        ),
        feature_axis_fingerprint=(
            sequence_encoding
            .feature_axis
            .fingerprint()
        ),
        lineage_metadata={
            **urban_memory_assembly_lineage_metadata(
                sequence_encoding,
                temporal_pooling,
                assembly_policy=policy,
                extra_lineage_metadata=(
                    extra_lineage_metadata
                ),
            ),
            "provenance_scope": (
                URBAN_MEMORY_OUTPUT_ASSEMBLY_PROVENANCE_SCOPE
            ),
        },
    )

    return MemoryComputationProvenance(
        architecture=architecture,
        lineage=lineage,
        parameter_snapshot=None,
    )


# =============================================================================
# Direct shared-contract assembly
# =============================================================================


def assemble_urban_memory(
    sequence_encoding: TemporalSequenceEncoding,
    temporal_pooling: TemporalPoolingOutput | None = None,
    *,
    config: UrbanMemoryConfig | None = None,
    assembly_policy: (
        UrbanMemoryAssemblyPolicy
        | str
        | None
    ) = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    memory_name: str = "urban_memory",
) -> UrbanMemory:
    """
    Assemble the existing public ``UrbanMemory`` contract.

    No upstream module is executed. The exact sequence and optional pooling
    objects supplied by the caller are retained.
    """

    _require_nonempty_string(
        "memory_name",
        memory_name,
    )

    if config is not None:
        if not isinstance(
            config,
            UrbanMemoryConfig,
        ):
            raise TypeError(
                "config must be an UrbanMemoryConfig or None."
            )

        if assembly_policy is not None:
            declared = _normalize_assembly_policy(
                assembly_policy
            )
            if declared != config.assembly_policy:
                raise ValueError(
                    "assembly_policy must match config.assembly_policy when "
                    "both are supplied."
                )

        resolved_policy = config.assembly_policy
        validate_urban_memory_config_outputs(
            config,
            sequence_encoding,
            temporal_pooling,
        )
        configuration_fingerprint = config.config_hash()

    else:
        resolved_policy = (
            validate_urban_memory_assembly_inputs(
                sequence_encoding,
                temporal_pooling,
                assembly_policy=assembly_policy,
            )
        )
        configuration_fingerprint = None

    computation_provenance = (
        build_urban_memory_computation_provenance(
            sequence_encoding,
            temporal_pooling,
            assembly_policy=resolved_policy,
            configuration_fingerprint=(
                configuration_fingerprint
            ),
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        )
    )

    urban_memory = UrbanMemory(
        sequence_encoding=sequence_encoding,
        assembly_policy=resolved_policy,
        computation_provenance=computation_provenance,
        temporal_pooling=temporal_pooling,
        memory_name=memory_name,
    )

    if urban_memory.sequence_encoding is not sequence_encoding:
        raise RuntimeError(
            "UrbanMemory assembly failed to preserve sequence object identity."
        )

    if (
        temporal_pooling is not None
        and urban_memory.temporal_pooling is not temporal_pooling
    ):
        raise RuntimeError(
            "UrbanMemory assembly failed to preserve pooling object identity."
        )

    return urban_memory


# =============================================================================
# Rich completed assembly run
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class UrbanMemoryAssemblyRun:
    """
    Completed Phase 9 output assembly with retained upstream runs.

    ``public_output`` is the shared ``UrbanMemory`` contract. The dispatch and
    pooling-policy runs are retained for diagnostics and execution inspection,
    but are never recomputed.
    """

    public_output: UrbanMemory
    encoder_run: UrbanSequenceEncoderDispatchRun
    pooling_run: UrbanTemporalPoolingPolicyRun

    run_name: str = "urban_memory_assembly_run"

    schema_version: str = (
        URBAN_MEMORY_ASSEMBLY_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.public_output,
            UrbanMemory,
        ):
            raise TypeError(
                "public_output must be an UrbanMemory."
            )

        if not isinstance(
            self.encoder_run,
            UrbanSequenceEncoderDispatchRun,
        ):
            raise TypeError(
                "encoder_run must be an "
                "UrbanSequenceEncoderDispatchRun."
            )

        if not isinstance(
            self.pooling_run,
            UrbanTemporalPoolingPolicyRun,
        ):
            raise TypeError(
                "pooling_run must be an "
                "UrbanTemporalPoolingPolicyRun."
            )

        sequence_encoding = self.encoder_run.public_output
        temporal_pooling = self.pooling_run.public_output

        if (
            self.pooling_run.source_encoding
            is not sequence_encoding
        ):
            raise ValueError(
                "pooling_run.source_encoding must be the exact encoder-run "
                "public output."
            )

        if (
            self.public_output.sequence_encoding
            is not sequence_encoding
        ):
            raise ValueError(
                "public_output.sequence_encoding must be the exact "
                "encoder-run public output."
            )

        if (
            self.public_output.temporal_pooling
            is not temporal_pooling
        ):
            raise ValueError(
                "public_output.temporal_pooling must be the exact "
                "pooling-run public output."
            )

        expected_policy = infer_urban_memory_assembly_policy(
            temporal_pooling
        )
        if self.public_output.assembly_policy != expected_policy:
            raise ValueError(
                "public_output assembly policy does not match the retained "
                "pooling run."
            )

        if not isinstance(
            self.run_name,
            str,
        ) or not self.run_name.strip():
            raise ValueError(
                "run_name must be a non-empty string."
            )

        if not isinstance(
            self.schema_version,
            str,
        ) or not self.schema_version.strip():
            raise ValueError(
                "schema_version must be a non-empty string."
            )

    @property
    def urban_memory(
        self,
    ) -> UrbanMemory:
        return self.public_output

    @property
    def sequence_encoding(
        self,
    ) -> TemporalSequenceEncoding:
        return self.public_output.sequence_encoding

    @property
    def temporal_pooling(
        self,
    ) -> TemporalPoolingOutput | None:
        return self.public_output.temporal_pooling

    @property
    def has_generic_pooling(
        self,
    ) -> bool:
        return self.public_output.has_generic_pooled_memory

    @property
    def pooled_memory(
        self,
    ):
        return self.public_output.generic_pooled_memory

    @property
    def pooling_weights(
        self,
    ):
        return self.public_output.temporal_pooling_weights




def assemble_urban_memory_from_runs(
    encoder_run: UrbanSequenceEncoderDispatchRun,
    pooling_run: UrbanTemporalPoolingPolicyRun,
    *,
    config: UrbanMemoryConfig | None = None,
    extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    memory_name: str = "urban_memory",
) -> UrbanMemoryAssemblyRun:
    """
    Assemble urban memory from completed Phase 9 component runs.

    Exact concrete implementation identities are added to assembly provenance.
    No encoder or pooler is executed by this function.
    """

    if not isinstance(
        encoder_run,
        UrbanSequenceEncoderDispatchRun,
    ):
        raise TypeError(
            "encoder_run must be an UrbanSequenceEncoderDispatchRun."
        )

    if not isinstance(
        pooling_run,
        UrbanTemporalPoolingPolicyRun,
    ):
        raise TypeError(
            "pooling_run must be an UrbanTemporalPoolingPolicyRun."
        )

    sequence_encoding = encoder_run.public_output

    if pooling_run.source_encoding is not sequence_encoding:
        raise ValueError(
            "pooling_run.source_encoding must be the exact "
            "encoder_run.public_output."
        )

    temporal_pooling = pooling_run.public_output

    if config is not None:
        validate_urban_memory_config_outputs(
            config,
            sequence_encoding,
            temporal_pooling,
        )

        expected_encoder_implementation = (
            resolve_urban_sequence_encoder_implementation_kind(
                config.sequence_encoder
            )
        )
        if (
            encoder_run.implementation_kind
            != expected_encoder_implementation
        ):
            raise ValueError(
                "encoder_run exact implementation does not match config; "
                f"expected {expected_encoder_implementation.value!r}, "
                f"observed {encoder_run.implementation_kind.value!r}."
            )

        configured_pooling_kind = expected_schema_pooling_kind(
            config.temporal_pooling
        )
        observed_pooling_kind = (
            None
            if temporal_pooling is None
            else temporal_pooling.pooling_kind
        )
        if observed_pooling_kind != configured_pooling_kind:
            expected_value = (
                None
                if configured_pooling_kind is None
                else configured_pooling_kind.value
            )
            observed_value = (
                None
                if observed_pooling_kind is None
                else observed_pooling_kind.value
            )
            raise ValueError(
                "pooling_run shared pooling kind does not match config; "
                f"expected {expected_value!r}, observed "
                f"{observed_value!r}."
            )

    canonical_architecture_metadata = {
        "encoder_implementation_kind": (
            encoder_run.implementation_kind.value
        ),
        "encoder_family": (
            encoder_run.encoder_family.value
        ),
        "pooling_implementation_kind": (
            pooling_run.implementation_kind.value
        ),
        "pooling_family": (
            pooling_run.pooling_family.value
        ),
    }
    merged_architecture_metadata = _merge_metadata(
        base=canonical_architecture_metadata,
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    canonical_lineage_metadata = {
        "encoder_dispatch_run_retained": True,
        "pooling_policy_run_retained": True,
        "transformer_run_retained": (
            encoder_run.transformer_run is not None
        ),
        "temporal_attention_run_retained": (
            pooling_run.temporal_attention_run is not None
        ),
        "encoder_dispatch_run_schema_version": (
            encoder_run.schema_version
        ),
        "pooling_policy_run_schema_version": (
            pooling_run.schema_version
        ),
    }
    merged_lineage_metadata = _merge_metadata(
        base=canonical_lineage_metadata,
        extra=extra_lineage_metadata,
        name="extra_lineage_metadata",
    )

    urban_memory = assemble_urban_memory(
        sequence_encoding,
        temporal_pooling,
        config=config,
        extra_architecture_metadata=(
            merged_architecture_metadata
        ),
        extra_lineage_metadata=(
            merged_lineage_metadata
        ),
        memory_name=memory_name,
    )

    return UrbanMemoryAssemblyRun(
        public_output=urban_memory,
        encoder_run=encoder_run,
        pooling_run=pooling_run,
    )


# Compact explicit aliases.
assemble_memory = assemble_urban_memory
assemble_memory_from_runs = assemble_urban_memory_from_runs
build_urban_memory_output = assemble_urban_memory


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_IMPLEMENTATION_VERSION",
    "URBAN_MEMORY_ASSEMBLY_RUN_SCHEMA_VERSION",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_NAME",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_COMPONENT_KIND",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_OPERATION_NAME",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_PROVENANCE_SCOPE",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_PARAMETER_POLICY",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_SEQUENCE_POLICY",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_POOLING_POLICY",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_LINEAGE_POLICY",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_FALLBACK_POLICY",
    "URBAN_MEMORY_OUTPUT_ASSEMBLY_SCIENTIFIC_INTERPRETATION",

    # Policy resolution and validation.
    "infer_urban_memory_assembly_policy",
    "resolve_urban_memory_assembly_policy",
    "validate_urban_memory_assembly_inputs",
    "validate_urban_memory_config_outputs",

    # Architecture provenance.
    "urban_memory_assembly_architecture_metadata",
    "urban_memory_assembly_configuration_fingerprint",
    "urban_memory_assembly_architecture_fingerprint",
    "build_urban_memory_assembly_architecture_provenance",

    # Execution lineage and computation provenance.
    "urban_memory_assembly_lineage_metadata",
    "build_urban_memory_computation_provenance",

    # Direct assembly.
    "assemble_urban_memory",

    # Rich completed assembly.
    "UrbanMemoryAssemblyRun",
    "assemble_urban_memory_from_runs",

    # Compact aliases.
    "assemble_memory",
    "assemble_memory_from_runs",
    "build_urban_memory_output",
)
