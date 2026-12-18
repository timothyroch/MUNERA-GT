"""
Private provenance utilities for Phase 8 generic temporal attention pooling.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    _provenance.py

This module centralizes:

- explicit architecture identity;
- deterministic architecture fingerprints;
- optional parameter-snapshot fingerprints;
- module/source dtype and device compatibility;
- configuration/execution-metadata compatibility;
- execution lineage;
- complete ``MemoryComputationProvenance`` construction.

Boundary
-------------------
Phase 8 performs hazard-independent sequence-to-vector pooling over an already
encoded ``TemporalSequenceEncoding``.

Architecture identity records:

- sequence width;
- query-construction mode;
- fixed scaled-dot-product scoring;
- head count;
- deterministic head reduction;
- output width;
- zero-history policy;
- absence of key/value projections, dropout, hazard input, external node
  context, temporal-coordinate scoring, and feature-observation-mask scoring.

Execution lineage records one concrete run:

- source dimensions and padding;
- standard versus all-zero short-circuit execution;
- stage-execution flags;
- source dtype and device;
- source lineage;
- the fact that pooling weights are part of the public output.

Parameter snapshots
-------------------
Snapshots are optional and explicit. Ordinary forward execution must not hash
parameters automatically. A supplied snapshot should be validated before any
all-zero-history short circuit.

Uniform pooling has no trainable scoring parameters. Learned-global-query and
masked-mean-conditioned-query modes must expose floating parameters compatible
with the source encoding dtype and device.

Interpretation
--------------
Fingerprints provide deterministic software identity for reproducibility and
lineage auditing. They do not establish causal temporal importance, attention
faithfulness, calibrated uncertainty, or semantic equivalence between
independently trained modules.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import is_dataclass
from enum import Enum
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Final, Mapping

import torch
from torch import nn

from ..config import (
    TemporalAttentionConfig,
    TemporalAttentionScoreKind,
    TemporalAttentionScoreMode,
)
from ..schemas.provenance import (
    MemoryArchitectureProvenance,
    MemoryComputationProvenance,
    MemoryExecutionLineage,
    MemoryParameterSnapshotProvenance,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoding,
)
from ..schemas.temporal_pooling import (
    TemporalPoolingHeadReduction,
    TemporalPoolingKind,
    TemporalPoolingZeroHistoryPolicy,
)
from .schemas import (
    TEMPORAL_ATTENTION_HEAD_CONCAT_ORDER,
    TEMPORAL_ATTENTION_KEY_POLICY,
    TEMPORAL_ATTENTION_SCORE_FAMILY,
    TEMPORAL_ATTENTION_VALUE_POLICY,
    TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER,
    TemporalAttentionExecutionMetadata,
    TemporalAttentionExecutionPath,
)


# =============================================================================
# Private utility identity and frozen Phase 8 policies
# =============================================================================


TEMPORAL_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_PROVENANCE_SCOPE: Final[str] = (
    "generic_temporal_attention_architecture_execution_and_parameter_lineage"
)

TEMPORAL_ATTENTION_ARCHITECTURE_PAYLOAD_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_EXECUTION_PAYLOAD_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_PARAMETER_SNAPSHOT_FORMAT_VERSION: Final[str] = (
    "temporal_attention_named_parameters_v1"
)

TEMPORAL_ATTENTION_COMPONENT_NAME: Final[str] = (
    "generic_temporal_attention_pooler"
)

TEMPORAL_ATTENTION_COMPONENT_KIND: Final[str] = "temporal_attention_pooling"

TEMPORAL_ATTENTION_OPERATION_NAME: Final[str] = (
    "pool_temporal_sequence_with_attention"
)

TEMPORAL_ATTENTION_SCORE_SCALE_POLICY: Final[str] = (
    "inverse_square_root_sequence_dimension"
)

TEMPORAL_ATTENTION_GLOBAL_QUERY_PARAMETERIZATION: Final[str] = (
    "one_learned_query_per_head_shared_across_nodes"
)

TEMPORAL_ATTENTION_CONDITIONED_QUERY_SOURCE: Final[str] = (
    "deterministic_masked_mean_of_same_node_encoded_history"
)

TEMPORAL_ATTENTION_CONDITIONED_QUERY_PARAMETERIZATION: Final[str] = (
    "linear_sequence_dim_to_num_heads_times_sequence_dim"
)

TEMPORAL_ATTENTION_CONDITIONED_QUERY_BIAS: Final[bool] = True

TEMPORAL_ATTENTION_UNIFORM_QUERY_PARAMETERIZATION: Final[str] = (
    "no_query_parameters_zero_logits"
)

TEMPORAL_ATTENTION_INVALID_WEIGHT_POLICY: Final[str] = (
    "exact_zero_at_invalid_timesteps"
)

TEMPORAL_ATTENTION_NONEMPTY_NORMALIZATION_POLICY: Final[str] = (
    "unit_mass_within_floating_tolerance_per_node_head"
)

TEMPORAL_ATTENTION_ZERO_HISTORY_POLICY: Final[str] = (
    "zero_mass_and_zero_output_when_configured_zero"
)

TEMPORAL_ATTENTION_HEAD_REDUCTION_PARAMETERIZATION: Final[str] = (
    "deterministic_single_head_mean_or_head_major_concat"
)

TEMPORAL_ATTENTION_DROPOUT_POLICY: Final[str] = "disabled"

TEMPORAL_ATTENTION_KEY_PROJECTION: Final[str] = "none"

TEMPORAL_ATTENTION_VALUE_PROJECTION: Final[str] = "none"

TEMPORAL_ATTENTION_OUTPUT_PROJECTION: Final[str] = "none"

TEMPORAL_ATTENTION_HAZARD_CONDITIONED: Final[bool] = False

TEMPORAL_ATTENTION_EXTERNAL_NODE_CONTEXT_CONSUMED: Final[bool] = False

TEMPORAL_ATTENTION_TEMPORAL_COORDINATES_CONSUMED: Final[bool] = False

TEMPORAL_ATTENTION_FEATURE_OBSERVATION_MASK_CONSUMED: Final[bool] = False

TEMPORAL_ATTENTION_CROSS_NODE_MIXING: Final[bool] = False

TEMPORAL_ATTENTION_NEW_TEMPORAL_INTERACTIONS_ENCODED: Final[bool] = False

TEMPORAL_ATTENTION_POOLING_WEIGHTS_PUBLIC: Final[bool] = True

TEMPORAL_ATTENTION_PER_HEAD_STATES_PUBLIC: Final[bool] = False

TEMPORAL_ATTENTION_SUPPORTED_FLOATING_DTYPES: Final[tuple[str, ...]] = (
    "torch.float32",
    "torch.float64",
)


# =============================================================================
# Canonical component identity
# =============================================================================


def canonical_temporal_attention_component_name() -> str:
    """Return the architecture-level component name."""

    return TEMPORAL_ATTENTION_COMPONENT_NAME


def canonical_temporal_attention_component_kind() -> str:
    """Return the canonical component kind."""

    return TEMPORAL_ATTENTION_COMPONENT_KIND


def canonical_temporal_attention_operation_name() -> str:
    """Return the canonical pooling operation name."""

    return TEMPORAL_ATTENTION_OPERATION_NAME


# =============================================================================
# Generic validation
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


def _require_optional_nonempty_string(
    name: str,
    value: str | None,
) -> None:
    if value is not None:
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


def _require_optional_nonnegative_int(
    name: str,
    value: int | None,
) -> None:
    if value is not None:
        _require_nonnegative_int(
            name,
            value,
        )


def _validate_temporal_attention_config(
    config: TemporalAttentionConfig,
) -> None:
    if not isinstance(
        config,
        TemporalAttentionConfig,
    ):
        raise TypeError(
            "config must be a TemporalAttentionConfig."
        )


def _validate_execution_metadata(
    metadata: TemporalAttentionExecutionMetadata,
) -> None:
    if not isinstance(
        metadata,
        TemporalAttentionExecutionMetadata,
    ):
        raise TypeError(
            "execution_metadata must be a "
            "TemporalAttentionExecutionMetadata."
        )


# =============================================================================
# Canonical JSON and deterministic fingerprints
# =============================================================================


def _to_plain_json_value(
    value: Any,
) -> Any:
    if value is None:
        return None

    if isinstance(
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
                "Provenance metadata cannot contain NaN or infinity."
            )

        return value

    if isinstance(
        value,
        Enum,
    ):
        return _to_plain_json_value(
            value.value
        )

    if isinstance(
        value,
        Path,
    ):
        return str(
            value
        )

    if isinstance(
        value,
        torch.dtype,
    ):
        return str(
            value
        )

    if isinstance(
        value,
        torch.device,
    ):
        return str(
            value
        )

    if (
        is_dataclass(
            value
        )
        and not isinstance(
            value,
            type,
        )
    ):
        return _to_plain_json_value(
            asdict(
                value
            )
        )

    if isinstance(
        value,
        Mapping,
    ):
        converted: dict[str, Any] = {}

        for key, item in value.items():
            if not isinstance(
                key,
                str,
            ):
                raise TypeError(
                    "Provenance metadata mapping keys must be strings."
                )

            _require_nonempty_string(
                "provenance metadata key",
                key,
            )
            converted[
                key
            ] = _to_plain_json_value(
                item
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
            _to_plain_json_value(
                item
            )
            for item in value
        ]

    raise TypeError(
        "Unsupported provenance metadata value of type "
        f"{type(value).__name__!r}."
    )


def _canonical_json(
    payload: Mapping[str, Any],
) -> str:
    if not isinstance(
        payload,
        Mapping,
    ):
        raise TypeError(
            "Canonical provenance payload must be a mapping."
        )

    plain = _to_plain_json_value(
        payload
    )

    if not isinstance(
        plain,
        dict,
    ):
        raise TypeError(
            "Canonical provenance payload must convert to a mapping."
        )

    return json.dumps(
        plain,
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


def _merge_metadata(
    *,
    base: Mapping[str, Any],
    extra: Mapping[str, Any] | None,
    name: str,
) -> dict[str, Any]:
    result = dict(
        base
    )

    if extra is None:
        return result

    if not isinstance(
        extra,
        Mapping,
    ):
        raise TypeError(
            f"{name} must be a mapping or None."
        )

    collisions = sorted(
        set(
            result
        )
        & set(
            extra
        )
    )

    if collisions:
        raise ValueError(
            f"{name} cannot override frozen keys: {collisions}."
        )

    for key, value in extra.items():
        if not isinstance(
            key,
            str,
        ):
            raise TypeError(
                f"{name} keys must be strings."
            )

        _require_nonempty_string(
            f"{name} key",
            key,
        )
        result[
            key
        ] = value

    _to_plain_json_value(
        result
    )
    return result


# =============================================================================
# Configuration semantics
# =============================================================================


def temporal_attention_query_metadata(
    config: TemporalAttentionConfig,
) -> dict[str, Any]:
    """Return mode-specific query architecture metadata."""

    _validate_temporal_attention_config(
        config
    )

    base: dict[str, Any] = {
        "query_source": None,
        "query_parameterization": None,
        "query_parameter_shape": None,
        "conditioned_query_projection_input_dim": None,
        "conditioned_query_projection_output_dim": None,
        "conditioned_query_projection_bias": None,
        "query_shared_across_nodes": False,
        "query_varies_by_node": False,
        "trainable_score_parameters": (
            config.has_trainable_score_parameters
        ),
    }

    if config.score_mode == TemporalAttentionScoreMode.UNIFORM:
        base.update(
            {
                "query_source": "none",
                "query_parameterization": (
                    TEMPORAL_ATTENTION_UNIFORM_QUERY_PARAMETERIZATION
                ),
                "query_parameter_shape": None,
                "query_shared_across_nodes": True,
            }
        )
        return base

    if (
        config.score_mode
        == TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
    ):
        base.update(
            {
                "query_source": "learned_global_parameter",
                "query_parameterization": (
                    TEMPORAL_ATTENTION_GLOBAL_QUERY_PARAMETERIZATION
                ),
                "query_parameter_shape": [
                    config.num_heads,
                    config.sequence_dim,
                ],
                "query_shared_across_nodes": True,
            }
        )
        return base

    if (
        config.score_mode
        == TemporalAttentionScoreMode.MASKED_MEAN_CONDITIONED_QUERY
    ):
        base.update(
            {
                "query_source": (
                    TEMPORAL_ATTENTION_CONDITIONED_QUERY_SOURCE
                ),
                "query_parameterization": (
                    TEMPORAL_ATTENTION_CONDITIONED_QUERY_PARAMETERIZATION
                ),
                "conditioned_query_projection_input_dim": (
                    config.sequence_dim
                ),
                "conditioned_query_projection_output_dim": (
                    config.num_heads
                    * config.sequence_dim
                ),
                "conditioned_query_projection_bias": (
                    TEMPORAL_ATTENTION_CONDITIONED_QUERY_BIAS
                ),
                "query_shared_across_nodes": False,
                "query_varies_by_node": True,
            }
        )
        return base

    raise ValueError(
        "Unsupported temporal-attention score mode "
        f"{config.score_mode.value!r}."
    )


def temporal_attention_architecture_metadata(
    config: TemporalAttentionConfig,
) -> dict[str, Any]:
    """
    Return the explicit Phase 8 architecture allowlist.

    This function intentionally does not serialize the complete config
    automatically. It records only the frozen mathematical and
    semantics of the initial Phase 8 implementation.
    """

    _validate_temporal_attention_config(
        config
    )

    score_scale = 1.0 / math.sqrt(
        float(
            config.sequence_dim
        )
    )
    query = temporal_attention_query_metadata(
        config
    )

    return {
        "architecture_payload_version": (
            TEMPORAL_ATTENTION_ARCHITECTURE_PAYLOAD_VERSION
        ),
        "component_kind": TEMPORAL_ATTENTION_COMPONENT_KIND,
        "sequence_dim": config.sequence_dim,
        "score_mode": config.score_mode.value,
        "scoring_family": TEMPORAL_ATTENTION_SCORE_FAMILY,
        "configured_score_kind": config.score_kind.value,
        "score_scale_policy": TEMPORAL_ATTENTION_SCORE_SCALE_POLICY,
        "score_scale": score_scale,
        "num_heads": config.num_heads,
        "head_reduction": config.head_reduction.value,
        "head_reduction_parameterization": (
            TEMPORAL_ATTENTION_HEAD_REDUCTION_PARAMETERIZATION
        ),
        "head_concat_order": TEMPORAL_ATTENTION_HEAD_CONCAT_ORDER,
        "output_dim": config.output_dim,
        "schema_pooling_kind": config.schema_pooling_kind.value,
        "zero_history_policy": config.zero_history_policy.value,
        "invalid_weight_policy": TEMPORAL_ATTENTION_INVALID_WEIGHT_POLICY,
        "nonempty_normalization_policy": (
            TEMPORAL_ATTENTION_NONEMPTY_NORMALIZATION_POLICY
        ),
        "zero_history_semantics": TEMPORAL_ATTENTION_ZERO_HISTORY_POLICY,
        "weight_axis_order": TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER,
        "key_policy": TEMPORAL_ATTENTION_KEY_POLICY,
        "value_policy": TEMPORAL_ATTENTION_VALUE_POLICY,
        "key_projection": TEMPORAL_ATTENTION_KEY_PROJECTION,
        "value_projection": TEMPORAL_ATTENTION_VALUE_PROJECTION,
        "output_projection": TEMPORAL_ATTENTION_OUTPUT_PROJECTION,
        "dropout": 0.0,
        "dropout_policy": TEMPORAL_ATTENTION_DROPOUT_POLICY,
        "hazard_conditioned": TEMPORAL_ATTENTION_HAZARD_CONDITIONED,
        "external_node_context_consumed": (
            TEMPORAL_ATTENTION_EXTERNAL_NODE_CONTEXT_CONSUMED
        ),
        "temporal_coordinates_consumed": (
            TEMPORAL_ATTENTION_TEMPORAL_COORDINATES_CONSUMED
        ),
        "feature_observation_mask_consumed": (
            TEMPORAL_ATTENTION_FEATURE_OBSERVATION_MASK_CONSUMED
        ),
        "cross_node_mixing": TEMPORAL_ATTENTION_CROSS_NODE_MIXING,
        "new_temporal_interactions_encoded": (
            TEMPORAL_ATTENTION_NEW_TEMPORAL_INTERACTIONS_ENCODED
        ),
        "pooling_weights_public_output": (
            TEMPORAL_ATTENTION_POOLING_WEIGHTS_PUBLIC
        ),
        "per_head_pooled_states_public": (
            TEMPORAL_ATTENTION_PER_HEAD_STATES_PUBLIC
        ),
        "supported_floating_dtypes": list(
            TEMPORAL_ATTENTION_SUPPORTED_FLOATING_DTYPES
        ),
        **query,
    }


def temporal_attention_architecture_configuration_fingerprint(
    config: TemporalAttentionConfig,
) -> str:
    """Fingerprint only mathematical Phase 8 architecture configuration."""

    return _fingerprint(
        {
            "scope": "temporal_attention_architecture_configuration",
            "architecture": temporal_attention_architecture_metadata(
                config
            ),
        }
    )


def temporal_attention_architecture_fingerprint(
    config: TemporalAttentionConfig,
    *,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    implementation_version: str = (
        TEMPORAL_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> str:
    """Return an execution-independent Phase 8 architecture fingerprint."""

    _validate_temporal_attention_config(
        config
    )
    _require_nonempty_string(
        "implementation_version",
        implementation_version,
    )

    metadata = _merge_metadata(
        base=temporal_attention_architecture_metadata(
            config
        ),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    return _fingerprint(
        {
            "provenance_scope": TEMPORAL_ATTENTION_PROVENANCE_SCOPE,
            "implementation_version": implementation_version,
            "component_kind": TEMPORAL_ATTENTION_COMPONENT_KIND,
            "architecture_configuration_fingerprint": (
                temporal_attention_architecture_configuration_fingerprint(
                    config
                )
            ),
            "architecture_metadata": metadata,
        }
    )


def build_temporal_attention_architecture_provenance(
    config: TemporalAttentionConfig,
    *,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    implementation_version: str = (
        TEMPORAL_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> MemoryArchitectureProvenance:
    """Build shared architecture provenance from the explicit allowlist."""

    _validate_temporal_attention_config(
        config
    )
    _require_nonempty_string(
        "implementation_version",
        implementation_version,
    )

    metadata = _merge_metadata(
        base=temporal_attention_architecture_metadata(
            config
        ),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )
    configuration_fingerprint = (
        temporal_attention_architecture_configuration_fingerprint(
            config
        )
    )

    return MemoryArchitectureProvenance(
        component_name=TEMPORAL_ATTENTION_COMPONENT_NAME,
        component_kind=TEMPORAL_ATTENTION_COMPONENT_KIND,
        architecture_fingerprint=(
            temporal_attention_architecture_fingerprint(
                config,
                extra_architecture_metadata=extra_architecture_metadata,
                implementation_version=implementation_version,
            )
        ),
        configuration_fingerprint=configuration_fingerprint,
        implementation_version=implementation_version,
        architecture_metadata={
            **metadata,
            "provenance_scope": TEMPORAL_ATTENTION_PROVENANCE_SCOPE,
        },
    )


# =============================================================================
# Parameter counting and explicit snapshot identity
# =============================================================================


def count_module_parameters(
    module: nn.Module,
) -> tuple[int, int]:
    """Return ``(parameter_count, trainable_parameter_count)``."""

    if not isinstance(
        module,
        nn.Module,
    ):
        raise TypeError(
            "module must be a torch.nn.Module."
        )

    parameter_count = 0
    trainable_count = 0

    for parameter in module.parameters():
        count = int(
            parameter.numel()
        )
        parameter_count += count

        if parameter.requires_grad:
            trainable_count += count

    return (
        parameter_count,
        trainable_count,
    )


def module_parameter_snapshot_fingerprint(
    module: nn.Module,
) -> str:
    """
    Hash every named parameter in deterministic name order.

    Buffers are intentionally excluded. Architecture metadata records fixed
    formulas and non-trainable policies.
    """

    if not isinstance(
        module,
        nn.Module,
    ):
        raise TypeError(
            "module must be a torch.nn.Module."
        )

    digest = sha256()
    digest.update(
        TEMPORAL_ATTENTION_PARAMETER_SNAPSHOT_FORMAT_VERSION.encode(
            "utf-8"
        )
    )

    observed_names: list[str] = []

    for name, parameter in sorted(
        module.named_parameters(),
        key=lambda item: item[
            0
        ],
    ):
        _require_nonempty_string(
            "parameter name",
            name,
        )
        observed_names.append(
            name
        )

        if parameter.is_meta:
            raise ValueError(
                "Cannot fingerprint parameters on the meta device."
            )

        if parameter.layout != torch.strided:
            raise ValueError(
                "Only strided parameters are supported for snapshot "
                f"fingerprinting; observed {parameter.layout} for "
                f"{name!r}."
            )

        tensor = (
            parameter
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
                tensor.dtype
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            json.dumps(
                list(
                    tensor.shape
                ),
                separators=(
                    ",",
                    ":",
                ),
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            b"1"
            if parameter.requires_grad
            else b"0"
        )
        digest.update(
            tensor
            .view(
                torch.uint8
            )
            .numpy()
            .tobytes()
        )

    if len(
        observed_names
    ) != len(
        set(
            observed_names
        )
    ):
        raise ValueError(
            "Module parameter names must be unique."
        )

    return digest.hexdigest()


def build_parameter_snapshot_provenance(
    module: nn.Module,
    *,
    checkpoint_id: str | None = None,
    checkpoint_fingerprint: str | None = None,
    training_step: int | None = None,
) -> MemoryParameterSnapshotProvenance:
    """Explicitly construct a Phase 8 parameter snapshot."""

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

    parameter_count, trainable_count = count_module_parameters(
        module
    )

    return MemoryParameterSnapshotProvenance(
        parameter_snapshot_fingerprint=(
            module_parameter_snapshot_fingerprint(
                module
            )
        ),
        checkpoint_id=checkpoint_id,
        checkpoint_fingerprint=checkpoint_fingerprint,
        training_step=training_step,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_count,
    )


def validate_parameter_snapshot_provenance(
    module: nn.Module,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None,
) -> None:
    """
    Validate an optional snapshot against current parameters.

    Call this before any all-zero-history early return.
    """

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

    parameter_count, trainable_count = count_module_parameters(
        module
    )

    if (
        parameter_snapshot.parameter_count is not None
        and parameter_snapshot.parameter_count != parameter_count
    ):
        raise ValueError(
            "parameter_snapshot.parameter_count does not match the "
            "current temporal-attention module."
        )

    if (
        parameter_snapshot.trainable_parameter_count is not None
        and parameter_snapshot.trainable_parameter_count != trainable_count
    ):
        raise ValueError(
            "parameter_snapshot.trainable_parameter_count does not match "
            "the current temporal-attention module."
        )

    current_fingerprint = module_parameter_snapshot_fingerprint(
        module
    )

    if (
        parameter_snapshot.parameter_snapshot_fingerprint
        != current_fingerprint
    ):
        raise ValueError(
            "parameter_snapshot is stale or belongs to a different "
            "temporal-attention module."
        )


# =============================================================================
# Module/source runtime compatibility
# =============================================================================


def _module_reference_floating_tensor(
    module: nn.Module,
) -> tuple[str, torch.Tensor] | None:
    for name, parameter in module.named_parameters():
        if parameter.is_floating_point():
            return (
                name,
                parameter,
            )

    for name, buffer in module.named_buffers():
        if buffer.is_floating_point():
            return (
                name,
                buffer,
            )

    return None


def validate_temporal_attention_module_source_compatibility(
    module: nn.Module,
    source_encoding: TemporalSequenceEncoding,
    config: TemporalAttentionConfig,
) -> None:
    """
    Validate source shape, dtype, device, and parameter presence.

    The function executes no scoring operation and does not mutate the module
    or source.
    """

    if not isinstance(
        module,
        nn.Module,
    ):
        raise TypeError(
            "module must be a torch.nn.Module."
        )

    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )

    _validate_temporal_attention_config(
        config
    )

    config.validate_against_sequence_dim(
        source_encoding.hidden_dim
    )

    if (
        str(
            source_encoding.dtype
        )
        not in TEMPORAL_ATTENTION_SUPPORTED_FLOATING_DTYPES
    ):
        raise ValueError(
            "Phase 8 temporal attention supports only "
            f"{TEMPORAL_ATTENTION_SUPPORTED_FLOATING_DTYPES}; observed "
            f"{source_encoding.dtype}."
        )

    parameter_count, trainable_count = count_module_parameters(
        module
    )
    reference = _module_reference_floating_tensor(
        module
    )

    if config.score_mode == TemporalAttentionScoreMode.UNIFORM:
        if parameter_count != 0:
            raise ValueError(
                "Uniform temporal attention must not contain trainable or "
                "non-trainable parameters."
            )

        if trainable_count != 0:
            raise ValueError(
                "Uniform temporal attention must not contain trainable "
                "parameters."
            )

    else:
        if parameter_count <= 0:
            raise ValueError(
                "Learned temporal-attention modes require parameters."
            )

        if trainable_count <= 0:
            raise ValueError(
                "Learned temporal-attention modes require trainable "
                "parameters."
            )

        if reference is None:
            raise ValueError(
                "Learned temporal-attention modes require at least one "
                "floating parameter or buffer."
            )

    for name, parameter in module.named_parameters():
        if parameter.is_meta:
            raise ValueError(
                f"Temporal-attention parameter {name!r} is on the meta "
                "device."
            )

        if not parameter.is_floating_point():
            raise ValueError(
                "Temporal-attention parameters must use floating-point "
                f"dtypes; parameter {name!r} uses {parameter.dtype}."
            )

        if parameter.device != source_encoding.device:
            raise ValueError(
                "Temporal-attention parameters and source encoding must "
                "share one device; parameter "
                f"{name!r} uses {parameter.device}, expected "
                f"{source_encoding.device}."
            )

        if parameter.dtype != source_encoding.dtype:
            raise ValueError(
                "Temporal-attention parameters and source encoding must "
                "share one dtype; parameter "
                f"{name!r} uses {parameter.dtype}, expected "
                f"{source_encoding.dtype}."
            )

    for name, buffer in module.named_buffers():
        if buffer.is_meta:
            raise ValueError(
                f"Temporal-attention buffer {name!r} is on the meta device."
            )

        if not buffer.is_floating_point():
            continue

        if buffer.device != source_encoding.device:
            raise ValueError(
                "Temporal-attention floating buffers and source encoding "
                "must share one device; buffer "
                f"{name!r} uses {buffer.device}, expected "
                f"{source_encoding.device}."
            )

        if buffer.dtype != source_encoding.dtype:
            raise ValueError(
                "Temporal-attention floating buffers and source encoding "
                "must share one dtype; buffer "
                f"{name!r} uses {buffer.dtype}, expected "
                f"{source_encoding.dtype}."
            )


# =============================================================================
# Configuration versus execution metadata
# =============================================================================


def validate_config_against_execution_metadata(
    config: TemporalAttentionConfig,
    execution_metadata: TemporalAttentionExecutionMetadata,
) -> None:
    """Validate that one runtime metadata object belongs to ``config``."""

    _validate_temporal_attention_config(
        config
    )
    _validate_execution_metadata(
        execution_metadata
    )

    if execution_metadata.score_mode != config.score_mode:
        raise ValueError(
            "execution_metadata.score_mode does not match config."
        )

    if execution_metadata.pooling_kind != config.schema_pooling_kind:
        raise ValueError(
            "execution_metadata.pooling_kind does not match config."
        )

    if execution_metadata.head_reduction != config.head_reduction:
        raise ValueError(
            "execution_metadata.head_reduction does not match config."
        )

    if (
        execution_metadata.zero_history_policy
        != config.zero_history_policy
    ):
        raise ValueError(
            "execution_metadata.zero_history_policy does not match config."
        )

    if execution_metadata.sequence_dim != config.sequence_dim:
        raise ValueError(
            "execution_metadata.sequence_dim does not match config."
        )

    if execution_metadata.num_heads != config.num_heads:
        raise ValueError(
            "execution_metadata.num_heads does not match config."
        )

    if execution_metadata.output_dim != config.output_dim:
        raise ValueError(
            "execution_metadata.output_dim does not match config."
        )


# =============================================================================
# Execution lineage
# =============================================================================


def temporal_attention_execution_lineage_metadata(
    config: TemporalAttentionConfig,
    execution_metadata: TemporalAttentionExecutionMetadata,
    *,
    source_encoding: TemporalSequenceEncoding,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the frozen execution payload for one Phase 8 run."""

    _validate_temporal_attention_config(
        config
    )
    _validate_execution_metadata(
        execution_metadata
    )

    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )

    validate_config_against_execution_metadata(
        config,
        execution_metadata,
    )

    if execution_metadata.node_count != source_encoding.node_count:
        raise ValueError(
            "execution metadata node count does not match source encoding."
        )

    if (
        execution_metadata.storage_sequence_length
        != source_encoding.sequence_length
    ):
        raise ValueError(
            "execution metadata storage sequence length does not match "
            "source encoding."
        )

    if execution_metadata.device != source_encoding.device:
        raise ValueError(
            "execution metadata and source encoding must share one device."
        )

    if not torch.equal(
        execution_metadata.history_lengths,
        source_encoding.valid_lengths,
    ):
        raise ValueError(
            "execution metadata history lengths must exactly match source "
            "encoding."
        )

    if (
        execution_metadata.source_padding_direction
        != source_encoding.source_history.padding_direction
    ):
        raise ValueError(
            "execution metadata padding direction does not match source "
            "history."
        )

    all_zero = execution_metadata.all_zero_history_short_circuit

    if all_zero:
        if any(
            (
                execution_metadata.scoring_executed,
                execution_metadata.normalization_executed,
                execution_metadata.pooling_executed,
                execution_metadata.head_reduction_executed,
            )
        ):
            raise ValueError(
                "All-zero short-circuit lineage must report every "
                "computational stage as skipped."
            )
    else:
        if not all(
            (
                execution_metadata.scoring_executed,
                execution_metadata.normalization_executed,
                execution_metadata.pooling_executed,
                execution_metadata.head_reduction_executed,
            )
        ):
            raise ValueError(
                "Standard Phase 8 execution must report every "
                "computational stage as executed."
            )

    base = {
        "execution_payload_version": (
            TEMPORAL_ATTENTION_EXECUTION_PAYLOAD_VERSION
        ),
        "training": execution_metadata.training,
        "execution_path": execution_metadata.execution_path.value,
        "all_zero_history_short_circuit": all_zero,
        "scoring_executed": execution_metadata.scoring_executed,
        "normalization_executed": (
            execution_metadata.normalization_executed
        ),
        "pooling_executed": execution_metadata.pooling_executed,
        "head_reduction_executed": (
            execution_metadata.head_reduction_executed
        ),
        "source_node_count": execution_metadata.node_count,
        "storage_sequence_length": (
            execution_metadata.storage_sequence_length
        ),
        "sequence_dim": execution_metadata.sequence_dim,
        "num_heads": execution_metadata.num_heads,
        "output_dim": execution_metadata.output_dim,
        "nonempty_node_count": (
            execution_metadata.nonempty_node_count
        ),
        "zero_history_node_count": (
            execution_metadata.zero_history_node_count
        ),
        "max_valid_length": execution_metadata.max_valid_length,
        "total_valid_timestep_count": (
            execution_metadata.total_valid_timestep_count
        ),
        "valid_node_head_row_count": (
            execution_metadata.valid_node_head_row_count
        ),
        "source_padding_direction": (
            execution_metadata.source_padding_direction.value
        ),
        "score_mode": execution_metadata.score_mode.value,
        "pooling_kind": execution_metadata.pooling_kind.value,
        "head_reduction": execution_metadata.head_reduction.value,
        "zero_history_policy": (
            execution_metadata.zero_history_policy.value
        ),
        "source_encoder_kind": source_encoding.encoder_kind.value,
        "source_dtype": str(
            source_encoding.dtype
        ),
        "source_device": str(
            source_encoding.device
        ),
        "source_encoding_lineage_fingerprint": (
            source_encoding.lineage_fingerprint()
        ),
        "execution_metadata_fingerprint": (
            execution_metadata.fingerprint()
        ),
        "score_family": TEMPORAL_ATTENTION_SCORE_FAMILY,
        "key_projection": TEMPORAL_ATTENTION_KEY_PROJECTION,
        "value_projection": TEMPORAL_ATTENTION_VALUE_PROJECTION,
        "output_projection": TEMPORAL_ATTENTION_OUTPUT_PROJECTION,
        "dropout_active": False,
        "pooling_weights_public_output": (
            TEMPORAL_ATTENTION_POOLING_WEIGHTS_PUBLIC
        ),
        "pooling_weights_detached": False,
        "pooling_weight_axis_order": (
            TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER
        ),
        "per_head_pooled_states_retained": False,
        "hazard_context_consumed": False,
        "external_node_context_consumed": False,
        "temporal_coordinates_consumed": False,
        "feature_observation_mask_consumed": False,
        "cross_node_mixing": False,
    }

    return _merge_metadata(
        base=base,
        extra=extra_lineage_metadata,
        name="extra_lineage_metadata",
    )


def build_temporal_attention_computation_provenance(
    *,
    source_encoding: TemporalSequenceEncoding,
    config: TemporalAttentionConfig,
    execution_metadata: TemporalAttentionExecutionMetadata,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None = None,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
    operation_name: str = TEMPORAL_ATTENTION_OPERATION_NAME,
    implementation_version: str = (
        TEMPORAL_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> MemoryComputationProvenance:
    """Build complete provenance for one generic temporal-attention run."""

    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )

    _validate_temporal_attention_config(
        config
    )
    _validate_execution_metadata(
        execution_metadata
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

    _require_nonempty_string(
        "operation_name",
        operation_name,
    )
    _require_nonempty_string(
        "implementation_version",
        implementation_version,
    )

    validate_config_against_execution_metadata(
        config,
        execution_metadata,
    )

    if execution_metadata.node_count != source_encoding.node_count:
        raise ValueError(
            "execution metadata node count does not match source encoding."
        )

    if (
        execution_metadata.storage_sequence_length
        != source_encoding.sequence_length
    ):
        raise ValueError(
            "execution metadata storage sequence length does not match "
            "source encoding."
        )

    if execution_metadata.device != source_encoding.device:
        raise ValueError(
            "execution metadata and source encoding must share one device."
        )

    if not torch.equal(
        execution_metadata.history_lengths,
        source_encoding.valid_lengths,
    ):
        raise ValueError(
            "execution metadata history lengths must exactly match source "
            "encoding."
        )

    architecture = build_temporal_attention_architecture_provenance(
        config,
        extra_architecture_metadata=extra_architecture_metadata,
        implementation_version=implementation_version,
    )

    lineage_metadata = temporal_attention_execution_lineage_metadata(
        config,
        execution_metadata,
        source_encoding=source_encoding,
        extra_lineage_metadata=extra_lineage_metadata,
    )

    snapshot_fingerprint = (
        parameter_snapshot.parameter_snapshot_fingerprint
        if parameter_snapshot is not None
        else None
    )
    source_history = source_encoding.source_history

    lineage = MemoryExecutionLineage(
        operation_name=operation_name,
        source_lineage_fingerprints=(
            source_encoding.lineage_fingerprint(),
        ),
        architecture_fingerprint=(
            architecture.architecture_fingerprint
        ),
        parameter_snapshot_fingerprint=snapshot_fingerprint,
        configuration_fingerprint=(
            architecture.configuration_fingerprint
        ),
        node_axis_fingerprint=(
            source_history
            .node_axis
            .fingerprint()
        ),
        temporal_axis_fingerprint=(
            source_history
            .temporal_alignment_fingerprint()
        ),
        feature_axis_fingerprint=(
            source_history
            .feature_axis
            .fingerprint()
        ),
        lineage_metadata={
            **lineage_metadata,
            "temporal_attention_component_kind": (
                TEMPORAL_ATTENTION_COMPONENT_KIND
            ),
            "provenance_scope": TEMPORAL_ATTENTION_PROVENANCE_SCOPE,
        },
    )

    return MemoryComputationProvenance(
        architecture=architecture,
        lineage=lineage,
        parameter_snapshot=parameter_snapshot,
    )


# =============================================================================
# Import-boundary declaration
# =============================================================================


# Private module: no package-level public export surface.
__all__: tuple[str, ...] = ()
