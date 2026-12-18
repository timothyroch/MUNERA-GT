"""
Private provenance utilities for Phase 10 hazard-to-memory cross-attention.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    _provenance.py

This module centralizes the reproducibility and compatibility boundary for the
initial Phase 10 implementation:

- explicit cross-attention architecture identity;
- explicit hazard-memory-fusion architecture identity;
- deterministic architecture fingerprints;
- optional parameter-snapshot fingerprints;
- module/source dtype, device, dimension, and parameter compatibility;
- configuration/execution-metadata compatibility;
- retrieval and fusion execution lineage;
- complete ``MemoryComputationProvenance`` construction.

Retrieval lineage boundary
--------------------------
Hazard cross-attention reads only:

- ``UrbanMemory.sequence_encoding``; and
- one explicitly node-aligned ``HazardQueryEncoding``.

The optional generic pooled memory is deliberately excluded from retrieval
source lineage. Consequently, changing an unused generic pooling result cannot
change the identity of an otherwise identical retrieval computation.

Fusion lineage boundary
-----------------------
The separate fusion stage preserves the exact:

- ``UrbanMemory``;
- ``HazardQueryEncoding``; and
- ``TemporalQueryRetrievalOutput``.

Its lineage therefore includes all three source lineage fingerprints.

Parameter snapshots
-------------------
Snapshots are optional and explicit. Ordinary forward execution must never hash
parameters automatically. A supplied snapshot must be validated before an
all-zero-history short circuit so stale parameters cannot pass unnoticed merely
because the numerical attention core was skipped.

Interpretation
--------------
Fingerprints provide deterministic software identities for reproducibility,
alignment checking, and lineage auditing. They do not establish causal temporal
importance, attention faithfulness, calibrated uncertainty, or semantic
equivalence between independently trained modules.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Final, Mapping

import torch
from torch import nn

from ..hazard_query_encoder import HazardQueryEncoding
from ...memory.config import (
    HazardMemoryFusionConfig,
    TemporalAttentionScoreKind,
    TemporalCrossAttentionConfig,
)
from ...memory.schemas.hazard_queried_memory import (
    HazardMemoryFusionPolicy,
    TemporalQueryRetrievalHeadReduction,
    TemporalQueryRetrievalKind,
    TemporalQueryRetrievalZeroHistoryPolicy,
    hazard_query_alignment_fingerprint,
)
from ...memory.schemas.provenance import (
    MemoryArchitectureProvenance,
    MemoryComputationProvenance,
    MemoryExecutionLineage,
    MemoryParameterSnapshotProvenance,
)
from ...memory.schemas.urban_memory import UrbanMemory
from .schemas import (
    HAZARD_CROSS_ATTENTION_ALL_ZERO_BATCH_POLICY,
    HAZARD_CROSS_ATTENTION_DROPOUT_POLICY,
    HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY,
    HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY,
    HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER,
    HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY,
    HAZARD_CROSS_ATTENTION_PADDING_POLICY,
    HAZARD_CROSS_ATTENTION_PROJECTION_POLICY,
    HAZARD_CROSS_ATTENTION_QUERY_CARDINALITY_POLICY,
    HAZARD_CROSS_ATTENTION_SCORE_FAMILY,
    HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY,
    HAZARD_CROSS_ATTENTION_SOURCE_IDENTITY_POLICY,
    HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY,
    HAZARD_CROSS_ATTENTION_WEIGHT_AXIS_ORDER,
    HAZARD_CROSS_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY,
    HAZARD_CROSS_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY,
    HAZARD_MEMORY_FUSION_INITIAL_IMPLEMENTATION_POLICY,
    HAZARD_MEMORY_FUSION_STAGE_POLICY,
    HazardCrossAttentionExecutionMetadata,
    HazardCrossAttentionExecutionPath,
    HazardCrossAttentionRun,
    HazardMemoryFusionExecutionMetadata,
    HazardMemoryFusionExecutionPath,
)


# =============================================================================
# Private utility identity and frozen Phase 10 policies
# =============================================================================


HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_PROVENANCE_SCOPE: Final[str] = (
    "hazard_cross_attention_architecture_execution_and_parameter_lineage"
)

HAZARD_MEMORY_FUSION_PROVENANCE_SCOPE: Final[str] = (
    "hazard_memory_fusion_architecture_execution_and_parameter_lineage"
)

HAZARD_CROSS_ATTENTION_ARCHITECTURE_PAYLOAD_VERSION: Final[str] = "0.1"
HAZARD_CROSS_ATTENTION_EXECUTION_PAYLOAD_VERSION: Final[str] = "0.1"
HAZARD_MEMORY_FUSION_ARCHITECTURE_PAYLOAD_VERSION: Final[str] = "0.1"
HAZARD_MEMORY_FUSION_EXECUTION_PAYLOAD_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_PARAMETER_SNAPSHOT_FORMAT_VERSION: Final[str] = (
    "hazard_cross_attention_named_parameters_v1"
)

HAZARD_MEMORY_FUSION_PARAMETER_SNAPSHOT_FORMAT_VERSION: Final[str] = (
    "hazard_memory_fusion_named_parameters_v1"
)

HAZARD_CROSS_ATTENTION_COMPONENT_NAME: Final[str] = (
    "hazard_to_memory_cross_attention"
)

HAZARD_CROSS_ATTENTION_COMPONENT_KIND: Final[str] = (
    "hazard_conditioned_temporal_cross_attention_retrieval"
)

HAZARD_CROSS_ATTENTION_OPERATION_NAME: Final[str] = (
    "retrieve_hazard_conditioned_temporal_memory"
)

HAZARD_MEMORY_FUSION_COMPONENT_NAME: Final[str] = (
    "hazard_memory_output_fusion"
)

HAZARD_MEMORY_FUSION_COMPONENT_KIND: Final[str] = (
    "post_retrieval_hazard_query_residual_fusion"
)

HAZARD_MEMORY_FUSION_OPERATION_NAME: Final[str] = (
    "fuse_hazard_query_with_retrieved_memory"
)

HAZARD_CROSS_ATTENTION_QUERY_PROJECTION_PARAMETERIZATION: Final[str] = (
    "linear_query_dim_to_total_key_dim"
)

HAZARD_CROSS_ATTENTION_KEY_PROJECTION_PARAMETERIZATION: Final[str] = (
    "linear_sequence_dim_to_total_key_dim"
)

HAZARD_CROSS_ATTENTION_VALUE_PROJECTION_PARAMETERIZATION: Final[str] = (
    "linear_sequence_dim_to_total_value_dim"
)

HAZARD_CROSS_ATTENTION_OUTPUT_PROJECTION_PARAMETERIZATION: Final[str] = (
    "linear_head_major_value_concat_to_retrieval_dim"
)

HAZARD_CROSS_ATTENTION_INVALID_WEIGHT_POLICY: Final[str] = (
    "exact_zero_at_invalid_timesteps"
)

HAZARD_CROSS_ATTENTION_NONEMPTY_NORMALIZATION_POLICY: Final[str] = (
    "unit_mass_within_floating_tolerance_per_node_head"
)

HAZARD_CROSS_ATTENTION_ATTENTION_WEIGHTS_PUBLIC: Final[bool] = True
HAZARD_CROSS_ATTENTION_PROJECTED_STATES_PUBLIC: Final[bool] = False
HAZARD_CROSS_ATTENTION_SCORES_PUBLIC: Final[bool] = False
HAZARD_CROSS_ATTENTION_HAZARD_CONDITIONED: Final[bool] = True
HAZARD_CROSS_ATTENTION_CROSS_NODE_MIXING: Final[bool] = False
HAZARD_CROSS_ATTENTION_TEMPORAL_COORDINATES_CONSUMED: Final[bool] = False
HAZARD_CROSS_ATTENTION_FEATURE_OBSERVATION_MASK_CONSUMED: Final[bool] = False

HAZARD_MEMORY_FUSION_RETRIEVED_ONLY_PARAMETERIZATION: Final[str] = (
    "identity_reuse_of_exact_retrieved_context"
)

HAZARD_MEMORY_FUSION_PROJECTED_SUM_PARAMETERIZATION: Final[str] = (
    "retrieved_context_plus_explicit_linear_hazard_query_projection"
)

HAZARD_MEMORY_FUSION_GENERIC_POOLING_CONSUMED: Final[bool] = False
HAZARD_MEMORY_FUSION_CURRENT_NODE_STATE_CONSUMED: Final[bool] = False

HAZARD_CROSS_ATTENTION_SUPPORTED_FLOATING_DTYPES: Final[
    tuple[str, ...]
] = (
    "torch.float32",
    "torch.float64",
)


# =============================================================================
# Canonical component identity
# =============================================================================


def canonical_hazard_cross_attention_component_name() -> str:
    """Return the architecture-level retrieval component name."""

    return HAZARD_CROSS_ATTENTION_COMPONENT_NAME


def canonical_hazard_cross_attention_component_kind() -> str:
    """Return the canonical retrieval component kind."""

    return HAZARD_CROSS_ATTENTION_COMPONENT_KIND


def canonical_hazard_cross_attention_operation_name() -> str:
    """Return the canonical retrieval operation name."""

    return HAZARD_CROSS_ATTENTION_OPERATION_NAME


def canonical_hazard_memory_fusion_component_name() -> str:
    """Return the architecture-level fusion component name."""

    return HAZARD_MEMORY_FUSION_COMPONENT_NAME


def canonical_hazard_memory_fusion_component_kind() -> str:
    """Return the canonical fusion component kind."""

    return HAZARD_MEMORY_FUSION_COMPONENT_KIND


def canonical_hazard_memory_fusion_operation_name() -> str:
    """Return the canonical fusion operation name."""

    return HAZARD_MEMORY_FUSION_OPERATION_NAME


# =============================================================================
# Generic validation and canonical JSON
# =============================================================================


def _require_nonempty_string(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def _require_optional_nonempty_string(
    name: str,
    value: str | None,
) -> None:
    if value is not None:
        _require_nonempty_string(name, value)


def _require_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _require_optional_nonnegative_int(
    name: str,
    value: int | None,
) -> None:
    if value is not None:
        _require_nonnegative_int(name, value)


def _validate_cross_attention_config(
    config: TemporalCrossAttentionConfig,
) -> None:
    if not isinstance(config, TemporalCrossAttentionConfig):
        raise TypeError(
            "config must be a TemporalCrossAttentionConfig."
        )

    if (
        config.retrieval_kind
        != TemporalQueryRetrievalKind.MULTIHEAD_CROSS_ATTENTION
    ):
        raise NotImplementedError(
            "Phase 10 implements only "
            "retrieval_kind='multihead_cross_attention'."
        )

    if config.score_kind != TemporalAttentionScoreKind.SCALED_DOT_PRODUCT:
        raise NotImplementedError(
            "Phase 10 implements only score_kind='scaled_dot_product'."
        )

    if (
        config.head_reduction
        != TemporalQueryRetrievalHeadReduction.CONCAT_PROJECTION
    ):
        raise NotImplementedError(
            "Phase 10 implements only "
            "head_reduction='concat_projection'."
        )

    if config.head_reduction_weights is not None:
        raise ValueError(
            "Phase 10 concat-projection retrieval does not use "
            "head_reduction_weights."
        )

    if config.attention_dropout != 0.0 or config.output_dropout != 0.0:
        raise NotImplementedError(
            "Initial Phase 10 cross-attention requires attention_dropout=0 "
            "and output_dropout=0."
        )

    if (
        config.zero_history_policy
        == TemporalQueryRetrievalZeroHistoryPolicy.LEARNED_FALLBACK
    ):
        raise NotImplementedError(
            "Initial Phase 10 cross-attention does not implement "
            "zero_history_policy='learned_fallback'."
        )


def _validate_fusion_config(
    config: HazardMemoryFusionConfig,
) -> None:
    if not isinstance(config, HazardMemoryFusionConfig):
        raise TypeError(
            "config must be a HazardMemoryFusionConfig."
        )

    if config.policy not in {
        HazardMemoryFusionPolicy.RETRIEVED_ONLY,
        HazardMemoryFusionPolicy.PROJECTED_SUM,
    }:
        raise NotImplementedError(
            "Initial Phase 10 fusion implements only "
            "'retrieved_only' and 'projected_sum'."
        )

    if config.dropout != 0.0:
        raise NotImplementedError(
            "Initial Phase 10 hazard-memory fusion requires dropout=0."
        )

    if config.include_generic_pooled_memory:
        raise NotImplementedError(
            "Initial Phase 10 fusion does not consume generic pooled memory."
        )

    if config.include_current_node_state:
        raise NotImplementedError(
            "Initial Phase 10 fusion does not consume current node state."
        )

    if config.current_node_dim is not None:
        raise ValueError(
            "current_node_dim must be None because current node state is not "
            "consumed by initial Phase 10 fusion."
        )

    if config.projection_hidden_dim is not None:
        raise NotImplementedError(
            "Initial Phase 10 fusion uses a single explicit linear hazard-"
            "query projection and requires projection_hidden_dim=None."
        )

    if not config.include_retrieved_context:
        raise ValueError(
            "Phase 10 hazard-memory fusion must include retrieved context."
        )

    if config.policy == HazardMemoryFusionPolicy.RETRIEVED_ONLY:
        if config.include_hazard_query:
            raise ValueError(
                "retrieved_only fusion must not include the hazard query."
            )
    else:
        if not config.include_hazard_query:
            raise ValueError(
                "projected_sum fusion requires include_hazard_query=True."
            )


def _validate_cross_execution_metadata(
    execution_metadata: HazardCrossAttentionExecutionMetadata,
) -> None:
    if not isinstance(
        execution_metadata,
        HazardCrossAttentionExecutionMetadata,
    ):
        raise TypeError(
            "execution_metadata must be a "
            "HazardCrossAttentionExecutionMetadata."
        )


def _validate_fusion_execution_metadata(
    execution_metadata: HazardMemoryFusionExecutionMetadata,
) -> None:
    if not isinstance(
        execution_metadata,
        HazardMemoryFusionExecutionMetadata,
    ):
        raise TypeError(
            "execution_metadata must be a "
            "HazardMemoryFusionExecutionMetadata."
        )


def _to_plain_json_value(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                "Provenance metadata cannot contain NaN or infinity."
            )
        return value

    if isinstance(value, Enum):
        return _to_plain_json_value(value.value)

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, torch.dtype):
        return str(value)

    if isinstance(value, torch.device):
        return str(value)

    if is_dataclass(value) and not isinstance(value, type):
        return _to_plain_json_value(asdict(value))

    if isinstance(value, Mapping):
        converted: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    "Provenance metadata mapping keys must be strings."
                )
            _require_nonempty_string("provenance metadata key", key)
            converted[key] = _to_plain_json_value(item)
        return converted

    if isinstance(value, (tuple, list)):
        return [_to_plain_json_value(item) for item in value]

    raise TypeError(
        "Unsupported provenance metadata value of type "
        f"{type(value).__name__!r}."
    )


def _canonical_json(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping):
        raise TypeError(
            "Canonical provenance payload must be a mapping."
        )

    plain = _to_plain_json_value(payload)
    if not isinstance(plain, dict):
        raise TypeError(
            "Canonical provenance payload must convert to a mapping."
        )

    return json.dumps(
        plain,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(payload: Mapping[str, Any]) -> str:
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _merge_metadata(
    *,
    base: Mapping[str, Any],
    extra: Mapping[str, Any] | None,
    name: str,
) -> dict[str, Any]:
    result = dict(base)

    if extra is None:
        return result

    if not isinstance(extra, Mapping):
        raise TypeError(f"{name} must be a mapping or None.")

    collisions = sorted(set(result) & set(extra))
    if collisions:
        raise ValueError(
            f"{name} cannot override frozen keys: {collisions}."
        )

    for key, value in extra.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} keys must be strings.")
        _require_nonempty_string(f"{name} key", key)
        result[key] = value

    _to_plain_json_value(result)
    return result


# =============================================================================
# Effective dimensions and expected parameter counts
# =============================================================================


def resolved_hazard_cross_attention_dimensions(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
) -> dict[str, int]:
    """Return the effective Phase 10 projection and head dimensions."""

    _validate_cross_attention_config(config)
    _require_nonnegative_int("sequence_dim", sequence_dim)
    if sequence_dim <= 0:
        raise ValueError("sequence_dim must be strictly positive.")

    config.validate_against_sequence_dim(sequence_dim)

    key_dim = sequence_dim if config.key_dim is None else config.key_dim
    value_dim = sequence_dim if config.value_dim is None else config.value_dim

    if key_dim % config.num_heads != 0:
        raise ValueError("Resolved key_dim must be divisible by num_heads.")
    if value_dim % config.num_heads != 0:
        raise ValueError("Resolved value_dim must be divisible by num_heads.")

    return {
        "query_dim": config.query_dim,
        "sequence_dim": sequence_dim,
        "key_dim": key_dim,
        "value_dim": value_dim,
        "num_heads": config.num_heads,
        "key_head_dim": key_dim // config.num_heads,
        "value_head_dim": value_dim // config.num_heads,
        "output_dim": config.output_dim,
    }


def expected_hazard_cross_attention_parameter_count(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
) -> int:
    """Return the exact parameter count of the four frozen projections."""

    dimensions = resolved_hazard_cross_attention_dimensions(
        config,
        sequence_dim=sequence_dim,
    )
    bias = 1 if config.use_bias else 0

    query_projection = (
        dimensions["query_dim"] * dimensions["key_dim"]
        + bias * dimensions["key_dim"]
    )
    key_projection = (
        dimensions["sequence_dim"] * dimensions["key_dim"]
        + bias * dimensions["key_dim"]
    )
    value_projection = (
        dimensions["sequence_dim"] * dimensions["value_dim"]
        + bias * dimensions["value_dim"]
    )
    output_projection = (
        dimensions["value_dim"] * dimensions["output_dim"]
        + bias * dimensions["output_dim"]
    )

    return (
        query_projection
        + key_projection
        + value_projection
        + output_projection
    )


def expected_hazard_memory_fusion_parameter_count(
    config: HazardMemoryFusionConfig,
    *,
    retrieval_dim: int,
    query_dim: int,
) -> int:
    """Return the exact parameter count of the initial fusion policy."""

    validate_hazard_memory_fusion_dimensions(
        config,
        retrieval_dim=retrieval_dim,
        query_dim=query_dim,
    )

    if config.policy == HazardMemoryFusionPolicy.RETRIEVED_ONLY:
        return 0

    bias = config.output_dim if config.use_bias else 0
    return query_dim * config.output_dim + bias


# =============================================================================
# Cross-attention architecture identity
# =============================================================================


def hazard_cross_attention_architecture_metadata(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
) -> dict[str, Any]:
    """Return the explicit initial Phase 10 retrieval architecture allowlist."""

    dimensions = resolved_hazard_cross_attention_dimensions(
        config,
        sequence_dim=sequence_dim,
    )
    score_scale = 1.0 / math.sqrt(float(dimensions["key_head_dim"]))

    return {
        "architecture_payload_version": (
            HAZARD_CROSS_ATTENTION_ARCHITECTURE_PAYLOAD_VERSION
        ),
        "component_kind": HAZARD_CROSS_ATTENTION_COMPONENT_KIND,
        "retrieval_kind": config.retrieval_kind.value,
        "score_kind": config.score_kind.value,
        "score_family": HAZARD_CROSS_ATTENTION_SCORE_FAMILY,
        "score_scale_policy": HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY,
        "score_scale": score_scale,
        **dimensions,
        "head_reduction": config.head_reduction.value,
        "head_combination_policy": (
            HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY
        ),
        "head_concat_order": HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER,
        "query_cardinality_policy": (
            HAZARD_CROSS_ATTENTION_QUERY_CARDINALITY_POLICY
        ),
        "supported_query_alignment_scopes": [
            "node",
            "graph_broadcast",
        ],
        "key_source_policy": HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY,
        "value_source_policy": HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY,

        "generic_pooling_policy": (
            HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY
        ),
        "generic_pooling_consumed": False,
        "projection_policy": HAZARD_CROSS_ATTENTION_PROJECTION_POLICY,

        "query_projection_parameterization": (
            HAZARD_CROSS_ATTENTION_QUERY_PROJECTION_PARAMETERIZATION
        ),
        "key_projection_parameterization": (
            HAZARD_CROSS_ATTENTION_KEY_PROJECTION_PARAMETERIZATION
        ),
        "value_projection_parameterization": (
            HAZARD_CROSS_ATTENTION_VALUE_PROJECTION_PARAMETERIZATION
        ),
        "output_projection_parameterization": (
            HAZARD_CROSS_ATTENTION_OUTPUT_PROJECTION_PARAMETERIZATION
        ),
        "projection_bias": config.use_bias,
        "attention_dropout": 0.0,
        "output_dropout": 0.0,
        "dropout_policy": HAZARD_CROSS_ATTENTION_DROPOUT_POLICY,
        "zero_history_policy": config.zero_history_policy.value,
        "invalid_weight_policy": HAZARD_CROSS_ATTENTION_INVALID_WEIGHT_POLICY,
        "nonempty_normalization_policy": (
            HAZARD_CROSS_ATTENTION_NONEMPTY_NORMALIZATION_POLICY
        ),
        "padding_policy": HAZARD_CROSS_ATTENTION_PADDING_POLICY,
        "zero_history_weight_policy": (
            HAZARD_CROSS_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY
        ),
        "zero_history_output_policy": (
            HAZARD_CROSS_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY
        ),
        "all_zero_batch_policy": (
            HAZARD_CROSS_ATTENTION_ALL_ZERO_BATCH_POLICY
        ),
        "source_identity_policy": (
            HAZARD_CROSS_ATTENTION_SOURCE_IDENTITY_POLICY
        ),
        "weight_axis_order": HAZARD_CROSS_ATTENTION_WEIGHT_AXIS_ORDER,
        "attention_weights_public_output": (
            HAZARD_CROSS_ATTENTION_ATTENTION_WEIGHTS_PUBLIC
        ),
        "projected_states_public": (
            HAZARD_CROSS_ATTENTION_PROJECTED_STATES_PUBLIC
        ),
        "scores_public": HAZARD_CROSS_ATTENTION_SCORES_PUBLIC,
        "hazard_conditioned": HAZARD_CROSS_ATTENTION_HAZARD_CONDITIONED,
        "cross_node_mixing": HAZARD_CROSS_ATTENTION_CROSS_NODE_MIXING,
        "temporal_coordinates_consumed": (
            HAZARD_CROSS_ATTENTION_TEMPORAL_COORDINATES_CONSUMED
        ),
        "feature_observation_mask_consumed": (
            HAZARD_CROSS_ATTENTION_FEATURE_OBSERVATION_MASK_CONSUMED
        ),
        "supported_floating_dtypes": list(
            HAZARD_CROSS_ATTENTION_SUPPORTED_FLOATING_DTYPES
        ),
        "expected_parameter_count": (
            expected_hazard_cross_attention_parameter_count(
                config,
                sequence_dim=sequence_dim,
            )
        ),
    }


def hazard_cross_attention_architecture_configuration_fingerprint(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
) -> str:
    """Fingerprint the effective mathematical retrieval architecture."""

    return _fingerprint(
        {
            "scope": "hazard_cross_attention_architecture_configuration",
            "architecture": hazard_cross_attention_architecture_metadata(
                config,
                sequence_dim=sequence_dim,
            ),
        }
    )


def hazard_cross_attention_architecture_fingerprint(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> str:
    """Return an execution-independent Phase 10 retrieval fingerprint."""

    _validate_cross_attention_config(config)
    _require_nonempty_string("implementation_version", implementation_version)

    metadata = _merge_metadata(
        base=hazard_cross_attention_architecture_metadata(
            config,
            sequence_dim=sequence_dim,
        ),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    return _fingerprint(
        {
            "provenance_scope": HAZARD_CROSS_ATTENTION_PROVENANCE_SCOPE,
            "implementation_version": implementation_version,
            "component_kind": HAZARD_CROSS_ATTENTION_COMPONENT_KIND,
            "architecture_configuration_fingerprint": (
                hazard_cross_attention_architecture_configuration_fingerprint(
                    config,
                    sequence_dim=sequence_dim,
                )
            ),
            "architecture_metadata": metadata,
        }
    )


def build_hazard_cross_attention_architecture_provenance(
    config: TemporalCrossAttentionConfig,
    *,
    sequence_dim: int,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> MemoryArchitectureProvenance:
    """Build shared architecture provenance for Phase 10 retrieval."""

    _validate_cross_attention_config(config)
    _require_nonempty_string("implementation_version", implementation_version)

    metadata = _merge_metadata(
        base=hazard_cross_attention_architecture_metadata(
            config,
            sequence_dim=sequence_dim,
        ),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )
    configuration_fingerprint = (
        hazard_cross_attention_architecture_configuration_fingerprint(
            config,
            sequence_dim=sequence_dim,
        )
    )

    return MemoryArchitectureProvenance(
        component_name=HAZARD_CROSS_ATTENTION_COMPONENT_NAME,
        component_kind=HAZARD_CROSS_ATTENTION_COMPONENT_KIND,
        architecture_fingerprint=hazard_cross_attention_architecture_fingerprint(
            config,
            sequence_dim=sequence_dim,
            extra_architecture_metadata=extra_architecture_metadata,
            implementation_version=implementation_version,
        ),
        configuration_fingerprint=configuration_fingerprint,
        implementation_version=implementation_version,
        architecture_metadata={
            **metadata,
            "provenance_scope": HAZARD_CROSS_ATTENTION_PROVENANCE_SCOPE,
        },
    )


# =============================================================================
# Fusion architecture identity
# =============================================================================


def validate_hazard_memory_fusion_dimensions(
    config: HazardMemoryFusionConfig,
    *,
    retrieval_dim: int,
    query_dim: int,
) -> None:
    """Validate effective dimensions for the initial Phase 10 fusion modes."""

    _validate_fusion_config(config)

    _require_nonnegative_int("retrieval_dim", retrieval_dim)
    _require_nonnegative_int("query_dim", query_dim)
    if retrieval_dim <= 0:
        raise ValueError("retrieval_dim must be strictly positive.")
    if query_dim <= 0:
        raise ValueError("query_dim must be strictly positive.")

    config.validate_against_dimensions(
        retrieval_dim=retrieval_dim,
        query_dim=query_dim,
        generic_memory_dim=None,
    )

    if config.output_dim != retrieval_dim:
        raise ValueError(
            "Initial Phase 10 fusion requires output_dim == retrieval_dim "
            "for both retrieved_only and projected_sum."
        )


def hazard_memory_fusion_architecture_metadata(
    config: HazardMemoryFusionConfig,
    *,
    retrieval_dim: int,
    query_dim: int,
) -> dict[str, Any]:
    """Return the explicit initial Phase 10 fusion architecture allowlist."""

    validate_hazard_memory_fusion_dimensions(
        config,
        retrieval_dim=retrieval_dim,
        query_dim=query_dim,
    )

    projected_sum = config.policy == HazardMemoryFusionPolicy.PROJECTED_SUM
    parameterization = (
        HAZARD_MEMORY_FUSION_PROJECTED_SUM_PARAMETERIZATION
        if projected_sum
        else HAZARD_MEMORY_FUSION_RETRIEVED_ONLY_PARAMETERIZATION
    )

    return {
        "architecture_payload_version": (
            HAZARD_MEMORY_FUSION_ARCHITECTURE_PAYLOAD_VERSION
        ),
        "component_kind": HAZARD_MEMORY_FUSION_COMPONENT_KIND,
        "fusion_policy": config.policy.value,
        "stage_policy": HAZARD_MEMORY_FUSION_STAGE_POLICY,
        "initial_implementation_policy": (
            HAZARD_MEMORY_FUSION_INITIAL_IMPLEMENTATION_POLICY
        ),
        "parameterization": parameterization,
        "query_dim": query_dim,
        "retrieval_dim": retrieval_dim,
        "output_dim": config.output_dim,
        "include_retrieved_context": True,
        "include_hazard_query": projected_sum,
        "generic_pooled_memory_consumed": (
            HAZARD_MEMORY_FUSION_GENERIC_POOLING_CONSUMED
        ),
        "current_node_state_consumed": (
            HAZARD_MEMORY_FUSION_CURRENT_NODE_STATE_CONSUMED
        ),
        "query_projection": (
            "linear_query_dim_to_retrieval_dim"
            if projected_sum
            else "none"
        ),
        "query_projection_bias": config.use_bias if projected_sum else None,
        "residual_addition": projected_sum,
        "retrieved_context_identity_reused": not projected_sum,
        "dropout": 0.0,
        "preserve_components_for_diagnostics": (
            config.preserve_components_for_diagnostics
        ),
        "expected_parameter_count": (
            expected_hazard_memory_fusion_parameter_count(
                config,
                retrieval_dim=retrieval_dim,
                query_dim=query_dim,
            )
        ),
    }


def hazard_memory_fusion_architecture_configuration_fingerprint(
    config: HazardMemoryFusionConfig,
    *,
    retrieval_dim: int,
    query_dim: int,
) -> str:
    """Fingerprint the effective mathematical fusion architecture."""

    return _fingerprint(
        {
            "scope": "hazard_memory_fusion_architecture_configuration",
            "architecture": hazard_memory_fusion_architecture_metadata(
                config,
                retrieval_dim=retrieval_dim,
                query_dim=query_dim,
            ),
        }
    )


def hazard_memory_fusion_architecture_fingerprint(
    config: HazardMemoryFusionConfig,
    *,
    retrieval_dim: int,
    query_dim: int,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> str:
    """Return an execution-independent Phase 10 fusion fingerprint."""

    _validate_fusion_config(config)
    _require_nonempty_string("implementation_version", implementation_version)

    metadata = _merge_metadata(
        base=hazard_memory_fusion_architecture_metadata(
            config,
            retrieval_dim=retrieval_dim,
            query_dim=query_dim,
        ),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    return _fingerprint(
        {
            "provenance_scope": HAZARD_MEMORY_FUSION_PROVENANCE_SCOPE,
            "implementation_version": implementation_version,
            "component_kind": HAZARD_MEMORY_FUSION_COMPONENT_KIND,
            "architecture_configuration_fingerprint": (
                hazard_memory_fusion_architecture_configuration_fingerprint(
                    config,
                    retrieval_dim=retrieval_dim,
                    query_dim=query_dim,
                )
            ),
            "architecture_metadata": metadata,
        }
    )


def build_hazard_memory_fusion_architecture_provenance(
    config: HazardMemoryFusionConfig,
    *,
    retrieval_dim: int,
    query_dim: int,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> MemoryArchitectureProvenance:
    """Build shared architecture provenance for Phase 10 fusion."""

    _validate_fusion_config(config)
    _require_nonempty_string("implementation_version", implementation_version)

    metadata = _merge_metadata(
        base=hazard_memory_fusion_architecture_metadata(
            config,
            retrieval_dim=retrieval_dim,
            query_dim=query_dim,
        ),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )
    configuration_fingerprint = (
        hazard_memory_fusion_architecture_configuration_fingerprint(
            config,
            retrieval_dim=retrieval_dim,
            query_dim=query_dim,
        )
    )

    return MemoryArchitectureProvenance(
        component_name=HAZARD_MEMORY_FUSION_COMPONENT_NAME,
        component_kind=HAZARD_MEMORY_FUSION_COMPONENT_KIND,
        architecture_fingerprint=hazard_memory_fusion_architecture_fingerprint(
            config,
            retrieval_dim=retrieval_dim,
            query_dim=query_dim,
            extra_architecture_metadata=extra_architecture_metadata,
            implementation_version=implementation_version,
        ),
        configuration_fingerprint=configuration_fingerprint,
        implementation_version=implementation_version,
        architecture_metadata={
            **metadata,
            "provenance_scope": HAZARD_MEMORY_FUSION_PROVENANCE_SCOPE,
        },
    )


# =============================================================================
# Parameter counting and explicit snapshot identity
# =============================================================================


def count_module_parameters(module: nn.Module) -> tuple[int, int]:
    """Return ``(parameter_count, trainable_parameter_count)``."""

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")

    parameter_count = 0
    trainable_count = 0

    for parameter in module.parameters():
        count = int(parameter.numel())
        parameter_count += count
        if parameter.requires_grad:
            trainable_count += count

    return parameter_count, trainable_count


def _module_parameter_snapshot_fingerprint(
    module: nn.Module,
    *,
    format_version: str,
) -> str:
    """Hash every named parameter in deterministic name order."""

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")
    _require_nonempty_string("format_version", format_version)

    digest = sha256()
    digest.update(format_version.encode("utf-8"))
    observed_names: list[str] = []

    for name, parameter in sorted(
        module.named_parameters(),
        key=lambda item: item[0],
    ):
        _require_nonempty_string("parameter name", name)
        observed_names.append(name)

        if parameter.is_meta:
            raise ValueError(
                "Cannot fingerprint parameters on the meta device."
            )
        if parameter.layout != torch.strided:
            raise ValueError(
                "Only strided parameters are supported for snapshot "
                f"fingerprinting; observed {parameter.layout} for {name!r}."
            )

        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(
            json.dumps(
                list(tensor.shape),
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"1" if parameter.requires_grad else b"0")
        digest.update(tensor.view(torch.uint8).numpy().tobytes())

    if len(observed_names) != len(set(observed_names)):
        raise ValueError("Module parameter names must be unique.")

    return digest.hexdigest()


def hazard_cross_attention_module_parameter_snapshot_fingerprint(
    module: nn.Module,
) -> str:
    """Return the deterministic parameter identity of a retrieval module."""

    return _module_parameter_snapshot_fingerprint(
        module,
        format_version=(
            HAZARD_CROSS_ATTENTION_PARAMETER_SNAPSHOT_FORMAT_VERSION
        ),
    )


def hazard_memory_fusion_module_parameter_snapshot_fingerprint(
    module: nn.Module,
) -> str:
    """Return the deterministic parameter identity of a fusion module."""

    return _module_parameter_snapshot_fingerprint(
        module,
        format_version=HAZARD_MEMORY_FUSION_PARAMETER_SNAPSHOT_FORMAT_VERSION,
    )


def _build_parameter_snapshot_provenance(
    module: nn.Module,
    *,
    fingerprint: str,
    checkpoint_id: str | None,
    checkpoint_fingerprint: str | None,
    training_step: int | None,
) -> MemoryParameterSnapshotProvenance:
    _require_optional_nonempty_string("checkpoint_id", checkpoint_id)
    _require_optional_nonempty_string(
        "checkpoint_fingerprint",
        checkpoint_fingerprint,
    )
    _require_optional_nonnegative_int("training_step", training_step)

    parameter_count, trainable_count = count_module_parameters(module)

    return MemoryParameterSnapshotProvenance(
        parameter_snapshot_fingerprint=fingerprint,
        checkpoint_id=checkpoint_id,
        checkpoint_fingerprint=checkpoint_fingerprint,
        training_step=training_step,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_count,
    )


def build_hazard_cross_attention_parameter_snapshot_provenance(
    module: nn.Module,
    *,
    checkpoint_id: str | None = None,
    checkpoint_fingerprint: str | None = None,
    training_step: int | None = None,
) -> MemoryParameterSnapshotProvenance:
    """Explicitly construct a Phase 10 retrieval parameter snapshot."""

    return _build_parameter_snapshot_provenance(
        module,
        fingerprint=(
            hazard_cross_attention_module_parameter_snapshot_fingerprint(
                module
            )
        ),
        checkpoint_id=checkpoint_id,
        checkpoint_fingerprint=checkpoint_fingerprint,
        training_step=training_step,
    )


def build_hazard_memory_fusion_parameter_snapshot_provenance(
    module: nn.Module,
    *,
    checkpoint_id: str | None = None,
    checkpoint_fingerprint: str | None = None,
    training_step: int | None = None,
) -> MemoryParameterSnapshotProvenance:
    """Explicitly construct a Phase 10 fusion parameter snapshot."""

    return _build_parameter_snapshot_provenance(
        module,
        fingerprint=hazard_memory_fusion_module_parameter_snapshot_fingerprint(
            module
        ),
        checkpoint_id=checkpoint_id,
        checkpoint_fingerprint=checkpoint_fingerprint,
        training_step=training_step,
    )


def _validate_parameter_snapshot_provenance(
    module: nn.Module,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None,
    *,
    current_fingerprint: str,
    component_label: str,
) -> None:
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

    parameter_count, trainable_count = count_module_parameters(module)

    if (
        parameter_snapshot.parameter_count is not None
        and parameter_snapshot.parameter_count != parameter_count
    ):
        raise ValueError(
            "parameter_snapshot.parameter_count does not match the current "
            f"{component_label} module."
        )

    if (
        parameter_snapshot.trainable_parameter_count is not None
        and parameter_snapshot.trainable_parameter_count != trainable_count
    ):
        raise ValueError(
            "parameter_snapshot.trainable_parameter_count does not match "
            f"the current {component_label} module."
        )

    if parameter_snapshot.parameter_snapshot_fingerprint != current_fingerprint:
        raise ValueError(
            "parameter_snapshot is stale or belongs to a different "
            f"{component_label} module."
        )


def validate_hazard_cross_attention_parameter_snapshot_provenance(
    module: nn.Module,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None,
) -> None:
    """Validate an optional retrieval snapshot before path selection."""

    if parameter_snapshot is None:
        return

    _validate_parameter_snapshot_provenance(
        module,
        parameter_snapshot,
        current_fingerprint=(
            hazard_cross_attention_module_parameter_snapshot_fingerprint(
                module
            )
        ),
        component_label="hazard cross-attention",
    )


def validate_hazard_memory_fusion_parameter_snapshot_provenance(
    module: nn.Module,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None,
) -> None:
    """Validate an optional fusion snapshot before execution."""

    if parameter_snapshot is None:
        return

    _validate_parameter_snapshot_provenance(
        module,
        parameter_snapshot,
        current_fingerprint=(
            hazard_memory_fusion_module_parameter_snapshot_fingerprint(module)
        ),
        component_label="hazard-memory fusion",
    )


# =============================================================================
# Module/source runtime compatibility
# =============================================================================


def _validate_module_floating_state(
    module: nn.Module,
    *,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
    component_label: str,
) -> None:
    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")

    for name, parameter in module.named_parameters():
        if parameter.is_meta:
            raise ValueError(
                f"{component_label} parameter {name!r} is on the meta device."
            )
        if not parameter.is_floating_point():
            raise ValueError(
                f"{component_label} parameters must use floating-point "
                f"dtypes; parameter {name!r} uses {parameter.dtype}."
            )
        if parameter.device != expected_device:
            raise ValueError(
                f"{component_label} parameters and source tensors must share "
                f"one device; parameter {name!r} uses {parameter.device}, "
                f"expected {expected_device}."
            )
        if parameter.dtype != expected_dtype:
            raise ValueError(
                f"{component_label} parameters and source tensors must share "
                f"one dtype; parameter {name!r} uses {parameter.dtype}, "
                f"expected {expected_dtype}."
            )

    for name, buffer in module.named_buffers():
        if buffer.is_meta:
            raise ValueError(
                f"{component_label} buffer {name!r} is on the meta device."
            )
        if not buffer.is_floating_point():
            continue
        if buffer.device != expected_device:
            raise ValueError(
                f"{component_label} floating buffers and source tensors must "
                f"share one device; buffer {name!r} uses {buffer.device}, "
                f"expected {expected_device}."
            )
        if buffer.dtype != expected_dtype:
            raise ValueError(
                f"{component_label} floating buffers and source tensors must "
                f"share one dtype; buffer {name!r} uses {buffer.dtype}, "
                f"expected {expected_dtype}."
            )


def validate_hazard_cross_attention_module_source_compatibility(
    module: nn.Module,
    *,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    node_hazard_query: torch.Tensor,
    config: TemporalCrossAttentionConfig,
) -> None:
    """Validate one retrieval module and its exact aligned source contracts."""

    if not isinstance(source_urban_memory, UrbanMemory):
        raise TypeError("source_urban_memory must be an UrbanMemory.")
    if not isinstance(source_hazard_query, HazardQueryEncoding):
        raise TypeError(
            "source_hazard_query must be a HazardQueryEncoding."
        )

    _validate_cross_attention_config(config)

    sequence = source_urban_memory.sequence_encoding
    dimensions = resolved_hazard_cross_attention_dimensions(
        config,
        sequence_dim=sequence.hidden_dim,
    )

    if source_hazard_query.query_dim != config.query_dim:
        raise ValueError(
            "source_hazard_query.query_dim does not match config.query_dim."
        )

    # The shared helper performs exact graph/node alignment, shape, device,
    # dtype, and value validation before returning a fingerprint.
    hazard_query_alignment_fingerprint(
        source_urban_memory=source_urban_memory,
        source_hazard_query=source_hazard_query,
        node_hazard_query=node_hazard_query,
    )

    if str(sequence.dtype) not in HAZARD_CROSS_ATTENTION_SUPPORTED_FLOATING_DTYPES:
        raise ValueError(
            "Phase 10 cross-attention supports only "
            f"{HAZARD_CROSS_ATTENTION_SUPPORTED_FLOATING_DTYPES}; observed "
            f"{sequence.dtype}."
        )

    parameter_count, _ = count_module_parameters(module)
    expected_count = expected_hazard_cross_attention_parameter_count(
        config,
        sequence_dim=sequence.hidden_dim,
    )
    if parameter_count != expected_count:
        raise ValueError(
            "Hazard cross-attention module parameter count does not match "
            f"the frozen four-projection architecture; expected "
            f"{expected_count}, observed {parameter_count}."
        )

    if dimensions["output_dim"] != config.output_dim:
        raise RuntimeError("Resolved output dimension is inconsistent.")

    _validate_module_floating_state(
        module,
        expected_device=sequence.device,
        expected_dtype=sequence.dtype,
        component_label="Hazard cross-attention",
    )


def validate_hazard_memory_fusion_module_source_compatibility(
    module: nn.Module,
    *,
    source_cross_attention_run: HazardCrossAttentionRun,
    config: HazardMemoryFusionConfig,
) -> None:
    """Validate one fusion module against a completed retrieval run."""

    if not isinstance(source_cross_attention_run, HazardCrossAttentionRun):
        raise TypeError(
            "source_cross_attention_run must be a HazardCrossAttentionRun."
        )

    validate_hazard_memory_fusion_dimensions(
        config,
        retrieval_dim=source_cross_attention_run.output_dim,
        query_dim=source_cross_attention_run.query_dim,
    )

    parameter_count, _ = count_module_parameters(module)
    expected_count = expected_hazard_memory_fusion_parameter_count(
        config,
        retrieval_dim=source_cross_attention_run.output_dim,
        query_dim=source_cross_attention_run.query_dim,
    )
    if parameter_count != expected_count:
        raise ValueError(
            "Hazard-memory fusion module parameter count does not match the "
            f"configured initial fusion policy; expected {expected_count}, "
            f"observed {parameter_count}."
        )

    _validate_module_floating_state(
        module,
        expected_device=source_cross_attention_run.device,
        expected_dtype=source_cross_attention_run.dtype,
        component_label="Hazard-memory fusion",
    )


# =============================================================================
# Configuration versus execution metadata
# =============================================================================


def validate_hazard_cross_attention_config_against_execution_metadata(
    config: TemporalCrossAttentionConfig,
    execution_metadata: HazardCrossAttentionExecutionMetadata,
    *,
    sequence_dim: int,
) -> None:
    """Validate that one retrieval metadata object belongs to ``config``."""

    dimensions = resolved_hazard_cross_attention_dimensions(
        config,
        sequence_dim=sequence_dim,
    )
    _validate_cross_execution_metadata(execution_metadata)

    comparisons = (
        ("retrieval_kind", execution_metadata.retrieval_kind, config.retrieval_kind),
        ("score_kind", execution_metadata.score_kind, config.score_kind),
        ("head_reduction", execution_metadata.head_reduction, config.head_reduction),
        (
            "zero_history_policy",
            execution_metadata.zero_history_policy,
            config.zero_history_policy,
        ),
        ("query_dim", execution_metadata.query_dim, dimensions["query_dim"]),
        (
            "sequence_dim",
            execution_metadata.sequence_dim,
            dimensions["sequence_dim"],
        ),
        ("key_dim", execution_metadata.key_dim, dimensions["key_dim"]),
        ("value_dim", execution_metadata.value_dim, dimensions["value_dim"]),
        ("num_heads", execution_metadata.num_heads, dimensions["num_heads"]),
        ("output_dim", execution_metadata.output_dim, dimensions["output_dim"]),
    )

    for name, observed, expected in comparisons:
        if observed != expected:
            raise ValueError(
                f"execution_metadata.{name} does not match config."
            )


def validate_hazard_memory_fusion_config_against_execution_metadata(
    config: HazardMemoryFusionConfig,
    execution_metadata: HazardMemoryFusionExecutionMetadata,
    *,
    retrieval_dim: int,
    query_dim: int,
) -> None:
    """Validate that one fusion metadata object belongs to ``config``."""

    validate_hazard_memory_fusion_dimensions(
        config,
        retrieval_dim=retrieval_dim,
        query_dim=query_dim,
    )
    _validate_fusion_execution_metadata(execution_metadata)

    expected_path = (
        HazardMemoryFusionExecutionPath.RETRIEVED_ONLY
        if config.policy == HazardMemoryFusionPolicy.RETRIEVED_ONLY
        else HazardMemoryFusionExecutionPath.PROJECTED_SUM
    )

    comparisons = (
        ("fusion_policy", execution_metadata.fusion_policy, config.policy),
        ("execution_path", execution_metadata.execution_path, expected_path),
        ("query_dim", execution_metadata.query_dim, query_dim),
        ("retrieval_dim", execution_metadata.retrieval_dim, retrieval_dim),
        ("output_dim", execution_metadata.output_dim, config.output_dim),
        (
            "preserve_components_for_diagnostics",
            execution_metadata.preserve_components_for_diagnostics,
            config.preserve_components_for_diagnostics,
        ),
    )

    for name, observed, expected in comparisons:
        if observed != expected:
            raise ValueError(
                f"execution_metadata.{name} does not match config."
            )


# =============================================================================
# Retrieval execution lineage
# =============================================================================


def hazard_cross_attention_execution_lineage_metadata(
    config: TemporalCrossAttentionConfig,
    execution_metadata: HazardCrossAttentionExecutionMetadata,
    *,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    node_hazard_query: torch.Tensor,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the frozen execution payload for one Phase 10 retrieval call."""

    if not isinstance(source_urban_memory, UrbanMemory):
        raise TypeError("source_urban_memory must be an UrbanMemory.")
    if not isinstance(source_hazard_query, HazardQueryEncoding):
        raise TypeError(
            "source_hazard_query must be a HazardQueryEncoding."
        )

    sequence = source_urban_memory.sequence_encoding
    validate_hazard_cross_attention_config_against_execution_metadata(
        config,
        execution_metadata,
        sequence_dim=sequence.hidden_dim,
    )

    if execution_metadata.node_count != source_urban_memory.node_count:
        raise ValueError(
            "execution metadata node count does not match urban memory."
        )
    if execution_metadata.device != source_urban_memory.device:
        raise ValueError(
            "execution metadata and urban memory must share one device."
        )
    if not torch.equal(
        execution_metadata.history_lengths,
        sequence.valid_lengths,
    ):
        raise ValueError(
            "execution metadata history lengths must exactly match the "
            "preserved source sequence."
        )
    if (
        execution_metadata.storage_sequence_length
        != sequence.sequence_length
    ):
        raise ValueError(
            "execution metadata storage sequence length does not match the "
            "preserved source sequence."
        )
    if (
        execution_metadata.source_padding_direction
        != sequence.source_history.padding_direction
    ):
        raise ValueError(
            "execution metadata padding direction does not match source "
            "history."
        )

    alignment_fingerprint = hazard_query_alignment_fingerprint(
        source_urban_memory=source_urban_memory,
        source_hazard_query=source_hazard_query,
        node_hazard_query=node_hazard_query,
    )

    all_zero = execution_metadata.all_zero_short_circuit
    stage_flags = {
        "query_projection_executed": (
            execution_metadata.query_projection_executed
        ),
        "key_projection_executed": execution_metadata.key_projection_executed,
        "value_projection_executed": (
            execution_metadata.value_projection_executed
        ),
        "scoring_executed": execution_metadata.scoring_executed,
        "normalization_executed": execution_metadata.normalization_executed,
        "aggregation_executed": execution_metadata.aggregation_executed,
        "output_projection_executed": (
            execution_metadata.output_projection_executed
        ),
    }

    if all_zero and any(stage_flags.values()):
        raise ValueError(
            "All-zero retrieval lineage must report every attention stage as "
            "skipped."
        )
    if not all_zero and not all(stage_flags.values()):
        raise ValueError(
            "Standard Phase 10 retrieval must report every attention stage "
            "as executed."
        )

    base = {
        "execution_payload_version": (
            HAZARD_CROSS_ATTENTION_EXECUTION_PAYLOAD_VERSION
        ),
        "training": execution_metadata.training,
        "execution_path": execution_metadata.execution_path.value,
        "all_zero_history_short_circuit": all_zero,
        **stage_flags,
        "source_node_count": execution_metadata.node_count,
        "source_graph_count": source_urban_memory.graph_count,
        "storage_sequence_length": execution_metadata.storage_sequence_length,
        "query_dim": execution_metadata.query_dim,
        "sequence_dim": execution_metadata.sequence_dim,
        "key_dim": execution_metadata.key_dim,
        "value_dim": execution_metadata.value_dim,
        "key_head_dim": execution_metadata.key_head_dim,
        "value_head_dim": execution_metadata.value_head_dim,
        "num_heads": execution_metadata.num_heads,
        "output_dim": execution_metadata.output_dim,
        "nonempty_node_count": execution_metadata.nonempty_node_count,
        "zero_history_node_count": execution_metadata.zero_history_node_count,
        "source_padding_direction": (
            execution_metadata.source_padding_direction.value
        ),
        "query_alignment_scope": (
            execution_metadata.query_alignment_scope.value
        ),
        "retrieval_kind": execution_metadata.retrieval_kind.value,
        "score_kind": execution_metadata.score_kind.value,
        "head_reduction": execution_metadata.head_reduction.value,
        "zero_history_policy": (
            execution_metadata.zero_history_policy.value
        ),
        "source_encoder_kind": sequence.encoder_kind.value,
        "source_dtype": str(sequence.dtype),
        "source_device": str(sequence.device),
        "source_sequence_lineage_fingerprint": sequence.lineage_fingerprint(),
        "source_hazard_query_lineage_fingerprint": (
            source_hazard_query.lineage_fingerprint
        ),
        "source_hazard_query_architecture_fingerprint": (
            source_hazard_query.query_encoder_architecture_fingerprint
        ),
        "query_alignment_fingerprint": alignment_fingerprint,
        "execution_metadata_fingerprint": execution_metadata.fingerprint(),
        "score_family": HAZARD_CROSS_ATTENTION_SCORE_FAMILY,
        "score_scale_policy": HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY,
        "generic_pooling_present": (
            source_urban_memory.temporal_pooling is not None
        ),
        "generic_pooling_consumed": False,
        "attention_weights_public_output": True,
        "attention_weights_detached": False,
        "attention_weight_axis_order": (
            HAZARD_CROSS_ATTENTION_WEIGHT_AXIS_ORDER
        ),
        "projected_states_retained": False,
        "scores_retained": False,
        "hazard_context_consumed": True,
        "temporal_coordinates_consumed": False,
        "feature_observation_mask_consumed": False,
        "cross_node_mixing": False,
    }

    return _merge_metadata(
        base=base,
        extra=extra_lineage_metadata,
        name="extra_lineage_metadata",
    )


def build_hazard_cross_attention_computation_provenance(
    *,
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    node_hazard_query: torch.Tensor,
    config: TemporalCrossAttentionConfig,
    execution_metadata: HazardCrossAttentionExecutionMetadata,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None = None,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
    operation_name: str = HAZARD_CROSS_ATTENTION_OPERATION_NAME,
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> MemoryComputationProvenance:
    """Build complete provenance for one Phase 10 retrieval call."""

    if not isinstance(source_urban_memory, UrbanMemory):
        raise TypeError("source_urban_memory must be an UrbanMemory.")
    if not isinstance(source_hazard_query, HazardQueryEncoding):
        raise TypeError(
            "source_hazard_query must be a HazardQueryEncoding."
        )
    _validate_cross_attention_config(config)
    _validate_cross_execution_metadata(execution_metadata)

    if parameter_snapshot is not None and not isinstance(
        parameter_snapshot,
        MemoryParameterSnapshotProvenance,
    ):
        raise TypeError(
            "parameter_snapshot must be a "
            "MemoryParameterSnapshotProvenance or None."
        )

    _require_nonempty_string("operation_name", operation_name)
    _require_nonempty_string("implementation_version", implementation_version)

    sequence = source_urban_memory.sequence_encoding
    validate_hazard_cross_attention_config_against_execution_metadata(
        config,
        execution_metadata,
        sequence_dim=sequence.hidden_dim,
    )

    architecture = build_hazard_cross_attention_architecture_provenance(
        config,
        sequence_dim=sequence.hidden_dim,
        extra_architecture_metadata=extra_architecture_metadata,
        implementation_version=implementation_version,
    )

    lineage_metadata = hazard_cross_attention_execution_lineage_metadata(
        config,
        execution_metadata,
        source_urban_memory=source_urban_memory,
        source_hazard_query=source_hazard_query,
        node_hazard_query=node_hazard_query,
        extra_lineage_metadata=extra_lineage_metadata,
    )

    snapshot_fingerprint = (
        parameter_snapshot.parameter_snapshot_fingerprint
        if parameter_snapshot is not None
        else None
    )
    source_history = sequence.source_history

    # Deliberately exclude UrbanMemory.lineage_fingerprint(): retrieval reads
    # the sequence, not optional generic pooling or assembly-only state.
    lineage = MemoryExecutionLineage(
        operation_name=operation_name,
        source_lineage_fingerprints=(
            sequence.lineage_fingerprint(),
            source_hazard_query.lineage_fingerprint,
        ),
        architecture_fingerprint=architecture.architecture_fingerprint,
        parameter_snapshot_fingerprint=snapshot_fingerprint,
        configuration_fingerprint=architecture.configuration_fingerprint,
        node_axis_fingerprint=source_history.node_axis.fingerprint(),
        temporal_axis_fingerprint=(
            source_history.temporal_alignment_fingerprint()
        ),
        feature_axis_fingerprint=source_history.feature_axis.fingerprint(),
        lineage_metadata={
            **lineage_metadata,
            "hazard_cross_attention_component_kind": (
                HAZARD_CROSS_ATTENTION_COMPONENT_KIND
            ),
            "provenance_scope": HAZARD_CROSS_ATTENTION_PROVENANCE_SCOPE,
        },
    )

    return MemoryComputationProvenance(
        architecture=architecture,
        lineage=lineage,
        parameter_snapshot=parameter_snapshot,
    )


# =============================================================================
# Fusion execution lineage
# =============================================================================


def hazard_memory_fusion_execution_lineage_metadata(
    config: HazardMemoryFusionConfig,
    execution_metadata: HazardMemoryFusionExecutionMetadata,
    *,
    source_cross_attention_run: HazardCrossAttentionRun,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the frozen execution payload for one Phase 10 fusion call."""

    if not isinstance(source_cross_attention_run, HazardCrossAttentionRun):
        raise TypeError(
            "source_cross_attention_run must be a HazardCrossAttentionRun."
        )

    validate_hazard_memory_fusion_config_against_execution_metadata(
        config,
        execution_metadata,
        retrieval_dim=source_cross_attention_run.output_dim,
        query_dim=source_cross_attention_run.query_dim,
    )

    if execution_metadata.node_count != source_cross_attention_run.node_count:
        raise ValueError(
            "fusion execution metadata node count does not match retrieval."
        )
    if (
        execution_metadata.zero_history_node_count
        != source_cross_attention_run.execution_metadata.zero_history_node_count
    ):
        raise ValueError(
            "fusion execution metadata zero-history count does not match "
            "retrieval."
        )

    projected_sum = (
        execution_metadata.execution_path
        == HazardMemoryFusionExecutionPath.PROJECTED_SUM
    )

    base = {
        "execution_payload_version": (
            HAZARD_MEMORY_FUSION_EXECUTION_PAYLOAD_VERSION
        ),
        "training": execution_metadata.training,
        "execution_path": execution_metadata.execution_path.value,
        "fusion_policy": execution_metadata.fusion_policy.value,
        "fusion_executed": execution_metadata.fusion_executed,
        "query_projection_executed": (
            execution_metadata.query_projection_executed
        ),
        "residual_addition_executed": (
            execution_metadata.residual_addition_executed
        ),
        "node_count": execution_metadata.node_count,
        "zero_history_node_count": (
            execution_metadata.zero_history_node_count
        ),
        "query_dim": execution_metadata.query_dim,
        "retrieval_dim": execution_metadata.retrieval_dim,
        "output_dim": execution_metadata.output_dim,
        "preserve_components_for_diagnostics": (
            execution_metadata.preserve_components_for_diagnostics
        ),
        "source_dtype": str(source_cross_attention_run.dtype),
        "source_device": str(source_cross_attention_run.device),
        "source_urban_memory_lineage_fingerprint": (
            source_cross_attention_run.source_urban_memory.lineage_fingerprint()
        ),
        "source_hazard_query_lineage_fingerprint": (
            source_cross_attention_run.source_hazard_query.lineage_fingerprint
        ),
        "source_retrieval_lineage_fingerprint": (
            source_cross_attention_run.public_output.lineage_fingerprint()
        ),
        "source_cross_attention_run_lineage_fingerprint": (
            source_cross_attention_run.lineage_fingerprint()
        ),
        "query_alignment_fingerprint": (
            source_cross_attention_run
            .public_output
            .query_alignment_fingerprint
        ),
        "execution_metadata_fingerprint": execution_metadata.fingerprint(),
        "generic_pooling_present": (
            source_cross_attention_run
            .source_urban_memory
            .temporal_pooling
            is not None
        ),
        "generic_pooling_consumed": False,
        "current_node_state_consumed": False,
        "retrieved_context_consumed": True,
        "hazard_query_consumed": projected_sum,
        "zero_history_retrieval_remains_zero": True,
        "zero_history_fused_output_may_contain_projected_query": projected_sum,
        "cross_attention_rerun": False,
    }

    return _merge_metadata(
        base=base,
        extra=extra_lineage_metadata,
        name="extra_lineage_metadata",
    )


def build_hazard_memory_fusion_computation_provenance(
    *,
    source_cross_attention_run: HazardCrossAttentionRun,
    config: HazardMemoryFusionConfig,
    execution_metadata: HazardMemoryFusionExecutionMetadata,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None = None,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
    operation_name: str = HAZARD_MEMORY_FUSION_OPERATION_NAME,
    implementation_version: str = (
        HAZARD_CROSS_ATTENTION_PROVENANCE_IMPLEMENTATION_VERSION
    ),
) -> MemoryComputationProvenance:
    """Build complete provenance for one separate Phase 10 fusion call."""

    if not isinstance(source_cross_attention_run, HazardCrossAttentionRun):
        raise TypeError(
            "source_cross_attention_run must be a HazardCrossAttentionRun."
        )
    _validate_fusion_config(config)
    _validate_fusion_execution_metadata(execution_metadata)

    if parameter_snapshot is not None and not isinstance(
        parameter_snapshot,
        MemoryParameterSnapshotProvenance,
    ):
        raise TypeError(
            "parameter_snapshot must be a "
            "MemoryParameterSnapshotProvenance or None."
        )

    _require_nonempty_string("operation_name", operation_name)
    _require_nonempty_string("implementation_version", implementation_version)

    retrieval_dim = source_cross_attention_run.output_dim
    query_dim = source_cross_attention_run.query_dim

    validate_hazard_memory_fusion_config_against_execution_metadata(
        config,
        execution_metadata,
        retrieval_dim=retrieval_dim,
        query_dim=query_dim,
    )

    architecture = build_hazard_memory_fusion_architecture_provenance(
        config,
        retrieval_dim=retrieval_dim,
        query_dim=query_dim,
        extra_architecture_metadata=extra_architecture_metadata,
        implementation_version=implementation_version,
    )

    lineage_metadata = hazard_memory_fusion_execution_lineage_metadata(
        config,
        execution_metadata,
        source_cross_attention_run=source_cross_attention_run,
        extra_lineage_metadata=extra_lineage_metadata,
    )

    snapshot_fingerprint = (
        parameter_snapshot.parameter_snapshot_fingerprint
        if parameter_snapshot is not None
        else None
    )
    urban_memory = source_cross_attention_run.source_urban_memory
    source_history = urban_memory.sequence_encoding.source_history

    lineage = MemoryExecutionLineage(
        operation_name=operation_name,
        source_lineage_fingerprints=(
            urban_memory.lineage_fingerprint(),
            source_cross_attention_run.source_hazard_query.lineage_fingerprint,
            source_cross_attention_run.public_output.lineage_fingerprint(),
        ),
        architecture_fingerprint=architecture.architecture_fingerprint,
        parameter_snapshot_fingerprint=snapshot_fingerprint,
        configuration_fingerprint=architecture.configuration_fingerprint,
        node_axis_fingerprint=source_history.node_axis.fingerprint(),
        temporal_axis_fingerprint=(
            source_history.temporal_alignment_fingerprint()
        ),
        feature_axis_fingerprint=source_history.feature_axis.fingerprint(),
        lineage_metadata={
            **lineage_metadata,
            "hazard_memory_fusion_component_kind": (
                HAZARD_MEMORY_FUSION_COMPONENT_KIND
            ),
            "provenance_scope": HAZARD_MEMORY_FUSION_PROVENANCE_SCOPE,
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
