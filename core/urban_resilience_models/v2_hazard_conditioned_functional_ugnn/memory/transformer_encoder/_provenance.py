"""
Private provenance utilities for Phase 7 temporal Transformer encoders.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    _provenance.py

This module centralizes deterministic architecture identity, explicit parameter
snapshots, module/source compatibility checks, execution lineage, and complete
computation provenance for temporal Transformer sequence encoders.

It deliberately does not implement:

- sequence-layout canonicalization or restoration;
- positional encoding values;
- attention masking;
- Q/K/V projections or attention execution;
- feed-forward or Transformer blocks;
- attention diagnostics.

Architecture versus execution
-----------------------------
Architecture identity describes the mathematical Transformer family selected by
``TransformerSequenceEncoderConfig``: dimensions, head structure, depth,
activation, positional policy, causal visibility, normalization order, bias,
and configured dropout probabilities.

Execution lineage describes one run of that architecture: source padding,
canonicalization, SDPA versus manual-probability execution, trace retention,
training/evaluation state, active dropout categories, source dtype/device, and
all-zero-history short-circuit behavior.

Trace policy is never part of architecture identity. Running the same module
with ``trace_policy='none'`` or ``trace_policy='full'`` must preserve the same
architecture fingerprint.

Parameter snapshots
-------------------
Parameter snapshots are optional and explicit. Ordinary ``forward`` and traced
execution must not hash parameters automatically. When a snapshot is supplied,
callers should validate it before any all-zero-history early return so stale or
incompatible model state cannot be silently accepted.

Interpretation
-------------------------
Fingerprints provide deterministic software identity for reproducibility and
lineage auditing. They do not establish causality, attention faithfulness,
feature importance, data quality, or semantic equivalence between independently
trained modules.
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
    MemoryActivation,
    TransformerPositionalEncodingKind,
    TransformerSequenceEncoderConfig,
)
from ..schemas.history_inputs import HistoricalSequenceInputs
from ..schemas.provenance import (
    MemoryArchitectureProvenance,
    MemoryComputationProvenance,
    MemoryExecutionLineage,
    MemoryParameterSnapshotProvenance,
)
from .schemas import (
    TransformerAttentionDirection,
    TransformerAttentionExecutionPath,
    TransformerCanonicalPaddingPolicy,
    TransformerExecutionMetadata,
    TransformerTracePolicy,
)


# =============================================================================
# Private utility identity and frozen Phase 7 policies
# =============================================================================


TRANSFORMER_PROVENANCE_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_PROVENANCE_SCOPE: Final[str] = (
    "transformer_architecture_execution_and_trace_provenance_construction"
)

TRANSFORMER_ARCHITECTURE_PAYLOAD_VERSION: Final[str] = "0.1"

TRANSFORMER_EXECUTION_PAYLOAD_VERSION: Final[str] = "0.1"

TRANSFORMER_TRACE_PAYLOAD_VERSION: Final[str] = "0.1"

TRANSFORMER_PARAMETER_SNAPSHOT_FORMAT_VERSION: Final[str] = (
    "transformer_named_parameters_v1"
)

TRANSFORMER_COMPONENT_NAME: Final[str] = "transformer_sequence_encoder"

TRANSFORMER_COMPONENT_KIND: Final[str] = "transformer"

TRANSFORMER_OPERATION_NAME: Final[str] = "encode_history_with_transformer"

TRANSFORMER_CANONICALIZATION_VERSION: Final[str] = (
    "valid_timesteps_chronological_to_right_padded_v1"
)

TRANSFORMER_INPUT_PROJECTION_POLICY: Final[str] = "always_learned_linear"

TRANSFORMER_INPUT_PROJECTION_BIAS_POLICY: Final[str] = (
    "use_bias_controls_input_qkv_output_and_ffn_linear_bias"
)

TRANSFORMER_QKV_PROJECTION_POLICY: Final[str] = (
    "separate_query_key_value_linear_projections"
)

TRANSFORMER_ATTENTION_SCALE_POLICY: Final[str] = (
    "inverse_square_root_head_dimension"
)

TRANSFORMER_EXPLICIT_MASK_AUTHORITY: Final[bool] = True

TRANSFORMER_SDPA_IS_CAUSAL: Final[bool] = False

TRANSFORMER_RELATIVE_DISPLACEMENT_SIGN: Final[str] = "query_index_minus_key_index"

TRANSFORMER_RELATIVE_CLIPPING_POLICY: Final[str] = "symmetric_clamp"

TRANSFORMER_RELATIVE_PARAMETERIZATION: Final[str] = "per_head_logit_bias"

TRANSFORMER_SINUSOIDAL_POSITION_POLICY: Final[str] = (
    "logical_absolute_sequence_index_sinusoidal_v1"
)

TRANSFORMER_LEARNED_ABSOLUTE_POSITION_POLICY: Final[str] = (
    "logical_absolute_sequence_index_embedding_v1"
)

TRANSFORMER_LEARNED_RELATIVE_POSITION_POLICY: Final[str] = (
    "logical_relative_sequence_displacement_bias_v1"
)

TRANSFORMER_TEMPORAL_COORDINATE_POSITION_POLICY: Final[str] = (
    "explicit_temporal_coordinate_mlp_future_capability"
)

TRANSFORMER_FINAL_NORMALIZATION_POLICY: Final[str] = "final_layer_norm_enabled"

TRANSFORMER_LAYER_NORM_AFFINE_POLICY: Final[str] = (
    "elementwise_affine_and_bias_enabled"
)

TRANSFORMER_STOCHASTIC_DEPTH_POLICY: Final[str] = "disabled"

TRANSFORMER_DROPOUT_MAPPING_POLICY: Final[str] = (
    "config_dropout_applies_to_ffn_activation_and_both_residual_branches"
)

TRANSFORMER_PADDING_ZEROING_POLICY: Final[str] = (
    "exact_zero_after_projection_position_each_residual_final_norm_and_restore"
)

TRANSFORMER_TEMPORAL_INTERACTION: Final[bool] = True

TRANSFORMER_CROSS_NODE_ATTENTION: Final[bool] = False

TRANSFORMER_FEATURE_OBSERVATION_MASK_CONSUMED: Final[bool] = False

TRANSFORMER_HAZARD_CONDITIONED: Final[bool] = False

TRANSFORMER_SUPPORTED_FLOATING_DTYPES: Final[tuple[str, ...]] = (
    "torch.float32",
    "torch.float64",
)


# =============================================================================
# Canonical component identity
# =============================================================================


def canonical_transformer_component_name() -> str:
    """Return the architecture-level component name."""

    return TRANSFORMER_COMPONENT_NAME


def canonical_transformer_component_kind() -> str:
    """Return the canonical architecture kind."""

    return TRANSFORMER_COMPONENT_KIND


def canonical_transformer_operation_name() -> str:
    """Return the canonical sequence-encoding operation name."""

    return TRANSFORMER_OPERATION_NAME


# =============================================================================
# Generic validation
# =============================================================================


def _require_nonempty_string(
    name: str,
    value: str,
) -> None:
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


def _require_boolean(
    name: str,
    value: bool,
) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a Boolean.")


def _require_nonnegative_int(
    name: str,
    value: int,
) -> None:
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


def _validate_transformer_config(
    config: TransformerSequenceEncoderConfig,
) -> None:
    if not isinstance(config, TransformerSequenceEncoderConfig):
        raise TypeError(
            "config must be a TransformerSequenceEncoderConfig."
        )


def _validate_execution_metadata(
    metadata: TransformerExecutionMetadata,
) -> None:
    if not isinstance(metadata, TransformerExecutionMetadata):
        raise TypeError(
            "execution_metadata must be a TransformerExecutionMetadata."
        )


def _normalize_enum_value(
    value: str | Enum,
    *,
    name: str,
) -> str:
    if isinstance(value, Enum):
        value = value.value

    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or string-valued Enum.")

    _require_nonempty_string(name, value)
    return value


# =============================================================================
# Canonical JSON and deterministic fingerprints
# =============================================================================


def _to_plain_json_value(value: Any) -> Any:
    """
    Convert supported metadata to deterministic JSON-compatible values.

    Tensor values are deliberately unsupported. Runtime tensor identities live
    in Transformer runtime schemas, while current trainable values belong in an
    explicit parameter snapshot.
    """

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
        raise TypeError("Canonical provenance payload must be a mapping.")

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
    """Merge caller metadata without allowing frozen keys to be overridden."""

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
# Configuration semantics
# =============================================================================


def transformer_attention_direction(
    config: TransformerSequenceEncoderConfig,
) -> TransformerAttentionDirection:
    """Translate the retained Boolean config field to explicit semantics."""

    _validate_transformer_config(config)

    if config.causal_attention:
        return TransformerAttentionDirection.CAUSAL

    return TransformerAttentionDirection.BIDIRECTIONAL


def transformer_normalization_order(
    config: TransformerSequenceEncoderConfig,
) -> str:
    """Return ``pre_norm`` or ``post_norm`` from ``norm_first``."""

    _validate_transformer_config(config)
    return "pre_norm" if config.norm_first else "post_norm"


def transformer_position_policy_metadata(
    config: TransformerSequenceEncoderConfig,
) -> dict[str, Any]:
    """Return policy-specific positional architecture metadata."""

    _validate_transformer_config(config)
    policy = config.positional_encoding

    base: dict[str, Any] = {
        "positional_encoding": policy.value,
        "position_uses_logical_sequence_index": False,
        "position_uses_temporal_coordinates": False,
        "position_added_to_inputs": False,
        "position_added_to_attention_logits": False,
        "max_sequence_length": None,
        "max_relative_distance": None,
        "relative_displacement_sign": None,
        "relative_clipping_policy": None,
        "relative_parameterization": None,
        "position_policy_version": None,
    }

    if policy == TransformerPositionalEncodingKind.NONE:
        base["position_policy_version"] = "none_v1"
        return base

    if policy == TransformerPositionalEncodingKind.SINUSOIDAL:
        base.update(
            {
                "position_uses_logical_sequence_index": True,
                "position_added_to_inputs": True,
                "position_policy_version": (
                    TRANSFORMER_SINUSOIDAL_POSITION_POLICY
                ),
            }
        )
        return base

    if policy == TransformerPositionalEncodingKind.LEARNED:
        base.update(
            {
                "position_uses_logical_sequence_index": True,
                "position_added_to_inputs": True,
                "max_sequence_length": config.max_sequence_length,
                "position_policy_version": (
                    TRANSFORMER_LEARNED_ABSOLUTE_POSITION_POLICY
                ),
            }
        )
        return base

    if policy == TransformerPositionalEncodingKind.LEARNED_RELATIVE:
        max_relative_distance = (
            config.max_sequence_length - 1
            if config.max_sequence_length is not None
            else None
        )
        base.update(
            {
                "position_uses_logical_sequence_index": True,
                "position_added_to_attention_logits": True,
                "max_sequence_length": config.max_sequence_length,
                "max_relative_distance": max_relative_distance,
                "relative_displacement_sign": (
                    TRANSFORMER_RELATIVE_DISPLACEMENT_SIGN
                ),
                "relative_clipping_policy": (
                    TRANSFORMER_RELATIVE_CLIPPING_POLICY
                ),
                "relative_parameterization": (
                    TRANSFORMER_RELATIVE_PARAMETERIZATION
                ),
                "position_policy_version": (
                    TRANSFORMER_LEARNED_RELATIVE_POSITION_POLICY
                ),
            }
        )
        return base

    if policy == TransformerPositionalEncodingKind.RELATIVE_TIME_MLP:
        base.update(
            {
                "position_uses_temporal_coordinates": True,
                "position_added_to_attention_logits": True,
                "position_policy_version": (
                    TRANSFORMER_TEMPORAL_COORDINATE_POSITION_POLICY
                ),
            }
        )
        return base

    raise ValueError(
        "Unsupported Transformer positional encoding "
        f"{policy.value!r}."
    )


# =============================================================================
# Explicit architecture allowlist
# =============================================================================


def transformer_architecture_metadata(
    config: TransformerSequenceEncoderConfig,
) -> dict[str, Any]:
    """
    Return the frozen Phase 7 architecture allowlist.

    Do not replace this function with ``asdict(config)`` or
    ``config.config_hash()``. This allowlist records the mathematical semantics
    attached to the retained configuration names and excludes all per-run trace
    and execution choices.
    """

    _validate_transformer_config(config)

    head_dim = config.model_dim // config.num_heads
    position = transformer_position_policy_metadata(config)

    return {
        "architecture_payload_version": (
            TRANSFORMER_ARCHITECTURE_PAYLOAD_VERSION
        ),
        "schema_encoder_kind": config.schema_encoder_kind.value,
        "component_kind": TRANSFORMER_COMPONENT_KIND,
        "input_dim": config.input_dim,
        "model_dim": config.model_dim,
        "output_dim": config.output_dim,
        "num_layers": config.num_layers,
        "num_heads": config.num_heads,
        "head_dim": head_dim,
        "feed_forward_dim": config.feed_forward_dim,
        "activation": config.activation.value,
        "attention_direction": (
            transformer_attention_direction(config).value
        ),
        "causal_attention": config.causal_attention,
        "normalization_order": transformer_normalization_order(config),
        "norm_first": config.norm_first,
        "final_encoder_normalization": True,
        "final_normalization_policy": (
            TRANSFORMER_FINAL_NORMALIZATION_POLICY
        ),
        "layer_norm_elementwise_affine": True,
        "layer_norm_bias": True,
        "layer_norm_affine_policy": (
            TRANSFORMER_LAYER_NORM_AFFINE_POLICY
        ),
        "input_projection_policy": TRANSFORMER_INPUT_PROJECTION_POLICY,
        "input_projection_always_learned": True,
        "qkv_projection_policy": TRANSFORMER_QKV_PROJECTION_POLICY,
        "attention_scale_policy": TRANSFORMER_ATTENTION_SCALE_POLICY,
        "use_bias": config.use_bias,
        "linear_bias_policy": TRANSFORMER_INPUT_PROJECTION_BIAS_POLICY,
        "attention_dropout": config.attention_dropout,
        "feed_forward_dropout": config.dropout,
        "residual_dropout": config.dropout,
        "dropout_mapping_policy": TRANSFORMER_DROPOUT_MAPPING_POLICY,
        "stochastic_depth": False,
        "stochastic_depth_policy": TRANSFORMER_STOCHASTIC_DEPTH_POLICY,
        "explicit_attention_mask_authority": (
            TRANSFORMER_EXPLICIT_MASK_AUTHORITY
        ),
        "sdpa_is_causal": TRANSFORMER_SDPA_IS_CAUSAL,
        "padding_zeroing_policy": TRANSFORMER_PADDING_ZEROING_POLICY,
        "temporal_interaction": TRANSFORMER_TEMPORAL_INTERACTION,
        "cross_node_attention": TRANSFORMER_CROSS_NODE_ATTENTION,
        "feature_observation_mask_consumed": (
            TRANSFORMER_FEATURE_OBSERVATION_MASK_CONSUMED
        ),
        "temporal_coordinates_consumed": (
            position["position_uses_temporal_coordinates"]
        ),
        "hazard_conditioned": TRANSFORMER_HAZARD_CONDITIONED,
        "supported_floating_dtypes": list(
            TRANSFORMER_SUPPORTED_FLOATING_DTYPES
        ),
        **position,
    }


def transformer_architecture_configuration_fingerprint(
    config: TransformerSequenceEncoderConfig,
) -> str:
    """Fingerprint only mathematical Transformer architecture configuration."""

    return _fingerprint(
        {
            "scope": "transformer_architecture_configuration",
            "architecture": transformer_architecture_metadata(config),
        }
    )


def transformer_architecture_fingerprint(
    config: TransformerSequenceEncoderConfig,
    *,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    implementation_version: str = TRANSFORMER_PROVENANCE_IMPLEMENTATION_VERSION,
) -> str:
    """Return a dispatch- and trace-independent architecture fingerprint."""

    _validate_transformer_config(config)
    _require_nonempty_string("implementation_version", implementation_version)

    metadata = _merge_metadata(
        base=transformer_architecture_metadata(config),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    return _fingerprint(
        {
            "provenance_scope": TRANSFORMER_PROVENANCE_SCOPE,
            "implementation_version": implementation_version,
            "component_kind": TRANSFORMER_COMPONENT_KIND,
            "architecture_configuration_fingerprint": (
                transformer_architecture_configuration_fingerprint(config)
            ),
            "architecture_metadata": metadata,
        }
    )


def build_transformer_architecture_provenance(
    config: TransformerSequenceEncoderConfig,
    *,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    implementation_version: str = TRANSFORMER_PROVENANCE_IMPLEMENTATION_VERSION,
) -> MemoryArchitectureProvenance:
    """Build architecture provenance from the explicit Phase 7 allowlist."""

    _validate_transformer_config(config)
    _require_nonempty_string("implementation_version", implementation_version)

    metadata = _merge_metadata(
        base=transformer_architecture_metadata(config),
        extra=extra_architecture_metadata,
        name="extra_architecture_metadata",
    )

    configuration_fingerprint = (
        transformer_architecture_configuration_fingerprint(config)
    )

    return MemoryArchitectureProvenance(
        component_name=TRANSFORMER_COMPONENT_NAME,
        component_kind=TRANSFORMER_COMPONENT_KIND,
        architecture_fingerprint=transformer_architecture_fingerprint(
            config,
            extra_architecture_metadata=extra_architecture_metadata,
            implementation_version=implementation_version,
        ),
        configuration_fingerprint=configuration_fingerprint,
        implementation_version=implementation_version,
        architecture_metadata={
            **metadata,
            "provenance_scope": TRANSFORMER_PROVENANCE_SCOPE,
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


def module_parameter_snapshot_fingerprint(module: nn.Module) -> str:
    """
    Hash every named parameter in deterministic name order.

    Buffers are intentionally excluded: this snapshot describes trainable model
    state. Versioned architecture metadata describes deterministic formulas and
    non-trainable policy.
    """

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")

    digest = sha256()
    digest.update(TRANSFORMER_PARAMETER_SNAPSHOT_FORMAT_VERSION.encode("utf-8"))

    observed_names: list[str] = []

    for name, parameter in sorted(
        module.named_parameters(),
        key=lambda item: item[0],
    ):
        _require_nonempty_string("parameter name", name)
        observed_names.append(name)

        if parameter.is_meta:
            raise ValueError("Cannot fingerprint parameters on the meta device.")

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


def build_parameter_snapshot_provenance(
    module: nn.Module,
    *,
    checkpoint_id: str | None = None,
    checkpoint_fingerprint: str | None = None,
    training_step: int | None = None,
) -> MemoryParameterSnapshotProvenance:
    """
    Explicitly construct one Transformer parameter-snapshot provenance object.

    This function must never be called automatically by ordinary encoding.
    """

    _require_optional_nonempty_string("checkpoint_id", checkpoint_id)
    _require_optional_nonempty_string(
        "checkpoint_fingerprint",
        checkpoint_fingerprint,
    )
    _require_optional_nonnegative_int("training_step", training_step)

    parameter_count, trainable_count = count_module_parameters(module)

    return MemoryParameterSnapshotProvenance(
        parameter_snapshot_fingerprint=(
            module_parameter_snapshot_fingerprint(module)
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
    Validate an optional snapshot against the module's current parameters.

    This validation must occur before an all-zero-history short circuit.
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

    parameter_count, trainable_count = count_module_parameters(module)

    if (
        parameter_snapshot.parameter_count is not None
        and parameter_snapshot.parameter_count != parameter_count
    ):
        raise ValueError(
            "parameter_snapshot.parameter_count does not match the "
            "current Transformer module."
        )

    if (
        parameter_snapshot.trainable_parameter_count is not None
        and parameter_snapshot.trainable_parameter_count != trainable_count
    ):
        raise ValueError(
            "parameter_snapshot.trainable_parameter_count does not match "
            "the current Transformer module."
        )

    current_fingerprint = module_parameter_snapshot_fingerprint(module)

    if (
        parameter_snapshot.parameter_snapshot_fingerprint
        != current_fingerprint
    ):
        raise ValueError(
            "parameter_snapshot is stale or belongs to a different "
            "Transformer module."
        )


# =============================================================================
# Module/source runtime compatibility
# =============================================================================


def _module_reference_floating_tensor(
    module: nn.Module,
) -> tuple[str, torch.Tensor] | None:
    for name, parameter in module.named_parameters():
        if parameter.is_floating_point():
            return name, parameter

    for name, buffer in module.named_buffers():
        if buffer.is_floating_point():
            return name, buffer

    return None


def validate_transformer_module_source_compatibility(
    module: nn.Module,
    source_history: HistoricalSequenceInputs,
    *,
    expected_input_dim: int,
    require_floating_parameter: bool = True,
) -> None:
    """
    Validate source shape, dtype, and device against a Transformer module.

    Call this before all-zero-history shortcuts. The function does not execute
    any trainable operation and does not mutate the module or source.
    """

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module.")

    if not isinstance(source_history, HistoricalSequenceInputs):
        raise TypeError(
            "source_history must be a HistoricalSequenceInputs."
        )

    _require_nonnegative_int("expected_input_dim", expected_input_dim)

    if expected_input_dim <= 0:
        raise ValueError("expected_input_dim must be strictly positive.")

    if source_history.feature_dim != expected_input_dim:
        raise ValueError(
            "source history feature dimension does not match the "
            f"Transformer input dimension: expected {expected_input_dim}, "
            f"observed {source_history.feature_dim}."
        )

    if str(source_history.dtype) not in TRANSFORMER_SUPPORTED_FLOATING_DTYPES:
        raise ValueError(
            "Phase 7 Transformer execution supports only "
            f"{TRANSFORMER_SUPPORTED_FLOATING_DTYPES}; observed "
            f"{source_history.dtype}."
        )

    reference = _module_reference_floating_tensor(module)

    if reference is None:
        if require_floating_parameter:
            raise ValueError(
                "Transformer module must expose at least one floating "
                "parameter or buffer for dtype/device validation."
            )
        return

    reference_name, reference_tensor = reference

    if reference_tensor.is_meta:
        raise ValueError(
            "Cannot execute a Transformer module whose reference floating "
            f"tensor {reference_name!r} is on the meta device."
        )

    if reference_tensor.device != source_history.device:
        raise ValueError(
            "Transformer module/source device mismatch: module tensor "
            f"{reference_name!r} is on {reference_tensor.device}, while "
            f"source history is on {source_history.device}."
        )

    if reference_tensor.dtype != source_history.dtype:
        raise ValueError(
            "Transformer module/source dtype mismatch: module tensor "
            f"{reference_name!r} uses {reference_tensor.dtype}, while "
            f"source history uses {source_history.dtype}."
        )

    for name, parameter in module.named_parameters():
        if not parameter.is_floating_point():
            continue

        if parameter.is_meta:
            raise ValueError(
                f"Transformer parameter {name!r} is on the meta device."
            )

        if parameter.device != reference_tensor.device:
            raise ValueError(
                "Transformer floating parameters must share one device; "
                f"parameter {name!r} uses {parameter.device}, expected "
                f"{reference_tensor.device}."
            )

        if parameter.dtype != reference_tensor.dtype:
            raise ValueError(
                "Transformer floating parameters must share one dtype; "
                f"parameter {name!r} uses {parameter.dtype}, expected "
                f"{reference_tensor.dtype}."
            )


# =============================================================================
# Execution and trace lineage
# =============================================================================


def validate_config_against_execution_metadata(
    config: TransformerSequenceEncoderConfig,
    execution_metadata: TransformerExecutionMetadata,
) -> None:
    """Validate that one runtime metadata object belongs to ``config``."""

    _validate_transformer_config(config)
    _validate_execution_metadata(execution_metadata)

    expected_direction = transformer_attention_direction(config)

    if execution_metadata.attention_direction != expected_direction:
        raise ValueError(
            "execution_metadata.attention_direction does not match config."
        )

    if execution_metadata.position_policy != config.positional_encoding:
        raise ValueError(
            "execution_metadata.position_policy does not match config."
        )

    if execution_metadata.num_layers != config.num_layers:
        raise ValueError(
            "execution_metadata.num_layers does not match config."
        )

    if execution_metadata.num_heads != config.num_heads:
        raise ValueError(
            "execution_metadata.num_heads does not match config."
        )

    expected_attention_dropout = (
        execution_metadata.training and config.attention_dropout > 0.0
    )
    expected_shared_dropout = (
        execution_metadata.training and config.dropout > 0.0
    )

    if (
        execution_metadata.attention_dropout_active
        != expected_attention_dropout
    ):
        raise ValueError(
            "execution_metadata.attention_dropout_active does not match "
            "config and training state."
        )

    if (
        execution_metadata.feed_forward_dropout_active
        != expected_shared_dropout
    ):
        raise ValueError(
            "execution_metadata.feed_forward_dropout_active does not match "
            "config and training state."
        )

    if execution_metadata.residual_dropout_active != expected_shared_dropout:
        raise ValueError(
            "execution_metadata.residual_dropout_active does not match "
            "config and training state."
        )


def transformer_execution_lineage_metadata(
    config: TransformerSequenceEncoderConfig,
    execution_metadata: TransformerExecutionMetadata,
    *,
    source_history: HistoricalSequenceInputs,
    input_adapter_executed: bool,
    positional_encoding_executed: bool,
    transformer_blocks_executed: bool,
    final_normalization_executed: bool,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the frozen execution and trace lineage payload for one run."""

    _validate_transformer_config(config)
    _validate_execution_metadata(execution_metadata)

    if not isinstance(source_history, HistoricalSequenceInputs):
        raise TypeError(
            "source_history must be a HistoricalSequenceInputs."
        )

    for name, value in (
        ("input_adapter_executed", input_adapter_executed),
        ("positional_encoding_executed", positional_encoding_executed),
        ("transformer_blocks_executed", transformer_blocks_executed),
        ("final_normalization_executed", final_normalization_executed),
    ):
        _require_boolean(name, value)

    validate_config_against_execution_metadata(config, execution_metadata)

    all_zero = execution_metadata.all_zero_history_short_circuit

    if all_zero:
        if any(
            (
                input_adapter_executed,
                positional_encoding_executed,
                transformer_blocks_executed,
                final_normalization_executed,
            )
        ):
            raise ValueError(
                "All-zero-history short-circuit lineage must report every "
                "Transformer computation stage as not executed."
            )
    else:
        if not input_adapter_executed:
            raise ValueError(
                "A nonempty Transformer run must execute the input adapter."
            )
        if not positional_encoding_executed:
            raise ValueError(
                "A nonempty Transformer run must execute the positional "
                "policy façade, including the no-position identity policy."
            )
        if not transformer_blocks_executed:
            raise ValueError(
                "A nonempty Transformer run must execute Transformer blocks."
            )
        if not final_normalization_executed:
            raise ValueError(
                "A nonempty Transformer run must execute final normalization."
            )

    trace_policy = execution_metadata.trace_policy
    full_probability_tensor_retained = trace_policy == TransformerTracePolicy.FULL
    summary_retained = trace_policy in (
        TransformerTracePolicy.SUMMARY,
        TransformerTracePolicy.FULL,
    )
    all_zero_placeholder_used = all_zero and full_probability_tensor_retained

    base = {
        "execution_payload_version": TRANSFORMER_EXECUTION_PAYLOAD_VERSION,
        "trace_payload_version": TRANSFORMER_TRACE_PAYLOAD_VERSION,
        "training": execution_metadata.training,
        "original_padding_direction": (
            execution_metadata.original_padding_direction.value
        ),
        "canonical_padding_policy": (
            execution_metadata.canonical_padding_policy.value
        ),
        "canonicalization_version": (
            execution_metadata.canonicalization_version
        ),
        "source_node_count": execution_metadata.source_node_count,
        "storage_sequence_length": (
            execution_metadata.storage_sequence_length
        ),
        "max_valid_length": execution_metadata.max_valid_length,
        "nonempty_node_count": execution_metadata.nonempty_node_count,
        "zero_history_count": execution_metadata.zero_history_count,
        "attention_execution_path": (
            execution_metadata.attention_execution_path.value
        ),
        "attention_kernel_executed": (
            execution_metadata.attention_kernel_executed
        ),
        "all_zero_history_short_circuit": all_zero,
        "attention_dropout_active": (
            execution_metadata.attention_dropout_active
        ),
        "feed_forward_dropout_active": (
            execution_metadata.feed_forward_dropout_active
        ),
        "residual_dropout_active": (
            execution_metadata.residual_dropout_active
        ),
        "input_adapter_executed": input_adapter_executed,
        "positional_encoding_executed": positional_encoding_executed,
        "transformer_blocks_executed": transformer_blocks_executed,
        "final_normalization_executed": final_normalization_executed,
        "source_dtype": str(source_history.dtype),
        "source_device": str(source_history.device),
        "explicit_attention_mask_used": True,
        "sdpa_is_causal": False,
        "execution_metadata_fingerprint": execution_metadata.fingerprint(),
        "trace_policy": trace_policy.value,
        "probability_semantics": (
            "pre_dropout_normalized_attention_probabilities"
            if execution_metadata.trace_contains_computed_probabilities
            else None
        ),
        "source_aligned_trace": True,
        "trace_detached": True,
        "trace_head_averaged": False,
        "retained_layer_indices": (
            list(range(config.num_layers))
            if summary_retained
            else []
        ),
        "trace_contains_computed_probabilities": (
            execution_metadata.trace_contains_computed_probabilities
        ),
        "full_probability_tensor_retained": (
            full_probability_tensor_retained
        ),
        "attention_summary_retained": summary_retained,
        "trace_axis_order": "node_head_query_key",
        "all_zero_placeholder_used": all_zero_placeholder_used,
    }

    return _merge_metadata(
        base=base,
        extra=extra_lineage_metadata,
        name="extra_lineage_metadata",
    )


def build_transformer_computation_provenance(
    *,
    source_history: HistoricalSequenceInputs,
    config: TransformerSequenceEncoderConfig,
    execution_metadata: TransformerExecutionMetadata,
    parameter_snapshot: MemoryParameterSnapshotProvenance | None = None,
    input_adapter_executed: bool,
    positional_encoding_executed: bool,
    transformer_blocks_executed: bool,
    final_normalization_executed: bool,
    extra_architecture_metadata: Mapping[str, Any] | None = None,
    extra_lineage_metadata: Mapping[str, Any] | None = None,
    operation_name: str = TRANSFORMER_OPERATION_NAME,
    implementation_version: str = TRANSFORMER_PROVENANCE_IMPLEMENTATION_VERSION,
) -> MemoryComputationProvenance:
    """Build complete provenance for one Transformer sequence-encoding run."""

    if not isinstance(source_history, HistoricalSequenceInputs):
        raise TypeError(
            "source_history must be a HistoricalSequenceInputs."
        )

    _validate_transformer_config(config)
    _validate_execution_metadata(execution_metadata)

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

    _require_nonempty_string("operation_name", operation_name)
    _require_nonempty_string("implementation_version", implementation_version)

    if execution_metadata.source_node_count != source_history.node_count:
        raise ValueError(
            "execution metadata source-node count does not match history."
        )

    if (
        execution_metadata.storage_sequence_length
        != source_history.sequence_length
    ):
        raise ValueError(
            "execution metadata storage sequence length does not match "
            "history."
        )

    if execution_metadata.device != source_history.device:
        raise ValueError(
            "execution metadata and source history must share one device."
        )

    architecture = build_transformer_architecture_provenance(
        config,
        extra_architecture_metadata=extra_architecture_metadata,
        implementation_version=implementation_version,
    )

    lineage_metadata = transformer_execution_lineage_metadata(
        config,
        execution_metadata,
        source_history=source_history,
        input_adapter_executed=input_adapter_executed,
        positional_encoding_executed=positional_encoding_executed,
        transformer_blocks_executed=transformer_blocks_executed,
        final_normalization_executed=final_normalization_executed,
        extra_lineage_metadata=extra_lineage_metadata,
    )

    snapshot_fingerprint = (
        parameter_snapshot.parameter_snapshot_fingerprint
        if parameter_snapshot is not None
        else None
    )

    lineage = MemoryExecutionLineage(
        operation_name=operation_name,
        source_lineage_fingerprints=(
            source_history.lineage_fingerprint(),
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
            "transformer_component_kind": TRANSFORMER_COMPONENT_KIND,
            "provenance_scope": TRANSFORMER_PROVENANCE_SCOPE,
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
