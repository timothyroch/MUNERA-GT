"""
Complete Phase 9 urban-memory encoder facade.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                urban_memory_encoder/
                    urban_memory_encoder.py

Public boundary
---------------
The facade composes the three validated Phase 9 component boundaries:

    HistoricalSequenceInputs
        -> encoder dispatch
        -> TemporalSequenceEncoding [N, T, H]
        -> optional generic pooling policy
        -> optional TemporalPoolingOutput [N, P]
        -> output assembly
        -> UrbanMemory

``forward`` returns the existing shared ``UrbanMemory`` contract. The richer
``encode_with_run`` path returns ``UrbanMemoryAssemblyRun`` and retains:

- the exact ``UrbanSequenceEncoderDispatchRun``;
- the exact ``UrbanTemporalPoolingPolicyRun``;
- the exact assembled ``UrbanMemory``.

No stage is rerun to create the richer result.

Registered-module boundary
--------------------------
``UrbanMemoryEncoder`` is an ``nn.Module`` with exactly two conceptual child
slots:

- ``sequence_encoder``: always a registered encoder module;
- ``temporal_pooler``: a registered deterministic/attention pooler or ``None``.

Consequently, standard PyTorch behavior applies to the complete memory path:

- ``parameters`` and ``named_parameters``;
- ``state_dict``;
- ``to`` / ``cpu`` / ``cuda``;
- ``train`` / ``eval``;
- forward hooks;
- autograd.

The facade does not copy trainable parameters, implement a new temporal kernel,
or create parameter snapshots automatically.

Configuration boundary
----------------------
Construction consumes one frozen ``UrbanMemoryConfig``. The facade validates:

- exact sequence-encoder implementation/config agreement;
- exact optional pooler implementation/config agreement;
- source feature dimension;
- configured padding direction;
- configured missing-value semantics;
- zero-history compatibility;
- finite model-facing values;
- exact-zero padding.

An unsupported or mismatched configuration fails explicitly. No fallback
encoder or pooler is selected.

Snapshot and trace boundary
---------------------------
Sequence-encoder and pooling parameter snapshots are separate explicit inputs.
This preserves the parameter namespace and validation rules owned by each
upstream implementation.

Transformer trace requests are forwarded only to the Transformer execution
path. Phase 8 temporal-attention metadata is forwarded only to the Phase 8
pooler. The component layers reject silently ignored options.

Boundary
-------------------
This facade performs hazard-independent urban temporal memory encoding. It
does not consume a hazard query, perform hazard-conditioned retrieval, fuse
hazard context, mix graph nodes, execute graph message passing, predict a
target, or assign causal meaning to temporal attention weights.
"""

from __future__ import annotations

from typing import Any, Final, Mapping, TypeAlias

import torch
from torch import nn

from ..config import (
    UrbanMemoryConfig,
)
from ..schemas.history_inputs import (
    HistoricalSequenceInputs,
    HistoryZeroLengthPolicy,
)
from ..schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..schemas.temporal_pooling import (
    TemporalPoolingOutput,
)
from ..schemas.urban_memory import (
    UrbanMemory,
)
from ..transformer_encoder.schemas import (
    TransformerTracePolicy,
)
from .encoder_dispatch import (
    BuiltUrbanSequenceEncoderModule,
    UrbanSequenceEncoderDispatchRun,
    UrbanSequenceEncoderFamily,
    UrbanSequenceEncoderImplementationKind,
    build_urban_sequence_encoder,
    encode_urban_history_with_dispatch,
    infer_urban_sequence_encoder_family,
    infer_urban_sequence_encoder_implementation_kind,
    validate_urban_sequence_encoder_config_module,
)
from .output_assembly import (
    UrbanMemoryAssemblyRun,
    assemble_urban_memory_from_runs,
)
from .pooling_policy import (
    BuiltUrbanTemporalPoolerModule,
    UrbanTemporalPoolingFamily,
    UrbanTemporalPoolingImplementationKind,
    UrbanTemporalPoolingPolicyRun,
    apply_urban_temporal_pooling_policy,
    build_urban_temporal_pooler,
    resolve_urban_temporal_pooling_family,
    resolve_urban_temporal_pooling_implementation_kind,
    validate_urban_temporal_pooling_config_module,
)


# =============================================================================
# Facade identity and frozen policies
# =============================================================================


URBAN_MEMORY_ENCODER_IMPLEMENTATION_VERSION: Final[str] = "0.1"

URBAN_MEMORY_ENCODER_COMPONENT_NAME: Final[str] = (
    "urban_memory_encoder"
)

URBAN_MEMORY_ENCODER_COMPONENT_KIND: Final[str] = (
    "sequence_encoder_optional_generic_pooling_and_output_assembly_facade"
)

URBAN_MEMORY_ENCODER_OPERATION_NAME: Final[str] = (
    "encode_and_assemble_urban_temporal_memory"
)

URBAN_MEMORY_ENCODER_EXECUTION_PIPELINE: Final[
    tuple[str, ...]
] = (
    "source_and_module_validation",
    "sequence_encoder_dispatch",
    "optional_generic_pooling_policy",
    "urban_memory_output_assembly",
)

URBAN_MEMORY_ENCODER_PUBLIC_OUTPUT_POLICY: Final[str] = (
    "forward_returns_shared_urban_memory_encode_with_run_retains_components"
)

URBAN_MEMORY_ENCODER_SEQUENCE_POLICY: Final[str] = (
    "always_preserve_exact_temporal_sequence_encoding"
)

URBAN_MEMORY_ENCODER_POOLING_POLICY: Final[str] = (
    "optional_hazard_independent_generic_pooling"
)

URBAN_MEMORY_ENCODER_PARAMETER_SNAPSHOT_POLICY: Final[str] = (
    "separate_optional_explicit_sequence_and_pooling_snapshots_never_automatic"
)

URBAN_MEMORY_ENCODER_EXECUTION_COUNT_POLICY: Final[str] = (
    "each_configured_stage_executes_at_most_once_per_facade_call"
)

URBAN_MEMORY_ENCODER_TRAINING_STATE_POLICY: Final[str] = (
    "facade_and_registered_children_must_share_train_eval_state"
)

URBAN_MEMORY_ENCODER_FALLBACK_POLICY: Final[str] = (
    "reject_unsupported_or_mismatched_components_without_substitution"
)

URBAN_MEMORY_ENCODER_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_independent_urban_temporal_representation_not_causal_memory"
)


# =============================================================================
# Public type aliases
# =============================================================================


UrbanMemorySequenceSnapshot: TypeAlias = (
    MemoryParameterSnapshotProvenance
    | None
)

UrbanMemoryPoolingSnapshot: TypeAlias = (
    MemoryParameterSnapshotProvenance
    | None
)


# =============================================================================
# Generic validation helpers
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


def _validate_snapshot(
    name: str,
    value: MemoryParameterSnapshotProvenance | None,
) -> None:
    if (
        value is not None
        and not isinstance(
            value,
            MemoryParameterSnapshotProvenance,
        )
    ):
        raise TypeError(
            f"{name} must be a MemoryParameterSnapshotProvenance or None."
        )


def _validate_metadata_mapping(
    name: str,
    value: Mapping[str, Any] | None,
) -> None:
    if value is None:
        return

    if not isinstance(
        value,
        Mapping,
    ):
        raise TypeError(
            f"{name} must be a mapping or None."
        )

    for key in value:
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


def _merge_facade_metadata(
    *,
    canonical: Mapping[str, Any],
    extra: Mapping[str, Any] | None,
    name: str,
) -> dict[str, Any]:
    """
    Merge user metadata without permitting canonical facade-key overrides.

    Full JSON/tensor validation remains owned by ``output_assembly.py``.
    """

    _validate_metadata_mapping(
        name,
        extra,
    )

    if extra is None:
        return dict(
            canonical
        )

    overlap = sorted(
        set(
            canonical
        )
        & set(
            extra
        )
    )
    if overlap:
        raise ValueError(
            f"{name} must not override canonical urban-memory encoder "
            f"metadata keys: {tuple(overlap)}."
        )

    return {
        **canonical,
        **dict(
            extra
        ),
    }


# =============================================================================
# Source/config compatibility
# =============================================================================


def validate_urban_memory_source_history(
    config: UrbanMemoryConfig,
    source_history: HistoricalSequenceInputs,
) -> None:
    """
    Validate one source history against the complete urban-memory config.

    The shared ``HistoricalSequenceInputs`` schema already validates its own
    internal tensor/axis contract. This function validates the additional
    configuration agreement required by the Phase 9 facade.
    """

    if not isinstance(
        config,
        UrbanMemoryConfig,
    ):
        raise TypeError(
            "config must be an UrbanMemoryConfig."
        )

    if not isinstance(
        source_history,
        HistoricalSequenceInputs,
    ):
        raise TypeError(
            "source_history must be a HistoricalSequenceInputs."
        )

    expected_feature_dim = (
        config
        .sequence_encoder
        .input_dim
    )
    if source_history.feature_dim != expected_feature_dim:
        raise ValueError(
            "source_history feature dimension does not match the configured "
            f"sequence-encoder input dimension; expected "
            f"{expected_feature_dim}, observed "
            f"{source_history.feature_dim}."
        )

    input_config = config.history_inputs

    if (
        source_history.padding_direction
        != input_config.padding_direction
    ):
        raise ValueError(
            "source_history.padding_direction does not match "
            "config.history_inputs.padding_direction; expected "
            f"{input_config.padding_direction.value!r}, observed "
            f"{source_history.padding_direction.value!r}."
        )

    if (
        source_history.missing_value_policy
        != input_config.missing_value_policy
    ):
        raise ValueError(
            "source_history.missing_value_policy does not match "
            "config.history_inputs.missing_value_policy; expected "
            f"{input_config.missing_value_policy.value!r}, observed "
            f"{source_history.missing_value_policy.value!r}."
        )

    history_lengths = source_history.timestep_mask.sum(
        dim=-1,
        dtype=torch.long,
    )
    has_zero_history = bool(
        torch.any(
            history_lengths == 0
        ).item()
    )

    if (
        has_zero_history
        and input_config.zero_length_policy
        != HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
    ):
        raise ValueError(
            "source_history contains zero-history nodes but "
            "config.history_inputs.zero_length_policy does not allow them."
        )

    if input_config.require_finite_values:
        if not bool(
            torch.isfinite(
                source_history.history
            ).all().item()
        ):
            raise FloatingPointError(
                "source_history.history must contain only finite values."
            )

    if input_config.require_canonical_zero_padding:
        padded_values = (
            source_history
            .history
            .masked_select(
                (
                    ~source_history.timestep_mask
                )
                .unsqueeze(
                    -1
                )
                .expand_as(
                    source_history.history
                )
            )
        )

        if not torch.equal(
            padded_values,
            torch.zeros_like(
                padded_values
            ),
        ):
            raise ValueError(
                "source_history.history must be exactly zero at padded "
                "timesteps."
            )


# =============================================================================
# Facade/config/module compatibility
# =============================================================================


def validate_urban_memory_encoder_config_module(
    config: UrbanMemoryConfig,
    encoder: "UrbanMemoryEncoder",
) -> None:
    """Validate exact config agreement for one complete facade."""

    if not isinstance(
        config,
        UrbanMemoryConfig,
    ):
        raise TypeError(
            "config must be an UrbanMemoryConfig."
        )

    if not isinstance(
        encoder,
        UrbanMemoryEncoder,
    ):
        raise TypeError(
            "encoder must be an UrbanMemoryEncoder."
        )

    if encoder.config != config:
        raise ValueError(
            "UrbanMemoryEncoder.config does not equal the supplied config."
        )

    validate_urban_sequence_encoder_config_module(
        config.sequence_encoder,
        encoder.sequence_encoder,
    )

    validate_urban_temporal_pooling_config_module(
        config.temporal_pooling,
        encoder.temporal_pooler,
        sequence_dim=config.sequence_dim,
    )


def _validate_uniform_training_state(
    encoder: "UrbanMemoryEncoder",
) -> None:
    """Reject mixed train/eval states across the registered facade children."""

    expected = encoder.training

    if encoder.sequence_encoder.training != expected:
        raise ValueError(
            "UrbanMemoryEncoder and sequence_encoder must share one "
            "train/eval state."
        )

    if (
        encoder.temporal_pooler is not None
        and encoder.temporal_pooler.training != expected
    ):
        raise ValueError(
            "UrbanMemoryEncoder and temporal_pooler must share one "
            "train/eval state."
        )


# =============================================================================
# Complete public facade
# =============================================================================


class UrbanMemoryEncoder(
    nn.Module
):
    """
    Complete hazard-independent urban temporal-memory encoder.

    Parameters
    ----------
    config:
        Frozen ``UrbanMemoryConfig`` selecting exactly one sequence encoder,
        an optional generic temporal pooler, and one assembly policy.
    """

    config: UrbanMemoryConfig
    sequence_encoder: BuiltUrbanSequenceEncoderModule
    temporal_pooler: BuiltUrbanTemporalPoolerModule

    def __init__(
        self,
        config: UrbanMemoryConfig,
    ) -> None:
        super().__init__()

        if not isinstance(
            config,
            UrbanMemoryConfig,
        ):
            raise TypeError(
                "config must be an UrbanMemoryConfig."
            )

        self.config = config

        self.sequence_encoder = (
            build_urban_sequence_encoder(
                config.sequence_encoder
            )
        )

        self.temporal_pooler = (
            build_urban_temporal_pooler(
                config.temporal_pooling,
                sequence_dim=config.sequence_dim,
            )
        )

        validate_urban_memory_encoder_config_module(
            config,
            self,
        )

    # -------------------------------------------------------------------------
    # Stable architecture inspection
    # -------------------------------------------------------------------------

    @property
    def input_dim(
        self,
    ) -> int:
        return self.config.sequence_encoder.input_dim

    @property
    def sequence_dim(
        self,
    ) -> int:
        return self.config.sequence_dim

    @property
    def generic_memory_dim(
        self,
    ) -> int | None:
        return self.config.generic_memory_dim

    @property
    def output_dim(
        self,
    ) -> int:
        """
        Return pooled width when pooling exists, otherwise sequence width.

        The public output remains ``UrbanMemory`` rather than a single tensor;
        this property is a compact downstream width convenience.
        """

        if self.generic_memory_dim is not None:
            return self.generic_memory_dim

        return self.sequence_dim

    @property
    def has_generic_pooling(
        self,
    ) -> bool:
        return self.temporal_pooler is not None

    @property
    def encoder_implementation_kind(
        self,
    ) -> UrbanSequenceEncoderImplementationKind:
        return (
            infer_urban_sequence_encoder_implementation_kind(
                self.sequence_encoder
            )
        )

    @property
    def encoder_family(
        self,
    ) -> UrbanSequenceEncoderFamily:
        return infer_urban_sequence_encoder_family(
            self.sequence_encoder
        )

    @property
    def pooling_implementation_kind(
        self,
    ) -> UrbanTemporalPoolingImplementationKind:
        return (
            resolve_urban_temporal_pooling_implementation_kind(
                self.config.temporal_pooling
            )
        )

    @property
    def pooling_family(
        self,
    ) -> UrbanTemporalPoolingFamily:
        return resolve_urban_temporal_pooling_family(
            self.config.temporal_pooling
        )

    @property
    def encoder(
        self,
    ) -> BuiltUrbanSequenceEncoderModule:
        """Read-only compact alias for ``sequence_encoder``."""

        return self.sequence_encoder

    @property
    def pooler(
        self,
    ) -> BuiltUrbanTemporalPoolerModule:
        """Read-only compact alias for ``temporal_pooler``."""

        return self.temporal_pooler

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    def validate_source_history(
        self,
        source_history: HistoricalSequenceInputs,
    ) -> None:
        validate_urban_memory_source_history(
            self.config,
            source_history,
        )

    def validate_configuration(
        self,
    ) -> None:
        validate_urban_memory_encoder_config_module(
            self.config,
            self,
        )
        _validate_uniform_training_state(
            self
        )

    # -------------------------------------------------------------------------
    # Complete execution
    # -------------------------------------------------------------------------

    def encode_with_run(
        self,
        source_history: HistoricalSequenceInputs,
        *,
        sequence_parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
        pooling_parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
        transformer_trace_policy: (
            TransformerTracePolicy
            | str
        ) = TransformerTracePolicy.NONE,
        temporal_attention_extra_architecture_metadata: (
            Mapping[str, object]
            | None
        ) = None,
        temporal_attention_extra_lineage_metadata: (
            Mapping[str, object]
            | None
        ) = None,
        assembly_extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        assembly_extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        memory_name: str = "urban_memory",
    ) -> UrbanMemoryAssemblyRun:
        """
        Execute every configured stage once and retain completed component runs.

        Parameter snapshots are explicit and stage-specific. Transformer traces
        and Phase 8 metadata are delegated to their owning component layers.
        """

        self.validate_configuration()
        self.validate_source_history(
            source_history
        )

        _validate_snapshot(
            "sequence_parameter_snapshot",
            sequence_parameter_snapshot,
        )
        _validate_snapshot(
            "pooling_parameter_snapshot",
            pooling_parameter_snapshot,
        )
        _validate_metadata_mapping(
            "temporal_attention_extra_architecture_metadata",
            temporal_attention_extra_architecture_metadata,
        )
        _validate_metadata_mapping(
            "temporal_attention_extra_lineage_metadata",
            temporal_attention_extra_lineage_metadata,
        )
        _validate_metadata_mapping(
            "assembly_extra_architecture_metadata",
            assembly_extra_architecture_metadata,
        )
        _validate_metadata_mapping(
            "assembly_extra_lineage_metadata",
            assembly_extra_lineage_metadata,
        )
        _require_nonempty_string(
            "memory_name",
            memory_name,
        )

        encoder_run = encode_urban_history_with_dispatch(
            self.sequence_encoder,
            source_history,
            parameter_snapshot=sequence_parameter_snapshot,
            transformer_trace_policy=transformer_trace_policy,
        )

        pooling_run = apply_urban_temporal_pooling_policy(
            self.temporal_pooler,
            encoder_run.public_output,
            parameter_snapshot=pooling_parameter_snapshot,
            extra_architecture_metadata=(
                temporal_attention_extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                temporal_attention_extra_lineage_metadata
            ),
        )

        canonical_architecture_metadata = {
            "urban_memory_encoder_component_name": (
                URBAN_MEMORY_ENCODER_COMPONENT_NAME
            ),
            "urban_memory_encoder_component_kind": (
                URBAN_MEMORY_ENCODER_COMPONENT_KIND
            ),
            "urban_memory_encoder_implementation_version": (
                URBAN_MEMORY_ENCODER_IMPLEMENTATION_VERSION
            ),
            "urban_memory_encoder_execution_pipeline": (
                URBAN_MEMORY_ENCODER_EXECUTION_PIPELINE
            ),
            "urban_memory_encoder_sequence_policy": (
                URBAN_MEMORY_ENCODER_SEQUENCE_POLICY
            ),
            "urban_memory_encoder_pooling_policy": (
                URBAN_MEMORY_ENCODER_POOLING_POLICY
            ),
            "sequence_encoder_module_type": (
                type(
                    self.sequence_encoder
                ).__name__
            ),
            "temporal_pooler_module_type": (
                None
                if self.temporal_pooler is None
                else type(
                    self.temporal_pooler
                ).__name__
            ),
        }
        merged_architecture_metadata = _merge_facade_metadata(
            canonical=canonical_architecture_metadata,
            extra=assembly_extra_architecture_metadata,
            name="assembly_extra_architecture_metadata",
        )

        canonical_lineage_metadata = {
            "urban_memory_encoder_operation_name": (
                URBAN_MEMORY_ENCODER_OPERATION_NAME
            ),
            "urban_memory_encoder_single_pass": True,
            "urban_memory_encoder_training": self.training,
            "sequence_stage_executed_once": True,
            "pooling_stage_executed_once": (
                self.temporal_pooler is not None
            ),
            "assembly_stage_executed_once": True,
            "sequence_parameter_snapshot_supplied": (
                sequence_parameter_snapshot is not None
            ),
            "pooling_parameter_snapshot_supplied": (
                pooling_parameter_snapshot is not None
            ),
        }
        merged_lineage_metadata = _merge_facade_metadata(
            canonical=canonical_lineage_metadata,
            extra=assembly_extra_lineage_metadata,
            name="assembly_extra_lineage_metadata",
        )

        assembly_run = assemble_urban_memory_from_runs(
            encoder_run,
            pooling_run,
            config=self.config,
            extra_architecture_metadata=(
                merged_architecture_metadata
            ),
            extra_lineage_metadata=(
                merged_lineage_metadata
            ),
            memory_name=memory_name,
        )

        if (
            assembly_run.encoder_run
            is not encoder_run
        ):
            raise RuntimeError(
                "Urban-memory assembly failed to retain the exact "
                "encoder dispatch run."
            )

        if (
            assembly_run.pooling_run
            is not pooling_run
        ):
            raise RuntimeError(
                "Urban-memory assembly failed to retain the exact "
                "pooling-policy run."
            )

        if (
            assembly_run.sequence_encoding
            is not encoder_run.public_output
        ):
            raise RuntimeError(
                "Urban-memory assembly failed to preserve the exact "
                "sequence encoding."
            )

        if (
            assembly_run.temporal_pooling
            is not pooling_run.public_output
        ):
            raise RuntimeError(
                "Urban-memory assembly failed to preserve the exact "
                "optional pooling output."
            )

        return assembly_run

    def forward(
        self,
        source_history: HistoricalSequenceInputs,
        *,
        sequence_parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
        pooling_parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
        transformer_trace_policy: (
            TransformerTracePolicy
            | str
        ) = TransformerTracePolicy.NONE,
        temporal_attention_extra_architecture_metadata: (
            Mapping[str, object]
            | None
        ) = None,
        temporal_attention_extra_lineage_metadata: (
            Mapping[str, object]
            | None
        ) = None,
        assembly_extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        assembly_extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        memory_name: str = "urban_memory",
    ) -> UrbanMemory:
        """Execute the complete path once and return the shared public memory."""

        return self.encode_with_run(
            source_history,
            sequence_parameter_snapshot=(
                sequence_parameter_snapshot
            ),
            pooling_parameter_snapshot=(
                pooling_parameter_snapshot
            ),
            transformer_trace_policy=(
                transformer_trace_policy
            ),
            temporal_attention_extra_architecture_metadata=(
                temporal_attention_extra_architecture_metadata
            ),
            temporal_attention_extra_lineage_metadata=(
                temporal_attention_extra_lineage_metadata
            ),
            assembly_extra_architecture_metadata=(
                assembly_extra_architecture_metadata
            ),
            assembly_extra_lineage_metadata=(
                assembly_extra_lineage_metadata
            ),
            memory_name=memory_name,
        ).public_output

    # Explicit method aliases with ordinary bound-method semantics.
    def encode(
        self,
        source_history: HistoricalSequenceInputs,
        **kwargs: Any,
    ) -> UrbanMemory:
        return self(
            source_history,
            **kwargs,
        )

    def forward_with_run(
        self,
        source_history: HistoricalSequenceInputs,
        **kwargs: Any,
    ) -> UrbanMemoryAssemblyRun:
        return self.encode_with_run(
            source_history,
            **kwargs,
        )


# =============================================================================
# Construction, predicates, and thin execution helpers
# =============================================================================


URBAN_MEMORY_ENCODER_TYPES: Final[
    tuple[type[nn.Module], ...]
] = (
    UrbanMemoryEncoder,
)


def is_urban_memory_encoder(
    module: object,
) -> bool:
    """Return whether ``module`` is the complete Phase 9 facade."""

    return isinstance(
        module,
        URBAN_MEMORY_ENCODER_TYPES,
    )


def build_urban_memory_encoder(
    config: UrbanMemoryConfig,
) -> UrbanMemoryEncoder:
    """Construct a fresh complete Phase 9 urban-memory encoder."""

    return UrbanMemoryEncoder(
        config
    )


def encode_urban_memory_with_run(
    encoder: UrbanMemoryEncoder,
    source_history: HistoricalSequenceInputs,
    *,
    sequence_parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    pooling_parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    transformer_trace_policy: (
        TransformerTracePolicy
        | str
    ) = TransformerTracePolicy.NONE,
    temporal_attention_extra_architecture_metadata: (
        Mapping[str, object]
        | None
    ) = None,
    temporal_attention_extra_lineage_metadata: (
        Mapping[str, object]
        | None
    ) = None,
    assembly_extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    assembly_extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    memory_name: str = "urban_memory",
) -> UrbanMemoryAssemblyRun:
    """Execute one facade through ``nn.Module.__call__`` and retain its run."""

    if not isinstance(
        encoder,
        UrbanMemoryEncoder,
    ):
        raise TypeError(
            "encoder must be an UrbanMemoryEncoder."
        )

    # ``forward_with_run`` is an explicit rich execution method rather than
    # ``forward``; child modules still execute through their own __call__ paths.
    return encoder.forward_with_run(
        source_history,
        sequence_parameter_snapshot=sequence_parameter_snapshot,
        pooling_parameter_snapshot=pooling_parameter_snapshot,
        transformer_trace_policy=transformer_trace_policy,
        temporal_attention_extra_architecture_metadata=(
            temporal_attention_extra_architecture_metadata
        ),
        temporal_attention_extra_lineage_metadata=(
            temporal_attention_extra_lineage_metadata
        ),
        assembly_extra_architecture_metadata=(
            assembly_extra_architecture_metadata
        ),
        assembly_extra_lineage_metadata=(
            assembly_extra_lineage_metadata
        ),
        memory_name=memory_name,
    )


def encode_urban_memory(
    encoder: UrbanMemoryEncoder,
    source_history: HistoricalSequenceInputs,
    *,
    sequence_parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    pooling_parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    transformer_trace_policy: (
        TransformerTracePolicy
        | str
    ) = TransformerTracePolicy.NONE,
    temporal_attention_extra_architecture_metadata: (
        Mapping[str, object]
        | None
    ) = None,
    temporal_attention_extra_lineage_metadata: (
        Mapping[str, object]
        | None
    ) = None,
    assembly_extra_architecture_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    assembly_extra_lineage_metadata: (
        Mapping[str, Any]
        | None
    ) = None,
    memory_name: str = "urban_memory",
) -> UrbanMemory:
    """Execute one complete facade through ``nn.Module.__call__``."""

    if not isinstance(
        encoder,
        UrbanMemoryEncoder,
    ):
        raise TypeError(
            "encoder must be an UrbanMemoryEncoder."
        )

    return encoder(
        source_history,
        sequence_parameter_snapshot=sequence_parameter_snapshot,
        pooling_parameter_snapshot=pooling_parameter_snapshot,
        transformer_trace_policy=transformer_trace_policy,
        temporal_attention_extra_architecture_metadata=(
            temporal_attention_extra_architecture_metadata
        ),
        temporal_attention_extra_lineage_metadata=(
            temporal_attention_extra_lineage_metadata
        ),
        assembly_extra_architecture_metadata=(
            assembly_extra_architecture_metadata
        ),
        assembly_extra_lineage_metadata=(
            assembly_extra_lineage_metadata
        ),
        memory_name=memory_name,
    )


# Compact explicit aliases.
UrbanMemorySequenceEncoder = UrbanMemoryEncoder
build_memory_encoder = build_urban_memory_encoder
encode_memory = encode_urban_memory
encode_memory_with_run = encode_urban_memory_with_run
encode_history = encode_urban_memory
encode_history_with_run = encode_urban_memory_with_run


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "URBAN_MEMORY_ENCODER_IMPLEMENTATION_VERSION",
    "URBAN_MEMORY_ENCODER_COMPONENT_NAME",
    "URBAN_MEMORY_ENCODER_COMPONENT_KIND",
    "URBAN_MEMORY_ENCODER_OPERATION_NAME",
    "URBAN_MEMORY_ENCODER_EXECUTION_PIPELINE",
    "URBAN_MEMORY_ENCODER_PUBLIC_OUTPUT_POLICY",
    "URBAN_MEMORY_ENCODER_SEQUENCE_POLICY",
    "URBAN_MEMORY_ENCODER_POOLING_POLICY",
    "URBAN_MEMORY_ENCODER_PARAMETER_SNAPSHOT_POLICY",
    "URBAN_MEMORY_ENCODER_EXECUTION_COUNT_POLICY",
    "URBAN_MEMORY_ENCODER_TRAINING_STATE_POLICY",
    "URBAN_MEMORY_ENCODER_FALLBACK_POLICY",
    "URBAN_MEMORY_ENCODER_SCIENTIFIC_INTERPRETATION",

    # Snapshot aliases.
    "UrbanMemorySequenceSnapshot",
    "UrbanMemoryPoolingSnapshot",

    # Validation.
    "validate_urban_memory_source_history",
    "validate_urban_memory_encoder_config_module",

    # Complete facade.
    "UrbanMemoryEncoder",
    "UrbanMemorySequenceEncoder",
    "URBAN_MEMORY_ENCODER_TYPES",
    "is_urban_memory_encoder",

    # Construction and execution.
    "build_urban_memory_encoder",
    "encode_urban_memory_with_run",
    "encode_urban_memory",

    # Compact aliases.
    "build_memory_encoder",
    "encode_memory",
    "encode_memory_with_run",
    "encode_history",
    "encode_history_with_run",
)
