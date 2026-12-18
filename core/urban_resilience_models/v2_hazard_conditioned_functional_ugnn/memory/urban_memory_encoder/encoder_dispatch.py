"""
Unified construction and execution dispatch for Phase 9 urban-memory encoders.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                urban_memory_encoder/
                    encoder_dispatch.py

Purpose
-------
This module is the single Phase 9 sequence-encoder dispatch boundary. It
recognizes the concrete implementations already supplied by earlier phases:

Baseline family
    - ``identity``;
    - ``linear_projection``;
    - ``temporal_mlp``.

Recurrent family
    - ``gru``;
    - ``lstm``.

Contextual family
    - ``transformer``.

Every successful execution is canonicalized to the shared public contract:

    HistoricalSequenceInputs
        -> selected encoder
        -> TemporalSequenceEncoding [N, T, H]

The Transformer is the only family whose native public execution returns a
richer run object. This dispatcher retains that ``TransformerEncoderRun`` in a
``UrbanSequenceEncoderDispatchRun`` while exposing its exact
``public_output`` as the canonical sequence encoding.

Boundary
--------------------------------
This module:

- performs no temporal pooling;
- performs no hazard-conditioned retrieval;
- performs no node mixing or graph message passing;
- introduces no new encoder kernel;
- creates no parameter snapshot automatically;
- does not silently replace an unsupported encoder;
- does not collapse ``linear_projection`` into the concrete identity encoder
  merely because both use the shared schema kind ``identity_sequence``.

The exact concrete implementation kind and the broader schema encoder kind are
therefore retained separately.

Construction policy
-------------------
The dispatcher delegates module construction to the validated public builders
from Phases 5, 6, and 7. Recurrent construction uses the public
``RecurrentMemoryEncoder`` facade so the selected GRU or LSTM remains a
registered child module with ordinary PyTorch behavior.

Execution policy
----------------
The dispatcher calls every selected module through its public execution helper.
Hooks, train/eval state, device/dtype movement, gradients, and state-dict
behavior remain owned by the delegated ``nn.Module``.

Transformer trace requests are accepted only for Transformer modules. A
non-``none`` Transformer trace policy supplied for a baseline or recurrent
encoder is rejected rather than silently ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, TypeAlias

from torch import nn

from ..baseline_encoders.baseline_encoders import (
    BASELINE_SEQUENCE_ENCODER_TYPES,
    BaselineSequenceEncoderModule,
    build_baseline_sequence_encoder,
    encode_baseline_history,
    is_baseline_sequence_encoder,
)
from ..config import (
    BaselineSequenceEncoderKind,
    RecurrentCellKind,
    TemporalSequenceEncoderConfig,
)
from ..recurrent_memory_encoder.recurrent_memory_encoder import (
    RECURRENT_ENCODER_LIKE_TYPES,
    RecurrentEncoderLike,
    RecurrentMemoryEncoder,
    build_recurrent_memory_encoder,
    encode_recurrent_memory,
    is_recurrent_encoder_like,
)
from ..schemas.history_inputs import (
    HistoricalSequenceInputs,
)
from ..schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoderKind,
    TemporalSequenceEncoding,
)
from ..transformer_encoder.schemas import (
    TransformerEncoderRun,
    TransformerTracePolicy,
)
from ..transformer_encoder.transformer_encoder import (
    TransformerSequenceEncoder,
    build_transformer_sequence_encoder,
    encode_history_with_transformer,
)


# =============================================================================
# Dispatcher identity and frozen policies
# =============================================================================


URBAN_SEQUENCE_ENCODER_DISPATCH_IMPLEMENTATION_VERSION: Final[str] = "0.1"

URBAN_SEQUENCE_ENCODER_DISPATCH_RUN_SCHEMA_VERSION: Final[str] = "0.1"

URBAN_SEQUENCE_ENCODER_DISPATCH_COMPONENT_NAME: Final[str] = (
    "urban_sequence_encoder_dispatch"
)

URBAN_SEQUENCE_ENCODER_DISPATCH_COMPONENT_KIND: Final[str] = (
    "cross_family_temporal_sequence_encoder_dispatcher"
)

URBAN_SEQUENCE_ENCODER_DISPATCH_OPERATION_NAME: Final[str] = (
    "construct_or_execute_selected_temporal_sequence_encoder"
)

URBAN_SEQUENCE_ENCODER_DISPATCH_OUTPUT_POLICY: Final[str] = (
    "always_expose_temporal_sequence_encoding_and_retain_transformer_run"
)

URBAN_SEQUENCE_ENCODER_DISPATCH_FALLBACK_POLICY: Final[str] = (
    "reject_unknown_or_unsupported_encoder_without_substitution"
)

URBAN_SEQUENCE_ENCODER_DISPATCH_PARAMETER_SNAPSHOT_POLICY: Final[str] = (
    "optional_explicit_snapshot_forwarded_to_exact_selected_encoder"
)

URBAN_SEQUENCE_ENCODER_DISPATCH_TRANSFORMER_TRACE_POLICY: Final[str] = (
    "transformer_only_and_never_silently_ignored"
)

URBAN_SEQUENCE_ENCODER_DISPATCH_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "encoder_family_orchestration_not_new_temporal_model_or_pooling"
)


# =============================================================================
# Exact Phase 9 dispatch vocabulary
# =============================================================================


class UrbanSequenceEncoderFamily(StrEnum):
    """Implementation family delegated to by the Phase 9 dispatcher."""

    BASELINE = "baseline"
    RECURRENT = "recurrent"
    TRANSFORMER = "transformer"


class UrbanSequenceEncoderImplementationKind(StrEnum):
    """
    Exact concrete encoder selected by the dispatch configuration.

    ``IDENTITY`` and ``LINEAR_PROJECTION`` both produce the shared schema kind
    ``identity_sequence``. They remain distinct here because one is a
    parameter-free identity map and the other is a learned per-timestep linear
    transformation.
    """

    IDENTITY = "identity"
    LINEAR_PROJECTION = "linear_projection"
    TEMPORAL_MLP = "temporal_mlp"
    GRU = "gru"
    LSTM = "lstm"
    TRANSFORMER = "transformer"


CANONICAL_URBAN_SEQUENCE_ENCODER_FAMILIES: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in UrbanSequenceEncoderFamily
)

IMPLEMENTED_URBAN_SEQUENCE_ENCODER_KINDS: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in UrbanSequenceEncoderImplementationKind
)

URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION: Final[
    dict[
        UrbanSequenceEncoderImplementationKind,
        TemporalSequenceEncoderKind,
    ]
] = {
    UrbanSequenceEncoderImplementationKind.IDENTITY: (
        TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
    ),
    UrbanSequenceEncoderImplementationKind.LINEAR_PROJECTION: (
        TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
    ),
    UrbanSequenceEncoderImplementationKind.TEMPORAL_MLP: (
        TemporalSequenceEncoderKind.TEMPORAL_MLP
    ),
    UrbanSequenceEncoderImplementationKind.GRU: (
        TemporalSequenceEncoderKind.GRU
    ),
    UrbanSequenceEncoderImplementationKind.LSTM: (
        TemporalSequenceEncoderKind.LSTM
    ),
    UrbanSequenceEncoderImplementationKind.TRANSFORMER: (
        TemporalSequenceEncoderKind.TRANSFORMER
    ),
}

URBAN_SEQUENCE_ENCODER_FAMILY_BY_IMPLEMENTATION: Final[
    dict[
        UrbanSequenceEncoderImplementationKind,
        UrbanSequenceEncoderFamily,
    ]
] = {
    UrbanSequenceEncoderImplementationKind.IDENTITY: (
        UrbanSequenceEncoderFamily.BASELINE
    ),
    UrbanSequenceEncoderImplementationKind.LINEAR_PROJECTION: (
        UrbanSequenceEncoderFamily.BASELINE
    ),
    UrbanSequenceEncoderImplementationKind.TEMPORAL_MLP: (
        UrbanSequenceEncoderFamily.BASELINE
    ),
    UrbanSequenceEncoderImplementationKind.GRU: (
        UrbanSequenceEncoderFamily.RECURRENT
    ),
    UrbanSequenceEncoderImplementationKind.LSTM: (
        UrbanSequenceEncoderFamily.RECURRENT
    ),
    UrbanSequenceEncoderImplementationKind.TRANSFORMER: (
        UrbanSequenceEncoderFamily.TRANSFORMER
    ),
}


# =============================================================================
# Supported module types
# =============================================================================


UrbanSequenceEncoderModule: TypeAlias = (
    BaselineSequenceEncoderModule
    | RecurrentEncoderLike
    | TransformerSequenceEncoder
)

BuiltUrbanSequenceEncoderModule: TypeAlias = (
    BaselineSequenceEncoderModule
    | RecurrentMemoryEncoder
    | TransformerSequenceEncoder
)

URBAN_SEQUENCE_ENCODER_TYPES: Final[
    tuple[type[nn.Module], ...]
] = (
    *BASELINE_SEQUENCE_ENCODER_TYPES,
    *RECURRENT_ENCODER_LIKE_TYPES,
    TransformerSequenceEncoder,
)

URBAN_SEQUENCE_ENCODER_BUILDER_OUTPUT_TYPES: Final[
    tuple[type[nn.Module], ...]
] = (
    *BASELINE_SEQUENCE_ENCODER_TYPES,
    RecurrentMemoryEncoder,
    TransformerSequenceEncoder,
)


# =============================================================================
# Normalization helpers
# =============================================================================


def _normalize_encoder_family(
    value: UrbanSequenceEncoderFamily | str,
) -> UrbanSequenceEncoderFamily:
    if isinstance(
        value,
        UrbanSequenceEncoderFamily,
    ):
        return value

    try:
        return UrbanSequenceEncoderFamily(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Unknown urban sequence encoder family "
            f"{value!r}; expected one of "
            f"{CANONICAL_URBAN_SEQUENCE_ENCODER_FAMILIES}."
        ) from error


def _normalize_implementation_kind(
    value: (
        UrbanSequenceEncoderImplementationKind
        | str
    ),
) -> UrbanSequenceEncoderImplementationKind:
    if isinstance(
        value,
        UrbanSequenceEncoderImplementationKind,
    ):
        return value

    try:
        return UrbanSequenceEncoderImplementationKind(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Unknown urban sequence encoder implementation "
            f"{value!r}; expected one of "
            f"{IMPLEMENTED_URBAN_SEQUENCE_ENCODER_KINDS}."
        ) from error


def _normalize_transformer_trace_policy(
    value: TransformerTracePolicy | str,
) -> TransformerTracePolicy:
    if isinstance(
        value,
        TransformerTracePolicy,
    ):
        return value

    try:
        return TransformerTracePolicy(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TransformerTracePolicy
        )
        raise ValueError(
            "Unknown Transformer trace policy "
            f"{value!r}; expected one of {allowed}."
        ) from error


def _validate_dispatch_config(
    config: TemporalSequenceEncoderConfig,
) -> None:
    if not isinstance(
        config,
        TemporalSequenceEncoderConfig,
    ):
        raise TypeError(
            "config must be a TemporalSequenceEncoderConfig."
        )

    active_branch_count = sum(
        branch is not None
        for branch in (
            config.baseline,
            config.recurrent,
            config.transformer,
        )
    )

    if active_branch_count != 1:
        raise ValueError(
            "TemporalSequenceEncoderConfig must expose exactly one active "
            "baseline, recurrent, or Transformer branch."
        )


def _validate_parameter_snapshot(
    parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ),
) -> None:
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


# =============================================================================
# Configuration resolution
# =============================================================================


def resolve_urban_sequence_encoder_implementation_kind(
    config: TemporalSequenceEncoderConfig,
) -> UrbanSequenceEncoderImplementationKind:
    """
    Resolve the exact concrete implementation selected by ``config``.

    The active branch is authoritative. In particular, the broad shared schema
    kind ``identity_sequence`` is insufficient to distinguish the parameter-
    free identity encoder from the learned linear-projection baseline.
    """

    _validate_dispatch_config(
        config
    )

    if config.baseline is not None:
        baseline_kind = config.baseline.kind

        if baseline_kind == BaselineSequenceEncoderKind.IDENTITY:
            return UrbanSequenceEncoderImplementationKind.IDENTITY

        if (
            baseline_kind
            == BaselineSequenceEncoderKind.LINEAR_PROJECTION
        ):
            return (
                UrbanSequenceEncoderImplementationKind
                .LINEAR_PROJECTION
            )

        if (
            baseline_kind
            == BaselineSequenceEncoderKind.TEMPORAL_MLP
        ):
            return UrbanSequenceEncoderImplementationKind.TEMPORAL_MLP

        raise NotImplementedError(
            "Recognized baseline sequence encoder kind "
            f"{baseline_kind.value!r} is not implemented by Phase 9. "
            f"Implemented exact kinds: "
            f"{IMPLEMENTED_URBAN_SEQUENCE_ENCODER_KINDS}."
        )

    if config.recurrent is not None:
        cell_kind = config.recurrent.cell_kind

        if cell_kind == RecurrentCellKind.GRU:
            return UrbanSequenceEncoderImplementationKind.GRU

        if cell_kind == RecurrentCellKind.LSTM:
            return UrbanSequenceEncoderImplementationKind.LSTM

        raise NotImplementedError(
            "Recognized recurrent cell kind "
            f"{cell_kind.value!r} is not implemented by Phase 9. "
            f"Implemented exact kinds: "
            f"{IMPLEMENTED_URBAN_SEQUENCE_ENCODER_KINDS}."
        )

    if config.transformer is not None:
        if (
            config.encoder_kind
            != TemporalSequenceEncoderKind.TRANSFORMER
        ):
            raise ValueError(
                "An active Transformer branch requires "
                "encoder_kind='transformer'."
            )

        return UrbanSequenceEncoderImplementationKind.TRANSFORMER

    raise RuntimeError(
        "TemporalSequenceEncoderConfig has no active implementation branch."
    )


def resolve_urban_sequence_encoder_family(
    config: TemporalSequenceEncoderConfig,
) -> UrbanSequenceEncoderFamily:
    """Resolve the delegated implementation family selected by ``config``."""

    implementation_kind = (
        resolve_urban_sequence_encoder_implementation_kind(
            config
        )
    )

    return URBAN_SEQUENCE_ENCODER_FAMILY_BY_IMPLEMENTATION[
        implementation_kind
    ]


def schema_encoder_kind_for_implementation(
    implementation_kind: (
        UrbanSequenceEncoderImplementationKind
        | str
    ),
) -> TemporalSequenceEncoderKind:
    """Return the shared schema encoder kind for one exact implementation."""

    normalized = _normalize_implementation_kind(
        implementation_kind
    )

    return URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION[
        normalized
    ]


# =============================================================================
# Module inspection and predicates
# =============================================================================


def is_urban_sequence_encoder(
    module: object,
) -> bool:
    """Return whether ``module`` is one supported Phase 9 encoder module."""

    return isinstance(
        module,
        URBAN_SEQUENCE_ENCODER_TYPES,
    )


def infer_urban_sequence_encoder_implementation_kind(
    encoder: UrbanSequenceEncoderModule,
) -> UrbanSequenceEncoderImplementationKind:
    """Infer the exact implementation kind from one supported module."""

    if is_baseline_sequence_encoder(
        encoder
    ):
        baseline_kind = encoder.config.kind

        if baseline_kind == BaselineSequenceEncoderKind.IDENTITY:
            return UrbanSequenceEncoderImplementationKind.IDENTITY

        if (
            baseline_kind
            == BaselineSequenceEncoderKind.LINEAR_PROJECTION
        ):
            return (
                UrbanSequenceEncoderImplementationKind
                .LINEAR_PROJECTION
            )

        if (
            baseline_kind
            == BaselineSequenceEncoderKind.TEMPORAL_MLP
        ):
            return UrbanSequenceEncoderImplementationKind.TEMPORAL_MLP

        raise NotImplementedError(
            "Unsupported concrete baseline module configuration "
            f"{baseline_kind.value!r}."
        )

    if is_recurrent_encoder_like(
        encoder
    ):
        cell_kind = encoder.config.cell_kind

        if cell_kind == RecurrentCellKind.GRU:
            return UrbanSequenceEncoderImplementationKind.GRU

        if cell_kind == RecurrentCellKind.LSTM:
            return UrbanSequenceEncoderImplementationKind.LSTM

        raise NotImplementedError(
            "Unsupported concrete recurrent module configuration "
            f"{cell_kind.value!r}."
        )

    if isinstance(
        encoder,
        TransformerSequenceEncoder,
    ):
        return UrbanSequenceEncoderImplementationKind.TRANSFORMER

    raise TypeError(
        "encoder must be a supported baseline, recurrent, or Transformer "
        f"sequence encoder; observed {type(encoder).__name__!r}."
    )


def infer_urban_sequence_encoder_family(
    encoder: UrbanSequenceEncoderModule,
) -> UrbanSequenceEncoderFamily:
    """Infer the delegated family from one supported encoder module."""

    implementation_kind = (
        infer_urban_sequence_encoder_implementation_kind(
            encoder
        )
    )

    return URBAN_SEQUENCE_ENCODER_FAMILY_BY_IMPLEMENTATION[
        implementation_kind
    ]


def validate_urban_sequence_encoder_config_module(
    config: TemporalSequenceEncoderConfig,
    encoder: UrbanSequenceEncoderModule,
) -> None:
    """
    Validate exact architecture agreement between a config and a built module.

    This check is intentionally stricter than matching only
    ``TemporalSequenceEncoderKind``. It detects, for example, an identity
    module paired with a linear-projection configuration.
    """

    _validate_dispatch_config(
        config
    )

    if not is_urban_sequence_encoder(
        encoder
    ):
        raise TypeError(
            "encoder must be a supported urban sequence encoder."
        )

    expected_implementation = (
        resolve_urban_sequence_encoder_implementation_kind(
            config
        )
    )
    observed_implementation = (
        infer_urban_sequence_encoder_implementation_kind(
            encoder
        )
    )

    if observed_implementation != expected_implementation:
        raise ValueError(
            "Sequence encoder module does not match the configured exact "
            "implementation; expected "
            f"{expected_implementation.value!r}, observed "
            f"{observed_implementation.value!r}."
        )

    if config.baseline is not None:
        observed_config = encoder.config
        expected_config = config.baseline
    elif config.recurrent is not None:
        observed_config = encoder.config
        expected_config = config.recurrent
    else:
        assert config.transformer is not None
        observed_config = encoder.config
        expected_config = config.transformer

    if observed_config != expected_config:
        raise ValueError(
            "Sequence encoder module configuration does not equal the active "
            "TemporalSequenceEncoderConfig branch."
        )

    observed_input_dim = getattr(
        encoder,
        "input_dim",
        None,
    )
    observed_output_dim = getattr(
        encoder,
        "output_dim",
        None,
    )

    if observed_input_dim != config.input_dim:
        raise ValueError(
            "Sequence encoder input dimension does not match configuration; "
            f"expected {config.input_dim}, observed {observed_input_dim}."
        )

    if observed_output_dim != config.output_dim:
        raise ValueError(
            "Sequence encoder output dimension does not match configuration; "
            f"expected {config.output_dim}, observed {observed_output_dim}."
        )


# =============================================================================
# Construction dispatch
# =============================================================================


def build_urban_sequence_encoder(
    config: TemporalSequenceEncoderConfig,
) -> BuiltUrbanSequenceEncoderModule:
    """
    Construct exactly one configured sequence encoder.

    A fresh module is returned on every call. No parameter object is shared
    with a previously built encoder.
    """

    family = resolve_urban_sequence_encoder_family(
        config
    )

    if family == UrbanSequenceEncoderFamily.BASELINE:
        encoder: BuiltUrbanSequenceEncoderModule = (
            build_baseline_sequence_encoder(
                config
            )
        )

    elif family == UrbanSequenceEncoderFamily.RECURRENT:
        encoder = build_recurrent_memory_encoder(
            config
        )

    elif family == UrbanSequenceEncoderFamily.TRANSFORMER:
        if config.transformer is None:
            raise RuntimeError(
                "Transformer dispatch resolved without an active "
                "Transformer configuration."
            )

        encoder = build_transformer_sequence_encoder(
            config.transformer
        )

    else:
        raise NotImplementedError(
            "Urban sequence encoder family "
            f"{family.value!r} is not implemented."
        )

    if not isinstance(
        encoder,
        URBAN_SEQUENCE_ENCODER_BUILDER_OUTPUT_TYPES,
    ):
        raise RuntimeError(
            "Sequence encoder builder returned an unsupported module "
            f"{type(encoder).__name__!r}."
        )

    validate_urban_sequence_encoder_config_module(
        config,
        encoder,
    )

    return encoder


# =============================================================================
# Canonical dispatch run
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class UrbanSequenceEncoderDispatchRun:
    """
    Canonical Phase 9 sequence-dispatch execution result.

    ``public_output`` is always the shared ``TemporalSequenceEncoding``.
    ``transformer_run`` is retained only when the selected encoder is the
    Transformer, and its ``public_output`` must be this exact same object.
    """

    public_output: TemporalSequenceEncoding
    implementation_kind: (
        UrbanSequenceEncoderImplementationKind
        | str
    )
    encoder_family: UrbanSequenceEncoderFamily | str

    transformer_run: TransformerEncoderRun | None = None

    run_name: str = "urban_sequence_encoder_dispatch_run"
    schema_version: str = (
        URBAN_SEQUENCE_ENCODER_DISPATCH_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.public_output,
            TemporalSequenceEncoding,
        ):
            raise TypeError(
                "public_output must be a TemporalSequenceEncoding."
            )

        implementation_kind = _normalize_implementation_kind(
            self.implementation_kind
        )
        encoder_family = _normalize_encoder_family(
            self.encoder_family
        )

        object.__setattr__(
            self,
            "implementation_kind",
            implementation_kind,
        )
        object.__setattr__(
            self,
            "encoder_family",
            encoder_family,
        )

        expected_family = (
            URBAN_SEQUENCE_ENCODER_FAMILY_BY_IMPLEMENTATION[
                implementation_kind
            ]
        )
        if encoder_family != expected_family:
            raise ValueError(
                "encoder_family does not match implementation_kind; "
                f"expected {expected_family.value!r}."
            )

        expected_schema_kind = (
            URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION[
                implementation_kind
            ]
        )
        if self.public_output.encoder_kind != expected_schema_kind:
            raise ValueError(
                "public_output.encoder_kind does not match the exact "
                "implementation; expected "
                f"{expected_schema_kind.value!r}."
            )

        if encoder_family == UrbanSequenceEncoderFamily.TRANSFORMER:
            if not isinstance(
                self.transformer_run,
                TransformerEncoderRun,
            ):
                raise ValueError(
                    "Transformer dispatch requires transformer_run."
                )

            if (
                self.transformer_run.public_output
                is not self.public_output
            ):
                raise ValueError(
                    "transformer_run.public_output must be the exact same "
                    "TemporalSequenceEncoding object as public_output."
                )

        elif self.transformer_run is not None:
            raise ValueError(
                "Non-Transformer dispatch must not retain transformer_run."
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
    def sequence_encoding(
        self,
    ) -> TemporalSequenceEncoding:
        return self.public_output

    @property
    def source_history(
        self,
    ) -> HistoricalSequenceInputs:
        return self.public_output.source_history

    @property
    def encoder_kind(
        self,
    ) -> TemporalSequenceEncoderKind:
        return self.public_output.encoder_kind

    @property
    def encoded_sequence(self):
        return self.public_output.encoded_sequence

    @property
    def retains_transformer_run(
        self,
    ) -> bool:
        return self.transformer_run is not None


# =============================================================================
# Execution validation
# =============================================================================


def _validate_dispatched_output(
    *,
    encoder: UrbanSequenceEncoderModule,
    source_history: HistoricalSequenceInputs,
    public_output: TemporalSequenceEncoding,
    implementation_kind: (
        UrbanSequenceEncoderImplementationKind
    ),
) -> None:
    if not isinstance(
        public_output,
        TemporalSequenceEncoding,
    ):
        raise RuntimeError(
            "Selected sequence encoder returned an invalid public contract "
            f"{type(public_output).__name__!r}; expected "
            "TemporalSequenceEncoding."
        )

    if public_output.source_history is not source_history:
        raise RuntimeError(
            "Selected sequence encoder must preserve the exact "
            "source_history object."
        )

    expected_schema_kind = (
        URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION[
            implementation_kind
        ]
    )
    if public_output.encoder_kind != expected_schema_kind:
        raise RuntimeError(
            "Selected sequence encoder returned an unexpected encoder_kind; "
            f"expected {expected_schema_kind.value!r}, observed "
            f"{public_output.encoder_kind.value!r}."
        )

    output_dim = getattr(
        encoder,
        "output_dim",
        None,
    )
    if (
        isinstance(
            output_dim,
            bool,
        )
        or not isinstance(
            output_dim,
            int,
        )
        or output_dim <= 0
    ):
        raise RuntimeError(
            "Selected sequence encoder must expose a positive integer "
            "output_dim."
        )

    expected_shape = (
        source_history.node_count,
        source_history.sequence_length,
        output_dim,
    )
    observed_shape = tuple(
        public_output.encoded_sequence.shape
    )

    if observed_shape != expected_shape:
        raise RuntimeError(
            "Selected sequence encoder returned an unexpected encoded shape; "
            f"expected {expected_shape}, observed {observed_shape}."
        )


# =============================================================================
# Execution dispatch
# =============================================================================


def encode_urban_history_with_dispatch(
    encoder: UrbanSequenceEncoderModule,
    source_history: HistoricalSequenceInputs,
    *,
    parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    transformer_trace_policy: (
        TransformerTracePolicy
        | str
    ) = TransformerTracePolicy.NONE,
) -> UrbanSequenceEncoderDispatchRun:
    """
    Execute one supported encoder and retain the canonical dispatch result.

    The Transformer native run is retained without rerunning the module.
    Baseline and recurrent modules directly return the canonical public
    sequence encoding.
    """

    if not is_urban_sequence_encoder(
        encoder
    ):
        raise TypeError(
            "encoder must be a supported baseline, recurrent, or Transformer "
            f"sequence encoder; observed {type(encoder).__name__!r}."
        )

    if not isinstance(
        source_history,
        HistoricalSequenceInputs,
    ):
        raise TypeError(
            "source_history must be a HistoricalSequenceInputs."
        )

    _validate_parameter_snapshot(
        parameter_snapshot
    )

    trace_policy = _normalize_transformer_trace_policy(
        transformer_trace_policy
    )

    implementation_kind = (
        infer_urban_sequence_encoder_implementation_kind(
            encoder
        )
    )
    encoder_family = (
        URBAN_SEQUENCE_ENCODER_FAMILY_BY_IMPLEMENTATION[
            implementation_kind
        ]
    )

    transformer_run: TransformerEncoderRun | None = None

    if encoder_family == UrbanSequenceEncoderFamily.BASELINE:
        if trace_policy != TransformerTracePolicy.NONE:
            raise ValueError(
                "transformer_trace_policy is applicable only to a "
                "Transformer sequence encoder and cannot be silently ignored."
            )

        public_output = encode_baseline_history(
            encoder,
            source_history,
            parameter_snapshot=parameter_snapshot,
        )

    elif encoder_family == UrbanSequenceEncoderFamily.RECURRENT:
        if trace_policy != TransformerTracePolicy.NONE:
            raise ValueError(
                "transformer_trace_policy is applicable only to a "
                "Transformer sequence encoder and cannot be silently ignored."
            )

        public_output = encode_recurrent_memory(
            encoder,
            source_history,
            parameter_snapshot=parameter_snapshot,
        )

    elif encoder_family == UrbanSequenceEncoderFamily.TRANSFORMER:
        if not isinstance(
            encoder,
            TransformerSequenceEncoder,
        ):
            raise RuntimeError(
                "Transformer family resolution requires a "
                "TransformerSequenceEncoder."
            )

        transformer_run = encode_history_with_transformer(
            source_history,
            encoder,
            trace_policy=trace_policy,
            parameter_snapshot=parameter_snapshot,
        )

        if not isinstance(
            transformer_run,
            TransformerEncoderRun,
        ):
            raise RuntimeError(
                "Transformer execution returned an invalid runtime contract "
                f"{type(transformer_run).__name__!r}; expected "
                "TransformerEncoderRun."
            )

        public_output = transformer_run.public_output

    else:
        raise NotImplementedError(
            "Urban sequence encoder family "
            f"{encoder_family.value!r} is not implemented."
        )

    _validate_dispatched_output(
        encoder=encoder,
        source_history=source_history,
        public_output=public_output,
        implementation_kind=implementation_kind,
    )

    return UrbanSequenceEncoderDispatchRun(
        public_output=public_output,
        implementation_kind=implementation_kind,
        encoder_family=encoder_family,
        transformer_run=transformer_run,
    )


def encode_urban_history(
    encoder: UrbanSequenceEncoderModule,
    source_history: HistoricalSequenceInputs,
    *,
    parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    transformer_trace_policy: (
        TransformerTracePolicy
        | str
    ) = TransformerTracePolicy.NONE,
) -> TemporalSequenceEncoding:
    """
    Execute one supported encoder and return only the canonical sequence.

    Use ``encode_urban_history_with_dispatch`` when Transformer execution
    metadata or traces must be retained.
    """

    run = encode_urban_history_with_dispatch(
        encoder,
        source_history,
        parameter_snapshot=parameter_snapshot,
        transformer_trace_policy=transformer_trace_policy,
    )

    return run.public_output


# Compact explicit aliases for orchestration code.
build_sequence_encoder_dispatch = build_urban_sequence_encoder
dispatch_sequence_encoder = build_urban_sequence_encoder
encode_history_with_encoder_dispatch = (
    encode_urban_history_with_dispatch
)
dispatch_and_encode_history = encode_urban_history


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and policies.
    "URBAN_SEQUENCE_ENCODER_DISPATCH_IMPLEMENTATION_VERSION",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_RUN_SCHEMA_VERSION",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_COMPONENT_NAME",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_COMPONENT_KIND",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_OPERATION_NAME",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_OUTPUT_POLICY",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_FALLBACK_POLICY",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_PARAMETER_SNAPSHOT_POLICY",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_TRANSFORMER_TRACE_POLICY",
    "URBAN_SEQUENCE_ENCODER_DISPATCH_SCIENTIFIC_INTERPRETATION",

    # Controlled vocabulary and mappings.
    "UrbanSequenceEncoderFamily",
    "UrbanSequenceEncoderImplementationKind",
    "CANONICAL_URBAN_SEQUENCE_ENCODER_FAMILIES",
    "IMPLEMENTED_URBAN_SEQUENCE_ENCODER_KINDS",
    "URBAN_SEQUENCE_ENCODER_SCHEMA_KIND_BY_IMPLEMENTATION",
    "URBAN_SEQUENCE_ENCODER_FAMILY_BY_IMPLEMENTATION",

    # Supported module types.
    "UrbanSequenceEncoderModule",
    "BuiltUrbanSequenceEncoderModule",
    "URBAN_SEQUENCE_ENCODER_TYPES",
    "URBAN_SEQUENCE_ENCODER_BUILDER_OUTPUT_TYPES",

    # Resolution and validation.
    "resolve_urban_sequence_encoder_implementation_kind",
    "resolve_urban_sequence_encoder_family",
    "schema_encoder_kind_for_implementation",
    "is_urban_sequence_encoder",
    "infer_urban_sequence_encoder_implementation_kind",
    "infer_urban_sequence_encoder_family",
    "validate_urban_sequence_encoder_config_module",

    # Construction.
    "build_urban_sequence_encoder",

    # Canonical execution run.
    "UrbanSequenceEncoderDispatchRun",

    # Execution.
    "encode_urban_history_with_dispatch",
    "encode_urban_history",

    # Explicit compact aliases.
    "build_sequence_encoder_dispatch",
    "dispatch_sequence_encoder",
    "encode_history_with_encoder_dispatch",
    "dispatch_and_encode_history",
)
