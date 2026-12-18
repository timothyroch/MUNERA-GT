"""
Unified generic temporal-pooling policy for Phase 9 urban memory.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                urban_memory_encoder/
                    pooling_policy.py

Purpose
-------
This module selects and executes the optional hazard-independent pooling stage
that follows one completed ``TemporalSequenceEncoding``.

Supported policies
------------------
No generic pooling
    The encoded sequence is preserved and no ``TemporalPoolingOutput`` is
    created.

Deterministic Phase 5 pooling
    - ``masked_mean``;
    - ``last_valid``.

Generic Phase 8 temporal attention
    - uniform temporal attention;
    - learned global-query temporal attention;
    - masked-mean-conditioned-query temporal attention;
    - single-head, mean-reduced multihead, or concatenated multihead output
      according to ``TemporalAttentionConfig``.

The public numerical output remains the shared ``TemporalPoolingOutput``:

    TemporalSequenceEncoding [N, T, H]
        -> optional TemporalPoolingOutput
            pooled_memory   [N, P]
            pooling_weights [N, A, T]

``P`` is not assumed to equal ``H``. Phase 8 concatenation may produce
``P = A * H``.

Separation of concerns
----------------------
This module performs no sequence encoding, hazard-conditioned retrieval,
urban-memory assembly, graph message passing, or prediction. It does not
reinterpret generic pooling weights as causal historical importance.

The exact pooling implementation identity is retained separately from the
broader shared ``TemporalPoolingKind``. This is necessary because uniform
Phase 8 temporal attention intentionally maps to the shared semantic kind
``masked_mean`` while still following the Phase 8 attention execution path.

Construction policy
-------------------
``TemporalPoolingConfig`` is accepted only for the implemented deterministic
Phase 5 poolers. Learned or multihead pooling represented through that older
configuration is rejected explicitly. Phase 8 attention must be configured
through ``TemporalAttentionConfig`` so its precise score mode, head count,
reduction, output width, and provenance remain available.

Execution policy
----------------
Every selected module is called through its validated public execution helper,
preserving ordinary PyTorch hooks and module behavior.

The canonical ``UrbanTemporalPoolingPolicyRun`` always retains the exact source
encoding. When pooling is present, its ``public_output.source_encoding`` must
be that same Python object. For Phase 8, the complete ``TemporalAttentionRun``
is retained without rerunning the attention module.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Mapping, TypeAlias

from torch import nn

from ..baseline_encoders.baseline_encoders import (
    BASELINE_TEMPORAL_POOLER_TYPES,
    RECOGNIZED_UNIMPLEMENTED_BASELINE_TEMPORAL_POOLING_KINDS,
    BaselineTemporalPoolerModule,
    build_baseline_temporal_pooler,
    is_baseline_temporal_pooler,
    pool_baseline_sequence,
)
from ..config import (
    TemporalAttentionConfig,
    TemporalPoolingConfig,
)
from ..schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoding,
)
from ..schemas.temporal_pooling import (
    TemporalPoolingKind,
    TemporalPoolingOutput,
)
from ..temporal_attention.schemas import (
    TemporalAttentionRun,
)
from ..temporal_attention.temporal_attention import (
    TemporalAttentionPooler,
    build_temporal_attention,
    is_temporal_attention,
    run_temporal_attention,
)


# =============================================================================
# Module identity and frozen policies
# =============================================================================


URBAN_TEMPORAL_POOLING_POLICY_IMPLEMENTATION_VERSION: Final[str] = "0.1"

URBAN_TEMPORAL_POOLING_POLICY_RUN_SCHEMA_VERSION: Final[str] = "0.1"

URBAN_TEMPORAL_POOLING_POLICY_COMPONENT_NAME: Final[str] = (
    "urban_temporal_pooling_policy"
)

URBAN_TEMPORAL_POOLING_POLICY_COMPONENT_KIND: Final[str] = (
    "optional_generic_temporal_pooling_dispatcher"
)

URBAN_TEMPORAL_POOLING_POLICY_OPERATION_NAME: Final[str] = (
    "select_and_execute_optional_hazard_independent_temporal_pooling"
)

URBAN_TEMPORAL_POOLING_POLICY_OUTPUT_POLICY: Final[str] = (
    "preserve_exact_source_encoding_and_optional_shared_pooling_output"
)

URBAN_TEMPORAL_POOLING_POLICY_DIMENSION_POLICY: Final[str] = (
    "pooled_output_width_is_configured_P_not_assumed_equal_to_sequence_H"
)

URBAN_TEMPORAL_POOLING_POLICY_FALLBACK_POLICY: Final[str] = (
    "reject_unsupported_pooling_without_substitution"
)

URBAN_TEMPORAL_POOLING_POLICY_PARAMETER_SNAPSHOT_POLICY: Final[str] = (
    "optional_explicit_snapshot_forwarded_to_exact_selected_pooler"
)

URBAN_TEMPORAL_POOLING_POLICY_ATTENTION_RUN_POLICY: Final[str] = (
    "retain_completed_temporal_attention_run_without_reexecution"
)

URBAN_TEMPORAL_POOLING_POLICY_METADATA_POLICY: Final[str] = (
    "phase8_extra_metadata_only_and_never_silently_ignored"
)

URBAN_TEMPORAL_POOLING_POLICY_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_independent_model_pooling_not_causal_historical_importance"
)


# =============================================================================
# Exact implementation vocabulary
# =============================================================================


class UrbanTemporalPoolingFamily(StrEnum):
    """Implementation family used by one Phase 9 pooling policy."""

    NONE = "none"
    DETERMINISTIC_BASELINE = "deterministic_baseline"
    TEMPORAL_ATTENTION = "temporal_attention"


class UrbanTemporalPoolingImplementationKind(StrEnum):
    """
    Exact Phase 9 pooling implementation.

    ``TEMPORAL_ATTENTION`` retains one implementation identity even though its
    shared schema ``pooling_kind`` may be ``masked_mean``,
    ``learned_attention``, or ``multihead_attention``.
    """

    NONE = "none"
    MASKED_MEAN = "masked_mean"
    LAST_VALID = "last_valid"
    TEMPORAL_ATTENTION = "temporal_attention"


CANONICAL_URBAN_TEMPORAL_POOLING_FAMILIES: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in UrbanTemporalPoolingFamily
)

IMPLEMENTED_URBAN_TEMPORAL_POOLING_KINDS: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in UrbanTemporalPoolingImplementationKind
)

URBAN_TEMPORAL_POOLING_FAMILY_BY_IMPLEMENTATION: Final[
    dict[
        UrbanTemporalPoolingImplementationKind,
        UrbanTemporalPoolingFamily,
    ]
] = {
    UrbanTemporalPoolingImplementationKind.NONE: (
        UrbanTemporalPoolingFamily.NONE
    ),
    UrbanTemporalPoolingImplementationKind.MASKED_MEAN: (
        UrbanTemporalPoolingFamily.DETERMINISTIC_BASELINE
    ),
    UrbanTemporalPoolingImplementationKind.LAST_VALID: (
        UrbanTemporalPoolingFamily.DETERMINISTIC_BASELINE
    ),
    UrbanTemporalPoolingImplementationKind.TEMPORAL_ATTENTION: (
        UrbanTemporalPoolingFamily.TEMPORAL_ATTENTION
    ),
}


# =============================================================================
# Public configuration and module aliases
# =============================================================================


UrbanTemporalPoolingConfig: TypeAlias = (
    TemporalPoolingConfig
    | TemporalAttentionConfig
    | None
)

UrbanTemporalPoolerModule: TypeAlias = (
    BaselineTemporalPoolerModule
    | TemporalAttentionPooler
)

BuiltUrbanTemporalPoolerModule: TypeAlias = (
    BaselineTemporalPoolerModule
    | TemporalAttentionPooler
    | None
)

URBAN_TEMPORAL_POOLER_TYPES: Final[
    tuple[type[nn.Module], ...]
] = (
    *BASELINE_TEMPORAL_POOLER_TYPES,
    TemporalAttentionPooler,
)


# =============================================================================
# Generic validation and normalization
# =============================================================================


def _require_positive_int(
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

    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
        )


def _normalize_pooling_family(
    value: UrbanTemporalPoolingFamily | str,
) -> UrbanTemporalPoolingFamily:
    if isinstance(
        value,
        UrbanTemporalPoolingFamily,
    ):
        return value

    try:
        return UrbanTemporalPoolingFamily(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Unknown urban temporal pooling family "
            f"{value!r}; expected one of "
            f"{CANONICAL_URBAN_TEMPORAL_POOLING_FAMILIES}."
        ) from error


def _normalize_implementation_kind(
    value: (
        UrbanTemporalPoolingImplementationKind
        | str
    ),
) -> UrbanTemporalPoolingImplementationKind:
    if isinstance(
        value,
        UrbanTemporalPoolingImplementationKind,
    ):
        return value

    try:
        return UrbanTemporalPoolingImplementationKind(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Unknown urban temporal pooling implementation "
            f"{value!r}; expected one of "
            f"{IMPLEMENTED_URBAN_TEMPORAL_POOLING_KINDS}."
        ) from error


def _validate_pooling_config_type(
    config: UrbanTemporalPoolingConfig,
) -> None:
    if (
        config is not None
        and not isinstance(
            config,
            (
                TemporalPoolingConfig,
                TemporalAttentionConfig,
            ),
        )
    ):
        raise TypeError(
            "config must be a TemporalPoolingConfig, "
            "TemporalAttentionConfig, or None."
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


def _validate_optional_metadata(
    name: str,
    value: Mapping[str, object] | None,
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


# =============================================================================
# Configuration resolution
# =============================================================================


def resolve_urban_temporal_pooling_implementation_kind(
    config: UrbanTemporalPoolingConfig,
) -> UrbanTemporalPoolingImplementationKind:
    """
    Resolve the exact pooling implementation selected by ``config``.

    Learned attention represented by the older ``TemporalPoolingConfig`` is
    intentionally not redirected to Phase 8. The caller must supply a
    ``TemporalAttentionConfig`` explicitly.
    """

    _validate_pooling_config_type(
        config
    )

    if config is None:
        return UrbanTemporalPoolingImplementationKind.NONE

    if isinstance(
        config,
        TemporalAttentionConfig,
    ):
        return (
            UrbanTemporalPoolingImplementationKind
            .TEMPORAL_ATTENTION
        )

    if config.kind == TemporalPoolingKind.MASKED_MEAN:
        return UrbanTemporalPoolingImplementationKind.MASKED_MEAN

    if config.kind == TemporalPoolingKind.LAST_VALID:
        return UrbanTemporalPoolingImplementationKind.LAST_VALID

    if config.kind in {
        TemporalPoolingKind.LEARNED_ATTENTION,
        TemporalPoolingKind.MULTIHEAD_ATTENTION,
    }:
        raise NotImplementedError(
            "Learned generic temporal attention must be configured with "
            "TemporalAttentionConfig so the Phase 8 score mode, head "
            "reduction, output width, execution metadata, and provenance "
            "remain explicit. TemporalPoolingConfig(kind="
            f"{config.kind.value!r}) is not silently adapted."
        )

    if (
        config.kind.value
        in RECOGNIZED_UNIMPLEMENTED_BASELINE_TEMPORAL_POOLING_KINDS
    ):
        raise NotImplementedError(
            "Temporal pooling kind "
            f"{config.kind.value!r} is recognized but is not implemented by "
            "the Phase 9 generic pooling policy. Implemented kinds: "
            f"{IMPLEMENTED_URBAN_TEMPORAL_POOLING_KINDS}."
        )

    raise NotImplementedError(
        "Temporal pooling kind "
        f"{config.kind.value!r} is not implemented by the Phase 9 "
        "generic pooling policy."
    )


def resolve_urban_temporal_pooling_family(
    config: UrbanTemporalPoolingConfig,
) -> UrbanTemporalPoolingFamily:
    """Resolve the implementation family selected by ``config``."""

    implementation_kind = (
        resolve_urban_temporal_pooling_implementation_kind(
            config
        )
    )

    return URBAN_TEMPORAL_POOLING_FAMILY_BY_IMPLEMENTATION[
        implementation_kind
    ]


def validate_urban_temporal_pooling_config_against_sequence_dim(
    config: UrbanTemporalPoolingConfig,
    *,
    sequence_dim: int,
) -> None:
    """
    Validate the selected pooling policy against an encoded sequence width.

    For deterministic Phase 5 pooling, hidden output projection remains
    unsupported, so ``output_dim`` must equal ``sequence_dim``.

    Phase 8 validates its own potentially concatenated output width through
    ``TemporalAttentionConfig.output_dim``.
    """

    _require_positive_int(
        "sequence_dim",
        sequence_dim,
    )

    implementation_kind = (
        resolve_urban_temporal_pooling_implementation_kind(
            config
        )
    )

    if implementation_kind == (
        UrbanTemporalPoolingImplementationKind.NONE
    ):
        return

    assert config is not None
    config.validate_against_sequence_dim(
        sequence_dim
    )

    if isinstance(
        config,
        TemporalPoolingConfig,
    ):
        if config.project_output:
            raise NotImplementedError(
                "Phase 9 deterministic pooling delegates to Phase 5, which "
                "does not implement hidden output projection. Set "
                "project_output=False."
            )

        if config.output_dim != sequence_dim:
            raise ValueError(
                "Deterministic pooling without projection requires "
                "output_dim == sequence_dim."
            )


def expected_urban_temporal_pooling_output_dim(
    config: UrbanTemporalPoolingConfig,
    *,
    sequence_dim: int,
) -> int | None:
    """Return the configured pooled width, or ``None`` for no pooling."""

    validate_urban_temporal_pooling_config_against_sequence_dim(
        config,
        sequence_dim=sequence_dim,
    )

    if config is None:
        return None

    return config.output_dim


def expected_schema_pooling_kind(
    config: UrbanTemporalPoolingConfig,
) -> TemporalPoolingKind | None:
    """Return the shared pooling kind implied by one Phase 9 policy."""

    implementation_kind = (
        resolve_urban_temporal_pooling_implementation_kind(
            config
        )
    )

    if implementation_kind == (
        UrbanTemporalPoolingImplementationKind.NONE
    ):
        return None

    assert config is not None

    if isinstance(
        config,
        TemporalAttentionConfig,
    ):
        return config.schema_pooling_kind

    return config.kind


# =============================================================================
# Module predicates and inspection
# =============================================================================


def is_urban_temporal_pooler(
    module: object,
) -> bool:
    """Return whether ``module`` is one supported non-null Phase 9 pooler."""

    return isinstance(
        module,
        URBAN_TEMPORAL_POOLER_TYPES,
    )


def infer_urban_temporal_pooling_implementation_kind(
    pooler: UrbanTemporalPoolerModule,
) -> UrbanTemporalPoolingImplementationKind:
    """Infer the exact Phase 9 implementation from a built pooler."""

    if is_baseline_temporal_pooler(
        pooler
    ):
        if pooler.config.kind == TemporalPoolingKind.MASKED_MEAN:
            return UrbanTemporalPoolingImplementationKind.MASKED_MEAN

        if pooler.config.kind == TemporalPoolingKind.LAST_VALID:
            return UrbanTemporalPoolingImplementationKind.LAST_VALID

        raise NotImplementedError(
            "Unsupported deterministic baseline pooler configuration "
            f"{pooler.config.kind.value!r}."
        )

    if is_temporal_attention(
        pooler
    ):
        return (
            UrbanTemporalPoolingImplementationKind
            .TEMPORAL_ATTENTION
        )

    raise TypeError(
        "pooler must be a supported deterministic baseline or Phase 8 "
        f"temporal-attention pooler; observed {type(pooler).__name__!r}."
    )


def infer_urban_temporal_pooling_family(
    pooler: UrbanTemporalPoolerModule,
) -> UrbanTemporalPoolingFamily:
    """Infer the delegated pooling family from a built non-null pooler."""

    implementation_kind = (
        infer_urban_temporal_pooling_implementation_kind(
            pooler
        )
    )

    return URBAN_TEMPORAL_POOLING_FAMILY_BY_IMPLEMENTATION[
        implementation_kind
    ]


def validate_urban_temporal_pooling_config_module(
    config: UrbanTemporalPoolingConfig,
    pooler: BuiltUrbanTemporalPoolerModule,
    *,
    sequence_dim: int,
) -> None:
    """
    Validate exact agreement among pooling config, module, and sequence width.
    """

    validate_urban_temporal_pooling_config_against_sequence_dim(
        config,
        sequence_dim=sequence_dim,
    )

    expected_implementation = (
        resolve_urban_temporal_pooling_implementation_kind(
            config
        )
    )

    if expected_implementation == (
        UrbanTemporalPoolingImplementationKind.NONE
    ):
        if pooler is not None:
            raise ValueError(
                "No-pooling configuration requires pooler=None."
            )

        return

    if pooler is None:
        raise ValueError(
            "A configured pooling policy requires a constructed pooler."
        )

    if not is_urban_temporal_pooler(
        pooler
    ):
        raise TypeError(
            "pooler must be a supported urban temporal pooler or None."
        )

    observed_implementation = (
        infer_urban_temporal_pooling_implementation_kind(
            pooler
        )
    )

    if observed_implementation != expected_implementation:
        raise ValueError(
            "Temporal pooler module does not match the configured exact "
            "implementation; expected "
            f"{expected_implementation.value!r}, observed "
            f"{observed_implementation.value!r}."
        )

    assert config is not None

    if pooler.config != config:
        raise ValueError(
            "Temporal pooler module configuration does not equal the "
            "selected pooling configuration."
        )

    observed_output_dim = getattr(
        pooler,
        "output_dim",
        None,
    )
    if observed_output_dim != config.output_dim:
        raise ValueError(
            "Temporal pooler output dimension does not match configuration; "
            f"expected {config.output_dim}, observed {observed_output_dim}."
        )

    if isinstance(
        pooler,
        TemporalAttentionPooler,
    ):
        if pooler.sequence_dim != sequence_dim:
            raise ValueError(
                "Temporal-attention pooler sequence_dim does not match the "
                f"source sequence width; expected {sequence_dim}, observed "
                f"{pooler.sequence_dim}."
            )


# =============================================================================
# Construction dispatch
# =============================================================================


def build_urban_temporal_pooler(
    config: UrbanTemporalPoolingConfig,
    *,
    sequence_dim: int,
) -> BuiltUrbanTemporalPoolerModule:
    """
    Construct the optional configured generic temporal pooler.

    Returns ``None`` exactly when ``config`` is ``None``. Every non-null call
    returns a fresh module.
    """

    validate_urban_temporal_pooling_config_against_sequence_dim(
        config,
        sequence_dim=sequence_dim,
    )

    family = resolve_urban_temporal_pooling_family(
        config
    )

    if family == UrbanTemporalPoolingFamily.NONE:
        pooler: BuiltUrbanTemporalPoolerModule = None

    elif (
        family
        == UrbanTemporalPoolingFamily.DETERMINISTIC_BASELINE
    ):
        assert isinstance(
            config,
            TemporalPoolingConfig,
        )
        pooler = build_baseline_temporal_pooler(
            config
        )

    elif family == UrbanTemporalPoolingFamily.TEMPORAL_ATTENTION:
        assert isinstance(
            config,
            TemporalAttentionConfig,
        )
        pooler = build_temporal_attention(
            config
        )

    else:
        raise NotImplementedError(
            "Urban temporal pooling family "
            f"{family.value!r} is not implemented."
        )

    validate_urban_temporal_pooling_config_module(
        config,
        pooler,
        sequence_dim=sequence_dim,
    )

    return pooler


# =============================================================================
# Canonical pooling-policy run
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class UrbanTemporalPoolingPolicyRun:
    """
    Completed optional generic-pooling policy.

    ``source_encoding`` is retained even when no pooling is requested.
    ``public_output`` is the canonical ``TemporalPoolingOutput`` or ``None``.
    For Phase 8, ``temporal_attention_run`` retains the completed richer run
    and must reference the exact same public output.
    """

    source_encoding: TemporalSequenceEncoding

    implementation_kind: (
        UrbanTemporalPoolingImplementationKind
        | str
    )

    pooling_family: UrbanTemporalPoolingFamily | str

    public_output: TemporalPoolingOutput | None = None

    temporal_attention_run: TemporalAttentionRun | None = None

    run_name: str = "urban_temporal_pooling_policy_run"

    schema_version: str = (
        URBAN_TEMPORAL_POOLING_POLICY_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.source_encoding,
            TemporalSequenceEncoding,
        ):
            raise TypeError(
                "source_encoding must be a TemporalSequenceEncoding."
            )

        implementation_kind = _normalize_implementation_kind(
            self.implementation_kind
        )
        pooling_family = _normalize_pooling_family(
            self.pooling_family
        )

        object.__setattr__(
            self,
            "implementation_kind",
            implementation_kind,
        )
        object.__setattr__(
            self,
            "pooling_family",
            pooling_family,
        )

        expected_family = (
            URBAN_TEMPORAL_POOLING_FAMILY_BY_IMPLEMENTATION[
                implementation_kind
            ]
        )
        if pooling_family != expected_family:
            raise ValueError(
                "pooling_family does not match implementation_kind; "
                f"expected {expected_family.value!r}."
            )

        if implementation_kind == (
            UrbanTemporalPoolingImplementationKind.NONE
        ):
            if self.public_output is not None:
                raise ValueError(
                    "No-pooling policy requires public_output=None."
                )

            if self.temporal_attention_run is not None:
                raise ValueError(
                    "No-pooling policy must not retain a temporal-attention "
                    "run."
                )

        else:
            if not isinstance(
                self.public_output,
                TemporalPoolingOutput,
            ):
                raise ValueError(
                    "A non-null pooling policy requires a "
                    "TemporalPoolingOutput."
                )

            if (
                self.public_output.source_encoding
                is not self.source_encoding
            ):
                raise ValueError(
                    "public_output.source_encoding must be the exact same "
                    "TemporalSequenceEncoding object as source_encoding."
                )

        if implementation_kind == (
            UrbanTemporalPoolingImplementationKind.MASKED_MEAN
        ):
            assert self.public_output is not None
            if (
                self.public_output.pooling_kind
                != TemporalPoolingKind.MASKED_MEAN
            ):
                raise ValueError(
                    "Masked-mean implementation requires "
                    "pooling_kind='masked_mean'."
                )

            if self.temporal_attention_run is not None:
                raise ValueError(
                    "Deterministic masked-mean pooling must not retain a "
                    "TemporalAttentionRun."
                )

        elif implementation_kind == (
            UrbanTemporalPoolingImplementationKind.LAST_VALID
        ):
            assert self.public_output is not None
            if (
                self.public_output.pooling_kind
                != TemporalPoolingKind.LAST_VALID
            ):
                raise ValueError(
                    "Last-valid implementation requires "
                    "pooling_kind='last_valid'."
                )

            if self.temporal_attention_run is not None:
                raise ValueError(
                    "Deterministic last-valid pooling must not retain a "
                    "TemporalAttentionRun."
                )

        elif implementation_kind == (
            UrbanTemporalPoolingImplementationKind.TEMPORAL_ATTENTION
        ):
            if not isinstance(
                self.temporal_attention_run,
                TemporalAttentionRun,
            ):
                raise ValueError(
                    "Temporal-attention policy requires "
                    "temporal_attention_run."
                )

            if (
                self.temporal_attention_run.public_output
                is not self.public_output
            ):
                raise ValueError(
                    "temporal_attention_run.public_output must be the exact "
                    "same TemporalPoolingOutput object as public_output."
                )

            if (
                self.temporal_attention_run.source_encoding
                is not self.source_encoding
            ):
                raise ValueError(
                    "temporal_attention_run must preserve the exact "
                    "source_encoding."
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
    def temporal_pooling(
        self,
    ) -> TemporalPoolingOutput | None:
        return self.public_output

    @property
    def has_generic_pooling(
        self,
    ) -> bool:
        return self.public_output is not None

    @property
    def pooled_memory(
        self,
    ):
        if self.public_output is None:
            return None

        return self.public_output.pooled_memory

    @property
    def pooling_weights(
        self,
    ):
        if self.public_output is None:
            return None

        return self.public_output.pooling_weights

    @property
    def pooling_kind(
        self,
    ) -> TemporalPoolingKind | None:
        if self.public_output is None:
            return None

        return self.public_output.pooling_kind

    @property
    def output_dim(
        self,
    ) -> int | None:
        if self.public_output is None:
            return None

        return self.public_output.output_dim

    @property
    def retains_temporal_attention_run(
        self,
    ) -> bool:
        return self.temporal_attention_run is not None


# =============================================================================
# Runtime output validation
# =============================================================================


def _validate_pooling_output(
    *,
    pooler: UrbanTemporalPoolerModule,
    source_encoding: TemporalSequenceEncoding,
    public_output: TemporalPoolingOutput,
    implementation_kind: (
        UrbanTemporalPoolingImplementationKind
    ),
) -> None:
    if not isinstance(
        public_output,
        TemporalPoolingOutput,
    ):
        raise RuntimeError(
            "Selected temporal pooler returned an invalid public contract "
            f"{type(public_output).__name__!r}; expected "
            "TemporalPoolingOutput."
        )

    if public_output.source_encoding is not source_encoding:
        raise RuntimeError(
            "Selected temporal pooler must preserve the exact "
            "source_encoding object."
        )

    expected_output_dim = getattr(
        pooler,
        "output_dim",
        None,
    )
    if (
        isinstance(
            expected_output_dim,
            bool,
        )
        or not isinstance(
            expected_output_dim,
            int,
        )
        or expected_output_dim <= 0
    ):
        raise RuntimeError(
            "Selected temporal pooler must expose a positive integer "
            "output_dim."
        )

    if public_output.output_dim != expected_output_dim:
        raise RuntimeError(
            "Selected temporal pooler returned an unexpected output width; "
            f"expected {expected_output_dim}, observed "
            f"{public_output.output_dim}."
        )

    if implementation_kind == (
        UrbanTemporalPoolingImplementationKind.MASKED_MEAN
    ):
        expected_pooling_kind = TemporalPoolingKind.MASKED_MEAN

    elif implementation_kind == (
        UrbanTemporalPoolingImplementationKind.LAST_VALID
    ):
        expected_pooling_kind = TemporalPoolingKind.LAST_VALID

    else:
        assert isinstance(
            pooler,
            TemporalAttentionPooler,
        )
        expected_pooling_kind = pooler.config.schema_pooling_kind

    if public_output.pooling_kind != expected_pooling_kind:
        raise RuntimeError(
            "Selected temporal pooler returned an unexpected shared "
            "pooling_kind; expected "
            f"{expected_pooling_kind.value!r}, observed "
            f"{public_output.pooling_kind.value!r}."
        )


# =============================================================================
# Execution dispatch
# =============================================================================


def apply_urban_temporal_pooling_policy(
    pooler: BuiltUrbanTemporalPoolerModule,
    source_encoding: TemporalSequenceEncoding,
    *,
    parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    extra_architecture_metadata: (
        Mapping[str, object]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, object]
        | None
    ) = None,
) -> UrbanTemporalPoolingPolicyRun:
    """
    Execute an optional generic-pooling policy exactly once.

    Phase 8 metadata extensions are accepted only by a
    ``TemporalAttentionPooler``. Supplying them for no pooling or deterministic
    pooling is rejected rather than silently ignored.
    """

    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )

    _validate_parameter_snapshot(
        parameter_snapshot
    )
    _validate_optional_metadata(
        "extra_architecture_metadata",
        extra_architecture_metadata,
    )
    _validate_optional_metadata(
        "extra_lineage_metadata",
        extra_lineage_metadata,
    )

    if pooler is None:
        if parameter_snapshot is not None:
            raise ValueError(
                "parameter_snapshot requires a constructed temporal pooler."
            )

        if extra_architecture_metadata is not None:
            raise ValueError(
                "extra_architecture_metadata requires a Phase 8 "
                "TemporalAttentionPooler."
            )

        if extra_lineage_metadata is not None:
            raise ValueError(
                "extra_lineage_metadata requires a Phase 8 "
                "TemporalAttentionPooler."
            )

        return UrbanTemporalPoolingPolicyRun(
            source_encoding=source_encoding,
            implementation_kind=(
                UrbanTemporalPoolingImplementationKind.NONE
            ),
            pooling_family=UrbanTemporalPoolingFamily.NONE,
        )

    if not is_urban_temporal_pooler(
        pooler
    ):
        raise TypeError(
            "pooler must be a supported deterministic baseline or Phase 8 "
            f"temporal-attention pooler, or None; observed "
            f"{type(pooler).__name__!r}."
        )

    implementation_kind = (
        infer_urban_temporal_pooling_implementation_kind(
            pooler
        )
    )
    pooling_family = (
        URBAN_TEMPORAL_POOLING_FAMILY_BY_IMPLEMENTATION[
            implementation_kind
        ]
    )

    temporal_attention_run: TemporalAttentionRun | None = None

    if (
        pooling_family
        == UrbanTemporalPoolingFamily.DETERMINISTIC_BASELINE
    ):
        if extra_architecture_metadata is not None:
            raise ValueError(
                "extra_architecture_metadata is supported only for the "
                "Phase 8 TemporalAttentionPooler."
            )

        if extra_lineage_metadata is not None:
            raise ValueError(
                "extra_lineage_metadata is supported only for the Phase 8 "
                "TemporalAttentionPooler."
            )

        public_output = pool_baseline_sequence(
            pooler,
            source_encoding,
            parameter_snapshot=parameter_snapshot,
        )

    elif pooling_family == UrbanTemporalPoolingFamily.TEMPORAL_ATTENTION:
        if not isinstance(
            pooler,
            TemporalAttentionPooler,
        ):
            raise RuntimeError(
                "Temporal-attention family resolution requires a "
                "TemporalAttentionPooler."
            )

        temporal_attention_run = run_temporal_attention(
            pooler,
            source_encoding,
            parameter_snapshot=parameter_snapshot,
            extra_architecture_metadata=(
                extra_architecture_metadata
            ),
            extra_lineage_metadata=(
                extra_lineage_metadata
            ),
        )

        if not isinstance(
            temporal_attention_run,
            TemporalAttentionRun,
        ):
            raise RuntimeError(
                "Temporal-attention execution returned an invalid runtime "
                f"contract {type(temporal_attention_run).__name__!r}; "
                "expected TemporalAttentionRun."
            )

        public_output = temporal_attention_run.public_output

    else:
        raise RuntimeError(
            "A non-null temporal pooler cannot resolve to family='none'."
        )

    _validate_pooling_output(
        pooler=pooler,
        source_encoding=source_encoding,
        public_output=public_output,
        implementation_kind=implementation_kind,
    )

    return UrbanTemporalPoolingPolicyRun(
        source_encoding=source_encoding,
        implementation_kind=implementation_kind,
        pooling_family=pooling_family,
        public_output=public_output,
        temporal_attention_run=temporal_attention_run,
    )


def pool_urban_sequence(
    pooler: BuiltUrbanTemporalPoolerModule,
    source_encoding: TemporalSequenceEncoding,
    *,
    parameter_snapshot: (
        MemoryParameterSnapshotProvenance
        | None
    ) = None,
    extra_architecture_metadata: (
        Mapping[str, object]
        | None
    ) = None,
    extra_lineage_metadata: (
        Mapping[str, object]
        | None
    ) = None,
) -> TemporalPoolingOutput | None:
    """
    Execute the selected policy and return only the shared pooling output.

    Use ``apply_urban_temporal_pooling_policy`` when the completed Phase 8 run
    and its execution metadata must also be retained.
    """

    run = apply_urban_temporal_pooling_policy(
        pooler,
        source_encoding,
        parameter_snapshot=parameter_snapshot,
        extra_architecture_metadata=extra_architecture_metadata,
        extra_lineage_metadata=extra_lineage_metadata,
    )

    return run.public_output


# Compact explicit aliases used by later Phase 9 orchestration.
build_pooling_policy = build_urban_temporal_pooler
build_generic_temporal_pooler = build_urban_temporal_pooler
apply_pooling_policy = apply_urban_temporal_pooling_policy
execute_pooling_policy = apply_urban_temporal_pooling_policy
pool_sequence_with_policy = pool_urban_sequence


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and policies.
    "URBAN_TEMPORAL_POOLING_POLICY_IMPLEMENTATION_VERSION",
    "URBAN_TEMPORAL_POOLING_POLICY_RUN_SCHEMA_VERSION",
    "URBAN_TEMPORAL_POOLING_POLICY_COMPONENT_NAME",
    "URBAN_TEMPORAL_POOLING_POLICY_COMPONENT_KIND",
    "URBAN_TEMPORAL_POOLING_POLICY_OPERATION_NAME",
    "URBAN_TEMPORAL_POOLING_POLICY_OUTPUT_POLICY",
    "URBAN_TEMPORAL_POOLING_POLICY_DIMENSION_POLICY",
    "URBAN_TEMPORAL_POOLING_POLICY_FALLBACK_POLICY",
    "URBAN_TEMPORAL_POOLING_POLICY_PARAMETER_SNAPSHOT_POLICY",
    "URBAN_TEMPORAL_POOLING_POLICY_ATTENTION_RUN_POLICY",
    "URBAN_TEMPORAL_POOLING_POLICY_METADATA_POLICY",
    "URBAN_TEMPORAL_POOLING_POLICY_SCIENTIFIC_INTERPRETATION",

    # Controlled vocabulary.
    "UrbanTemporalPoolingFamily",
    "UrbanTemporalPoolingImplementationKind",
    "CANONICAL_URBAN_TEMPORAL_POOLING_FAMILIES",
    "IMPLEMENTED_URBAN_TEMPORAL_POOLING_KINDS",
    "URBAN_TEMPORAL_POOLING_FAMILY_BY_IMPLEMENTATION",

    # Config and module types.
    "UrbanTemporalPoolingConfig",
    "UrbanTemporalPoolerModule",
    "BuiltUrbanTemporalPoolerModule",
    "URBAN_TEMPORAL_POOLER_TYPES",

    # Configuration resolution and validation.
    "resolve_urban_temporal_pooling_implementation_kind",
    "resolve_urban_temporal_pooling_family",
    "validate_urban_temporal_pooling_config_against_sequence_dim",
    "expected_urban_temporal_pooling_output_dim",
    "expected_schema_pooling_kind",

    # Module inspection and validation.
    "is_urban_temporal_pooler",
    "infer_urban_temporal_pooling_implementation_kind",
    "infer_urban_temporal_pooling_family",
    "validate_urban_temporal_pooling_config_module",

    # Construction.
    "build_urban_temporal_pooler",

    # Canonical run.
    "UrbanTemporalPoolingPolicyRun",

    # Execution.
    "apply_urban_temporal_pooling_policy",
    "pool_urban_sequence",

    # Compact aliases.
    "build_pooling_policy",
    "build_generic_temporal_pooler",
    "apply_pooling_policy",
    "execute_pooling_policy",
    "pool_sequence_with_policy",
)
