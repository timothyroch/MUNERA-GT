"""
Public package boundary for Phase 8 generic temporal attention.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    __init__.py

The package exposes the complete hazard-independent temporal-attention
sequence-to-vector pathway:

    TemporalSequenceEncoding [N, T, H]
        -> temporal scores [N, A, T]
        -> masked temporal weights [N, A, T]
        -> per-head states [N, A, H]
        -> deterministic head reduction [N, P]
        -> TemporalPoolingOutput
        -> TemporalAttentionRun

Public surface
--------------

The initializer re-exports:

- Phase 8 configuration and shared boundary schemas;
- execution metadata and run contracts;
- score functions;
- masked normalization;
- weighted temporal pooling;
- deterministic head reduction;
- the complete ``TemporalAttentionPooler``;
- detached temporal-attention diagnostics.

Private provenance helpers remain intentionally private. They are consumed by
the complete module internally but are not re-exported from this package.

Boundary
--------

Phase 8 temporal attention:

- consumes an already encoded node-history sequence;
- does not create new temporal interactions;
- does not consume hazard context;
- does not consume external node context;
- does not mix nodes;
- does not perform graph message passing;
- does not interpret pooling weights as causal historical importance.
"""

from __future__ import annotations

from typing import Final, Iterable

from ..config import (
    CANONICAL_TEMPORAL_ATTENTION_SCORE_MODES,
    TemporalAttentionConfig,
    TemporalAttentionScoreKind,
    TemporalAttentionScoreMode,
)
from ..schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoding,
)
from ..schemas.temporal_pooling import (
    TemporalPoolingHeadReduction,
    TemporalPoolingKind,
    TemporalPoolingOutput,
    TemporalPoolingZeroHistoryPolicy,
)

from . import diagnostics as _diagnostics_module
from . import head_reduction as _head_reduction_module
from . import masked_normalization as _masked_normalization_module
from . import pooling as _pooling_module
from . import schemas as _schemas_module
from . import score_functions as _score_functions_module
from . import temporal_attention as _temporal_attention_module

from .diagnostics import *  # noqa: F401,F403
from .head_reduction import *  # noqa: F401,F403
from .masked_normalization import *  # noqa: F401,F403
from .pooling import *  # noqa: F401,F403
from .schemas import *  # noqa: F401,F403
from .score_functions import *  # noqa: F401,F403
from .temporal_attention import *  # noqa: F401,F403


# =============================================================================
# Package identity and module map
# =============================================================================


TEMPORAL_ATTENTION_PACKAGE_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_PUBLIC_MODULES: Final[tuple[str, ...]] = (
    "schemas",
    "score_functions",
    "masked_normalization",
    "pooling",
    "head_reduction",
    "temporal_attention",
    "diagnostics",
)

TEMPORAL_ATTENTION_PRIVATE_MODULES: Final[tuple[str, ...]] = (
    "_provenance",
)

TEMPORAL_ATTENTION_PACKAGE_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_independent_temporal_pooling_over_preencoded_node_histories"
)


# =============================================================================
# Public export construction
# =============================================================================


def _merge_public_exports(
    *groups: Iterable[str],
) -> tuple[str, ...]:
    """
    Merge export groups while preserving first occurrence and stable order.

    Public submodules intentionally share a few canonical constant names.
    The package exposes each shared name exactly once.
    """

    merged: list[str] = []
    seen: set[str] = set()

    for group in groups:
        for name in group:
            if name in seen:
                continue

            if not isinstance(
                name,
                str,
            ):
                raise TypeError(
                    "Public export names must be strings."
                )

            if not name:
                raise ValueError(
                    "Public export names must be nonempty."
                )

            if name.startswith(
                "_"
            ):
                raise ValueError(
                    "Private names cannot be included in the public package "
                    f"surface: {name!r}."
                )

            seen.add(
                name
            )
            merged.append(
                name
            )

    return tuple(
        merged
    )


__all__ = _merge_public_exports(
    (
        # Package identity.
        "TEMPORAL_ATTENTION_PACKAGE_VERSION",
        "TEMPORAL_ATTENTION_PUBLIC_MODULES",
        "TEMPORAL_ATTENTION_PRIVATE_MODULES",
        "TEMPORAL_ATTENTION_PACKAGE_SCIENTIFIC_INTERPRETATION",

        # Phase 8 configuration.
        "TemporalAttentionConfig",
        "TemporalAttentionScoreKind",
        "TemporalAttentionScoreMode",
        "CANONICAL_TEMPORAL_ATTENTION_SCORE_MODES",

        # Shared public input/output boundaries.
        "TemporalSequenceEncoding",
        "TemporalPoolingOutput",
        "TemporalPoolingKind",
        "TemporalPoolingHeadReduction",
        "TemporalPoolingZeroHistoryPolicy",
        "MemoryParameterSnapshotProvenance",
    ),
    _schemas_module.__all__,
    _score_functions_module.__all__,
    _masked_normalization_module.__all__,
    _pooling_module.__all__,
    _head_reduction_module.__all__,
    _temporal_attention_module.__all__,
    _diagnostics_module.__all__,
)
