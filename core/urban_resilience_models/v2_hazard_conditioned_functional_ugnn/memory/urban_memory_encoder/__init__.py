"""
Public package surface for the Phase 9 urban-memory encoder.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                urban_memory_encoder/
                    __init__.py

The package exposes the complete hazard-independent urban-memory pipeline:

    HistoricalSequenceInputs
        -> sequence-encoder dispatch
        -> TemporalSequenceEncoding [N, T, H]
        -> optional generic temporal pooling
        -> optional TemporalPoolingOutput [N, P]
        -> UrbanMemory

Public surface
--------------
The package re-exports the validated public APIs declared by:

- ``encoder_dispatch``;
- ``pooling_policy``;
- ``output_assembly``;
- ``urban_memory_encoder``;
- ``diagnostics``.

The shared public output remains ``memory.schemas.urban_memory.UrbanMemory``.
The richer execution path returns ``UrbanMemoryAssemblyRun`` and retains the
completed encoder-dispatch and pooling-policy runs without re-executing either
stage.

Private boundary
----------------
Only names declared in each submodule's ``__all__`` are re-exported. Private
helpers, implementation-local validation functions, imported dependency names,
and underscore-prefixed symbols remain private.

Importing this package constructs no model, allocates no trainable parameter,
executes no temporal computation, creates no parameter snapshot, and computes
no diagnostics.
"""

from __future__ import annotations

from typing import Final

from . import diagnostics as diagnostics
from . import encoder_dispatch as encoder_dispatch
from . import output_assembly as output_assembly
from . import pooling_policy as pooling_policy
from . import urban_memory_encoder as urban_memory_encoder

from .diagnostics import *
from .encoder_dispatch import *
from .output_assembly import *
from .pooling_policy import *
from .urban_memory_encoder import *


# =============================================================================
# Package identity and frozen export policies
# =============================================================================


URBAN_MEMORY_ENCODER_PACKAGE_VERSION: Final[str] = "0.1"

URBAN_MEMORY_ENCODER_PUBLIC_API_POLICY: Final[str] = (
    "reexport_only_submodule_declared_public_symbols"
)

URBAN_MEMORY_ENCODER_PRIVATE_API_POLICY: Final[str] = (
    "exclude_private_helpers_and_undeclared_dependency_symbols"
)

URBAN_MEMORY_ENCODER_IMPORT_SIDE_EFFECT_POLICY: Final[str] = (
    "no_model_construction_parameter_allocation_execution_or_diagnostics"
)

URBAN_MEMORY_ENCODER_PACKAGE_OUTPUT_POLICY: Final[str] = (
    "shared_urban_memory_public_output_with_optional_rich_assembly_run"
)

URBAN_MEMORY_ENCODER_PUBLIC_MODULES: Final[tuple[str, ...]] = (
    "encoder_dispatch",
    "pooling_policy",
    "output_assembly",
    "urban_memory_encoder",
    "diagnostics",
)

URBAN_MEMORY_ENCODER_PRIVATE_MODULES: Final[tuple[str, ...]] = ()


# =============================================================================
# Public package surface
# =============================================================================


_PACKAGE_IDENTITY_EXPORTS: Final[tuple[str, ...]] = (
    "URBAN_MEMORY_ENCODER_PACKAGE_VERSION",
    "URBAN_MEMORY_ENCODER_PUBLIC_API_POLICY",
    "URBAN_MEMORY_ENCODER_PRIVATE_API_POLICY",
    "URBAN_MEMORY_ENCODER_IMPORT_SIDE_EFFECT_POLICY",
    "URBAN_MEMORY_ENCODER_PACKAGE_OUTPUT_POLICY",
    "URBAN_MEMORY_ENCODER_PUBLIC_MODULES",
    "URBAN_MEMORY_ENCODER_PRIVATE_MODULES",
)

_PUBLIC_MODULE_EXPORTS: Final[tuple[str, ...]] = (
    "encoder_dispatch",
    "pooling_policy",
    "output_assembly",
    "urban_memory_encoder",
    "diagnostics",
)

_SUBMODULE_DECLARED_EXPORTS: Final[tuple[str, ...]] = (
    *encoder_dispatch.__all__,
    *pooling_policy.__all__,
    *output_assembly.__all__,
    *urban_memory_encoder.__all__,
    *diagnostics.__all__,
)

__all__: tuple[str, ...] = (
    *_PACKAGE_IDENTITY_EXPORTS,
    *_PUBLIC_MODULE_EXPORTS,
    *_SUBMODULE_DECLARED_EXPORTS,
)


# =============================================================================
# Import-time public-surface invariants
# =============================================================================


if len(__all__) != len(set(__all__)):
    duplicates = tuple(
        name
        for name in __all__
        if __all__.count(name) > 1
    )
    raise RuntimeError(
        "Urban-memory encoder package exports contain duplicate names: "
        f"{tuple(dict.fromkeys(duplicates))}."
    )


for _public_name in __all__:
    if _public_name.startswith("_"):
        raise RuntimeError(
            "Urban-memory encoder package cannot publicly export private "
            f"name {_public_name!r}."
        )

    if _public_name not in globals():
        raise RuntimeError(
            "Urban-memory encoder package declares a missing public export: "
            f"{_public_name!r}."
        )


for _private_name in (
    "_normalize_encoder_family",
    "_normalize_implementation_kind",
    "_normalize_pooling_family",
    "_validate_dispatched_output",
    "_validate_pooling_output",
    "_merge_metadata",
    "_merge_facade_metadata",
    "_resolve_source",
    "_pooling_concentration",
):
    if _private_name in __all__:
        raise RuntimeError(
            "Urban-memory encoder package leaked a private implementation "
            f"symbol: {_private_name!r}."
        )


del _public_name
del _private_name
