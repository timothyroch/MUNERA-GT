"""
Public package surface for the Phase 7 temporal Transformer encoder.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    __init__.py

The package preserves the public scientific boundary:

    HistoricalSequenceInputs
        -> TransformerSequenceEncoder
        -> TransformerEncoderRun
        -> TemporalSequenceEncoding [N, T, H]

Public surface
--------------
The package re-exports the validated public APIs declared by:

- ``schemas``;
- ``sequence_layout``;
- ``input_adapter``;
- ``positional_encoding``;
- ``masking``;
- ``multihead_self_attention``;
- ``feed_forward``;
- ``transformer_block``;
- ``transformer_encoder``;
- ``diagnostics``.

Private boundary
----------------
``_provenance.py`` and private names such as
``_CanonicalTransformerBatch`` remain implementation details and are not
re-exported from this package.

The package initializer contains no model construction, parameter allocation,
global mutable state, or runtime execution.
"""

from __future__ import annotations

from typing import Final

from . import diagnostics as diagnostics
from . import feed_forward as feed_forward
from . import input_adapter as input_adapter
from . import masking as masking
from . import multihead_self_attention as multihead_self_attention
from . import positional_encoding as positional_encoding
from . import schemas as schemas
from . import sequence_layout as sequence_layout
from . import transformer_block as transformer_block
from . import transformer_encoder as transformer_encoder

from .diagnostics import *
from .feed_forward import *
from .input_adapter import *
from .masking import *
from .multihead_self_attention import *
from .positional_encoding import *
from .schemas import *
from .sequence_layout import *
from .transformer_block import *
from .transformer_encoder import *


# =============================================================================
# Package identity and frozen export policies
# =============================================================================


TRANSFORMER_ENCODER_PACKAGE_VERSION: Final[str] = "0.1"

TRANSFORMER_ENCODER_PUBLIC_API_POLICY: Final[str] = (
    "reexport_only_submodule_declared_public_symbols"
)

TRANSFORMER_ENCODER_PRIVATE_API_POLICY: Final[str] = (
    "exclude_private_provenance_helpers_and_canonical_runtime_batch"
)

TRANSFORMER_ENCODER_IMPORT_SIDE_EFFECT_POLICY: Final[str] = (
    "no_model_construction_parameter_allocation_or_runtime_execution"
)

TRANSFORMER_ENCODER_PUBLIC_MODULES: Final[tuple[str, ...]] = (
    "schemas",
    "sequence_layout",
    "input_adapter",
    "positional_encoding",
    "masking",
    "multihead_self_attention",
    "feed_forward",
    "transformer_block",
    "transformer_encoder",
    "diagnostics",
)

TRANSFORMER_ENCODER_PRIVATE_MODULES: Final[tuple[str, ...]] = (
    "_provenance",
)


# =============================================================================
# Public package surface
# =============================================================================


_PACKAGE_IDENTITY_EXPORTS: Final[tuple[str, ...]] = (
    "TRANSFORMER_ENCODER_PACKAGE_VERSION",
    "TRANSFORMER_ENCODER_PUBLIC_API_POLICY",
    "TRANSFORMER_ENCODER_PRIVATE_API_POLICY",
    "TRANSFORMER_ENCODER_IMPORT_SIDE_EFFECT_POLICY",
    "TRANSFORMER_ENCODER_PUBLIC_MODULES",
    "TRANSFORMER_ENCODER_PRIVATE_MODULES",
)

_PUBLIC_MODULE_EXPORTS: Final[tuple[str, ...]] = (
    "schemas",
    "sequence_layout",
    "input_adapter",
    "positional_encoding",
    "masking",
    "multihead_self_attention",
    "feed_forward",
    "transformer_block",
    "transformer_encoder",
    "diagnostics",
)

_SUBMODULE_DECLARED_EXPORTS: Final[tuple[str, ...]] = (
    *schemas.__all__,
    *sequence_layout.__all__,
    *input_adapter.__all__,
    *positional_encoding.__all__,
    *masking.__all__,
    *multihead_self_attention.__all__,
    *feed_forward.__all__,
    *transformer_block.__all__,
    *transformer_encoder.__all__,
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


if len(
    __all__
) != len(
    set(
        __all__
    )
):
    duplicates = tuple(
        name
        for name in __all__
        if __all__.count(
            name
        ) > 1
    )
    raise RuntimeError(
        "Transformer encoder package exports contain duplicate names: "
        f"{tuple(dict.fromkeys(duplicates))}."
    )


for _public_name in __all__:
    if _public_name.startswith(
        "_"
    ):
        raise RuntimeError(
            "Transformer encoder package cannot publicly export private "
            f"name {_public_name!r}."
        )

    if _public_name not in globals():
        raise RuntimeError(
            "Transformer encoder package declares a missing public export: "
            f"{_public_name!r}."
        )


for _private_name in (
    "_CanonicalTransformerBatch",
    "build_transformer_architecture_provenance",
    "build_transformer_computation_provenance",
    "build_parameter_snapshot_provenance",
    "validate_parameter_snapshot_provenance",
    "validate_transformer_module_source_compatibility",
):
    if _private_name in __all__:
        raise RuntimeError(
            "Transformer encoder package leaked a private implementation "
            f"symbol: {_private_name!r}."
        )


del _public_name
del _private_name
