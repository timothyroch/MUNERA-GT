"""
Public package surface for the complete Phase 12 model assembly.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                __init__.py

The package exposes the complete model path:

    CompleteModelInputs
        -> input validation
        -> NodeStatePipeline
        -> MessagePassingPipeline
        -> NodeRegressionReadout
        -> CompleteModelRun
        -> optional detached model diagnostics

Public surface
--------------
The package re-exports the validated public APIs declared by:

- ``schemas``;
- ``input_validation``;
- ``node_state_pipeline``;
- ``message_passing_pipeline``;
- ``readout``;
- ``diagnostics``;
- ``model``.

The shared public prediction boundary remains the repository-level
``PredictionOutput`` returned by the top-level model. Rich execution returns
``CompleteModelRun``. Optional diagnostics wrap an already completed run
without re-executing any numerical stage.

Private boundary
----------------
Only names declared in each submodule's ``__all__`` are re-exported. Private
helpers, imported dependency names, implementation-local validators, and
underscore-prefixed symbols remain private.

One declared name is intentionally shared:

    COMPLETE_MODEL_STAGE_ORDER

Both ``schemas`` and ``model`` declare it. The package exports that name once.
Because ``model`` is imported after ``schemas``, the top-level executable-model
definition is the package-level value.

Import side effects
-------------------
Importing this package constructs no model, allocates no trainable parameter,
executes no memory, fusion, message-passing, readout, or diagnostic operation,
and creates no run object.
"""

from __future__ import annotations

from typing import Final

from . import diagnostics as diagnostics
from . import input_validation as input_validation
from . import message_passing_pipeline as message_passing_pipeline
from . import model as model
from . import node_state_pipeline as node_state_pipeline
from . import readout as readout
from . import schemas as schemas

from .schemas import *
from .input_validation import *
from .node_state_pipeline import *
from .message_passing_pipeline import *
from .readout import *
from .diagnostics import *
from .model import *


# =============================================================================
# Package identity and frozen export policies
# =============================================================================


MODEL_PACKAGE_VERSION: Final[str] = "0.1"

MODEL_PACKAGE_PUBLIC_API_POLICY: Final[str] = (
    "reexport_only_submodule_declared_public_symbols"
)

MODEL_PACKAGE_PRIVATE_API_POLICY: Final[str] = (
    "exclude_private_helpers_and_undeclared_dependency_symbols"
)

MODEL_PACKAGE_IMPORT_SIDE_EFFECT_POLICY: Final[str] = (
    "no_model_construction_parameter_allocation_execution_run_or_diagnostics"
)

MODEL_PACKAGE_OUTPUT_POLICY: Final[str] = (
    "existing_prediction_output_with_optional_complete_run_and_detached_"
    "diagnostics"
)

MODEL_PACKAGE_EXPORT_COLLISION_POLICY: Final[str] = (
    "deduplicate_declared_names_with_later_canonical_module_import_precedence"
)

MODEL_PACKAGE_PUBLIC_MODULES: Final[
    tuple[str, ...]
] = (
    "schemas",
    "input_validation",
    "node_state_pipeline",
    "message_passing_pipeline",
    "readout",
    "diagnostics",
    "model",
)

MODEL_PACKAGE_PRIVATE_MODULES: Final[
    tuple[str, ...]
] = ()

MODEL_PACKAGE_DECLARED_EXPORT_COLLISIONS: Final[
    tuple[str, ...]
] = (
    "COMPLETE_MODEL_STAGE_ORDER",
)


# =============================================================================
# Public package surface
# =============================================================================


_PACKAGE_IDENTITY_EXPORTS: Final[
    tuple[str, ...]
] = (
    "MODEL_PACKAGE_VERSION",
    "MODEL_PACKAGE_PUBLIC_API_POLICY",
    "MODEL_PACKAGE_PRIVATE_API_POLICY",
    "MODEL_PACKAGE_IMPORT_SIDE_EFFECT_POLICY",
    "MODEL_PACKAGE_OUTPUT_POLICY",
    "MODEL_PACKAGE_EXPORT_COLLISION_POLICY",
    "MODEL_PACKAGE_PUBLIC_MODULES",
    "MODEL_PACKAGE_PRIVATE_MODULES",
    "MODEL_PACKAGE_DECLARED_EXPORT_COLLISIONS",
)

_PUBLIC_MODULE_EXPORTS: Final[
    tuple[str, ...]
] = (
    "schemas",
    "input_validation",
    "node_state_pipeline",
    "message_passing_pipeline",
    "readout",
    "diagnostics",
    "model",
)

_RAW_SUBMODULE_DECLARED_EXPORTS: Final[
    tuple[str, ...]
] = (
    *schemas.__all__,
    *input_validation.__all__,
    *node_state_pipeline.__all__,
    *message_passing_pipeline.__all__,
    *readout.__all__,
    *diagnostics.__all__,
    *model.__all__,
)

_SUBMODULE_DECLARED_EXPORTS: Final[
    tuple[str, ...]
] = tuple(
    dict.fromkeys(
        _RAW_SUBMODULE_DECLARED_EXPORTS
    )
)

__all__: tuple[str, ...] = (
    *_PACKAGE_IDENTITY_EXPORTS,
    *_PUBLIC_MODULE_EXPORTS,
    *_SUBMODULE_DECLARED_EXPORTS,
)


# =============================================================================
# Import-time public-surface invariants
# =============================================================================


_observed_collisions = tuple(
    dict.fromkeys(
        name
        for name in (
            _RAW_SUBMODULE_DECLARED_EXPORTS
        )
        if (
            _RAW_SUBMODULE_DECLARED_EXPORTS
            .count(
                name
            )
            > 1
        )
    )
)

if _observed_collisions != (
    MODEL_PACKAGE_DECLARED_EXPORT_COLLISIONS
):
    raise RuntimeError(
        "Model package declared-export collisions differ from the frozen "
        "collision contract. "
        f"Observed {_observed_collisions}, expected "
        f"{MODEL_PACKAGE_DECLARED_EXPORT_COLLISIONS}."
    )


if COMPLETE_MODEL_STAGE_ORDER is not (
    model.COMPLETE_MODEL_STAGE_ORDER
):
    raise RuntimeError(
        "Model package collision precedence must preserve the top-level "
        "model.COMPLETE_MODEL_STAGE_ORDER object."
    )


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
        )
        > 1
    )
    raise RuntimeError(
        "Model package exports contain duplicate names: "
        f"{tuple(dict.fromkeys(duplicates))}."
    )


for _public_name in __all__:
    if _public_name.startswith(
        "_"
    ):
        raise RuntimeError(
            "Model package cannot publicly export private name "
            f"{_public_name!r}."
        )

    if _public_name not in globals():
        raise RuntimeError(
            "Model package declares a missing public export: "
            f"{_public_name!r}."
        )


for _module_name in (
    MODEL_PACKAGE_PUBLIC_MODULES
):
    _module = globals()[
        _module_name
    ]

    if not hasattr(
        _module,
        "__all__",
    ):
        raise RuntimeError(
            "Every public model submodule must declare __all__; "
            f"{_module_name!r} does not."
        )

    for _declared_name in (
        _module.__all__
    ):
        if _declared_name.startswith(
            "_"
        ):
            raise RuntimeError(
                f"Public submodule {_module_name!r} declared private symbol "
                f"{_declared_name!r}."
            )

        if _declared_name not in __all__:
            raise RuntimeError(
                f"Public submodule {_module_name!r} export "
                f"{_declared_name!r} is missing from the package surface."
            )

        if not hasattr(
            _module,
            _declared_name,
        ):
            raise RuntimeError(
                f"Public submodule {_module_name!r} declares missing symbol "
                f"{_declared_name!r}."
            )


for _private_name in (
    "_canonical_json",
    "_fingerprint",
    "_tensor_fingerprint",
    "_require_nonempty_string",
    "_require_boolean",
    "_validate_json_value",
    "_module_floating_runtime",
    "_resolve_current_node_representation",
    "_merge_readout_metadata",
):
    if _private_name in __all__:
        raise RuntimeError(
            "Model package leaked a private implementation symbol: "
            f"{_private_name!r}."
        )


del _public_name
del _module_name
del _module
del _declared_name
del _private_name
del _observed_collisions
