"""
Focused export tests for the complete Phase 12 model package.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                model/
                    test_model_exports.py

Package under test:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                __init__.py

The suite freezes:

- exact package identity and policy constants;
- exact public submodule ordering;
- duplicate-free, private-free, fully resolvable ``__all__``;
- re-export of every submodule-declared public symbol;
- exact object identity for all non-colliding exports;
- explicit top-level precedence for ``COMPLETE_MODEL_STAGE_ORDER``;
- exclusion of private helpers and undeclared dependency names;
- wildcard-import equivalence with ``__all__``;
- fresh-interpreter import without parameter allocation or module execution;
- import idempotence.

The package intentionally deduplicates one declared collision:

    COMPLETE_MODEL_STAGE_ORDER

Both ``schemas`` and ``model`` declare that name. The package-level object must
be the executable top-level ``model`` definition.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model as model_package
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    diagnostics as diagnostics_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    input_validation as input_validation_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    message_passing_pipeline as message_passing_pipeline_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    model as model_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    node_state_pipeline as node_state_pipeline_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    readout as readout_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    schemas as schemas_module,
)


PACKAGE_IDENTITY_EXPORTS = (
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

PUBLIC_MODULE_EXPORTS = (
    "schemas",
    "input_validation",
    "node_state_pipeline",
    "message_passing_pipeline",
    "readout",
    "diagnostics",
    "model",
)

PUBLIC_MODULES = (
    schemas_module,
    input_validation_module,
    node_state_pipeline_module,
    message_passing_pipeline_module,
    readout_module,
    diagnostics_module,
    model_module,
)

PUBLIC_MODULE_BY_NAME = dict(
    zip(
        PUBLIC_MODULE_EXPORTS,
        PUBLIC_MODULES,
        strict=True,
    )
)

DECLARED_COLLISIONS = (
    "COMPLETE_MODEL_STAGE_ORDER",
)


# =============================================================================
# Shared helpers
# =============================================================================


def _raw_submodule_exports() -> tuple[str, ...]:
    return tuple(
        name
        for module in PUBLIC_MODULES
        for name in module.__all__
    )


def _unique_submodule_exports() -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            _raw_submodule_exports()
        )
    )


def _observed_collisions() -> tuple[str, ...]:
    raw = _raw_submodule_exports()

    return tuple(
        dict.fromkeys(
            name
            for name in raw
            if raw.count(
                name
            )
            > 1
        )
    )


def _expected_package_exports() -> tuple[str, ...]:
    return (
        *PACKAGE_IDENTITY_EXPORTS,
        *PUBLIC_MODULE_EXPORTS,
        *_unique_submodule_exports(),
    )


def _repository_root() -> Path:
    for parent in Path(
        __file__
    ).resolve().parents:
        if (
            parent
            / "urban_resilience_models"
        ).is_dir():
            return parent

    raise RuntimeError(
        "Could not locate repository root."
    )


# =============================================================================
# Package identity and public-module contract
# =============================================================================


def test_model_package_identity_and_policies_are_frozen() -> None:
    assert model_package.MODEL_PACKAGE_VERSION == "0.1"
    assert (
        model_package.MODEL_PACKAGE_PUBLIC_API_POLICY
        == "reexport_only_submodule_declared_public_symbols"
    )
    assert (
        model_package.MODEL_PACKAGE_PRIVATE_API_POLICY
        == "exclude_private_helpers_and_undeclared_dependency_symbols"
    )
    assert (
        model_package.MODEL_PACKAGE_IMPORT_SIDE_EFFECT_POLICY
        == (
            "no_model_construction_parameter_allocation_execution_run_or_"
            "diagnostics"
        )
    )
    assert (
        model_package.MODEL_PACKAGE_OUTPUT_POLICY
        == (
            "existing_prediction_output_with_optional_complete_run_and_"
            "detached_diagnostics"
        )
    )
    assert (
        model_package.MODEL_PACKAGE_EXPORT_COLLISION_POLICY
        == (
            "deduplicate_declared_names_with_later_canonical_module_import_"
            "precedence"
        )
    )


def test_model_package_public_module_list_is_exact() -> None:
    assert (
        model_package.MODEL_PACKAGE_PUBLIC_MODULES
        == PUBLIC_MODULE_EXPORTS
    )
    assert (
        model_package.MODEL_PACKAGE_PRIVATE_MODULES
        == ()
    )


def test_model_package_public_module_objects_preserve_exact_identity() -> None:
    for name, module in (
        PUBLIC_MODULE_BY_NAME.items()
    ):
        assert isinstance(
            module,
            ModuleType,
        )
        assert getattr(
            model_package,
            name,
        ) is module


@pytest.mark.parametrize(
    "module",
    PUBLIC_MODULES,
    ids=PUBLIC_MODULE_EXPORTS,
)
def test_every_public_submodule_declares_valid_all(
    module: ModuleType,
) -> None:
    exports = module.__all__

    assert isinstance(
        exports,
        tuple,
    )
    assert len(
        exports
    ) == len(
        set(
            exports
        )
    )

    for name in exports:
        assert isinstance(
            name,
            str,
        )
        assert name
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            module,
            name,
        )


# =============================================================================
# Exact package __all__ contract
# =============================================================================


def test_declared_collision_contract_is_exact() -> None:
    assert _observed_collisions() == (
        DECLARED_COLLISIONS
    )
    assert (
        model_package
        .MODEL_PACKAGE_DECLARED_EXPORT_COLLISIONS
        == DECLARED_COLLISIONS
    )


def test_raw_and_unique_submodule_export_counts_are_frozen() -> None:
    raw = _raw_submodule_exports()
    unique = _unique_submodule_exports()

    assert len(
        raw
    ) == 174
    assert len(
        unique
    ) == 173
    assert len(
        raw
    ) - len(
        unique
    ) == 1


def test_package_all_is_exact_duplicate_free_and_resolvable() -> None:
    expected = _expected_package_exports()

    assert model_package.__all__ == expected
    assert len(
        model_package.__all__
    ) == 189
    assert len(
        model_package.__all__
    ) == len(
        set(
            model_package.__all__
        )
    )

    for name in model_package.__all__:
        assert isinstance(
            name,
            str,
        )
        assert name
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            model_package,
            name,
        )


def test_package_all_sections_preserve_canonical_order() -> None:
    exports = model_package.__all__

    identity_end = len(
        PACKAGE_IDENTITY_EXPORTS
    )
    module_end = (
        identity_end
        + len(
            PUBLIC_MODULE_EXPORTS
        )
    )

    assert exports[
        :identity_end
    ] == PACKAGE_IDENTITY_EXPORTS
    assert exports[
        identity_end:module_end
    ] == PUBLIC_MODULE_EXPORTS
    assert exports[
        module_end:
    ] == _unique_submodule_exports()


def test_every_noncolliding_submodule_export_preserves_exact_identity() -> None:
    for module in PUBLIC_MODULES:
        for name in module.__all__:
            if name in DECLARED_COLLISIONS:
                continue

            assert getattr(
                model_package,
                name,
            ) is getattr(
                module,
                name,
            )


def test_collision_uses_top_level_model_precedence() -> None:
    name = "COMPLETE_MODEL_STAGE_ORDER"

    assert name in schemas_module.__all__
    assert name in model_module.__all__
    assert (
        getattr(
            model_package,
            name,
        )
        is getattr(
            model_module,
            name,
        )
    )
    assert (
        model_package.COMPLETE_MODEL_STAGE_ORDER
        == model_module.COMPLETE_MODEL_STAGE_ORDER
    )
    assert (
        model_package.COMPLETE_MODEL_STAGE_ORDER
        != schemas_module.COMPLETE_MODEL_STAGE_ORDER
    )


def test_collision_name_occurs_once_in_package_all() -> None:
    assert (
        model_package
        .__all__
        .count(
            "COMPLETE_MODEL_STAGE_ORDER"
        )
        == 1
    )


# =============================================================================
# Representative public identity paths
# =============================================================================


@pytest.mark.parametrize(
    (
        "name",
        "owner",
    ),
    (
        (
            "CompleteModelInputs",
            schemas_module,
        ),
        (
            "validate_complete_model_inputs",
            input_validation_module,
        ),
        (
            "NodeStatePipeline",
            node_state_pipeline_module,
        ),
        (
            "MessagePassingPipeline",
            message_passing_pipeline_module,
        ),
        (
            "NodeRegressionReadout",
            readout_module,
        ),
        (
            "CompleteModelDiagnosticReport",
            diagnostics_module,
        ),
        (
            "HazardConditionedFunctionalUGNN",
            model_module,
        ),
        (
            "run_complete_model_with_diagnostics",
            model_module,
        ),
    ),
)
def test_representative_package_exports_preserve_exact_identity(
    name: str,
    owner: ModuleType,
) -> None:
    assert name in owner.__all__
    assert name in model_package.__all__
    assert getattr(
        model_package,
        name,
    ) is getattr(
        owner,
        name,
    )


def test_top_level_model_aliases_remain_exact() -> None:
    assert (
        model_package.CompleteModel
        is model_package
        .HazardConditionedFunctionalUGNN
    )
    assert (
        model_package.UrbanResilienceModel
        is model_package
        .HazardConditionedFunctionalUGNN
    )
    assert (
        model_package.Model
        is model_package
        .HazardConditionedFunctionalUGNN
    )


def test_top_level_diagnostic_aliases_remain_exact() -> None:
    assert (
        model_package.ModelDiagnosticReport
        is model_package
        .CompleteModelDiagnosticReport
    )
    assert (
        model_package.ModelRunWithDiagnostics
        is model_package
        .CompleteModelRunWithDiagnostics
    )
    assert (
        model_package.build_model_diagnostic_report
        is model_package
        .build_complete_model_diagnostic_report
    )
    assert (
        model_package.diagnose_complete_model_run
        is model_package
        .build_complete_model_diagnostic_report
    )
    assert (
        model_package.attach_model_diagnostics
        is model_package
        .attach_complete_model_diagnostics
    )


# =============================================================================
# Private-helper and dependency exclusion
# =============================================================================


@pytest.mark.parametrize(
    "private_name",
    (
        "_canonical_json",
        "_fingerprint",
        "_tensor_fingerprint",
        "_require_nonempty_string",
        "_require_boolean",
        "_validate_json_value",
        "_module_floating_runtime",
        "_resolve_current_node_representation",
        "_merge_readout_metadata",
        "_prediction_config_dict",
        "_run_metadata_dict",
        "_freeze_tensor_free",
        "_tensor_as_cpu_float64",
        "_stack_summary",
        "_history_summary",
        "_fingerprint_inventory",
    ),
)
def test_package_excludes_private_helpers(
    private_name: str,
) -> None:
    assert private_name not in (
        model_package.__all__
    )


@pytest.mark.parametrize(
    "dependency_name",
    (
        "torch",
        "nn",
        "json",
        "math",
        "sha256",
        "Any",
        "Final",
        "Mapping",
        "MappingProxyType",
        "SimpleNamespace",
        "PredictionOutput",
        "RunMetadata",
        "UrbanGraphBatch",
        "FunctionalMessagePassingStack",
        "UrbanMemoryEncoder",
    ),
)
def test_package_excludes_undeclared_dependency_names(
    dependency_name: str,
) -> None:
    assert dependency_name not in (
        model_package.__all__
    )


def test_no_package_export_is_private_or_missing() -> None:
    for name in model_package.__all__:
        assert not name.startswith(
            "_"
        )
        assert getattr(
            model_package,
            name,
        ) is not None


# =============================================================================
# Wildcard import and reload behavior
# =============================================================================


def test_wildcard_import_matches_package_all_exactly() -> None:
    namespace: dict[str, Any] = {}

    exec(
        (
            "from "
            "urban_resilience_models."
            "v2_hazard_conditioned_functional_ugnn."
            "model import *"
        ),
        {},
        namespace,
    )

    imported_names = {
        name
        for name in namespace
        if not name.startswith(
            "__"
        )
    }

    assert imported_names == set(
        model_package.__all__
    )

    for name in model_package.__all__:
        assert namespace[
            name
        ] is getattr(
            model_package,
            name,
        )


def test_package_reload_preserves_public_surface_and_identity() -> None:
    exports_before = (
        model_package.__all__
    )
    class_before = (
        model_package
        .HazardConditionedFunctionalUGNN
    )
    schemas_before = (
        model_package.schemas
    )

    reloaded = importlib.reload(
        model_package
    )

    assert reloaded is model_package
    assert (
        model_package.__all__
        == exports_before
    )
    assert (
        model_package
        .HazardConditionedFunctionalUGNN
        is class_before
    )
    assert (
        model_package.schemas
        is schemas_before
    )
    assert (
        model_package.COMPLETE_MODEL_STAGE_ORDER
        is model_module.COMPLETE_MODEL_STAGE_ORDER
    )


# =============================================================================
# Fresh-interpreter import side-effect boundary
# =============================================================================


def test_package_import_has_no_parameter_allocation_or_module_execution() -> None:
    root = _repository_root()

    script = r"""
import torch

class ImportSideEffectError(RuntimeError):
    pass

def forbidden_parameter_new(*args, **kwargs):
    raise ImportSideEffectError(
        "Model package import allocated a trainable parameter."
    )

def forbidden_module_call(self, *args, **kwargs):
    raise ImportSideEffectError(
        "Model package import executed an nn.Module."
    )

torch.nn.Parameter.__new__ = staticmethod(
    forbidden_parameter_new
)
torch.nn.Module._call_impl = forbidden_module_call

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model as package

assert package.MODEL_PACKAGE_VERSION == "0.1"
assert len(package.__all__) == 189
assert len(package.__all__) == len(set(package.__all__))
assert package.MODEL_PACKAGE_DECLARED_EXPORT_COLLISIONS == (
    "COMPLETE_MODEL_STAGE_ORDER",
)
assert package.COMPLETE_MODEL_STAGE_ORDER is (
    package.model.COMPLETE_MODEL_STAGE_ORDER
)
"""

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, (
        completed.stdout
        + completed.stderr
    )


def test_fresh_import_exposes_all_seven_public_module_objects() -> None:
    root = _repository_root()

    script = r"""
import types

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model as package

expected = (
    "schemas",
    "input_validation",
    "node_state_pipeline",
    "message_passing_pipeline",
    "readout",
    "diagnostics",
    "model",
)

assert package.MODEL_PACKAGE_PUBLIC_MODULES == expected

for name in expected:
    module = getattr(package, name)
    assert isinstance(module, types.ModuleType)
    assert hasattr(module, "__all__")
"""

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, (
        completed.stdout
        + completed.stderr
    )
