"""
Public-package export tests for the hazard package.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                hazard/
                    test_hazard_exports.py

Package under test:
    hazard/__init__.py

The suite freezes the public parent-package surface assembled from:

- ``hazard_embeddings``;
- ``hazard_query_encoder``;
- ``cross_attention``.

It verifies:

- exact ``__all__`` composition and ordering;
- duplicate-free, non-private, existing exports;
- exact identity preservation for every flattened child export;
- public submodule namespace identities;
- the deliberate ``cross_attention`` namespace collision policy;
- wildcard-import behavior;
- alias stability across the three public layers;
- private-boundary enforcement for ``scenario_encoder`` and
  cross-attention ``_provenance``;
- package reload stability;
- child-module ``__all__`` integrity;
- importability of the parent and public child module paths.

The root package intentionally exposes the complete cross-attention package as
``hazard.cross_attention``. The facade submodule remains available as
``hazard.cross_attention.cross_attention`` and is not flattened over the parent
package namespace.
"""

from __future__ import annotations

import importlib
from types import ModuleType

import pytest

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard as hazard
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention as cross_attention_package
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.cross_attention.cross_attention as cross_attention_facade_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.hazard_embeddings as hazard_embeddings_module
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.hazard_query_encoder as hazard_query_encoder_module


# =============================================================================
# Stable package paths and expected public surface
# =============================================================================


HAZARD_PACKAGE_PATH = (
    "urban_resilience_models."
    "v2_hazard_conditioned_functional_ugnn."
    "hazard"
)

HAZARD_EMBEDDINGS_PATH = (
    f"{HAZARD_PACKAGE_PATH}.hazard_embeddings"
)

HAZARD_QUERY_ENCODER_PATH = (
    f"{HAZARD_PACKAGE_PATH}.hazard_query_encoder"
)

CROSS_ATTENTION_PACKAGE_PATH = (
    f"{HAZARD_PACKAGE_PATH}.cross_attention"
)

CROSS_ATTENTION_FACADE_PATH = (
    f"{CROSS_ATTENTION_PACKAGE_PATH}.cross_attention"
)

PUBLIC_NAMESPACE_NAMES = (
    "hazard_embeddings",
    "hazard_query_encoder",
    "cross_attention",
)

EXPECTED_HAZARD_EXPORTS = (
    *PUBLIC_NAMESPACE_NAMES,
    *hazard_embeddings_module.__all__,
    *hazard_query_encoder_module.__all__,
    *(
        name
        for name in cross_attention_package.__all__
        if name != "cross_attention"
    ),
)


# =============================================================================
# Basic package identity and importability
# =============================================================================


def test_hazard_package_is_module() -> None:
    assert isinstance(
        hazard,
        ModuleType,
    )
    assert hazard.__name__ == HAZARD_PACKAGE_PATH


@pytest.mark.parametrize(
    ("path", "expected"),
    (
        (
            HAZARD_PACKAGE_PATH,
            hazard,
        ),
        (
            HAZARD_EMBEDDINGS_PATH,
            hazard_embeddings_module,
        ),
        (
            HAZARD_QUERY_ENCODER_PATH,
            hazard_query_encoder_module,
        ),
        (
            CROSS_ATTENTION_PACKAGE_PATH,
            cross_attention_package,
        ),
        (
            CROSS_ATTENTION_FACADE_PATH,
            cross_attention_facade_module,
        ),
    ),
)
def test_public_module_paths_are_importable(
    path: str,
    expected: ModuleType,
) -> None:
    observed = importlib.import_module(
        path
    )

    assert observed is expected


def test_public_namespace_attributes_are_modules() -> None:
    assert isinstance(
        hazard.hazard_embeddings,
        ModuleType,
    )
    assert isinstance(
        hazard.hazard_query_encoder,
        ModuleType,
    )
    assert isinstance(
        hazard.cross_attention,
        ModuleType,
    )


def test_public_namespace_attributes_have_exact_identity() -> None:
    assert hazard.hazard_embeddings is (
        hazard_embeddings_module
    )
    assert hazard.hazard_query_encoder is (
        hazard_query_encoder_module
    )
    assert hazard.cross_attention is (
        cross_attention_package
    )


# =============================================================================
# Exact root __all__ contract
# =============================================================================


def test_hazard_all_is_tuple() -> None:
    assert isinstance(
        hazard.__all__,
        tuple,
    )


def test_hazard_all_has_exact_expected_composition_and_order() -> None:
    assert hazard.__all__ == (
        EXPECTED_HAZARD_EXPORTS
    )


def test_hazard_all_has_expected_size() -> None:
    assert len(hazard.__all__) == 386


def test_hazard_all_starts_with_public_namespaces() -> None:
    assert hazard.__all__[:3] == (
        PUBLIC_NAMESPACE_NAMES
    )


def test_hazard_all_is_duplicate_free() -> None:
    assert len(hazard.__all__) == len(
        set(hazard.__all__)
    )


def test_hazard_all_contains_only_nonempty_strings() -> None:
    assert all(
        isinstance(name, str)
        and bool(name)
        for name in hazard.__all__
    )


def test_hazard_all_contains_no_private_names() -> None:
    assert all(
        not name.startswith("_")
        for name in hazard.__all__
    )


def test_every_declared_root_export_exists() -> None:
    missing = tuple(
        name
        for name in hazard.__all__
        if not hasattr(
            hazard,
            name,
        )
    )

    assert missing == ()


def test_root_public_names_are_visible_in_dir() -> None:
    visible = set(
        dir(hazard)
    )

    assert set(hazard.__all__) <= visible


# =============================================================================
# Child __all__ integrity
# =============================================================================


@pytest.mark.parametrize(
    "module",
    (
        hazard_embeddings_module,
        hazard_query_encoder_module,
        cross_attention_package,
    ),
)
def test_child_all_is_tuple_duplicate_free_and_public(
    module: ModuleType,
) -> None:
    assert isinstance(
        module.__all__,
        tuple,
    )
    assert module.__all__
    assert len(module.__all__) == len(
        set(module.__all__)
    )
    assert all(
        isinstance(name, str)
        and bool(name)
        and not name.startswith("_")
        for name in module.__all__
    )


@pytest.mark.parametrize(
    "module",
    (
        hazard_embeddings_module,
        hazard_query_encoder_module,
        cross_attention_package,
    ),
)
def test_every_child_export_exists(
    module: ModuleType,
) -> None:
    missing = tuple(
        name
        for name in module.__all__
        if not hasattr(
            module,
            name,
        )
    )

    assert missing == ()


def test_child_public_surfaces_are_pairwise_collision_free() -> None:
    embedding_names = set(
        hazard_embeddings_module.__all__
    )
    query_names = set(
        hazard_query_encoder_module.__all__
    )
    cross_attention_names = set(
        cross_attention_package.__all__
    )

    assert embedding_names.isdisjoint(
        query_names
    )
    assert embedding_names.isdisjoint(
        cross_attention_names
    )
    assert query_names.isdisjoint(
        cross_attention_names
    )


# =============================================================================
# Exact flattened-export identity
# =============================================================================


def test_every_hazard_embedding_export_is_flattened_by_identity() -> None:
    mismatches = tuple(
        name
        for name in hazard_embeddings_module.__all__
        if getattr(
            hazard,
            name,
        )
        is not getattr(
            hazard_embeddings_module,
            name,
        )
    )

    assert mismatches == ()


def test_every_hazard_query_export_is_flattened_by_identity() -> None:
    mismatches = tuple(
        name
        for name in hazard_query_encoder_module.__all__
        if getattr(
            hazard,
            name,
        )
        is not getattr(
            hazard_query_encoder_module,
            name,
        )
    )

    assert mismatches == ()


def test_every_resolved_cross_attention_export_is_flattened_by_identity() -> None:
    names = tuple(
        name
        for name in cross_attention_package.__all__
        if name != "cross_attention"
    )

    mismatches = tuple(
        name
        for name in names
        if getattr(
            hazard,
            name,
        )
        is not getattr(
            cross_attention_package,
            name,
        )
    )

    assert mismatches == ()


def test_flattened_groups_remain_in_declared_dependency_order() -> None:
    embedding_start = 3
    embedding_end = (
        embedding_start
        + len(
            hazard_embeddings_module.__all__
        )
    )
    query_end = (
        embedding_end
        + len(
            hazard_query_encoder_module.__all__
        )
    )

    assert hazard.__all__[
        embedding_start:embedding_end
    ] == hazard_embeddings_module.__all__

    assert hazard.__all__[
        embedding_end:query_end
    ] == hazard_query_encoder_module.__all__

    assert hazard.__all__[
        query_end:
    ] == tuple(
        name
        for name in cross_attention_package.__all__
        if name != "cross_attention"
    )


# =============================================================================
# Deliberate cross_attention namespace collision policy
# =============================================================================


def test_cross_attention_child_declares_facade_namespace() -> None:
    assert "cross_attention" in (
        cross_attention_package.__all__
    )


def test_root_cross_attention_name_denotes_complete_package() -> None:
    assert hazard.cross_attention is (
        cross_attention_package
    )
    assert hazard.cross_attention is not (
        cross_attention_facade_module
    )


def test_facade_submodule_remains_available_under_package_namespace() -> None:
    assert (
        hazard
        .cross_attention
        .cross_attention
    ) is cross_attention_facade_module


def test_parent_does_not_flatten_facade_submodule_over_package_namespace() -> None:
    assert getattr(
        hazard,
        "cross_attention",
    ) is cross_attention_package

    assert getattr(
        cross_attention_package,
        "cross_attention",
    ) is cross_attention_facade_module


def test_only_cross_attention_child_name_is_resolved_at_parent_level() -> None:
    child_names = set(
        cross_attention_package.__all__
    )
    flattened_names = set(
        hazard.__all__[3:]
    )

    assert child_names - flattened_names == {
        "cross_attention",
    }


# =============================================================================
# Wildcard import behavior
# =============================================================================


def test_wildcard_import_exposes_exact_public_surface() -> None:
    namespace: dict[str, object] = {}

    exec(
        f"from {HAZARD_PACKAGE_PATH} import *",
        namespace,
    )

    imported_names = {
        name
        for name in namespace
        if name != "__builtins__"
    }

    assert imported_names == set(
        hazard.__all__
    )


def test_wildcard_import_preserves_every_export_identity() -> None:
    namespace: dict[str, object] = {}

    exec(
        f"from {HAZARD_PACKAGE_PATH} import *",
        namespace,
    )

    mismatches = tuple(
        name
        for name in hazard.__all__
        if namespace[name]
        is not getattr(
            hazard,
            name,
        )
    )

    assert mismatches == ()


# =============================================================================
# Representative public aliases across all three layers
# =============================================================================


@pytest.mark.parametrize(
    ("name", "owner"),
    (
        (
            "HazardEmbeddingLayer",
            hazard_embeddings_module,
        ),
        (
            "HazardEmbeddingVocabulary",
            hazard_embeddings_module,
        ),
        (
            "HazardQueryEncoder",
            hazard_query_encoder_module,
        ),
        (
            "HazardQueryEncoding",
            hazard_query_encoder_module,
        ),
        (
            "HazardCrossAttention",
            cross_attention_package,
        ),
        (
            "HazardCrossAttentionMultiheadKernel",
            cross_attention_package,
        ),
        (
            "HazardMemoryFusion",
            cross_attention_package,
        ),
        (
            "HazardCrossAttentionDiagnostics",
            cross_attention_package,
        ),
        (
            "build_hazard_cross_attention",
            cross_attention_package,
        ),
        (
            "build_hazard_memory_fusion",
            cross_attention_package,
        ),
    ),
)
def test_representative_root_exports_have_exact_owner_identity(
    name: str,
    owner: ModuleType,
) -> None:
    assert getattr(
        hazard,
        name,
    ) is getattr(
        owner,
        name,
    )


def test_cross_attention_public_submodule_namespaces_are_flattened() -> None:
    for name in (
        "schemas",
        "projections",
        "masking",
        "normalization",
        "multihead",
        "output_fusion",
        "diagnostics",
    ):
        assert getattr(
            hazard,
            name,
        ) is getattr(
            cross_attention_package,
            name,
        )


# =============================================================================
# Private and placeholder boundaries
# =============================================================================


def test_scenario_encoder_placeholder_is_not_public() -> None:
    assert "scenario_encoder" not in (
        hazard.__all__
    )


def test_cross_attention_private_provenance_is_not_public() -> None:
    assert "_provenance" not in (
        cross_attention_package.__all__
    )
    assert "_provenance" not in (
        hazard.__all__
    )


def test_parent_integrity_helpers_are_private() -> None:
    assert "_EXPECTED_HAZARD_EXPORTS" not in (
        hazard.__all__
    )


def test_no_private_child_export_is_flattened() -> None:
    public = set(
        hazard.__all__
    )

    assert all(
        not name.startswith("_")
        for name in public
    )


# =============================================================================
# Reload stability and idempotence
# =============================================================================


def test_hazard_package_reload_preserves_public_surface() -> None:
    before = hazard.__all__

    reloaded = importlib.reload(
        hazard
    )

    assert reloaded is hazard
    assert reloaded.__all__ == before
    assert reloaded.__all__ == EXPECTED_HAZARD_EXPORTS


def test_hazard_package_reload_preserves_namespace_identities() -> None:
    reloaded = importlib.reload(
        hazard
    )

    assert reloaded.hazard_embeddings is (
        hazard_embeddings_module
    )
    assert reloaded.hazard_query_encoder is (
        hazard_query_encoder_module
    )
    assert reloaded.cross_attention is (
        cross_attention_package
    )


def test_hazard_package_reload_preserves_flattened_export_identities() -> None:
    reloaded = importlib.reload(
        hazard
    )

    assert reloaded.HazardEmbeddingLayer is (
        hazard_embeddings_module
        .HazardEmbeddingLayer
    )
    assert reloaded.HazardQueryEncoder is (
        hazard_query_encoder_module
        .HazardQueryEncoder
    )
    assert reloaded.HazardCrossAttention is (
        cross_attention_package
        .HazardCrossAttention
    )
    assert reloaded.HazardMemoryFusion is (
        cross_attention_package
        .HazardMemoryFusion
    )


# =============================================================================
# Internal integrity declaration
# =============================================================================


def test_internal_expected_exports_match_public_contract() -> None:
    assert isinstance(
        hazard._EXPECTED_HAZARD_EXPORTS,
        tuple,
    )
    assert hazard._EXPECTED_HAZARD_EXPORTS == (
        hazard.__all__
    )


def test_internal_expected_exports_resolve_single_namespace_collision() -> None:
    assert (
        hazard
        ._EXPECTED_HAZARD_EXPORTS
        .count(
            "cross_attention"
        )
        == 1
    )


# =============================================================================
# Package documentation contract
# =============================================================================


def test_package_docstring_documents_three_public_layers() -> None:
    docstring = hazard.__doc__

    assert isinstance(
        docstring,
        str,
    )
    assert "hazard_embeddings" in docstring
    assert "hazard_query_encoder" in docstring
    assert "cross_attention" in docstring


def test_package_docstring_documents_collision_policy() -> None:
    docstring = hazard.__doc__

    assert isinstance(
        docstring,
        str,
    )
    assert "Namespace collision policy" in docstring
    assert (
        "hazard.cross_attention.cross_attention"
        in docstring
    )


def test_package_docstring_documents_private_boundary() -> None:
    docstring = hazard.__doc__

    assert isinstance(
        docstring,
        str,
    )
    assert "scenario_encoder" in docstring
    assert "_provenance" in docstring
