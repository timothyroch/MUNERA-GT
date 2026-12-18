"""Versioned operational registry for the Stage04 lag-1 graph extension.

The canonical V2 ontology already defines ``temporal_memory`` (stable ID 300)
as a directed, as-of-origin, lagged same-unit relation with a required
``edge_lag`` attribute.  The frozen V2.0 registry deliberately marks that
relation as a target capability.  This module promotes it only inside the
explicit V2.1 temporal graph-pack extension, leaving the default registry and
all frozen-v0 fingerprints unchanged.

``temporal_self_lag_1`` is the concrete edge-construction subtype recorded in
the artifact.  Its compiled semantic relation remains ``temporal_memory`` with
``edge_lag == 1``; this avoids inventing a second ontology identity for every
possible lag while still giving lag-1 an exact auditable data contract.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Final, Sequence

from ..constants import (
    IMPLEMENTATION_STATE_IMPLEMENTED,
    REL_SPATIAL_ADJACENCY,
    REL_TEMPORAL_MEMORY,
)
from .relation_registry import (
    DEFAULT_RELATION_REGISTRY,
    HierarchyCompilationPolicy,
    RelationCapability,
    RelationRegistry,
)
from .relation_types import RelationExplanationPolicy


TEMPORAL_GRAPH_EXTENSION_PROFILE: Final[str] = (
    "v2_pluvial_drainage_graph_v1_temporal"
)
TEMPORAL_GRAPH_EXTENSION_SCHEMA_VERSION: Final[str] = "1.0"
TEMPORAL_SELF_LAG_1_EDGE_KIND: Final[str] = "temporal_self_lag_1"
TEMPORAL_LAG_1_MONTHS: Final[int] = 1

TEMPORAL_RELATION_VARIANTS: Final[tuple[str, ...]] = (
    "temporal_lag1",
    "spatial_temporal_lag1",
    "random_placebo_temporal_lag1",
)
PRESERVED_V0_RELATION_VARIANTS: Final[tuple[str, ...]] = (
    "no_edge",
    "random_placebo",
    "centroid_knn",
    "spatial_adjacency",
)
ALL_TEMPORAL_EXTENSION_VARIANTS: Final[tuple[str, ...]] = (
    *PRESERVED_V0_RELATION_VARIANTS,
    *TEMPORAL_RELATION_VARIANTS,
)


def build_temporal_extension_registry() -> RelationRegistry:
    """Return a registry with only temporal-memory capability promoted.

    Every semantic entry is byte-for-byte the canonical entry.  Only the
    operational capability attached to ``temporal_memory`` differs, and the
    custom registry name makes that distinction explicit in checkpoints.
    """

    temporal = DEFAULT_RELATION_REGISTRY.get_entry_by_name(
        REL_TEMPORAL_MEMORY
    )
    enabled_temporal = replace(
        temporal,
        capability=RelationCapability(
            implementation_state=IMPLEMENTATION_STATE_IMPLEMENTED,
            message_passing_allowed=True,
            training_allowed=True,
            explanation_policy=RelationExplanationPolicy.ALLOWED,
        ),
    )
    entries = tuple(
        enabled_temporal if entry.name == REL_TEMPORAL_MEMORY else entry
        for entry in DEFAULT_RELATION_REGISTRY.entries
    )
    return RelationRegistry(
        entries=entries,
        registry_name="v2_stage04_temporal_graph_extension_registry",
        description=(
            "Canonical V2 relation registry with temporal_memory promoted "
            "only for the versioned Stage04 lag-1 graph extension."
        ),
        registry_version=DEFAULT_RELATION_REGISTRY.registry_version,
    )


def compiled_temporal_extension_registry(
    relation_names: Sequence[str],
):
    """Compile a deterministic training registry for an extension variant."""

    names = tuple(str(value) for value in relation_names)
    if REL_TEMPORAL_MEMORY not in names:
        raise ValueError(
            "A temporal extension registry must include temporal_memory."
        )
    allowed = {REL_SPATIAL_ADJACENCY, REL_TEMPORAL_MEMORY, "random_placebo"}
    unknown = sorted(set(names) - allowed)
    if unknown:
        raise ValueError(f"Unsupported temporal extension relations: {unknown}.")
    return build_temporal_extension_registry().compile_for_training(
        names,
        allow_control_relations="random_placebo" in names,
        hierarchy_policy=HierarchyCompilationPolicy.REJECT_OVERLAP,
    )


__all__ = (
    "ALL_TEMPORAL_EXTENSION_VARIANTS",
    "PRESERVED_V0_RELATION_VARIANTS",
    "TEMPORAL_GRAPH_EXTENSION_PROFILE",
    "TEMPORAL_GRAPH_EXTENSION_SCHEMA_VERSION",
    "TEMPORAL_LAG_1_MONTHS",
    "TEMPORAL_RELATION_VARIANTS",
    "TEMPORAL_SELF_LAG_1_EDGE_KIND",
    "build_temporal_extension_registry",
    "compiled_temporal_extension_registry",
)
