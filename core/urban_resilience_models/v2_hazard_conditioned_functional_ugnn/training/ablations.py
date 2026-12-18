"""Controlled topology-ablation specifications."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping


TOPOLOGY_VARIANTS = (
    "no_edge",
    "random_placebo",
    "centroid_knn",
    "spatial_adjacency",
)


@dataclass(frozen=True, slots=True)
class PresentPredictionExperimentSpec:
    relation_variant: str = "no_edge"
    prediction_head_type: str = "regression"
    loss_name: str = "mse"
    hidden_dim: int = 64
    history_length: int = 12
    graph_months_per_batch: int = 2
    random_seed: int = 42
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_message_passing_layers: int = 1

    def __post_init__(self) -> None:
        if self.relation_variant not in TOPOLOGY_VARIANTS:
            raise ValueError("Unknown relation_variant.")


def build_topology_ablation_matrix(
    base: PresentPredictionExperimentSpec,
) -> tuple[PresentPredictionExperimentSpec, ...]:
    matrix = tuple(
        replace(base, relation_variant=variant)
        for variant in TOPOLOGY_VARIANTS
    )
    reference = {
        key: value
        for key, value in asdict(matrix[0]).items()
        if key != "relation_variant"
    }
    for item in matrix[1:]:
        observed = {
            key: value
            for key, value in asdict(item).items()
            if key != "relation_variant"
        }
        if observed != reference:
            raise RuntimeError("Topology ablation changed a non-topology field.")
    return matrix


__all__ = (
    "TOPOLOGY_VARIANTS",
    "PresentPredictionExperimentSpec",
    "build_topology_ablation_matrix",
)
