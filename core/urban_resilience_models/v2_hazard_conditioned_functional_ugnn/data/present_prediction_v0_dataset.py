"""Dataset and deterministic packed-collation helpers for Stage 03c."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader, Dataset


TOPOLOGY_VARIANTS = (
    "no_edge",
    "random_placebo",
    "centroid_knn",
    "spatial_adjacency",
)


class PresentPredictionV0GraphMonthDataset(Dataset[int]):
    """A lightweight index dataset over frozen graph-month samples."""

    def __init__(
        self,
        adapter: Any,
        *,
        split: str | None = None,
        model_eligible_only: bool = True,
    ) -> None:
        frame = adapter.graph_index
        mask = torch.ones(len(frame), dtype=torch.bool)
        if model_eligible_only:
            mask &= torch.as_tensor(
                frame["model_eligible"].to_numpy(dtype=bool, copy=True)
            )
        if split is not None:
            mask &= torch.as_tensor(
                (frame["temporal_split"].astype(str) == split).to_numpy(
                    dtype=bool,
                    copy=True,
                )
            )
        self.graph_indices = tuple(
            int(value)
            for value in frame.loc[mask.numpy(), "graph_index"].tolist()
        )
        if not self.graph_indices:
            raise ValueError(
                "No graph-month samples satisfy the requested dataset filters."
            )
        self.split = split
        self.model_eligible_only = model_eligible_only

    def __len__(self) -> int:
        return len(self.graph_indices)

    def __getitem__(self, index: int) -> int:
        return self.graph_indices[index]


@dataclass(slots=True)
class PresentPredictionV0Collator:
    adapter: Any
    relation_variant: str
    hazard_embedding: torch.nn.Module
    hazard_query_encoder: torch.nn.Module
    require_model_eligible: bool = True
    include_targets: bool = True

    def __post_init__(self) -> None:
        if self.relation_variant not in TOPOLOGY_VARIANTS:
            raise ValueError(
                f"Unknown relation_variant {self.relation_variant!r}."
            )

    def __call__(self, graph_indices: Sequence[int]) -> Any:
        return self.adapter.build_complete_model_inputs(
            tuple(int(value) for value in graph_indices),
            relation_variant=self.relation_variant,
            hazard_embedding=self.hazard_embedding,
            hazard_query_encoder=self.hazard_query_encoder,
            require_model_eligible=self.require_model_eligible,
            include_targets=self.include_targets,
        )


def build_present_prediction_v0_dataloader(
    adapter: Any,
    *,
    relation_variant: str,
    hazard_embedding: torch.nn.Module,
    hazard_query_encoder: torch.nn.Module,
    split: str,
    graph_months_per_batch: int,
    shuffle: bool,
    random_seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    if graph_months_per_batch <= 0:
        raise ValueError("graph_months_per_batch must be strictly positive.")
    if num_workers != 0:
        raise ValueError(
            "The live adapter collator currently requires num_workers=0 so "
            "model-owned hazard modules remain in the parent process."
        )
    dataset = PresentPredictionV0GraphMonthDataset(
        adapter,
        split=split,
        model_eligible_only=True,
    )
    generator = torch.Generator()
    generator.manual_seed(int(random_seed))
    return DataLoader(
        dataset,
        batch_size=graph_months_per_batch,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=PresentPredictionV0Collator(
            adapter=adapter,
            relation_variant=relation_variant,
            hazard_embedding=hazard_embedding,
            hazard_query_encoder=hazard_query_encoder,
        ),
        generator=generator,
        drop_last=False,
    )


__all__ = (
    "TOPOLOGY_VARIANTS",
    "PresentPredictionV0GraphMonthDataset",
    "PresentPredictionV0Collator",
    "build_present_prediction_v0_dataloader",
)
