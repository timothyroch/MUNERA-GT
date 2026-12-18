"""Deterministic causal-context batching for cross-month graph relations."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from typing import Any, Callable, Iterable, Iterator, Sequence

import pandas as pd
import torch


def _sha256_strings(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CausalTemporalContextPolicy:
    lag_months: int = 1
    context_depth: int = 1
    source_state: str = "pre_message_same_model_node_state"
    source_targets_allowed: bool = False
    evaluation_semantics: str = "rolling_observed_one_step"
    missing_predecessor: str = "exact_zero_temporal_message"

    def __post_init__(self) -> None:
        if self.lag_months != 1:
            raise ValueError("The v1 temporal graph extension supports only lag 1.")
        if self.context_depth != 1:
            raise ValueError(
                "The v1 temporal relation is one synchronous lag-1 layer, so "
                "context_depth must equal 1."
            )
        if self.source_targets_allowed:
            raise ValueError("Temporal graph context must never expose targets.")


@dataclass(frozen=True, slots=True)
class CausalTemporalBatchPlan:
    target_graph_indices: tuple[int, ...]
    context_graph_indices: tuple[int, ...]
    packed_graph_indices: tuple[int, ...]
    target_graph_mask: tuple[bool, ...]
    mapping_sha256: str


def build_causal_temporal_batch_plan(
    target_graph_indices: Sequence[int],
    *,
    eligible_graph_indices: Sequence[int],
    graph_index: pd.DataFrame,
    context_depth: int = 1,
) -> CausalTemporalBatchPlan:
    """Prepend only the eligible calendar context needed by one target chunk."""

    targets = tuple(int(value) for value in target_graph_indices)
    eligible = tuple(int(value) for value in eligible_graph_indices)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Target graph indices must be nonempty and unique.")
    if context_depth != 1:
        raise ValueError("The v1 temporal graph plan requires context_depth=1.")
    rows = graph_index.set_index("graph_index")
    eligible_set = set(eligible)
    if not set(targets).issubset(eligible_set):
        raise ValueError("Every target graph must be model eligible.")
    target_periods = tuple(
        pd.Period(str(rows.loc[index, "target_period_month"]), freq="M")
        for index in targets
    )
    if any(
        right.ordinal - left.ordinal != 1
        for left, right in zip(target_periods, target_periods[1:])
    ):
        raise ValueError("Target chunks must contain consecutive calendar months.")

    first = targets[0]
    context_reversed: list[int] = []
    current_period = target_periods[0]
    candidate = first - 1
    for _ in range(context_depth):
        if candidate not in eligible_set:
            break
        candidate_period = pd.Period(
            str(rows.loc[candidate, "target_period_month"]), freq="M"
        )
        if current_period.ordinal - candidate_period.ordinal != 1:
            break
        context_reversed.append(candidate)
        current_period = candidate_period
        candidate -= 1
    context = tuple(reversed(context_reversed))
    packed = (*context, *targets)
    packed_periods = [
        pd.Period(str(rows.loc[index, "target_period_month"]), freq="M")
        for index in packed
    ]
    if any(
        right.ordinal - left.ordinal != 1
        for left, right in zip(packed_periods, packed_periods[1:])
    ):
        raise ValueError("Packed temporal context is not calendar consecutive.")
    mask = tuple(index in set(targets) for index in packed)
    mapping = [
        f"{index}:{period}:{'target' if active else 'context'}"
        for index, period, active in zip(packed, packed_periods, mask, strict=True)
    ]
    return CausalTemporalBatchPlan(
        target_graph_indices=targets,
        context_graph_indices=context,
        packed_graph_indices=packed,
        target_graph_mask=mask,
        mapping_sha256=_sha256_strings(mapping),
    )


@dataclass(slots=True)
class CausalTemporalContextCollator:
    adapter: Any
    relation_variant: str
    hazard_embedding: torch.nn.Module
    hazard_query_encoder: torch.nn.Module
    eligible_graph_indices: tuple[int, ...]
    policy: CausalTemporalContextPolicy = CausalTemporalContextPolicy()

    def __call__(self, graph_indices: Sequence[int]) -> Any:
        plan = build_causal_temporal_batch_plan(
            graph_indices,
            eligible_graph_indices=self.eligible_graph_indices,
            graph_index=self.adapter.graph_index,
            context_depth=self.policy.context_depth,
        )
        inputs = self.adapter.build_complete_model_inputs(
            plan.packed_graph_indices,
            relation_variant=self.relation_variant,
            hazard_embedding=self.hazard_embedding,
            hazard_query_encoder=self.hazard_query_encoder,
            require_model_eligible=True,
            include_targets=True,
        )
        graph = inputs.source_graph
        if graph.targets is None or graph.target_mask is None:
            raise ValueError("Causal training collation requires target tensors.")
        nodes_per_graph = int(graph.num_nodes // graph.batch_size)
        if nodes_per_graph * graph.batch_size != graph.num_nodes:
            raise ValueError("Every packed temporal graph must have equal node count.")
        graph_target_mask = torch.tensor(
            plan.target_graph_mask,
            dtype=torch.bool,
            device=graph.target_mask.device,
        )
        node_target_mask = graph_target_mask.repeat_interleave(nodes_per_graph)
        target_mask = graph.target_mask & node_target_mask[:, None]
        # Target graphs need their labels for the loss, so the adapter must
        # initially build one dense target tensor.  Remove labels from context
        # rows immediately at the collation boundary: those rows may send
        # feature/state messages but can never expose their realized targets.
        targets = graph.targets.masked_fill(~node_target_mask[:, None], 0.0)
        metadata = replace(
            graph.metadata,
            extra_metadata={
                **dict(graph.metadata.extra_metadata),
                "causal_temporal_context_policy": {
                    "lag_months": self.policy.lag_months,
                    "context_depth": self.policy.context_depth,
                    "source_state": self.policy.source_state,
                    "source_targets_allowed": self.policy.source_targets_allowed,
                    "evaluation_semantics": self.policy.evaluation_semantics,
                    "missing_predecessor": self.policy.missing_predecessor,
                },
                "causal_temporal_target_graph_indices": list(
                    plan.target_graph_indices
                ),
                "causal_temporal_context_graph_indices": list(
                    plan.context_graph_indices
                ),
                "causal_temporal_target_graph_mask": graph_target_mask,
                "causal_temporal_mapping_sha256": plan.mapping_sha256,
                "source_target_tensors_consumed_by_model": False,
                "context_target_values_sanitized": True,
            },
        )
        return replace(
            inputs,
            source_graph=replace(
                graph,
                targets=targets,
                target_mask=target_mask,
                metadata=metadata,
            ),
        )


class CausalTemporalGraphLoader(Iterable[Any]):
    """Small DataLoader-compatible iterable over chronological target chunks.

    Chunk order may be randomized, but each chunk and its prepended context are
    chronological.  This prevents ordinary ``shuffle=True`` from silently
    deleting or reversing temporal edges.
    """

    def __init__(
        self,
        target_graph_indices: Sequence[int],
        *,
        graph_months_per_batch: int,
        collator: Callable[[Sequence[int]], Any],
        shuffle: bool,
        random_seed: int,
    ) -> None:
        if graph_months_per_batch <= 0:
            raise ValueError("graph_months_per_batch must be positive.")
        targets = tuple(int(value) for value in target_graph_indices)
        self.chunks = tuple(
            targets[start : start + graph_months_per_batch]
            for start in range(0, len(targets), graph_months_per_batch)
        )
        if not self.chunks:
            raise ValueError("Causal temporal loader has no target chunks.")
        self.collator = collator
        self.shuffle = bool(shuffle)
        self.generator = torch.Generator().manual_seed(int(random_seed))

    def __len__(self) -> int:
        return len(self.chunks)

    def __iter__(self) -> Iterator[Any]:
        if self.shuffle:
            order = torch.randperm(
                len(self.chunks), generator=self.generator
            ).tolist()
        else:
            order = list(range(len(self.chunks)))
        for index in order:
            yield self.collator(self.chunks[index])


def build_causal_temporal_graph_loader(
    adapter: Any,
    *,
    relation_variant: str,
    hazard_embedding: torch.nn.Module,
    hazard_query_encoder: torch.nn.Module,
    target_graph_indices: Sequence[int],
    eligible_graph_indices: Sequence[int],
    graph_months_per_batch: int,
    shuffle: bool,
    random_seed: int,
    context_depth: int = 1,
    postprocess_collator: Callable[[Callable[[Sequence[int]], Any]], Callable[[Sequence[int]], Any]] | None = None,
) -> CausalTemporalGraphLoader:
    base: Callable[[Sequence[int]], Any] = CausalTemporalContextCollator(
        adapter=adapter,
        relation_variant=relation_variant,
        hazard_embedding=hazard_embedding,
        hazard_query_encoder=hazard_query_encoder,
        eligible_graph_indices=tuple(int(value) for value in eligible_graph_indices),
        policy=CausalTemporalContextPolicy(context_depth=context_depth),
    )
    collator = postprocess_collator(base) if postprocess_collator else base
    return CausalTemporalGraphLoader(
        target_graph_indices,
        graph_months_per_batch=graph_months_per_batch,
        collator=collator,
        shuffle=shuffle,
        random_seed=random_seed,
    )


__all__ = (
    "CausalTemporalBatchPlan",
    "CausalTemporalContextCollator",
    "CausalTemporalContextPolicy",
    "CausalTemporalGraphLoader",
    "build_causal_temporal_batch_plan",
    "build_causal_temporal_graph_loader",
)
