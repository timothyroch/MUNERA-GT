"""Rank-only objective for the Stage 05n decoupled specialist."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .global_rank_memory import GlobalRankPairMemory


@dataclass(frozen=True, slots=True)
class DecoupledRankObjectiveWeights:
    pairwise: float = 1.0
    global_rank_correlation: float = 0.75
    within_month_rank_correlation: float = 0.50
    correction_l2: float = 0.02
    pairwise_temperature: float = 0.15


@dataclass(slots=True)
class DecoupledRankLoss:
    total: torch.Tensor
    pairwise: torch.Tensor
    global_rank_correlation: torch.Tensor
    within_month_rank_correlation: torch.Tensor
    correction_l2: torch.Tensor
    pair_accuracy: torch.Tensor


def _average_percentile_ranks_for_indices(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    result = torch.zeros(indices.numel(), device=values.device, dtype=values.dtype)
    if indices.numel() == 0:
        return result
    if indices.numel() == 1:
        result[0] = 0.5
        return result
    local_values = values.reshape(-1)[indices]
    order = torch.argsort(local_values, stable=True)
    sorted_values = local_values[order]
    sorted_ranks = torch.empty_like(sorted_values)
    begin = 0
    count = int(sorted_values.numel())
    while begin < count:
        finish = begin + 1
        while finish < count and bool(sorted_values[finish] == sorted_values[begin]):
            finish += 1
        average = 0.5 * (begin + finish - 1) / float(count - 1)
        sorted_ranks[begin:finish] = average
        begin = finish
    result[order] = sorted_ranks
    return result


def percentile_ranks(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    flat = values.detach().reshape(-1)
    valid = mask.detach().reshape(-1).to(torch.bool)
    output = torch.zeros_like(flat)
    indices = torch.nonzero(valid, as_tuple=False).reshape(-1)
    output[indices] = _average_percentile_ranks_for_indices(flat, indices)
    return output.reshape_as(values)


def within_graph_percentile_ranks(values: torch.Tensor, mask: torch.Tensor, graph_index: torch.Tensor) -> torch.Tensor:
    output = torch.zeros_like(values.reshape(-1))
    flat = values.detach().reshape(-1)
    valid = mask.detach().reshape(-1).to(torch.bool)
    graph = graph_index.detach().reshape(-1).to(torch.int64)
    for graph_id in torch.unique(graph).tolist():
        local = torch.nonzero(valid & (graph == int(graph_id)), as_tuple=False).reshape(-1)
        output[local] = _average_percentile_ranks_for_indices(flat, local)
    return output.reshape_as(values)


def _negative_correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left.reshape(-1)
    right = right.reshape(-1)
    left = left - left.mean()
    right = right - right.mean()
    denominator = left.square().sum().sqrt() * right.square().sum().sqrt()
    if float(denominator.detach().cpu().item()) <= 1.0e-12:
        return left.new_tensor(1.0)
    return -(left * right).sum() / denominator


def pairwise_rank_loss(
    score: torch.Tensor,
    memory: GlobalRankPairMemory,
    *,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = score.reshape(-1)
    difference = flat[memory.higher_index] - flat[memory.lower_index]
    loss = F.softplus(-difference / float(temperature)).mean()
    accuracy = (difference > 0.0).to(torch.float32).mean()
    return loss, accuracy


def within_month_correlation_loss(
    score: torch.Tensor,
    local_target_rank: torch.Tensor,
    mask: torch.Tensor,
    graph_index: torch.Tensor,
) -> torch.Tensor:
    score_flat = score.reshape(-1)
    rank_flat = local_target_rank.reshape(-1)
    valid = mask.reshape(-1).to(torch.bool)
    graph = graph_index.reshape(-1).to(torch.int64)
    losses: list[torch.Tensor] = []
    for graph_id in torch.unique(graph).tolist():
        local = valid & (graph == int(graph_id))
        if int(local.sum().item()) >= 2:
            losses.append(_negative_correlation(score_flat[local], rank_flat[local]))
    return torch.stack(losses).mean() if losses else score_flat.new_tensor(0.0)


def decoupled_rank_loss(
    *,
    refined_score: torch.Tensor,
    total_correction: torch.Tensor,
    target_rank: torch.Tensor,
    local_target_rank: torch.Tensor,
    mask: torch.Tensor,
    graph_index: torch.Tensor,
    pair_memory: GlobalRankPairMemory,
    weights: DecoupledRankObjectiveWeights | None = None,
) -> DecoupledRankLoss:
    weights = weights or DecoupledRankObjectiveWeights()
    valid = mask.reshape(-1).to(torch.bool)
    pairwise, accuracy = pairwise_rank_loss(
        refined_score, pair_memory, temperature=weights.pairwise_temperature
    )
    global_correlation = _negative_correlation(
        refined_score.reshape(-1)[valid], target_rank.reshape(-1)[valid]
    )
    within_correlation = within_month_correlation_loss(
        refined_score, local_target_rank, mask, graph_index
    )
    correction_l2 = total_correction.reshape(-1)[valid].square().mean()
    total = (
        weights.pairwise * pairwise
        + weights.global_rank_correlation * global_correlation
        + weights.within_month_rank_correlation * within_correlation
        + weights.correction_l2 * correction_l2
    )
    if not torch.isfinite(total):
        raise FloatingPointError("decoupled rank objective became nonfinite")
    return DecoupledRankLoss(
        total=total,
        pairwise=pairwise,
        global_rank_correlation=global_correlation,
        within_month_rank_correlation=within_correlation,
        correction_l2=correction_l2,
        pair_accuracy=accuracy,
    )
