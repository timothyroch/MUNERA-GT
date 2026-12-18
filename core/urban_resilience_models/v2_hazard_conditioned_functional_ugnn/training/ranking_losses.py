"""Deterministic within-month ranking and V2.1 composite objectives."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class CompositeRankingLossConfig:
    calibration_weight: float = 0.50
    pairwise_weight: float = 0.35
    month_weight: float = 0.15
    huber_delta: float = 1.0
    max_pairs_per_month: int = 4096
    difference_weight_cap: float | None = 10.0
    random_seed: int = 42

    def validate(self) -> None:
        weights = (self.calibration_weight, self.pairwise_weight, self.month_weight)
        if any(weight < 0.0 for weight in weights):
            raise ValueError("Loss weights must be nonnegative.")
        if sum(weights) <= 0.0:
            raise ValueError("At least one loss weight must be positive.")
        if self.huber_delta <= 0.0:
            raise ValueError("huber_delta must be positive.")
        if self.max_pairs_per_month <= 0:
            raise ValueError("max_pairs_per_month must be positive.")
        if self.difference_weight_cap is not None and self.difference_weight_cap <= 0:
            raise ValueError("difference_weight_cap must be positive or None.")


@dataclass(slots=True)
class CompositeRankingLoss:
    total: torch.Tensor
    log_count_calibration: torch.Tensor
    within_month_ranking: torch.Tensor
    month_level: torch.Tensor
    sampled_pair_count: int


def _flatten_supervision(
    score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if score.shape != target.shape or target.shape != mask.shape:
        raise ValueError("score, target, and mask must share one shape.")
    if score.ndim == 2:
        if int(score.shape[1]) != 1:
            raise ValueError("The V2.1 ranking loss currently supports one target.")
        score, target, mask = score[:, 0], target[:, 0], mask[:, 0]
    if score.ndim != 1 or mask.dtype != torch.bool:
        raise ValueError("Inputs must be rank one (or [N, 1]) with Boolean mask.")
    return score, target, mask


def pairwise_logistic_ranking_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    group_index: torch.Tensor,
    *,
    max_pairs_per_group: int = 4096,
    difference_weight_cap: float | None = None,
    random_seed: int = 42,
    sampling_step: int = 0,
) -> tuple[torch.Tensor, int]:
    """Sample unequal-target pairs strictly within each declared group."""

    score, target, mask = _flatten_supervision(score, target, mask)
    if group_index.shape != score.shape or group_index.dtype != torch.long:
        raise ValueError("group_index must be a torch.long vector aligned with nodes.")
    if max_pairs_per_group <= 0:
        raise ValueError("max_pairs_per_group must be positive.")

    losses: list[torch.Tensor] = []
    pair_count = 0
    group_ids = torch.unique(group_index[mask], sorted=True)
    for group_id in group_ids.detach().cpu().tolist():
        selected = torch.nonzero(
            mask & (group_index == int(group_id)), as_tuple=False
        ).flatten()
        if selected.numel() < 2:
            continue
        node_count = int(selected.numel())
        possible_pair_count = node_count * (node_count - 1) // 2
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            int(random_seed) + 1_000_003 * int(sampling_step) + 97 * int(group_id)
        )
        if possible_pair_count <= max_pairs_per_group:
            pairs = torch.triu_indices(
                node_count,
                node_count,
                offset=1,
                device=score.device,
            )
            left = selected[pairs[0]]
            right = selected[pairs[1]]
            differences = target[left] - target[right]
            unequal = differences != 0
            left, right, differences = (
                left[unequal],
                right[unequal],
                differences[unequal],
            )
        else:
            # Draw before materializing the O(nodes^2) upper triangle.  The
            # previous implementation built every pair and only then applied
            # the cap, making the configured memory bound ineffective.
            target_cpu = target[selected].detach().cpu()
            sampled_keys = torch.empty(0, dtype=torch.long)
            for _ in range(8):
                remaining = max_pairs_per_group - int(sampled_keys.numel())
                if remaining <= 0:
                    break
                candidate_count = min(
                    max(remaining * 8, 256),
                    max(possible_pair_count * 2, 256),
                )
                endpoints = torch.randint(
                    node_count,
                    (candidate_count, 2),
                    generator=generator,
                    device="cpu",
                )
                low = endpoints.min(dim=1).values
                high = endpoints.max(dim=1).values
                valid = (low != high) & (target_cpu[low] != target_cpu[high])
                keys = torch.unique(low[valid] * node_count + high[valid])
                if sampled_keys.numel():
                    keys = torch.unique(torch.cat((sampled_keys, keys)))
                if int(keys.numel()) > max_pairs_per_group:
                    choice = torch.randperm(
                        int(keys.numel()), generator=generator
                    )[:max_pairs_per_group]
                    keys = keys[choice]
                sampled_keys = keys
            pair_low = torch.div(
                sampled_keys, node_count, rounding_mode="floor"
            ).to(device=score.device)
            pair_high = (sampled_keys % node_count).to(device=score.device)
            left = selected[pair_low]
            right = selected[pair_high]
            differences = target[left] - target[right]

        if left.numel() == 0:
            continue

        signed_margin = differences.sign() * (score[left] - score[right])
        group_loss = F.softplus(-signed_margin)
        if difference_weight_cap is not None:
            weights = differences.abs().clamp(max=difference_weight_cap)
            weights = weights / float(difference_weight_cap)
            group_loss = group_loss * weights
        losses.append(group_loss)
        pair_count += int(group_loss.numel())

    if not losses:
        # Differentiable zero, including all-zero/equal-target months.
        return score.sum() * 0.0, 0
    return torch.cat(losses).mean(), pair_count


def _graph_sums(
    values: torch.Tensor,
    mask: torch.Tensor,
    graph_index: torch.Tensor,
    graph_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    totals = values.new_zeros(graph_count)
    totals.index_add_(0, graph_index, torch.where(mask, values, values.new_zeros(())))
    present = torch.zeros(graph_count, dtype=torch.bool, device=values.device)
    present.index_fill_(0, torch.unique(graph_index[mask]), True)
    return totals, present


def composite_temporal_ranking_loss(
    prediction: torch.Tensor,
    ranking_score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    node_batch_index: torch.Tensor,
    *,
    config: CompositeRankingLossConfig,
    sampling_step: int = 0,
) -> CompositeRankingLoss:
    """Log-count calibration + within-month rank + month-demand objective."""

    config.validate()
    if ranking_score.shape != prediction.shape:
        raise ValueError("ranking_score must match prediction shape.")
    prediction, target, mask = _flatten_supervision(prediction, target, mask)
    if ranking_score.ndim == 2:
        ranking_score = ranking_score[:, 0]
    if node_batch_index.shape != prediction.shape:
        raise ValueError("node_batch_index must align with predictions.")
    selected_prediction = prediction[mask].clamp_min(0.0)
    selected_target = target[mask].clamp_min(0.0)
    if selected_prediction.numel() == 0:
        raise ValueError("Composite loss requires at least one supervised node.")
    calibration = F.huber_loss(
        torch.log1p(selected_prediction),
        torch.log1p(selected_target),
        delta=config.huber_delta,
    )
    pairwise, pair_count = pairwise_logistic_ranking_loss(
        ranking_score,
        target,
        mask,
        node_batch_index,
        max_pairs_per_group=config.max_pairs_per_month,
        difference_weight_cap=config.difference_weight_cap,
        random_seed=config.random_seed,
        sampling_step=sampling_step,
    )

    graph_count = int(node_batch_index.max().item()) + 1
    predicted_total, graph_mask = _graph_sums(
        prediction.clamp_min(0.0), mask, node_batch_index, graph_count
    )
    target_total, _ = _graph_sums(
        target.clamp_min(0.0), mask, node_batch_index, graph_count
    )
    month_calibration = F.huber_loss(
        torch.log1p(predicted_total[graph_mask]),
        torch.log1p(target_total[graph_mask]),
        delta=config.huber_delta,
    )
    month_group = torch.zeros(graph_count, dtype=torch.long, device=prediction.device)
    month_ranking, _ = pairwise_logistic_ranking_loss(
        torch.log1p(predicted_total),
        torch.log1p(target_total),
        graph_mask,
        month_group,
        max_pairs_per_group=max(graph_count * graph_count, 1),
        difference_weight_cap=None,
        random_seed=config.random_seed,
        sampling_step=sampling_step,
    )
    if graph_count > 1 and bool((target_total[graph_mask].max() != target_total[graph_mask].min()).item()):
        month_level = 0.5 * (month_calibration + month_ranking)
    else:
        month_level = month_calibration

    total = (
        config.calibration_weight * calibration
        + config.pairwise_weight * pairwise
        + config.month_weight * month_level
    )
    if not bool(torch.isfinite(total).item()):
        raise FloatingPointError("Composite temporal-ranking loss is nonfinite.")
    return CompositeRankingLoss(
        total=total,
        log_count_calibration=calibration,
        within_month_ranking=pairwise,
        month_level=month_level,
        sampled_pair_count=pair_count,
    )


__all__ = (
    "CompositeRankingLoss",
    "CompositeRankingLossConfig",
    "composite_temporal_ranking_loss",
    "pairwise_logistic_ranking_loss",
)
