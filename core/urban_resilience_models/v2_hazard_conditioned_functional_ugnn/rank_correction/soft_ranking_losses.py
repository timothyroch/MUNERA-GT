"""Differentiable losses for the anchored rank-correction specialist."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .deterministic_hard_pair_mining import HardPairInventory


@dataclass(frozen=True, slots=True)
class RankObjectiveWeights:
    pairwise: float = 1.0
    soft_spearman: float = 0.25
    prediction_drift: float = 0.50
    calibration: float = 0.25


@dataclass(slots=True)
class AnchoredRankLoss:
    total: torch.Tensor
    pairwise: torch.Tensor
    soft_spearman: torch.Tensor
    prediction_drift: torch.Tensor
    calibration: torch.Tensor
    corrected_pair_accuracy: torch.Tensor


def _flat(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 2 and value.shape[1] == 1:
        return value[:, 0]
    if value.ndim != 1:
        raise ValueError("Expected [N] or [N, 1].")
    return value


def pairwise_logistic_loss(
    score: torch.Tensor,
    inventory: HardPairInventory,
    *,
    temperature: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    score = _flat(score)
    higher = inventory.higher_index.to(score.device)
    lower = inventory.lower_index.to(score.device)
    weights = inventory.weight.to(score.device, score.dtype)
    margin = (score[higher] - score[lower]) / float(temperature)
    loss = (F.softplus(-margin) * weights).sum() / weights.sum().clamp_min(1.0)
    accuracy = (margin > 0).to(score.dtype).mean()
    return loss, accuracy


def _soft_rank(values: torch.Tensor, temperature: float) -> torch.Tensor:
    differences = (values[None, :] - values[:, None]) / float(temperature)
    return 1.0 + torch.sigmoid(differences).sum(dim=1) - 0.5


def _negative_correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left - left.mean()
    right = right - right.mean()
    denominator = left.square().sum().sqrt() * right.square().sum().sqrt()
    correlation = (left * right).sum() / denominator.clamp_min(1.0e-8)
    return 1.0 - correlation


def soft_spearman_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    graph_index: torch.Tensor,
    *,
    temperature: float = 0.20,
    global_weight: float = 0.50,
) -> torch.Tensor:
    score = _flat(score)
    target = _flat(target)
    mask = _flat(mask).to(torch.bool)
    graph_index = _flat(graph_index).to(torch.int64)
    valid = mask & torch.isfinite(score) & torch.isfinite(target)
    score = score[valid]; target = target[valid]; graph_index = graph_index[valid]
    if score.numel() < 3:
        raise ValueError("Soft Spearman requires at least three valid observations.")
    global_loss = _negative_correlation(
        _soft_rank(score, temperature), _soft_rank(target, temperature)
    )
    local_losses = []
    for graph_id in torch.unique(graph_index, sorted=True):
        local = graph_index == graph_id
        if int(local.sum()) >= 3:
            local_losses.append(_negative_correlation(
                _soft_rank(score[local], temperature),
                _soft_rank(target[local], temperature),
            ))
    local_loss = torch.stack(local_losses).mean() if local_losses else global_loss
    return float(global_weight) * global_loss + (1.0 - float(global_weight)) * local_loss


def anchored_rank_correction_loss(
    *,
    corrected_prediction: torch.Tensor,
    corrected_ranking_score: torch.Tensor,
    anchor_prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    graph_index: torch.Tensor,
    pair_inventory: HardPairInventory,
    weights: RankObjectiveWeights | None = None,
) -> AnchoredRankLoss:
    weights = weights or RankObjectiveWeights()
    pairwise, pair_accuracy = pairwise_logistic_loss(corrected_ranking_score, pair_inventory)
    spearman = soft_spearman_loss(
        corrected_ranking_score, target, mask, graph_index
    )
    valid = _flat(mask).to(torch.bool)
    corrected = _flat(corrected_prediction)[valid]
    anchor = _flat(anchor_prediction)[valid]
    target_flat = _flat(target)[valid]
    drift = torch.mean((corrected - anchor).square())
    calibration = F.smooth_l1_loss(
        torch.log1p(corrected.clamp_min(0.0)),
        torch.log1p(target_flat.clamp_min(0.0)),
    )
    total = (
        float(weights.pairwise) * pairwise
        + float(weights.soft_spearman) * spearman
        + float(weights.prediction_drift) * drift
        + float(weights.calibration) * calibration
    )
    return AnchoredRankLoss(
        total=total,
        pairwise=pairwise,
        soft_spearman=spearman,
        prediction_drift=drift,
        calibration=calibration,
        corrected_pair_accuracy=pair_accuracy,
    )
