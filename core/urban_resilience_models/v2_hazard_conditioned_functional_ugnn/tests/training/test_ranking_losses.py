from __future__ import annotations

import torch
import pytest
from torch.nn import functional as F

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.ranking_losses import (
    CompositeRankingLossConfig,
    composite_temporal_ranking_loss,
    pairwise_logistic_ranking_loss,
)


def test_pairwise_ranking_loss_decreases_when_ordering_improves() -> None:
    target = torch.tensor([0.0, 1.0, 2.0, 3.0])
    mask = torch.ones(4, dtype=torch.bool)
    group = torch.zeros(4, dtype=torch.long)
    bad, _ = pairwise_logistic_ranking_loss(
        target.flip(0), target, mask, group, difference_weight_cap=None
    )
    good, _ = pairwise_logistic_ranking_loss(
        target * 2.0, target, mask, group, difference_weight_cap=None
    )
    assert good < bad


def test_equal_target_pairs_are_ignored() -> None:
    score = torch.tensor([100.0, -100.0], requires_grad=True)
    target = torch.tensor([2.0, 2.0])
    loss, count = pairwise_logistic_ranking_loss(
        score,
        target,
        torch.ones(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.long),
    )
    assert count == 0
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(score.grad, torch.zeros_like(score))


def test_composite_loss_is_finite_for_all_zero_months_and_deterministic() -> None:
    prediction = torch.zeros((6, 1), requires_grad=True)
    target = torch.zeros((6, 1))
    mask = torch.ones((6, 1), dtype=torch.bool)
    groups = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    config = CompositeRankingLossConfig(random_seed=17, max_pairs_per_month=2)
    first = composite_temporal_ranking_loss(
        prediction, prediction, target, mask, groups, config=config
    )
    second = composite_temporal_ranking_loss(
        prediction, prediction, target, mask, groups, config=config
    )
    assert torch.isfinite(first.total)
    assert first.sampled_pair_count == 0
    assert first.total.item() == second.total.item()


def test_capped_sampler_does_not_materialize_the_quadratic_pair_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_quadratic_table(*args, **kwargs):
        raise AssertionError("quadratic pair table was materialized")

    monkeypatch.setattr(torch, "triu_indices", forbidden_quadratic_table)
    target = torch.arange(500, dtype=torch.float32)
    score = target.clone().requires_grad_(True)
    mask = torch.ones(500, dtype=torch.bool)
    groups = torch.zeros(500, dtype=torch.long)

    first, first_count = pairwise_logistic_ranking_loss(
        score,
        target,
        mask,
        groups,
        max_pairs_per_group=64,
        random_seed=19,
    )
    second, second_count = pairwise_logistic_ranking_loss(
        score,
        target,
        mask,
        groups,
        max_pairs_per_group=64,
        random_seed=19,
    )

    assert first_count == second_count == 64
    assert torch.equal(first, second)


def test_composite_components_match_independent_explicit_reference() -> None:
    prediction = torch.tensor([[1.0], [3.0], [2.0], [0.5], [4.0], [1.5]])
    score = torch.tensor([[0.2], [1.1], [0.7], [-0.2], [1.4], [0.4]])
    target = torch.tensor([[0.0], [4.0], [2.0], [1.0], [3.0], [1.0]])
    mask = torch.tensor([[True], [True], [True], [True], [True], [False]])
    graph = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    config = CompositeRankingLossConfig(
        calibration_weight=0.50,
        pairwise_weight=0.35,
        month_weight=0.15,
        max_pairs_per_month=100,
        difference_weight_cap=2.0,
        random_seed=11,
    )
    observed = composite_temporal_ranking_loss(
        prediction, score, target, mask, graph, config=config
    )

    selected = mask[:, 0]
    calibration = F.huber_loss(
        torch.log1p(prediction[selected, 0]), torch.log1p(target[selected, 0])
    )
    explicit_pair_losses = []
    for group_id in (0, 1):
        indices = torch.nonzero(selected & (graph == group_id)).flatten().tolist()
        for left_position, left in enumerate(indices):
            for right in indices[left_position + 1 :]:
                difference = target[left, 0] - target[right, 0]
                if difference == 0:
                    continue
                margin = difference.sign() * (score[left, 0] - score[right, 0])
                weight = difference.abs().clamp(max=2.0) / 2.0
                explicit_pair_losses.append(F.softplus(-margin) * weight)
    pairwise = torch.stack(explicit_pair_losses).mean()

    predicted_totals = torch.stack(
        [prediction[selected & (graph == group_id), 0].sum() for group_id in (0, 1)]
    )
    target_totals = torch.stack(
        [target[selected & (graph == group_id), 0].sum() for group_id in (0, 1)]
    )
    month_calibration = F.huber_loss(
        torch.log1p(predicted_totals), torch.log1p(target_totals)
    )
    difference = torch.log1p(target_totals[0]) - torch.log1p(target_totals[1])
    month_margin = difference.sign() * (
        torch.log1p(predicted_totals[0]) - torch.log1p(predicted_totals[1])
    )
    month_ranking = F.softplus(-month_margin)
    month = 0.5 * (month_calibration + month_ranking)
    total = 0.50 * calibration + 0.35 * pairwise + 0.15 * month

    assert observed.sampled_pair_count == len(explicit_pair_losses)
    assert torch.allclose(observed.log_count_calibration, calibration, atol=1e-7)
    assert torch.allclose(observed.within_month_ranking, pairwise, atol=1e-7)
    assert torch.allclose(observed.month_level, month, atol=1e-7)
    assert torch.allclose(observed.total, total, atol=1e-7)
