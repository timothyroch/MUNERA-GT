from __future__ import annotations

import inspect

import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.autoregressive_features import (
    CausalAutoregressiveFeatureBuilder,
)


def test_autoregressive_api_has_no_realized_target_or_future_input() -> None:
    parameters = set(inspect.signature(CausalAutoregressiveFeatureBuilder.forward).parameters)
    forbidden = {
        "target",
        "targets",
        "target_value",
        "future",
        "future_precipitation",
        "validation_statistics",
        "test_statistics",
    }
    assert parameters.isdisjoint(forbidden)


def test_changing_withheld_target_period_does_not_change_features() -> None:
    builder = CausalAutoregressiveFeatureBuilder(
        feature_names=("water_drainage_requests", "requests_total"),
        history_mean=torch.zeros(2),
        history_std=torch.ones(2),
    )
    complete_timeline = torch.arange(1.0, 14.0)
    frozen_history = torch.stack(
        [complete_timeline[:12], complete_timeline[:12] * 10.0], dim=-1
    ).unsqueeze(0)

    def derive() -> torch.Tensor:
        return builder(
            frozen_history,
            torch.ones((1, 12), dtype=torch.bool),
            torch.zeros(1, dtype=torch.long),
            target_month=torch.tensor([1.0]),
            linear_time=torch.tensor([0.0]),
            graph_count=1,
        ).values

    before = derive()
    complete_timeline[12] = 999_999.0
    after = derive()
    assert torch.equal(before, after)

