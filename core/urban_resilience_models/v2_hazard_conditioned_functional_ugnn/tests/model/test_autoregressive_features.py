from __future__ import annotations

import inspect

import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.autoregressive_features import (
    CausalAutoregressiveFeatureBuilder,
)


def _builder() -> CausalAutoregressiveFeatureBuilder:
    return CausalAutoregressiveFeatureBuilder(
        feature_names=("water_drainage_requests", "requests_total"),
        history_mean=torch.zeros(2),
        history_std=torch.ones(2),
    )


def test_lag_features_use_only_ordered_historical_positions() -> None:
    builder = _builder()
    water = torch.arange(1.0, 13.0)
    requests = water * 10.0
    history = torch.stack([water, requests], dim=-1).unsqueeze(0)
    result = builder(
        history,
        torch.ones((1, 12), dtype=torch.bool),
        torch.zeros(1, dtype=torch.long),
        target_month=torch.tensor([1.0]),
        linear_time=torch.tensor([0.0]),
        feature_observed_mask=torch.ones_like(history, dtype=torch.bool),
        graph_count=1,
    )
    index = {name: i for i, name in enumerate(result.feature_names)}
    assert result.values[0, index["water_drainage_lag_1"]] == 12.0
    assert result.values[0, index["water_drainage_lag_2"]] == 11.0
    assert result.values[0, index["water_drainage_lag_3"]] == 10.0
    assert result.values[0, index["water_drainage_lag_6"]] == 7.0
    assert result.values[0, index["water_drainage_lag_12"]] == 1.0
    assert result.values[0, index["water_lag_1_minus_lag_12"]] == 11.0


def test_target_period_value_cannot_enter_autoregressive_builder() -> None:
    signature = inspect.signature(CausalAutoregressiveFeatureBuilder.forward)
    assert "target" not in signature.parameters
    assert "target_value" not in signature.parameters

    timeline = torch.arange(1.0, 14.0)
    history = torch.stack([timeline[:12], timeline[:12] * 2], dim=-1).unsqueeze(0)
    arguments = (
        history,
        torch.ones((1, 12), dtype=torch.bool),
        torch.zeros(1, dtype=torch.long),
    )
    before = _builder()(
        *arguments,
        target_month=torch.tensor([1.0]),
        linear_time=torch.tensor([0.0]),
        graph_count=1,
    ).values
    timeline[12] = 1_000_000.0  # target month is outside the frozen history slice
    after = _builder()(
        *arguments,
        target_month=torch.tensor([1.0]),
        linear_time=torch.tensor([0.0]),
        graph_count=1,
    ).values
    assert torch.equal(before, after)


def test_citywide_shares_do_not_cross_graph_months() -> None:
    builder = _builder()
    history = torch.tensor(
        [
            [[1.0, 10.0]],
            [[3.0, 30.0]],
            [[5.0, 50.0]],
            [[5.0, 50.0]],
        ]
    )
    output = builder(
        history,
        torch.ones((4, 1), dtype=torch.bool),
        torch.tensor([0, 0, 1, 1], dtype=torch.long),
        target_month=torch.tensor([2.0, 3.0]),
        linear_time=torch.tensor([0.0, 0.1]),
        graph_count=2,
    )
    index = output.feature_names.index("tract_share_citywide_water_lag_1")
    assert torch.allclose(output.values[:, index], torch.tensor([0.25, 0.75, 0.5, 0.5]))


def test_heldout_tract_history_cannot_change_training_aggregate_features() -> None:
    builder = _builder()
    history = torch.tensor([[[2.0, 20.0]], [[100.0, 1000.0]]])
    arguments = dict(
        timestep_mask=torch.ones((2, 1), dtype=torch.bool),
        node_batch_index=torch.zeros(2, dtype=torch.long),
        target_month=torch.tensor([2.0]),
        linear_time=torch.tensor([0.0]),
        aggregation_mask=torch.tensor([True, False]),
        graph_count=1,
    )
    before = builder(history, **arguments).values
    history[1] = 1_000_000.0
    after = builder(history, **arguments).values

    # The held-out node's own features may change, but no aggregate feature of
    # the selected training node can depend on it.
    assert torch.equal(before[0], after[0])
