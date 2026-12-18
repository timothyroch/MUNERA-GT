"""Metric-scope and numerical-stability tests for Stage 04."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.engine import (
    EpochMetricInputs,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.metrics import (
    global_ranking_metrics,
    graph_month_ranking_metrics,
    ndcg_at_k,
    regression_metrics,
    spearman_correlation,
    stage04_epoch_metrics,
    top_fraction_overlap,
)


def test_regression_metrics_use_only_selected_values() -> None:
    prediction = torch.tensor(
        [[1.0], [2.0], [100.0]],
    )
    target = torch.tensor(
        [[1.0], [4.0], [-100.0]],
    )
    mask = torch.tensor(
        [[True], [True], [False]],
    )

    metrics = regression_metrics(
        prediction,
        target,
        mask,
    )

    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(
        math.sqrt(2.0)
    )


def test_spearman_supports_ties_and_constant_inputs() -> None:
    prediction = torch.tensor(
        [1.0, 1.0, 3.0, 4.0],
    )
    target = torch.tensor(
        [10.0, 10.0, 30.0, 40.0],
    )
    mask = torch.ones(
        4,
        dtype=torch.bool,
    )

    assert spearman_correlation(
        prediction,
        target,
        mask,
    ) == pytest.approx(1.0)

    constant_prediction = torch.ones(4)
    assert spearman_correlation(
        constant_prediction,
        target,
        mask,
    ) == 0.0


def test_ndcg_is_finite_for_very_large_count_targets() -> None:
    prediction = torch.tensor(
        [0.2, 0.9, 0.4, 0.1],
    )
    target = torch.tensor(
        [10_000.0, 9_999.0, 5_000.0, 0.0],
    )
    mask = torch.ones(
        4,
        dtype=torch.bool,
    )

    value = ndcg_at_k(
        prediction,
        target,
        mask,
        k=4,
    )

    assert math.isfinite(value)
    assert 0.0 <= value <= 1.0


def test_ndcg_matches_first_benchmark_linear_count_relevance() -> None:
    prediction = torch.tensor(
        [0.8, 0.7, 0.9, 0.1],
    )
    target = torch.tensor(
        [4.0, 2.0, 1.0, 0.0],
    )
    mask = torch.ones(
        4,
        dtype=torch.bool,
    )

    observed = ndcg_at_k(
        prediction,
        target,
        mask,
        k=3,
    )

    predicted_order = [2, 0, 1]
    ideal_order = [0, 1, 2]
    discounts = [
        math.log2(2.0),
        math.log2(3.0),
        math.log2(4.0),
    ]
    expected_dcg = sum(
        float(target[index])
        / discount
        for index, discount in zip(
            predicted_order,
            discounts,
            strict=True,
        )
    )
    expected_idcg = sum(
        float(target[index])
        / discount
        for index, discount in zip(
            ideal_order,
            discounts,
            strict=True,
        )
    )

    assert observed == pytest.approx(
        expected_dcg / expected_idcg
    )


def test_global_ranking_metrics_match_direct_full_split_calls() -> None:
    prediction = torch.tensor(
        [[4.0], [1.0], [3.0], [2.0]],
    )
    target = torch.tensor(
        [[1.0], [4.0], [3.0], [2.0]],
    )
    mask = torch.ones_like(
        prediction,
        dtype=torch.bool,
    )

    observed = global_ranking_metrics(
        prediction,
        target,
        mask,
        ndcg_k=3,
        top_fraction=0.5,
    )

    assert observed["global_ndcg_at_3"] == pytest.approx(
        ndcg_at_k(
            prediction,
            target,
            mask,
            k=3,
        )
    )
    assert observed[
        "global_top_fraction_overlap"
    ] == pytest.approx(
        top_fraction_overlap(
            prediction,
            target,
            mask,
            fraction=0.5,
        )
    )


def test_fixed_metrics_match_scipy_sklearn_and_numpy_references() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    prediction_values = np.array([0.2, 0.9, 0.4, 0.1, 0.7], dtype=np.float64)
    target_values = np.array([0.0, 4.0, 1.0, 3.0, 2.0], dtype=np.float64)
    prediction = torch.from_numpy(prediction_values)
    target = torch.from_numpy(target_values)
    mask = torch.ones(5, dtype=torch.bool)

    observed_regression = regression_metrics(prediction, target, mask)
    observed_spearman = spearman_correlation(prediction, target, mask)
    observed_ndcg = ndcg_at_k(prediction, target, mask, k=5)
    observed_overlap = top_fraction_overlap(
        prediction, target, mask, fraction=0.4
    )

    expected_spearman = float(
        scipy_stats.spearmanr(prediction_values, target_values).statistic
    )
    expected_ndcg = float(
        sklearn_metrics.ndcg_score(
            target_values[None, :], prediction_values[None, :], k=5
        )
    )
    residual = prediction_values - target_values
    predicted_top = set(np.argsort(-prediction_values, kind="stable")[:2])
    target_top = set(np.argsort(-target_values, kind="stable")[:2])

    assert observed_regression["mae"] == pytest.approx(np.abs(residual).mean())
    assert observed_regression["rmse"] == pytest.approx(
        np.sqrt(np.square(residual).mean())
    )
    assert observed_spearman == pytest.approx(expected_spearman)
    assert observed_ndcg == pytest.approx(expected_ndcg)
    assert observed_overlap == pytest.approx(len(predicted_top & target_top) / 2.0)


def test_graph_month_ranking_metrics_average_groups_equally() -> None:
    prediction = torch.tensor(
        [
            [4.0],
            [3.0],
            [2.0],
            [1.0],
            [2.0],
            [1.0],
        ],
    )
    target = torch.tensor(
        [
            [4.0],
            [3.0],
            [2.0],
            [1.0],
            [1.0],
            [2.0],
        ],
    )
    mask = torch.ones_like(
        prediction,
        dtype=torch.bool,
    )
    graph_index = torch.tensor(
        [0, 0, 0, 0, 1, 1],
        dtype=torch.long,
    )

    observed = graph_month_ranking_metrics(
        prediction,
        target,
        mask,
        graph_index,
        ndcg_k=2,
        top_fraction=0.5,
    )

    graph_zero_ndcg = ndcg_at_k(
        prediction[:4, 0],
        target[:4, 0],
        mask[:4, 0],
        k=2,
    )
    graph_one_ndcg = ndcg_at_k(
        prediction[4:, 0],
        target[4:, 0],
        mask[4:, 0],
        k=2,
    )

    assert observed["ndcg_at_2"] == pytest.approx(
        (
            graph_zero_ndcg
            + graph_one_ndcg
        )
        / 2.0
    )
    assert observed[
        "top_fraction_overlap"
    ] == pytest.approx(0.5)


def test_top_fraction_overlap_uses_deterministic_stable_ties() -> None:
    prediction = torch.tensor(
        [5.0, 5.0, 1.0, 0.0],
    )
    target = torch.tensor(
        [5.0, 4.0, 1.0, 0.0],
    )
    mask = torch.ones(
        4,
        dtype=torch.bool,
    )

    value = top_fraction_overlap(
        prediction,
        target,
        mask,
        fraction=0.25,
    )

    assert value == 1.0


def test_stage04_epoch_metrics_exposes_complete_metric_set() -> None:
    prediction = torch.tensor(
        [
            [1.0],
            [2.0],
            [4.0],
            [3.0],
        ],
    )
    target = torch.tensor(
        [
            [1.0],
            [3.0],
            [4.0],
            [2.0],
        ],
    )
    mask = torch.ones_like(
        prediction,
        dtype=torch.bool,
    )
    inputs = EpochMetricInputs(
        prediction=prediction,
        target=target,
        mask=mask,
        graph_index=torch.tensor(
            [0, 0, 1, 1],
            dtype=torch.long,
        ),
    )

    metrics = stage04_epoch_metrics(
        inputs
    )

    assert set(metrics) == {
        "mae",
        "rmse",
        "spearman",
        "ndcg_at_100",
        "top_10_percent_overlap",
        "global_ndcg_at_100",
        "global_top_10_percent_overlap",
    }
    assert all(
        math.isfinite(value)
        for value in metrics.values()
    )
    assert 0.0 <= metrics[
        "ndcg_at_100"
    ] <= 1.0
    assert 0.0 <= metrics[
        "top_10_percent_overlap"
    ] <= 1.0
    assert 0.0 <= metrics[
        "global_ndcg_at_100"
    ] <= 1.0
    assert 0.0 <= metrics[
        "global_top_10_percent_overlap"
    ] <= 1.0


def test_selected_nonfinite_value_is_rejected() -> None:
    prediction = torch.tensor(
        [1.0, float("nan")],
    )
    target = torch.tensor(
        [1.0, 2.0],
    )
    mask = torch.tensor(
        [True, True],
    )

    with pytest.raises(
        FloatingPointError,
        match="predictions",
    ):
        regression_metrics(
            prediction,
            target,
            mask,
        )


def test_graph_index_must_be_contiguous() -> None:
    prediction = torch.tensor(
        [[1.0], [2.0]],
    )
    target = prediction.clone()
    mask = torch.ones_like(
        prediction,
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="contiguous graph IDs",
    ):
        graph_month_ranking_metrics(
            prediction,
            target,
            mask,
            torch.tensor(
                [0, 2],
                dtype=torch.long,
            ),
        )
