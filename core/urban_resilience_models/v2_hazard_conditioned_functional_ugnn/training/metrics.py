"""Validated regression and benchmark-compatible ranking metrics for Stage 04."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import torch

if TYPE_CHECKING:
    from .engine import EpochMetricInputs


DEFAULT_NDCG_K: Final[int] = 100
DEFAULT_TOP_FRACTION: Final[float] = 0.10


def _validate_metric_tensors(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    for name, value in (
        ("prediction", prediction),
        ("target", target),
        ("mask", mask),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")

    if prediction.shape != target.shape or target.shape != mask.shape:
        raise ValueError(
            "prediction, target, and mask must share one shape."
        )
    if prediction.ndim not in (1, 2):
        raise ValueError(
            "prediction, target, and mask must be rank 1 or rank 2."
        )
    if mask.dtype != torch.bool:
        raise ValueError("mask must use torch.bool.")
    if prediction.device != target.device or target.device != mask.device:
        raise ValueError(
            "prediction, target, and mask must share one device."
        )
    if not prediction.dtype.is_floating_point:
        raise ValueError("prediction must use a floating dtype.")
    if not target.dtype.is_floating_point:
        raise ValueError("target must use a floating dtype.")


def _selected(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_metric_tensors(
        prediction,
        target,
        mask,
    )

    values = prediction[mask].detach().double().cpu()
    truth = target[mask].detach().double().cpu()

    if values.numel() == 0:
        raise ValueError(
            "Metric input contains no selected values."
        )
    if not bool(torch.isfinite(values).all().item()):
        raise FloatingPointError(
            "Selected predictions contain NaN or infinity."
        )
    if not bool(torch.isfinite(truth).all().item()):
        raise FloatingPointError(
            "Selected targets contain NaN or infinity."
        )

    return values, truth


def regression_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    """Compute observation-weighted MAE and RMSE."""

    values, truth = _selected(
        prediction,
        target,
        mask,
    )
    residual = values - truth
    return {
        "mae": float(
            residual.abs().mean().item()
        ),
        "rmse": float(
            torch.sqrt(
                residual.square().mean()
            ).item()
        ),
    }


def _average_ranks(
    values: torch.Tensor,
) -> torch.Tensor:
    """
    Return one-based average ranks with deterministic tie handling.

    The implementation is intentionally dependency-free so Stage 04 does not
    require SciPy merely to compute Spearman correlation.
    """

    if values.ndim != 1:
        raise ValueError(
            "values must be a one-dimensional tensor."
        )
    if values.numel() == 0:
        raise ValueError("values cannot be empty.")

    sorted_values, order = torch.sort(
        values,
        stable=True,
    )
    sorted_ranks = torch.empty_like(
        sorted_values,
        dtype=torch.double,
    )

    start = 0
    size = int(sorted_values.numel())
    while start < size:
        end = start + 1
        while (
            end < size
            and bool(
                sorted_values[end]
                == sorted_values[start]
            )
        ):
            end += 1

        average_rank = (
            (start + 1)
            + end
        ) / 2.0
        sorted_ranks[start:end] = average_rank
        start = end

    ranks = torch.empty_like(
        sorted_ranks
    )
    ranks[order] = sorted_ranks
    return ranks


def spearman_correlation(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """
    Compute Spearman rank correlation over all selected observations.

    A finite value of ``0.0`` is returned when fewer than two observations are
    selected or either rank vector is constant, because correlation is then
    undefined and cannot be used safely by the training engine.
    """

    values, truth = _selected(
        prediction,
        target,
        mask,
    )
    if values.numel() < 2:
        return 0.0

    value_ranks = _average_ranks(values)
    truth_ranks = _average_ranks(truth)

    centered_values = (
        value_ranks - value_ranks.mean()
    )
    centered_truth = (
        truth_ranks - truth_ranks.mean()
    )
    denominator = torch.sqrt(
        centered_values.square().sum()
        * centered_truth.square().sum()
    )

    if float(denominator.item()) == 0.0:
        return 0.0

    correlation = (
        centered_values
        * centered_truth
    ).sum() / denominator
    return float(
        correlation.clamp(
            min=-1.0,
            max=1.0,
        ).item()
    )


def _linear_nonnegative_gains(
    relevance: torch.Tensor,
) -> torch.Tensor:
    """
    Return benchmark-compatible linear graded relevance.

    The first urban graph benchmark uses the observed nonnegative count itself
    as DCG gain. Keeping that convention makes Stage 04 NDCG directly
    comparable with the frozen A0--G1 benchmark family and avoids exponentially
    over-weighting the largest count.
    """

    if relevance.ndim != 1:
        raise ValueError(
            "relevance must be one-dimensional."
        )
    if bool((relevance < 0.0).any().item()):
        raise ValueError(
            "NDCG relevance values must be nonnegative."
        )

    return relevance


def ndcg_at_k(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    k: int,
) -> float:
    """
    Compute benchmark-compatible NDCG@k for one ranking group.

    Observed nonnegative counts are used directly as graded relevance, matching
    the frozen first-benchmark implementation.
    """

    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    if k <= 0:
        raise ValueError(
            "k must be strictly positive."
        )

    values, truth = _selected(
        prediction,
        target,
        mask,
    )
    effective_k = min(
        k,
        int(values.numel()),
    )

    predicted_order = torch.argsort(
        values,
        descending=True,
        stable=True,
    )[:effective_k]
    ideal_order = torch.argsort(
        truth,
        descending=True,
        stable=True,
    )[:effective_k]

    gains = _linear_nonnegative_gains(
        truth
    )
    discounts = torch.log2(
        torch.arange(
            effective_k,
            dtype=torch.double,
        )
        + 2.0
    )
    dcg = (
        gains[predicted_order]
        / discounts
    ).sum()
    idcg = (
        gains[ideal_order]
        / discounts
    ).sum()

    if float(idcg.item()) == 0.0:
        return 1.0

    value = float(
        (dcg / idcg).item()
    )
    if not math.isfinite(value):
        raise FloatingPointError(
            "NDCG computation produced a nonfinite value."
        )
    return min(
        1.0,
        max(
            0.0,
            value,
        ),
    )


def top_fraction_overlap(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    fraction: float = DEFAULT_TOP_FRACTION,
) -> float:
    """Compute top-fraction set overlap for one graph-target group."""

    numeric_fraction = float(fraction)
    if (
        not math.isfinite(
            numeric_fraction
        )
        or not 0.0
        < numeric_fraction
        <= 1.0
    ):
        raise ValueError(
            "fraction must be finite and lie in (0, 1]."
        )

    values, truth = _selected(
        prediction,
        target,
        mask,
    )
    count = max(
        1,
        math.ceil(
            int(values.numel())
            * numeric_fraction
        ),
    )
    predicted = set(
        torch.argsort(
            values,
            descending=True,
            stable=True,
        )[:count].tolist()
    )
    actual = set(
        torch.argsort(
            truth,
            descending=True,
            stable=True,
        )[:count].tolist()
    )
    return len(
        predicted & actual
    ) / count


def _validate_graph_index(
    graph_index: torch.Tensor,
    *,
    node_count: int,
) -> torch.Tensor:
    if not isinstance(
        graph_index,
        torch.Tensor,
    ):
        raise TypeError(
            "graph_index must be a torch.Tensor."
        )
    if graph_index.ndim != 1:
        raise ValueError(
            "graph_index must have shape [nodes]."
        )
    if graph_index.dtype != torch.long:
        raise ValueError(
            "graph_index must use torch.long."
        )
    if int(graph_index.shape[0]) != node_count:
        raise ValueError(
            "graph_index length must match the node count."
        )

    normalized = (
        graph_index
        .detach()
        .cpu()
    )
    if normalized.numel() == 0:
        raise ValueError(
            "graph_index cannot be empty."
        )
    if bool(
        (normalized < 0).any().item()
    ):
        raise ValueError(
            "graph_index must be nonnegative."
        )

    observed = torch.unique(
        normalized,
        sorted=True,
    )
    expected = torch.arange(
        int(observed.numel()),
        dtype=torch.long,
    )
    if not torch.equal(
        observed,
        expected,
    ):
        raise ValueError(
            "graph_index must contain contiguous graph IDs "
            "starting at zero."
        )
    return normalized


def global_ranking_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    ndcg_k: int = DEFAULT_NDCG_K,
    top_fraction: float = DEFAULT_TOP_FRACTION,
) -> dict[str, float]:
    """
    Compute first-benchmark-compatible ranking metrics over the full split.

    Unlike :func:`graph_month_ranking_metrics`, this flattens all selected
    tract-month observations into one ranking, matching the original benchmark
    evaluation scope.
    """

    return {
        f"global_ndcg_at_{ndcg_k}": ndcg_at_k(
            prediction,
            target,
            mask,
            k=ndcg_k,
        ),
        "global_top_fraction_overlap": top_fraction_overlap(
            prediction,
            target,
            mask,
            fraction=top_fraction,
        ),
    }


def graph_month_ranking_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    graph_index: torch.Tensor,
    *,
    ndcg_k: int = DEFAULT_NDCG_K,
    top_fraction: float = DEFAULT_TOP_FRACTION,
) -> dict[str, float]:
    """
    Average ranking metrics equally across graph-month and target groups.

    A group contributes only when it has at least one supervised node.
    """

    _validate_metric_tensors(
        prediction,
        target,
        mask,
    )

    if prediction.ndim == 1:
        prediction = prediction.unsqueeze(1)
        target = target.unsqueeze(1)
        mask = mask.unsqueeze(1)

    normalized_graph_index = (
        _validate_graph_index(
            graph_index,
            node_count=int(
                prediction.shape[0]
            ),
        )
    )
    prediction_cpu = (
        prediction.detach().cpu()
    )
    target_cpu = (
        target.detach().cpu()
    )
    mask_cpu = (
        mask.detach().cpu()
    )

    ndcg_values: list[float] = []
    overlap_values: list[float] = []

    graph_count = int(
        normalized_graph_index.max().item()
    ) + 1
    target_count = int(
        prediction_cpu.shape[1]
    )

    for graph_id in range(
        graph_count
    ):
        node_selector = (
            normalized_graph_index
            == graph_id
        )
        for target_index in range(
            target_count
        ):
            local_mask = (
                mask_cpu[
                    node_selector,
                    target_index,
                ]
            )
            if not bool(
                local_mask.any().item()
            ):
                continue

            local_prediction = (
                prediction_cpu[
                    node_selector,
                    target_index,
                ]
            )
            local_target = (
                target_cpu[
                    node_selector,
                    target_index,
                ]
            )
            ndcg_values.append(
                ndcg_at_k(
                    local_prediction,
                    local_target,
                    local_mask,
                    k=ndcg_k,
                )
            )
            overlap_values.append(
                top_fraction_overlap(
                    local_prediction,
                    local_target,
                    local_mask,
                    fraction=(
                        top_fraction
                    ),
                )
            )

    if not ndcg_values:
        raise ValueError(
            "No supervised graph-target group is available "
            "for ranking metrics."
        )

    return {
        f"ndcg_at_{ndcg_k}": (
            sum(ndcg_values)
            / len(ndcg_values)
        ),
        "top_fraction_overlap": (
            sum(overlap_values)
            / len(overlap_values)
        ),
    }


def stage04_epoch_metrics(
    inputs: "EpochMetricInputs",
) -> dict[str, float]:
    """
    Compute the frozen Stage 04 metric set expected by ``training.engine``.

    Regression metrics and Spearman are observation-weighted across the epoch.
    Ranking metrics are first computed within each graph month and target, then
    averaged equally across those groups.
    """

    for name in (
        "prediction",
        "target",
        "mask",
        "graph_index",
    ):
        if not hasattr(inputs, name):
            raise TypeError(
                "inputs must expose prediction, target, mask, "
                "and graph_index."
            )

    prediction = inputs.prediction
    target = inputs.target
    mask = inputs.mask
    graph_index = inputs.graph_index

    metrics = regression_metrics(
        prediction,
        target,
        mask,
    )
    metrics["spearman"] = (
        spearman_correlation(
            prediction,
            target,
            mask,
        )
    )

    ranking_metrics = (
        graph_month_ranking_metrics(
            prediction,
            target,
            mask,
            graph_index,
            ndcg_k=DEFAULT_NDCG_K,
            top_fraction=(
                DEFAULT_TOP_FRACTION
            ),
        )
    )
    metrics[
        f"ndcg_at_{DEFAULT_NDCG_K}"
    ] = ranking_metrics[
        f"ndcg_at_{DEFAULT_NDCG_K}"
    ]
    metrics["top_10_percent_overlap"] = (
        ranking_metrics[
            "top_fraction_overlap"
        ]
    )

    benchmark_metrics = global_ranking_metrics(
        prediction,
        target,
        mask,
        ndcg_k=DEFAULT_NDCG_K,
        top_fraction=DEFAULT_TOP_FRACTION,
    )
    metrics[
        f"global_ndcg_at_{DEFAULT_NDCG_K}"
    ] = benchmark_metrics[
        f"global_ndcg_at_{DEFAULT_NDCG_K}"
    ]
    metrics["global_top_10_percent_overlap"] = (
        benchmark_metrics[
            "global_top_fraction_overlap"
        ]
    )
    return metrics


__all__ = (
    "DEFAULT_NDCG_K",
    "DEFAULT_TOP_FRACTION",
    "regression_metrics",
    "spearman_correlation",
    "ndcg_at_k",
    "top_fraction_overlap",
    "global_ranking_metrics",
    "graph_month_ranking_metrics",
    "stage04_epoch_metrics",
)
