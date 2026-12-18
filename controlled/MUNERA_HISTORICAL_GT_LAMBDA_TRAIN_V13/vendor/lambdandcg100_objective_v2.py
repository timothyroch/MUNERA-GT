#!/usr/bin/env python3
"""Frozen v2 LambdaNDCG@100-aligned within-month tract objective.

Scientific contract SHA256:
96e387f4812dba9417ab78712dae683faf94dc52bd726514c2b6fc64d1aa984e

Only the historical within-month tract-ordering term is replaced. The exact
historical ``composite_temporal_ranking_loss`` is still called and its
``log_count_calibration`` and ``month_level`` tensors are reused verbatim.
The old tract pairwise tensor is discarded from the aligned total.

All rank state used for Lambda weights is detached. Exact prediction ties are
resolved with the frozen v2 same-block expected absolute discount-separation
formula. No pair sampling or RNG is used by the aligned tract-ranking term.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

SCIENTIFIC_PROTOCOL_SHA256 = (
    "96e387f4812dba9417ab78712dae683faf94dc52bd726514c2b6fc64d1aa984e"
)
CUTOFF = 100
CALIBRATION_WEIGHT = 0.50
PAIRWISE_WEIGHT = 0.35
MONTH_WEIGHT = 0.15
FROZEN_A_B_95_105 = 0.08258590575039926


@dataclass(slots=True)
class AlignedCompositeLoss:
    total: torch.Tensor
    log_count_calibration: torch.Tensor
    lambdandcg100_ranking: torch.Tensor
    month_level: torch.Tensor
    graph_diagnostics: list[dict[str, Any]]
    rank_applicable_graph_count: int


def discount_at_rank(rank_one_indexed: int) -> float:
    r = int(rank_one_indexed)
    if r <= 0:
        raise ValueError("rank must be one-indexed and positive")
    if r > CUTOFF:
        return 0.0
    return 1.0 / math.log2(r + 1.0)


def discount_vector_for_block(start_rank: int, end_rank: int) -> np.ndarray:
    a, b = int(start_rank), int(end_rank)
    if a <= 0 or b < a:
        raise ValueError("invalid one-indexed tie-block rank interval")
    return np.asarray([discount_at_rank(r) for r in range(a, b + 1)], dtype=np.float64)


def same_block_expected_absolute_discount_separation(start_rank: int, end_rank: int) -> float:
    """Return frozen v2 A_B for one exact prediction tie block."""
    d = discount_vector_for_block(start_rank, end_rank)
    n = int(d.size)
    if n < 2:
        return 0.0
    i, j = np.triu_indices(n, k=1)
    return float(np.abs(d[i] - d[j]).mean())


def _flatten_supervision(
    prediction: torch.Tensor,
    ranking_score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if prediction.shape != ranking_score.shape or prediction.shape != target.shape or target.shape != mask.shape:
        raise ValueError("prediction, ranking_score, target, and mask must share one shape")
    if prediction.ndim == 2:
        if int(prediction.shape[1]) != 1:
            raise ValueError("frozen objective supports exactly one target")
        prediction = prediction[:, 0]
        ranking_score = ranking_score[:, 0]
        target = target[:, 0]
        mask = mask[:, 0]
    if prediction.ndim != 1 or ranking_score.ndim != 1 or target.ndim != 1:
        raise ValueError("objective inputs must be rank one or [N,1]")
    if mask.ndim != 1 or mask.dtype != torch.bool:
        raise ValueError("mask must be a rank-one Boolean tensor")
    if not prediction.dtype.is_floating_point or not ranking_score.dtype.is_floating_point or not target.dtype.is_floating_point:
        raise ValueError("prediction, ranking_score, and target must be floating tensors")
    if prediction.device != ranking_score.device or target.device != prediction.device or mask.device != prediction.device:
        raise ValueError("objective tensors must share one device")
    return prediction, ranking_score, target, mask


def _validate_group_index(group_index: torch.Tensor, node_count: int) -> int:
    if group_index.ndim != 1 or group_index.dtype != torch.long or int(group_index.numel()) != int(node_count):
        raise ValueError("node_batch_index must be a torch.long vector aligned with nodes")
    if group_index.numel() == 0 or bool((group_index < 0).any().item()):
        raise ValueError("node_batch_index must be nonempty and nonnegative")
    observed = torch.unique(group_index.detach().cpu(), sorted=True)
    expected = torch.arange(int(observed.numel()), dtype=torch.long)
    if not torch.equal(observed, expected):
        raise ValueError("node_batch_index must contain contiguous IDs starting at zero")
    return int(observed.numel())


def _tie_block_state(scores: np.ndarray) -> dict[str, Any]:
    """Exact detached tie blocks using evaluator-compatible stable descending sort."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("tie-block scores must be finite and nonempty")
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    n = int(scores.size)
    block_id = np.empty(n, dtype=np.int64)
    exposure = np.empty(n, dtype=np.float64)
    block_start = np.empty(n, dtype=np.int64)
    block_end = np.empty(n, dtype=np.int64)
    block_crosses = np.zeros(n, dtype=bool)
    block_a = np.zeros(n, dtype=np.float64)
    blocks: list[dict[str, Any]] = []
    start = 0
    bid = 0
    while start < n:
        end = start + 1
        while end < n and sorted_scores[end] == sorted_scores[start]:
            end += 1
        a, b = start + 1, end  # one-indexed inclusive ranks
        discounts = discount_vector_for_block(a, b)
        e = float(discounts.mean())
        A = same_block_expected_absolute_discount_separation(a, b)
        crosses = bool(a <= CUTOFF < b)
        members = order[start:end]
        block_id[members] = bid
        exposure[members] = e
        block_start[members] = a
        block_end[members] = b
        block_crosses[members] = crosses
        block_a[members] = A
        blocks.append(
            {
                "block_id": bid,
                "start_rank": a,
                "end_rank": b,
                "size": b - a + 1,
                "expected_discount_exposure": e,
                "A_B": A,
                "crosses_top100_boundary": crosses,
                "wholly_below_top100": bool(a > CUTOFF),
            }
        )
        bid += 1
        start = end
    return {
        "order": order,
        "block_id": block_id,
        "exposure": exposure,
        "block_start": block_start,
        "block_end": block_end,
        "block_crosses": block_crosses,
        "block_A": block_a,
        "blocks": blocks,
    }


def _idcg100_from_evaluator(evaluator: Any, truth: np.ndarray) -> float:
    if not hasattr(evaluator, "idcg_at_k"):
        raise RuntimeError("frozen evaluator no longer exposes idcg_at_k")
    value = float(evaluator.idcg_at_k(np.asarray(truth, dtype=np.float64), CUTOFF))
    if not math.isfinite(value) or value < 0.0:
        raise RuntimeError("frozen evaluator returned invalid IDCG@100")
    return value


def _graph_lambda_loss(
    *,
    ranking_score: torch.Tensor,
    selected_indices: torch.Tensor,
    prediction_selected: np.ndarray,
    target_selected: np.ndarray,
    evaluator: Any,
    absolute_graph_index: int,
    local_graph_index: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    n = int(selected_indices.numel())
    if n <= 0:
        raise ValueError("rank graph must contain at least one selected node")
    pred = np.asarray(prediction_selected, dtype=np.float64).reshape(-1)
    truth = np.asarray(target_selected, dtype=np.float64).reshape(-1)
    if pred.size != n or truth.size != n:
        raise ValueError("selected arrays do not align with selected indices")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise FloatingPointError("selected objective arrays contain nonfinite values")
    if np.any(truth < 0.0):
        raise ValueError("frozen evaluator linear gains require nonnegative selected targets")

    state = _tie_block_state(pred)
    idcg = _idcg100_from_evaluator(evaluator, truth)
    ndcg, eval_idcg, applicable = evaluator.ndcg_at_100(truth, pred)
    if float(eval_idcg) != float(idcg) or bool(applicable) != bool(idcg > 0.0):
        raise RuntimeError("frozen evaluator IDCG/applicability identity changed")

    low, high = np.triu_indices(n, k=1)
    unequal = truth[low] != truth[high]
    low = low[unequal]
    high = high[unequal]
    unequal_count = int(low.size)

    block_low = state["block_id"][low]
    block_high = state["block_id"][high]
    same_block = block_low == block_high
    exposure_low = state["exposure"][low]
    exposure_high = state["exposure"][high]
    A = np.abs(exposure_low - exposure_high)
    if unequal_count:
        A[same_block] = state["block_A"][low[same_block]]

    if idcg > 0.0:
        weights = np.abs(truth[low] - truth[high]) * A / idcg
    else:
        # Rank-inapplicable graph is omitted from the Lambda graph mean. Under
        # nonnegative gains, IDCG=0 implies no unequal-target pair anyway.
        weights = np.zeros_like(A, dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights < 0.0):
        raise RuntimeError("Lambda weights are invalid")

    wholly_below_low = state["block_start"][low] > CUTOFF
    wholly_below_high = state["block_start"][high] > CUTOFF
    both_below = wholly_below_low & wholly_below_high
    zero_because_below = both_below & (weights == 0.0)
    affected_by_exact_tie = same_block

    cross_low = state["block_crosses"][low]
    cross_high = state["block_crosses"][high]
    positive_low = exposure_low > 0.0
    positive_high = exposure_high > 0.0
    boundary_pair = cross_low | cross_high | (positive_low != positive_high)
    same_block_crossing = same_block & (cross_low | cross_high)

    weight_mass = float(weights.sum())
    effective_count = int(np.count_nonzero(weights > 0.0))
    boundary_weight_mass = float(weights[boundary_pair].sum()) if unequal_count else 0.0
    same_block_weight_mass = float(weights[same_block].sum()) if unequal_count else 0.0
    same_block_crossing_mass = float(weights[same_block_crossing].sum()) if unequal_count else 0.0

    tie_block_rows: list[dict[str, Any]] = []
    if unequal_count:
        for block in state["blocks"]:
            bid = int(block["block_id"])
            pair_selector = same_block & (block_low == bid)
            count = int(np.count_nonzero(pair_selector))
            if count:
                tie_block_rows.append(
                    {
                        **block,
                        "unequal_target_pair_count": count,
                        "lambda_weight_mass": float(weights[pair_selector].sum()),
                    }
                )

    if idcg > 0.0 and weight_mass > 0.0:
        left_t = selected_indices[torch.as_tensor(low, device=selected_indices.device, dtype=torch.long)]
        right_t = selected_indices[torch.as_tensor(high, device=selected_indices.device, dtype=torch.long)]
        # Target sign is detached by construction through the numpy truth used
        # above, while the margin coordinate remains the existing t_i score.
        sign_t = torch.as_tensor(
            np.sign(truth[low] - truth[high]),
            dtype=ranking_score.dtype,
            device=ranking_score.device,
        )
        w_t = torch.as_tensor(weights, dtype=ranking_score.dtype, device=ranking_score.device)
        if w_t.requires_grad:
            raise RuntimeError("Lambda weights unexpectedly require gradients")
        margin = sign_t * (ranking_score[left_t] - ranking_score[right_t])
        logistic = F.softplus(-margin)
        graph_loss = torch.sum(w_t * logistic) / torch.sum(w_t)
    else:
        graph_loss = ranking_score[selected_indices].sum() * 0.0

    if not bool(torch.isfinite(graph_loss).item()):
        raise FloatingPointError("graph Lambda loss is nonfinite")

    diag = {
        "absolute_graph_index": int(absolute_graph_index),
        "local_graph_index": int(local_graph_index),
        "selected_node_count": n,
        "idcg100": float(idcg),
        "rank_applicable": bool(idcg > 0.0),
        "training_tie_aware_ndcg100": None if ndcg is None else float(ndcg),
        "unequal_target_pair_count": unequal_count,
        "total_lambda_weight_mass": weight_mass,
        "effective_weighted_pair_count": effective_count,
        "zero_weight_both_below_top100_pair_count": int(np.count_nonzero(zero_because_below)),
        "fraction_unequal_pairs_zero_weight_because_both_below_top100": (
            0.0 if unequal_count == 0 else float(np.count_nonzero(zero_because_below) / unequal_count)
        ),
        "same_exact_prediction_tie_pair_count": int(np.count_nonzero(affected_by_exact_tie)),
        "fraction_unequal_pairs_affected_by_exact_prediction_ties": (
            0.0 if unequal_count == 0 else float(np.count_nonzero(affected_by_exact_tie) / unequal_count)
        ),
        "same_exact_prediction_tie_lambda_weight_mass": same_block_weight_mass,
        "top100_boundary_lambda_weight_mass": boundary_weight_mass,
        "top100_boundary_weight_mass_definition": (
            "pair has one positive and one zero tie-block expected exposure, or either tie block crosses rank100"
        ),
        "same_block_top100_crossing_lambda_weight_mass": same_block_crossing_mass,
        "same_block_tie_blocks_with_unequal_target_pairs": tie_block_rows,
        "weights_require_grad": False,
    }
    return graph_loss, diag


def aligned_composite_temporal_ranking_loss(
    prediction: torch.Tensor,
    ranking_score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    node_batch_index: torch.Tensor,
    *,
    historical_losses_module: Any,
    evaluator: Any,
    historical_config: Any,
    absolute_graph_indices: Sequence[int],
    allowed_absolute_graph_indices: Sequence[int],
    sampling_step: int,
) -> AlignedCompositeLoss:
    """Exact frozen v2 aligned composite objective for one hazard batch."""
    prediction, ranking_score, target, mask = _flatten_supervision(
        prediction, ranking_score, target, mask
    )
    graph_count = _validate_group_index(node_batch_index, int(prediction.numel()))
    absolute = tuple(int(g) for g in absolute_graph_indices)
    allowed = frozenset(int(g) for g in allowed_absolute_graph_indices)
    if len(absolute) != graph_count:
        raise RuntimeError("absolute graph identity count does not match local graph count")
    if any(g >= 44 for g in absolute):
        raise RuntimeError("Lambda objective HARD SEAL rejects graph >=44")
    if any(g not in allowed for g in absolute):
        raise RuntimeError("held-forward/non-training graph rejected before Lambda weight construction")

    # Freeze objective coefficients exactly. The exact historical config is
    # retained for L_cal and L_month; only its tract-pair result is discarded.
    if (
        float(historical_config.calibration_weight) != CALIBRATION_WEIGHT
        or float(historical_config.pairwise_weight) != PAIRWISE_WEIGHT
        or float(historical_config.month_weight) != MONTH_WEIGHT
    ):
        raise RuntimeError("historical objective coefficients differ from frozen v2 contract")
    historical = historical_losses_module.composite_temporal_ranking_loss(
        prediction,
        ranking_score,
        target,
        mask,
        node_batch_index,
        config=historical_config,
        sampling_step=int(sampling_step),
    )

    graph_losses: list[torch.Tensor] = []
    graph_diagnostics: list[dict[str, Any]] = []
    for local_graph, absolute_graph in enumerate(absolute):
        selector = mask & (node_batch_index == int(local_graph))
        selected = torch.nonzero(selector, as_tuple=False).flatten()
        if selected.numel() == 0:
            # Historical graph totals mark only graphs with selected nodes as
            # present. An absent graph cannot be a rank-applicable Lambda group.
            continue
        pred_np = prediction[selected].detach().double().cpu().numpy()
        truth_np = target[selected].detach().double().cpu().numpy()
        graph_loss, diag = _graph_lambda_loss(
            ranking_score=ranking_score,
            selected_indices=selected,
            prediction_selected=pred_np,
            target_selected=truth_np,
            evaluator=evaluator,
            absolute_graph_index=absolute_graph,
            local_graph_index=local_graph,
        )
        graph_diagnostics.append(diag)
        if bool(diag["rank_applicable"]):
            graph_losses.append(graph_loss)

    if graph_losses:
        lambda_loss = torch.stack(graph_losses).mean()
    else:
        lambda_loss = ranking_score.sum() * 0.0

    total = (
        CALIBRATION_WEIGHT * historical.log_count_calibration
        + PAIRWISE_WEIGHT * lambda_loss
        + MONTH_WEIGHT * historical.month_level
    )
    if not bool(torch.isfinite(total).item()):
        raise FloatingPointError("aligned composite objective is nonfinite")
    return AlignedCompositeLoss(
        total=total,
        log_count_calibration=historical.log_count_calibration,
        lambdandcg100_ranking=lambda_loss,
        month_level=historical.month_level,
        graph_diagnostics=graph_diagnostics,
        rank_applicable_graph_count=len(graph_losses),
    )


def synthetic_math_self_test() -> dict[str, Any]:
    """Pure mathematical checks: no project files, model, cache, or outcomes."""
    # Exact discount cutoff.
    if discount_at_rank(1) != 1.0 or discount_at_rank(101) != 0.0:
        raise RuntimeError("D_100 cutoff self-test failed")

    observed = same_block_expected_absolute_discount_separation(95, 105)
    if not math.isclose(observed, FROZEN_A_B_95_105, rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError(f"rank95:105 A_B mismatch: {observed!r}")
    below = same_block_expected_absolute_discount_separation(101, 110)
    if below != 0.0:
        raise RuntimeError("tie wholly below rank100 must have exact A_B=0")
    crossing = same_block_expected_absolute_discount_separation(99, 102)
    if not crossing > 0.0:
        raise RuntimeError("cutoff-crossing same tie block must have A_B>0")

    # Different blocks retain |E_i-E_j|.
    state = _tie_block_state(np.asarray([3.0, 2.0], dtype=np.float64))
    A_diff = abs(float(state["exposure"][0]) - float(state["exposure"][1]))
    expected_diff = abs(discount_at_rank(1) - discount_at_rank(2))
    if not math.isclose(A_diff, expected_diff, rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError("different-block exposure separation self-test failed")

    # Same-block full-gap vs uniform-tie-to-correct-order factor 1/2.
    gain_diff = 7.0
    idcg = 13.0
    full_gap = gain_diff * observed / idcg
    tie_gain = gain_diff * observed / (2.0 * idcg)
    if not math.isclose(full_gap * 0.5, tie_gain, rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError("same-block Lambda full-gap / tie-gain identity failed")

    margin = torch.tensor(0.0, requires_grad=True)
    z = F.softplus(-margin)
    z.backward()
    derivative = abs(float(margin.grad.item()))
    if derivative != 0.5:
        raise RuntimeError("softplus derivative magnitude at zero must be exactly 1/2")

    return {
        "status": "PASS",
        "D_100_rank1": discount_at_rank(1),
        "D_100_rank100": discount_at_rank(100),
        "D_100_rank101": discount_at_rank(101),
        "A_B_rank95_105": observed,
        "frozen_A_B_rank95_105": FROZEN_A_B_95_105,
        "A_B_below_rank100": below,
        "A_B_crossing_rank100": crossing,
        "different_block_A": A_diff,
        "same_block_full_gap_example": full_gap,
        "same_block_uniform_tie_to_correct_gain_example": tie_gain,
        "softplus_derivative_magnitude_at_zero": derivative,
        "pair_sampling_or_rng_used": False,
    }


__all__ = (
    "AlignedCompositeLoss",
    "aligned_composite_temporal_ranking_loss",
    "discount_at_rank",
    "same_block_expected_absolute_discount_separation",
    "synthetic_math_self_test",
)
