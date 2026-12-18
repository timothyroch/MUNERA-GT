"""Masked supervised losses for the Stage 03c training boundary."""

from __future__ import annotations

import torch
from torch.nn import functional as F


SUPPORTED_LOSSES = ("mse", "mae", "huber", "poisson_nll")


def compute_masked_supervised_loss(
    prediction_output,
    targets: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    loss_name: str,
    huber_delta: float = 1.0,
    poisson_epsilon: float = 1e-8,
) -> torch.Tensor:
    if loss_name not in SUPPORTED_LOSSES:
        raise ValueError(f"Unsupported loss_name {loss_name!r}.")
    if targets.shape != target_mask.shape:
        raise ValueError("targets and target_mask must have identical shapes.")
    if target_mask.dtype != torch.bool:
        raise ValueError("target_mask must use torch.bool.")
    prediction = prediction_output.prediction_mean
    if prediction.shape != targets.shape:
        raise ValueError("prediction and targets must have identical shapes.")
    selected_prediction = prediction[target_mask]
    selected_target = targets[target_mask]
    if selected_prediction.numel() == 0:
        raise ValueError("The batch contains no supervised target entries.")
    if loss_name == "mse":
        loss = F.mse_loss(selected_prediction, selected_target)
    elif loss_name == "mae":
        loss = F.l1_loss(selected_prediction, selected_target)
    elif loss_name == "huber":
        loss = F.huber_loss(
            selected_prediction,
            selected_target,
            delta=huber_delta,
        )
    else:
        rate = prediction_output.count_rate
        if rate is None:
            raise ValueError("poisson_nll requires PredictionOutput.count_rate.")
        selected_rate = rate[target_mask]
        if bool((selected_rate <= 0).any().item()):
            raise ValueError("Poisson rates must be strictly positive.")
        if bool((selected_target < 0).any().item()):
            raise ValueError("Poisson targets must be nonnegative.")
        loss = F.poisson_nll_loss(
            selected_rate,
            selected_target,
            log_input=False,
            full=False,
            eps=poisson_epsilon,
            reduction="mean",
        )
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("Supervised loss is not finite.")
    return loss


__all__ = ("SUPPORTED_LOSSES", "compute_masked_supervised_loss")
