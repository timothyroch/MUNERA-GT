"""One explicit train/evaluation step for the complete V2 runtime."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping

import torch

from ..schemas import RunMetadata
from .losses import compute_masked_supervised_loss


def _fingerprint(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


@dataclass(slots=True, frozen=True)
class TrainingStepResult:
    loss: float
    prediction_min: float
    prediction_max: float
    prediction_mean: float
    supervised_count: int
    gradient_tensor_count: int
    nonzero_gradient_tensor_count: int
    changed_parameter_tensor_count: int
    message_passing_enabled: bool
    execution_path: str


def build_run_metadata(
    source_inputs,
    *,
    experiment_name: str,
    run_id: str,
    random_seed: int,
    configuration: Mapping[str, Any],
) -> RunMetadata:
    graph = source_inputs.source_graph
    declared_experiment_name = graph.metadata.experiment_name
    resolved_experiment_name = (
        declared_experiment_name
        if declared_experiment_name is not None
        else experiment_name
    )
    return RunMetadata(
        checkpoint_id="stage03c-untrained-runtime",
        run_id=run_id,
        experiment_name=resolved_experiment_name,
        random_seed=random_seed,
        dataset_version=graph.metadata.dataset_version,
        graph_version=graph.metadata.graph_version,
        config_hash=_fingerprint(
            {
                **dict(configuration),
                "requested_experiment_name": experiment_name,
                "resolved_experiment_name": resolved_experiment_name,
            }
        ),
    )


def run_training_step(
    runtime_bundle,
    source_inputs,
    optimizer: torch.optim.Optimizer,
    *,
    loss_name: str,
    experiment_name: str,
    run_id: str,
    random_seed: int,
    gradient_clip_norm: float | None = 1.0,
) -> TrainingStepResult:
    runtime_bundle.train(True)
    optimizer.zero_grad(set_to_none=True)
    run_metadata = build_run_metadata(
        source_inputs,
        experiment_name=experiment_name,
        run_id=run_id,
        random_seed=random_seed,
        configuration={
            "relation_variant": runtime_bundle.relation_variant,
            "prediction_head_type": runtime_bundle.prediction_head_type,
            "loss_name": loss_name,
        },
    )
    output = runtime_bundle.complete_model(
        source_inputs,
        run_metadata=run_metadata,
        require_current_contract_versions=False,
    )
    graph = source_inputs.source_graph
    if graph.targets is None or graph.target_mask is None:
        raise ValueError("Training requires targets and target_mask.")
    loss = compute_masked_supervised_loss(
        output,
        graph.targets,
        graph.target_mask,
        loss_name=loss_name,
    )
    loss.backward()

    parameters = [
        parameter
        for parameter in runtime_bundle.parameters()
        if parameter.requires_grad
    ]
    gradients = [
        parameter.grad
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients:
        raise RuntimeError("The training step produced no gradients.")
    if any(not bool(torch.isfinite(gradient).all().item()) for gradient in gradients):
        raise FloatingPointError("The training step produced a nonfinite gradient.")
    nonzero_gradients = sum(
        int(bool((gradient != 0).any().item()))
        for gradient in gradients
    )
    if nonzero_gradients == 0:
        raise RuntimeError("The training step produced only zero gradients.")

    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm)
    before = [parameter.detach().clone() for parameter in parameters]
    optimizer.step()
    changed = sum(
        int(not torch.equal(old, new.detach()))
        for old, new in zip(before, parameters, strict=True)
    )
    if changed == 0:
        raise RuntimeError("The optimizer step changed no trainable parameter.")

    prediction = output.prediction_mean.detach()
    return TrainingStepResult(
        loss=float(loss.detach().item()),
        prediction_min=float(prediction.min().item()),
        prediction_max=float(prediction.max().item()),
        prediction_mean=float(prediction.mean().item()),
        supervised_count=int(graph.target_mask.sum().item()),
        gradient_tensor_count=len(gradients),
        nonzero_gradient_tensor_count=nonzero_gradients,
        changed_parameter_tensor_count=changed,
        message_passing_enabled=runtime_bundle.complete_model.message_passing_enabled,
        execution_path=runtime_bundle.complete_model.execution_path.value,
    )


__all__ = (
    "TrainingStepResult",
    "build_run_metadata",
    "run_training_step",
)
