"""
Production epoch engine for the training-ready V2 present-prediction runtime.

This module owns repeated optimization and evaluation over packed graph-month
batches. It deliberately does not own:

- dataset construction or split ordering;
- model/runtime construction;
- metric mathematics;
- checkpoint serialization;
- scheduler policy;
- experiment-directory layout.

Those responsibilities remain injectable so the Stage 04 command-line runner
can keep model selection, persistence, and reporting explicit.

The engine provides:

- one production batch update without Stage 03c parameter cloning;
- exact supervised-count-weighted epoch loss aggregation;
- optional epoch-level metric computation over concatenated graph-month data;
- validation with ``torch.no_grad()`` covering DataLoader collation as well as
  model execution;
- deterministic early-stopping state transitions;
- callback boundaries for checkpointing, scheduler stepping, reporting, and
  best-checkpoint restoration.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Final, Protocol

import torch

from .losses import compute_masked_supervised_loss
from .step import build_run_metadata


ENGINE_SCHEMA_VERSION: Final[str] = "1.0"
MONITOR_MODES: Final[tuple[str, ...]] = ("min", "max")


class EpochMetricFunction(Protocol):
    """Callable contract for exact epoch-level metric computation."""

    def __call__(
        self,
        inputs: "EpochMetricInputs",
    ) -> Mapping[str, float]:
        ...


@dataclass(frozen=True, slots=True)
class EpochMetricInputs:
    """
    Detached CPU tensors spanning one complete epoch.

    ``graph_index`` is globally unique across all packed batches in the epoch.
    It is suitable for per-graph-month ranking metrics.
    """

    prediction: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    graph_index: torch.Tensor

    def __post_init__(self) -> None:
        for name, value in (
            ("prediction", self.prediction),
            ("target", self.target),
            ("mask", self.mask),
            ("graph_index", self.graph_index),
        ):
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor.")

        if self.prediction.ndim != 2:
            raise ValueError("prediction must have shape [nodes, targets].")
        if self.target.shape != self.prediction.shape:
            raise ValueError("target must match prediction shape.")
        if self.mask.shape != self.prediction.shape:
            raise ValueError("mask must match prediction shape.")
        if self.mask.dtype != torch.bool:
            raise ValueError("mask must use torch.bool.")
        if self.graph_index.ndim != 1:
            raise ValueError("graph_index must have shape [nodes].")
        if int(self.graph_index.shape[0]) != int(self.prediction.shape[0]):
            raise ValueError("graph_index length must match the node count.")
        if self.graph_index.dtype != torch.long:
            raise ValueError("graph_index must use torch.long.")

        tensors = (
            self.prediction,
            self.target,
            self.mask,
            self.graph_index,
        )
        if any(tensor.device.type != "cpu" for tensor in tensors):
            raise ValueError("EpochMetricInputs tensors must be on CPU.")

        if self.prediction.numel() == 0:
            raise ValueError("EpochMetricInputs cannot be empty.")
        if not bool(self.mask.any().item()):
            raise ValueError("EpochMetricInputs contains no supervised values.")

        selected_prediction = self.prediction[self.mask]
        selected_target = self.target[self.mask]
        if not bool(torch.isfinite(selected_prediction).all().item()):
            raise FloatingPointError(
                "Selected epoch predictions contain NaN or infinity."
            )
        if not bool(torch.isfinite(selected_target).all().item()):
            raise FloatingPointError(
                "Selected epoch targets contain NaN or infinity."
            )

        if bool((self.graph_index < 0).any().item()):
            raise ValueError("graph_index must be nonnegative.")

        observed = torch.unique(
            self.graph_index,
            sorted=True,
        )
        expected = torch.arange(
            int(observed.numel()),
            dtype=torch.long,
        )
        if not torch.equal(observed, expected):
            raise ValueError(
                "graph_index must contain contiguous global graph IDs "
                "starting at zero."
            )

    @property
    def node_count(self) -> int:
        return int(self.prediction.shape[0])

    @property
    def target_count(self) -> int:
        return int(self.prediction.shape[1])

    @property
    def supervised_count(self) -> int:
        return int(self.mask.sum().item())

    @property
    def graph_count(self) -> int:
        return int(torch.unique(self.graph_index).numel())


@dataclass(frozen=True, slots=True)
class BatchUpdateResult:
    """Compact result of one production optimizer update."""

    loss: float
    supervised_count: int
    node_count: int
    graph_count: int
    gradient_tensor_count: int
    nonzero_gradient_tensor_count: int
    gradient_norm_before_clipping: float | None

    def __post_init__(self) -> None:
        if not math.isfinite(self.loss):
            raise ValueError("loss must be finite.")
        for name, value in (
            ("supervised_count", self.supervised_count),
            ("node_count", self.node_count),
            ("graph_count", self.graph_count),
            ("gradient_tensor_count", self.gradient_tensor_count),
            (
                "nonzero_gradient_tensor_count",
                self.nonzero_gradient_tensor_count,
            ),
        ):
            _require_nonnegative_int(name, value)

        if self.supervised_count <= 0:
            raise ValueError("supervised_count must be strictly positive.")
        if self.node_count <= 0:
            raise ValueError("node_count must be strictly positive.")
        if self.graph_count <= 0:
            raise ValueError("graph_count must be strictly positive.")
        if self.gradient_tensor_count <= 0:
            raise ValueError(
                "gradient_tensor_count must be strictly positive."
            )
        if self.nonzero_gradient_tensor_count <= 0:
            raise ValueError(
                "nonzero_gradient_tensor_count must be strictly positive."
            )
        if (
            self.nonzero_gradient_tensor_count
            > self.gradient_tensor_count
        ):
            raise ValueError(
                "nonzero_gradient_tensor_count cannot exceed "
                "gradient_tensor_count."
            )
        if self.gradient_norm_before_clipping is not None:
            if (
                not math.isfinite(
                    self.gradient_norm_before_clipping
                )
                or self.gradient_norm_before_clipping < 0.0
            ):
                raise ValueError(
                    "gradient_norm_before_clipping must be finite and "
                    "nonnegative when present."
                )


@dataclass(frozen=True, slots=True)
class EpochResult:
    """Aggregated result for one train or evaluation epoch."""

    epoch: int
    split: str
    loss_name: str
    loss: float
    batch_count: int
    graph_count: int
    node_count: int
    supervised_count: int
    metrics: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonnegative_int("epoch", self.epoch)
        _require_nonempty_string("split", self.split)
        _require_nonempty_string("loss_name", self.loss_name)

        if not math.isfinite(self.loss):
            raise ValueError("Epoch loss must be finite.")

        for name, value in (
            ("batch_count", self.batch_count),
            ("graph_count", self.graph_count),
            ("node_count", self.node_count),
            ("supervised_count", self.supervised_count),
        ):
            _require_positive_int(name, value)

        normalized_metrics: dict[str, float] = {}
        for name, value in dict(self.metrics).items():
            _require_nonempty_string("metric name", name)
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(
                    f"Metric {name!r} must be finite."
                )
            normalized_metrics[name] = numeric

        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(normalized_metrics),
        )

    def monitored_value(self, name: str) -> float:
        """Resolve ``loss`` or one explicitly computed metric."""

        _require_nonempty_string("monitor name", name)
        if name == "loss":
            return self.loss
        if name not in self.metrics:
            raise KeyError(
                f"Monitor {name!r} is absent from epoch metrics. "
                f"Available metrics: {tuple(self.metrics)!r}."
            )
        return float(self.metrics[name])

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "split": self.split,
            "loss_name": self.loss_name,
            "loss": self.loss,
            "batch_count": self.batch_count,
            "graph_count": self.graph_count,
            "node_count": self.node_count,
            "supervised_count": self.supervised_count,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True, slots=True)
class EarlyStoppingState:
    """Serializable early-stopping state for fresh or resumed fitting."""

    best_value: float | None = None
    best_epoch: int | None = None
    epochs_without_improvement: int = 0

    def __post_init__(self) -> None:
        _require_nonnegative_int(
            "epochs_without_improvement",
            self.epochs_without_improvement,
        )

        if (self.best_value is None) != (self.best_epoch is None):
            raise ValueError(
                "best_value and best_epoch must either both be present "
                "or both be absent."
            )

        if self.best_value is not None:
            if not math.isfinite(self.best_value):
                raise ValueError("best_value must be finite.")
            _require_nonnegative_int("best_epoch", self.best_epoch)

    @property
    def has_best(self) -> bool:
        return self.best_value is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": (
                self.epochs_without_improvement
            ),
        }


@dataclass(frozen=True, slots=True)
class FitEpochRecord:
    """One complete train/validation epoch and selection decision."""

    train: EpochResult
    validation: EpochResult
    monitor_name: str
    monitor_mode: str
    monitor_value: float
    improved: bool
    early_stopping_state: EarlyStoppingState

    def __post_init__(self) -> None:
        if self.train.epoch != self.validation.epoch:
            raise ValueError(
                "Train and validation results must use the same epoch."
            )
        _require_nonempty_string("monitor_name", self.monitor_name)
        _require_choice(
            "monitor_mode",
            self.monitor_mode,
            MONITOR_MODES,
        )
        if not math.isfinite(self.monitor_value):
            raise ValueError("monitor_value must be finite.")

    @property
    def epoch(self) -> int:
        return self.train.epoch

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train": self.train.to_dict(),
            "validation": self.validation.to_dict(),
            "monitor_name": self.monitor_name,
            "monitor_mode": self.monitor_mode,
            "monitor_value": self.monitor_value,
            "improved": self.improved,
            "early_stopping_state": (
                self.early_stopping_state.to_dict()
            ),
        }


@dataclass(frozen=True, slots=True)
class FitResult:
    """Final fit history and best-epoch identity."""

    history: tuple[FitEpochRecord, ...]
    early_stopping_state: EarlyStoppingState
    stopped_early: bool
    maximum_epochs: int
    start_epoch: int

    def __post_init__(self) -> None:
        _require_positive_int("maximum_epochs", self.maximum_epochs)
        _require_nonnegative_int("start_epoch", self.start_epoch)

        if not self.history:
            raise ValueError("FitResult history cannot be empty.")

        expected_epochs = tuple(
            range(
                self.start_epoch,
                self.start_epoch + len(self.history),
            )
        )
        observed_epochs = tuple(
            record.epoch
            for record in self.history
        )
        if observed_epochs != expected_epochs:
            raise ValueError(
                "FitResult history epochs must be contiguous."
            )

        if self.early_stopping_state != (
            self.history[-1].early_stopping_state
        ):
            raise ValueError(
                "FitResult early-stopping state must equal the final "
                "history record."
            )

    @property
    def epochs_completed(self) -> int:
        return len(self.history)

    @property
    def best_epoch(self) -> int:
        if self.early_stopping_state.best_epoch is None:
            raise RuntimeError("FitResult has no selected best epoch.")
        return self.early_stopping_state.best_epoch

    @property
    def best_value(self) -> float:
        if self.early_stopping_state.best_value is None:
            raise RuntimeError("FitResult has no selected best value.")
        return self.early_stopping_state.best_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ENGINE_SCHEMA_VERSION,
            "history": [
                record.to_dict()
                for record in self.history
            ],
            "early_stopping_state": (
                self.early_stopping_state.to_dict()
            ),
            "stopped_early": self.stopped_early,
            "maximum_epochs": self.maximum_epochs,
            "start_epoch": self.start_epoch,
            "epochs_completed": self.epochs_completed,
            "best_epoch": self.best_epoch,
            "best_value": self.best_value,
        }


@dataclass(slots=True)
class _EpochAccumulator:
    weighted_loss_sum: float = 0.0
    batch_count: int = 0
    graph_count: int = 0
    node_count: int = 0
    supervised_count: int = 0
    prediction_parts: list[torch.Tensor] = field(default_factory=list)
    target_parts: list[torch.Tensor] = field(default_factory=list)
    mask_parts: list[torch.Tensor] = field(default_factory=list)
    graph_index_parts: list[torch.Tensor] = field(default_factory=list)

    def add(
        self,
        *,
        loss: torch.Tensor,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        local_graph_index: torch.Tensor,
        collect_metrics: bool,
    ) -> None:
        supervised_count = int(mask.sum().item())
        if supervised_count <= 0:
            raise ValueError(
                "Every processed batch must contain supervised entries."
            )

        graph_count = _validate_local_graph_index(
            local_graph_index,
            expected_node_count=int(prediction.shape[0]),
        )

        detached_loss = float(loss.detach().item())
        if not math.isfinite(detached_loss):
            raise FloatingPointError("Batch loss is not finite.")

        self.weighted_loss_sum += (
            detached_loss * supervised_count
        )
        self.batch_count += 1
        self.graph_count += graph_count
        self.node_count += int(prediction.shape[0])
        self.supervised_count += supervised_count

        if collect_metrics:
            global_graph_index = (
                local_graph_index.detach().cpu().long()
                + (
                    self.graph_count
                    - graph_count
                )
            )
            self.prediction_parts.append(
                prediction.detach().cpu()
            )
            self.target_parts.append(
                target.detach().cpu()
            )
            self.mask_parts.append(
                mask.detach().cpu()
            )
            self.graph_index_parts.append(
                global_graph_index
            )

    def finalize(
        self,
        *,
        epoch: int,
        split: str,
        loss_name: str,
        metric_fn: EpochMetricFunction | None,
    ) -> EpochResult:
        if self.batch_count <= 0:
            raise ValueError(
                f"The {split!r} DataLoader produced no batches."
            )
        if self.supervised_count <= 0:
            raise ValueError(
                f"The {split!r} epoch produced no supervised entries."
            )

        metrics: Mapping[str, float] = {}
        if metric_fn is not None:
            metric_inputs = EpochMetricInputs(
                prediction=torch.cat(
                    self.prediction_parts,
                    dim=0,
                ),
                target=torch.cat(
                    self.target_parts,
                    dim=0,
                ),
                mask=torch.cat(
                    self.mask_parts,
                    dim=0,
                ),
                graph_index=torch.cat(
                    self.graph_index_parts,
                    dim=0,
                ),
            )
            if metric_inputs.graph_count != self.graph_count:
                raise RuntimeError(
                    "Metric graph count differs from epoch aggregation."
                )
            observed_metrics = metric_fn(
                metric_inputs
            )
            if not isinstance(observed_metrics, Mapping):
                raise TypeError(
                    "metric_fn must return a mapping."
                )
            metrics = observed_metrics

        return EpochResult(
            epoch=epoch,
            split=split,
            loss_name=loss_name,
            loss=(
                self.weighted_loss_sum
                / self.supervised_count
            ),
            batch_count=self.batch_count,
            graph_count=self.graph_count,
            node_count=self.node_count,
            supervised_count=self.supervised_count,
            metrics=metrics,
        )


def _require_nonempty_string(
    name: str,
    value: str,
) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty.")


def _require_nonnegative_int(
    name: str,
    value: int | None,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
    ):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    _require_nonnegative_int(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive.")


def _require_choice(
    name: str,
    value: str,
    choices: tuple[str, ...],
) -> None:
    _require_nonempty_string(name, value)
    if value not in choices:
        raise ValueError(
            f"{name} must be one of {choices!r}; observed {value!r}."
        )


def _require_optional_positive_int(
    name: str,
    value: int | None,
) -> None:
    if value is None:
        return
    _require_positive_int(name, value)


def _require_gradient_clip_norm(
    gradient_clip_norm: float | None,
) -> None:
    if gradient_clip_norm is None:
        return
    numeric = float(gradient_clip_norm)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(
            "gradient_clip_norm must be finite and strictly positive "
            "when present."
        )


def _trainable_parameters(
    runtime_bundle: Any,
) -> tuple[torch.nn.Parameter, ...]:
    parameters = tuple(
        parameter
        for parameter in runtime_bundle.parameters()
        if parameter.requires_grad
    )
    if not parameters:
        raise ValueError(
            "runtime_bundle exposes no trainable parameters."
        )
    if len({id(parameter) for parameter in parameters}) != len(
        parameters
    ):
        raise ValueError(
            "runtime_bundle.parameters() returned duplicate trainable "
            "parameter objects."
        )
    return parameters


def validate_optimizer_parameter_coverage(
    runtime_bundle: Any,
    optimizer: torch.optim.Optimizer,
) -> None:
    """
    Require exact one-to-one optimizer coverage of all trainable runtime tensors.

    This catches accidental omission of the hazard embedding or query encoder
    from an optimizer built only from ``complete_model.parameters()``.
    """

    if not isinstance(
        optimizer,
        torch.optim.Optimizer,
    ):
        raise TypeError(
            "optimizer must be a torch.optim.Optimizer."
        )

    runtime_parameters = _trainable_parameters(
        runtime_bundle
    )
    runtime_ids = {
        id(parameter)
        for parameter in runtime_parameters
    }

    optimizer_parameters = tuple(
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.requires_grad
    )
    optimizer_ids = [
        id(parameter)
        for parameter in optimizer_parameters
    ]

    if len(set(optimizer_ids)) != len(optimizer_ids):
        raise ValueError(
            "Optimizer parameter groups contain duplicate trainable "
            "parameter objects."
        )

    observed_ids = set(optimizer_ids)
    missing = runtime_ids - observed_ids
    unexpected = observed_ids - runtime_ids
    if missing or unexpected:
        raise ValueError(
            "Optimizer coverage differs from runtime_bundle trainable "
            f"parameters: missing={len(missing)}, "
            f"unexpected={len(unexpected)}."
        )


def _extract_supervision(
    source_inputs: Any,
    prediction: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    graph = source_inputs.source_graph
    target = graph.targets
    mask = graph.target_mask
    graph_index = graph.node_batch_index

    if target is None or mask is None:
        raise ValueError(
            "Training and evaluation require targets and target_mask."
        )
    if not isinstance(target, torch.Tensor):
        raise TypeError("source_graph.targets must be a tensor.")
    if not isinstance(mask, torch.Tensor):
        raise TypeError("source_graph.target_mask must be a tensor.")
    if not isinstance(graph_index, torch.Tensor):
        raise TypeError(
            "source_graph.node_batch_index must be a tensor."
        )

    if target.shape != prediction.shape:
        raise ValueError(
            "source_graph.targets must match prediction shape."
        )
    if mask.shape != prediction.shape:
        raise ValueError(
            "source_graph.target_mask must match prediction shape."
        )
    if mask.dtype != torch.bool:
        raise ValueError(
            "source_graph.target_mask must use torch.bool."
        )
    if target.device != prediction.device:
        raise ValueError(
            "Targets and predictions must share one device."
        )
    if mask.device != prediction.device:
        raise ValueError(
            "Target mask and predictions must share one device."
        )
    if graph_index.device != prediction.device:
        raise ValueError(
            "node_batch_index and predictions must share one device."
        )
    if not bool(mask.any().item()):
        raise ValueError(
            "The batch contains no supervised target entries."
        )
    if not bool(torch.isfinite(prediction[mask]).all().item()):
        raise FloatingPointError(
            "Selected predictions contain NaN or infinity."
        )
    if not bool(torch.isfinite(target[mask]).all().item()):
        raise FloatingPointError(
            "Selected targets contain NaN or infinity."
        )

    _validate_local_graph_index(
        graph_index,
        expected_node_count=int(prediction.shape[0]),
    )
    return target, mask, graph_index


def _validate_local_graph_index(
    graph_index: torch.Tensor,
    *,
    expected_node_count: int,
) -> int:
    if graph_index.ndim != 1:
        raise ValueError(
            "node_batch_index must have shape [nodes]."
        )
    if graph_index.dtype != torch.long:
        raise ValueError(
            "node_batch_index must use torch.long."
        )
    if int(graph_index.shape[0]) != expected_node_count:
        raise ValueError(
            "node_batch_index length must match the node count."
        )
    if graph_index.numel() == 0:
        raise ValueError(
            "node_batch_index cannot be empty."
        )
    if bool((graph_index < 0).any().item()):
        raise ValueError(
            "node_batch_index must be nonnegative."
        )

    observed = torch.unique(
        graph_index.detach().cpu(),
        sorted=True,
    )
    expected = torch.arange(
        int(observed.numel()),
        dtype=torch.long,
    )
    if not torch.equal(observed, expected):
        raise ValueError(
            "Each packed batch must use contiguous local graph IDs "
            "starting at zero."
        )
    return int(observed.numel())


def _run_id(
    *,
    prefix: str,
    split: str,
    epoch: int,
    batch_index: int,
) -> str:
    return (
        f"{prefix}:{split}:"
        f"epoch={epoch}:batch={batch_index}"
    )


def _build_batch_run_metadata(
    source_inputs: Any,
    *,
    experiment_name: str,
    run_id_prefix: str,
    split: str,
    epoch: int,
    batch_index: int,
    random_seed: int,
    run_configuration: Mapping[str, Any],
    loss_name: str,
) -> Any:
    configuration = {
        **dict(run_configuration),
        "loss_name": loss_name,
    }
    return build_run_metadata(
        source_inputs,
        experiment_name=experiment_name,
        run_id=_run_id(
            prefix=run_id_prefix,
            split=split,
            epoch=epoch,
            batch_index=batch_index,
        ),
        random_seed=random_seed,
        configuration=configuration,
    )


def run_optimizer_batch(
    runtime_bundle: Any,
    source_inputs: Any,
    optimizer: torch.optim.Optimizer,
    *,
    loss_name: str,
    experiment_name: str,
    run_id_prefix: str,
    random_seed: int,
    run_configuration: Mapping[str, Any],
    epoch: int,
    batch_index: int,
    gradient_clip_norm: float | None = 1.0,
    require_current_contract_versions: bool = False,
) -> tuple[
    BatchUpdateResult,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Execute one production optimizer update.

    Unlike the Stage 03c diagnostic step, this function does not clone every
    parameter before ``optimizer.step()``.
    """

    _require_nonempty_string("loss_name", loss_name)
    _require_nonempty_string(
        "experiment_name",
        experiment_name,
    )
    _require_nonempty_string(
        "run_id_prefix",
        run_id_prefix,
    )
    _require_nonnegative_int("epoch", epoch)
    _require_nonnegative_int(
        "batch_index",
        batch_index,
    )
    _require_gradient_clip_norm(
        gradient_clip_norm
    )

    runtime_bundle.train(True)
    optimizer.zero_grad(set_to_none=True)

    run_metadata = _build_batch_run_metadata(
        source_inputs,
        experiment_name=experiment_name,
        run_id_prefix=run_id_prefix,
        split="train",
        epoch=epoch,
        batch_index=batch_index,
        random_seed=random_seed,
        run_configuration=run_configuration,
        loss_name=loss_name,
    )
    output = runtime_bundle.complete_model(
        source_inputs,
        run_metadata=run_metadata,
        require_current_contract_versions=(
            require_current_contract_versions
        ),
    )
    prediction = output.prediction_mean
    target, mask, graph_index = (
        _extract_supervision(
            source_inputs,
            prediction,
        )
    )
    loss = compute_masked_supervised_loss(
        output,
        target,
        mask,
        loss_name=loss_name,
    )
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError(
            "Training loss is not finite."
        )

    loss.backward()

    parameters = _trainable_parameters(
        runtime_bundle
    )
    gradients = tuple(
        parameter.grad
        for parameter in parameters
        if parameter.grad is not None
    )
    if not gradients:
        raise RuntimeError(
            "The optimizer batch produced no gradients."
        )
    if any(
        not bool(
            torch.isfinite(gradient).all().item()
        )
        for gradient in gradients
    ):
        raise FloatingPointError(
            "The optimizer batch produced a nonfinite gradient."
        )

    nonzero_gradient_count = sum(
        int(
            bool(
                (gradient != 0).any().item()
            )
        )
        for gradient in gradients
    )
    if nonzero_gradient_count <= 0:
        raise RuntimeError(
            "The optimizer batch produced only zero gradients."
        )

    gradient_norm: float | None = None
    if gradient_clip_norm is not None:
        observed_norm = (
            torch.nn.utils.clip_grad_norm_(
                parameters,
                max_norm=float(
                    gradient_clip_norm
                ),
                error_if_nonfinite=True,
            )
        )
        gradient_norm = float(
            observed_norm.detach().item()
            if isinstance(
                observed_norm,
                torch.Tensor,
            )
            else observed_norm
        )
        if not math.isfinite(gradient_norm):
            raise FloatingPointError(
                "Gradient norm before clipping is not finite."
            )

    optimizer.step()

    graph_count = _validate_local_graph_index(
        graph_index,
        expected_node_count=int(
            prediction.shape[0]
        ),
    )
    result = BatchUpdateResult(
        loss=float(loss.detach().item()),
        supervised_count=int(
            mask.sum().item()
        ),
        node_count=int(
            prediction.shape[0]
        ),
        graph_count=graph_count,
        gradient_tensor_count=len(
            gradients
        ),
        nonzero_gradient_tensor_count=(
            nonzero_gradient_count
        ),
        gradient_norm_before_clipping=(
            gradient_norm
        ),
    )
    return (
        result,
        prediction,
        target,
        mask,
        graph_index,
    )


def train_epoch(
    runtime_bundle: Any,
    data_loader: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    loss_name: str,
    experiment_name: str,
    run_id_prefix: str,
    random_seed: int,
    run_configuration: Mapping[str, Any],
    gradient_clip_norm: float | None = 1.0,
    metric_fn: EpochMetricFunction | None = None,
    max_batches: int | None = None,
    require_current_contract_versions: bool = False,
    validate_optimizer_coverage: bool = True,
) -> EpochResult:
    """Train for one complete epoch over packed graph-month batches."""

    _require_nonnegative_int("epoch", epoch)
    _require_optional_positive_int(
        "max_batches",
        max_batches,
    )
    _require_gradient_clip_norm(
        gradient_clip_norm
    )

    if validate_optimizer_coverage:
        validate_optimizer_parameter_coverage(
            runtime_bundle,
            optimizer,
        )

    runtime_bundle.train(True)
    accumulator = _EpochAccumulator()
    collect_metrics = metric_fn is not None

    for batch_index, source_inputs in enumerate(
        data_loader
    ):
        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        (
            update_result,
            prediction,
            target,
            mask,
            graph_index,
        ) = run_optimizer_batch(
            runtime_bundle,
            source_inputs,
            optimizer,
            loss_name=loss_name,
            experiment_name=experiment_name,
            run_id_prefix=run_id_prefix,
            random_seed=random_seed,
            run_configuration=(
                run_configuration
            ),
            epoch=epoch,
            batch_index=batch_index,
            gradient_clip_norm=(
                gradient_clip_norm
            ),
            require_current_contract_versions=(
                require_current_contract_versions
            ),
        )

        loss_tensor = torch.tensor(
            update_result.loss,
            dtype=torch.float64,
        )
        accumulator.add(
            loss=loss_tensor,
            prediction=prediction,
            target=target,
            mask=mask,
            local_graph_index=(
                graph_index
            ),
            collect_metrics=(
                collect_metrics
            ),
        )

    return accumulator.finalize(
        epoch=epoch,
        split="train",
        loss_name=loss_name,
        metric_fn=metric_fn,
    )


def evaluate_epoch(
    runtime_bundle: Any,
    data_loader: Iterable[Any],
    *,
    epoch: int,
    split: str,
    loss_name: str,
    experiment_name: str,
    run_id_prefix: str,
    random_seed: int,
    run_configuration: Mapping[str, Any],
    metric_fn: EpochMetricFunction | None = None,
    max_batches: int | None = None,
    require_current_contract_versions: bool = False,
) -> EpochResult:
    """
    Evaluate one complete epoch without gradient tracking.

    The no-grad context wraps DataLoader iteration itself. This matters because
    the present-prediction collator uses the trainable hazard modules while
    assembling ``CompleteModelInputs``.
    """

    _require_nonnegative_int("epoch", epoch)
    _require_nonempty_string("split", split)
    if split == "train":
        raise ValueError(
            "evaluate_epoch split must not be 'train'."
        )
    _require_optional_positive_int(
        "max_batches",
        max_batches,
    )

    runtime_bundle.train(False)
    accumulator = _EpochAccumulator()
    collect_metrics = metric_fn is not None

    with torch.no_grad():
        for batch_index, source_inputs in enumerate(
            data_loader
        ):
            if (
                max_batches is not None
                and batch_index >= max_batches
            ):
                break

            run_metadata = (
                _build_batch_run_metadata(
                    source_inputs,
                    experiment_name=(
                        experiment_name
                    ),
                    run_id_prefix=(
                        run_id_prefix
                    ),
                    split=split,
                    epoch=epoch,
                    batch_index=(
                        batch_index
                    ),
                    random_seed=(
                        random_seed
                    ),
                    run_configuration=(
                        run_configuration
                    ),
                    loss_name=loss_name,
                )
            )
            output = (
                runtime_bundle
                .complete_model(
                    source_inputs,
                    run_metadata=(
                        run_metadata
                    ),
                    require_current_contract_versions=(
                        require_current_contract_versions
                    ),
                )
            )
            prediction = (
                output.prediction_mean
            )
            (
                target,
                mask,
                graph_index,
            ) = _extract_supervision(
                source_inputs,
                prediction,
            )
            loss = (
                compute_masked_supervised_loss(
                    output,
                    target,
                    mask,
                    loss_name=loss_name,
                )
            )
            accumulator.add(
                loss=loss,
                prediction=prediction,
                target=target,
                mask=mask,
                local_graph_index=(
                    graph_index
                ),
                collect_metrics=(
                    collect_metrics
                ),
            )

    return accumulator.finalize(
        epoch=epoch,
        split=split,
        loss_name=loss_name,
        metric_fn=metric_fn,
    )


def _is_improvement(
    current: float,
    best: float | None,
    *,
    mode: str,
    min_delta: float,
) -> bool:
    _require_choice(
        "mode",
        mode,
        MONITOR_MODES,
    )
    if not math.isfinite(current):
        raise ValueError(
            "current monitor value must be finite."
        )
    if best is None:
        return True
    if not math.isfinite(best):
        raise ValueError(
            "best monitor value must be finite."
        )
    if mode == "min":
        return current < (
            best - min_delta
        )
    return current > (
        best + min_delta
    )


def update_early_stopping_state(
    state: EarlyStoppingState,
    *,
    epoch: int,
    current_value: float,
    mode: str,
    min_delta: float,
) -> tuple[EarlyStoppingState, bool]:
    """Apply one deterministic early-stopping state transition."""

    if not isinstance(
        state,
        EarlyStoppingState,
    ):
        raise TypeError(
            "state must be an EarlyStoppingState."
        )
    _require_nonnegative_int("epoch", epoch)
    _require_choice(
        "mode",
        mode,
        MONITOR_MODES,
    )
    if not math.isfinite(
        float(min_delta)
    ) or float(min_delta) < 0.0:
        raise ValueError(
            "min_delta must be finite and nonnegative."
        )

    improved = _is_improvement(
        float(current_value),
        state.best_value,
        mode=mode,
        min_delta=float(min_delta),
    )
    if improved:
        return (
            EarlyStoppingState(
                best_value=float(
                    current_value
                ),
                best_epoch=epoch,
                epochs_without_improvement=0,
            ),
            True,
        )

    return (
        EarlyStoppingState(
            best_value=state.best_value,
            best_epoch=state.best_epoch,
            epochs_without_improvement=(
                state
                .epochs_without_improvement
                + 1
            ),
        ),
        False,
    )


def fit(
    runtime_bundle: Any,
    train_loader: Iterable[Any],
    validation_loader: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    *,
    maximum_epochs: int,
    loss_name: str,
    experiment_name: str,
    run_id_prefix: str,
    random_seed: int,
    run_configuration: Mapping[str, Any],
    monitor_name: str = "loss",
    monitor_mode: str = "min",
    patience: int | None = 15,
    min_delta: float = 0.0,
    gradient_clip_norm: float | None = 1.0,
    train_metric_fn: EpochMetricFunction | None = None,
    validation_metric_fn: EpochMetricFunction | None = None,
    start_epoch: int = 0,
    initial_early_stopping_state: (
        EarlyStoppingState | None
    ) = None,
    max_train_batches: int | None = None,
    max_validation_batches: int | None = None,
    require_current_contract_versions: bool = False,
    on_epoch_end: Callable[
        [FitEpochRecord],
        None,
    ]
    | None = None,
    on_improvement: Callable[
        [FitEpochRecord],
        None,
    ]
    | None = None,
    restore_best: Callable[
        [int],
        None,
    ]
    | None = None,
) -> FitResult:
    """
    Fit with validation-driven model selection and optional early stopping.

    ``on_improvement`` is the Stage 04 checkpoint-save boundary.
    ``restore_best`` is called once after fitting with the selected best epoch.
    Scheduler stepping and report writing belong in ``on_epoch_end``.
    """

    _require_positive_int(
        "maximum_epochs",
        maximum_epochs,
    )
    _require_nonnegative_int(
        "start_epoch",
        start_epoch,
    )
    _require_nonempty_string(
        "monitor_name",
        monitor_name,
    )
    _require_choice(
        "monitor_mode",
        monitor_mode,
        MONITOR_MODES,
    )
    _require_optional_positive_int(
        "patience",
        patience,
    )
    _require_optional_positive_int(
        "max_train_batches",
        max_train_batches,
    )
    _require_optional_positive_int(
        "max_validation_batches",
        max_validation_batches,
    )
    _require_gradient_clip_norm(
        gradient_clip_norm
    )

    numeric_min_delta = float(
        min_delta
    )
    if (
        not math.isfinite(
            numeric_min_delta
        )
        or numeric_min_delta < 0.0
    ):
        raise ValueError(
            "min_delta must be finite and nonnegative."
        )

    state = (
        EarlyStoppingState()
        if initial_early_stopping_state
        is None
        else initial_early_stopping_state
    )
    if not isinstance(
        state,
        EarlyStoppingState,
    ):
        raise TypeError(
            "initial_early_stopping_state must be "
            "EarlyStoppingState or None."
        )

    validate_optimizer_parameter_coverage(
        runtime_bundle,
        optimizer,
    )

    history: list[
        FitEpochRecord
    ] = []
    stopped_early = False

    for offset in range(
        maximum_epochs
    ):
        epoch = start_epoch + offset

        train_result = train_epoch(
            runtime_bundle,
            train_loader,
            optimizer,
            epoch=epoch,
            loss_name=loss_name,
            experiment_name=experiment_name,
            run_id_prefix=run_id_prefix,
            random_seed=random_seed,
            run_configuration=(
                run_configuration
            ),
            gradient_clip_norm=(
                gradient_clip_norm
            ),
            metric_fn=train_metric_fn,
            max_batches=(
                max_train_batches
            ),
            require_current_contract_versions=(
                require_current_contract_versions
            ),
            validate_optimizer_coverage=False,
        )
        validation_result = (
            evaluate_epoch(
                runtime_bundle,
                validation_loader,
                epoch=epoch,
                split="validation",
                loss_name=loss_name,
                experiment_name=(
                    experiment_name
                ),
                run_id_prefix=(
                    run_id_prefix
                ),
                random_seed=(
                    random_seed
                ),
                run_configuration=(
                    run_configuration
                ),
                metric_fn=(
                    validation_metric_fn
                ),
                max_batches=(
                    max_validation_batches
                ),
                require_current_contract_versions=(
                    require_current_contract_versions
                ),
            )
        )
        monitor_value = (
            validation_result
            .monitored_value(
                monitor_name
            )
        )
        state, improved = (
            update_early_stopping_state(
                state,
                epoch=epoch,
                current_value=(
                    monitor_value
                ),
                mode=monitor_mode,
                min_delta=(
                    numeric_min_delta
                ),
            )
        )
        record = FitEpochRecord(
            train=train_result,
            validation=(
                validation_result
            ),
            monitor_name=(
                monitor_name
            ),
            monitor_mode=(
                monitor_mode
            ),
            monitor_value=(
                monitor_value
            ),
            improved=improved,
            early_stopping_state=(
                state
            ),
        )
        history.append(record)

        if improved and (
            on_improvement
            is not None
        ):
            on_improvement(record)

        if on_epoch_end is not None:
            on_epoch_end(record)

        if (
            patience is not None
            and state
            .epochs_without_improvement
            >= patience
        ):
            stopped_early = True
            break

    result = FitResult(
        history=tuple(history),
        early_stopping_state=state,
        stopped_early=(
            stopped_early
        ),
        maximum_epochs=(
            maximum_epochs
        ),
        start_epoch=start_epoch,
    )

    if restore_best is not None:
        restore_best(
            result.best_epoch
        )

    return result


__all__ = (
    "ENGINE_SCHEMA_VERSION",
    "MONITOR_MODES",
    "EpochMetricFunction",
    "EpochMetricInputs",
    "BatchUpdateResult",
    "EpochResult",
    "EarlyStoppingState",
    "FitEpochRecord",
    "FitResult",
    "validate_optimizer_parameter_coverage",
    "run_optimizer_batch",
    "train_epoch",
    "evaluate_epoch",
    "update_early_stopping_state",
    "fit",
)
