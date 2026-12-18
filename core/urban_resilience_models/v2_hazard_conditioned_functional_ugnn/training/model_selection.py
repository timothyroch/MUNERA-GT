"""Validation-only multi-metric checkpoint selection for Stage04 experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping


SELECTION_METRICS = ("global_ndcg_at_100", "spearman")


@dataclass(frozen=True, slots=True)
class BestValidationMetric:
    value: float = float("-inf")
    epoch: int = -1

    @property
    def initialized(self) -> bool:
        return self.epoch >= 0 and math.isfinite(self.value)

    def as_dict(self) -> dict[str, float | int]:
        return {"value": float(self.value), "epoch": int(self.epoch)}


def initial_validation_selections() -> dict[str, BestValidationMetric]:
    return {name: BestValidationMetric() for name in SELECTION_METRICS}


def update_validation_selections(
    selections: Mapping[str, BestValidationMetric],
    validation_metrics: Mapping[str, float],
    *,
    epoch: int,
    minimum_improvement: float = 0.0,
) -> tuple[dict[str, BestValidationMetric], tuple[str, ...]]:
    """Update independent selectors using validation values only."""

    if epoch < 0:
        raise ValueError("epoch must be nonnegative.")
    if minimum_improvement < 0.0:
        raise ValueError("minimum_improvement must be nonnegative.")
    updated: dict[str, BestValidationMetric] = {}
    improved: list[str] = []
    for name in SELECTION_METRICS:
        if name not in validation_metrics:
            raise KeyError(f"Validation metrics are missing {name!r}.")
        value = float(validation_metrics[name])
        if not math.isfinite(value):
            raise ValueError(f"Validation metric {name!r} must be finite.")
        previous = selections.get(name, BestValidationMetric())
        if value > previous.value + minimum_improvement:
            updated[name] = BestValidationMetric(value=value, epoch=epoch)
            improved.append(name)
        else:
            updated[name] = previous
    return updated, tuple(improved)


def validation_selections_state(
    selections: Mapping[str, BestValidationMetric],
) -> dict[str, dict[str, float | int]]:
    return {name: selections[name].as_dict() for name in SELECTION_METRICS}


def restore_validation_selections(
    state: Mapping[str, Any] | None,
    *,
    history: list[Mapping[str, Any]] | None = None,
) -> dict[str, BestValidationMetric]:
    """Restore current state, or reconstruct it from legacy epoch history."""

    restored = initial_validation_selections()
    if state is not None:
        for name in SELECTION_METRICS:
            item = state.get(name)
            if not isinstance(item, Mapping):
                raise ValueError(f"Selection state for {name!r} is missing.")
            restored[name] = BestValidationMetric(
                value=float(item["value"]), epoch=int(item["epoch"])
            )
        return restored
    for record in history or []:
        metrics = record.get("validation", {}).get("metrics", {})
        if all(name in metrics for name in SELECTION_METRICS):
            restored, _ = update_validation_selections(
                restored,
                metrics,
                epoch=int(record["epoch"]),
                minimum_improvement=0.0,
            )
    return restored


def selection_checkpoint_name(metric: str) -> str:
    if metric not in SELECTION_METRICS:
        raise ValueError(f"Unknown selection metric {metric!r}.")
    return f"best_{metric}.pt"


__all__ = (
    "BestValidationMetric",
    "SELECTION_METRICS",
    "initial_validation_selections",
    "restore_validation_selections",
    "selection_checkpoint_name",
    "update_validation_selections",
    "validation_selections_state",
)
