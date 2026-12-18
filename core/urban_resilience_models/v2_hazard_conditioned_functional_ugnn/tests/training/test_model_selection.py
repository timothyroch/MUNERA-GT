from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.model_selection import (
    initial_validation_selections,
    restore_validation_selections,
    selection_checkpoint_name,
    update_validation_selections,
    validation_selections_state,
)


@dataclass
class _Bundle:
    model: nn.Linear

    @classmethod
    def build(cls) -> "_Bundle":
        return cls(nn.Linear(1, 1, bias=False))

    def state_modules(self):
        return {"model": self.model}


def test_ndcg_and_spearman_are_selected_independently() -> None:
    selections = initial_validation_selections()
    epochs = [
        {"global_ndcg_at_100": 0.60, "spearman": 0.50},
        {"global_ndcg_at_100": 0.72, "spearman": 0.55},
        {"global_ndcg_at_100": 0.70, "spearman": 0.68},
    ]
    improvements = []
    for epoch, metrics in enumerate(epochs):
        selections, changed = update_validation_selections(
            selections, metrics, epoch=epoch, minimum_improvement=0.0
        )
        improvements.append(changed)

    assert selections["global_ndcg_at_100"].epoch == 1
    assert selections["global_ndcg_at_100"].value == 0.72
    assert selections["spearman"].epoch == 2
    assert selections["spearman"].value == 0.68
    assert improvements[-1] == ("spearman",)
    assert selection_checkpoint_name("global_ndcg_at_100") == (
        "best_global_ndcg_at_100.pt"
    )
    assert selection_checkpoint_name("spearman") == "best_spearman.pt"
    assert restore_validation_selections(
        validation_selections_state(selections)
    ) == selections


def test_each_validation_selected_checkpoint_is_restored_before_evaluation(
    tmp_path,
) -> None:
    identity = {"stage": "dual-selection-test"}
    source = _Bundle.build()
    optimizer = torch.optim.SGD(source.model.parameters(), lr=0.1)
    selections = initial_validation_selections()

    with torch.no_grad():
        source.model.weight.fill_(1.0)
    selections, _ = update_validation_selections(
        selections,
        {"global_ndcg_at_100": 0.8, "spearman": 0.4},
        epoch=1,
    )
    save_training_checkpoint(
        tmp_path / selection_checkpoint_name("global_ndcg_at_100"),
        runtime_bundle=source,
        optimizer=optimizer,
        epoch=1,
        identity=identity,
        metrics={"validation_global_ndcg_at_100": 0.8},
        best_validation_metric=0.8,
        best_epoch=1,
        extra_state={"validation_selections": validation_selections_state(selections)},
        include_rng_state=False,
    )

    with torch.no_grad():
        source.model.weight.fill_(2.0)
    selections, _ = update_validation_selections(
        selections,
        {"global_ndcg_at_100": 0.7, "spearman": 0.9},
        epoch=2,
    )
    save_training_checkpoint(
        tmp_path / selection_checkpoint_name("spearman"),
        runtime_bundle=source,
        optimizer=optimizer,
        epoch=2,
        identity=identity,
        metrics={"validation_spearman": 0.9},
        best_validation_metric=0.9,
        best_epoch=2,
        extra_state={"validation_selections": validation_selections_state(selections)},
        include_rng_state=False,
    )

    evaluated = {}
    restored = _Bundle.build()
    for metric in ("global_ndcg_at_100", "spearman"):
        payload = load_training_checkpoint(
            tmp_path / selection_checkpoint_name(metric),
            runtime_bundle=restored,
            optimizer=None,
            expected_identity=identity,
            restore_rng=False,
        )
        # This stands in for validation/test evaluation after restoration and
        # would expose a stale or final-epoch model immediately.
        evaluated[metric] = float(restored.model(torch.ones(1, 1)).item())
        assert payload["epoch"] == (1 if metric == "global_ndcg_at_100" else 2)

    assert evaluated == {"global_ndcg_at_100": 1.0, "spearman": 2.0}
