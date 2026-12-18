"""Focused unit tests for the Stage 04 production epoch engine."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Iterator

import pytest
import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training import (
    engine as engine_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.engine import (
    EarlyStoppingState,
    evaluate_epoch,
    fit,
    run_optimizer_batch,
    train_epoch,
    update_early_stopping_state,
    validate_optimizer_parameter_coverage,
)


@dataclass(frozen=True)
class _GraphMetadata:
    experiment_name: str | None = "stage04-engine-test"
    dataset_version: str = "dataset-test-v1"
    graph_version: str = "graph-test-v1"


@dataclass
class _SourceGraph:
    targets: torch.Tensor
    target_mask: torch.Tensor
    node_batch_index: torch.Tensor
    metadata: _GraphMetadata


@dataclass
class _SourceInputs:
    features: torch.Tensor
    source_graph: _SourceGraph


class _CompleteModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.grad_enabled_calls: list[bool] = []

    def forward(
        self,
        source_inputs: _SourceInputs,
        *,
        run_metadata,
        require_current_contract_versions: bool,
    ):
        del run_metadata
        del require_current_contract_versions
        self.grad_enabled_calls.append(
            torch.is_grad_enabled()
        )
        prediction = self.linear(
            source_inputs.features
        )
        return SimpleNamespace(
            prediction_mean=prediction,
            count_rate=None,
        )


class _RuntimeBundle(nn.Module):
    relation_variant = "no_edge"
    prediction_head_type = "regression"

    def __init__(self) -> None:
        super().__init__()
        self.complete_model = _CompleteModel()

    def state_modules(self):
        return {
            "complete_model": self.complete_model,
        }


class _RecordingIterable:
    def __init__(
        self,
        batches: list[_SourceInputs],
    ) -> None:
        self.batches = batches
        self.grad_enabled_during_iteration: list[bool] = []

    def __iter__(self) -> Iterator[_SourceInputs]:
        self.grad_enabled_during_iteration.append(
            torch.is_grad_enabled()
        )
        yield from self.batches


@pytest.fixture(autouse=True)
def _isolate_run_metadata(monkeypatch):
    """
    Keep these tests focused on engine behavior rather than RunMetadata schema.

    The production engine still calls the public build_run_metadata boundary;
    only its return object is replaced here.
    """

    monkeypatch.setattr(
        engine_module,
        "build_run_metadata",
        lambda *args, **kwargs: SimpleNamespace(
            args=args,
            kwargs=kwargs,
        ),
    )


def _make_batch(
    *,
    offset: float = 0.0,
) -> _SourceInputs:
    features = torch.tensor(
        [
            [1.0 + offset, 0.0],
            [0.0, 1.0 + offset],
            [1.0 + offset, 1.0],
            [2.0 + offset, -1.0],
        ],
        dtype=torch.float32,
    )
    targets = (
        2.0 * features[:, :1]
        - features[:, 1:2]
        + 0.5
    )
    return _SourceInputs(
        features=features,
        source_graph=_SourceGraph(
            targets=targets,
            target_mask=torch.ones_like(
                targets,
                dtype=torch.bool,
            ),
            node_batch_index=torch.tensor(
                [0, 0, 1, 1],
                dtype=torch.long,
            ),
            metadata=_GraphMetadata(),
        ),
    )


def _metric_probe(inputs) -> dict[str, float]:
    return {
        "metric_graph_count": float(
            inputs.graph_count
        ),
        "metric_supervised_count": float(
            inputs.supervised_count
        ),
    }


def test_run_optimizer_batch_updates_parameters() -> None:
    runtime = _RuntimeBundle()
    optimizer = torch.optim.SGD(
        runtime.parameters(),
        lr=0.05,
    )
    batch = _make_batch()
    before = tuple(
        parameter.detach().clone()
        for parameter in runtime.parameters()
    )

    (
        result,
        prediction,
        target,
        mask,
        graph_index,
    ) = run_optimizer_batch(
        runtime,
        batch,
        optimizer,
        loss_name="mse",
        experiment_name="stage04-engine-test",
        run_id_prefix="unit",
        random_seed=17,
        run_configuration={
            "relation_variant": "no_edge",
        },
        epoch=0,
        batch_index=0,
        gradient_clip_norm=1.0,
    )

    after = tuple(
        parameter.detach()
        for parameter in runtime.parameters()
    )
    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            after,
            strict=True,
        )
    )
    assert result.loss > 0.0
    assert result.supervised_count == 4
    assert result.node_count == 4
    assert result.graph_count == 2
    assert result.gradient_tensor_count == 2
    assert result.nonzero_gradient_tensor_count > 0
    assert result.gradient_norm_before_clipping is not None
    assert prediction.shape == target.shape == mask.shape == (4, 1)
    assert graph_index.tolist() == [0, 0, 1, 1]


def test_train_epoch_aggregates_batches_and_global_graph_ids() -> None:
    runtime = _RuntimeBundle()
    optimizer = torch.optim.SGD(
        runtime.parameters(),
        lr=0.01,
    )

    result = train_epoch(
        runtime,
        [
            _make_batch(offset=0.0),
            _make_batch(offset=0.25),
        ],
        optimizer,
        epoch=3,
        loss_name="huber",
        experiment_name="stage04-engine-test",
        run_id_prefix="unit",
        random_seed=17,
        run_configuration={
            "relation_variant": "no_edge",
        },
        gradient_clip_norm=1.0,
        metric_fn=_metric_probe,
    )

    assert result.epoch == 3
    assert result.split == "train"
    assert result.batch_count == 2
    assert result.graph_count == 4
    assert result.node_count == 8
    assert result.supervised_count == 8
    assert result.loss >= 0.0
    assert result.metrics["metric_graph_count"] == 4.0
    assert result.metrics["metric_supervised_count"] == 8.0


def test_evaluate_epoch_disables_grad_for_iteration_and_model() -> None:
    runtime = _RuntimeBundle()
    loader = _RecordingIterable(
        [
            _make_batch(offset=0.0),
            _make_batch(offset=0.5),
        ]
    )

    result = evaluate_epoch(
        runtime,
        loader,
        epoch=1,
        split="validation",
        loss_name="mae",
        experiment_name="stage04-engine-test",
        run_id_prefix="unit",
        random_seed=17,
        run_configuration={
            "relation_variant": "no_edge",
        },
        metric_fn=_metric_probe,
    )

    assert loader.grad_enabled_during_iteration == [False]
    assert runtime.complete_model.grad_enabled_calls == [
        False,
        False,
    ]
    assert runtime.training is False
    assert runtime.complete_model.training is False
    assert result.split == "validation"
    assert result.batch_count == 2
    assert all(
        parameter.grad is None
        for parameter in runtime.parameters()
    )


def test_optimizer_coverage_rejects_missing_trainable_parameter() -> None:
    runtime = _RuntimeBundle()
    incomplete_optimizer = torch.optim.SGD(
        [
            runtime.complete_model.linear.weight,
        ],
        lr=0.01,
    )

    with pytest.raises(
        ValueError,
        match="Optimizer coverage differs",
    ):
        validate_optimizer_parameter_coverage(
            runtime,
            incomplete_optimizer,
        )


def test_early_stopping_transition_respects_mode_and_min_delta() -> None:
    state = EarlyStoppingState()

    state, improved = update_early_stopping_state(
        state,
        epoch=0,
        current_value=2.0,
        mode="min",
        min_delta=0.1,
    )
    assert improved is True
    assert state.best_value == 2.0
    assert state.best_epoch == 0
    assert state.epochs_without_improvement == 0

    state, improved = update_early_stopping_state(
        state,
        epoch=1,
        current_value=1.95,
        mode="min",
        min_delta=0.1,
    )
    assert improved is False
    assert state.best_value == 2.0
    assert state.epochs_without_improvement == 1

    state, improved = update_early_stopping_state(
        state,
        epoch=2,
        current_value=1.8,
        mode="min",
        min_delta=0.1,
    )
    assert improved is True
    assert state.best_value == pytest.approx(1.8)
    assert state.best_epoch == 2
    assert state.epochs_without_improvement == 0


def test_fit_stops_after_patience_and_restores_best_epoch() -> None:
    runtime = _RuntimeBundle()
    optimizer = torch.optim.SGD(
        runtime.parameters(),
        lr=0.0,
    )
    train_loader = [
        _make_batch(offset=0.0),
    ]
    validation_loader = [
        _make_batch(offset=0.0),
    ]
    improved_epochs: list[int] = []
    completed_epochs: list[int] = []
    restored_epochs: list[int] = []

    result = fit(
        runtime,
        train_loader,
        validation_loader,
        optimizer,
        maximum_epochs=10,
        loss_name="mse",
        experiment_name="stage04-engine-test",
        run_id_prefix="unit",
        random_seed=17,
        run_configuration={
            "relation_variant": "no_edge",
        },
        monitor_name="loss",
        monitor_mode="min",
        patience=2,
        min_delta=0.0,
        gradient_clip_norm=1.0,
        on_improvement=lambda record: (
            improved_epochs.append(
                record.epoch
            )
        ),
        on_epoch_end=lambda record: (
            completed_epochs.append(
                record.epoch
            )
        ),
        restore_best=lambda epoch: (
            restored_epochs.append(epoch)
        ),
    )

    assert result.stopped_early is True
    assert result.epochs_completed == 3
    assert result.best_epoch == 0
    assert improved_epochs == [0]
    assert completed_epochs == [0, 1, 2]
    assert restored_epochs == [0]
    assert (
        result.early_stopping_state
        .epochs_without_improvement
        == 2
    )
