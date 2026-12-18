"""Resume, identity, scheduler, and RNG tests for Stage 04 checkpoints."""

from __future__ import annotations

import random

import pytest
import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training import (
    checkpoint as checkpoint_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    canonical_identity_fingerprint,
    checkpoint_resume_state,
    load_training_checkpoint,
    save_training_checkpoint,
)


class _RuntimeBundle(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.complete_model = nn.Linear(
            2,
            1,
        )
        self.hazard_embedding = nn.Linear(
            1,
            1,
            bias=False,
        )

    def state_modules(self):
        return {
            "complete_model": self.complete_model,
            "hazard_embedding": self.hazard_embedding,
        }


def _prime_optimizer(
    runtime: _RuntimeBundle,
    optimizer: torch.optim.Optimizer,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    model_loss = runtime.complete_model(
        torch.tensor(
            [[1.0, -1.0]],
        )
    ).square().sum()
    hazard_loss = runtime.hazard_embedding(
        torch.tensor(
            [[2.0]],
        )
    ).square().sum()
    (model_loss + hazard_loss).backward()
    optimizer.step()


def _clone_module_states(
    runtime: _RuntimeBundle,
) -> dict[str, dict[str, torch.Tensor]]:
    return {
        module_name: {
            name: tensor.detach().clone()
            for name, tensor
            in module.state_dict().items()
        }
        for module_name, module
        in runtime.state_modules().items()
    }


def _assert_module_states_equal(
    expected: dict[
        str,
        dict[str, torch.Tensor],
    ],
    runtime: _RuntimeBundle,
) -> None:
    observed_modules = runtime.state_modules()
    assert set(expected) == set(
        observed_modules
    )
    for module_name, expected_state in (
        expected.items()
    ):
        observed_state = (
            observed_modules[
                module_name
            ].state_dict()
        )
        assert set(expected_state) == set(
            observed_state
        )
        for name, expected_tensor in (
            expected_state.items()
        ):
            assert torch.equal(
                expected_tensor,
                observed_state[name],
            )


def _identity() -> dict[str, object]:
    return {
        "dataset_fingerprint": "dataset-sha256",
        "adapter_fingerprint": "adapter-sha256",
        "relation_variant": "spatial_adjacency",
        "prediction_head_type": "regression",
        "loss_name": "huber",
        "seed": 42,
    }


def test_checkpoint_roundtrip_restores_full_resume_state_and_rng(
    tmp_path,
) -> None:
    torch.manual_seed(123)
    random.seed(123)
    if checkpoint_module.np is not None:
        checkpoint_module.np.random.seed(123)

    runtime = _RuntimeBundle()
    optimizer = torch.optim.Adam(
        runtime.parameters(),
        lr=0.01,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=1,
        gamma=0.5,
    )
    _prime_optimizer(
        runtime,
        optimizer,
    )
    scheduler.step()

    loader_generator = (
        torch.Generator()
        .manual_seed(777)
    )
    expected_states = (
        _clone_module_states(
            runtime
        )
    )
    expected_scheduler_state = (
        scheduler.state_dict()
    )
    destination = (
        tmp_path
        / "checkpoint.pt"
    )

    save_training_checkpoint(
        destination,
        runtime_bundle=runtime,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=4,
        identity=_identity(),
        metrics={
            "validation_mae": 1.25,
        },
        best_validation_metric=1.25,
        best_epoch=3,
        early_stopping_counter=1,
        training_history={
            "epochs": [0, 1, 2, 3, 4],
        },
        extra_state={
            "monitor_name": "mae",
        },
        data_loader_generator=(
            loader_generator
        ),
        include_rng_state=True,
    )

    expected_python = random.random()
    expected_torch = torch.rand(3)
    expected_loader = torch.rand(
        3,
        generator=loader_generator,
    )
    expected_numpy = (
        None
        if checkpoint_module.np is None
        else float(
            checkpoint_module
            .np.random.random()
        )
    )

    random.seed(999)
    torch.manual_seed(999)
    loader_generator.manual_seed(999)
    if checkpoint_module.np is not None:
        checkpoint_module.np.random.seed(999)

    restored_runtime = _RuntimeBundle()
    restored_optimizer = torch.optim.Adam(
        restored_runtime.parameters(),
        lr=0.01,
    )
    restored_scheduler = (
        torch.optim.lr_scheduler.StepLR(
            restored_optimizer,
            step_size=1,
            gamma=0.5,
        )
    )

    payload = load_training_checkpoint(
        destination,
        runtime_bundle=(
            restored_runtime
        ),
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        expected_identity=_identity(),
        data_loader_generator=(
            loader_generator
        ),
        restore_rng=True,
    )

    assert payload[
        "schema_version"
    ] == CHECKPOINT_SCHEMA_VERSION
    _assert_module_states_equal(
        expected_states,
        restored_runtime,
    )
    assert (
        restored_scheduler.state_dict()
        == expected_scheduler_state
    )
    assert random.random() == pytest.approx(
        expected_python
    )
    assert torch.equal(
        torch.rand(3),
        expected_torch,
    )
    assert torch.equal(
        torch.rand(
            3,
            generator=loader_generator,
        ),
        expected_loader,
    )
    if expected_numpy is not None:
        assert float(
            checkpoint_module
            .np.random.random()
        ) == pytest.approx(
            expected_numpy
        )

    resume = checkpoint_resume_state(
        payload
    )
    assert resume == {
        "saved_epoch": 4,
        "next_epoch": 5,
        "best_validation_metric": 1.25,
        "best_epoch": 3,
        "early_stopping_counter": 1,
        "training_history": {
            "epochs": [0, 1, 2, 3, 4],
        },
        "metrics": {
            "validation_mae": 1.25,
        },
    }
    assert not any(
        path.name.startswith(
            ".checkpoint.pt.tmp-"
        )
        for path in tmp_path.iterdir()
    )


def test_identity_mismatch_is_rejected_before_state_restore(
    tmp_path,
) -> None:
    runtime = _RuntimeBundle()
    optimizer = torch.optim.SGD(
        runtime.parameters(),
        lr=0.1,
    )
    destination = (
        tmp_path
        / "checkpoint.pt"
    )
    save_training_checkpoint(
        destination,
        runtime_bundle=runtime,
        optimizer=optimizer,
        epoch=0,
        identity=_identity(),
        metrics={
            "validation_mae": 2.0,
        },
        include_rng_state=False,
    )

    restored_runtime = _RuntimeBundle()
    before = _clone_module_states(
        restored_runtime
    )
    incompatible = {
        **_identity(),
        "relation_variant": "centroid_knn",
    }

    with pytest.raises(
        ValueError,
        match="identity is incompatible",
    ):
        load_training_checkpoint(
            destination,
            runtime_bundle=(
                restored_runtime
            ),
            optimizer=None,
            expected_identity=(
                incompatible
            ),
        )

    _assert_module_states_equal(
        before,
        restored_runtime,
    )


def test_legacy_stage03c_checkpoint_remains_loadable(
    tmp_path,
) -> None:
    runtime = _RuntimeBundle()
    optimizer = torch.optim.SGD(
        runtime.parameters(),
        lr=0.1,
    )
    _prime_optimizer(
        runtime,
        optimizer,
    )
    expected_states = (
        _clone_module_states(
            runtime
        )
    )
    identity = _identity()
    legacy_payload = {
        "schema_version": "1.0",
        "epoch": 2,
        "identity": identity,
        "identity_fingerprint": (
            canonical_identity_fingerprint(
                identity
            )
        ),
        "metrics": {
            "validation_mae": 3.0,
        },
        "model_states": {
            name: module.state_dict()
            for name, module
            in runtime
            .state_modules()
            .items()
        },
        "optimizer_state": (
            optimizer.state_dict()
        ),
    }
    destination = (
        tmp_path
        / "legacy.pt"
    )
    torch.save(
        legacy_payload,
        destination,
    )

    restored_runtime = _RuntimeBundle()
    restored_optimizer = torch.optim.SGD(
        restored_runtime.parameters(),
        lr=0.1,
    )
    payload = load_training_checkpoint(
        destination,
        runtime_bundle=(
            restored_runtime
        ),
        optimizer=(
            restored_optimizer
        ),
        expected_identity=identity,
    )

    _assert_module_states_equal(
        expected_states,
        restored_runtime,
    )
    resume = checkpoint_resume_state(
        payload
    )
    assert resume[
        "saved_epoch"
    ] == 2
    assert resume[
        "next_epoch"
    ] == 3
    assert resume[
        "best_validation_metric"
    ] is None
    assert resume[
        "best_epoch"
    ] is None
    assert resume[
        "early_stopping_counter"
    ] == 0
    assert resume[
        "training_history"
    ] is None


def test_restore_rng_requires_saved_rng_state(
    tmp_path,
) -> None:
    runtime = _RuntimeBundle()
    optimizer = torch.optim.SGD(
        runtime.parameters(),
        lr=0.1,
    )
    destination = (
        tmp_path
        / "checkpoint.pt"
    )
    save_training_checkpoint(
        destination,
        runtime_bundle=runtime,
        optimizer=optimizer,
        epoch=0,
        identity=_identity(),
        metrics={},
        include_rng_state=False,
    )

    with pytest.raises(
        ValueError,
        match="no RNG state",
    ):
        load_training_checkpoint(
            destination,
            runtime_bundle=(
                _RuntimeBundle()
            ),
            optimizer=None,
            expected_identity=(
                _identity()
            ),
            restore_rng=True,
        )
