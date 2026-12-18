"""Fingerprint-aware, resume-capable checkpoints for Stage 04 training."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Final, Mapping, Sequence

import torch

try:
    import numpy as np
except ImportError:  # pragma: no cover - NumPy is expected in the project env.
    np = None  # type: ignore[assignment]


CHECKPOINT_SCHEMA_VERSION: Final[str] = "1.1"
SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS: Final[tuple[str, ...]] = (
    "1.0",
    CHECKPOINT_SCHEMA_VERSION,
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
    value: int,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
    ):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _normalize_metrics(
    metrics: Mapping[str, float],
) -> dict[str, float]:
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping.")

    normalized: dict[str, float] = {}
    for name, value in metrics.items():
        _require_nonempty_string("metric name", name)
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(
                f"Metric {name!r} must be finite."
            )
        normalized[name] = numeric
    return normalized


def _normalize_optional_mapping(
    name: str,
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping or None.")
    return dict(value)


def canonical_identity_fingerprint(
    identity: Mapping[str, Any],
) -> str:
    """Return the stable SHA-256 identity used for compatibility checks."""

    if not isinstance(identity, Mapping):
        raise TypeError("identity must be a mapping.")

    return hashlib.sha256(
        json.dumps(
            dict(identity),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def capture_rng_state(
    *,
    data_loader_generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """
    Capture process RNG state required for deterministic continuation.

    A dedicated DataLoader generator is not part of Torch's global CPU RNG and
    must therefore be supplied explicitly when train shuffling uses one.
    """

    if (
        data_loader_generator is not None
        and not isinstance(
            data_loader_generator,
            torch.Generator,
        )
    ):
        raise TypeError(
            "data_loader_generator must be a torch.Generator or None."
        )

    numpy_state = (
        None
        if np is None
        else np.random.get_state()
    )
    cuda_states = (
        tuple(
            state.detach().cpu().clone()
            for state in torch.cuda.get_rng_state_all()
        )
        if torch.cuda.is_available()
        else ()
    )

    return {
        "python_random_state": random.getstate(),
        "numpy_random_state": numpy_state,
        "torch_cpu_rng_state": (
            torch.get_rng_state()
            .detach()
            .cpu()
            .clone()
        ),
        "torch_cuda_rng_states": cuda_states,
        "data_loader_generator_state": (
            None
            if data_loader_generator is None
            else (
                data_loader_generator
                .get_state()
                .detach()
                .cpu()
                .clone()
            )
        ),
    }


def restore_rng_state(
    rng_state: Mapping[str, Any],
    *,
    data_loader_generator: torch.Generator | None = None,
    strict_cuda: bool = True,
) -> None:
    """Restore a state produced by :func:`capture_rng_state`."""

    if not isinstance(rng_state, Mapping):
        raise TypeError("rng_state must be a mapping.")
    if not isinstance(strict_cuda, bool):
        raise TypeError("strict_cuda must be Boolean.")
    if (
        data_loader_generator is not None
        and not isinstance(
            data_loader_generator,
            torch.Generator,
        )
    ):
        raise TypeError(
            "data_loader_generator must be a torch.Generator or None."
        )

    required = {
        "python_random_state",
        "numpy_random_state",
        "torch_cpu_rng_state",
        "torch_cuda_rng_states",
        "data_loader_generator_state",
    }
    missing = required - set(rng_state)
    if missing:
        raise ValueError(
            "Checkpoint RNG state is incomplete; missing "
            f"{tuple(sorted(missing))!r}."
        )

    random.setstate(
        rng_state["python_random_state"]
    )

    numpy_state = rng_state[
        "numpy_random_state"
    ]
    if numpy_state is not None:
        if np is None:
            raise RuntimeError(
                "Checkpoint contains NumPy RNG state, but NumPy is "
                "not installed."
            )
        np.random.set_state(numpy_state)

    cpu_state = rng_state[
        "torch_cpu_rng_state"
    ]
    if not isinstance(cpu_state, torch.Tensor):
        raise TypeError(
            "torch_cpu_rng_state must be a tensor."
        )
    torch.set_rng_state(
        cpu_state.detach().cpu()
    )

    saved_cuda_states = tuple(
        rng_state["torch_cuda_rng_states"]
    )
    if saved_cuda_states:
        if not torch.cuda.is_available():
            if strict_cuda:
                raise RuntimeError(
                    "Checkpoint contains CUDA RNG state, but CUDA is "
                    "unavailable."
                )
        else:
            current_device_count = (
                torch.cuda.device_count()
            )
            if (
                strict_cuda
                and len(saved_cuda_states)
                != current_device_count
            ):
                raise ValueError(
                    "Checkpoint CUDA RNG state count differs from the "
                    "current CUDA device count."
                )
            states_to_restore = (
                saved_cuda_states
                if len(saved_cuda_states)
                == current_device_count
                else saved_cuda_states[
                    :current_device_count
                ]
            )
            if len(states_to_restore) == (
                current_device_count
            ):
                torch.cuda.set_rng_state_all(
                    [
                        state.detach().cpu()
                        for state in states_to_restore
                    ]
                )

    loader_state = rng_state[
        "data_loader_generator_state"
    ]
    if loader_state is not None:
        if data_loader_generator is None:
            raise ValueError(
                "Checkpoint contains a DataLoader generator state, but "
                "no data_loader_generator was supplied for restoration."
            )
        if not isinstance(
            loader_state,
            torch.Tensor,
        ):
            raise TypeError(
                "data_loader_generator_state must be a tensor."
            )
        data_loader_generator.set_state(
            loader_state.detach().cpu()
        )


def _validate_training_selection_state(
    *,
    best_validation_metric: float | None,
    best_epoch: int | None,
    early_stopping_counter: int,
) -> tuple[
    float | None,
    int | None,
    int,
]:
    if (
        best_validation_metric is None
    ) != (best_epoch is None):
        raise ValueError(
            "best_validation_metric and best_epoch must either both "
            "be present or both be absent."
        )

    normalized_best: float | None = None
    if best_validation_metric is not None:
        normalized_best = float(
            best_validation_metric
        )
        if not math.isfinite(normalized_best):
            raise ValueError(
                "best_validation_metric must be finite."
            )
        _require_nonnegative_int(
            "best_epoch",
            best_epoch,
        )

    _require_nonnegative_int(
        "early_stopping_counter",
        early_stopping_counter,
    )
    return (
        normalized_best,
        best_epoch,
        early_stopping_counter,
    )


def _scheduler_state_dict(
    scheduler: Any | None,
) -> dict[str, Any] | None:
    if scheduler is None:
        return None
    state_dict = getattr(
        scheduler,
        "state_dict",
        None,
    )
    if not callable(state_dict):
        raise TypeError(
            "scheduler must expose a callable state_dict()."
        )
    state = state_dict()
    if not isinstance(state, Mapping):
        raise TypeError(
            "scheduler.state_dict() must return a mapping."
        )
    return dict(state)


def _load_scheduler_state(
    scheduler: Any,
    state: Mapping[str, Any],
) -> None:
    load_state_dict = getattr(
        scheduler,
        "load_state_dict",
        None,
    )
    if not callable(load_state_dict):
        raise TypeError(
            "scheduler must expose a callable load_state_dict()."
        )
    load_state_dict(dict(state))


def _atomic_torch_save(
    payload: Mapping[str, Any],
    destination: Path,
) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    temporary = destination.with_name(
        f".{destination.name}.tmp-{os.getpid()}"
    )

    try:
        torch.save(
            dict(payload),
            temporary,
        )
        temporary.replace(
            destination
        )
    finally:
        if temporary.exists():
            temporary.unlink()


def save_training_checkpoint(
    path: str | Path,
    *,
    runtime_bundle,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    identity: Mapping[str, Any],
    metrics: Mapping[str, float],
    scheduler: Any | None = None,
    best_validation_metric: float | None = None,
    best_epoch: int | None = None,
    early_stopping_counter: int = 0,
    training_history: Mapping[str, Any] | None = None,
    extra_state: Mapping[str, Any] | None = None,
    data_loader_generator: torch.Generator | None = None,
    include_rng_state: bool = True,
) -> Path:
    """
    Save an atomic, identity-bound Stage 04 checkpoint.

    The original Stage 03c call signature remains valid because every Stage 04
    field is optional.
    """

    if not isinstance(
        optimizer,
        torch.optim.Optimizer,
    ):
        raise TypeError(
            "optimizer must be a torch.optim.Optimizer."
        )
    _require_nonnegative_int("epoch", epoch)
    if not isinstance(
        include_rng_state,
        bool,
    ):
        raise TypeError(
            "include_rng_state must be Boolean."
        )

    (
        normalized_best,
        normalized_best_epoch,
        normalized_counter,
    ) = _validate_training_selection_state(
        best_validation_metric=(
            best_validation_metric
        ),
        best_epoch=best_epoch,
        early_stopping_counter=(
            early_stopping_counter
        ),
    )

    destination = Path(path)
    identity_payload = dict(identity)
    module_states = {
        name: module.state_dict()
        for name, module
        in runtime_bundle
        .state_modules()
        .items()
    }
    if not module_states:
        raise ValueError(
            "runtime_bundle.state_modules() returned no modules."
        )

    payload = {
        "schema_version": (
            CHECKPOINT_SCHEMA_VERSION
        ),
        "epoch": int(epoch),
        "identity": identity_payload,
        "identity_fingerprint": (
            canonical_identity_fingerprint(
                identity_payload
            )
        ),
        "metrics": _normalize_metrics(
            metrics
        ),
        "model_states": module_states,
        "optimizer_state": (
            optimizer.state_dict()
        ),
        "scheduler_state": (
            _scheduler_state_dict(
                scheduler
            )
        ),
        "training_selection_state": {
            "best_validation_metric": (
                normalized_best
            ),
            "best_epoch": (
                normalized_best_epoch
            ),
            "early_stopping_counter": (
                normalized_counter
            ),
        },
        "training_history": (
            _normalize_optional_mapping(
                "training_history",
                training_history,
            )
        ),
        "rng_state": (
            capture_rng_state(
                data_loader_generator=(
                    data_loader_generator
                )
            )
            if include_rng_state
            else None
        ),
        "extra_state": (
            _normalize_optional_mapping(
                "extra_state",
                extra_state,
            )
        ),
    }

    _atomic_torch_save(
        payload,
        destination,
    )
    return destination


def _load_payload(
    source: Path,
) -> dict[str, Any]:
    if not source.is_file():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {source}"
        )

    try:
        loaded = torch.load(
            source,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        loaded = torch.load(
            source,
            map_location="cpu",
        )

    if not isinstance(loaded, dict):
        raise ValueError(
            "Checkpoint root payload must be a dictionary."
        )
    return loaded


def _validate_identity(
    payload: Mapping[str, Any],
    expected_identity: Mapping[str, Any],
) -> None:
    observed_identity = payload.get(
        "identity"
    )
    if not isinstance(
        observed_identity,
        Mapping,
    ):
        raise ValueError(
            "Checkpoint contains no identity mapping."
        )

    observed_fingerprint = payload.get(
        "identity_fingerprint"
    )
    actual_observed_fingerprint = (
        canonical_identity_fingerprint(
            observed_identity
        )
    )
    if observed_fingerprint != (
        actual_observed_fingerprint
    ):
        raise ValueError(
            "Checkpoint identity fingerprint does not match its "
            "identity payload."
        )

    expected_payload = dict(
        expected_identity
    )
    expected_fingerprint = (
        canonical_identity_fingerprint(
            expected_payload
        )
    )
    if observed_fingerprint != (
        expected_fingerprint
    ):
        raise ValueError(
            "Checkpoint identity is incompatible with this runtime."
        )
    if dict(observed_identity) != (
        expected_payload
    ):
        raise ValueError(
            "Checkpoint identity payload differs from expectation."
        )


def load_training_checkpoint(
    path: str | Path,
    *,
    runtime_bundle,
    optimizer: torch.optim.Optimizer | None,
    expected_identity: Mapping[str, Any],
    scheduler: Any | None = None,
    data_loader_generator: torch.Generator | None = None,
    restore_rng: bool = False,
    strict_cuda_rng: bool = True,
    require_scheduler_state: bool = False,
) -> dict[str, Any]:
    """
    Restore model, optimizer, scheduler, and optionally all RNG states.

    Legacy Stage 03c schema ``1.0`` remains loadable. It has no scheduler,
    selection, history, or RNG state.
    """

    if (
        optimizer is not None
        and not isinstance(
            optimizer,
            torch.optim.Optimizer,
        )
    ):
        raise TypeError(
            "optimizer must be a torch.optim.Optimizer or None."
        )
    for name, value in (
        ("restore_rng", restore_rng),
        ("strict_cuda_rng", strict_cuda_rng),
        (
            "require_scheduler_state",
            require_scheduler_state,
        ),
    ):
        if not isinstance(value, bool):
            raise TypeError(
                f"{name} must be Boolean."
            )

    source = Path(path)
    payload = _load_payload(
        source
    )
    schema_version = payload.get(
        "schema_version"
    )
    if schema_version not in (
        SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS
    ):
        raise ValueError(
            "Checkpoint schema version is incompatible."
        )

    _validate_identity(
        payload,
        expected_identity,
    )

    states = payload.get(
        "model_states"
    )
    if not isinstance(states, dict):
        raise ValueError(
            "Checkpoint contains no model state mapping."
        )

    modules = (
        runtime_bundle
        .state_modules()
    )
    if set(states) != set(modules):
        raise ValueError(
            "Checkpoint module-state names are incompatible."
        )
    for name, module in modules.items():
        module.load_state_dict(
            states[name],
            strict=True,
        )

    if optimizer is not None:
        optimizer_state = payload.get(
            "optimizer_state"
        )
        if not isinstance(
            optimizer_state,
            Mapping,
        ):
            raise ValueError(
                "Checkpoint contains no optimizer state mapping."
            )
        optimizer.load_state_dict(
            dict(optimizer_state)
        )

    scheduler_state = payload.get(
        "scheduler_state"
    )
    if scheduler is not None:
        if not isinstance(
            scheduler_state,
            Mapping,
        ):
            raise ValueError(
                "A scheduler was supplied, but the checkpoint contains "
                "no scheduler state."
            )
        _load_scheduler_state(
            scheduler,
            scheduler_state,
        )
    elif (
        require_scheduler_state
        and not isinstance(
            scheduler_state,
            Mapping,
        )
    ):
        raise ValueError(
            "Checkpoint contains no required scheduler state."
        )

    if restore_rng:
        rng_state = payload.get(
            "rng_state"
        )
        if not isinstance(
            rng_state,
            Mapping,
        ):
            raise ValueError(
                "Checkpoint contains no RNG state to restore."
            )
        restore_rng_state(
            rng_state,
            data_loader_generator=(
                data_loader_generator
            ),
            strict_cuda=(
                strict_cuda_rng
            ),
        )

    return payload


def checkpoint_resume_state(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Extract normalized resume metadata from either supported schema.

    The next epoch is always ``saved_epoch + 1``.
    """

    if not isinstance(payload, Mapping):
        raise TypeError(
            "payload must be a mapping."
        )

    epoch = payload.get("epoch")
    _require_nonnegative_int(
        "checkpoint epoch",
        epoch,
    )

    selection = payload.get(
        "training_selection_state"
    )
    if selection is None:
        selection_payload = {
            "best_validation_metric": None,
            "best_epoch": None,
            "early_stopping_counter": 0,
        }
    elif isinstance(
        selection,
        Mapping,
    ):
        selection_payload = dict(
            selection
        )
    else:
        raise ValueError(
            "training_selection_state must be a mapping or None."
        )

    (
        best_value,
        best_epoch,
        counter,
    ) = _validate_training_selection_state(
        best_validation_metric=(
            selection_payload.get(
                "best_validation_metric"
            )
        ),
        best_epoch=(
            selection_payload.get(
                "best_epoch"
            )
        ),
        early_stopping_counter=int(
            selection_payload.get(
                "early_stopping_counter",
                0,
            )
        ),
    )

    return {
        "saved_epoch": epoch,
        "next_epoch": epoch + 1,
        "best_validation_metric": (
            best_value
        ),
        "best_epoch": best_epoch,
        "early_stopping_counter": (
            counter
        ),
        "training_history": (
            payload.get(
                "training_history"
            )
        ),
        "metrics": dict(
            payload.get(
                "metrics",
                {},
            )
        ),
    }


__all__ = (
    "CHECKPOINT_SCHEMA_VERSION",
    "SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS",
    "canonical_identity_fingerprint",
    "capture_rng_state",
    "restore_rng_state",
    "save_training_checkpoint",
    "load_training_checkpoint",
    "checkpoint_resume_state",
)
