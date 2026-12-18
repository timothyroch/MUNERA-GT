"""Frozen G2.2 paired CUDA schedule-smoke primitives.

The module is deliberately limited to the four-epoch paired smoke. It does not
implement the full five-seed experiment, model selection, test evaluation,
feature ablations, relation ablations, or multi-epoch visual production.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

ARCHITECTURE_CONFIG_HASH = (
    "9a8a5b510323ed1d3d72d2c798ddbbece72c8f1a5112f920a40c50dcf1105f19"
)
E007B_POLICY_CORE_SHA256 = (
    "2af398feacde7e0bf49a20d9d84fb2e01b301ee95a621c7a3b71f0e5a73c1dee"
)
E007B_POLICY_RELATIVE_PATH = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/v21_optimizer_cadence_exposure_core.py"
)
SMOKE_ARMS = (
    "full_composite_control",
    "exposure_restored_shared_alternation",
)
OBJECTIVES = ("calibration", "tract_ranking", "month_level")
OBJECTIVE_WEIGHTS = {
    "calibration": 0.50,
    "tract_ranking": 0.35,
    "month_level": 0.15,
}
ACTIVATION_EPOCH = 3
TOTAL_EPOCHS = 4
PREFIX_EPOCHS = (0, 1, 2)
EXPECTED_BATCHES_PER_EPOCH = 2
BATCH_SIZE_GRAPHS = 2


@dataclass(frozen=True, slots=True)
class PairedCudaScheduleSmokeConfig:
    schema_version: str = "1.0.0"
    architecture_config_hash: str = ARCHITECTURE_CONFIG_HASH
    e007b_policy_core_sha256: str = E007B_POLICY_CORE_SHA256
    seed: int = 42
    arms: tuple[str, ...] = SMOKE_ARMS
    epochs: tuple[int, ...] = (0, 1, 2, 3)
    shared_prefix_epochs: tuple[int, ...] = PREFIX_EPOCHS
    branch_epoch: int = ACTIVATION_EPOCH
    batches_per_epoch: int = EXPECTED_BATCHES_PER_EPOCH
    graph_batch_size: int = BATCH_SIZE_GRAPHS
    current_view: str = "g22_current_full"
    history_view: str = "full_311_era5_overflow"
    relation_view: str = "full_multi_relation"
    relation_names: tuple[str, ...] = (
        "spatial_adjacency",
        "d8_surface_flow",
        "shared_cuvette",
    )
    stable_relation_ids: tuple[int, ...] = (200, 210, 220)
    optimizer_name: str = "adamw"
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1.0e-8
    gradient_clip_norm: float = 1.0
    validation_graph_indices: tuple[int, ...] = (36,)

    def validate(self) -> None:
        if self.architecture_config_hash != ARCHITECTURE_CONFIG_HASH:
            raise ValueError("Frozen Stage 05a architecture hash changed.")
        if self.e007b_policy_core_sha256 != E007B_POLICY_CORE_SHA256:
            raise ValueError("Frozen E007B policy-core hash changed.")
        if self.seed != 42:
            raise ValueError("The paired CUDA smoke is frozen to seed 42.")
        if self.arms != SMOKE_ARMS:
            raise ValueError("Unexpected paired smoke arms.")
        if self.epochs != (0, 1, 2, 3):
            raise ValueError("The smoke is frozen to epochs 0 through 3.")
        if self.shared_prefix_epochs != PREFIX_EPOCHS or self.branch_epoch != 3:
            raise ValueError("The common prefix and branch boundary changed.")
        if self.batches_per_epoch != 2 or self.graph_batch_size != 2:
            raise ValueError("The paired smoke requires two two-graph batches per epoch.")
        if self.current_view != "g22_current_full":
            raise ValueError("Unexpected current view.")
        if self.history_view != "full_311_era5_overflow":
            raise ValueError("Unexpected history view.")
        if self.relation_view != "full_multi_relation":
            raise ValueError("Unexpected relation view.")
        if self.relation_names != (
            "spatial_adjacency", "d8_surface_flow", "shared_cuvette"
        ) or self.stable_relation_ids != (200, 210, 220):
            raise ValueError("Unexpected relation identity.")
        if self.optimizer_name != "adamw":
            raise ValueError("The smoke requires one shared AdamW state.")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.epsilon <= 0:
            raise ValueError("Invalid optimizer hyperparameters.")
        if self.gradient_clip_norm <= 0:
            raise ValueError("The gradient clip norm must be positive.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    )


def canonical_hash(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_e007b_policy_core(repo_root: Path) -> tuple[Any, Path]:
    path = (repo_root / E007B_POLICY_RELATIVE_PATH).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing authoritative E007B policy core: {path}")
    observed = sha256_file(path)
    if observed != E007B_POLICY_CORE_SHA256:
        raise RuntimeError(
            "E007B policy-core drift: "
            f"expected={E007B_POLICY_CORE_SHA256}, observed={observed}."
        )
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    module_name = "v22_smoke_authoritative_e007b_policy_core"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load E007B policy core: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if int(module.ACTIVATION_EPOCH) != ACTIVATION_EPOCH:
        raise RuntimeError("E007B activation epoch drifted.")
    if int(module.EXPECTED_SMOKE_BATCHES_PER_EPOCH) != EXPECTED_BATCHES_PER_EPOCH:
        raise RuntimeError("E007B smoke batch count drifted.")
    if "full_composite_control" not in module.ARMS:
        raise RuntimeError("E007B full-composite arm is absent.")
    if "exposure_restored_shared_alternation" not in module.ARMS:
        raise RuntimeError("E007B restored-alternation arm is absent.")
    return module, path


def resolve_policy_record(
    policy_core: Any,
    *,
    arm: str,
    epoch: int,
    batch_index: int,
) -> dict[str, Any]:
    """Resolve the exact E007B policy using a scalar sentinel gradient map."""
    sentinel = nn.Parameter(torch.zeros((), dtype=torch.float32))
    weighted = {
        objective: [
            torch.tensor(float(OBJECTIVE_WEIGHTS[objective]), dtype=torch.float32)
        ]
        for objective in OBJECTIVES
    }
    config = policy_core.CadenceExposureConfig()
    policy = policy_core.apply_batch_policy(
        arm=arm,
        epoch=int(epoch),
        batch_index=int(batch_index),
        weighted=weighted,
        parameters=[sentinel],
        config=config,
    )
    return policy_record_from_batch_policy(policy)



def policy_record_from_batch_policy(policy: Any) -> dict[str, Any]:
    return {
        "arm": str(policy.arm),
        "epoch": int(policy.epoch),
        "batch_index": int(policy.batch_index),
        "enabled": bool(policy.enabled),
        "selected_block": str(policy.selected_block),
        "optimizer_step_enabled": bool(policy.optimizer_step_enabled),
        "training_influence": {
            name: float(policy.training_influence[name]) for name in OBJECTIVES
        },
        "coefficient_multiplier": {
            name: float(policy.coefficient_multiplier[name]) for name in OBJECTIVES
        },
        "effective_coefficient": {
            name: float(policy.coefficient_multiplier[name])
            * float(OBJECTIVE_WEIGHTS[name])
            for name in OBJECTIVES
        },
        "reason": str(policy.reason),
    }


def extract_weighted_component_gradients(
    *,
    components: Mapping[str, torch.Tensor],
    parameters: Sequence[nn.Parameter],
) -> dict[str, list[torch.Tensor | None]]:
    if tuple(components) != OBJECTIVES:
        raise ValueError(
            f"Component order changed: expected={OBJECTIVES}, observed={tuple(components)}."
        )
    values: dict[str, list[torch.Tensor | None]] = {}
    for index, objective in enumerate(OBJECTIVES):
        component = components[objective]
        if component.ndim != 0:
            raise ValueError(f"Objective {objective!r} is not scalar.")
        gradients = torch.autograd.grad(
            float(OBJECTIVE_WEIGHTS[objective]) * component,
            tuple(parameters),
            retain_graph=index < len(OBJECTIVES) - 1,
            create_graph=False,
            allow_unused=True,
        )
        values[objective] = [
            None if gradient is None else gradient.detach().clone()
            for gradient in gradients
        ]
    return values


def real_gradient_policy(
    policy_core: Any,
    *,
    arm: str,
    epoch: int,
    batch_index: int,
    components: Mapping[str, torch.Tensor],
    parameters: Sequence[nn.Parameter],
) -> tuple[Any, dict[str, list[torch.Tensor | None]]]:
    weighted = extract_weighted_component_gradients(
        components=components,
        parameters=parameters,
    )
    policy = policy_core.apply_batch_policy(
        arm=arm,
        epoch=int(epoch),
        batch_index=int(batch_index),
        weighted=weighted,
        parameters=tuple(parameters),
        config=policy_core.CadenceExposureConfig(),
    )
    return policy, weighted


def gradient_collection_finite(
    values: Mapping[str, Sequence[torch.Tensor | None]] | Sequence[torch.Tensor | None],
) -> tuple[bool, int, int]:
    tensors: list[torch.Tensor] = []
    if isinstance(values, Mapping):
        for objective in OBJECTIVES:
            tensors.extend(value for value in values[objective] if value is not None)
    else:
        tensors.extend(value for value in values if value is not None)
    nonfinite = sum(not bool(torch.isfinite(value).all().item()) for value in tensors)
    return nonfinite == 0 and bool(tensors), len(tensors), int(nonfinite)


def assign_parameter_gradients(
    parameters: Sequence[nn.Parameter],
    gradients: Sequence[torch.Tensor | None],
) -> None:
    if len(parameters) != len(gradients):
        raise ValueError("Gradient count does not match the trainable parameter count.")
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = (
            torch.zeros_like(parameter)
            if gradient is None
            else gradient.detach().clone()
        )

def deterministic_batch_schedule(
    training_graph_indices: Sequence[int],
    *,
    seed: int,
    epoch_count: int = TOTAL_EPOCHS,
    batches_per_epoch: int = EXPECTED_BATCHES_PER_EPOCH,
    graph_batch_size: int = BATCH_SIZE_GRAPHS,
) -> dict[str, Any]:
    indices = tuple(int(value) for value in training_graph_indices)
    if len(indices) < batches_per_epoch * graph_batch_size:
        raise ValueError("Not enough training-eligible graph indices for the smoke.")
    if len(set(indices)) != len(indices):
        raise ValueError("Training graph indices must be unique.")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    epochs: list[dict[str, Any]] = []
    for epoch in range(epoch_count):
        permutation = torch.randperm(len(indices), generator=generator).tolist()
        full_order = [indices[position] for position in permutation]
        observed = full_order[: batches_per_epoch * graph_batch_size]
        batches = [
            observed[offset : offset + graph_batch_size]
            for offset in range(0, len(observed), graph_batch_size)
        ]
        epochs.append(
            {
                "epoch": epoch,
                "full_training_order": full_order,
                "observed_batches": batches,
            }
        )
    payload = {
        "schema_version": "1.0.0",
        "seed": int(seed),
        "generator": "torch.Generator(cpu) sequential randperm",
        "training_graph_indices": list(indices),
        "epoch_count": epoch_count,
        "batches_per_epoch": batches_per_epoch,
        "graph_batch_size": graph_batch_size,
        "epochs": epochs,
    }
    payload["schedule_sha256"] = canonical_hash(payload)
    return payload


def batch_for(schedule: Mapping[str, Any], epoch: int, batch_index: int) -> tuple[int, ...]:
    rows = schedule["epochs"][int(epoch)]["observed_batches"][int(batch_index)]
    return tuple(int(value) for value in rows)


def snapshot_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": copy.deepcopy(np.random.get_state()),
        "torch_cpu": torch.random.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()],
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(list(state["torch_cuda"]))


def rng_states_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    if left["python"] != right["python"]:
        return False
    left_np, right_np = left["numpy"], right["numpy"]
    if left_np[0] != right_np[0] or not np.array_equal(left_np[1], right_np[1]):
        return False
    if left_np[2:] != right_np[2:]:
        return False
    if not torch.equal(left["torch_cpu"], right["torch_cpu"]):
        return False
    return len(left["torch_cuda"]) == len(right["torch_cuda"]) and all(
        torch.equal(a, b) for a, b in zip(left["torch_cuda"], right["torch_cuda"])
    )


def bundle_state(bundle: Any, *, cpu: bool = True) -> dict[str, dict[str, torch.Tensor]]:
    output: dict[str, dict[str, torch.Tensor]] = {}
    for root, module in bundle.state_modules().items():
        output[root] = {}
        for name, value in module.state_dict().items():
            tensor = value.detach().clone()
            if cpu:
                tensor = tensor.cpu()
            output[root][name] = tensor
    return output


def load_bundle_state(bundle: Any, state: Mapping[str, Mapping[str, torch.Tensor]]) -> None:
    for root, module in bundle.state_modules().items():
        if root not in state:
            raise KeyError(f"Checkpoint is missing bundle root {root!r}.")
        module.load_state_dict(dict(state[root]), strict=True)


def tree_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.shape == right.shape and left.dtype == right.dtype and torch.equal(
            left.detach().cpu(), right.detach().cpu()
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            tree_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(
            tree_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def tree_fingerprint(value: Any) -> str:
    digest = sha256()

    def update(item: Any, path: str) -> None:
        digest.update(path.encode("utf-8"))
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode("utf-8"))
            digest.update(canonical_json(list(tensor.shape)).encode("utf-8"))
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, Mapping):
            for key in sorted(item, key=lambda value: str(value)):
                update(item[key], f"{path}.{key}")
        elif isinstance(item, (tuple, list)):
            for index, child in enumerate(item):
                update(child, f"{path}[{index}]")
        else:
            digest.update(repr(item).encode("utf-8"))

    update(value, "root")
    return digest.hexdigest()


def trainable_parameters(bundle: Any) -> tuple[nn.Parameter, ...]:
    return tuple(parameter for parameter in bundle.parameters() if parameter.requires_grad)


def build_adamw(bundle: Any, config: PairedCudaScheduleSmokeConfig) -> torch.optim.AdamW:
    parameters = trainable_parameters(bundle)
    if not parameters:
        raise RuntimeError("The frozen G2.2 runtime has no trainable parameters.")
    return torch.optim.AdamW(
        parameters,
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
        betas=tuple(float(value) for value in config.betas),
        eps=float(config.epsilon),
        amsgrad=False,
    )


def optimizer_state_summary(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    steps: list[float] = []
    exp_avg_sum = 0.0
    exp_avg_sq_sum = 0.0
    state_parameter_count = 0
    for state in optimizer.state.values():
        step = state.get("step")
        if step is not None:
            steps.append(float(step.detach().cpu().item()) if torch.is_tensor(step) else float(step))
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if torch.is_tensor(exp_avg):
            exp_avg_sum += float(exp_avg.detach().double().sum().cpu().item())
            state_parameter_count += 1
        if torch.is_tensor(exp_avg_sq):
            exp_avg_sq_sum += float(exp_avg_sq.detach().double().sum().cpu().item())
    return {
        "state_parameter_count": state_parameter_count,
        "step_min": None if not steps else min(steps),
        "step_max": None if not steps else max(steps),
        "step_unique_count": len(set(steps)),
        "exp_avg_sum": exp_avg_sum,
        "exp_avg_sq_sum": exp_avg_sq_sum,
    }


def advancement_record(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    expected_state_parameter_count: int | None = None,
) -> dict[str, Any]:
    before_step, after_step = before.get("step_max"), after.get("step_max")
    if before_step is None:
        observed_delta = 1.0 if after_step is not None else 0.0
    else:
        observed_delta = float(after_step) - float(before_step)
    moments_changed = not (
        float(before["exp_avg_sum"]) == float(after["exp_avg_sum"])
        and float(before["exp_avg_sq_sum"]) == float(after["exp_avg_sq_sum"])
    )
    synchronized_steps = (
        after.get("step_unique_count") == 1
        and after.get("step_min") == after.get("step_max")
    )
    state_count_exact = (
        expected_state_parameter_count is None
        or int(after.get("state_parameter_count", -1))
        == int(expected_state_parameter_count)
    )
    passed = (
        abs(observed_delta - 1.0) <= 1.0e-6
        and moments_changed
        and synchronized_steps
        and state_count_exact
    )
    return {
        "expected_step_delta": 1.0,
        "observed_step_delta": observed_delta,
        "moments_changed": moments_changed,
        "synchronized_parameter_step_counters": synchronized_steps,
        "state_parameter_count_exact": state_count_exact,
        "expected_state_parameter_count": expected_state_parameter_count,
        "pass": passed,
        "before": dict(before),
        "after": dict(after),
    }


def gradients_snapshot(bundle: Any) -> dict[str, torch.Tensor | None]:
    output: dict[str, torch.Tensor | None] = {}
    seen: set[int] = set()
    for root, module in bundle.state_modules().items():
        for name, parameter in module.named_parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            output[f"{root}.{name}"] = (
                None if parameter.grad is None else parameter.grad.detach().cpu().clone()
            )
    return output


def gradients_finite(bundle: Any) -> tuple[bool, int, int]:
    present = 0
    nonfinite = 0
    seen: set[int] = set()
    for module in bundle.state_modules().values():
        for parameter in module.parameters():
            if id(parameter) in seen or not parameter.requires_grad:
                continue
            seen.add(id(parameter))
            if parameter.grad is not None:
                present += 1
                if not bool(torch.isfinite(parameter.grad).all().item()):
                    nonfinite += 1
    return nonfinite == 0 and present > 0, present, nonfinite


def resolve_dotted(root: Any, path: str) -> Any:
    current = root
    for token in path.split("."):
        if isinstance(current, Mapping):
            current = current[token]
        elif token.isdigit() and isinstance(current, (tuple, list)):
            current = current[int(token)]
        else:
            current = getattr(current, token)
    return current


class RelationExecutionTracer:
    """Trace the actually executed vectorized per-relation transform.

    ``PerRelationTransform`` registers one ``nn.Linear`` per relation so that
    parameter identity remains explicit. Its forward path intentionally stacks
    those child weights and applies the transforms in one vectorized operation.
    Consequently, hooks on the child ``nn.Linear`` modules do not execute even
    though their parameters are used and receive gradients.

    Stage 05c therefore hooks the authoritative parent implementation that was
    already proven active by the Stage 05a hook registry. The real
    ``edge_relation_index`` argument is inspected to prove that every selected
    relation family participated in that executed vectorized call.
    """

    _CHILD_PATH_MARKER = ".relation_transforms."

    def __init__(self, bundle: Any, relation_rows: Sequence[Mapping[str, Any]]) -> None:
        self.bundle = bundle
        self.rows = [dict(row) for row in relation_rows]
        self.counts: dict[str, int] = {str(row["relation_name"]): 0 for row in self.rows}
        self.observed_edge_counts: dict[str, int] = {
            str(row["relation_name"]): 0 for row in self.rows
        }
        self._handles: list[Any] = []

    @classmethod
    def _implementation_path(cls, transform_module_path: str) -> str:
        if cls._CHILD_PATH_MARKER not in transform_module_path:
            raise ValueError(
                "Relation transform path does not identify a registered "
                f"per-relation child module: {transform_module_path!r}."
            )
        return transform_module_path.rsplit(cls._CHILD_PATH_MARKER, 1)[0]

    def __enter__(self) -> "RelationExecutionTracer":
        transform_paths = [str(row["transform_module_path"]) for row in self.rows]
        vectorized_paths = [
            path for path in transform_paths if self._CHILD_PATH_MARKER in path
        ]
        if not vectorized_paths:
            # Backward-compatible direct-module mode used only by focused synthetic
            # tests. The authoritative G2.2 architecture always takes the vectorized
            # path below.
            for row in self.rows:
                module = resolve_dotted(self.bundle, str(row["transform_module_path"]))
                relation_name = str(row["relation_name"])
                self._handles.append(
                    module.register_forward_hook(
                        lambda _module, _inputs, _output, name=relation_name: self.counts.__setitem__(
                            name, self.counts[name] + 1
                        )
                    )
                )
            return self
        if len(vectorized_paths) != len(transform_paths):
            raise RuntimeError(
                "Stage 05c relation rows mix vectorized and direct transform paths."
            )

        implementation_paths = {
            self._implementation_path(path) for path in vectorized_paths
        }
        if len(implementation_paths) != 1:
            raise RuntimeError(
                "Stage 05c relation rows do not share one vectorized transform "
                f"implementation: {sorted(implementation_paths)}."
            )
        implementation_path = next(iter(implementation_paths))
        module = resolve_dotted(self.bundle, implementation_path)

        def record_execution(
            _module: Any, inputs: tuple[Any, ...], output: Any
        ) -> None:
            if len(inputs) < 3 or not isinstance(inputs[2], torch.Tensor):
                raise RuntimeError(
                    "Vectorized relation-transform hook did not receive the "
                    "edge_relation_index tensor."
                )
            edge_relation_index = inputs[2]
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(
                    "Vectorized relation-transform hook produced a non-tensor output."
                )
            if output.shape[0] != edge_relation_index.numel():
                raise RuntimeError(
                    "Vectorized relation-transform output is not edge aligned: "
                    f"output_rows={output.shape[0]}, edges={edge_relation_index.numel()}."
                )
            for row in self.rows:
                relation_name = str(row["relation_name"])
                relation_index = int(row["relation_index"])
                edge_count = int(
                    (edge_relation_index == relation_index).sum().detach().cpu().item()
                )
                self.observed_edge_counts[relation_name] = edge_count
                if edge_count > 0:
                    self.counts[relation_name] += 1

        self._handles.append(module.register_forward_hook(record_execution))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def relation_parameter_gradient_audit(
    bundle: Any, relation_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in relation_rows:
        module = resolve_dotted(bundle, str(row["transform_module_path"]))
        gradients = [parameter.grad for parameter in module.parameters()]
        output.append(
            {
                "relation_name": str(row["relation_name"]),
                "stable_relation_id": int(row["stable_relation_id"]),
                "transform_module_path": str(row["transform_module_path"]),
                "gradient_tensor_count": sum(value is not None for value in gradients),
                "gradients_finite": all(
                    value is None or bool(torch.isfinite(value).all().item())
                    for value in gradients
                ),
                "gradient_max_abs": max(
                    [
                        0.0
                        if value is None or value.numel() == 0
                        else float(value.detach().abs().max().cpu().item())
                        for value in gradients
                    ],
                    default=0.0,
                ),
            }
        )
    return output


def coefficient_budget(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    multiplier_sum = {
        objective: sum(
            float(row[f"coefficient_multiplier__{objective}"]) for row in rows
        )
        for objective in OBJECTIVES
    }
    effective = {
        objective: multiplier_sum[objective] * OBJECTIVE_WEIGHTS[objective]
        for objective in OBJECTIVES
    }
    influence = {
        objective: sum(float(row[f"training_influence__{objective}"]) for row in rows)
        for objective in OBJECTIVES
    }
    return {
        "observed_batch_count": len(rows),
        "forward_evaluations": len(rows),
        "backward_evaluations": len(rows),
        "coefficient_multiplier_sum": multiplier_sum,
        "effective_cumulative_objective_coefficients": effective,
        "objective_influence_count": influence,
        "adamw_steps": sum(bool(row["adamw_step_executed"]) for row in rows),
    }


def checkpoint_payload(
    *,
    bundle: Any,
    optimizer: torch.optim.Optimizer,
    rng_state: Mapping[str, Any],
    arm: str,
    epoch: int,
    next_batch_index: int,
    schedule_sha256: str,
    config: PairedCudaScheduleSmokeConfig,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "architecture_config_hash": ARCHITECTURE_CONFIG_HASH,
        "e007b_policy_core_sha256": E007B_POLICY_CORE_SHA256,
        "smoke_config": config.to_dict(),
        "arm": str(arm),
        "epoch": int(epoch),
        "next_batch_index": int(next_batch_index),
        "schedule_sha256": str(schedule_sha256),
        "bundle_state": bundle_state(bundle, cpu=True),
        "optimizer_state": copy.deepcopy(optimizer.state_dict()),
        "rng_state": copy.deepcopy(dict(rng_state)),
    }


def save_checkpoint(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)
    return sha256_file(path)


def load_checkpoint(
    path: Path,
    *,
    bundle: Any,
    optimizer: torch.optim.Optimizer,
    config: PairedCudaScheduleSmokeConfig,
    schedule_sha256: str,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("architecture_config_hash") != ARCHITECTURE_CONFIG_HASH:
        raise RuntimeError("Checkpoint architecture identity changed.")
    if payload.get("e007b_policy_core_sha256") != E007B_POLICY_CORE_SHA256:
        raise RuntimeError("Checkpoint policy identity changed.")
    if payload.get("smoke_config") != config.to_dict():
        raise RuntimeError("Checkpoint smoke configuration changed.")
    if payload.get("schedule_sha256") != schedule_sha256:
        raise RuntimeError("Checkpoint loader schedule changed.")
    load_bundle_state(bundle, payload["bundle_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    restore_rng_state(payload["rng_state"])
    return payload


__all__ = (
    "ACTIVATION_EPOCH",
    "ARCHITECTURE_CONFIG_HASH",
    "BATCH_SIZE_GRAPHS",
    "E007B_POLICY_CORE_SHA256",
    "EXPECTED_BATCHES_PER_EPOCH",
    "OBJECTIVES",
    "OBJECTIVE_WEIGHTS",
    "PREFIX_EPOCHS",
    "PairedCudaScheduleSmokeConfig",
    "RelationExecutionTracer",
    "SMOKE_ARMS",
    "TOTAL_EPOCHS",
    "advancement_record",
    "assign_parameter_gradients",
    "batch_for",
    "build_adamw",
    "bundle_state",
    "canonical_hash",
    "canonical_json",
    "checkpoint_payload",
    "coefficient_budget",
    "deterministic_batch_schedule",
    "gradient_collection_finite",
    "gradients_finite",
    "gradients_snapshot",
    "load_bundle_state",
    "load_checkpoint",
    "load_e007b_policy_core",
    "extract_weighted_component_gradients",
    "optimizer_state_summary",
    "policy_record_from_batch_policy",
    "real_gradient_policy",
    "relation_parameter_gradient_audit",
    "resolve_dotted",
    "resolve_policy_record",
    "restore_rng_state",
    "rng_states_equal",
    "save_checkpoint",
    "sha256_file",
    "snapshot_rng_state",
    "trainable_parameters",
    "tree_equal",
    "tree_fingerprint",
)
