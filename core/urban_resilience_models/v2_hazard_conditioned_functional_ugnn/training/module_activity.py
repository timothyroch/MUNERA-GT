"""Execution, optimizer, gradient, and sensitivity probes for V2.1 modules."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import math
from types import MethodType
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class ActivityModuleSpec:
    name: str
    module: nn.Module | None
    rich_methods: tuple[str, ...] = ()
    enabled_by_configuration: bool = True
    note: str = ""


@dataclass(slots=True)
class _ExecutionState:
    call_count: int = 0
    output_squared_norm: float = 0.0


def _tensor_squared_norm(value: Any, seen: set[int] | None = None) -> float:
    """Recursively summarize tensor outputs without retaining autograd graphs."""

    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return 0.0
    seen.add(identity)
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if not tensor.is_floating_point() and not tensor.is_complex():
            tensor = tensor.to(torch.float32)
        return float(tensor.square().sum().cpu().item())
    if is_dataclass(value) and not isinstance(value, type):
        return sum(
            _tensor_squared_norm(getattr(value, item.name), seen) for item in fields(value)
        )
    if isinstance(value, Mapping):
        return sum(_tensor_squared_norm(item, seen) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_tensor_squared_norm(item, seen) for item in value)
    return 0.0


class ModuleActivityProbe:
    """Probe normal ``__call__`` and orchestration methods invoked directly.

    Several mature UGNN modules are called through ``forward_with_run`` or
    ``orchestrate_with_run`` rather than ``nn.Module.__call__``.  Normal forward
    hooks alone would falsely label those components inactive, so this probe
    wraps the declared rich methods in addition to registering hooks.
    """

    def __init__(self, specs: Sequence[ActivityModuleSpec]) -> None:
        self.specs = tuple(specs)
        self.states = {spec.name: _ExecutionState() for spec in self.specs}
        self._hook_handles: list[Any] = []
        self._restorations: list[tuple[nn.Module, str, bool, Any]] = []

    def _record(self, name: str, output: Any) -> None:
        state = self.states[name]
        state.call_count += 1
        state.output_squared_norm += _tensor_squared_norm(output)

    def __enter__(self) -> "ModuleActivityProbe":
        for spec in self.specs:
            module = spec.module
            if module is None:
                continue

            def hook(_module, _inputs, output, *, name=spec.name):
                self._record(name, output)

            self._hook_handles.append(module.register_forward_hook(hook))
            for method_name in spec.rich_methods:
                if not hasattr(module, method_name):
                    continue
                original = getattr(module, method_name)
                if not callable(original):
                    continue

                def wrapped(_self, *args, __original=original, __name=spec.name, **kwargs):
                    output = __original(*args, **kwargs)
                    self._record(__name, output)
                    return output

                had_instance_attribute = method_name in module.__dict__
                previous_instance_value = module.__dict__.get(method_name)
                self._restorations.append(
                    (
                        module,
                        method_name,
                        had_instance_attribute,
                        previous_instance_value,
                    )
                )
                setattr(module, method_name, MethodType(wrapped, module))
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        for handle in self._hook_handles:
            handle.remove()
        for module, method_name, had_instance_attribute, previous in reversed(
            self._restorations
        ):
            if had_instance_attribute:
                setattr(module, method_name, previous)
            else:
                delattr(module, method_name)

    def report(
        self,
        *,
        optimizer: torch.optim.Optimizer | None,
    ) -> list[dict[str, Any]]:
        optimizer_ids = (
            {
                id(parameter)
                for group in optimizer.param_groups
                for parameter in group["params"]
            }
            if optimizer is not None
            else set()
        )
        rows: list[dict[str, Any]] = []
        for spec in self.specs:
            module = spec.module
            state = self.states[spec.name]
            parameters = tuple(module.parameters()) if module is not None else ()
            trainable = tuple(parameter for parameter in parameters if parameter.requires_grad)
            gradients = tuple(
                parameter.grad.detach()
                for parameter in trainable
                if parameter.grad is not None
            )
            gradient_norm = math.sqrt(
                sum(float(gradient.square().sum().cpu().item()) for gradient in gradients)
            )
            optimizer_included = bool(trainable) and all(
                id(parameter) in optimizer_ids for parameter in trainable
            )
            if module is None:
                status = "not_instantiated"
            elif not spec.enabled_by_configuration:
                status = "inactive_by_configuration"
            elif state.call_count == 0:
                status = "not_called"
            elif not trainable:
                status = "forward_only_no_trainable_parameters"
            elif not optimizer_included:
                status = "called_but_not_in_optimizer"
            elif gradient_norm == 0.0:
                status = "called_optimizer_included_zero_gradient"
            else:
                status = "active_nonzero_gradient"
            rows.append(
                {
                    "module": spec.name,
                    "instantiated": module is not None,
                    "enabled_by_configuration": spec.enabled_by_configuration,
                    "parameter_count": sum(parameter.numel() for parameter in parameters),
                    "trainable_parameter_count": sum(
                        parameter.numel() for parameter in trainable
                    ),
                    "optimizer_included": optimizer_included,
                    "forward_fired": state.call_count > 0,
                    "forward_call_count": state.call_count,
                    "output_norm": math.sqrt(state.output_squared_norm),
                    "gradient_tensor_count": len(gradients),
                    "gradient_norm": gradient_norm,
                    "status": status,
                    "note": spec.note,
                }
            )
        return rows


def _named_module(root: nn.Module, path: str) -> nn.Module | None:
    return dict(root.named_modules()).get(path)


def v21_activity_module_specs(runtime_bundle: Any) -> tuple[ActivityModuleSpec, ...]:
    model = runtime_bundle.complete_model
    base = model.base_model
    message_enabled = bool(base.message_passing_enabled)
    temporal_relation = getattr(model, "temporal_relation", None)
    edge_attention = next(
        (
            module
            for name, module in base.message_passing_pipeline.named_modules()
            if name.endswith("edge_attention")
        ),
        None,
    )
    relation_gate = next(
        (
            module
            for name, module in base.message_passing_pipeline.named_modules()
            if name.endswith("relation_gate")
        ),
        None,
    )
    return (
        ActivityModuleSpec(
            "hazard_embedding",
            runtime_bundle.hazard_embedding,
            rich_methods=("lookup_graph_hazards_for_nodes",),
        ),
        ActivityModuleSpec("hazard_query_encoder", runtime_bundle.hazard_query_encoder),
        ActivityModuleSpec(
            "generic_historical_memory",
            _named_module(
                base,
                "node_state_pipeline.urban_memory_encoder",
            ),
            rich_methods=("forward_with_run", "encode_with_run"),
        ),
        ActivityModuleSpec(
            "pointwise_temporal_encoder",
            _named_module(
                base,
                "node_state_pipeline.urban_memory_encoder.sequence_encoder",
            ),
        ),
        ActivityModuleSpec(
            "generic_temporal_pooler",
            _named_module(
                base,
                "node_state_pipeline.urban_memory_encoder.temporal_pooler",
            ),
        ),
        ActivityModuleSpec(
            "hazard_queried_memory",
            _named_module(
                base,
                "node_state_pipeline.hazard_memory_orchestrator",
            ),
            rich_methods=("orchestrate_with_run",),
        ),
        ActivityModuleSpec(
            "node_state_fusion_current_residual",
            _named_module(base, "node_state_pipeline.node_state_fusion"),
        ),
        ActivityModuleSpec(
            "graph_message_passing",
            base.message_passing_pipeline,
            rich_methods=("forward_with_run",),
            enabled_by_configuration=message_enabled,
            note="disabled passthrough in no-edge mode",
        ),
        ActivityModuleSpec(
            "edge_attention",
            edge_attention,
            enabled_by_configuration=message_enabled and edge_attention is not None,
        ),
        ActivityModuleSpec(
            "relation_gate",
            relation_gate,
            enabled_by_configuration=message_enabled and relation_gate is not None,
        ),
        ActivityModuleSpec(
            "base_calibration_readout",
            base.readout,
            rich_methods=("forward_with_run", "predict_tensor"),
        ),
        ActivityModuleSpec("ordered_temporal_encoder", model.ordered_temporal_encoder),
        ActivityModuleSpec("autoregressive_encoder", model.autoregressive_encoder),
        ActivityModuleSpec(
            "factorized_month_level_branch",
            model.factorized_readout.month_level_branch,
        ),
        ActivityModuleSpec(
            "tract_ranking_branch",
            model.factorized_readout.tract_ranking_branch,
        ),
        ActivityModuleSpec(
            "graph_delta_mixer",
            model.graph_delta_mixer,
            enabled_by_configuration=message_enabled,
            note="candidate equals no-edge state when graph messaging is disabled",
        ),
        ActivityModuleSpec(
            "temporal_lag1_relation",
            temporal_relation,
            enabled_by_configuration=temporal_relation is not None,
            note=(
                "separate Stage04 causal residual; never consumes source targets"
            ),
        ),
        ActivityModuleSpec(
            "temporal_lag1_relation_transform",
            (
                None
                if temporal_relation is None
                else temporal_relation.relation_transform
            ),
            enabled_by_configuration=temporal_relation is not None,
        ),
        ActivityModuleSpec(
            "temporal_lag1_edge_attention",
            (
                None
                if temporal_relation is None
                else temporal_relation.edge_attention
            ),
            enabled_by_configuration=temporal_relation is not None,
            note="sigmoid attention remains learnable with one incoming lag edge",
        ),
        ActivityModuleSpec(
            "temporal_lag1_relation_gate",
            (
                None
                if temporal_relation is None
                else temporal_relation.relation_gate
            ),
            enabled_by_configuration=temporal_relation is not None,
        ),
        ActivityModuleSpec(
            "temporal_lag1_delta_mixer",
            (
                None
                if temporal_relation is None
                else temporal_relation.delta_mixer
            ),
            enabled_by_configuration=temporal_relation is not None,
            note="tanh parameterization has an exact zero with nonzero derivative",
        ),
    )


def gradient_cosine_similarity(
    losses: Mapping[str, torch.Tensor],
    parameters: Sequence[nn.Parameter],
) -> dict[str, dict[str, float | None]]:
    """Return objective-gradient cosine similarity without changing gradients."""

    vectors: dict[str, tuple[torch.Tensor | None, ...]] = {}
    for name, loss in losses.items():
        vectors[name] = torch.autograd.grad(
            loss,
            tuple(parameters),
            retain_graph=True,
            allow_unused=True,
        )
    result: dict[str, dict[str, float | None]] = {}
    for left_name, left in vectors.items():
        result[left_name] = {}
        for right_name, right in vectors.items():
            dot = 0.0
            left_norm = 0.0
            right_norm = 0.0
            for left_gradient, right_gradient in zip(left, right, strict=True):
                if left_gradient is not None:
                    left_norm += float(left_gradient.detach().square().sum().cpu().item())
                if right_gradient is not None:
                    right_norm += float(right_gradient.detach().square().sum().cpu().item())
                if left_gradient is not None and right_gradient is not None:
                    dot += float(
                        (left_gradient.detach() * right_gradient.detach()).sum().cpu().item()
                    )
            denominator = math.sqrt(left_norm * right_norm)
            result[left_name][right_name] = (
                None if denominator == 0.0 else dot / denominator
            )
    return result


__all__ = (
    "ActivityModuleSpec",
    "ModuleActivityProbe",
    "gradient_cosine_similarity",
    "v21_activity_module_specs",
)
