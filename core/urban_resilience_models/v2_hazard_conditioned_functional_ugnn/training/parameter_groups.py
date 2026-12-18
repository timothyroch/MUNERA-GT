"""Discriminative optimizer groups and phased unfreezing for V2.1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from torch import nn


@dataclass(frozen=True, slots=True)
class V21LearningRates:
    backbone: float = 1.0e-4
    existing_readout: float = 2.0e-4
    ordered_temporal: float = 1.0e-3
    autoregressive: float = 1.0e-3
    month_level: float = 1.0e-3
    tract_ranking: float = 1.0e-3
    graph_message_passing: float = 1.0e-3
    edge_conditioning: float = 1.0e-3
    graph_delta: float = 3.0e-3
    temporal_message_passing: float = 1.0e-3
    temporal_conditioning: float = 1.0e-3
    temporal_delta: float = 3.0e-3
    final_readout: float = 2.0e-4


@dataclass(slots=True)
class ParameterGroupBuild:
    optimizer_groups: list[dict]
    parameters_by_group: dict[str, tuple[nn.Parameter, ...]]
    names_by_group: dict[str, tuple[str, ...]]


GROUP_ORDER = (
    "backbone",
    "existing_readout",
    "ordered_temporal",
    "autoregressive",
    "month_level",
    "tract_ranking",
    "graph_message_passing",
    "edge_conditioning",
    "graph_delta",
    "temporal_message_passing",
    "temporal_conditioning",
    "temporal_delta",
    "final_readout",
)


def _classify(name: str) -> str:
    if ".temporal_relation.delta_mixer." in name:
        return "temporal_delta"
    if (
        ".temporal_relation.relation_gate." in name
        or ".temporal_relation.edge_attention." in name
    ):
        return "temporal_conditioning"
    if ".temporal_relation.relation_transform." in name:
        return "temporal_message_passing"
    if ".ordered_temporal_encoder." in name:
        return "ordered_temporal"
    if ".autoregressive_encoder." in name:
        return "autoregressive"
    if ".factorized_readout.month_level_branch." in name:
        return "month_level"
    if ".factorized_readout.tract_ranking_branch." in name:
        return "tract_ranking"
    if ".graph_delta_mixer." in name or "graph_delta_logit" in name:
        return "graph_delta"
    if ".base_model.message_passing_pipeline." in name:
        if ".edge_attention." in name or ".relation_gate." in name:
            return "edge_conditioning"
        return "graph_message_passing"
    if ".base_model.readout.output_layer." in name:
        return "final_readout"
    if ".base_model.readout." in name:
        return "existing_readout"
    return "backbone"


def _named_runtime_parameters(runtime_bundle: object) -> Iterable[tuple[str, nn.Parameter]]:
    seen: set[int] = set()
    for module_name, module in runtime_bundle.state_modules().items():
        for parameter_name, parameter in module.named_parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            yield f"{module_name}.{parameter_name}", parameter


def build_v21_parameter_groups(
    runtime_bundle: object,
    *,
    learning_rates: V21LearningRates = V21LearningRates(),
    weight_decay: float = 1.0e-4,
) -> ParameterGroupBuild:
    if weight_decay < 0.0:
        raise ValueError("weight_decay must be nonnegative.")
    parameters: dict[str, list[nn.Parameter]] = {name: [] for name in GROUP_ORDER}
    names: dict[str, list[str]] = {name: [] for name in GROUP_ORDER}
    for name, parameter in _named_runtime_parameters(runtime_bundle):
        group = _classify(name)
        parameters[group].append(parameter)
        names[group].append(name)

    optimizer_groups: list[dict] = []
    for group in GROUP_ORDER:
        if not parameters[group]:
            continue
        optimizer_groups.append(
            {
                "params": parameters[group],
                "lr": float(getattr(learning_rates, group)),
                "weight_decay": float(weight_decay),
                "name": group,
            }
        )
    observed = sum(len(group["params"]) for group in optimizer_groups)
    expected = sum(1 for _ in runtime_bundle.parameters())
    if observed != expected:
        raise RuntimeError(
            f"Parameter grouping lost or duplicated tensors: {observed} vs {expected}."
        )
    return ParameterGroupBuild(
        optimizer_groups=optimizer_groups,
        parameters_by_group={name: tuple(values) for name, values in parameters.items()},
        names_by_group={name: tuple(values) for name, values in names.items()},
    )


def set_v21_training_phase(groups: ParameterGroupBuild, phase: str) -> None:
    """Apply the requested residual-specialist or joint fine-tuning phase."""

    if phase not in ("specialist_residual", "joint"):
        raise ValueError("phase must be 'specialist_residual' or 'joint'.")
    frozen_during_specialist = {"backbone", "existing_readout", "final_readout"}
    for group, parameters in groups.parameters_by_group.items():
        trainable = phase == "joint" or group not in frozen_during_specialist
        for parameter in parameters:
            parameter.requires_grad_(trainable)


__all__ = (
    "GROUP_ORDER",
    "ParameterGroupBuild",
    "V21LearningRates",
    "build_v21_parameter_groups",
    "set_v21_training_phase",
)
