"""Additive factory helpers for the Stage 05i residual-family adapter.

The helpers operate on an already-built or already-loaded G2.2 control runtime.
They never rewrite the original G2.2 or Stage-05g factories.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch import nn

from ..fusion.component_projection import ComponentProjection
from ..fusion.residual_family_current_encoder import ResidualFamilyCurrentEncoder
from .g22_family_encoder_factory import (
    CONTROL_ARCHITECTURE_SHA256,
    STATIC_ENCODER_MODULE_PATH,
    _construct_without_advancing_outer_rng,
    load_family_encoder_spec,
)

RESIDUAL_FAMILY_FACTORY_SCHEMA_VERSION = "1.0.0"


def _canonical_hash(value: Any) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def static_state_projection(complete_model: nn.Module) -> ComponentProjection:
    projection = (
        complete_model.base_model.node_state_pipeline.node_state_fusion
        .fusion_algorithm.component_projections["static_state"]
    )
    if not isinstance(projection, ComponentProjection):
        raise TypeError("static_state is not projection-compatible.")
    return projection


def replace_with_residual_family_adapter(
    complete_model: nn.Module,
    adapter: ResidualFamilyCurrentEncoder,
) -> ComponentProjection:
    fusion = complete_model.base_model.node_state_pipeline.node_state_fusion.fusion_algorithm
    current = fusion.component_projections["static_state"]
    if isinstance(current, ResidualFamilyCurrentEncoder):
        raise RuntimeError("A residual-family adapter is already installed.")
    if not isinstance(current, ComponentProjection):
        raise TypeError("Frozen static_state projection is not a ComponentProjection.")
    if current.input_dim != adapter.input_dim or current.output_dim != adapter.output_dim:
        raise ValueError("Residual adapter violates the frozen 890 -> 64 boundary.")
    fusion.component_projections["static_state"] = adapter
    return current


def freeze_all_inherited_parameters(runtime_bundle: Any) -> None:
    for module in runtime_bundle.state_modules().values():
        for parameter in module.parameters():
            parameter.requires_grad_(False)


def set_inherited_parameters_trainable(runtime_bundle: Any, trainable: bool) -> None:
    if not isinstance(trainable, bool):
        raise TypeError("trainable must be Boolean.")
    adapter = residual_family_adapter(runtime_bundle)
    residual_ids = {id(parameter) for parameter in adapter.residual_encoder.parameters()}
    for module in runtime_bundle.state_modules().values():
        for parameter in module.parameters():
            if id(parameter) not in residual_ids:
                parameter.requires_grad_(trainable)
    adapter.set_anchor_trainable(trainable)


def residual_family_adapter(runtime_bundle: Any) -> ResidualFamilyCurrentEncoder:
    projection = static_state_projection(runtime_bundle.complete_model)
    if not isinstance(projection, ResidualFamilyCurrentEncoder):
        raise RuntimeError("Runtime bundle does not contain the Stage 05i residual adapter.")
    return projection


@dataclass(slots=True)
class G22ResidualFamilyRuntimeBundle:
    hazard_embedding: nn.Module
    hazard_query_encoder: nn.Module
    complete_model: nn.Module
    config: Any
    family_encoder_initialization_seed: int
    residual_architecture_sha256: str

    def state_modules(self) -> dict[str, nn.Module]:
        return {
            "hazard_embedding": self.hazard_embedding,
            "hazard_query_encoder": self.hazard_query_encoder,
            "complete_model": self.complete_model,
        }

    def parameters(self) -> Iterable[nn.Parameter]:
        seen: set[int] = set()
        for module in self.state_modules().values():
            for parameter in module.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield parameter

    def train(self, mode: bool = True) -> "G22ResidualFamilyRuntimeBundle":
        for module in self.state_modules().values():
            module.train(mode)
        return self

    @property
    def residual_adapter(self) -> ResidualFamilyCurrentEncoder:
        return residual_family_adapter(self)

    @property
    def family_encoder(self) -> nn.Module:
        return self.residual_adapter.residual_encoder

    def residual_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(self.residual_adapter.residual_encoder.parameters())

    def inherited_parameters(self) -> tuple[nn.Parameter, ...]:
        residual_ids = {id(parameter) for parameter in self.residual_parameters()}
        return tuple(parameter for parameter in self.parameters() if id(parameter) not in residual_ids)


def residual_architecture_identity(adapter: ResidualFamilyCurrentEncoder) -> dict[str, Any]:
    return {
        "schema_version": RESIDUAL_FAMILY_FACTORY_SCHEMA_VERSION,
        "control_architecture_sha256": CONTROL_ARCHITECTURE_SHA256,
        "replacement_module_path": STATIC_ENCODER_MODULE_PATH,
        "residual_adapter_architecture": adapter.architecture_dict(),
    }


def residual_architecture_sha256(adapter: ResidualFamilyCurrentEncoder) -> str:
    return _canonical_hash(residual_architecture_identity(adapter))


def attach_residual_family_adapter(
    control_runtime_bundle: Any,
    *,
    registry_root: Path,
    random_seed: int,
    residual_enabled: bool = True,
    freeze_inherited: bool = True,
    family_dropout: float = 0.0,
) -> G22ResidualFamilyRuntimeBundle:
    """Attach a zero-output family residual to a loaded control runtime."""
    current = static_state_projection(control_runtime_bundle.complete_model)
    if isinstance(current, ResidualFamilyCurrentEncoder):
        raise RuntimeError("Control runtime is already residualized.")
    spec = load_family_encoder_spec(Path(registry_root), dropout=family_dropout)
    family_encoder, family_seed = _construct_without_advancing_outer_rng(
        spec=spec,
        random_seed=int(random_seed),
        device=current.device,
        dtype=current.dtype,
    )
    devices: list[int] = []
    if current.device.type == "cuda":
        devices = [current.device.index if current.device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(family_seed)
        if current.device.type == "cuda":
            torch.cuda.manual_seed_all(family_seed)
        adapter = ResidualFamilyCurrentEncoder(
            anchor_projection=current,
            family_spec=spec,
            residual_enabled=residual_enabled,
            freeze_anchor=freeze_inherited,
        ).to(device=current.device, dtype=current.dtype)
    adapter.residual_encoder.load_state_dict(family_encoder.state_dict(), strict=True)
    adapter.zero_residual_output_projection()
    replace_with_residual_family_adapter(control_runtime_bundle.complete_model, adapter)

    runtime = G22ResidualFamilyRuntimeBundle(
        hazard_embedding=control_runtime_bundle.hazard_embedding,
        hazard_query_encoder=control_runtime_bundle.hazard_query_encoder,
        complete_model=control_runtime_bundle.complete_model,
        config=control_runtime_bundle.config,
        family_encoder_initialization_seed=family_seed,
        residual_architecture_sha256=residual_architecture_sha256(adapter),
    )
    if freeze_inherited:
        freeze_all_inherited_parameters(runtime)
        adapter.set_residual_trainable(True)
        adapter.set_anchor_trainable(False)
    return runtime



def add_residual_optimizer_group(
    optimizer: torch.optim.Optimizer,
    runtime_bundle: G22ResidualFamilyRuntimeBundle,
    *,
    residual_learning_rate: float,
    residual_enabled: bool,
) -> Mapping[str, Any]:
    """Add the new residual parameters while preserving inherited AdamW state.

    The existing optimizer is expected to have been loaded from the mature
    monolithic checkpoint before the residual adapter was attached.  Its first
    group and state remain untouched; one new group is appended for parameters
    that did not exist in the anchor checkpoint.
    """
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("Stage 05i requires the loaded anchor AdamW optimizer.")
    lr = float(residual_learning_rate)
    if not torch.isfinite(torch.tensor(lr)) or lr < 0.0:
        raise ValueError("residual_learning_rate must be finite and nonnegative.")
    residual_parameters = list(runtime_bundle.residual_parameters())
    existing_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    overlap = [parameter for parameter in residual_parameters if id(parameter) in existing_ids]
    if overlap:
        raise RuntimeError("Residual parameters already exist in the loaded optimizer.")
    runtime_bundle.residual_adapter.set_residual_trainable(bool(residual_enabled))
    template = optimizer.param_groups[0]
    group = {
        "params": residual_parameters,
        "lr": lr if residual_enabled else 0.0,
        "betas": template.get("betas", (0.9, 0.999)),
        "eps": template.get("eps", 1.0e-8),
        "weight_decay": template.get("weight_decay", 0.0),
        "amsgrad": template.get("amsgrad", False),
        "maximize": template.get("maximize", False),
        "foreach": template.get("foreach", None),
        "capturable": template.get("capturable", False),
        "differentiable": template.get("differentiable", False),
        "fused": template.get("fused", None),
    }
    optimizer.add_param_group(group)
    return {
        "optimizer_type": type(optimizer).__name__,
        "parameter_group_count": len(optimizer.param_groups),
        "inherited_group_parameter_count": sum(p.numel() for p in optimizer.param_groups[0]["params"]),
        "residual_group_parameter_count": sum(p.numel() for p in optimizer.param_groups[-1]["params"]),
        "residual_group_learning_rate": float(optimizer.param_groups[-1]["lr"]),
        "residual_enabled": bool(residual_enabled),
        "inherited_optimizer_state_entry_count": len(optimizer.state),
        "new_residual_state_entry_count": sum(1 for p in residual_parameters if p in optimizer.state),
        "inherited_state_preserved": True,
    }

def parameter_partition(runtime_bundle: G22ResidualFamilyRuntimeBundle) -> Mapping[str, Any]:
    residual = runtime_bundle.residual_parameters()
    inherited = runtime_bundle.inherited_parameters()
    residual_ids = {id(parameter) for parameter in residual}
    inherited_ids = {id(parameter) for parameter in inherited}
    if residual_ids & inherited_ids:
        raise RuntimeError("Residual and inherited parameter partitions overlap.")
    all_ids = {id(parameter) for parameter in runtime_bundle.parameters()}
    if all_ids != residual_ids | inherited_ids:
        raise RuntimeError("Parameter partition does not cover the runtime.")
    return {
        "residual_parameter_count": sum(parameter.numel() for parameter in residual),
        "inherited_parameter_count": sum(parameter.numel() for parameter in inherited),
        "total_parameter_count": sum(parameter.numel() for parameter in runtime_bundle.parameters()),
        "residual_trainable_count": sum(parameter.numel() for parameter in residual if parameter.requires_grad),
        "inherited_trainable_count": sum(parameter.numel() for parameter in inherited if parameter.requires_grad),
        "disjoint": True,
        "complete": True,
    }


__all__ = (
    "G22ResidualFamilyRuntimeBundle",
    "add_residual_optimizer_group",
    "attach_residual_family_adapter",
    "freeze_all_inherited_parameters",
    "parameter_partition",
    "replace_with_residual_family_adapter",
    "residual_architecture_identity",
    "residual_architecture_sha256",
    "residual_family_adapter",
    "set_inherited_parameters_trainable",
    "static_state_projection",
)
