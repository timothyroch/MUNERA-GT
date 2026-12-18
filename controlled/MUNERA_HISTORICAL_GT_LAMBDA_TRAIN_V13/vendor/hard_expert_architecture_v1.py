#!/usr/bin/env python3
"""Hard-routed hazard-specific GRU-anchored residual expert families.

Frozen scientific protocol SHA256:
749dbedd0b42e1bc919cc628e8ff58d7ead44528c40fd18b3785fa785833ea86

The mature GRU trajectory and complete factorized readout are shared and frozen.
Each hazard owns a fresh residual branch initialized with the exact original
Phase-2D residual-stage constructor semantics. No expert inherits R_ATTN@e4 or
R_STATIC@e4 branch weights.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterable, Mapping

import torch
from torch import nn

TASKS = ("H1", "H2", "H3")
HAZARD_INDEX = {"H1": 0, "H2": 1, "H3": 2}
ARMS = ("R_HARD_EXPERT_STATIC", "R_HARD_EXPERT_ATTN")
ATTN_PARAMS_PER_EXPERT = 33357
STATIC_PARAMS_PER_EXPERT = 33293
TOTAL_PARAMS = {
    "R_HARD_EXPERT_ATTN": 100071,
    "R_HARD_EXPERT_STATIC": 99879,
}
SEED_NAMESPACE = {
    "R_HARD_EXPERT_ATTN": "P1_HARD_EXPERT_ATTN_BRANCH",
    "R_HARD_EXPERT_STATIC": "P1_HARD_EXPERT_STATIC_BRANCH",
}


def hazard_index(task: str) -> int:
    if task not in HAZARD_INDEX:
        raise ValueError(f"unknown hazard identity: {task!r}")
    return int(HAZARD_INDEX[task])


def count_parameters(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(
        int(p.numel())
        for p in module.parameters()
        if (p.requires_grad or not trainable_only)
    )


def _preserve_rng_construct_branch(
    arch: Any,
    arm: str,
    branch_seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    """Reproduce the exact branch-constructor RNG semantics used upstream."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    cpu_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    try:
        torch.manual_seed(int(branch_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(branch_seed))
        branch = (
            arch.AttentionResidual()
            if arm == "R_HARD_EXPERT_ATTN"
            else arch.StaticRecencyResidual()
        )
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
    branch = branch.to(device=device, dtype=dtype)
    for p in branch.parameters():
        p.requires_grad_(True)
    return branch


class HardRoutedExpertResidualSuffix(nn.Module):
    """Shared frozen mature G + three hard-routed trainable residual experts."""

    def __init__(
        self,
        arch: Any,
        mature_g_suffix: nn.Module,
        arm: str,
        branch_seeds: Mapping[str, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if tuple(branch_seeds.keys()) != TASKS:
            raise ValueError("branch_seeds must be ordered H1,H2,H3")
        self.arch = arch
        self.arm = arm
        self.gru_encoder = mature_g_suffix.ordered_encoder
        self.factorized_readout = mature_g_suffix.factorized_readout
        self.sequence_tap = arch.GRUSequenceTap()
        for p in self.gru_encoder.parameters():
            p.requires_grad_(False)
        for p in self.factorized_readout.parameters():
            p.requires_grad_(False)
        self.gru_encoder.eval()
        self.factorized_readout.eval()

        experts = OrderedDict()
        for task in TASKS:
            experts[task] = _preserve_rng_construct_branch(
                arch, arm, int(branch_seeds[task]), device, dtype
            )
        self.experts = nn.ModuleDict(experts)
        self._verify_parameter_counts()

    def _verify_parameter_counts(self) -> None:
        expected_each = (
            ATTN_PARAMS_PER_EXPERT
            if self.arm == "R_HARD_EXPERT_ATTN"
            else STATIC_PARAMS_PER_EXPERT
        )
        for task in TASKS:
            observed = count_parameters(self.experts[task], trainable_only=True)
            if observed != expected_each:
                raise RuntimeError(
                    f"{self.arm}/{task} parameter count {observed} != {expected_each}"
                )
        total = sum(count_parameters(self.experts[t], trainable_only=True) for t in TASKS)
        if total != TOTAL_PARAMS[self.arm]:
            raise RuntimeError(
                f"{self.arm} total trainable parameters {total} != {TOTAL_PARAMS[self.arm]}"
            )
        if any(p.requires_grad for p in self.gru_encoder.parameters()):
            raise RuntimeError("mature GRU unexpectedly trainable")
        if any(p.requires_grad for p in self.factorized_readout.parameters()):
            raise RuntimeError("factorized readout unexpectedly trainable")

    def train(self, mode: bool = True) -> "HardRoutedExpertResidualSuffix":
        super().train(mode)
        self.gru_encoder.eval()
        self.factorized_readout.eval()
        for expert in self.experts.values():
            expert.train(mode)
        return self

    def selected_expert(self, task: str) -> nn.Module:
        hazard_index(task)
        return self.experts[task]

    def expert_parameters(self, task: str) -> Iterable[nn.Parameter]:
        return self.selected_expert(task).parameters()

    def branch_correction(self, tap: Any, task: str) -> torch.Tensor:
        expert = self.selected_expert(task)
        return expert(
            tap.raw_compacted_sequence,
            tap.valid_lengths,
            intervention="none",
        )

    def forward(self, sample: dict[str, Any], *, task: str) -> tuple[Any, Any]:
        expert = self.selected_expert(task)
        tap = self.sequence_tap(
            self.gru_encoder,
            sample["history_values"],
            sample["history_timestep_mask"],
            sample["history_observed_mask"],
        )
        correction = expert(
            tap.raw_compacted_sequence,
            tap.valid_lengths,
            intervention="none",
        )
        nonempty = tap.nonempty_mask
        ordered = sample["history_values"].new_zeros(tap.incumbent_state.shape)
        if bool(nonempty.any().item()):
            revised_raw = tap.raw_last_state[nonempty] + correction[nonempty]
            revised = self.gru_encoder.output_norm(revised_raw)
            rows = torch.nonzero(nonempty, as_tuple=False).flatten()
            ordered = ordered.index_copy(0, rows, revised)
        # Use the exact upstream readout path. Existing hazard_query_state remains
        # untouched inside sample and is consumed by the exact frozen readout.
        result = self.arch._readout(self.factorized_readout, sample, ordered)
        return tap, result

    def expert_state_dict(self) -> Mapping[str, torch.Tensor]:
        return self.experts.state_dict()

    def load_expert_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        self.experts.load_state_dict(state, strict=True)


def build_expert_family(
    arch: Any,
    mature_g_suffix: nn.Module,
    arm: str,
    branch_seeds: Mapping[str, int],
    device: torch.device,
    dtype: torch.dtype,
) -> HardRoutedExpertResidualSuffix:
    model = HardRoutedExpertResidualSuffix(
        arch, mature_g_suffix, arm, branch_seeds, device, dtype
    )
    model.train(False)
    return model


def assert_fresh_zero_residual_initialization(model: HardRoutedExpertResidualSuffix) -> None:
    expected_each = (
        ATTN_PARAMS_PER_EXPERT
        if model.arm == "R_HARD_EXPERT_ATTN"
        else STATIC_PARAMS_PER_EXPERT
    )
    for task in TASKS:
        expert = model.experts[task]
        if count_parameters(expert, trainable_only=True) != expected_each:
            raise RuntimeError("per-expert trainable count changed")
        gamma = getattr(expert, "gamma")
        if not torch.equal(gamma.detach(), torch.zeros_like(gamma.detach())):
            raise RuntimeError(f"{model.arm}/{task} gamma is not exact zero")
        if model.arm == "R_HARD_EXPERT_ATTN":
            lag = getattr(expert, "relative_lag_bias")
            if not torch.equal(lag.detach(), torch.zeros_like(lag.detach())):
                raise RuntimeError(f"{model.arm}/{task} lag bias is not exact zero")
        else:
            lag = getattr(expert, "lag_logits")
            if not torch.equal(lag.detach(), torch.zeros_like(lag.detach())):
                raise RuntimeError(f"{model.arm}/{task} static recency logits not exact zero")
    model._verify_parameter_counts()


def parameter_groups(expert: nn.Module, arm: str) -> Mapping[str, list[nn.Parameter]]:
    """Named groups used only for non-decision training diagnostics."""
    if arm == "R_HARD_EXPERT_ATTN":
        return OrderedDict(
            [
                ("context_norm", list(expert.context_norm.parameters())),
                ("Q", list(expert.q_proj.parameters())),
                ("K", list(expert.k_proj.parameters())),
                ("V", list(expert.v_proj.parameters())),
                ("O", list(expert.out_proj.parameters())),
                ("lag_bias", [expert.relative_lag_bias]),
                ("gamma", [expert.gamma]),
            ]
        )
    if arm == "R_HARD_EXPERT_STATIC":
        return OrderedDict(
            [
                ("context_norm", list(expert.context_norm.parameters())),
                ("recency_logits", [expert.lag_logits]),
                ("ff1", list(expert.ff1.parameters())),
                ("ff2", list(expert.ff2.parameters())),
                ("gamma", [expert.gamma]),
            ]
        )
    raise ValueError(arm)
