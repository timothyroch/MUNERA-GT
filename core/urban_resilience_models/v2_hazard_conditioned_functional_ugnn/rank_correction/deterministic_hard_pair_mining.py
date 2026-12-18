"""Deterministic training-only hard-pair mining."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Iterable

import torch


@dataclass(frozen=True, slots=True)
class HardPairInventory:
    higher_index: torch.Tensor
    lower_index: torch.Tensor
    group_code: torch.Tensor
    weight: torch.Tensor
    inventory_sha256: str
    within_month_count: int
    cross_month_count: int
    high_risk_count: int

    @property
    def pair_count(self) -> int:
        return int(self.higher_index.numel())

    def to(self, device: torch.device | str) -> "HardPairInventory":
        return HardPairInventory(
            higher_index=self.higher_index.to(device),
            lower_index=self.lower_index.to(device),
            group_code=self.group_code.to(device),
            weight=self.weight.to(device),
            inventory_sha256=self.inventory_sha256,
            within_month_count=self.within_month_count,
            cross_month_count=self.cross_month_count,
            high_risk_count=self.high_risk_count,
        )


def _flat(name: str, value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 2 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 1:
        raise ValueError(f"{name} must have shape [N] or [N, 1].")
    return value


def _select(
    higher: torch.Tensor,
    lower: torch.Tensor,
    priority: torch.Tensor,
    limit: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if higher.numel() == 0 or limit <= 0:
        empty = higher.new_empty((0,), dtype=torch.int64)
        return empty, empty
    tie = ((higher.to(torch.int64) * 1103515245 + lower.to(torch.int64) * 12345 + seed) % 1000003)
    score = priority.to(torch.float64) + tie.to(torch.float64) * 1.0e-12
    count = min(int(limit), int(score.numel()))
    chosen = torch.topk(score, k=count, largest=True, sorted=True).indices
    return higher[chosen].to(torch.int64), lower[chosen].to(torch.int64)


def _directed_candidates(
    indices: torch.Tensor,
    score: torch.Tensor,
    target: torch.Tensor,
    *,
    minimum_target_separation: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if indices.numel() < 2:
        empty = indices.new_empty((0,), dtype=torch.int64)
        return empty, empty, score.new_empty((0,))
    i = indices[:, None].expand(-1, indices.numel()).reshape(-1)
    j = indices[None, :].expand(indices.numel(), -1).reshape(-1)
    target_gap = target[i] - target[j]
    inversion = (target_gap > minimum_target_separation) & (score[i] <= score[j])
    i = i[inversion]
    j = j[inversion]
    hardness = target_gap[inversion] + (score[j] - score[i]).clamp_min(0.0)
    return i, j, hardness


def _hash_inventory(higher: Iterable[int], lower: Iterable[int], groups: Iterable[int], seed: int) -> str:
    payload = {"seed": int(seed), "pairs": list(zip(higher, lower, groups))}
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def mine_hard_pairs(
    *,
    anchor_score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    graph_index: torch.Tensor,
    split_label: str,
    seed: int,
    max_within_month_pairs: int = 256,
    max_cross_month_pairs: int = 256,
    max_high_risk_pairs: int = 128,
    high_risk_quantile: float = 0.80,
    minimum_target_separation: float = 0.0,
) -> HardPairInventory:
    """Mine bounded inversion pairs; refuses non-training splits."""
    if split_label != "train":
        raise PermissionError("Hard-pair mining is restricted to training graphs.")
    score = _flat("anchor_score", anchor_score).detach()
    target = _flat("target", target).detach()
    mask = _flat("mask", mask).to(torch.bool)
    graph_index = _flat("graph_index", graph_index).to(torch.int64)
    if not (score.shape == target.shape == mask.shape == graph_index.shape):
        raise ValueError("Pair-mining inputs must share one observation axis.")
    valid = mask & torch.isfinite(score) & torch.isfinite(target)
    valid_indices = torch.nonzero(valid, as_tuple=False)[:, 0]
    within_h: list[torch.Tensor] = []
    within_l: list[torch.Tensor] = []
    within_p: list[torch.Tensor] = []
    for graph_id in torch.unique(graph_index[valid_indices], sorted=True):
        local = valid_indices[graph_index[valid_indices] == graph_id]
        hi, lo, priority = _directed_candidates(
            local, score, target,
            minimum_target_separation=minimum_target_separation,
        )
        within_h.append(hi); within_l.append(lo); within_p.append(priority)
    if within_h:
        wh = torch.cat(within_h); wl = torch.cat(within_l); wp = torch.cat(within_p)
    else:
        wh = valid_indices.new_empty((0,)); wl = valid_indices.new_empty((0,)); wp = score.new_empty((0,))
    wh, wl = _select(wh, wl, wp, max_within_month_pairs, seed + 11)

    ch, cl, cp = _directed_candidates(
        valid_indices, score, target,
        minimum_target_separation=minimum_target_separation,
    )
    cross_mask = graph_index[ch] != graph_index[cl]
    ch, cl, cp = ch[cross_mask], cl[cross_mask], cp[cross_mask]
    ch, cl = _select(ch, cl, cp, max_cross_month_pairs, seed + 23)

    if valid_indices.numel() > 0:
        threshold = torch.quantile(target[valid_indices].float(), float(high_risk_quantile))
        high = valid_indices[target[valid_indices] >= threshold]
        hh, hl, hp = _directed_candidates(
            valid_indices, score, target,
            minimum_target_separation=minimum_target_separation,
        )
        high_mask = torch.isin(hh, high) | torch.isin(hl, high)
        hh, hl, hp = hh[high_mask], hl[high_mask], hp[high_mask]
        hh, hl = _select(hh, hl, hp, max_high_risk_pairs, seed + 37)
    else:
        hh = valid_indices.new_empty((0,)); hl = valid_indices.new_empty((0,))

    higher = torch.cat((wh, ch, hh)).to(torch.int64)
    lower = torch.cat((wl, cl, hl)).to(torch.int64)
    groups = torch.cat((
        torch.zeros(wh.numel(), dtype=torch.int64, device=higher.device),
        torch.ones(ch.numel(), dtype=torch.int64, device=higher.device),
        torch.full((hh.numel(),), 2, dtype=torch.int64, device=higher.device),
    ))
    weights = torch.ones(higher.numel(), dtype=score.dtype, device=score.device)
    if higher.numel() == 0:
        raise RuntimeError("No hard inversion pairs were available for the observed training batch.")
    fingerprint = _hash_inventory(
        higher.detach().cpu().tolist(), lower.detach().cpu().tolist(),
        groups.detach().cpu().tolist(), seed,
    )
    return HardPairInventory(
        higher_index=higher,
        lower_index=lower,
        group_code=groups,
        weight=weights,
        inventory_sha256=fingerprint,
        within_month_count=int(wh.numel()),
        cross_month_count=int(ch.numel()),
        high_risk_count=int(hh.numel()),
    )
