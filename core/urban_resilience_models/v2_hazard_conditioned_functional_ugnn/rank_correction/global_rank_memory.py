"""Deterministic full-training-set hard-pair memory for Stage 05n."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class GlobalRankPairMemory:
    higher_index: torch.Tensor
    lower_index: torch.Tensor
    group_code: torch.Tensor
    memory_sha256: str
    within_month_count: int
    cross_month_count: int
    high_risk_count: int

    @property
    def pair_count(self) -> int:
        return int(self.higher_index.numel())

    def to(self, device: torch.device | str) -> "GlobalRankPairMemory":
        return GlobalRankPairMemory(
            higher_index=self.higher_index.to(device=device),
            lower_index=self.lower_index.to(device=device),
            group_code=self.group_code.to(device=device),
            memory_sha256=self.memory_sha256,
            within_month_count=self.within_month_count,
            cross_month_count=self.cross_month_count,
            high_risk_count=self.high_risk_count,
        )


def _flat(name: str, value: torch.Tensor) -> torch.Tensor:
    result = value.detach().cpu().reshape(-1)
    if not torch.isfinite(result).all():
        raise FloatingPointError(f"{name} contains nonfinite values")
    return result


def _memory_hash(higher: Iterable[int], lower: Iterable[int], groups: Iterable[int], seed: int) -> str:
    digest = sha256()
    digest.update(np.asarray(list(higher), dtype=np.int64).tobytes())
    digest.update(np.asarray(list(lower), dtype=np.int64).tobytes())
    digest.update(np.asarray(list(groups), dtype=np.int16).tobytes())
    digest.update(str(int(seed)).encode("ascii"))
    return digest.hexdigest()


def _select_hardest(
    candidates: list[tuple[float, int, int]],
    maximum: int,
) -> list[tuple[int, int]]:
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    selected: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for _, higher, lower in candidates:
        key = (int(higher), int(lower))
        if higher == lower or key in seen:
            continue
        seen.add(key)
        selected.append(key)
        if len(selected) >= int(maximum):
            break
    return selected


def build_global_rank_pair_memory(
    *,
    score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    graph_index: torch.Tensor,
    seed: int,
    max_within_month_pairs: int = 4096,
    max_cross_month_pairs: int = 8192,
    max_high_risk_pairs: int = 4096,
    high_risk_quantile: float = 0.90,
    minimum_target_separation: float = 0.0,
) -> GlobalRankPairMemory:
    score_cpu = _flat("score", score).to(torch.float64)
    target_cpu = _flat("target", target).to(torch.float64)
    mask_cpu = mask.detach().cpu().reshape(-1).to(torch.bool)
    graph_cpu = graph_index.detach().cpu().reshape(-1).to(torch.int64)
    if not (score_cpu.shape == target_cpu.shape == mask_cpu.shape == graph_cpu.shape):
        raise ValueError("pair-memory inputs must align")
    valid = torch.nonzero(mask_cpu, as_tuple=False).reshape(-1)
    if valid.numel() < 4:
        raise ValueError("pair memory requires at least four valid observations")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    within_candidates: list[tuple[float, int, int]] = []
    graph_ids = sorted(int(v) for v in torch.unique(graph_cpu[valid]).tolist())
    per_graph_budget = max(16, int(max_within_month_pairs) // max(1, len(graph_ids)))
    for graph_id in graph_ids:
        local = valid[graph_cpu[valid] == graph_id]
        if local.numel() < 2:
            continue
        order = local[torch.argsort(target_cpu[local], stable=True)]
        candidate_count = min(max(per_graph_budget * 8, 64), max(64, int(order.numel()) * 4))
        low_position = torch.randint(0, max(1, int(order.numel()) - 1), (candidate_count,), generator=generator)
        max_gap = (int(order.numel()) - 1 - low_position).clamp_min(1)
        gap = 1 + torch.floor(torch.rand(candidate_count, generator=generator) * max_gap.to(torch.float32)).to(torch.int64)
        high_position = (low_position + gap).clamp_max(int(order.numel()) - 1)
        higher_rows = order[high_position]
        lower_rows = order[low_position]
        for higher, lower in zip(higher_rows.tolist(), lower_rows.tolist()):
            separation = float(target_cpu[higher] - target_cpu[lower])
            if separation <= float(minimum_target_separation):
                continue
            inversion = float(score_cpu[lower] - score_cpu[higher])
            hardness = max(inversion, 0.0) * 4.0 + separation
            within_candidates.append((hardness, int(higher), int(lower)))
    within = _select_hardest(within_candidates, max_within_month_pairs)

    valid_count = int(valid.numel())
    cross_candidates: list[tuple[float, int, int]] = []
    candidate_count = max(int(max_cross_month_pairs) * 12, 50000)
    left = valid[torch.randint(0, valid_count, (candidate_count,), generator=generator)]
    right = valid[torch.randint(0, valid_count, (candidate_count,), generator=generator)]
    for a, b in zip(left.tolist(), right.tolist()):
        if a == b or int(graph_cpu[a]) == int(graph_cpu[b]):
            continue
        if target_cpu[a] > target_cpu[b]:
            higher, lower = a, b
        elif target_cpu[b] > target_cpu[a]:
            higher, lower = b, a
        else:
            continue
        separation = float(target_cpu[higher] - target_cpu[lower])
        if separation <= float(minimum_target_separation):
            continue
        inversion = float(score_cpu[lower] - score_cpu[higher])
        hardness = max(inversion, 0.0) * 4.0 + 0.25 * separation
        cross_candidates.append((hardness, int(higher), int(lower)))
    cross = _select_hardest(cross_candidates, max_cross_month_pairs)

    valid_target = target_cpu[valid]
    threshold = float(torch.quantile(valid_target, float(high_risk_quantile)).item())
    high = valid[valid_target >= threshold]
    low = valid[valid_target < threshold]
    high_candidates: list[tuple[float, int, int]] = []
    if high.numel() and low.numel():
        candidate_count = max(int(max_high_risk_pairs) * 12, 24000)
        higher_rows = high[torch.randint(0, int(high.numel()), (candidate_count,), generator=generator)]
        lower_rows = low[torch.randint(0, int(low.numel()), (candidate_count,), generator=generator)]
        for higher, lower in zip(higher_rows.tolist(), lower_rows.tolist()):
            separation = float(target_cpu[higher] - target_cpu[lower])
            if separation <= float(minimum_target_separation):
                continue
            inversion = float(score_cpu[lower] - score_cpu[higher])
            boundary_weight = 1.0 / (1.0 + abs(float(target_cpu[lower]) - threshold))
            hardness = max(inversion, 0.0) * 5.0 + separation * boundary_weight
            high_candidates.append((hardness, int(higher), int(lower)))
    high_risk = _select_hardest(high_candidates, max_high_risk_pairs)

    higher: list[int] = []
    lower: list[int] = []
    groups: list[int] = []
    seen: set[tuple[int, int]] = set()
    for group_code, pairs in ((0, within), (1, cross), (2, high_risk)):
        for pair in pairs:
            if pair in seen:
                continue
            seen.add(pair)
            higher.append(pair[0])
            lower.append(pair[1])
            groups.append(group_code)
    if not higher:
        raise RuntimeError("global rank pair memory is empty")
    return GlobalRankPairMemory(
        higher_index=torch.tensor(higher, dtype=torch.int64),
        lower_index=torch.tensor(lower, dtype=torch.int64),
        group_code=torch.tensor(groups, dtype=torch.int16),
        memory_sha256=_memory_hash(higher, lower, groups, seed),
        within_month_count=sum(code == 0 for code in groups),
        cross_month_count=sum(code == 1 for code in groups),
        high_risk_count=sum(code == 2 for code in groups),
    )
