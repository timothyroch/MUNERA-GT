"""Zero-output rank-only refinement on a frozen mature prediction surface."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class DecoupledRankRefinementSpec:
    mixed_state_dim: int = 64
    ordered_state_dim: int = 128
    autoregressive_state_dim: int = 64
    prior_specialist_state_dim: int = 64
    hidden_dim: int = 192
    bottleneck_dim: int = 96
    tract_correction_bound: float = 2.5
    month_correction_bound: float = 0.75
    dropout: float = 0.0

    @property
    def input_dim(self) -> int:
        return (
            self.mixed_state_dim
            + self.ordered_state_dim
            + self.autoregressive_state_dim
            + self.prior_specialist_state_dim
            + 2
        )

    def validate(self) -> None:
        for name in (
            "mixed_state_dim", "ordered_state_dim", "autoregressive_state_dim",
            "prior_specialist_state_dim", "hidden_dim", "bottleneck_dim",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if not 0.0 < float(self.month_correction_bound) < float(self.tract_correction_bound):
            raise ValueError("month correction must be positive and more tightly bounded")

    def as_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["input_dim"] = self.input_dim
        return value


@dataclass(slots=True)
class DecoupledRankDiagnostics:
    input_features: torch.Tensor
    shared_state: torch.Tensor
    raw_tract_correction: torch.Tensor
    tract_correction: torch.Tensor
    raw_month_correction: torch.Tensor
    month_correction_by_graph: torch.Tensor
    month_correction: torch.Tensor
    total_correction: torch.Tensor


@dataclass(slots=True)
class DecoupledRankOutput:
    refined_score: torch.Tensor
    diagnostics: DecoupledRankDiagnostics


def _matrix(name: str, value: torch.Tensor, width: int) -> None:
    if value.ndim != 2 or int(value.shape[1]) != int(width):
        raise ValueError(f"{name} must have shape [N, {width}]")
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} contains nonfinite values")


def _graph_mean(values: torch.Tensor, graph_index: torch.Tensor, graph_count: int) -> torch.Tensor:
    sums = values.new_zeros((graph_count, values.shape[1]))
    counts = values.new_zeros((graph_count, 1))
    sums.index_add_(0, graph_index, values)
    counts.index_add_(0, graph_index, values.new_ones((values.shape[0], 1)))
    if bool((counts <= 0).any()):
        raise ValueError("each graph must contain at least one observation")
    return sums / counts


def _center_and_bound(
    raw: torch.Tensor,
    graph_index: torch.Tensor,
    graph_count: int,
    bound: float,
) -> torch.Tensor:
    centered = raw - _graph_mean(raw, graph_index, graph_count)[graph_index]
    output = torch.empty_like(centered)
    for graph_id in range(graph_count):
        local_mask = graph_index == graph_id
        local = centered[local_mask]
        maximum = local.abs().max().clamp_min(1.0e-12)
        scale = torch.clamp(local.new_tensor(float(bound)) / maximum, max=1.0)
        output[local_mask] = local * scale
    return output


class DecoupledRankRefinementSpecialist(nn.Module):
    """Produces only a ranking residual; it has no count-prediction output."""

    def __init__(self, spec: DecoupledRankRefinementSpec | None = None) -> None:
        super().__init__()
        self.spec = spec or DecoupledRankRefinementSpec()
        self.spec.validate()
        self.shared = nn.Sequential(
            nn.LayerNorm(self.spec.input_dim),
            nn.Linear(self.spec.input_dim, self.spec.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.spec.dropout),
            nn.LayerNorm(self.spec.hidden_dim),
            nn.Linear(self.spec.hidden_dim, self.spec.bottleneck_dim),
            nn.GELU(),
        )
        self.tract_output = nn.Linear(self.spec.bottleneck_dim, 1)
        self.month_output = nn.Linear(self.spec.bottleneck_dim, 1)
        self.zero_output_heads()

    def zero_output_heads(self) -> None:
        with torch.no_grad():
            for layer in (self.tract_output, self.month_output):
                layer.weight.zero_()
                layer.bias.zero_()

    def architecture_dict(self) -> dict[str, object]:
        return {
            "schema_version": "1.0.0",
            "architecture": "decoupled_rank_refinement_specialist",
            "spec": self.spec.as_dict(),
            "count_pathway_modified": False,
            "base_score_standardized_from_train_only": True,
            "tract_centered_within_graph": True,
            "month_constant_within_graph": True,
            "zero_initialized_output_heads": True,
            "output_semantics": "rank_score_only",
        }

    def forward(
        self,
        *,
        mixed_graph_state: torch.Tensor,
        ordered_state: torch.Tensor,
        autoregressive_state: torch.Tensor,
        prior_specialist_state: torch.Tensor,
        base_calibrated_prediction: torch.Tensor,
        base_normalized_score: torch.Tensor,
        graph_index: torch.Tensor,
        graph_count: int,
    ) -> DecoupledRankOutput:
        _matrix("mixed_graph_state", mixed_graph_state, self.spec.mixed_state_dim)
        _matrix("ordered_state", ordered_state, self.spec.ordered_state_dim)
        _matrix("autoregressive_state", autoregressive_state, self.spec.autoregressive_state_dim)
        _matrix("prior_specialist_state", prior_specialist_state, self.spec.prior_specialist_state_dim)
        _matrix("base_calibrated_prediction", base_calibrated_prediction, 1)
        _matrix("base_normalized_score", base_normalized_score, 1)
        count = mixed_graph_state.shape[0]
        for value in (
            ordered_state, autoregressive_state, prior_specialist_state,
            base_calibrated_prediction, base_normalized_score,
        ):
            if value.shape[0] != count:
                raise ValueError("all rank-refinement inputs must share the node axis")
        graph_count = int(graph_count)
        graph_index = graph_index.to(device=mixed_graph_state.device, dtype=torch.int64)
        if graph_index.ndim != 1 or graph_index.shape[0] != count:
            raise ValueError("graph_index must have shape [N]")
        if graph_count <= 0 or int(graph_index.min()) != 0 or int(graph_index.max()) != graph_count - 1:
            raise ValueError("graph_index must contain contiguous local graph IDs")
        features = torch.cat(
            (
                mixed_graph_state,
                ordered_state,
                autoregressive_state,
                prior_specialist_state,
                torch.log1p(base_calibrated_prediction.clamp_min(0.0)),
                base_normalized_score,
            ),
            dim=1,
        )
        shared = self.shared(features)
        raw_tract = self.tract_output(shared)
        tract = _center_and_bound(
            raw_tract, graph_index, graph_count, self.spec.tract_correction_bound
        )
        graph_shared = _graph_mean(shared, graph_index, graph_count)
        raw_month = self.month_output(graph_shared)
        month_by_graph = self.spec.month_correction_bound * torch.tanh(
            raw_month / self.spec.month_correction_bound
        )
        month = month_by_graph[graph_index]
        total = tract + month
        refined = base_normalized_score + total
        if not torch.isfinite(refined).all():
            raise FloatingPointError("refined rank score contains nonfinite values")
        return DecoupledRankOutput(
            refined_score=refined,
            diagnostics=DecoupledRankDiagnostics(
                input_features=features,
                shared_state=shared,
                raw_tract_correction=raw_tract,
                tract_correction=tract,
                raw_month_correction=raw_month,
                month_correction_by_graph=month_by_graph,
                month_correction=month,
                total_correction=total,
            ),
        )

    def gradient_norms(self) -> Mapping[str, float]:
        result: dict[str, float] = {}
        for name, module in (
            ("shared", self.shared),
            ("tract_output", self.tract_output),
            ("month_output", self.month_output),
        ):
            total = 0.0
            for parameter in module.parameters():
                if parameter.grad is not None:
                    total += float(parameter.grad.detach().float().square().sum().item())
            result[name] = total ** 0.5
        return result
