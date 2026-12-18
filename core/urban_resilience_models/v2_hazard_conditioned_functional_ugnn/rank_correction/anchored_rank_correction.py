"""Zero-output tract/month rank-correction specialist.

The specialist is additive to a frozen mature predictor.  It consumes mature
internal representations, predicts a graph-centered tract correction and a
smaller graph-level month correction, and adds those corrections directly to
both count predictions and ranking scores.  Both output heads are initialized
exactly to zero, preserving the anchor function before training.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class RankCorrectionSpec:
    mixed_state_dim: int = 64
    ordered_state_dim: int = 128
    autoregressive_state_dim: int = 64
    hidden_dim: int = 128
    bottleneck_dim: int = 64
    tract_correction_bound: float = 1.0
    month_correction_bound: float = 0.35
    dropout: float = 0.0

    @property
    def input_dim(self) -> int:
        return (
            self.mixed_state_dim
            + self.ordered_state_dim
            + self.autoregressive_state_dim
            + 2
        )

    def validate(self) -> None:
        for name in (
            "mixed_state_dim", "ordered_state_dim", "autoregressive_state_dim",
            "hidden_dim", "bottleneck_dim",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        for name in ("tract_correction_bound", "month_correction_bound"):
            value = float(getattr(self, name))
            if not torch.isfinite(torch.tensor(value)) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must lie in [0, 1).")
        if self.month_correction_bound >= self.tract_correction_bound:
            raise ValueError("month correction must be more tightly bounded than tract correction.")

    def as_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["input_dim"] = self.input_dim
        return payload


@dataclass(slots=True)
class RankCorrectionDiagnostics:
    input_features: torch.Tensor
    shared_state: torch.Tensor
    raw_tract_correction: torch.Tensor
    tract_correction: torch.Tensor
    raw_month_correction: torch.Tensor
    month_correction_by_graph: torch.Tensor
    month_correction: torch.Tensor
    total_correction: torch.Tensor


@dataclass(slots=True)
class RankCorrectionOutput:
    corrected_prediction: torch.Tensor
    corrected_ranking_score: torch.Tensor
    diagnostics: RankCorrectionDiagnostics


def _require_matrix(name: str, value: torch.Tensor, width: int) -> None:
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] != width:
        raise ValueError(f"{name} must have shape [N, {width}].")
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} contains nonfinite values.")


def _graph_mean(values: torch.Tensor, graph_index: torch.Tensor, graph_count: int) -> torch.Tensor:
    result = values.new_zeros((graph_count, values.shape[1]))
    counts = values.new_zeros((graph_count, 1))
    result.index_add_(0, graph_index, values)
    counts.index_add_(0, graph_index, values.new_ones((values.shape[0], 1)))
    if bool((counts <= 0).any()):
        raise ValueError("Every graph must contain at least one node.")
    return result / counts


def _center_and_bound(
    raw: torch.Tensor,
    graph_index: torch.Tensor,
    graph_count: int,
    bound: float,
) -> torch.Tensor:
    means = _graph_mean(raw, graph_index, graph_count)
    centered = raw - means[graph_index]
    output = torch.empty_like(centered)
    for graph_id in range(graph_count):
        mask = graph_index == graph_id
        local = centered[mask]
        max_abs = local.abs().max()
        scale = torch.clamp(local.new_tensor(bound) / max_abs.clamp_min(1.0e-12), max=1.0)
        output[mask] = local * scale
    return output


class AnchoredRankCorrectionSpecialist(nn.Module):
    """Bounded zero-output rank correction on mature model representations."""

    def __init__(self, spec: RankCorrectionSpec | None = None) -> None:
        super().__init__()
        self.spec = spec or RankCorrectionSpec()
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
            "architecture": "anchored_rank_correction_specialist",
            "spec": self.spec.as_dict(),
            "tract_centered_within_graph": True,
            "month_constant_within_graph": True,
            "zero_initialized_output_heads": True,
            "prediction_space": "nonnegative_count_space",
        }

    def _features(
        self,
        *,
        mixed_graph_state: torch.Tensor,
        ordered_state: torch.Tensor,
        autoregressive_state: torch.Tensor,
        anchor_prediction: torch.Tensor,
        anchor_ranking_score: torch.Tensor,
    ) -> torch.Tensor:
        _require_matrix("mixed_graph_state", mixed_graph_state, self.spec.mixed_state_dim)
        _require_matrix("ordered_state", ordered_state, self.spec.ordered_state_dim)
        _require_matrix("autoregressive_state", autoregressive_state, self.spec.autoregressive_state_dim)
        _require_matrix("anchor_prediction", anchor_prediction, 1)
        _require_matrix("anchor_ranking_score", anchor_ranking_score, 1)
        count = mixed_graph_state.shape[0]
        if any(value.shape[0] != count for value in (
            ordered_state, autoregressive_state, anchor_prediction, anchor_ranking_score
        )):
            raise ValueError("All specialist inputs must share the same node axis.")
        return torch.cat(
            (
                mixed_graph_state,
                ordered_state,
                autoregressive_state,
                torch.log1p(anchor_prediction.clamp_min(0.0)),
                anchor_ranking_score,
            ),
            dim=1,
        )

    def forward(
        self,
        *,
        mixed_graph_state: torch.Tensor,
        ordered_state: torch.Tensor,
        autoregressive_state: torch.Tensor,
        anchor_prediction: torch.Tensor,
        anchor_ranking_score: torch.Tensor,
        graph_index: torch.Tensor,
        graph_count: int,
    ) -> RankCorrectionOutput:
        graph_count = int(graph_count)
        if graph_count <= 0:
            raise ValueError("graph_count must be positive.")
        if graph_index.ndim != 1 or graph_index.shape[0] != mixed_graph_state.shape[0]:
            raise ValueError("graph_index must have shape [N].")
        graph_index = graph_index.to(device=mixed_graph_state.device, dtype=torch.int64)
        if int(graph_index.min()) != 0 or int(graph_index.max()) != graph_count - 1:
            raise ValueError("graph_index must contain contiguous local IDs from zero.")
        features = self._features(
            mixed_graph_state=mixed_graph_state,
            ordered_state=ordered_state,
            autoregressive_state=autoregressive_state,
            anchor_prediction=anchor_prediction,
            anchor_ranking_score=anchor_ranking_score,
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
        corrected_prediction = torch.clamp_min(anchor_prediction + total, 0.0)
        corrected_ranking = anchor_ranking_score + total
        diagnostics = RankCorrectionDiagnostics(
            input_features=features,
            shared_state=shared,
            raw_tract_correction=raw_tract,
            tract_correction=tract,
            raw_month_correction=raw_month,
            month_correction_by_graph=month_by_graph,
            month_correction=month,
            total_correction=total,
        )
        return RankCorrectionOutput(
            corrected_prediction=corrected_prediction,
            corrected_ranking_score=corrected_ranking,
            diagnostics=diagnostics,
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
                    total += float(parameter.grad.detach().float().pow(2).sum().item())
            result[name] = total ** 0.5
        return result
