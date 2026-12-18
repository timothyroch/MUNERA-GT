"""Causal autoregressive features derived from frozen Stage03 history only."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn


LAGS = (1, 2, 3, 6, 12)


def autoregressive_feature_names() -> tuple[str, ...]:
    names = [f"water_drainage_lag_{lag}" for lag in LAGS]
    names += [
        "water_drainage_rolling_mean_3",
        "water_drainage_rolling_mean_6",
        "water_drainage_rolling_std_6",
        "water_recent_minus_long_term",
        "water_lag_1_minus_lag_12",
        "water_last_observed",
        "tract_share_citywide_water_lag_1",
        "tract_share_citywide_requests_lag_1",
    ]
    names += [f"log1p_citywide_water_lag_{lag}" for lag in LAGS]
    names += [f"log1p_citywide_requests_lag_{lag}" for lag in LAGS]
    names += ["target_month_sin", "target_month_cos", "linear_time_trend"]
    return tuple(names)


@dataclass(slots=True)
class AutoregressiveFeatureOutput:
    values: torch.Tensor
    feature_names: tuple[str, ...]


def _resolve_index(feature_names: Sequence[str], name: str) -> int:
    try:
        return tuple(feature_names).index(name)
    except ValueError as error:
        raise ValueError(f"Required historical feature {name!r} is absent.") from error


def _expand_graph_values(
    values: torch.Tensor,
    node_batch_index: torch.Tensor,
    graph_count: int,
    *,
    name: str,
) -> torch.Tensor:
    values = values.flatten()
    if int(values.numel()) == graph_count:
        return values[node_batch_index]
    if int(values.numel()) == int(node_batch_index.numel()):
        return values
    raise ValueError(f"{name} must contain one value per graph or node.")


class CausalAutoregressiveFeatureBuilder(nn.Module):
    """Build recent-lag features without accepting a target-value argument.

    ``history_mean`` and ``history_std`` are the frozen training-split
    standardization statistics.  Registering them as buffers makes checkpoint
    identity explicit while ensuring no validation/test statistics are fit.
    """

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        history_mean: torch.Tensor,
        history_std: torch.Tensor,
    ) -> None:
        super().__init__()
        names = tuple(str(name) for name in feature_names)
        if history_mean.shape != (len(names),) or history_std.shape != (len(names),):
            raise ValueError("history_mean/std must align with feature_names.")
        if bool((history_std <= 0).any().item()):
            raise ValueError("history_std must be strictly positive.")
        self.feature_names = names
        self.water_index = _resolve_index(names, "water_drainage_requests")
        self.requests_index = _resolve_index(names, "requests_total")
        self.register_buffer("history_mean", history_mean.detach().clone())
        self.register_buffer("history_std", history_std.detach().clone())
        self.output_names = autoregressive_feature_names()

    @property
    def output_dim(self) -> int:
        return len(self.output_names)

    @staticmethod
    def _previous_values(
        series: torch.Tensor,
        timestep_mask: torch.Tensor,
        lag: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_count = int(series.shape[0])
        values = series.new_zeros(node_count)
        available = torch.zeros(node_count, dtype=torch.bool, device=series.device)
        for node in range(node_count):
            positions = torch.nonzero(timestep_mask[node], as_tuple=False).flatten()
            if int(positions.numel()) >= lag:
                position = positions[-lag]
                values[node] = series[node, position]
                available[node] = True
        return values, available

    @staticmethod
    def _recent_window(
        series: torch.Tensor,
        timestep_mask: torch.Tensor,
        observed_mask: torch.Tensor,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        means = series.new_zeros(int(series.shape[0]))
        stds = series.new_zeros(int(series.shape[0]))
        for node in range(int(series.shape[0])):
            valid = timestep_mask[node] & observed_mask[node]
            positions = torch.nonzero(valid, as_tuple=False).flatten()[-width:]
            if positions.numel() == 0:
                # Deterministic fallback to model-facing imputed history.
                positions = torch.nonzero(timestep_mask[node], as_tuple=False).flatten()[-width:]
            values = series[node, positions]
            if values.numel() > 0:
                means[node] = values.mean()
                stds[node] = values.std(unbiased=False)
        return means, stds

    @staticmethod
    def _graph_sum(
        values: torch.Tensor,
        node_batch_index: torch.Tensor,
        graph_count: int,
        aggregation_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        totals = values.new_zeros(graph_count)
        included = (
            values
            if aggregation_mask is None
            else torch.where(aggregation_mask, values, values.new_zeros(()))
        )
        totals.index_add_(0, node_batch_index, included)
        return totals

    def forward(
        self,
        history: torch.Tensor,
        timestep_mask: torch.Tensor,
        node_batch_index: torch.Tensor,
        *,
        target_month: torch.Tensor,
        linear_time: torch.Tensor,
        feature_observed_mask: torch.Tensor | None = None,
        aggregation_mask: torch.Tensor | None = None,
        graph_count: int | None = None,
    ) -> AutoregressiveFeatureOutput:
        if history.ndim != 3:
            raise ValueError("history must have shape [N, T, D].")
        if timestep_mask.shape != history.shape[:2] or timestep_mask.dtype != torch.bool:
            raise ValueError("timestep_mask must be Boolean and align with [N, T].")
        if node_batch_index.shape != (int(history.shape[0]),):
            raise ValueError("node_batch_index must have shape [N].")
        if node_batch_index.dtype != torch.long:
            raise ValueError("node_batch_index must use torch.long.")
        if int(history.shape[-1]) != len(self.feature_names):
            raise ValueError("History feature width differs from the frozen registry.")
        if feature_observed_mask is not None and feature_observed_mask.shape != history.shape:
            raise ValueError("feature_observed_mask must match history.")
        if aggregation_mask is not None:
            if aggregation_mask.shape != (int(history.shape[0]),):
                raise ValueError("aggregation_mask must have shape [N].")
            if aggregation_mask.dtype != torch.bool:
                raise ValueError("aggregation_mask must use torch.bool.")

        resolved_graph_count = (
            int(node_batch_index.max().item()) + 1
            if graph_count is None and node_batch_index.numel() > 0
            else int(graph_count or 0)
        )
        if resolved_graph_count <= 0:
            raise ValueError("graph_count must be positive.")

        mean = self.history_mean.to(dtype=history.dtype, device=history.device)
        std = self.history_std.to(dtype=history.dtype, device=history.device)
        raw = history * std.view(1, 1, -1) + mean.view(1, 1, -1)
        water = raw[:, :, self.water_index].clamp_min(0.0)
        requests = raw[:, :, self.requests_index].clamp_min(0.0)
        if feature_observed_mask is None:
            water_observed = timestep_mask
        else:
            water_observed = feature_observed_mask[:, :, self.water_index] & timestep_mask

        water_lags: dict[int, torch.Tensor] = {}
        request_lags: dict[int, torch.Tensor] = {}
        for lag in LAGS:
            water_lags[lag], _ = self._previous_values(water, timestep_mask, lag)
            request_lags[lag], _ = self._previous_values(requests, timestep_mask, lag)

        mean3, _ = self._recent_window(water, timestep_mask, water_observed, 3)
        mean6, std6 = self._recent_window(water, timestep_mask, water_observed, 6)
        mean12, _ = self._recent_window(water, timestep_mask, water_observed, 12)

        last_observed = water.new_zeros(int(water.shape[0]))
        for node in range(int(water.shape[0])):
            positions = torch.nonzero(water_observed[node], as_tuple=False).flatten()
            if positions.numel() == 0:
                positions = torch.nonzero(timestep_mask[node], as_tuple=False).flatten()
            if positions.numel() > 0:
                last_observed[node] = water[node, positions[-1]]

        city_water = {
            lag: self._graph_sum(
                values,
                node_batch_index,
                resolved_graph_count,
                aggregation_mask,
            )
            for lag, values in water_lags.items()
        }
        city_requests = {
            lag: self._graph_sum(
                values,
                node_batch_index,
                resolved_graph_count,
                aggregation_mask,
            )
            for lag, values in request_lags.items()
        }
        share_water = water_lags[1] / city_water[1][node_batch_index].clamp_min(1.0)
        share_requests = request_lags[1] / city_requests[1][node_batch_index].clamp_min(1.0)

        month = _expand_graph_values(
            target_month.to(device=history.device, dtype=history.dtype),
            node_batch_index,
            resolved_graph_count,
            name="target_month",
        )
        trend = _expand_graph_values(
            linear_time.to(device=history.device, dtype=history.dtype),
            node_batch_index,
            resolved_graph_count,
            name="linear_time",
        )
        angle = month * (2.0 * math.pi / 12.0)

        columns: list[torch.Tensor] = [water_lags[lag] for lag in LAGS]
        columns += [
            mean3,
            mean6,
            std6,
            mean3 - mean12,
            water_lags[1] - water_lags[12],
            last_observed,
            share_water,
            share_requests,
        ]
        columns += [torch.log1p(city_water[lag])[node_batch_index] for lag in LAGS]
        columns += [torch.log1p(city_requests[lag])[node_batch_index] for lag in LAGS]
        columns += [torch.sin(angle), torch.cos(angle), trend]
        values = torch.stack(columns, dim=-1)
        if not bool(torch.isfinite(values).all().item()):
            raise FloatingPointError("Autoregressive features are not finite.")
        return AutoregressiveFeatureOutput(values, self.output_names)


class AutoregressiveFeatureEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.output_dim = hidden_dim

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


__all__ = (
    "AutoregressiveFeatureEncoder",
    "AutoregressiveFeatureOutput",
    "CausalAutoregressiveFeatureBuilder",
    "LAGS",
    "autoregressive_feature_names",
)
