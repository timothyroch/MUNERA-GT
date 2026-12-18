"""Stable ordered tract-month population audits for temporal Stage04 runs."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import pandas as pd


def _ordered_hash(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def build_temporal_observation_population_audit(
    graph_index: pd.DataFrame,
    node_index: pd.DataFrame,
    split_labels: Mapping[str, str],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Hash exact model order for each logical temporal partition."""

    required_graph = {
        "graph_index",
        "target_period_month",
        "temporal_split",
        "model_eligible",
    }
    missing = sorted(required_graph - set(graph_index.columns))
    if missing:
        raise ValueError(f"graph_index is missing population fields: {missing}.")
    if "zone_id" not in node_index.columns:
        raise ValueError("node_index is missing zone_id.")
    nodes = node_index.copy()
    if "internal_node_index" in nodes.columns:
        nodes = nodes.sort_values("internal_node_index", kind="stable")
    zones = nodes["zone_id"].astype(str).tolist()
    if len(set(zones)) != len(zones):
        raise ValueError("node_index contains duplicate zone_id values.")

    eligible = graph_index.loc[graph_index["model_eligible"].astype(bool)].copy()
    eligible["period"] = pd.PeriodIndex(
        eligible["target_period_month"].astype(str), freq="M"
    )
    eligible = eligible.sort_values(["period", "graph_index"], kind="stable")
    month_rows: list[dict[str, Any]] = []
    tract_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "observation_id_format": "target_period_month::zone_id",
        "observation_order": "chronological_graph_then_frozen_v2_node_axis",
        "partitions": {},
    }
    for logical_partition in ("train", "validation", "test"):
        physical_label = str(split_labels[logical_partition])
        selected = eligible.loc[
            eligible["temporal_split"].astype(str) == physical_label
        ]
        months = selected["target_period_month"].astype(str).tolist()
        ordered_ids = [f"{month}::{zone}" for month in months for zone in zones]
        summary["partitions"][logical_partition] = {
            "physical_label": physical_label,
            "tract_count": len(zones),
            "month_count": len(months),
            "observation_count": len(ordered_ids),
            "ordered_observation_ids_sha256": _ordered_hash(ordered_ids),
        }
        for month in months:
            month_ids = [f"{month}::{zone}" for zone in zones]
            month_rows.append(
                {
                    "partition": logical_partition,
                    "physical_label": physical_label,
                    "target_period_month": month,
                    "tract_count": len(zones),
                    "observation_count": len(month_ids),
                    "ordered_observation_ids_sha256": _ordered_hash(month_ids),
                }
            )
        for zone in zones:
            tract_ids = [f"{month}::{zone}" for month in months]
            tract_rows.append(
                {
                    "partition": logical_partition,
                    "physical_label": physical_label,
                    "zone_id": zone,
                    "month_count": len(months),
                    "observation_count": len(tract_ids),
                    "ordered_observation_ids_sha256": _ordered_hash(tract_ids),
                }
            )
    return summary, pd.DataFrame(month_rows), pd.DataFrame(tract_rows)


__all__ = ("build_temporal_observation_population_audit",)
