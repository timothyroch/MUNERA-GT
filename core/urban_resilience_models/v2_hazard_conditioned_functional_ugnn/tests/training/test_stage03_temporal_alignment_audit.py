from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch


def _stage03_module():
    repo = Path(__file__).resolve().parents[4]
    path = repo / "data/ville_ai_unified_484_v0_ugnnv2/03_build_v2_training_inputs.py"
    spec = importlib.util.spec_from_file_location("stage03_temporal_audit", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _nodes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "zone_id": [f"tract-{index:03d}" for index in range(484)],
            "benchmark_tract_index": np.arange(484),
        }
    )


def test_synthetic_supervision_is_chronological_and_node_aligned() -> None:
    stage03 = _stage03_module()
    nodes = _nodes()
    rows = []
    # Non-zero-padded and deliberately non-chronological input proves that
    # pd.Period order, not lexical input order, controls graph indices.
    for month in ("2022-10", "2022-2", "2022-3"):
        target_period = pd.Period(month, freq="M")
        for tract in reversed(range(484)):
            rows.append(
                {
                    "example_id": f"{target_period}:{tract}",
                    "zone_id": f"tract-{tract:03d}",
                    "benchmark_tract_index": tract,
                    "prediction_origin_period_month": month,
                    "history_cutoff_period_month": str(target_period - 1),
                    "target_period_month": month,
                    "forecast_horizon_months": 1,
                    "temporal_split": "train",
                }
            )
    ordered, months = stage03.canonicalize_supervision(pd.DataFrame(rows), nodes)

    assert [str(month) for month in months] == ["2022-02", "2022-03", "2022-10"]
    for graph_index, target_month in enumerate(months):
        block = ordered.loc[ordered["graph_index"] == graph_index]
        assert block["zone_id"].tolist() == nodes["zone_id"].tolist()
        assert block["node_index"].tolist() == list(range(484))
        assert set(block["target_period_obj"]) == {target_month}
        assert set(block["cutoff_period_obj"]) == {target_month - 1}


def test_synthetic_history_has_exact_t_minus_one_alignment_and_future_trap() -> None:
    stage03 = _stage03_module()
    nodes = _nodes()
    source_months = tuple(pd.period_range("2022-01", "2022-05", freq="M"))
    history_rows = []
    mask_rows = []
    for month_index, month in enumerate(source_months):
        for tract in range(484):
            value = tract * 1_000.0 + month_index
            if month == pd.Period("2022-05", freq="M"):
                value = 9_000_000.0 + tract  # future-only leakage marker
            history_rows.append(
                {
                    "zone_id": f"tract-{tract:03d}",
                    "period_month": str(month),
                    "available_from_period_month": str(month + 1),
                    "encoded_id_month": value,
                }
            )
            mask_rows.append(
                {
                    "zone_id": f"tract-{tract:03d}",
                    "period_month": str(month),
                    "encoded_id_month": True,
                }
            )
    graph_index = pd.DataFrame(
        {
            "graph_index": [0, 1, 2],
            "prediction_origin_period_month": ["2022-02", "2022-03", "2022-04"],
            "history_cutoff_period_month": ["2022-01", "2022-02", "2022-03"],
        }
    )
    values, timestep_mask, feature_mask, time_index, eligibility = (
        stage03.build_history_arrays(
            history=pd.DataFrame(history_rows).sample(frac=1.0, random_state=19),
            history_mask=pd.DataFrame(mask_rows).sample(frac=1.0, random_state=23),
            nodes=nodes,
            graph_index=graph_index,
            history_features=("encoded_id_month",),
            history_length=3,
        )
    )

    assert values.shape == (3, 484, 3, 1)
    assert timestep_mask[0, 17].tolist() == [False, False, True]
    assert timestep_mask[1, 17].tolist() == [False, True, True]
    assert timestep_mask[2, 17].tolist() == [True, True, True]
    assert values[2, 17, :, 0].tolist() == [17_000.0, 17_001.0, 17_002.0]
    assert feature_mask[2, 17, :, 0].tolist() == [True, True, True]
    assert not bool((values[np.isfinite(values)] >= 9_000_000.0).any())
    valid_times = time_index.loc[time_index["timestep_available"]]
    assert valid_times.groupby("graph_index")["period_month"].apply(list).to_dict() == {
        0: ["2022-01"],
        1: ["2022-01", "2022-02"],
        2: ["2022-01", "2022-02", "2022-03"],
    }
    assert eligibility["history_end_period_month"].tolist() == [
        "2022-01",
        "2022-02",
        "2022-03",
    ]


def test_frozen_52_month_batch_preserves_graph_tract_and_history_alignment() -> None:
    repo = Path(__file__).resolve().parents[4]
    root = repo / (
        "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
        "v2_pluvial_drainage_graph_v0"
    )
    if not root.is_dir():
        pytest.skip("frozen Stage03 pack is unavailable")
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.present_prediction_v0_adapter import (
        PresentPredictionV0Adapter,
    )

    adapter = PresentPredictionV0Adapter(root, verify_hashes=True)
    eligible = tuple(
        int(value)
        for value in adapter.graph_index.loc[
            adapter.graph_index["model_eligible"].astype(bool), "graph_index"
        ].tolist()
    )
    assert len(eligible) == 52
    packed = adapter.build_adapter_batch(eligible, relation_variant="no_edge")
    assert packed.source_history.history.shape == (52 * 484, 12, 20)
    assert packed.source_graph.node_batch_index.tolist() == [
        graph for graph in range(52) for _ in range(484)
    ]
    expected_history = torch.as_tensor(
        np.asarray(adapter.history_values[list(eligible)]).reshape(52 * 484, 12, 20)
    )
    assert torch.equal(packed.source_history.history.cpu(), expected_history)

    # Packing together and separately must preserve both end blocks exactly.
    for packed_graph_position, graph_index in ((0, eligible[0]), (51, eligible[-1])):
        single = adapter.build_adapter_batch((graph_index,), relation_variant="no_edge")
        start = packed_graph_position * 484
        stop = start + 484
        assert packed.source_graph.external_node_ids[start:stop] == (
            single.source_graph.external_node_ids
        )
        assert torch.equal(
            packed.source_history.history[start:stop], single.source_history.history
        )
        assert torch.equal(
            packed.source_graph.targets[start:stop], single.source_graph.targets
        )

    graph_rows = adapter.graph_index.set_index("graph_index")
    time_index = adapter.history_time_index
    for graph_index in eligible:
        row = graph_rows.loc[graph_index]
        target = pd.Period(str(row["target_period_month"]), freq="M")
        valid = time_index.loc[
            (time_index["graph_index"] == graph_index)
            & time_index["timestep_available"].astype(bool)
        ].sort_values("history_position")
        periods = [pd.Period(str(value), freq="M") for value in valid["period_month"]]
        assert periods == sorted(periods)
        assert periods[-1] == target - 1
        assert all(right == left + 1 for left, right in zip(periods, periods[1:]))
