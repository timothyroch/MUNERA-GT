from __future__ import annotations

import pandas as pd

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.observation_population import (
    build_temporal_observation_population_audit,
)


def test_temporal_population_counts_hashes_and_order_are_exact() -> None:
    graph_index = pd.DataFrame(
        {
            "graph_index": [3, 1, 2, 0],
            "target_period_month": ["2022-04", "2022-02", "2022-03", "2022-01"],
            "temporal_split": ["test", "train", "validation", "train"],
            "model_eligible": [True, True, True, False],
        }
    )
    node_index = pd.DataFrame(
        {
            "internal_node_index": [1, 0],
            "zone_id": ["b", "a"],
        }
    )
    labels = {"train": "train", "validation": "validation", "test": "test"}
    summary, by_month, by_tract = build_temporal_observation_population_audit(
        graph_index, node_index, labels
    )

    assert summary["partitions"]["train"]["observation_count"] == 2
    assert summary["partitions"]["validation"]["observation_count"] == 2
    assert summary["partitions"]["test"]["observation_count"] == 2
    assert by_month["target_period_month"].tolist() == [
        "2022-02",
        "2022-03",
        "2022-04",
    ]
    assert by_tract.loc[by_tract["partition"] == "train", "zone_id"].tolist() == [
        "a",
        "b",
    ]
    repeated, _, _ = build_temporal_observation_population_audit(
        graph_index.sample(frac=1.0, random_state=4),
        node_index.sample(frac=1.0, random_state=5),
        labels,
    )
    assert repeated == summary
