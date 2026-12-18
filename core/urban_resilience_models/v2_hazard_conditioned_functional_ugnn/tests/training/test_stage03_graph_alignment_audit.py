from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch


def _root() -> Path:
    repo = Path(__file__).resolve().parents[4]
    root = repo / (
        "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
        "v2_pluvial_drainage_graph_v0"
    )
    if not root.is_dir():
        pytest.skip("frozen Stage03 pack is unavailable")
    return root


def test_real_edge_endpoints_offsets_relations_and_months_are_exact() -> None:
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.present_prediction_v0_adapter import (
        PresentPredictionV0Adapter,
    )

    root = _root()
    adapter = PresentPredictionV0Adapter(root, verify_hashes=True)
    graphs = tuple(
        int(value)
        for value in adapter.graph_index.loc[
            adapter.graph_index["model_eligible"].astype(bool), "graph_index"
        ].iloc[:2]
    )
    batch = adapter.build_adapter_batch(graphs, relation_variant="spatial_adjacency")
    table = pd.read_parquet(root / "relations/spatial_adjacency.parquet")
    base = torch.as_tensor(
        table[["source_node_index", "target_node_index"]].to_numpy(
            dtype=np.int64, copy=True
        ).T
    )
    edge_count = len(table)

    assert torch.equal(batch.source_graph.edge_index[:, :edge_count].cpu(), base)
    assert torch.equal(
        batch.source_graph.edge_index[:, edge_count:].cpu(), base + 484
    )
    assert batch.source_graph.edge_batch_index.tolist() == (
        [0] * edge_count + [1] * edge_count
    )
    assert torch.equal(
        batch.source_graph.node_batch_index[batch.source_graph.edge_index[0]],
        batch.source_graph.edge_batch_index,
    )
    assert torch.equal(
        batch.source_graph.node_batch_index[batch.source_graph.edge_index[1]],
        batch.source_graph.edge_batch_index,
    )
    assert set(batch.source_graph.edge_relation_type.tolist()) == {0}
    assert batch.source_graph.graph_ptr.tolist() == [0, 484, 968]


def test_frozen_random_control_is_distinct_simple_and_degree_preserving() -> None:
    root = _root()
    real = pd.read_parquet(root / "relations/spatial_adjacency.parquet")
    random = pd.read_parquet(root / "relations/random_placebo.parquet")
    endpoint_columns = ["source_node_index", "target_node_index"]
    real_pairs = list(map(tuple, real[endpoint_columns].to_numpy().tolist()))
    random_pairs = list(map(tuple, random[endpoint_columns].to_numpy().tolist()))

    assert random_pairs != real_pairs
    assert len(random_pairs) == len(set(random_pairs))
    assert all(source != target for source, target in random_pairs)
    assert sorted(real["source_node_index"].value_counts().tolist()) == sorted(
        random["source_node_index"].value_counts().tolist()
    )
    assert sorted(real["target_node_index"].value_counts().tolist()) == sorted(
        random["target_node_index"].value_counts().tolist()
    )


def test_current_stage03_declares_no_temporal_graph_edge_relation() -> None:
    contract = json.loads(
        (_root() / "relations/relation_variants.json").read_text()
    )
    variants = set(contract["variants"])
    assert variants == {
        "no_edge",
        "random_placebo",
        "centroid_knn",
        "spatial_adjacency",
    }
    assert not any("temporal" in name.lower() for name in variants)
