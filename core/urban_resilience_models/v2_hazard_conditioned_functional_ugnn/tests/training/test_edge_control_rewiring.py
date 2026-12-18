from __future__ import annotations

import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.edge_aware import (
    _degree_preserving_simple_rewire,
)


def _degree_vector(
    edge_index: torch.Tensor,
    edge_batch: torch.Tensor,
    relation: torch.Tensor,
    graph_id: int,
    relation_id: int,
    endpoint: int,
) -> torch.Tensor:
    selected = (edge_batch == graph_id) & (relation == relation_id)
    return torch.bincount(edge_index[endpoint, selected], minlength=16)


def test_rewired_control_is_deterministic_simple_typed_and_degree_preserving() -> None:
    edges = []
    graph_ids = []
    relation_ids = []
    for graph_id, offset in ((0, 0), (1, 8)):
        for relation_id, jump in ((0, 1), (1, 3)):
            for node in range(8):
                edges.append((offset + node, offset + (node + jump) % 8))
                graph_ids.append(graph_id)
                relation_ids.append(relation_id)
    edge_index = torch.tensor(edges, dtype=torch.long).T
    edge_batch = torch.tensor(graph_ids, dtype=torch.long)
    relation = torch.tensor(relation_ids, dtype=torch.long)

    first = _degree_preserving_simple_rewire(
        edge_index, edge_batch, relation, seed=29, batch_index=4
    )
    repeated = _degree_preserving_simple_rewire(
        edge_index, edge_batch, relation, seed=29, batch_index=4
    )
    different_seed = _degree_preserving_simple_rewire(
        edge_index, edge_batch, relation, seed=31, batch_index=4
    )

    assert torch.equal(first, repeated)
    assert not torch.equal(first, edge_index)
    assert not torch.equal(first, different_seed)
    for graph_id in (0, 1):
        for relation_id in (0, 1):
            selected = (edge_batch == graph_id) & (relation == relation_id)
            pairs = list(map(tuple, first[:, selected].T.tolist()))
            assert len(pairs) == len(set(pairs))
            assert all(source != target for source, target in pairs)
            for endpoint in (0, 1):
                assert torch.equal(
                    _degree_vector(
                        first,
                        edge_batch,
                        relation,
                        graph_id,
                        relation_id,
                        endpoint,
                    ),
                    _degree_vector(
                        edge_index,
                        edge_batch,
                        relation,
                        graph_id,
                        relation_id,
                        endpoint,
                    ),
                )
