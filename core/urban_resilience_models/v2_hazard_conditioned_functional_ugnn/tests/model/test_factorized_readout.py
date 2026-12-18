from __future__ import annotations

import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.factorized_readout import (
    ExactZeroGraphResidualMixer,
    FactorizedTemporalSpatialReadout,
    _graph_mean,
)


def test_factorized_outputs_retain_node_order_and_graph_month_alignment() -> None:
    module = FactorizedTemporalSpatialReadout(
        graph_state_dim=2,
        ordered_dim=2,
        autoregressive_dim=2,
        hazard_query_dim=2,
        hidden_dim=4,
        factorized=True,
    )
    base = torch.tensor([[1.0], [3.0], [7.0], [15.0]])
    graph_index = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    result = module(
        base_prediction=base,
        graph_state=torch.randn(4, 2),
        ordered_state=torch.randn(4, 2),
        autoregressive_state=torch.randn(4, 2),
        hazard_query_state=torch.randn(4, 2),
        node_batch_index=graph_index,
        graph_count=2,
        graph_delta_alpha=torch.tensor(0.0),
    )
    assert result.prediction.shape == base.shape
    assert torch.allclose(result.prediction, base, atol=1.0e-6)
    assert result.predicted_month_level.shape == (2, 1)
    reconstructed = (
        result.predicted_month_level[graph_index] + result.predicted_tract_score
    )
    assert torch.allclose(torch.expm1(reconstructed), base, atol=1.0e-6)


def test_exact_zero_graph_residual_reproduces_no_edge_state_and_has_gradient() -> None:
    mixer = ExactZeroGraphResidualMixer(0.0)
    no_edge = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    graph = torch.tensor([[9.0, 8.0], [7.0, 6.0]])
    output = mixer(no_edge, graph)
    assert torch.equal(output, no_edge)
    output.sum().backward()
    assert mixer.alpha.grad is not None
    assert mixer.alpha.grad.abs().item() > 0.0


def test_month_pooling_excludes_heldout_partition_nodes() -> None:
    values = torch.tensor([[2.0], [100.0], [4.0], [1000.0]])
    graph_index = torch.tensor([0, 0, 1, 1])
    selected = torch.tensor([True, False, True, False])
    before = _graph_mean(values, graph_index, 2, selected)
    values[~selected] = 1_000_000.0
    after = _graph_mean(values, graph_index, 2, selected)
    assert torch.equal(before, torch.tensor([[2.0], [4.0]]))
    assert torch.equal(before, after)
