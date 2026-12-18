from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.temporal_relation import (
    CausalLag1TemporalRelation,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.relations.temporal_graph_extension import (
    compiled_temporal_extension_registry,
)


def _inputs(
    *,
    edge_index: torch.Tensor | None = None,
    external_node_ids: tuple[str, ...] | None = None,
):
    if edge_index is None:
        edge_index = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    if external_node_ids is None:
        external_node_ids = (
            "2025-01::A",
            "2025-01::B",
            "2025-02::A",
            "2025-02::B",
        )
    edge_count = int(edge_index.shape[1])
    graph = SimpleNamespace(
        num_nodes=len(external_node_ids),
        edge_index=edge_index,
        edge_relation_type=torch.zeros(edge_count, dtype=torch.long),
        edge_attributes=torch.ones((edge_count, 1)),
        edge_attribute_names=("edge_lag",),
        semantic_edge_weight=torch.ones(edge_count),
        node_batch_index=torch.tensor(
            [0, 0, 1, 1][: len(external_node_ids)], dtype=torch.long
        ),
        temporal=SimpleNamespace(
            origin_time=(
                "2025-01-01T00:00:00+00:00",
                "2025-02-01T00:00:00+00:00",
            )
        ),
        external_node_ids=external_node_ids,
    )
    return SimpleNamespace(
        source_graph=graph,
        compiled_relation_registry=compiled_temporal_extension_registry(
            ("temporal_memory",)
        ),
    )


def _module(alpha: float) -> CausalLag1TemporalRelation:
    module = CausalLag1TemporalRelation(
        hidden_dim=2,
        hazard_query_dim=1,
        conditioning_hidden_dim=3,
        initial_alpha=alpha,
    )
    with torch.no_grad():
        module.relation_transform.weight.copy_(torch.eye(2))
        module.relation_transform.bias.zero_()
        for branch in (module.relation_gate, module.edge_attention):
            for parameter in branch.parameters():
                parameter.zero_()
    return module


def test_hand_calculated_one_layer_temporal_message() -> None:
    module = _module(0.25)
    source = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [9.0, 9.0], [8.0, 8.0]]
    )
    target = torch.zeros_like(source)
    run = module(
        source_inputs=_inputs(),
        source_node_state=source,
        target_node_state=target,
        node_hazard_query=torch.zeros((4, 1)),
    )
    # transform=identity, gate=.5, sigmoid-attention=.5, alpha=.25.
    expected_residual = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [0.25, 0.5], [0.75, 1.0]]
    )
    assert torch.allclose(run.temporal_residual, expected_residual)
    assert torch.allclose(run.updated_node_state, expected_residual * 0.25)
    assert torch.equal(run.temporal_edge_index, torch.tensor([[0, 1], [2, 3]]))


def test_zero_temporal_alpha_is_exact_identity() -> None:
    module = _module(0.0)
    source = torch.randn(4, 2)
    target = torch.randn(4, 2)
    run = module(
        source_inputs=_inputs(),
        source_node_state=source,
        target_node_state=target,
        node_hazard_query=torch.randn(4, 1),
    )
    assert torch.equal(run.updated_node_state, target)


def test_relation_transform_gate_attention_and_delta_receive_gradients() -> None:
    module = _module(0.25)
    source = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]],
        requires_grad=True,
    )
    hooks: dict[str, int] = {"transform": 0, "gate": 0, "attention": 0}
    handles = [
        module.relation_transform.register_forward_hook(
            lambda *_: hooks.__setitem__("transform", hooks["transform"] + 1)
        ),
        module.relation_gate.register_forward_hook(
            lambda *_: hooks.__setitem__("gate", hooks["gate"] + 1)
        ),
        module.edge_attention.register_forward_hook(
            lambda *_: hooks.__setitem__("attention", hooks["attention"] + 1)
        ),
    ]
    run = module(
        source_inputs=_inputs(),
        source_node_state=source,
        target_node_state=torch.zeros(4, 2),
        node_hazard_query=torch.ones(4, 1),
    )
    run.updated_node_state.sum().backward()
    for handle in handles:
        handle.remove()
    assert hooks == {"transform": 1, "gate": 1, "attention": 1}
    for component in (
        module.relation_transform,
        module.relation_gate,
        module.edge_attention,
        module.delta_mixer,
    ):
        gradients = [
            parameter.grad
            for parameter in component.parameters()
            if parameter.grad is not None
        ]
        assert gradients
        assert sum(float(value.square().sum()) for value in gradients) > 0.0


def test_temporal_topology_removal_changes_only_enabled_branch() -> None:
    module = _module(0.25)
    source = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]
    )
    kwargs = dict(
        source_node_state=source,
        target_node_state=torch.zeros_like(source),
        node_hazard_query=torch.zeros(4, 1),
    )
    real = module(source_inputs=_inputs(), **kwargs).updated_node_state
    empty = _inputs(edge_index=torch.empty((2, 0), dtype=torch.long))
    removed = module(source_inputs=empty, **kwargs).updated_node_state
    assert not torch.equal(real, removed)
    assert torch.equal(removed, torch.zeros_like(removed))


def test_reverse_future_to_past_edge_is_rejected() -> None:
    module = _module(0.25)
    inputs = _inputs(edge_index=torch.tensor([[2], [0]], dtype=torch.long))
    with pytest.raises(ValueError, match="past-to-present"):
        module(
            source_inputs=inputs,
            source_node_state=torch.zeros(4, 2),
            target_node_state=torch.zeros(4, 2),
            node_hazard_query=torch.zeros(4, 1),
        )


def test_cross_tract_temporal_edge_is_rejected() -> None:
    module = _module(0.25)
    inputs = _inputs(edge_index=torch.tensor([[0], [3]], dtype=torch.long))
    with pytest.raises(ValueError, match="different tract"):
        module(
            source_inputs=inputs,
            source_node_state=torch.zeros(4, 2),
            target_node_state=torch.zeros(4, 2),
            node_hazard_query=torch.zeros(4, 1),
        )


def test_future_marker_cannot_change_earlier_temporal_output() -> None:
    module = _module(0.25)
    base_source = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]
    )
    marker = base_source.clone()
    marker[2:] = 1_000_000.0
    kwargs = dict(
        source_inputs=_inputs(),
        target_node_state=torch.zeros(4, 2),
        node_hazard_query=torch.zeros(4, 1),
    )
    earlier = module(source_node_state=base_source, **kwargs).updated_node_state[2:]
    marked = module(source_node_state=marker, **kwargs).updated_node_state[2:]
    assert torch.equal(earlier, marked)


def test_temporal_module_state_dict_round_trip() -> None:
    first = _module(0.25)
    second = _module(0.0)
    second.load_state_dict(first.state_dict())
    assert set(first.state_dict()) == set(second.state_dict())
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name])
