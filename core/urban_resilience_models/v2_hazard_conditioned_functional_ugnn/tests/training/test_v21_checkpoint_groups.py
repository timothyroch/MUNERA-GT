from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.autoregressive_features import (
    AutoregressiveFeatureEncoder,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.factorized_readout import (
    ExactZeroGraphResidualMixer,
    FactorizedTemporalSpatialReadout,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.ordered_temporal_encoder import (
    OrderedTemporalEncoder,
    OrderedTemporalEncoderConfig,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.temporal_relation import (
    CausalLag1TemporalRelation,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.parameter_groups import (
    build_v21_parameter_groups,
    set_v21_training_phase,
)


class _Readout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_layers = nn.ModuleList([nn.Linear(4, 4)])
        self.output_layer = nn.Linear(4, 1)


class _MessagePassing(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transform = nn.Linear(4, 4)
        self.edge_attention = nn.Linear(2, 1)
        self.relation_gate = nn.Linear(4, 1)
        self.graph_delta_logit = nn.Parameter(torch.tensor(-4.0))


class _Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.node_state_pipeline = nn.Linear(4, 4)
        self.message_passing_pipeline = _MessagePassing()
        self.readout = _Readout()


class _Complete(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base_model = _Base()
        self.ordered_temporal_encoder = OrderedTemporalEncoder(
            OrderedTemporalEncoderConfig(input_dim=2, hidden_dim=4)
        )
        self.autoregressive_encoder = AutoregressiveFeatureEncoder(5, 4)
        self.factorized_readout = FactorizedTemporalSpatialReadout(
            graph_state_dim=4,
            ordered_dim=4,
            autoregressive_dim=4,
            hazard_query_dim=4,
            hidden_dim=4,
        )
        self.graph_delta_mixer = ExactZeroGraphResidualMixer(0.0)
        self.temporal_relation = CausalLag1TemporalRelation(
            hidden_dim=4,
            hazard_query_dim=4,
            conditioning_hidden_dim=4,
            initial_alpha=0.01,
        )


@dataclass
class _Bundle:
    hazard_embedding: nn.Module
    hazard_query_encoder: nn.Module
    complete_model: nn.Module

    @classmethod
    def build(cls) -> "_Bundle":
        return cls(nn.Embedding(3, 4), nn.Linear(4, 4), _Complete())

    def state_modules(self) -> dict[str, nn.Module]:
        return {
            "hazard_embedding": self.hazard_embedding,
            "hazard_query_encoder": self.hazard_query_encoder,
            "complete_model": self.complete_model,
        }

    def parameters(self):
        seen: set[int] = set()
        for module in self.state_modules().values():
            for parameter in module.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield parameter


def test_checkpoint_resume_contains_new_modules_and_optimizer_groups(tmp_path) -> None:
    bundle = _Bundle.build()
    groups = build_v21_parameter_groups(bundle)
    optimizer = torch.optim.AdamW(groups.optimizer_groups)
    loss = sum(parameter.square().sum() for parameter in bundle.parameters())
    loss.backward()
    optimizer.step()
    expected = {
        name: tensor.detach().clone()
        for name, tensor in bundle.complete_model.state_dict().items()
    }
    path = tmp_path / "v21.pt"
    identity = {"stage": "04b-test", "configuration": "fixed"}
    save_training_checkpoint(
        path,
        runtime_bundle=bundle,
        optimizer=optimizer,
        epoch=2,
        identity=identity,
        metrics={"validation_spearman": 0.7},
        best_validation_metric=0.7,
        best_epoch=2,
        early_stopping_counter=0,
        include_rng_state=False,
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    keys = set(payload["model_states"]["complete_model"])
    assert any(name.startswith("ordered_temporal_encoder.") for name in keys)
    assert any(name.startswith("autoregressive_encoder.") for name in keys)
    assert any(name.startswith("factorized_readout.") for name in keys)
    assert "graph_delta_mixer.alpha" in keys
    assert any(name.startswith("temporal_relation.") for name in keys)
    assert {group["name"] for group in payload["optimizer_state"]["param_groups"]} >= {
        "ordered_temporal",
        "autoregressive",
        "month_level",
        "tract_ranking",
        "graph_delta",
        "temporal_message_passing",
        "temporal_conditioning",
        "temporal_delta",
    }

    restored = _Bundle.build()
    restored_groups = build_v21_parameter_groups(restored)
    restored_optimizer = torch.optim.AdamW(restored_groups.optimizer_groups)
    load_training_checkpoint(
        path,
        runtime_bundle=restored,
        optimizer=restored_optimizer,
        expected_identity=identity,
    )
    for name, tensor in restored.complete_model.state_dict().items():
        assert torch.equal(tensor, expected[name])


def test_specialist_phase_freezes_backbone_then_joint_phase_unfreezes() -> None:
    bundle = _Bundle.build()
    groups = build_v21_parameter_groups(bundle)
    set_v21_training_phase(groups, "specialist_residual")
    assert all(not value.requires_grad for value in groups.parameters_by_group["backbone"])
    assert all(value.requires_grad for value in groups.parameters_by_group["ordered_temporal"])
    set_v21_training_phase(groups, "joint")
    assert all(value.requires_grad for value in bundle.parameters())
