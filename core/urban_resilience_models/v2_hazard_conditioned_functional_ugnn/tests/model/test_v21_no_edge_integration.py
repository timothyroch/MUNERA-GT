from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys

import pytest
import torch


def _parquet_backend_available() -> bool:
    try:
        __import__("pyarrow")
        return True
    except ImportError:
        try:
            __import__("fastparquet")
            return True
        except ImportError:
            return False


def _load_runner(repo: Path, module_name: str):
    runner_path = repo / (
        "data/ville_ai_unified_484_v0_ugnnv2/"
        "04b_train_ranked_present_prediction_v0.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, runner_path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


def _temporal_args(root: Path, encoder: str) -> argparse.Namespace:
    return argparse.Namespace(
        relation_variant="temporal_lag1",
        seed=42,
        graph_layers=0,
        message_passing_dropout=0.0,
        edge_aware_message_passing=False,
        edge_attention_hidden_dim=16,
        relation_gate_hidden_dim=16,
        graph_delta_initial_alpha=0.0,
        temporal_delta_initial_alpha=0.01,
        warm_start_checkpoint=None,
        stage03_root=root,
        temporal_hidden_dim=64,
        temporal_encoder=encoder,
        temporal_layers=1,
        recurrent_dropout=0.05,
        transformer_num_heads=4,
        transformer_feedforward_dim=128,
        specialist_hidden_dim=32,
        factorized_predictor=True,
    )


def test_v21_relation_execution_contract_distinguishes_temporal_only() -> None:
    repo = Path(__file__).resolve().parents[4]
    runner = _load_runner(repo, "stage04b_relation_execution_contract_test")

    accepted = (
        argparse.Namespace(
            relation_variant="no_edge",
            graph_layers=0,
            edge_aware_message_passing=False,
        ),
        argparse.Namespace(
            relation_variant="temporal_lag1",
            graph_layers=0,
            edge_aware_message_passing=False,
        ),
        argparse.Namespace(
            relation_variant="spatial_adjacency",
            graph_layers=1,
            edge_aware_message_passing=True,
        ),
        argparse.Namespace(
            relation_variant="spatial_temporal_lag1",
            graph_layers=1,
            edge_aware_message_passing=True,
        ),
    )
    for args in accepted:
        runner._validate_relation_execution_contract(args)

    rejected = (
        (
            argparse.Namespace(
                relation_variant="temporal_lag1",
                graph_layers=1,
                edge_aware_message_passing=False,
            ),
            "requires --graph-layers 0",
        ),
        (
            argparse.Namespace(
                relation_variant="temporal_lag1",
                graph_layers=0,
                edge_aware_message_passing=True,
            ),
            "falsely advertise",
        ),
        (
            argparse.Namespace(
                relation_variant="spatial_temporal_lag1",
                graph_layers=0,
                edge_aware_message_passing=False,
            ),
            "requires --graph-layers 1",
        ),
    )
    for args, message in rejected:
        with pytest.raises(ValueError, match=message):
            runner._validate_relation_execution_contract(args)


@pytest.mark.skipif(not _parquet_backend_available(), reason="parquet backend unavailable")
def test_no_edge_v21_complete_forward_is_valid() -> None:
    repo = Path(__file__).resolve().parents[4]
    root = repo / (
        "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
        "v2_pluvial_drainage_graph_v0"
    )
    if not root.is_dir():
        pytest.skip("frozen Stage03 pack is unavailable")
    runner = _load_runner(repo, "stage04b_integration_test")

    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.present_prediction_v0_adapter import (
        PresentPredictionV0Adapter,
    )
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.step import (
        build_run_metadata,
    )

    adapter = PresentPredictionV0Adapter(root, verify_hashes=True)
    first = int(
        adapter.graph_index.loc[
            adapter.graph_index["model_eligible"].astype(bool), "graph_index"
        ].iloc[0]
    )
    args = argparse.Namespace(
        relation_variant="no_edge",
        seed=42,
        graph_layers=0,
        message_passing_dropout=0.0,
        edge_aware_message_passing=False,
        edge_attention_hidden_dim=16,
        relation_gate_hidden_dim=16,
        graph_delta_initial_alpha=0.0,
        warm_start_checkpoint=None,
        stage03_root=root,
        temporal_hidden_dim=64,
        temporal_encoder="gru",
        temporal_layers=1,
        recurrent_dropout=0.05,
        transformer_num_heads=4,
        transformer_feedforward_dim=None,
        specialist_hidden_dim=32,
        factorized_predictor=True,
    )
    bundle, source_inputs, _ = runner._build_runtime(args, adapter, first)
    metadata = build_run_metadata(
        source_inputs,
        experiment_name="v21-no-edge-test",
        run_id="v21-no-edge-test",
        random_seed=42,
        configuration={"relation_variant": "no_edge"},
    )
    output = bundle.complete_model(source_inputs, run_metadata=metadata)
    assert output.prediction_mean.shape == source_inputs.source_graph.targets.shape
    assert output.alignment.node_batch_index is source_inputs.source_graph.node_batch_index
    assert torch.isfinite(output.prediction_mean).all()
    assert not bundle.complete_model.message_passing_enabled

    perturbed_graph = replace(
        source_inputs.source_graph,
        targets=source_inputs.source_graph.targets + 9_000_000.0,
        target_mask=torch.zeros_like(source_inputs.source_graph.target_mask),
    )
    perturbed_inputs = replace(source_inputs, source_graph=perturbed_graph)
    perturbed_metadata = build_run_metadata(
        perturbed_inputs,
        experiment_name="v21-no-edge-test",
        run_id="v21-no-edge-test-target-perturbation",
        random_seed=42,
        configuration={"relation_variant": "no_edge"},
    )
    perturbed_output = bundle.complete_model(
        perturbed_inputs, run_metadata=perturbed_metadata
    )
    assert torch.equal(output.prediction_mean, perturbed_output.prediction_mean)
    assert torch.equal(output.ranking_score, perturbed_output.ranking_score)

    # A no-edge build must not consult any cached real topology.  Replace the
    # cache with an invalid/extreme table and rebuild the exact same graph.
    import pandas as pd

    adapter._relation_tables["spatial_adjacency"] = pd.DataFrame(
        {
            "source_node_index": [483, 482],
            "target_node_index": [0, 1],
        }
    )
    altered_inputs = adapter.build_complete_model_inputs(
        (first,),
        relation_variant="no_edge",
        hazard_embedding=bundle.hazard_embedding,
        hazard_query_encoder=bundle.hazard_query_encoder,
    )
    altered_metadata = build_run_metadata(
        altered_inputs,
        experiment_name="v21-no-edge-test",
        run_id="v21-no-edge-test-altered-topology",
        random_seed=42,
        configuration={"relation_variant": "no_edge"},
    )
    altered = bundle.complete_model(altered_inputs, run_metadata=altered_metadata)
    assert altered_inputs.source_graph.num_edges == 0
    assert torch.equal(output.prediction_mean, altered.prediction_mean)
    assert torch.equal(output.ranking_score, altered.ranking_score)


@pytest.mark.skipif(not _parquet_backend_available(), reason="parquet backend unavailable")
@pytest.mark.parametrize("encoder", ("gru", "lstm", "transformer"))
def test_temporal_lag1_full_stack_forward_backward_encoder_compatibility(
    encoder: str,
) -> None:
    repo = Path(__file__).resolve().parents[4]
    root = repo / (
        "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
        "v2_pluvial_drainage_graph_v0"
    )
    extension_root = repo / (
        "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
        "v2_pluvial_drainage_graph_v1_temporal"
    )
    if not root.is_dir() or not extension_root.is_dir():
        pytest.skip("versioned Stage03/temporal graph packs are unavailable")
    runner = _load_runner(repo, f"stage04b_temporal_{encoder}_integration_test")
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.present_prediction_v0_adapter import (
        PresentPredictionV0Adapter,
    )
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.temporal_graph_extension import (
        TemporalGraphExtensionAdapter,
    )
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.step import (
        build_run_metadata,
    )

    base = PresentPredictionV0Adapter(root, verify_hashes=True)
    adapter = TemporalGraphExtensionAdapter(base, extension_root, verify_hashes=True)
    args = _temporal_args(root, encoder)
    bundle, _, _ = runner._build_runtime(args, adapter, 1)
    inputs = adapter.build_complete_model_inputs(
        (1, 2),
        relation_variant="temporal_lag1",
        hazard_embedding=bundle.hazard_embedding,
        hazard_query_encoder=bundle.hazard_query_encoder,
    )
    metadata = build_run_metadata(
        inputs,
        experiment_name="temporal-encoder-compatibility",
        run_id=f"temporal-{encoder}",
        random_seed=42,
        configuration={"encoder": encoder},
    )
    bundle.train(False)
    run = bundle.complete_model.forward_with_run(inputs, run_metadata=metadata)
    output = run.public_output
    assert output.prediction_mean.shape == (968, 1)
    assert output.ranking_score is not None
    assert torch.isfinite(output.prediction_mean).all()
    assert torch.isfinite(output.ranking_score).all()
    assert run.temporal_relation_run is not None
    assert run.temporal_relation_run.temporal_edge_count == 484
    assert (
        bundle.complete_model.ordered_temporal_encoder.config.encoder_type
        == encoder
    )

    perturbed_graph = replace(
        inputs.source_graph,
        targets=inputs.source_graph.targets + 1_000_000.0,
        target_mask=torch.zeros_like(inputs.source_graph.target_mask),
    )
    perturbed_inputs = replace(inputs, source_graph=perturbed_graph)
    perturbed_metadata = build_run_metadata(
        perturbed_inputs,
        experiment_name="temporal-target-leakage-trap",
        run_id=f"temporal-{encoder}-target-trap",
        random_seed=42,
        configuration={"encoder": encoder},
    )
    perturbed = bundle.complete_model(
        perturbed_inputs, run_metadata=perturbed_metadata
    )
    assert torch.equal(output.prediction_mean, perturbed.prediction_mean)
    assert torch.equal(output.ranking_score, perturbed.ranking_score)

    first_loss = (
        output.prediction_mean.square().mean()
        + output.ranking_score.square().mean()
        + 0.01 * run.mixed_graph_state.square().mean()
    )
    first_loss.backward()
    temporal_relation = bundle.complete_model.temporal_relation
    assert temporal_relation is not None

    def gradient_squared_norm(
        component_name: str,
        component: torch.nn.Module,
    ) -> float:
        gradients = [
            parameter.grad
            for parameter in component.parameters()
            if parameter.grad is not None
        ]
        assert gradients, f"{component_name} produced no gradient tensors"
        return sum(float(value.square().sum()) for value in gradients)

    first_step_active = (
        ("temporal_relation_transform", temporal_relation.relation_transform),
        ("temporal_relation_gate", temporal_relation.relation_gate),
        ("temporal_edge_attention", temporal_relation.edge_attention),
        ("temporal_delta_mixer", temporal_relation.delta_mixer),
        (
            "tract_ranking_output_layer",
            bundle.complete_model.factorized_readout.tract_ranking_branch[-1],
        ),
        (
            "month_level_output_layer",
            bundle.complete_model.factorized_readout.month_level_branch[-1],
        ),
    )
    for component_name, component in first_step_active:
        assert gradient_squared_norm(component_name, component) > 0.0, (
            f"{component_name} had an all-zero first-step gradient"
        )

    ordered_encoder = bundle.complete_model.ordered_temporal_encoder
    assert gradient_squared_norm("ordered_temporal_encoder", ordered_encoder) == 0.0, (
        "The ordered encoder should be gradient-blocked on the first step by "
        "the intentionally zero-initialized factorized output layers."
    )

    factorized_optimizer = torch.optim.SGD(
        bundle.complete_model.factorized_readout.parameters(),
        lr=1.0e-3,
    )
    factorized_optimizer.step()
    for parameter in bundle.parameters():
        parameter.grad = None

    # Rebuild the batch so hazard-embedding and hazard-query tensors belong
    # to a fresh autograd graph, exactly as they do for the next loader batch
    # during training. Reusing ``inputs`` here would incorrectly backpropagate
    # through the already-freed first-step graph.
    second_inputs = adapter.build_complete_model_inputs(
        (1, 2),
        relation_variant="temporal_lag1",
        hazard_embedding=bundle.hazard_embedding,
        hazard_query_encoder=bundle.hazard_query_encoder,
    )
    second_metadata = build_run_metadata(
        second_inputs,
        experiment_name="temporal-encoder-compatibility",
        run_id=f"temporal-{encoder}-after-factorized-step",
        random_seed=42,
        configuration={"encoder": encoder, "gradient_step": 2},
    )
    second_run = bundle.complete_model.forward_with_run(
        second_inputs,
        run_metadata=second_metadata,
    )
    second_output = second_run.public_output
    assert second_output.ranking_score is not None
    second_loss = (
        second_output.prediction_mean.square().mean()
        + second_output.ranking_score.square().mean()
    )
    second_loss.backward()
    assert gradient_squared_norm("ordered_temporal_encoder", ordered_encoder) > 0.0, (
        "The ordered encoder still had zero gradient after the factorized "
        "output layers received their first optimizer update."
    )


@pytest.mark.skipif(not _parquet_backend_available(), reason="parquet backend unavailable")
def test_temporal_predictions_are_invariant_to_valid_batch_decomposition() -> None:
    repo = Path(__file__).resolve().parents[4]
    root = repo / (
        "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
        "v2_pluvial_drainage_graph_v0"
    )
    extension_root = repo / (
        "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
        "v2_pluvial_drainage_graph_v1_temporal"
    )
    if not root.is_dir() or not extension_root.is_dir():
        pytest.skip("versioned Stage03/temporal graph packs are unavailable")
    runner = _load_runner(repo, "stage04b_temporal_chunk_equivalence_test")
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.present_prediction_v0_adapter import (
        PresentPredictionV0Adapter,
    )
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.temporal_graph_extension import (
        TemporalGraphExtensionAdapter,
    )
    from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.step import (
        build_run_metadata,
    )

    base = PresentPredictionV0Adapter(root, verify_hashes=True)
    adapter = TemporalGraphExtensionAdapter(base, extension_root, verify_hashes=True)
    args = _temporal_args(root, "gru")
    bundle, _, _ = runner._build_runtime(args, adapter, 1)
    bundle.train(False)

    def predict(indices: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = adapter.build_complete_model_inputs(
            indices,
            relation_variant="temporal_lag1",
            hazard_embedding=bundle.hazard_embedding,
            hazard_query_encoder=bundle.hazard_query_encoder,
        )
        metadata = build_run_metadata(
            inputs,
            experiment_name="temporal-chunk-equivalence",
            run_id="chunk-" + "-".join(map(str, indices)),
            random_seed=42,
            configuration={"indices": indices},
        )
        with torch.no_grad():
            output = bundle.complete_model(inputs, run_metadata=metadata)
        return (
            output.prediction_mean.reshape(len(indices), 484, 1),
            output.ranking_score.reshape(len(indices), 484, 1),
        )

    full_prediction, full_ranking = predict((1, 2, 3, 4))
    first_prediction, first_ranking = predict((1, 2))
    second_prediction, second_ranking = predict((2, 3, 4))
    assert torch.allclose(full_prediction[:2], first_prediction, atol=1e-6, rtol=1e-6)
    assert torch.allclose(full_ranking[:2], first_ranking, atol=1e-6, rtol=1e-6)
    assert torch.allclose(full_prediction[2:], second_prediction[1:], atol=1e-6, rtol=1e-6)
    assert torch.allclose(full_ranking[2:], second_ranking[1:], atol=1e-6, rtol=1e-6)
