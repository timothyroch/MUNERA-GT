from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pandas as pd
import pytest
import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.present_prediction_v0_adapter import (
    PresentPredictionV0Adapter,
    build_runtime_modules,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data.temporal_graph_extension import (
    TemporalGraphExtensionAdapter,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.causal_temporal_graph import (
    CausalTemporalContextPolicy,
    CausalTemporalContextCollator,
    build_causal_temporal_batch_plan,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.spatial_block_side_test import (
    apply_spatial_train_only_normalization,
    load_first_benchmark_spatial_assignment,
)


REPO = Path(__file__).resolve().parents[4]
BASE = REPO / (
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v0"
)
EXTENSION = REPO / (
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v1_temporal"
)
EDGE_PATH = EXTENSION / "relations/temporal_self_lag_1.parquet"
G1_NODE_TABLE = REPO / (
    "urban_graph_benchmark/outputs/mtl_311_water_v0/graphs/"
    "G1_tract_month_graph/node_table.parquet"
)


def _sha256_strings(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def adapters():
    base = PresentPredictionV0Adapter(
        BASE, device=torch.device("cpu"), dtype=torch.float32, verify_hashes=True
    )
    extension = TemporalGraphExtensionAdapter(base, EXTENSION, verify_hashes=True)
    modules = build_runtime_modules(
        device=torch.device("cpu"), dtype=torch.float32, random_seed=1776
    )
    return base, extension, modules


def test_artifact_has_exact_lag1_endpoints_count_direction_and_hash() -> None:
    table = pd.read_parquet(EDGE_PATH)
    assert len(table) == 51 * 484 == 24_684
    assert table["source_node_index"].equals(table["target_node_index"])
    assert table["source_zone_id"].astype(str).equals(
        table["target_zone_id"].astype(str)
    )
    assert (table["target_graph_index"] - table["source_graph_index"] == 1).all()
    source = pd.PeriodIndex(table["source_period_month"].astype(str), freq="M")
    target = pd.PeriodIndex(table["target_period_month"].astype(str), freq="M")
    assert ((target.astype("int64") - source.astype("int64")) == 1).all()
    assert set(table["edge_lag"].tolist()) == {1}
    assert set(table["relation_name"].astype(str)) == {"temporal_self_lag_1"}
    assert set(table["compiled_relation_name"].astype(str)) == {"temporal_memory"}
    assert not table.duplicated(
        [
            "source_graph_index",
            "source_node_index",
            "target_graph_index",
            "target_node_index",
        ]
    ).any()
    assert _sha256_strings(table["external_edge_id"].astype(str).tolist()) == (
        "d937c4965c27c3255a552068f69fc99c15361f49c48db681389e2fbf1f30ebe1"
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("stable_relation_id", "stable relation ID"),
        ("semantic_weight", "finite unit weights"),
        ("zone_crosswalk", "source tract labels"),
        ("month_crosswalk", "source month labels"),
        ("missing_edge", "edge count"),
    ),
)
def test_artifact_validation_rejects_self_consistent_but_wrong_tables(
    adapters, mutation: str, message: str
) -> None:
    _, extension, _ = adapters
    table = pd.read_parquet(EDGE_PATH)
    if mutation == "stable_relation_id":
        table.loc[0, "stable_relation_id"] = 999
    elif mutation == "semantic_weight":
        table.loc[0, "semantic_edge_weight"] = float("nan")
    elif mutation == "zone_crosswalk":
        table.loc[0, "source_zone_id"] = "wrong-tract"
        table.loc[0, "target_zone_id"] = "wrong-tract"
    elif mutation == "month_crosswalk":
        table.loc[0, "source_period_month"] = "1900-01"
        table.loc[0, "target_period_month"] = "1900-02"
    elif mutation == "missing_edge":
        table = table.iloc[1:].reset_index(drop=True)
    else:  # pragma: no cover - exhaustive parameter contract
        raise AssertionError(mutation)
    with pytest.raises(ValueError, match=message):
        extension._validate_edge_table(table)


def test_artifact_split_counts_and_hashes_are_stable() -> None:
    audit = json.loads(
        (EXTENSION / "metadata/temporal_edge_split_audit.json").read_text()
    )
    temporal = audit["stage04b_temporal_split"]
    assert {name: temporal[name]["edge_count"] for name in temporal} == {
        "train": 16_456,
        "validation": 3_872,
        "test": 4_356,
    }
    assert temporal["validation"]["cross_split_boundary_edge_count"] == 484
    assert temporal["test"]["cross_split_boundary_edge_count"] == 484
    spatial = audit["stage04c_spatial_split"]
    assert {name: spatial[name]["edge_count"] for name in spatial} == {
        "train": 18_105,
        "validation": 4_998,
        "test": 1_581,
    }
    assert all(item["cross_partition_edge_count"] == 0 for item in spatial.values())


def test_exact_tiny_endpoint_reference_is_independent() -> None:
    zones = ("A", "B")
    months = ("2025-01", "2025-02", "2025-03")
    expected = [
        (f"{months[t - 1]}::{zone}", f"{months[t]}::{zone}")
        for t in (1, 2)
        for zone in zones
    ]
    assert expected == [
        ("2025-01::A", "2025-02::A"),
        ("2025-01::B", "2025-02::B"),
        ("2025-02::A", "2025-03::A"),
        ("2025-02::B", "2025-03::B"),
    ]
    assert all(source.split("::")[1] == target.split("::")[1] for source, target in expected)


def test_batch_plan_adds_context_only_at_chunk_boundaries(adapters) -> None:
    base, _, _ = adapters
    eligible = tuple(
        base.graph_index.loc[
            base.graph_index["model_eligible"].astype(bool), "graph_index"
        ].astype(int)
    )
    full = build_causal_temporal_batch_plan(
        eligible,
        eligible_graph_indices=eligible,
        graph_index=base.graph_index,
    )
    assert full.context_graph_indices == ()
    assert full.packed_graph_indices == eligible
    chunk = build_causal_temporal_batch_plan(
        (3, 4),
        eligible_graph_indices=eligible,
        graph_index=base.graph_index,
    )
    assert chunk.context_graph_indices == (2,)
    assert chunk.packed_graph_indices == (2, 3, 4)
    assert chunk.target_graph_mask == (False, True, True)
    validation = build_causal_temporal_batch_plan(
        tuple(range(36, 44)),
        eligible_graph_indices=eligible,
        graph_index=base.graph_index,
    )
    assert validation.context_graph_indices == (35,)
    assert validation.packed_graph_indices == tuple(range(35, 44))
    test = build_causal_temporal_batch_plan(
        tuple(range(44, 53)),
        eligible_graph_indices=eligible,
        graph_index=base.graph_index,
    )
    assert test.context_graph_indices == (43,)


def test_batch_plan_rejects_nonconsecutive_or_future_order(adapters) -> None:
    base, _, _ = adapters
    eligible = tuple(range(1, 53))
    with pytest.raises(ValueError, match="consecutive"):
        build_causal_temporal_batch_plan(
            (2, 4), eligible_graph_indices=eligible, graph_index=base.graph_index
        )
    with pytest.raises(ValueError, match="consecutive"):
        build_causal_temporal_batch_plan(
            (4, 3), eligible_graph_indices=eligible, graph_index=base.graph_index
        )
    with pytest.raises(ValueError, match="context_depth=1"):
        build_causal_temporal_batch_plan(
            (3, 4),
            eligible_graph_indices=eligible,
            graph_index=base.graph_index,
            context_depth=2,
        )
    with pytest.raises(ValueError, match="context_depth must equal 1"):
        CausalTemporalContextPolicy(context_depth=2)


def test_runtime_remapping_full_52_and_two_month_pack(adapters) -> None:
    _, extension, modules = adapters
    kwargs = dict(
        hazard_embedding=modules.hazard_embedding,
        hazard_query_encoder=modules.hazard_query_encoder,
    )
    pair = extension.build_complete_model_inputs(
        (7, 8), relation_variant="temporal_lag1", **kwargs
    )
    graph = pair.source_graph
    assert graph.num_nodes == 2 * 484
    assert graph.num_edges == 484
    expected_source = torch.arange(484)
    expected_target = torch.arange(484, 968)
    assert torch.equal(graph.edge_index[0], expected_source)
    assert torch.equal(graph.edge_index[1], expected_target)
    assert torch.equal(graph.edge_batch_index, torch.zeros(484, dtype=torch.long))

    full = extension.build_complete_model_inputs(
        tuple(range(1, 53)), relation_variant="temporal_lag1", **kwargs
    )
    assert full.source_graph.num_nodes == 52 * 484
    assert full.source_graph.num_edges == 51 * 484
    assert int(full.source_graph.edge_index.max()) < full.source_graph.num_nodes


def test_context_nodes_are_never_supervised(adapters) -> None:
    base, extension, modules = adapters
    collator = CausalTemporalContextCollator(
        adapter=extension,
        relation_variant="temporal_lag1",
        hazard_embedding=modules.hazard_embedding,
        hazard_query_encoder=modules.hazard_query_encoder,
        eligible_graph_indices=tuple(range(1, 53)),
    )
    inputs = collator((3, 4))
    graph = inputs.source_graph
    assert graph.batch_size == 3
    assert not bool(graph.target_mask[:484].any().item())
    assert bool(graph.target_mask[484:].all().item())
    assert torch.equal(graph.targets[:484], torch.zeros_like(graph.targets[:484]))
    assert graph.metadata.extra_metadata["source_target_tensors_consumed_by_model"] is False
    assert graph.metadata.extra_metadata["context_target_values_sanitized"] is True


def test_direct_temporal_adapter_rejects_calendar_gaps(adapters) -> None:
    _, extension, modules = adapters
    with pytest.raises(ValueError, match="calendar consecutive"):
        extension.build_complete_model_inputs(
            (6, 8),
            relation_variant="temporal_lag1",
            hazard_embedding=modules.hazard_embedding,
            hazard_query_encoder=modules.hazard_query_encoder,
        )


def test_spatial_normalization_reaches_wrapper_model_tensors() -> None:
    base = PresentPredictionV0Adapter(
        BASE, device=torch.device("cpu"), dtype=torch.float32, verify_hashes=True
    )
    extension = TemporalGraphExtensionAdapter(base, EXTENSION, verify_hashes=True)
    modules = build_runtime_modules(
        device=torch.device("cpu"), dtype=torch.float32, random_seed=1776
    )
    kwargs = dict(
        graph_indices=(1, 2),
        relation_variant="temporal_lag1",
        hazard_embedding=modules.hazard_embedding,
        hazard_query_encoder=modules.hazard_query_encoder,
    )
    before = extension.build_complete_model_inputs(**kwargs)
    assignment = load_first_benchmark_spatial_assignment(
        G1_NODE_TABLE, base.node_index
    )
    audit = apply_spatial_train_only_normalization(
        extension.model_data_adapter, assignment
    )
    after = extension.build_complete_model_inputs(**kwargs)
    expected_current = torch.as_tensor(
        base.current_node_values[[1, 2]].reshape(
            after.source_graph.node_features.shape
        ),
        dtype=after.source_graph.node_features.dtype,
    )
    expected_history = torch.as_tensor(
        base.history_values[[1, 2]].reshape(after.source_history.history.shape),
        dtype=after.source_history.history.dtype,
    )
    assert audit["policy"] == "runtime_refit_on_spatial_train_tracts_only"
    assert "current_node_values" not in extension.__dict__
    assert "history_values" not in extension.__dict__
    assert torch.equal(after.source_graph.node_features.cpu(), expected_current)
    assert torch.equal(after.source_history.history.cpu(), expected_history)
    assert not torch.equal(
        before.source_graph.node_features, after.source_graph.node_features
    )
    assert not torch.equal(before.source_history.history, after.source_history.history)


@pytest.mark.parametrize("unsafe_kind", ("same", "nested", "ancestor"))
def test_builder_refuses_every_path_that_could_mutate_frozen_v0(
    unsafe_kind: str,
) -> None:
    script_path = REPO / (
        "data/ville_ai_unified_484_v0_ugnnv2/"
        "04e_build_temporal_graph_extension_v1.py"
    )
    spec = importlib.util.spec_from_file_location(
        f"stage04e_path_guard_{unsafe_kind}", script_path
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = script
    spec.loader.exec_module(script)
    unsafe = {
        "same": BASE,
        "nested": BASE / "forbidden_temporal_extension",
        "ancestor": BASE.parent,
    }[unsafe_kind]
    manifest = BASE / "metadata/dataset_manifest.json"
    before = hashlib.sha256(manifest.read_bytes()).hexdigest()
    args = SimpleNamespace(
        base_root=BASE,
        output_root=unsafe,
        g1_node_table=G1_NODE_TABLE,
        overwrite=True,
    )
    with pytest.raises(ValueError, match="disjoint"):
        script.build_extension(args)
    assert manifest.is_file()
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == before


def test_builder_treats_existing_extension_and_nested_runs_as_immutable() -> None:
    script_path = REPO / (
        "data/ville_ai_unified_484_v0_ugnnv2/"
        "04e_build_temporal_graph_extension_v1.py"
    )
    spec = importlib.util.spec_from_file_location(
        "stage04e_immutable_extension_guard", script_path
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = script
    spec.loader.exec_module(script)
    edge_hash = hashlib.sha256(EDGE_PATH.read_bytes()).hexdigest()
    nested_runs = EXTENSION / "training_runs_v21_spatial_ablation"
    args = SimpleNamespace(
        base_root=BASE,
        output_root=EXTENSION,
        g1_node_table=G1_NODE_TABLE,
        overwrite=True,
    )
    with pytest.raises(FileExistsError, match="immutable graph packs"):
        script.build_extension(args)
    assert EDGE_PATH.is_file()
    assert hashlib.sha256(EDGE_PATH.read_bytes()).hexdigest() == edge_hash
    assert nested_runs.is_dir()


@pytest.mark.parametrize("variant", ["no_edge", "spatial_adjacency", "random_placebo"])
def test_v0_variants_are_exactly_delegated(adapters, variant: str) -> None:
    base, extension, modules = adapters
    kwargs = dict(
        graph_indices=(5, 6),
        relation_variant=variant,
        hazard_embedding=modules.hazard_embedding,
        hazard_query_encoder=modules.hazard_query_encoder,
    )
    direct = base.build_complete_model_inputs(**kwargs)
    wrapped = extension.build_complete_model_inputs(**kwargs)
    assert direct.compiled_relation_registry.fingerprint() == (
        wrapped.compiled_relation_registry.fingerprint()
    )
    assert torch.equal(direct.source_graph.edge_index, wrapped.source_graph.edge_index)
    assert torch.equal(
        direct.source_graph.edge_relation_type,
        wrapped.source_graph.edge_relation_type,
    )
    assert torch.equal(direct.source_graph.node_features, wrapped.source_graph.node_features)
    assert torch.equal(direct.source_history.history, wrapped.source_history.history)


def test_combined_variant_keeps_relation_types_separate(adapters) -> None:
    _, extension, modules = adapters
    inputs = extension.build_complete_model_inputs(
        (9, 10),
        relation_variant="spatial_temporal_lag1",
        hazard_embedding=modules.hazard_embedding,
        hazard_query_encoder=modules.hazard_query_encoder,
    )
    graph = inputs.source_graph
    registry = inputs.compiled_relation_registry
    assert registry.relation_names == ("spatial_adjacency", "temporal_memory")
    spatial = graph.edge_relation_type == registry.index_for_name("spatial_adjacency")
    temporal = graph.edge_relation_type == registry.index_for_name("temporal_memory")
    assert int(spatial.sum()) == 2 * 2_300
    assert int(temporal.sum()) == 484
    assert not bool(
        (
            graph.node_batch_index[graph.edge_index[0, spatial]]
            != graph.node_batch_index[graph.edge_index[1, spatial]]
        ).any()
    )
    assert bool(
        (
            graph.node_batch_index[graph.edge_index[0, temporal]]
            < graph.node_batch_index[graph.edge_index[1, temporal]]
        ).all()
    )
