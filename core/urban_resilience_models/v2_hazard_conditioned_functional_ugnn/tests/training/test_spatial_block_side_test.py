from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.spatial_block_side_test import (
    SpatialBlockTargetMaskCollator,
    apply_spatial_train_only_normalization,
    build_spatial_observation_population_audit,
    load_first_benchmark_spatial_assignment,
)


def _write_g1_table(tmp_path, rows):
    path = tmp_path / "node_table.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_assignment_is_aligned_to_v2_axis_and_counts_are_audited(tmp_path) -> None:
    path = _write_g1_table(
        tmp_path,
        [
            {"zone_id": "z2", "spatial_block_split": "validation"},
            {"zone_id": "z1", "spatial_block_split": "train"},
            {"zone_id": "z3", "spatial_block_split": "test"},
            {"zone_id": "z1", "spatial_block_split": "train"},
            {"zone_id": "z2", "spatial_block_split": "validation"},
            {"zone_id": "z3", "spatial_block_split": "test"},
        ],
    )
    v2_nodes = pd.DataFrame({"zone_id": ["z3", "z1", "z2"]})

    assignment = load_first_benchmark_spatial_assignment(path, v2_nodes)

    assert assignment.labels == ("test", "train", "validation")
    assert assignment.counts == {"train": 1, "validation": 1, "test": 1}
    assert assignment.audit(eligible_graph_months=5)["eligible_row_counts"] == {
        "train": 5,
        "validation": 5,
        "test": 5,
    }


def test_assignment_rejects_labels_that_change_across_months(tmp_path) -> None:
    path = _write_g1_table(
        tmp_path,
        [
            {"zone_id": "z1", "spatial_block_split": "train"},
            {"zone_id": "z1", "spatial_block_split": "test"},
        ],
    )
    with pytest.raises(ValueError, match="change across months"):
        load_first_benchmark_spatial_assignment(
            path, pd.DataFrame({"zone_id": ["z1"]})
        )


@dataclass(frozen=True)
class _Metadata:
    extra_metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Graph:
    targets: torch.Tensor
    target_mask: torch.Tensor
    node_batch_index: torch.Tensor
    batch_size: int
    metadata: _Metadata = field(default_factory=_Metadata)

    @property
    def num_nodes(self) -> int:
        return int(self.targets.shape[0])


@dataclass(frozen=True)
class _Inputs:
    source_graph: _Graph
    untouched: str = "same"


class _BaseCollator:
    def __init__(self, inputs: _Inputs) -> None:
        self.inputs = inputs

    def __call__(self, graph_indices):
        return self.inputs


def test_collator_masks_only_selected_tracts_and_never_changes_targets(tmp_path) -> None:
    path = _write_g1_table(
        tmp_path,
        [
            {"zone_id": "a", "spatial_block_split": "train"},
            {"zone_id": "b", "spatial_block_split": "validation"},
            {"zone_id": "c", "spatial_block_split": "test"},
        ],
    )
    assignment = load_first_benchmark_spatial_assignment(
        path, pd.DataFrame({"zone_id": ["a", "b", "c"]})
    )
    targets = torch.arange(6, dtype=torch.float32)[:, None]
    original_mask = torch.tensor([[True], [True], [False], [True], [False], [True]])
    inputs = _Inputs(
        _Graph(
            targets=targets,
            target_mask=original_mask,
            node_batch_index=torch.tensor([0, 0, 0, 1, 1, 1]),
            batch_size=2,
        )
    )

    result = SpatialBlockTargetMaskCollator(
        _BaseCollator(inputs), assignment, "validation", inductive_edges=False
    )([4, 5])

    assert torch.equal(result.source_graph.targets, targets)
    assert result.source_graph.targets.data_ptr() == targets.data_ptr()
    assert result.source_graph.target_mask.squeeze(1).tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    aggregation_mask = result.source_graph.metadata.extra_metadata[
        "v21_aggregation_mask"
    ]
    assert aggregation_mask.tolist() == [False, True, False] * 2
    assert result.untouched == "same"


@dataclass(frozen=True)
class _EdgeGraph(_Graph):
    edge_index: torch.Tensor = torch.empty((2, 0), dtype=torch.long)
    edge_relation_type: torch.Tensor = torch.empty(0, dtype=torch.long)
    edge_batch_index: torch.Tensor | None = None
    edge_attributes: torch.Tensor | None = None
    semantic_edge_weight: torch.Tensor | None = None
    external_edge_ids: tuple[str, ...] | None = None

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


def test_inductive_collator_removes_every_cross_partition_edge(tmp_path) -> None:
    path = _write_g1_table(
        tmp_path,
        [
            {"zone_id": "a", "spatial_block_split": "train"},
            {"zone_id": "b", "spatial_block_split": "validation"},
            {"zone_id": "c", "spatial_block_split": "test"},
        ],
    )
    assignment = load_first_benchmark_spatial_assignment(
        path, pd.DataFrame({"zone_id": ["a", "b", "c"]})
    )
    graph = _EdgeGraph(
        targets=torch.zeros((3, 1)),
        target_mask=torch.ones((3, 1), dtype=torch.bool),
        node_batch_index=torch.zeros(3, dtype=torch.long),
        batch_size=1,
        edge_index=torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]]),
        edge_relation_type=torch.zeros(4, dtype=torch.long),
        edge_batch_index=torch.zeros(4, dtype=torch.long),
        edge_attributes=torch.arange(4, dtype=torch.float32)[:, None],
        semantic_edge_weight=torch.ones(4),
        external_edge_ids=("aa", "ab", "ba", "bb"),
    )
    result = SpatialBlockTargetMaskCollator(
        _BaseCollator(_Inputs(graph)), assignment, "train", inductive_edges=True
    )([0])
    filtered = result.source_graph
    assert torch.equal(filtered.edge_index, torch.tensor([[0], [0]]))
    assert filtered.external_edge_ids == ("aa",)
    assert filtered.edge_attributes.flatten().tolist() == [0.0]


def test_partition_masks_are_disjoint_and_exhaustive(tmp_path) -> None:
    path = _write_g1_table(
        tmp_path,
        [
            {"zone_id": "a", "spatial_block_split": "train"},
            {"zone_id": "b", "spatial_block_split": "validation"},
            {"zone_id": "c", "spatial_block_split": "test"},
        ],
    )
    assignment = load_first_benchmark_spatial_assignment(
        path, pd.DataFrame({"zone_id": ["a", "b", "c"]})
    )
    masks = [assignment.mask(name) for name in ("train", "validation", "test")]
    assert torch.equal(sum((mask.int() for mask in masks)), torch.ones(3, dtype=torch.int))
    assert not bool((masks[0] & masks[1]).any())
    assert not bool((masks[0] & masks[2]).any())
    assert not bool((masks[1] & masks[2]).any())


def test_observation_population_hashes_exact_ordered_tract_month_ids(tmp_path) -> None:
    path = _write_g1_table(
        tmp_path,
        [
            {"zone_id": "a", "spatial_block_split": "train"},
            {"zone_id": "b", "spatial_block_split": "validation"},
            {"zone_id": "c", "spatial_block_split": "test"},
        ],
    )
    assignment = load_first_benchmark_spatial_assignment(
        path, pd.DataFrame({"zone_id": ["b", "a", "c"]})
    )
    graph_index = pd.DataFrame(
        {
            "graph_index": [2, 0, 1],
            "target_period_month": ["2022-11", "2022-09", "2022-10"],
            "model_eligible": [True, True, True],
        }
    )
    summary, by_month, by_tract = build_spatial_observation_population_audit(
        assignment, graph_index
    )

    assert summary["partitions"]["train"]["observation_count"] == 3
    assert by_month.loc[
        by_month["partition"] == "train", "target_period_month"
    ].tolist() == ["2022-09", "2022-10", "2022-11"]
    assert by_tract.groupby("partition")["observation_count"].sum().to_dict() == {
        "test": 3,
        "train": 3,
        "validation": 3,
    }
    repeated, _, _ = build_spatial_observation_population_audit(
        assignment, graph_index.sample(frac=1.0, random_state=9)
    )
    assert repeated == summary


def _normalization_adapter(tmp_path, heldout_value: float):
    root = tmp_path / f"adapter_{heldout_value}"
    (root / "preprocessing").mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "feature_family": "current_node",
                "feature_index": 0,
                "scaling_mean_after_imputation": 0.0,
                "scaling_std_after_imputation": 1.0,
            },
            {
                "feature_family": "current_node",
                "feature_index": 1,
                "scaling_mean_after_imputation": 0.0,
                "scaling_std_after_imputation": 1.0,
            },
            {
                "feature_family": "history",
                "feature_index": 0,
                "scaling_mean_after_imputation": 0.0,
                "scaling_std_after_imputation": 1.0,
            },
        ]
    ).to_csv(root / "preprocessing/training_statistics.csv", index=False)
    current_raw = torch.tensor(
        [
            [[1.0, 2.0], [heldout_value, heldout_value], [heldout_value, heldout_value]],
            [[3.0, 4.0], [heldout_value, heldout_value], [heldout_value, heldout_value]],
        ]
    ).numpy()
    current = torch.cat(
        (
            torch.as_tensor(current_raw),
            torch.ones((2, 3, 2)),
        ),
        dim=-1,
    ).numpy()
    history = torch.tensor(
        [
            [[[1.0], [2.0]], [[heldout_value], [heldout_value]], [[heldout_value], [heldout_value]]],
            [[[2.0], [3.0]], [[heldout_value], [heldout_value]], [[heldout_value], [heldout_value]]],
        ]
    ).numpy()
    return SimpleNamespace(
        root=root,
        feature_contract={
            "current_node_features": {"raw_value_feature_count": 2}
        },
        current_node_values=current,
        history_values=history,
        history_feature_observed_mask=torch.ones_like(
            torch.as_tensor(history), dtype=torch.bool
        ).numpy(),
        history_timestep_mask=torch.ones((2, 3, 2), dtype=torch.bool).numpy(),
        graph_index=pd.DataFrame(
            {"graph_index": [0, 1], "model_eligible": [True, True]}
        ),
        history_time_index=pd.DataFrame(
            [
                {"graph_index": 0, "history_position": 0, "period_ordinal": 1, "timestep_available": True},
                {"graph_index": 0, "history_position": 1, "period_ordinal": 2, "timestep_available": True},
                {"graph_index": 1, "history_position": 0, "period_ordinal": 2, "timestep_available": True},
                {"graph_index": 1, "history_position": 1, "period_ordinal": 3, "timestep_available": True},
            ]
        ),
    )


def test_spatial_normalization_is_fitted_only_on_training_tracts(tmp_path) -> None:
    assignment = type("Assignment", (), {})()
    assignment.mask = lambda partition: torch.tensor(
        [partition == "train", partition == "validation", partition == "test"]
    )
    first = _normalization_adapter(tmp_path, 100.0)
    second = _normalization_adapter(tmp_path, 1_000_000.0)

    first_audit = apply_spatial_train_only_normalization(first, assignment)
    second_audit = apply_spatial_train_only_normalization(second, assignment)

    assert first_audit["current_statistics_sha256"] == second_audit["current_statistics_sha256"]
    assert first_audit["history_statistics_sha256"] == second_audit["history_statistics_sha256"]
    assert torch.equal(
        torch.as_tensor(first.runtime_history_mean),
        torch.as_tensor(second.runtime_history_mean),
    )
    train_current = torch.as_tensor(first.current_node_values)[:, 0, :2]
    assert torch.allclose(train_current.mean(dim=0), torch.zeros(2), atol=1e-6)
    reconstructed_history = (
        torch.as_tensor(first.history_values) * torch.as_tensor(first.runtime_history_std)
        + torch.as_tensor(first.runtime_history_mean)
    )
    assert torch.allclose(
        reconstructed_history[:, 0, :, 0],
        torch.tensor([[1.0, 2.0], [2.0, 3.0]]),
        atol=1.0e-6,
    )
