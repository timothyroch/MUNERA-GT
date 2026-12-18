"""Additive adapter for the versioned causal lag-1 graph-pack extension.

The wrapped :class:`PresentPredictionV0Adapter` remains the sole owner of
frozen Stage03 tensors.  This adapter reads a small versioned edge extension,
remaps its canonical graph/node endpoints into each packed runtime batch, and
returns ordinary ``CompleteModelInputs``.  Existing v0 variants are delegated
without replacement so their tensors and compiled registries remain exact.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from ..constants import (
    REL_RANDOM_PLACEBO,
    REL_SPATIAL_ADJACENCY,
    REL_TEMPORAL_MEMORY,
)
from ..model.input_validation import validate_complete_model_inputs
from ..relations.temporal_graph_extension import (
    ALL_TEMPORAL_EXTENSION_VARIANTS,
    PRESERVED_V0_RELATION_VARIANTS,
    TEMPORAL_GRAPH_EXTENSION_PROFILE,
    TEMPORAL_GRAPH_EXTENSION_SCHEMA_VERSION,
    TEMPORAL_LAG_1_MONTHS,
    TEMPORAL_RELATION_VARIANTS,
    TEMPORAL_SELF_LAG_1_EDGE_KIND,
    compiled_temporal_extension_registry,
)
from ..relations.relation_registry import DEFAULT_RELATION_REGISTRY


REQUIRED_EDGE_COLUMNS = frozenset(
    {
        "source_graph_index",
        "source_node_index",
        "target_graph_index",
        "target_node_index",
        "source_period_month",
        "target_period_month",
        "source_zone_id",
        "target_zone_id",
        "source_temporal_split",
        "target_temporal_split",
        "relation_name",
        "compiled_relation_name",
        "stable_relation_id",
        "edge_lag",
        "semantic_edge_weight",
        "external_edge_id",
    }
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _month_ordinal(value: Any) -> int:
    period = pd.Period(str(value), freq="M")
    return int(period.ordinal)


def _variant_base_relation(variant: str) -> str:
    return {
        "temporal_lag1": "no_edge",
        "spatial_temporal_lag1": "spatial_adjacency",
        "random_placebo_temporal_lag1": "random_placebo",
    }[variant]


def _variant_compiled_relations(variant: str) -> tuple[str, ...]:
    return {
        "temporal_lag1": (REL_TEMPORAL_MEMORY,),
        "spatial_temporal_lag1": (
            REL_SPATIAL_ADJACENCY,
            REL_TEMPORAL_MEMORY,
        ),
        "random_placebo_temporal_lag1": (
            REL_RANDOM_PLACEBO,
            REL_TEMPORAL_MEMORY,
        ),
    }[variant]


class TemporalGraphExtensionAdapter:
    """Wrap the frozen adapter with explicit causal temporal relations."""

    def __init__(
        self,
        base_adapter: Any,
        extension_root: str | Path,
        *,
        verify_hashes: bool = True,
    ) -> None:
        self.base_adapter = base_adapter
        self.extension_root = Path(extension_root).resolve()
        contract_path = self.extension_root / "metadata/lineage.json"
        relation_path = (
            self.extension_root / "relations/temporal_self_lag_1.parquet"
        )
        variants_path = self.extension_root / "relations/relation_variants.json"
        for path in (contract_path, relation_path, variants_path):
            if not path.is_file():
                raise FileNotFoundError(f"Temporal graph extension file is missing: {path}")

        self.lineage = json.loads(contract_path.read_text())
        self.relation_contract = json.loads(variants_path.read_text())
        if self.lineage.get("schema_version") != TEMPORAL_GRAPH_EXTENSION_SCHEMA_VERSION:
            raise ValueError("Unsupported temporal graph extension schema version.")
        if self.lineage.get("profile_name") != TEMPORAL_GRAPH_EXTENSION_PROFILE:
            raise ValueError("Unexpected temporal graph extension profile name.")
        if self.lineage.get("base_stage03_fingerprint") != base_adapter.stage03_fingerprint:
            raise ValueError("Temporal extension and frozen Stage03 fingerprints differ.")
        eligible_count = int(
            base_adapter.graph_index["model_eligible"].astype(bool).sum()
        )
        lineage_counts = {
            "node_count_per_graph": len(base_adapter.node_index),
            "eligible_graph_month_count": eligible_count,
            "eligible_internal_transition_count": max(eligible_count - 1, 0),
        }
        for field, expected_value in lineage_counts.items():
            if self.lineage.get(field) != expected_value:
                raise ValueError(
                    f"Temporal extension lineage {field} differs from frozen v0."
                )
        if (
            self.relation_contract.get("schema_version")
            != TEMPORAL_GRAPH_EXTENSION_SCHEMA_VERSION
            or self.relation_contract.get("profile_name")
            != TEMPORAL_GRAPH_EXTENSION_PROFILE
            or self.relation_contract.get("edge_table")
            != "relations/temporal_self_lag_1.parquet"
        ):
            raise ValueError("Temporal relation-variant contract is inconsistent.")
        observed_variants = set(
            (self.relation_contract.get("variants") or {}).keys()
        )
        if observed_variants != set(ALL_TEMPORAL_EXTENSION_VARIANTS):
            raise ValueError(
                "Temporal relation-variant contract has missing or extra variants."
            )
        if verify_hashes:
            expected = self.lineage.get("temporal_edge_table_sha256")
            observed = _sha256_file(relation_path)
            if expected != observed:
                raise ValueError(
                    "Temporal edge table hash differs from the lineage contract."
                )

        table = pd.read_parquet(relation_path).reset_index(drop=True)
        missing = sorted(REQUIRED_EDGE_COLUMNS - set(table.columns))
        if missing:
            raise ValueError(f"Temporal edge table is missing columns: {missing}.")
        self.temporal_edges = self._validate_edge_table(table)
        self._compiled_registries = {
            variant: compiled_temporal_extension_registry(
                _variant_compiled_relations(variant)
            )
            for variant in TEMPORAL_RELATION_VARIANTS
        }
        self.temporal_extension_identity = {
            "schema_version": self.lineage["schema_version"],
            "profile_name": self.lineage["profile_name"],
            "lineage_sha256": _sha256_file(contract_path),
            "relation_variants_sha256": _sha256_file(variants_path),
            "temporal_edge_table_sha256": self.lineage[
                "temporal_edge_table_sha256"
            ],
            "base_stage03_fingerprint": self.lineage[
                "base_stage03_fingerprint"
            ],
            "compiled_registry_fingerprints": {
                variant: registry.fingerprint()
                for variant, registry in self._compiled_registries.items()
            },
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_adapter, name)

    @property
    def model_data_adapter(self) -> Any:
        """Adapter that owns the arrays used to construct model tensors.

        Attribute reads can safely delegate through ``__getattr__``, but an
        assignment on this wrapper would otherwise create a shadow attribute
        that ``base_adapter.build_complete_model_inputs`` never reads.  Runtime
        preprocessing must therefore mutate this explicitly named owner.
        """

        return self.base_adapter

    @property
    def temporal_relation_enabled(self) -> bool:
        return True

    def base_relation_variant(self, relation_variant: str) -> str:
        if relation_variant in TEMPORAL_RELATION_VARIANTS:
            return _variant_base_relation(relation_variant)
        if relation_variant in PRESERVED_V0_RELATION_VARIANTS:
            return relation_variant
        raise ValueError(f"Unknown extension variant {relation_variant!r}.")

    def _validate_edge_table(self, table: pd.DataFrame) -> pd.DataFrame:
        numeric = (
            "source_graph_index",
            "source_node_index",
            "target_graph_index",
            "target_node_index",
            "edge_lag",
            "stable_relation_id",
        )
        for column in numeric:
            table[column] = pd.to_numeric(table[column], errors="raise").astype(
                np.int64
            )
        if set(table["relation_name"].astype(str)) != {
            TEMPORAL_SELF_LAG_1_EDGE_KIND
        }:
            raise ValueError("Temporal edge table contains another edge subtype.")
        if set(table["compiled_relation_name"].astype(str)) != {
            REL_TEMPORAL_MEMORY
        }:
            raise ValueError("Temporal edges are not mapped to temporal_memory.")
        expected_relation_id = DEFAULT_RELATION_REGISTRY.get_entry_by_name(
            REL_TEMPORAL_MEMORY
        ).specification.relation_id
        if set(table["stable_relation_id"].tolist()) != {
            expected_relation_id
        }:
            raise ValueError("Temporal edges use the wrong stable relation ID.")
        if set(table["edge_lag"].tolist()) != {TEMPORAL_LAG_1_MONTHS}:
            raise ValueError("Temporal edge table is not exact lag-1.")
        if not bool(
            (table["source_graph_index"] + 1 == table["target_graph_index"]).all()
        ):
            raise ValueError("Temporal graph indices are not strict past-to-present.")
        if not bool(
            (table["source_node_index"] == table["target_node_index"]).all()
        ):
            raise ValueError("Temporal edges connect different canonical node indices.")
        if not bool(
            (table["source_zone_id"].astype(str) == table["target_zone_id"].astype(str)).all()
        ):
            raise ValueError("Temporal edges connect different tracts.")
        month_delta = np.asarray(
            [
                _month_ordinal(target) - _month_ordinal(source)
                for source, target in zip(
                    table["source_period_month"],
                    table["target_period_month"],
                    strict=True,
                )
            ],
            dtype=np.int64,
        )
        if not bool((month_delta == TEMPORAL_LAG_1_MONTHS).all()):
            raise ValueError("Temporal edge months are not genuinely consecutive.")
        if table["external_edge_id"].astype(str).duplicated().any():
            raise ValueError("Temporal edge table contains duplicate edge IDs.")
        endpoint_columns = [
            "source_graph_index",
            "source_node_index",
            "target_graph_index",
            "target_node_index",
        ]
        if table.duplicated(endpoint_columns).any():
            raise ValueError("Temporal edge table contains duplicate endpoints.")
        weights = pd.to_numeric(
            table["semantic_edge_weight"], errors="raise"
        ).to_numpy(dtype=np.float64, copy=True)
        if not np.isfinite(weights).all() or not bool((weights == 1.0).all()):
            raise ValueError(
                "Lag-1 temporal semantic weights must be finite unit weights."
            )
        expected_order = table.sort_values(
            ["target_graph_index", "target_node_index"], kind="stable"
        ).index.to_numpy()
        if not np.array_equal(expected_order, np.arange(len(table))):
            raise ValueError("Temporal edge table ordering is not deterministic.")

        graph_index = self.base_adapter.graph_index.sort_values(
            "graph_index", kind="stable"
        )
        eligible = graph_index.loc[graph_index["model_eligible"].astype(bool)]
        node_index = self.base_adapter.node_index.sort_values(
            "internal_node_index", kind="stable"
        )
        eligible_graphs = eligible["graph_index"].to_numpy(
            dtype=np.int64, copy=True
        )
        canonical_nodes = node_index["internal_node_index"].to_numpy(
            dtype=np.int64, copy=True
        )
        expected_count = max(len(eligible_graphs) - 1, 0) * len(canonical_nodes)
        if len(table) != expected_count:
            raise ValueError(
                "Temporal edge count does not cover every eligible lag-1 "
                "tract-month transition."
            )
        expected_source_graph = np.repeat(
            eligible_graphs[:-1], len(canonical_nodes)
        )
        expected_target_graph = np.repeat(
            eligible_graphs[1:], len(canonical_nodes)
        )
        expected_nodes = np.tile(
            canonical_nodes, max(len(eligible_graphs) - 1, 0)
        )
        if not (
            np.array_equal(
                table["source_graph_index"].to_numpy(), expected_source_graph
            )
            and np.array_equal(
                table["target_graph_index"].to_numpy(), expected_target_graph
            )
            and np.array_equal(
                table["source_node_index"].to_numpy(), expected_nodes
            )
            and np.array_equal(
                table["target_node_index"].to_numpy(), expected_nodes
            )
        ):
            raise ValueError(
                "Temporal endpoints do not exactly cover the canonical eligible "
                "graph/node cross-product."
            )

        graph_rows = graph_index.set_index("graph_index")
        node_rows = node_index.set_index("internal_node_index")
        source_graph_rows = graph_rows.loc[expected_source_graph]
        target_graph_rows = graph_rows.loc[expected_target_graph]
        expected_zones = node_rows.loc[expected_nodes, "zone_id"].astype(str).to_numpy()
        crosswalk_checks = (
            (
                table["source_period_month"].astype(str).to_numpy(),
                source_graph_rows["target_period_month"].astype(str).to_numpy(),
                "source month",
            ),
            (
                table["target_period_month"].astype(str).to_numpy(),
                target_graph_rows["target_period_month"].astype(str).to_numpy(),
                "target month",
            ),
            (
                table["source_temporal_split"].astype(str).to_numpy(),
                source_graph_rows["temporal_split"].astype(str).to_numpy(),
                "source split",
            ),
            (
                table["target_temporal_split"].astype(str).to_numpy(),
                target_graph_rows["temporal_split"].astype(str).to_numpy(),
                "target split",
            ),
            (
                table["source_zone_id"].astype(str).to_numpy(),
                expected_zones,
                "source tract",
            ),
            (
                table["target_zone_id"].astype(str).to_numpy(),
                expected_zones,
                "target tract",
            ),
        )
        for observed, expected, label in crosswalk_checks:
            if not np.array_equal(observed, expected):
                raise ValueError(
                    f"Temporal edge {label} labels differ from the frozen axis."
                )
        if self.lineage.get("temporal_edge_count") != len(table):
            raise ValueError("Lineage temporal edge count differs from the table.")
        return table

    def construction_graph_indices(
        self,
        first_graph_index: int,
        *,
        relation_variant: str,
    ) -> tuple[int, ...]:
        """Return a nonempty-edge construction pack for module creation."""

        if relation_variant not in TEMPORAL_RELATION_VARIANTS:
            return (int(first_graph_index),)
        first = int(first_graph_index)
        candidates = self.temporal_edges.loc[
            self.temporal_edges["source_graph_index"] >= first,
            ["source_graph_index", "target_graph_index"],
        ]
        if candidates.empty:
            raise ValueError("No eligible lag-1 pair is available for construction.")
        source, target = candidates.iloc[0].tolist()
        return int(source), int(target)

    def _temporal_payload(
        self,
        graph_indices: tuple[int, ...],
        *,
        compiled_registry: Any,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, Any]:
        packed_by_global = {
            int(graph_index): packed
            for packed, graph_index in enumerate(graph_indices)
        }
        selected = self.temporal_edges.loc[
            self.temporal_edges["source_graph_index"].isin(packed_by_global)
            & self.temporal_edges["target_graph_index"].isin(packed_by_global)
        ].copy()
        if selected.empty:
            return {
                "edge_index": torch.empty((2, 0), dtype=torch.long, device=device),
                "edge_relation_type": torch.empty((0,), dtype=torch.long, device=device),
                "edge_batch_index": torch.empty((0,), dtype=torch.long, device=device),
                "semantic_edge_weight": torch.empty((0,), dtype=dtype, device=device),
                "external_edge_ids": (),
                "edge_lag": torch.empty((0,), dtype=dtype, device=device),
            }

        source_graph = selected["source_graph_index"].map(packed_by_global).to_numpy(
            dtype=np.int64, copy=True
        )
        target_graph = selected["target_graph_index"].map(packed_by_global).to_numpy(
            dtype=np.int64, copy=True
        )
        if not bool((target_graph == source_graph + 1).all()):
            raise ValueError(
                "Packed temporal graphs must remain chronological and consecutive."
            )
        nodes_per_graph = int(self.lineage["node_count_per_graph"])
        source = (
            source_graph * nodes_per_graph
            + selected["source_node_index"].to_numpy(dtype=np.int64, copy=True)
        )
        target = (
            target_graph * nodes_per_graph
            + selected["target_node_index"].to_numpy(dtype=np.int64, copy=True)
        )
        relation_index = compiled_registry.index_for_name(REL_TEMPORAL_MEMORY)
        return {
            "edge_index": torch.as_tensor(
                np.stack((source, target)), dtype=torch.long, device=device
            ),
            "edge_relation_type": torch.full(
                (len(selected),), relation_index, dtype=torch.long, device=device
            ),
            # UrbanGraphBatch defines this as source-graph membership.
            "edge_batch_index": torch.as_tensor(
                source_graph, dtype=torch.long, device=device
            ),
            "semantic_edge_weight": torch.as_tensor(
                selected["semantic_edge_weight"].to_numpy(
                    dtype=np.float32, copy=True
                ),
                dtype=dtype,
                device=device,
            ),
            "external_edge_ids": tuple(
                selected["external_edge_id"].astype(str).tolist()
            ),
            "edge_lag": torch.as_tensor(
                selected["edge_lag"].to_numpy(dtype=np.float32, copy=True),
                dtype=dtype,
                device=device,
            ),
        }

    @staticmethod
    def _merge_edge_attributes(
        graph: Any,
        temporal: dict[str, Any],
    ) -> tuple[torch.Tensor, tuple[str, ...]]:
        base_names = tuple(graph.edge_attribute_names)
        names = (*base_names, "edge_lag")
        base_count = int(graph.num_edges)
        temporal_count = int(temporal["edge_index"].shape[1])
        if graph.edge_attributes is None:
            base = torch.zeros(
                (base_count, len(base_names)),
                device=graph.edge_index.device,
                dtype=(
                    graph.semantic_edge_weight.dtype
                    if graph.semantic_edge_weight is not None
                    else temporal["edge_lag"].dtype
                ),
            )
        else:
            base = graph.edge_attributes
        base_with_lag = torch.cat(
            (base, base.new_zeros((base_count, 1))), dim=1
        )
        temporal_attributes = base.new_zeros(
            (temporal_count, len(names))
        )
        temporal_attributes[:, -1] = temporal["edge_lag"]
        return torch.cat((base_with_lag, temporal_attributes), dim=0), names

    def build_complete_model_inputs(
        self,
        graph_indices: Sequence[int],
        *,
        relation_variant: str,
        hazard_embedding: torch.nn.Module,
        hazard_query_encoder: torch.nn.Module,
        require_model_eligible: bool = True,
        include_targets: bool = True,
    ) -> Any:
        if relation_variant not in ALL_TEMPORAL_EXTENSION_VARIANTS:
            raise ValueError(f"Unknown temporal extension variant {relation_variant!r}.")
        if relation_variant in PRESERVED_V0_RELATION_VARIANTS:
            return self.base_adapter.build_complete_model_inputs(
                graph_indices,
                relation_variant=relation_variant,
                hazard_embedding=hazard_embedding,
                hazard_query_encoder=hazard_query_encoder,
                require_model_eligible=require_model_eligible,
                include_targets=include_targets,
            )

        graph_indices = tuple(int(value) for value in graph_indices)
        if len(set(graph_indices)) != len(graph_indices):
            raise ValueError("Packed graph indices must be unique.")
        graph_rows = self.base_adapter.graph_index.set_index("graph_index").loc[
            list(graph_indices)
        ]
        ordinals = [
            _month_ordinal(value)
            for value in graph_rows["target_period_month"].tolist()
        ]
        if any(right - left != 1 for left, right in zip(ordinals, ordinals[1:])):
            raise ValueError(
                "Temporal graph batches must be chronological and calendar "
                "consecutive; use the causal-context loader for chunking."
            )

        base_variant = _variant_base_relation(relation_variant)
        inputs = self.base_adapter.build_complete_model_inputs(
            graph_indices,
            relation_variant=base_variant,
            hazard_embedding=hazard_embedding,
            hazard_query_encoder=hazard_query_encoder,
            require_model_eligible=require_model_eligible,
            include_targets=include_targets,
        )
        graph = inputs.source_graph
        compiled = self._compiled_registries[relation_variant]
        temporal = self._temporal_payload(
            graph_indices,
            compiled_registry=compiled,
            device=graph.edge_index.device,
            dtype=inputs.source_history.history.dtype,
        )
        attributes, attribute_names = self._merge_edge_attributes(
            graph, temporal
        )
        base_relation_index = (
            compiled.index_for_name(_variant_compiled_relations(relation_variant)[0])
            if graph.num_edges
            else None
        )
        base_relation_types = (
            torch.full_like(graph.edge_relation_type, base_relation_index)
            if base_relation_index is not None
            else graph.edge_relation_type
        )
        base_weights = (
            graph.semantic_edge_weight
            if graph.semantic_edge_weight is not None
            else torch.ones(
                graph.num_edges,
                dtype=inputs.source_history.history.dtype,
                device=graph.edge_index.device,
            )
        )
        metadata = replace(
            graph.metadata,
            graph_version=(
                f"{TEMPORAL_GRAPH_EXTENSION_PROFILE}:{relation_variant}"
            ),
            extra_metadata={
                **dict(graph.metadata.extra_metadata),
                "relation_variant": relation_variant,
                "base_relation_variant": base_variant,
                "temporal_edge_kind": TEMPORAL_SELF_LAG_1_EDGE_KIND,
                "compiled_temporal_relation": REL_TEMPORAL_MEMORY,
                "temporal_edge_lag_months": TEMPORAL_LAG_1_MONTHS,
                "temporal_edge_count": int(temporal["edge_index"].shape[1]),
                "temporal_graph_extension_root": str(self.extension_root),
                "temporal_graph_extension_lineage_sha256": _sha256_file(
                    self.extension_root / "metadata/lineage.json"
                ),
            },
        )
        updated_graph = replace(
            graph,
            edge_index=torch.cat((graph.edge_index, temporal["edge_index"]), dim=1),
            edge_relation_type=torch.cat(
                (base_relation_types, temporal["edge_relation_type"]), dim=0
            ),
            edge_batch_index=torch.cat(
                (
                    graph.edge_batch_index
                    if graph.edge_batch_index is not None
                    else graph.derived_edge_batch_index(),
                    temporal["edge_batch_index"],
                ),
                dim=0,
            ),
            edge_attributes=attributes,
            edge_attribute_names=attribute_names,
            semantic_edge_weight=torch.cat(
                (base_weights, temporal["semantic_edge_weight"]), dim=0
            ),
            external_edge_ids=(
                tuple(graph.external_edge_ids or ())
                + temporal["external_edge_ids"]
            ),
            metadata=metadata,
            allow_cross_graph_edges=True,
        )
        complete = replace(
            inputs,
            source_graph=updated_graph,
            compiled_relation_registry=compiled,
        )
        validate_complete_model_inputs(
            complete,
            expected_target_names=updated_graph.target_names,
            expected_target_horizons=updated_graph.target_horizons,
            require_current_contract_versions=False,
            require_graph_target_declarations=True,
        )
        return complete


__all__ = (
    "REQUIRED_EDGE_COLUMNS",
    "TemporalGraphExtensionAdapter",
)
