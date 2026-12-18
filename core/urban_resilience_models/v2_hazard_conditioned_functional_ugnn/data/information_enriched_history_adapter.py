#!/usr/bin/env python3
"""Read-only runtime adapter for the sealed G2.2 Stage 04 v1.1 release.

The adapter selects named current, history, and relation views from the sealed
model-input pack and constructs the existing UGNN runtime schemas:

- UrbanGraphBatch
- HistoricalSequenceInputs
- HazardQueryEncoding
- CompiledRelationRegistry
- CompleteModelInputs

It never rewrites Stage 04 arrays and never silently selects all-candidate
features. Relation IDs 200, 210, and 220 are compiled in a G2.2-scoped source
registry so the sealed Stage 04 identities remain exact without mutating the
repository's default relation registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import importlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn


ADAPTER_VERSION = "1.0.1"
PROFILE_NAME = "v2_pluvial_drainage_graph_v22_information_enriched"
RELEASE_VERSION = "stage04_v1_1"
EXPECTED_NODE_COUNT = 484
EXPECTED_GRAPH_COUNT = 53
EXPECTED_HISTORY_LENGTH = 12
HAZARD_NAME = "pluvial_flood"
STABLE_HAZARD_ID = 120
TARGET_NAME = "water_drainage_count"
TARGET_HORIZON = "next_1_month"
G22_RELATION_REGISTRY_NAME = "g22_stage04_v11_relation_registry"
G22_RELATION_REGISTRY_VERSION = "1.0.0"

EXPECTED_FIRST_EXPERIMENT = {
    "current_view": "g22_current_full",
    "current_feature_count": 445,
    "current_model_channel_count": 890,
    "history_view": "full_311_era5_overflow",
    "history_feature_count": 137,
    "history_length": 12,
    "relation_view": "full_multi_relation",
    "relations": (
        "spatial_adjacency",
        "d8_surface_flow",
        "shared_cuvette",
    ),
}

EXPECTED_RELATIONS: Mapping[str, Mapping[str, Any]] = {
    "spatial_adjacency": {
        "stable_relation_id": 200,
        "edge_count": 2300,
        "attribute_count": 3,
        "symmetric": True,
        "direction": "undirected",
        "semantic_role": "spatial",
    },
    "d8_surface_flow": {
        "stable_relation_id": 210,
        "edge_count": 2138,
        "attribute_count": 12,
        "symmetric": False,
        "direction": "directed",
        "semantic_role": "dependency",
    },
    "shared_cuvette": {
        "stable_relation_id": 220,
        "edge_count": 2540,
        "attribute_count": 9,
        "symmetric": True,
        "direction": "undirected",
        "semantic_role": "similarity",
    },
}


class InformationEnrichedAdapterError(RuntimeError):
    """Expected, actionable Stage 05 adapter failure."""


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def fingerprint(value: Any) -> str:
    return sha256(canonical_json_bytes(value)).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise InformationEnrichedAdapterError(f"Required JSON is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise InformationEnrichedAdapterError(f"Expected a JSON object: {path}")
    return value


def parse_datetime(value: Any, *, field: str) -> datetime:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise InformationEnrichedAdapterError(f"{field} contains a missing timestamp.")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.to_pydatetime()


def unix_days_for_month(value: Any) -> int:
    if value is None or pd.isna(value):
        return 0
    timestamp = pd.Period(str(value), freq="M").start_time.tz_localize("UTC")
    return int(timestamp.timestamp() // 86_400)


def normalize_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype not in (torch.float32, torch.float64):
        raise InformationEnrichedAdapterError(
            "Stage 05 supports torch.float32 and torch.float64 only."
        )
    return dtype


def _relation_pair_set(edge_index: np.ndarray) -> set[tuple[int, int]]:
    return set(zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True))


def relation_is_symmetric(edge_index: np.ndarray) -> bool:
    pairs = _relation_pair_set(edge_index)
    return all((target, source) in pairs for source, target in pairs)


def pack_relation_blocks(
    *,
    relation_blocks: Sequence[Mapping[str, Any]],
    graph_count: int,
    node_count: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Pack heterogeneous relation attributes into one values-plus-mask axis."""
    if graph_count <= 0:
        raise InformationEnrichedAdapterError("graph_count must be positive.")

    value_names: list[str] = []
    slices: dict[str, dict[str, int]] = {}
    cursor = 0
    for block in relation_blocks:
        name = str(block["name"])
        attributes = tuple(str(value) for value in block["attribute_names"])
        slices[name] = {
            "value_start": cursor,
            "value_stop": cursor + len(attributes),
        }
        value_names.extend(f"{name}__{attribute}__value" for attribute in attributes)
        cursor += len(attributes)
    raw_width = cursor
    indicator_names = [name.replace("__value", "__observed") for name in value_names]
    model_names = tuple(value_names + indicator_names)

    packed_sources: list[np.ndarray] = []
    packed_targets: list[np.ndarray] = []
    packed_types: list[np.ndarray] = []
    packed_batches: list[np.ndarray] = []
    packed_attributes: list[np.ndarray] = []
    packed_weights: list[np.ndarray] = []
    external_edge_ids: list[str] = []
    relation_counts: dict[str, int] = {}

    for graph_position in range(graph_count):
        node_offset = graph_position * node_count
        for relation_index, block in enumerate(relation_blocks):
            name = str(block["name"])
            edge_index = np.asarray(block["edge_index"], dtype=np.int64)
            attributes = np.asarray(block["edge_attributes"], dtype=np.float32)
            observed = np.asarray(block["edge_attribute_mask"], dtype=bool)
            weights = np.asarray(block["semantic_edge_weight"], dtype=np.float32)
            edge_count = edge_index.shape[1]

            if edge_index.shape != (2, edge_count):
                raise InformationEnrichedAdapterError(f"Malformed edge_index for {name}.")
            if attributes.shape != observed.shape:
                raise InformationEnrichedAdapterError(
                    f"Attribute and mask shapes differ for {name}."
                )
            if attributes.shape[0] != edge_count or weights.shape != (edge_count,):
                raise InformationEnrichedAdapterError(
                    f"Relation row alignment is invalid for {name}."
                )
            if not np.isfinite(attributes).all() or not np.isfinite(weights).all():
                raise InformationEnrichedAdapterError(
                    f"Relation {name} contains non-finite model-facing values."
                )

            values = np.zeros((edge_count, raw_width), dtype=np.float32)
            masks = np.zeros((edge_count, raw_width), dtype=np.float32)
            start = slices[name]["value_start"]
            stop = slices[name]["value_stop"]
            values[:, start:stop] = attributes
            masks[:, start:stop] = observed.astype(np.float32)

            packed_sources.append(edge_index[0] + node_offset)
            packed_targets.append(edge_index[1] + node_offset)
            packed_types.append(np.full(edge_count, relation_index, dtype=np.int64))
            packed_batches.append(np.full(edge_count, graph_position, dtype=np.int64))
            packed_attributes.append(np.concatenate((values, masks), axis=1))
            packed_weights.append(weights)
            external_edge_ids.extend(
                f"graph{graph_position}:{name}:{edge_position}"
                for edge_position in range(edge_count)
            )
            relation_counts[name] = relation_counts.get(name, 0) + edge_count

    source = np.concatenate(packed_sources) if packed_sources else np.empty(0, np.int64)
    target = np.concatenate(packed_targets) if packed_targets else np.empty(0, np.int64)
    edge_index = np.stack((source, target), axis=0)
    edge_relation_type = np.concatenate(packed_types)
    edge_batch_index = np.concatenate(packed_batches)
    edge_attributes = np.concatenate(packed_attributes, axis=0)
    semantic_weights = np.concatenate(packed_weights)

    total_nodes = graph_count * node_count
    if edge_index.size:
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= total_nodes:
            raise InformationEnrichedAdapterError("Packed edge endpoint is out of range.")
        source_graph = edge_index[0] // node_count
        target_graph = edge_index[1] // node_count
        if not np.array_equal(source_graph, target_graph):
            raise InformationEnrichedAdapterError("Cross-graph relation edge detected.")
        if not np.array_equal(source_graph, edge_batch_index):
            raise InformationEnrichedAdapterError("edge_batch_index is misaligned.")

    return {
        "edge_index": torch.as_tensor(edge_index, dtype=torch.long, device=device),
        "edge_relation_type": torch.as_tensor(
            edge_relation_type, dtype=torch.long, device=device
        ),
        "edge_batch_index": torch.as_tensor(
            edge_batch_index, dtype=torch.long, device=device
        ),
        "edge_attributes": torch.as_tensor(
            edge_attributes, dtype=dtype, device=device
        ),
        "semantic_edge_weight": torch.as_tensor(
            semantic_weights, dtype=dtype, device=device
        ),
        "edge_attribute_names": model_names,
        "external_edge_ids": tuple(external_edge_ids),
        "relation_attribute_slices": slices,
        "relation_packed_edge_counts": relation_counts,
        "raw_attribute_width": raw_width,
        "model_attribute_width": raw_width * 2,
    }


def _extend_relation_name_validation(names: Sequence[str]) -> None:
    """Register G2.2 names for RelationSpec validation without editing schemas.

    The default canonical relation registry is not modified. The extension is
    process-local and is used only to construct the G2.2-scoped compiled
    registry whose source registry name is preserved in every artifact.
    """
    constants = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.constants"
    )
    relation_types = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "relations.relation_types"
    )
    merged = tuple(dict.fromkeys((*constants.CANONICAL_RELATION_NAMES, *names)))
    constants.CANONICAL_RELATION_NAMES = merged
    relation_types.CANONICAL_RELATION_NAMES = merged


def compile_g22_relation_registry(
    relation_contracts: Sequence[Mapping[str, Any]],
) -> Any:
    """Compile exact Stage 04 relation names and IDs into existing schemas."""
    names = tuple(str(contract["relation_name"]) for contract in relation_contracts)

    # Import the canonical registry before extending the process-local name
    # vocabulary.  This preserves the repository's default registry coverage
    # checks and keeps the G2.2 identities scoped to this compiled registry.
    registry_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "relations.relation_registry"
    )
    _extend_relation_name_validation(names)
    relation_types = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "relations.relation_types"
    )
    constants = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.constants"
    )

    RelationSpec = relation_types.RelationSpec
    RelationDirection = relation_types.RelationDirection
    RelationEvidenceType = relation_types.RelationEvidenceType
    RelationConstructionMode = relation_types.RelationConstructionMode
    RelationLeakageRisk = relation_types.RelationLeakageRisk
    RelationTemporalMode = relation_types.RelationTemporalMode
    RelationExplanationPolicy = relation_types.RelationExplanationPolicy
    RelationRegistryEntry = registry_module.RelationRegistryEntry
    RelationEndpointContract = registry_module.RelationEndpointContract
    RelationCapability = registry_module.RelationCapability
    CompiledRelationRegistry = registry_module.CompiledRelationRegistry
    HierarchyCompilationPolicy = registry_module.HierarchyCompilationPolicy

    semantic_payloads: list[dict[str, Any]] = []
    entries: list[Any] = []
    for contract in relation_contracts:
        name = str(contract["relation_name"])
        expected = EXPECTED_RELATIONS[name]
        direction = (
            RelationDirection.DIRECTED
            if expected["direction"] == "directed"
            else RelationDirection.UNDIRECTED
        )
        spec = RelationSpec(
            relation_id=int(contract["stable_relation_id"]),
            name=name,
            display_name=name.replace("_", " ").title(),
            description=(
                "G2.2 Stage 04 v1.1 relation compiled from a sealed, audited "
                "tract-level relation artifact."
            ),
            semantic_role=str(expected["semantic_role"]),
            source_node_types=("census_tract",),
            target_node_types=("census_tract",),
            direction=direction,
            evidence_type=RelationEvidenceType.DERIVED,
            construction_mode=RelationConstructionMode.GEOMETRIC,
            leakage_risk=RelationLeakageRisk.NONE,
            temporal_mode=RelationTemporalMode.STATIC,
            implementation_state=constants.IMPLEMENTATION_STATE_TARGET,
            is_control=False,
            allow_any_node_type=False,
            allows_self_loops=False,
            message_passing_allowed=False,
            training_allowed=False,
            explanation_policy=RelationExplanationPolicy.EXCLUDED,
            tags=("g22", "stage04_v1_1", "adapter_validated"),
        )
        entry = RelationRegistryEntry(
            specification=spec,
            endpoint_contract=RelationEndpointContract(
                allowed_pairs=(("census_tract", "census_tract"),)
            ),
            capability=RelationCapability(
                implementation_state=constants.IMPLEMENTATION_STATE_TARGET,
                message_passing_allowed=False,
                training_allowed=False,
                explanation_policy=RelationExplanationPolicy.EXCLUDED,
            ),
        )
        entries.append(entry)
        semantic_payloads.append(entry.semantic_dict())

    semantic_fingerprint = fingerprint(
        {
            "registry_name": G22_RELATION_REGISTRY_NAME,
            "registry_version": G22_RELATION_REGISTRY_VERSION,
            "entries": semantic_payloads,
        }
    )
    operational_fingerprint = fingerprint(
        {
            "registry_name": G22_RELATION_REGISTRY_NAME,
            "registry_version": G22_RELATION_REGISTRY_VERSION,
            "entries": [entry.operational_dict() for entry in entries],
        }
    )
    compiled = CompiledRelationRegistry(
        entries=tuple(entries),
        source_registry_name=G22_RELATION_REGISTRY_NAME,
        source_registry_version=G22_RELATION_REGISTRY_VERSION,
        source_semantic_fingerprint=semantic_fingerprint,
        source_operational_fingerprint=operational_fingerprint,
        hierarchy_policy=HierarchyCompilationPolicy.REJECT_OVERLAP,
    )
    if compiled.relation_names != names:
        raise InformationEnrichedAdapterError("Compiled relation order changed.")
    return compiled


@dataclass(frozen=True)
class InformationEnrichedAdapterBatch:
    graph_indices: tuple[int, ...]
    current_view: str
    history_view: str
    relation_view: str
    source_graph: Any
    source_history: Any
    compiled_relation_registry: Any
    graph_rows: pd.DataFrame
    relation_audit: Mapping[str, Any]


class InformationEnrichedHistoryAdapter:
    """Construct live UGNN contracts from Stage 04 v1.1 named views."""

    def __init__(
        self,
        stage04_root: str | Path,
        *,
        current_view: str,
        history_view: str,
        relation_view: str,
        stage04b_root: str | Path | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        verify_hashes: bool = True,
    ) -> None:
        self.root = Path(stage04_root).expanduser().resolve()
        if not self.root.is_dir():
            raise InformationEnrichedAdapterError(
                f"Stage 04 root is missing: {self.root}"
            )
        self.device = torch.device(device)
        self.dtype = normalize_dtype(dtype)
        self.current_view = str(current_view)
        self.history_view = str(history_view)
        self.relation_view = str(relation_view)

        self.audit = read_json(self.root / "metadata/model_input_audit.json")
        self.manifest = read_json(self.root / "metadata/dataset_manifest.json")
        self.feature_contract = read_json(self.root / "metadata/feature_contract.json")
        self.runtime_contract = read_json(
            self.root / "metadata/runtime_adapter_contract.json"
        )
        self.views = read_json(self.root / "metadata/compiled_experiment_views.json")
        self.relation_pack = read_json(
            self.root / "relations/relation_pack_manifest.json"
        )
        self._validate_release_identity()

        if stage04b_root is None:
            stage04b_root = (
                self.root.parents[1]
                / "v22_information_enrichment"
                / "tensor_equivalence_validation_v1_1_ulp_patch"
            )
        self.stage04b_root = Path(stage04b_root).expanduser().resolve()
        self.stage04b_audit = read_json(
            self.stage04b_root / "g21_tensor_equivalence_in_v22_audit.json"
        )
        self._validate_stage04b()

        self.current_contract = self._select_view("current_views", self.current_view)
        self.history_contract = self._select_view("history_views", self.history_view)
        self.relation_contract = self._select_view("relation_views", self.relation_view)
        self._validate_selected_views()

        if verify_hashes:
            self.verify_stage04_hashes()

        self.graph_index = pd.read_parquet(
            self.root / "indices/graph_sample_index.parquet"
        ).sort_values("graph_index", kind="stable").reset_index(drop=True)
        self.node_index = pd.read_parquet(
            self.root / "indices/node_index.parquet"
        ).sort_values("internal_node_index", kind="stable").reset_index(drop=True)
        time_path = self.root / str(self.history_contract["time_index_path"])
        self.history_time_index = pd.read_parquet(time_path).sort_values(
            ["graph_index", "history_position"], kind="stable"
        ).reset_index(drop=True)

        self.current_values = np.load(
            self.root / "features/current_node_values.npy", mmap_mode="r"
        )
        self.history_values = np.load(
            self.root / "history/history_values.npy", mmap_mode="r"
        )
        self.history_feature_mask = np.load(
            self.root / "history/history_feature_observed_mask.npy", mmap_mode="r"
        )
        self.targets = np.load(self.root / "targets/targets.npy", mmap_mode="r")
        self.target_mask = np.load(
            self.root / "targets/target_mask.npy", mmap_mode="r"
        )
        self.current_model_indices = np.load(
            self.root / str(self.current_contract["model_indices_path"]),
            mmap_mode="r",
        )
        self.history_indices = np.load(
            self.root / str(self.history_contract["indices_path"]), mmap_mode="r"
        )
        self.history_timestep_mask = np.load(
            self.root / str(self.history_contract["timestep_mask_path"]),
            mmap_mode="r",
        )
        self.history_model_eligible = np.load(
            self.root / str(self.history_contract["model_eligible_path"]),
            mmap_mode="r",
        )
        self.history_training_eligible = np.load(
            self.root / str(self.history_contract["default_training_eligible_path"]),
            mmap_mode="r",
        )
        self._validate_loaded_axes()

        self._relation_blocks: dict[str, dict[str, Any]] = {}
        self._compiled_registry: Any | None = None
        self.source_fingerprint = fingerprint(
            {
                "audit_sha256": sha256_file(
                    self.root / "metadata/model_input_audit.json"
                ),
                "manifest_sha256": sha256_file(
                    self.root / "metadata/dataset_manifest.json"
                ),
                "stage04b_sha256": sha256_file(
                    self.stage04b_root / "g21_tensor_equivalence_in_v22_audit.json"
                ),
                "current_view": self.current_view,
                "history_view": self.history_view,
                "relation_view": self.relation_view,
            }
        )

    def _validate_release_identity(self) -> None:
        if self.audit.get("status") != "PASS":
            raise InformationEnrichedAdapterError("Stage 04 audit status is not PASS.")

        profile = self.audit.get("profile", {})
        parameters = self.audit.get("parameters", {})
        if not isinstance(profile, Mapping) or not isinstance(parameters, Mapping):
            raise InformationEnrichedAdapterError(
                "Stage 04 audit profile or parameters contract is malformed."
            )

        observed_release_version = parameters.get("release_version")
        if observed_release_version != RELEASE_VERSION:
            raise InformationEnrichedAdapterError(
                "Stage 05 requires the corrected Stage 04 v1.1 release; "
                f"observed release_version={observed_release_version!r}."
            )
        if profile.get("name") != PROFILE_NAME:
            raise InformationEnrichedAdapterError(
                "Stage 04 audit profile identity is unexpected."
            )
        if self.manifest.get("profile_name") != PROFILE_NAME:
            raise InformationEnrichedAdapterError("Unexpected Stage 04 profile.")
        if self.views.get("profile_name") != PROFILE_NAME:
            raise InformationEnrichedAdapterError(
                "Compiled experiment-view profile identity is unexpected."
            )
        if self.views.get("release_version") != RELEASE_VERSION:
            raise InformationEnrichedAdapterError(
                "Compiled experiment views do not identify Stage 04 v1.1."
            )
        if self.runtime_contract.get("profile_name") != PROFILE_NAME:
            raise InformationEnrichedAdapterError(
                "Runtime-adapter contract profile identity is unexpected."
            )

        dimensions = self.manifest.get("dimensions", {})
        if int(dimensions.get("node_count_per_graph", -1)) != EXPECTED_NODE_COUNT:
            raise InformationEnrichedAdapterError("Stage 04 node count is not 484.")
        if int(dimensions.get("graph_count_all", -1)) != EXPECTED_GRAPH_COUNT:
            raise InformationEnrichedAdapterError("Stage 04 graph count is not 53.")

        target = self.feature_contract.get("target", {})
        target_names = tuple(str(value) for value in target.get("target_names", ()))
        target_horizons = tuple(
            str(value) for value in target.get("target_horizons", ())
        )
        if target_names != (TARGET_NAME,):
            raise InformationEnrichedAdapterError("Unexpected target identity.")
        if target_horizons != (TARGET_HORIZON,):
            raise InformationEnrichedAdapterError("Unexpected target horizon.")

    def _validate_stage04b(self) -> None:
        if self.stage04b_audit.get("status") != "PASS":
            raise InformationEnrichedAdapterError("Final Stage 04b status is not PASS.")
        contract = self.stage04b_audit.get("equivalence_contract", {})
        if not isinstance(contract, Mapping):
            raise InformationEnrichedAdapterError(
                "Stage 04b equivalence contract is malformed."
            )
        if contract.get("ready_for_runtime_adapter_implementation") is not True:
            raise InformationEnrichedAdapterError(
                "Stage 04b does not authorize runtime-adapter implementation."
            )

    def _select_view(self, category: str, name: str) -> dict[str, Any]:
        values = self.views.get(category)
        if not isinstance(values, dict) or name not in values:
            known = sorted(values) if isinstance(values, dict) else []
            raise InformationEnrichedAdapterError(
                f"Unknown {category} selection {name!r}; known={known}."
            )
        value = values[name]
        if not isinstance(value, dict):
            raise InformationEnrichedAdapterError(f"Malformed view {name!r}.")
        return value

    def _validate_selected_views(self) -> None:
        if self.current_view == EXPECTED_FIRST_EXPERIMENT["current_view"]:
            if int(self.current_contract["feature_count"]) != 445:
                raise InformationEnrichedAdapterError("g22_current_full is not 445-wide.")
            if int(self.current_contract["model_channel_count"]) != 890:
                raise InformationEnrichedAdapterError("g22_current_full is not 890-wide.")
        if self.history_view == EXPECTED_FIRST_EXPERIMENT["history_view"]:
            if int(self.history_contract["feature_count"]) != 137:
                raise InformationEnrichedAdapterError(
                    "full_311_era5_overflow is not 137-wide."
                )
        relations = tuple(self.relation_contract.get("relations", ()))
        if self.relation_view == EXPECTED_FIRST_EXPERIMENT["relation_view"]:
            if relations != EXPECTED_FIRST_EXPERIMENT["relations"]:
                raise InformationEnrichedAdapterError(
                    "full_multi_relation does not preserve the registered order."
                )

    def verify_stage04_hashes(self) -> None:
        outputs = self.audit.get("outputs")
        if not isinstance(outputs, dict) or not outputs:
            raise InformationEnrichedAdapterError("Stage 04 audit has no outputs.")
        for key, record in outputs.items():
            if not isinstance(record, dict):
                raise InformationEnrichedAdapterError(f"Malformed hash record {key}.")
            relative = str(record.get("relative_path", key))
            path = self.root / relative
            if not path.is_file():
                raise InformationEnrichedAdapterError(f"Missing Stage 04 artifact {relative}.")
            if path.stat().st_size != int(record["size_bytes"]):
                raise InformationEnrichedAdapterError(f"Size mismatch for {relative}.")
            if sha256_file(path) != str(record["sha256"]):
                raise InformationEnrichedAdapterError(f"SHA-256 mismatch for {relative}.")

    def _validate_loaded_axes(self) -> None:
        if self.graph_index["graph_index"].astype(int).tolist() != list(
            range(EXPECTED_GRAPH_COUNT)
        ):
            raise InformationEnrichedAdapterError("Graph-month order is not 0..52.")
        if self.node_index["internal_node_index"].astype(int).tolist() != list(
            range(EXPECTED_NODE_COUNT)
        ):
            raise InformationEnrichedAdapterError("Node order is not 0..483.")
        if self.node_index["zone_id"].astype(str).duplicated().any():
            raise InformationEnrichedAdapterError("Node zone IDs are not unique.")
        if tuple(self.current_values.shape[:2]) != (
            EXPECTED_GRAPH_COUNT,
            EXPECTED_NODE_COUNT,
        ):
            raise InformationEnrichedAdapterError("Current tensor graph/node axes differ.")
        if tuple(self.history_values.shape[:3]) != (
            EXPECTED_GRAPH_COUNT,
            EXPECTED_NODE_COUNT,
            EXPECTED_HISTORY_LENGTH,
        ):
            raise InformationEnrichedAdapterError("History tensor axes differ.")
        if self.current_model_indices.ndim != 1:
            raise InformationEnrichedAdapterError("Current view indices must be rank 1.")
        if self.history_indices.ndim != 1:
            raise InformationEnrichedAdapterError("History view indices must be rank 1.")
        if len(self.current_model_indices) != int(
            self.current_contract["model_channel_count"]
        ):
            raise InformationEnrichedAdapterError("Current view index width differs.")
        if len(self.history_indices) != int(self.history_contract["feature_count"]):
            raise InformationEnrichedAdapterError("History view index width differs.")
        if tuple(self.history_timestep_mask.shape) != (
            EXPECTED_GRAPH_COUNT,
            EXPECTED_NODE_COUNT,
            EXPECTED_HISTORY_LENGTH,
        ):
            raise InformationEnrichedAdapterError("History view mask shape differs.")

    @property
    def current_feature_names(self) -> tuple[str, ...]:
        raw = tuple(str(value) for value in self.current_contract["features"])
        return raw + tuple(f"{value}__observed_indicator" for value in raw)

    @property
    def history_feature_names(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.history_contract["features"])

    @property
    def relation_names(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.relation_contract["relations"])

    @property
    def model_eligible_graph_indices(self) -> tuple[int, ...]:
        return tuple(np.flatnonzero(np.asarray(self.history_model_eligible, dtype=bool)).tolist())

    @property
    def default_training_eligible_graph_indices(self) -> tuple[int, ...]:
        return tuple(
            np.flatnonzero(np.asarray(self.history_training_eligible, dtype=bool)).tolist()
        )

    @property
    def default_training_graph_indices(self) -> tuple[int, ...]:
        return self.default_training_eligible_graph_indices

    def _normalize_graph_indices(
        self,
        graph_indices: Sequence[int],
        *,
        require_model_eligible: bool,
    ) -> tuple[int, ...]:
        normalized = tuple(int(value) for value in graph_indices)
        if not normalized:
            raise InformationEnrichedAdapterError("graph_indices cannot be empty.")
        if len(normalized) != len(set(normalized)):
            raise InformationEnrichedAdapterError("graph_indices contains duplicates.")
        if min(normalized) < 0 or max(normalized) >= EXPECTED_GRAPH_COUNT:
            raise InformationEnrichedAdapterError("graph_indices is out of range.")
        if require_model_eligible:
            rejected = sorted(set(normalized) - set(self.model_eligible_graph_indices))
            if rejected:
                raise InformationEnrichedAdapterError(
                    f"Graphs {rejected} are not eligible for history view {self.history_view}."
                )
        return normalized

    def _graph_rows(self, graph_indices: Sequence[int]) -> pd.DataFrame:
        rows = self.graph_index.set_index("graph_index", drop=False).loc[
            list(graph_indices)
        ].reset_index(drop=True)
        if tuple(rows["graph_index"].astype(int)) != tuple(graph_indices):
            raise InformationEnrichedAdapterError("Requested graph order changed.")
        return rows

    def _external_node_ids(self, graph_rows: pd.DataFrame) -> tuple[str, ...]:
        zone_ids = tuple(self.node_index["zone_id"].astype(str))
        values = tuple(
            f"{target_month}::{zone_id}"
            for target_month in graph_rows["target_period_month"].astype(str)
            for zone_id in zone_ids
        )
        if len(values) != len(set(values)):
            raise InformationEnrichedAdapterError("External node IDs are not unique.")
        return values

    def _load_relation_block(self, name: str) -> dict[str, Any]:
        if name in self._relation_blocks:
            return self._relation_blocks[name]
        if name not in EXPECTED_RELATIONS:
            raise InformationEnrichedAdapterError(f"Unknown relation {name!r}.")
        contract = read_json(self.root / f"relations/{name}/relation_contract.json")
        expected = EXPECTED_RELATIONS[name]
        for key in ("stable_relation_id", "edge_count", "symmetric"):
            if contract.get(key) != expected[key]:
                raise InformationEnrichedAdapterError(
                    f"Relation {name} contract field {key} differs."
                )
        edge_index = np.load(self.root / str(contract["edge_index_path"]), mmap_mode="r")
        attributes = np.load(
            self.root / str(contract["edge_attributes_path"]), mmap_mode="r"
        )
        observed = np.load(
            self.root / str(contract["edge_attribute_observed_mask_path"]),
            mmap_mode="r",
        )
        weights = np.load(
            self.root / str(contract["semantic_edge_weight_path"]), mmap_mode="r"
        )
        edge_count = int(expected["edge_count"])
        attribute_count = int(expected["attribute_count"])
        if tuple(edge_index.shape) != (2, edge_count):
            raise InformationEnrichedAdapterError(f"{name} edge shape differs.")
        if tuple(attributes.shape) != (edge_count, attribute_count):
            raise InformationEnrichedAdapterError(f"{name} attribute shape differs.")
        if tuple(observed.shape) != tuple(attributes.shape):
            raise InformationEnrichedAdapterError(f"{name} mask shape differs.")
        if tuple(weights.shape) != (edge_count,):
            raise InformationEnrichedAdapterError(f"{name} weight shape differs.")
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= EXPECTED_NODE_COUNT:
            raise InformationEnrichedAdapterError(f"{name} endpoint is out of range.")
        if np.any(edge_index[0] == edge_index[1]):
            raise InformationEnrichedAdapterError(f"{name} contains self-loops.")
        symmetric = relation_is_symmetric(np.asarray(edge_index))
        if symmetric != bool(expected["symmetric"]):
            raise InformationEnrichedAdapterError(f"{name} symmetry differs.")
        if name == "d8_surface_flow" and symmetric:
            raise InformationEnrichedAdapterError("D8 was symmetrized.")
        names = tuple(str(value) for value in contract["edge_attribute_names"])
        if len(names) != attribute_count:
            raise InformationEnrichedAdapterError(f"{name} attribute names differ.")
        block = {
            "name": name,
            "contract": contract,
            "edge_index": edge_index,
            "edge_attributes": attributes,
            "edge_attribute_mask": observed,
            "semantic_edge_weight": weights,
            "attribute_names": names,
        }
        self._relation_blocks[name] = block
        return block

    def compile_relation_registry(self) -> Any:
        if self._compiled_registry is None:
            contracts = [self._load_relation_block(name)["contract"] for name in self.relation_names]
            self._compiled_registry = compile_g22_relation_registry(contracts)
        return self._compiled_registry

    def _temporal_coordinates(
        self,
        graph_indices: tuple[int, ...],
        timestep_mask: torch.Tensor,
    ) -> Any:
        module = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "memory.schemas.temporal_coordinates"
        )
        coordinate_class = module.AbsoluteTemporalCoordinates
        rows = self.history_time_index.set_index(["graph_index", "history_position"])
        values = np.zeros((len(graph_indices), EXPECTED_HISTORY_LENGTH), dtype=np.int64)
        for packed_graph, graph_index in enumerate(graph_indices):
            for position in range(EXPECTED_HISTORY_LENGTH):
                row = rows.loc[(graph_index, position)]
                available = bool(row.get("timestep_available", True))
                if not available:
                    continue
                month = (
                    row.get("period_month")
                    if "period_month" in row.index
                    else row.get("context_period_month")
                )
                values[packed_graph, position] = unix_days_for_month(month)
        values = np.repeat(values, EXPECTED_NODE_COUNT, axis=0)
        tensor = torch.as_tensor(values, dtype=torch.long, device=self.device)
        tensor = torch.where(timestep_mask, tensor, torch.zeros_like(tensor))
        return coordinate_class(
            values=tensor,
            unit="unix_days",
            layout="event_sequence",
            chronological_order="oldest_to_newest",
            duplicate_policy="error",
        )

    def build_adapter_batch(
        self,
        graph_indices: Sequence[int],
        *,
        require_model_eligible: bool = True,
        include_targets: bool = True,
    ) -> InformationEnrichedAdapterBatch:
        graph_indices = self._normalize_graph_indices(
            graph_indices, require_model_eligible=require_model_eligible
        )
        graph_rows = self._graph_rows(graph_indices)
        graph_count = len(graph_indices)
        total_nodes = graph_count * EXPECTED_NODE_COUNT
        external_node_ids = self._external_node_ids(graph_rows)
        node_batch_index = torch.repeat_interleave(
            torch.arange(graph_count, dtype=torch.long, device=self.device),
            EXPECTED_NODE_COUNT,
        )
        graph_ptr = torch.arange(
            0,
            total_nodes + 1,
            EXPECTED_NODE_COUNT,
            dtype=torch.long,
            device=self.device,
        )

        current = torch.as_tensor(
            np.asarray(self.current_values[list(graph_indices)])[..., self.current_model_indices]
            .reshape(total_nodes, len(self.current_model_indices))
            .copy(),
            dtype=self.dtype,
            device=self.device,
        )
        history = torch.as_tensor(
            np.asarray(self.history_values[list(graph_indices)])[..., self.history_indices]
            .reshape(
                total_nodes,
                EXPECTED_HISTORY_LENGTH,
                len(self.history_indices),
            )
            .copy(),
            dtype=self.dtype,
            device=self.device,
        )
        timestep_mask = torch.as_tensor(
            np.asarray(self.history_timestep_mask[list(graph_indices)])
            .reshape(total_nodes, EXPECTED_HISTORY_LENGTH)
            .copy(),
            dtype=torch.bool,
            device=self.device,
        )
        feature_mask = torch.as_tensor(
            np.asarray(self.history_feature_mask[list(graph_indices)])[..., self.history_indices]
            .reshape(
                total_nodes,
                EXPECTED_HISTORY_LENGTH,
                len(self.history_indices),
            )
            .copy(),
            dtype=torch.bool,
            device=self.device,
        )
        if include_targets:
            targets = torch.as_tensor(
                np.asarray(self.targets[list(graph_indices)])
                .reshape(total_nodes, 1)
                .copy(),
                dtype=self.dtype,
                device=self.device,
            )
            target_mask = torch.as_tensor(
                np.asarray(self.target_mask[list(graph_indices)])
                .reshape(total_nodes, 1)
                .copy(),
                dtype=torch.bool,
                device=self.device,
            )
        else:
            targets = None
            target_mask = None

        schemas = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.schemas"
        )
        history_schema = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "memory.schemas.history_inputs"
        )
        provenance = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "memory.schemas.provenance"
        )

        temporal_coordinates = self._temporal_coordinates(graph_indices, timestep_mask)
        graph_ids = tuple(graph_rows["target_period_month"].astype(str))
        node_axis = provenance.TemporalNodeAxis(
            node_ids=external_node_ids,
            node_batch_index=node_batch_index,
            graph_count=graph_count,
            graph_ids=graph_ids,
            source_fingerprint=self.source_fingerprint,
            axis_name="g22_stage04_v11_packed_node_axis",
        )
        feature_axis = provenance.TemporalFeatureAxis(
            feature_names=self.history_feature_names,
            source_fingerprint=self.source_fingerprint,
            axis_name=f"g22_history_view__{self.history_view}",
        )
        history_provenance = provenance.MemorySourceProvenance(
            source_name=PROFILE_NAME,
            source_kind="sealed_stage04_v11_named_history_view",
            source_fingerprint=self.source_fingerprint,
            dataset_version=RELEASE_VERSION,
            dataset_snapshot_fingerprint=sha256_file(
                self.root / "metadata/dataset_manifest.json"
            ),
            extraction_fingerprint=fingerprint(
                {
                    "history_view": self.history_view,
                    "indices_path": self.history_contract["indices_path"],
                    "mask_path": self.history_contract["timestep_mask_path"],
                }
            ),
            preprocessing_fingerprint=self.feature_contract["history"].get(
                "effective_training_fit_fingerprint"
            ),
            upstream_fingerprints={
                "stage04_audit": sha256_file(
                    self.root / "metadata/model_input_audit.json"
                ),
                "stage04b_audit": sha256_file(
                    self.stage04b_root / "g21_tensor_equivalence_in_v22_audit.json"
                ),
                "history_values": self.audit["outputs"][
                    "history/history_values.npy"
                ]["sha256"],
            },
        )
        source_history = history_schema.HistoricalSequenceInputs(
            history=history,
            timestep_mask=timestep_mask,
            node_axis=node_axis,
            feature_axis=feature_axis,
            temporal_coordinates=temporal_coordinates,
            source_provenance=history_provenance,
            feature_observed_mask=feature_mask,
            padding_direction="left",
            missing_value_policy="finite_placeholder_with_mask",
            zero_length_policy="error",
            history_name=f"g22_history__{self.history_view}",
        )

        relation_blocks = [self._load_relation_block(name) for name in self.relation_names]
        edge_payload = pack_relation_blocks(
            relation_blocks=relation_blocks,
            graph_count=graph_count,
            node_count=EXPECTED_NODE_COUNT,
            device=self.device,
            dtype=self.dtype,
        )
        compiled_registry = self.compile_relation_registry()
        if tuple(compiled_registry.relation_names) != self.relation_names:
            raise InformationEnrichedAdapterError("Registry and relation view differ.")

        origin_times = tuple(
            parse_datetime(value, field="origin_time_utc")
            for value in graph_rows["origin_time_utc"]
        )
        history_end_column = (
            "history_end_time_utc"
            if "history_end_time_utc" in graph_rows.columns
            else "history_end_time_utc_declared"
        )
        history_end_times = tuple(
            parse_datetime(value, field=history_end_column)
            for value in graph_rows[history_end_column]
        )
        history_start_times = tuple(
            parse_datetime(value, field="history_start_time_utc")
            if "history_start_time_utc" in graph_rows.columns and not pd.isna(value)
            else history_end_times[index]
            for index, value in enumerate(
                graph_rows.get("history_start_time_utc", graph_rows[history_end_column])
            )
        )
        cutoffs = history_end_times
        target_starts = tuple(
            (parse_datetime(value, field="target_start_time_utc"),)
            for value in graph_rows["target_start_time_utc"]
        )
        target_ends = tuple(
            (parse_datetime(value, field="target_end_time_utc"),)
            for value in graph_rows["target_end_time_utc"]
        )
        temporal = schemas.TemporalMetadata(
            origin_time=origin_times,
            history_start_time=history_start_times,
            history_end_time=history_end_times,
            feature_availability_cutoff=cutoffs,
            target_start_time_by_graph_target=target_starts,
            target_end_time_by_graph_target=target_ends,
        )
        metadata = schemas.BatchMetadata(
            dataset_version=RELEASE_VERSION,
            graph_version=f"{PROFILE_NAME}:{self.relation_view}",
            split_by_graph=tuple(graph_rows["temporal_split"].astype(str)),
            experiment_name="stage05_g22_runtime_adapter_validation",
            extra_metadata={
                "profile_name": PROFILE_NAME,
                "release_version": RELEASE_VERSION,
                "current_view": self.current_view,
                "history_view": self.history_view,
                "relation_view": self.relation_view,
                "graph_indices": list(graph_indices),
                "source_fingerprint": self.source_fingerprint,
                "external_node_id_rule": "{target_period_month}::{zone_id}",
                "edge_attribute_layout": "relation-qualified values followed by indicators",
                "relation_attribute_slices": edge_payload["relation_attribute_slices"],
            },
        )
        source_graph = schemas.UrbanGraphBatch(
            external_node_ids=external_node_ids,
            node_batch_index=node_batch_index,
            hazard_ids=torch.full(
                (graph_count,),
                STABLE_HAZARD_ID,
                dtype=torch.long,
                device=self.device,
            ),
            hazard_scope="graph",
            edge_index=edge_payload["edge_index"],
            edge_relation_type=edge_payload["edge_relation_type"],
            temporal=temporal,
            contract_versions=schemas.ContractVersions.current(),
            metadata=metadata,
            target_names=(TARGET_NAME,),
            target_horizons=(TARGET_HORIZON,),
            node_features=current,
            edge_attributes=edge_payload["edge_attributes"],
            semantic_edge_weight=edge_payload["semantic_edge_weight"],
            external_edge_ids=edge_payload["external_edge_ids"],
            edge_batch_index=edge_payload["edge_batch_index"],
            graph_ptr=graph_ptr,
            targets=targets,
            target_mask=target_mask,
            feature_names=self.current_feature_names,
            edge_attribute_names=edge_payload["edge_attribute_names"],
            allow_cross_graph_edges=False,
        )
        if source_graph.external_node_ids != source_history.node_ids:
            raise InformationEnrichedAdapterError("Graph and history node IDs differ.")
        if not torch.equal(source_graph.node_batch_index, source_history.node_batch_index):
            raise InformationEnrichedAdapterError("Graph and history membership differs.")

        return InformationEnrichedAdapterBatch(
            graph_indices=graph_indices,
            current_view=self.current_view,
            history_view=self.history_view,
            relation_view=self.relation_view,
            source_graph=source_graph,
            source_history=source_history,
            compiled_relation_registry=compiled_registry,
            graph_rows=graph_rows,
            relation_audit={
                "relation_names": list(self.relation_names),
                "stable_relation_ids": list(compiled_registry.stable_relation_ids),
                "packed_edge_counts": edge_payload["relation_packed_edge_counts"],
                "raw_attribute_width": edge_payload["raw_attribute_width"],
                "model_attribute_width": edge_payload["model_attribute_width"],
                "cross_graph_edges": 0,
            },
        )

    def build_one_graph_batch(
        self,
        graph_index: int,
        *,
        require_model_eligible: bool = True,
        include_targets: bool = True,
    ) -> InformationEnrichedAdapterBatch:
        return self.build_adapter_batch(
            (graph_index,),
            require_model_eligible=require_model_eligible,
            include_targets=include_targets,
        )

    def build_historical_sequence_inputs(
        self,
        graph_indices: Sequence[int],
        *,
        require_model_eligible: bool = True,
    ) -> Any:
        return self.build_adapter_batch(
            graph_indices,
            require_model_eligible=require_model_eligible,
            include_targets=False,
        ).source_history

    def build_hazard_query(
        self,
        adapter_batch: InformationEnrichedAdapterBatch,
        *,
        hazard_embedding: nn.Module,
        hazard_query_encoder: nn.Module,
    ) -> Any:
        query_module = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "hazard.hazard_query_encoder"
        )
        graph_count = len(adapter_batch.graph_indices)
        graph_names = tuple(HAZARD_NAME for _ in range(graph_count))
        node_lookup = hazard_embedding.lookup_graph_hazards_for_nodes(
            graph_names,
            adapter_batch.source_graph.node_batch_index,
        )
        month_values = torch.as_tensor(
            [
                pd.Period(str(value), freq="M").month
                for value in adapter_batch.graph_rows[
                    "prediction_origin_period_month"
                ]
            ],
            dtype=torch.long,
            device=self.device,
        )
        horizon_values = torch.as_tensor(
            adapter_batch.graph_rows["forecast_horizon_months"].to_numpy(
                dtype=np.float32, copy=True
            ),
            dtype=self.dtype,
            device=self.device,
        )
        context = query_module.HazardQueryContext(
            month_indices=query_module.ScopedHazardQueryTensor(
                values=month_values,
                scope="graph",
                name="prediction_origin_month_index",
            ),
            forecast_horizon_steps=query_module.ScopedHazardQueryTensor(
                values=horizon_values,
                scope="graph",
                name="forecast_horizon_months",
            ),
        )
        return hazard_query_encoder(node_lookup, context=context)

    def build_complete_model_inputs(
        self,
        graph_indices: Sequence[int],
        *,
        hazard_embedding: nn.Module,
        hazard_query_encoder: nn.Module,
        require_model_eligible: bool = True,
        include_targets: bool = True,
    ) -> Any:
        adapter_batch = self.build_adapter_batch(
            graph_indices,
            require_model_eligible=require_model_eligible,
            include_targets=include_targets,
        )
        hazard_query = self.build_hazard_query(
            adapter_batch,
            hazard_embedding=hazard_embedding,
            hazard_query_encoder=hazard_query_encoder,
        )
        model_schemas = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "model.schemas"
        )
        complete = model_schemas.CompleteModelInputs(
            source_graph=adapter_batch.source_graph,
            source_history=adapter_batch.source_history,
            source_hazard_query=hazard_query,
            compiled_relation_registry=adapter_batch.compiled_relation_registry,
        )
        validator = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "model.input_validation"
        )
        report = validator.validate_complete_model_inputs(
            complete,
            expected_target_names=(TARGET_NAME,),
            expected_target_horizons=(TARGET_HORIZON,),
            require_current_contract_versions=False,
            require_graph_target_declarations=True,
        )
        if report.source_inputs is not complete:
            raise InformationEnrichedAdapterError(
                "Complete-model validation did not preserve input identity."
            )
        return complete


def build_stage05_hazard_modules(
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    embedding_dim: int = 16,
    query_dim: int = 16,
) -> tuple[nn.Module, nn.Module]:
    """Build only the existing hazard embedding/query modules for validation."""
    embedding_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "hazard.hazard_embeddings"
    )
    query_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "hazard.hazard_query_encoder"
    )
    vocabulary = embedding_module.build_hazard_embedding_vocabulary()
    embedding = embedding_module.HazardEmbeddingLayer(
        vocabulary=vocabulary,
        embedding_dim=embedding_dim,
        initialization_seed=42,
    )
    query = query_module.HazardQueryEncoder(
        hazard_embedding_dim=embedding_dim,
        output_dim=query_dim,
        component_dim=query_dim,
        use_month_context=True,
        use_forecast_horizon=True,
        dropout=0.0,
    )
    embedding.to(device=torch.device(device), dtype=dtype)
    query.to(device=torch.device(device), dtype=dtype)
    embedding.eval()
    query.eval()
    return embedding, query


__all__ = [
    "ADAPTER_VERSION",
    "EXPECTED_FIRST_EXPERIMENT",
    "EXPECTED_RELATIONS",
    "InformationEnrichedAdapterBatch",
    "InformationEnrichedAdapterError",
    "InformationEnrichedHistoryAdapter",
    "build_stage05_hazard_modules",
    "compile_g22_relation_registry",
    "pack_relation_blocks",
    "relation_is_symmetric",
    "sha256_file",
]
