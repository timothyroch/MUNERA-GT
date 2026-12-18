#!/usr/bin/env python3
"""
Stage 03b — Runtime adapter and real-model smoke test for the frozen
``v2_pluvial_drainage_graph_v0`` Stage 03 graph pack.

This file is intentionally both:

1. an importable runtime adapter; and
2. an executable Stage 03b validation/build script.

It converts neutral Stage 03 arrays and tables into the repository's live V2
contracts:

    UrbanGraphBatch
    HistoricalSequenceInputs
    HazardQueryEncoding
    CompiledRelationRegistry
    CompleteModelInputs

It then validates all four topology variants and runs a real no-edge complete
V2 forward/backward/optimizer smoke test through:

    temporal memory
    hazard embedding and query encoding
    hazard-queried memory
    node-state fusion
    disabled message-passing control
    node-level regression readout

The script does not mutate the frozen Stage 03 pack and does not silently edit
V2 capability declarations. It records the exact capability activations that
become justified by successful adapter validation for the next controlled
model patch.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import traceback
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn


SCRIPT_VERSION = "1.0.2"
SCRIPT_NAME = "03b_build_v2_runtime_adapter.py"
STAGE03_PROFILE = "v2_pluvial_drainage_graph_v0"
STAGE03_EXPECTED_VERSION = "1.0.2"
STAGE03_EXPECTED_SCRIPT_SHA256 = (
    "cd2aac1a347954c8ef0fef1bf44346d20c6bedd9ba9c1ade62d0d3e57dec97a2"
)

DATASET_VERSION = STAGE03_PROFILE
EXPERIMENT_NAME = "stage03b_real_data_contract_smoke"
HAZARD_NAME = "pluvial_flood"
STABLE_HAZARD_ID = 120
TARGET_NAME = "water_drainage_count"
TARGET_HORIZON = "next_1_month"
NODE_COUNT_PER_GRAPH = 484
CURRENT_FEATURE_DIM = 206
HISTORY_LENGTH = 12
HISTORY_FEATURE_DIM = 20
TARGET_DIM = 1

RELATION_VARIANTS = (
    "no_edge",
    "random_placebo",
    "centroid_knn",
    "spatial_adjacency",
)
RELATION_FOR_NO_EDGE = "spatial_adjacency"

DEFAULT_STAGE03_ROOT = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v0"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_STAGE03_ROOT / "runtime_adapter"
DEFAULT_ARCHIVE = Path(
    "data/ville_ai_unified_484_v0_ugnnv2/model_inputs/"
    "v2_pluvial_drainage_graph_v0_runtime_adapter_bundle.tar.gz"
)
DEFAULT_PACKAGE_MODULE = Path(
    "urban_resilience_models/v2_hazard_conditioned_functional_ugnn/"
    "data/present_prediction_v0_adapter.py"
)


class Stage03bError(RuntimeError):
    """Expected, actionable Stage 03b contract failure."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _fingerprint(value: Any) -> str:
    return _sha256_bytes(_canonical_json_bytes(value))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise Stage03bError(f"Expected a JSON object at {path}.")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def _parse_datetime(value: Any, *, field: str) -> datetime:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise Stage03bError(f"{field} contains a missing timestamp.")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.to_pydatetime()


def _unix_days_for_period(value: Any) -> int:
    if value is None or pd.isna(value):
        return 0
    timestamp = pd.Timestamp(str(value)).to_period("M").start_time.tz_localize("UTC")
    return int(timestamp.timestamp() // 86_400)


def _resolve_repo_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not (root / "urban_resilience_models").is_dir():
            raise Stage03bError(
                f"--repo-root does not look like the repository root: {root}"
            )
        return root

    candidates = [Path.cwd(), *Path.cwd().parents]
    script_path = Path(__file__).resolve()
    candidates.extend([script_path.parent, *script_path.parents])

    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (
            (candidate / "urban_resilience_models").is_dir()
            and (candidate / "data").is_dir()
        ):
            return candidate

    raise Stage03bError(
        "Could not discover the repository root. Run from the repository root "
        "or pass --repo-root."
    )


def _ensure_repo_importable(repo_root: Path) -> None:
    text = str(repo_root)
    if text not in sys.path:
        sys.path.insert(0, text)


def _require_path(path: Path, *, kind: str = "file") -> None:
    exists = path.is_file() if kind == "file" else path.is_dir()
    if not exists:
        raise Stage03bError(f"Required {kind} is missing: {path}")


def _atomic_replace_directory(staging: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if destination.exists():
        backup = destination.with_name(destination.name + ".stage03b-backup")
        if backup.exists():
            shutil.rmtree(backup)
        destination.rename(backup)
    try:
        staging.rename(destination)
    except Exception:
        if backup is not None and backup.exists() and not destination.exists():
            backup.rename(destination)
        raise
    else:
        if backup is not None and backup.exists():
            shutil.rmtree(backup)


def _module_signature_payload(module: nn.Module) -> dict[str, Any]:
    return {
        "class": f"{type(module).__module__}.{type(module).__qualname__}",
        "parameter_count": sum(int(p.numel()) for p in module.parameters()),
        "trainable_parameter_count": sum(
            int(p.numel()) for p in module.parameters() if p.requires_grad
        ),
    }


def _gradient_summary(module: nn.Module) -> dict[str, Any]:
    parameter_count = 0
    with_gradient = 0
    finite_gradient = 0
    nonzero_gradient = 0
    squared_norm = 0.0
    names_without_gradient: list[str] = []

    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        parameter_count += 1
        gradient = parameter.grad
        if gradient is None:
            names_without_gradient.append(name)
            continue
        with_gradient += 1
        if bool(torch.isfinite(gradient).all().item()):
            finite_gradient += 1
        if bool((gradient != 0).any().item()):
            nonzero_gradient += 1
        squared_norm += float(gradient.detach().double().pow(2).sum().item())

    return {
        "trainable_parameter_tensors": parameter_count,
        "parameter_tensors_with_gradient": with_gradient,
        "parameter_tensors_with_finite_gradient": finite_gradient,
        "parameter_tensors_with_nonzero_gradient": nonzero_gradient,
        "gradient_l2_norm": math.sqrt(squared_norm),
        "parameter_names_without_gradient": names_without_gradient,
    }


@dataclass(frozen=True)
class RuntimeModuleBundle:
    hazard_embedding: nn.Module
    hazard_query_encoder: nn.Module
    complete_model: nn.Module
    architecture: Mapping[str, Any]

    def parameters(self) -> Iterable[nn.Parameter]:
        yield from self.hazard_embedding.parameters()
        yield from self.hazard_query_encoder.parameters()
        yield from self.complete_model.parameters()

    def train(self, mode: bool = True) -> None:
        self.hazard_embedding.train(mode)
        self.hazard_query_encoder.train(mode)
        self.complete_model.train(mode)

    def to(self, *, device: torch.device, dtype: torch.dtype) -> None:
        self.hazard_embedding.to(device=device, dtype=dtype)
        self.hazard_query_encoder.to(device=device, dtype=dtype)
        self.complete_model.to(device=device, dtype=dtype)


@dataclass(frozen=True)
class AdapterBatch:
    graph_indices: tuple[int, ...]
    relation_variant: str
    source_graph: Any
    source_history: Any
    compiled_relation_registry: Any
    graph_rows: pd.DataFrame


class PresentPredictionV0Adapter:
    """Load the frozen Stage 03 pack and construct live V2 runtime contracts."""

    def __init__(
        self,
        stage03_root: str | Path,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        verify_hashes: bool = True,
    ) -> None:
        self.root = Path(stage03_root).expanduser().resolve()
        _require_path(self.root, kind="directory")

        self.device = torch.device(device)
        if dtype not in (torch.float32, torch.float64):
            raise Stage03bError("Stage 03b supports torch.float32 or torch.float64.")
        self.dtype = dtype

        self.audit = _read_json(self.root / "metadata/training_input_audit.json")
        self.manifest = _read_json(self.root / "metadata/dataset_manifest.json")
        self.feature_contract = _read_json(
            self.root / "metadata/feature_contract.json"
        )
        self.runtime_contract = _read_json(
            self.root / "metadata/runtime_adapter_contract.json"
        )
        self.relation_contract = _read_json(
            self.root / "relations/relation_variants.json"
        )

        self._validate_stage03_metadata()
        if verify_hashes:
            self.verify_stage03_hashes()

        self.graph_index = pd.read_parquet(
            self.root / "indices/graph_sample_index.parquet"
        ).sort_values("graph_index", kind="stable").reset_index(drop=True)
        self.node_index = pd.read_parquet(
            self.root / "indices/node_index.parquet"
        ).sort_values("internal_node_index", kind="stable").reset_index(drop=True)
        self.history_time_index = pd.read_parquet(
            self.root / "indices/history_time_index.parquet"
        ).sort_values(
            ["graph_index", "history_position"], kind="stable"
        ).reset_index(drop=True)

        self.current_node_values = np.load(
            self.root / "features/current_node_values.npy", mmap_mode="r"
        )
        self.current_node_observed_mask = np.load(
            self.root / "features/current_node_observed_mask.npy", mmap_mode="r"
        )
        self.history_values = np.load(
            self.root / "history/history_values.npy", mmap_mode="r"
        )
        self.history_timestep_mask = np.load(
            self.root / "history/history_timestep_mask.npy", mmap_mode="r"
        )
        self.history_feature_observed_mask = np.load(
            self.root / "history/history_feature_observed_mask.npy", mmap_mode="r"
        )
        self.targets = np.load(
            self.root / "targets/targets.npy", mmap_mode="r"
        )
        self.target_mask = np.load(
            self.root / "targets/target_mask.npy", mmap_mode="r"
        )

        self._validate_loaded_shapes_and_axes()
        self._relation_tables: dict[str, pd.DataFrame] = {}
        self._compiled_registries: dict[str, Any] = {}

        self.stage03_fingerprint = _fingerprint(
            {
                "audit_sha256": _sha256_file(
                    self.root / "metadata/training_input_audit.json"
                ),
                "manifest_sha256": _sha256_file(
                    self.root / "metadata/dataset_manifest.json"
                ),
                "profile": STAGE03_PROFILE,
            }
        )

    # ------------------------------------------------------------------
    # Frozen source verification
    # ------------------------------------------------------------------

    def _validate_stage03_metadata(self) -> None:
        if self.audit.get("status") != "PASS":
            raise Stage03bError(
                "Stage 03 training_input_audit.json must have status PASS."
            )
        script = self.audit.get("script", {})
        if script.get("version") != STAGE03_EXPECTED_VERSION:
            raise Stage03bError(
                "Unexpected Stage 03 version: "
                f"{script.get('version')!r}; expected {STAGE03_EXPECTED_VERSION!r}."
            )
        if script.get("sha256") != STAGE03_EXPECTED_SCRIPT_SHA256:
            raise Stage03bError(
                "Stage 03 script hash differs from frozen v1.0.2."
            )
        profile = self.audit.get("profile", {})
        expected = {
            "name": STAGE03_PROFILE,
            "hazard_name": HAZARD_NAME,
            "stable_hazard_id": STABLE_HAZARD_ID,
            "target_name": TARGET_NAME,
            "target_horizon": TARGET_HORIZON,
        }
        for key, value in expected.items():
            if profile.get(key) != value:
                raise Stage03bError(
                    f"Stage 03 profile field {key!r} is {profile.get(key)!r}; "
                    f"expected {value!r}."
                )

    def verify_stage03_hashes(self) -> None:
        outputs = self.audit.get("outputs")
        if not isinstance(outputs, dict) or not outputs:
            raise Stage03bError("Stage 03 audit contains no output hash mapping.")
        for key, record in outputs.items():
            if not isinstance(record, dict):
                raise Stage03bError(f"Invalid audit output record for {key}.")
            relative = record.get("relative_path", key)
            path = self.root / str(relative)
            _require_path(path)
            observed_size = path.stat().st_size
            expected_size = int(record["size_bytes"])
            if observed_size != expected_size:
                raise Stage03bError(
                    f"Size mismatch for {relative}: {observed_size} != {expected_size}."
                )
            observed_hash = _sha256_file(path)
            if observed_hash != record["sha256"]:
                raise Stage03bError(
                    f"SHA-256 mismatch for Stage 03 artifact {relative}."
                )

    def _validate_loaded_shapes_and_axes(self) -> None:
        expected_shapes = {
            "current_node_values": (53, 484, 206),
            "current_node_observed_mask": (53, 484, 103),
            "history_values": (53, 484, 12, 20),
            "history_timestep_mask": (53, 484, 12),
            "history_feature_observed_mask": (53, 484, 12, 20),
            "targets": (53, 484, 1),
            "target_mask": (53, 484, 1),
        }
        for name, expected in expected_shapes.items():
            observed = tuple(getattr(self, name).shape)
            if observed != expected:
                raise Stage03bError(
                    f"{name} has shape {observed}; expected {expected}."
                )

        if self.graph_index["graph_index"].tolist() != list(range(53)):
            raise Stage03bError("graph_sample_index graph_index is not 0..52.")
        if self.node_index["internal_node_index"].tolist() != list(range(484)):
            raise Stage03bError("node_index internal_node_index is not 0..483.")
        if self.node_index["zone_id"].astype(str).duplicated().any():
            raise Stage03bError("node_index contains duplicate zone_id values.")

        if not np.isfinite(self.current_node_values).all():
            raise Stage03bError("current_node_values contains NaN or infinity.")
        if not np.isfinite(self.history_values).all():
            raise Stage03bError("history_values contains NaN or infinity.")
        if not np.isfinite(self.targets).all():
            raise Stage03bError("targets contains NaN or infinity.")

        history_feature_names = self.history_feature_names
        if len(history_feature_names) != HISTORY_FEATURE_DIM:
            raise Stage03bError("History feature contract does not contain 20 names.")
        current_feature_names = self.current_feature_names
        if len(current_feature_names) != CURRENT_FEATURE_DIM:
            raise Stage03bError("Current feature contract does not contain 206 names.")

    # ------------------------------------------------------------------
    # Public metadata
    # ------------------------------------------------------------------

    @property
    def current_feature_names(self) -> tuple[str, ...]:
        values = self.feature_contract["current_node_features"]["model_feature_names"]
        return tuple(str(value) for value in values)

    @property
    def history_feature_names(self) -> tuple[str, ...]:
        values = self.feature_contract["history_features"]["feature_names"]
        return tuple(str(value) for value in values)

    @property
    def model_eligible_graph_indices(self) -> tuple[int, ...]:
        rows = self.graph_index.loc[self.graph_index["model_eligible"].astype(bool)]
        return tuple(int(value) for value in rows["graph_index"].tolist())

    @property
    def default_training_graph_indices(self) -> tuple[int, ...]:
        rows = self.graph_index.loc[
            self.graph_index["default_training_eligible"].astype(bool)
        ]
        return tuple(int(value) for value in rows["graph_index"].tolist())

    # ------------------------------------------------------------------
    # Runtime construction
    # ------------------------------------------------------------------

    def _normalize_graph_indices(
        self,
        graph_indices: Sequence[int],
        *,
        require_model_eligible: bool,
    ) -> tuple[int, ...]:
        normalized = tuple(int(value) for value in graph_indices)
        if not normalized:
            raise Stage03bError("graph_indices cannot be empty.")
        if len(set(normalized)) != len(normalized):
            raise Stage03bError("graph_indices cannot contain duplicates.")
        if min(normalized) < 0 or max(normalized) >= len(self.graph_index):
            raise Stage03bError("graph_indices contains an out-of-range graph index.")
        if require_model_eligible:
            eligible = set(self.model_eligible_graph_indices)
            rejected = sorted(set(normalized) - eligible)
            if rejected:
                raise Stage03bError(
                    f"Graphs {rejected} are not model-eligible because they have "
                    "zero prior history."
                )
        return normalized

    def _graph_rows(self, graph_indices: Sequence[int]) -> pd.DataFrame:
        indexed = self.graph_index.set_index("graph_index", drop=False)
        rows = indexed.loc[list(graph_indices)].reset_index(drop=True)
        observed = tuple(int(value) for value in rows["graph_index"].tolist())
        if observed != tuple(graph_indices):
            raise Stage03bError("Could not preserve requested graph order.")
        return rows

    def _external_node_ids(self, graph_rows: pd.DataFrame) -> tuple[str, ...]:
        zone_ids = tuple(self.node_index["zone_id"].astype(str).tolist())
        values: list[str] = []
        for target_period in graph_rows["target_period_month"].astype(str):
            values.extend(f"{target_period}::{zone_id}" for zone_id in zone_ids)
        if len(values) != len(set(values)):
            raise Stage03bError("Packed external node IDs are not unique.")
        return tuple(values)

    def _load_relation_table(self, relation_variant: str) -> pd.DataFrame:
        if relation_variant == "no_edge":
            raise Stage03bError("no_edge has no edge table.")
        if relation_variant in self._relation_tables:
            return self._relation_tables[relation_variant]
        variant = self.relation_contract["variants"].get(relation_variant)
        if not isinstance(variant, dict):
            raise Stage03bError(f"Unknown relation variant {relation_variant!r}.")
        relative = variant.get("edge_table")
        if not relative:
            raise Stage03bError(f"Relation {relation_variant!r} has no edge table.")
        table = pd.read_parquet(self.root / str(relative)).reset_index(drop=True)
        required = {"source_node_index", "target_node_index", "relation_name"}
        missing = sorted(required - set(table.columns))
        if missing:
            raise Stage03bError(
                f"Relation table {relation_variant!r} is missing columns {missing}."
            )
        if set(table["relation_name"].astype(str)) != {relation_variant}:
            raise Stage03bError(
                f"Relation table {relation_variant!r} contains another relation name."
            )
        self._relation_tables[relation_variant] = table
        return table

    def _default_relation_registry(self) -> Any:
        module = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "relations.relation_registry"
        )
        registry = getattr(module, "DEFAULT_RELATION_REGISTRY", None)
        if registry is not None:
            return registry
        builder = getattr(module, "build_default_relation_registry", None)
        if callable(builder):
            return builder()
        entries_builder = getattr(module, "build_default_relation_entries", None)
        registry_class = getattr(module, "RelationRegistry", None)
        if callable(entries_builder) and registry_class is not None:
            return registry_class(entries=entries_builder())
        raise Stage03bError("Could not obtain the canonical V2 relation registry.")

    def compile_relation_registry(self, relation_variant: str) -> Any:
        if relation_variant not in RELATION_VARIANTS:
            raise Stage03bError(f"Unknown relation variant {relation_variant!r}.")
        semantic_name = (
            RELATION_FOR_NO_EDGE if relation_variant == "no_edge" else relation_variant
        )
        if semantic_name in self._compiled_registries:
            return self._compiled_registries[semantic_name]

        module = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "relations.relation_registry"
        )
        compiled_class = getattr(module, "CompiledRelationRegistry")
        hierarchy_policy = getattr(module, "HierarchyCompilationPolicy").REJECT_OVERLAP
        registry = self._default_relation_registry()
        entry = registry.get_entry_by_name(semantic_name)

        compiled = compiled_class(
            entries=(entry,),
            source_registry_name=registry.registry_name,
            source_registry_version=registry.registry_version,
            source_semantic_fingerprint=registry.semantic_fingerprint(),
            source_operational_fingerprint=registry.operational_fingerprint(),
            hierarchy_policy=hierarchy_policy,
        )
        if compiled.relation_names != (semantic_name,):
            raise Stage03bError("Compiled relation ordering is incorrect.")
        self._compiled_registries[semantic_name] = compiled
        return compiled

    def _pack_edges(
        self,
        graph_count: int,
        relation_variant: str,
    ) -> dict[str, Any]:
        if relation_variant == "no_edge":
            return {
                "edge_index": torch.empty((2, 0), dtype=torch.long, device=self.device),
                "edge_relation_type": torch.empty(
                    (0,), dtype=torch.long, device=self.device
                ),
                "edge_batch_index": torch.empty(
                    (0,), dtype=torch.long, device=self.device
                ),
                "graph_ptr": None,
                "edge_attributes": None,
                "edge_attribute_names": (),
                "semantic_edge_weight": None,
                "external_edge_ids": (),
            }

        table = self._load_relation_table(relation_variant)
        base_source = table["source_node_index"].to_numpy(dtype=np.int64, copy=True)
        base_target = table["target_node_index"].to_numpy(dtype=np.int64, copy=True)
        edge_count = len(table)

        sources = np.concatenate(
            [base_source + graph * NODE_COUNT_PER_GRAPH for graph in range(graph_count)]
        )
        targets = np.concatenate(
            [base_target + graph * NODE_COUNT_PER_GRAPH for graph in range(graph_count)]
        )
        edge_index = torch.as_tensor(
            np.stack((sources, targets), axis=0),
            dtype=torch.long,
            device=self.device,
        )
        edge_relation_type = torch.zeros(
            edge_count * graph_count, dtype=torch.long, device=self.device
        )
        edge_batch_index = torch.repeat_interleave(
            torch.arange(graph_count, dtype=torch.long, device=self.device),
            edge_count,
        )

        candidate_attributes = {
            "spatial_adjacency": (
                "shared_boundary_m",
                "centroid_distance_m",
            ),
            "centroid_knn": (
                "centroid_distance_m",
                "neighbor_rank",
                "inverse_distance_weight",
            ),
            "random_placebo": (),
        }[relation_variant]
        attribute_names = tuple(
            name for name in candidate_attributes if name in table.columns
        )
        edge_attributes: torch.Tensor | None
        if attribute_names:
            base_attributes = table.loc[:, list(attribute_names)].to_numpy(
                dtype=np.float32, copy=True
            )
            packed_attributes = np.concatenate(
                [base_attributes for _ in range(graph_count)], axis=0
            )
            edge_attributes = torch.as_tensor(
                packed_attributes, dtype=self.dtype, device=self.device
            )
        else:
            edge_attributes = None

        if "semantic_edge_weight" in table.columns:
            base_weights = table["semantic_edge_weight"].to_numpy(
                dtype=np.float32, copy=True
            )
        else:
            base_weights = np.ones(edge_count, dtype=np.float32)
        semantic_edge_weight = torch.as_tensor(
            np.concatenate([base_weights for _ in range(graph_count)]),
            dtype=self.dtype,
            device=self.device,
        )

        external_edge_ids = tuple(
            f"graph{graph}:{relation_variant}:{edge}"
            for graph in range(graph_count)
            for edge in range(edge_count)
        )

        return {
            "edge_index": edge_index,
            "edge_relation_type": edge_relation_type,
            "edge_batch_index": edge_batch_index,
            "graph_ptr": None,
            "edge_attributes": edge_attributes,
            "edge_attribute_names": attribute_names,
            "semantic_edge_weight": semantic_edge_weight,
            "external_edge_ids": external_edge_ids,
        }

    def _history_temporal_coordinates(
        self,
        graph_indices: tuple[int, ...],
        timestep_mask: torch.Tensor,
    ) -> Any:
        module = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "memory.schemas.temporal_coordinates"
        )
        coordinates_class = getattr(module, "AbsoluteTemporalCoordinates")
        rows = self.history_time_index.set_index(
            ["graph_index", "history_position"]
        )
        values = np.zeros(
            (len(graph_indices), HISTORY_LENGTH), dtype=np.int64
        )
        for packed_graph, graph_index in enumerate(graph_indices):
            for position in range(HISTORY_LENGTH):
                row = rows.loc[(graph_index, position)]
                if bool(row["timestep_available"]):
                    values[packed_graph, position] = _unix_days_for_period(
                        row["period_month"]
                    )
        values = np.repeat(values, NODE_COUNT_PER_GRAPH, axis=0)
        values_tensor = torch.as_tensor(
            values, dtype=torch.long, device=self.device
        )
        values_tensor = torch.where(
            timestep_mask,
            values_tensor,
            torch.zeros_like(values_tensor),
        )
        return coordinates_class(
            values=values_tensor,
            unit="unix_days",
            layout="event_sequence",
            chronological_order="oldest_to_newest",
            duplicate_policy="error",
        )

    def build_adapter_batch(
        self,
        graph_indices: Sequence[int],
        *,
        relation_variant: str,
        require_model_eligible: bool = True,
        include_targets: bool = True,
    ) -> AdapterBatch:
        graph_indices = self._normalize_graph_indices(
            graph_indices,
            require_model_eligible=require_model_eligible,
        )
        if relation_variant not in RELATION_VARIANTS:
            raise Stage03bError(f"Unknown relation variant {relation_variant!r}.")

        schemas = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.schemas"
        )
        memory_history = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "memory.schemas.history_inputs"
        )
        memory_provenance = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "memory.schemas.provenance"
        )

        UrbanGraphBatch = getattr(schemas, "UrbanGraphBatch")
        TemporalMetadata = getattr(schemas, "TemporalMetadata")
        BatchMetadata = getattr(schemas, "BatchMetadata")
        ContractVersions = getattr(schemas, "ContractVersions")
        HistoricalSequenceInputs = getattr(
            memory_history, "HistoricalSequenceInputs"
        )
        TemporalNodeAxis = getattr(memory_provenance, "TemporalNodeAxis")
        TemporalFeatureAxis = getattr(memory_provenance, "TemporalFeatureAxis")
        MemorySourceProvenance = getattr(
            memory_provenance, "MemorySourceProvenance"
        )

        graph_rows = self._graph_rows(graph_indices)
        graph_count = len(graph_indices)
        total_nodes = graph_count * NODE_COUNT_PER_GRAPH
        external_node_ids = self._external_node_ids(graph_rows)
        node_batch_index = torch.repeat_interleave(
            torch.arange(graph_count, dtype=torch.long, device=self.device),
            NODE_COUNT_PER_GRAPH,
        )
        graph_ptr = torch.arange(
            0,
            total_nodes + 1,
            NODE_COUNT_PER_GRAPH,
            dtype=torch.long,
            device=self.device,
        )

        current = torch.as_tensor(
            np.asarray(self.current_node_values[list(graph_indices)]).reshape(
                total_nodes, CURRENT_FEATURE_DIM
            ).copy(),
            dtype=self.dtype,
            device=self.device,
        )
        history = torch.as_tensor(
            np.asarray(self.history_values[list(graph_indices)]).reshape(
                total_nodes, HISTORY_LENGTH, HISTORY_FEATURE_DIM
            ).copy(),
            dtype=self.dtype,
            device=self.device,
        )
        timestep_mask = torch.as_tensor(
            np.asarray(self.history_timestep_mask[list(graph_indices)]).reshape(
                total_nodes, HISTORY_LENGTH
            ).copy(),
            dtype=torch.bool,
            device=self.device,
        )
        feature_observed_mask = torch.as_tensor(
            np.asarray(
                self.history_feature_observed_mask[list(graph_indices)]
            ).reshape(total_nodes, HISTORY_LENGTH, HISTORY_FEATURE_DIM).copy(),
            dtype=torch.bool,
            device=self.device,
        )

        if include_targets:
            targets = torch.as_tensor(
                np.asarray(self.targets[list(graph_indices)]).reshape(
                    total_nodes, TARGET_DIM
                ).copy(),
                dtype=self.dtype,
                device=self.device,
            )
            target_mask = torch.as_tensor(
                np.asarray(self.target_mask[list(graph_indices)]).reshape(
                    total_nodes, TARGET_DIM
                ).copy(),
                dtype=torch.bool,
                device=self.device,
            )
        else:
            targets = None
            target_mask = None

        temporal_coordinates = self._history_temporal_coordinates(
            graph_indices,
            timestep_mask,
        )
        graph_ids = tuple(
            str(value) for value in graph_rows["target_period_month"].tolist()
        )
        node_axis = TemporalNodeAxis(
            node_ids=external_node_ids,
            node_batch_index=node_batch_index,
            graph_count=graph_count,
            graph_ids=graph_ids,
            source_fingerprint=self.stage03_fingerprint,
            axis_name="stage03b_packed_tract_month_node_axis",
        )
        feature_axis = TemporalFeatureAxis(
            feature_names=self.history_feature_names,
            source_fingerprint=self.stage03_fingerprint,
            axis_name="stage03_history_feature_axis",
        )
        history_provenance = MemorySourceProvenance(
            source_name=STAGE03_PROFILE,
            source_kind="frozen_stage03_model_input_pack",
            source_fingerprint=self.stage03_fingerprint,
            dataset_version=DATASET_VERSION,
            dataset_snapshot_fingerprint=_sha256_file(
                self.root / "metadata/dataset_manifest.json"
            ),
            extraction_fingerprint=_sha256_file(
                self.root / "metadata/runtime_adapter_contract.json"
            ),
            preprocessing_fingerprint=self.feature_contract[
                "history_features"
            ].get("training_fit_fingerprint"),
            upstream_fingerprints={
                "stage03_audit": _sha256_file(
                    self.root / "metadata/training_input_audit.json"
                ),
                "history_values": self.audit["outputs"][
                    "history/history_values.npy"
                ]["sha256"],
                "node_index": self.audit["outputs"][
                    "indices/node_index.parquet"
                ]["sha256"],
            },
        )
        source_history = HistoricalSequenceInputs(
            history=history,
            timestep_mask=timestep_mask,
            node_axis=node_axis,
            feature_axis=feature_axis,
            temporal_coordinates=temporal_coordinates,
            source_provenance=history_provenance,
            feature_observed_mask=feature_observed_mask,
            padding_direction="left",
            missing_value_policy="finite_placeholder_with_mask",
            zero_length_policy="error",
            history_name="stage03_pluvial_drainage_history",
        )

        edge_payload = self._pack_edges(graph_count, relation_variant)
        origin_times = tuple(
            _parse_datetime(value, field="origin_time_utc")
            for value in graph_rows["origin_time_utc"]
        )
        history_start_times = tuple(
            _parse_datetime(value, field="history_start_time_utc")
            for value in graph_rows["history_start_time_utc"]
        )
        history_end_times = tuple(
            _parse_datetime(value, field="history_end_time_utc")
            for value in graph_rows["history_end_time_utc"]
        )
        cutoffs = tuple(
            _parse_datetime(value, field="feature_availability_cutoff_utc")
            for value in graph_rows["feature_availability_cutoff_utc"]
        )
        target_starts = tuple(
            (
                _parse_datetime(value, field="target_start_time_utc"),
            )
            for value in graph_rows["target_start_time_utc"]
        )
        target_ends = tuple(
            (
                _parse_datetime(value, field="target_end_time_utc"),
            )
            for value in graph_rows["target_end_time_utc"]
        )

        temporal = TemporalMetadata(
            origin_time=origin_times,
            history_start_time=history_start_times,
            history_end_time=history_end_times,
            feature_availability_cutoff=cutoffs,
            target_start_time_by_graph_target=target_starts,
            target_end_time_by_graph_target=target_ends,
        )
        split_by_graph = tuple(
            str(value) for value in graph_rows["temporal_split"].tolist()
        )
        graph_version = f"{STAGE03_PROFILE}:{relation_variant}"
        metadata = BatchMetadata(
            dataset_version=DATASET_VERSION,
            graph_version=graph_version,
            split_by_graph=split_by_graph,
            experiment_name=EXPERIMENT_NAME,
            extra_metadata={
                "stage03_profile": STAGE03_PROFILE,
                "relation_variant": relation_variant,
                "graph_indices": list(graph_indices),
                "stage03_fingerprint": self.stage03_fingerprint,
                "original_zone_id_field": "zone_id",
                "external_node_id_rule": "{target_period_month}::{zone_id}",
            },
        )
        hazard_ids = torch.full(
            (graph_count,),
            STABLE_HAZARD_ID,
            dtype=torch.long,
            device=self.device,
        )

        source_graph = UrbanGraphBatch(
            external_node_ids=external_node_ids,
            node_batch_index=node_batch_index,
            hazard_ids=hazard_ids,
            hazard_scope="graph",
            edge_index=edge_payload["edge_index"],
            edge_relation_type=edge_payload["edge_relation_type"],
            temporal=temporal,
            contract_versions=ContractVersions.current(),
            metadata=metadata,
            target_names=(TARGET_NAME,),
            target_horizons=(TARGET_HORIZON,),
            node_features=current,
            history_sequences=None,
            history_mask=None,
            edge_attributes=edge_payload["edge_attributes"],
            semantic_edge_weight=edge_payload["semantic_edge_weight"],
            external_edge_ids=(
                edge_payload["external_edge_ids"]
                if edge_payload["external_edge_ids"]
                else None
            ),
            edge_batch_index=edge_payload["edge_batch_index"],
            graph_ptr=graph_ptr,
            targets=targets,
            target_mask=target_mask,
            feature_names=self.current_feature_names,
            history_feature_names=(),
            edge_attribute_names=edge_payload["edge_attribute_names"],
            allow_cross_graph_edges=False,
        )
        compiled_registry = self.compile_relation_registry(relation_variant)

        if source_graph.external_node_ids != source_history.node_ids:
            raise Stage03bError("Graph and history external-node order differs.")
        if not torch.equal(
            source_graph.node_batch_index, source_history.node_batch_index
        ):
            raise Stage03bError("Graph and history packed membership differs.")

        return AdapterBatch(
            graph_indices=graph_indices,
            relation_variant=relation_variant,
            source_graph=source_graph,
            source_history=source_history,
            compiled_relation_registry=compiled_registry,
            graph_rows=graph_rows,
        )

    def build_hazard_query(
        self,
        adapter_batch: AdapterBatch,
        *,
        hazard_embedding: nn.Module,
        hazard_query_encoder: nn.Module,
    ) -> Any:
        module = importlib.import_module(
            "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
            "hazard.hazard_query_encoder"
        )
        HazardQueryContext = getattr(module, "HazardQueryContext")
        ScopedHazardQueryTensor = getattr(module, "ScopedHazardQueryTensor")

        graph_count = len(adapter_batch.graph_indices)
        graph_hazard_names = tuple(HAZARD_NAME for _ in range(graph_count))
        node_lookup = hazard_embedding.lookup_graph_hazards_for_nodes(
            graph_hazard_names,
            adapter_batch.source_graph.node_batch_index,
        )
        month_values = torch.as_tensor(
            [
                pd.Period(str(value), freq="M").month
                for value in adapter_batch.graph_rows["target_period_month"]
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
        context = HazardQueryContext(
            month_indices=ScopedHazardQueryTensor(
                values=month_values,
                scope="graph",
                name="prediction_month_index",
            ),
            forecast_horizon_steps=ScopedHazardQueryTensor(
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
        relation_variant: str,
        hazard_embedding: nn.Module,
        hazard_query_encoder: nn.Module,
        require_model_eligible: bool = True,
        include_targets: bool = True,
    ) -> Any:
        adapter_batch = self.build_adapter_batch(
            graph_indices,
            relation_variant=relation_variant,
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
        CompleteModelInputs = getattr(model_schemas, "CompleteModelInputs")
        complete_inputs = CompleteModelInputs(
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
            complete_inputs,
            expected_target_names=(TARGET_NAME,),
            expected_target_horizons=(TARGET_HORIZON,),
            require_current_contract_versions=False,
            require_graph_target_declarations=True,
        )
        if report.source_inputs is not complete_inputs:
            raise Stage03bError("Input validator did not preserve source inputs.")
        return complete_inputs


def build_runtime_modules(
    *,
    device: torch.device,
    dtype: torch.dtype,
    random_seed: int,
) -> RuntimeModuleBundle:
    torch.manual_seed(random_seed)

    hazard_embeddings = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "hazard.hazard_embeddings"
    )
    hazard_query_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "hazard.hazard_query_encoder"
    )
    hazard_registry_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "hazard.hazard_registry"
    )
    memory_config_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.config"
    )
    history_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.schemas.history_inputs"
    )
    temporal_pooling_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.schemas.temporal_pooling"
    )
    urban_memory_schema_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.schemas.urban_memory"
    )
    urban_memory_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.urban_memory_encoder.urban_memory_encoder"
    )
    hazard_orchestrator_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.hazard_queried_memory.hazard_queried_memory"
    )
    hazard_memory_fusion_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.hazard_queried_memory.memory_fusion"
    )
    hazard_memory_schema_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "memory.hazard_queried_memory.schemas"
    )
    fusion_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "fusion.node_state_fusion"
    )
    node_pipeline_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.node_state_pipeline"
    )
    message_pipeline_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.message_passing_pipeline"
    )
    readout_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.readout"
    )
    model_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn."
        "model.model"
    )
    config_module = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.config"
    )

    HazardEmbeddingLayer = getattr(hazard_embeddings, "HazardEmbeddingLayer")
    HazardQueryEncoder = getattr(hazard_query_module, "HazardQueryEncoder")
    DEFAULT_HAZARD_REGISTRY = getattr(
        hazard_registry_module, "DEFAULT_HAZARD_REGISTRY"
    )

    hazard_embedding = HazardEmbeddingLayer.from_hazard_registry(
        embedding_dim=32,
        hazard_registry=DEFAULT_HAZARD_REGISTRY,
        mode="learned",
        unknown_policy="error",
        include_fallback_hazard=False,
        initialization="normal",
        initialization_std=0.02,
        initialization_seed=random_seed,
        require_training_supported_hazards=False,
        allow_partially_data_backed_for_training=True,
    )
    hazard_query_encoder = HazardQueryEncoder(
        hazard_embedding_dim=32,
        output_dim=64,
        component_dim=16,
        use_month_context=True,
        use_forecast_horizon=True,
        dropout=0.0,
    )

    HistoryInputConfig = getattr(memory_config_module, "HistoryInputConfig")
    TemporalSequenceEncoderConfig = getattr(
        memory_config_module, "TemporalSequenceEncoderConfig"
    )
    TemporalPoolingConfig = getattr(memory_config_module, "TemporalPoolingConfig")
    UrbanMemoryConfig = getattr(memory_config_module, "UrbanMemoryConfig")
    TemporalCrossAttentionConfig = getattr(
        memory_config_module, "TemporalCrossAttentionConfig"
    )
    HazardMemoryFusionConfig = getattr(
        memory_config_module, "HazardMemoryFusionConfig"
    )
    UrbanMemoryAssemblyPolicy = getattr(
        urban_memory_schema_module, "UrbanMemoryAssemblyPolicy"
    )
    TemporalPoolingKind = getattr(temporal_pooling_module, "TemporalPoolingKind")

    memory_config = UrbanMemoryConfig(
        history_inputs=HistoryInputConfig(
            padding_direction="left",
            missing_value_policy="finite_placeholder_with_mask",
            zero_length_policy="error",
        ),
        sequence_encoder=TemporalSequenceEncoderConfig.temporal_mlp(
            input_dim=HISTORY_FEATURE_DIM,
            hidden_dim=64,
            output_dim=64,
            num_hidden_layers=1,
            dropout=0.0,
        ),
        assembly_policy=UrbanMemoryAssemblyPolicy.SEQUENCE_WITH_GENERIC_POOLING,
        temporal_pooling=TemporalPoolingConfig(
            kind=TemporalPoolingKind.MASKED_MEAN,
            output_dim=64,
            project_output=False,
            num_heads=1,
            dropout=0.0,
            zero_history_policy="error",
        ),
    )
    build_urban_memory_encoder = getattr(
        urban_memory_module, "build_urban_memory_encoder"
    )
    urban_memory_encoder = build_urban_memory_encoder(memory_config)

    cross_attention_config = TemporalCrossAttentionConfig(
        query_dim=64,
        output_dim=64,
        num_heads=4,
        head_reduction="concat_projection",
        score_kind="scaled_dot_product",
        attention_dropout=0.0,
        output_dropout=0.0,
        zero_history_policy="error",
    )
    query_fusion_config = HazardMemoryFusionConfig(
        # Phase 10 intentionally supports only retrieved_only and
        # projected_sum. We keep the hazard query in the fused memory, so
        # projected_sum is the canonical implemented route here.
        policy="projected_sum",
        output_dim=64,
        include_retrieved_context=True,
        include_generic_pooled_memory=False,
        include_hazard_query=True,
        include_current_node_state=False,
        current_node_dim=None,
        projection_hidden_dim=None,
        dropout=0.0,
    )
    HazardQueriedMemoryFusionConfig = getattr(
        hazard_memory_fusion_module, "HazardQueriedMemoryFusionConfig"
    )
    HazardQueriedMemoryFusionPolicy = getattr(
        hazard_memory_schema_module, "HazardQueriedMemoryFusionPolicy"
    )
    memory_fusion_config = HazardQueriedMemoryFusionConfig(
        policy=HazardQueriedMemoryFusionPolicy.QUERIED_ONLY,
        output_dim=64,
        preserve_components_for_diagnostics=True,
    )
    build_hazard_orchestrator = getattr(
        hazard_orchestrator_module,
        "build_hazard_queried_memory_orchestrator_from_configs",
    )
    hazard_memory_orchestrator = build_hazard_orchestrator(
        cross_attention_config=cross_attention_config,
        query_fusion_config=query_fusion_config,
        memory_fusion_config=memory_fusion_config,
        sequence_dim=64,
        base_dim=64,
    )

    NodeStateFusion = getattr(fusion_module, "NodeStateFusion")
    node_state_fusion = NodeStateFusion(
        mode="concat_projection",
        output_dim=64,
        include_static_state=True,
        static_input_dim=CURRENT_FEATURE_DIM,
        include_memory_state=True,
        memory_input_dim=64,
        include_hazard_memory_state=True,
        hazard_memory_input_dim=64,
        include_hazard_context=True,
        hazard_context_input_dim=64,
        include_node_type_embedding=False,
        node_type_count=None,
        dropout=0.0,
        layer_norm=True,
    )
    NodeStatePipeline = getattr(node_pipeline_module, "NodeStatePipeline")
    node_state_pipeline = NodeStatePipeline(
        urban_memory_encoder=urban_memory_encoder,
        hazard_memory_orchestrator=hazard_memory_orchestrator,
        node_state_fusion=node_state_fusion,
    )

    MessagePassingPipeline = getattr(
        message_pipeline_module, "MessagePassingPipeline"
    )
    message_passing_pipeline = MessagePassingPipeline(stack=None)

    PredictionHeadConfig = getattr(config_module, "PredictionHeadConfig")
    prediction_config = PredictionHeadConfig(
        head_type="regression",
        num_targets=1,
        target_names=(TARGET_NAME,),
        target_horizons=(TARGET_HORIZON,),
        hidden_dims=(64,),
        dropout=0.0,
        output_bias=True,
        higher_is_riskier=True,
    )
    NodeRegressionReadout = getattr(readout_module, "NodeRegressionReadout")
    readout = NodeRegressionReadout(input_dim=64, config=prediction_config)

    build_complete_model = getattr(model_module, "build_complete_model")
    complete_model = build_complete_model(
        node_state_pipeline=node_state_pipeline,
        message_passing_pipeline=message_passing_pipeline,
        readout=readout,
    )

    bundle = RuntimeModuleBundle(
        hazard_embedding=hazard_embedding,
        hazard_query_encoder=hazard_query_encoder,
        complete_model=complete_model,
        architecture={
            "smoke_memory_encoder": "temporal_mlp",
            "history_input_dim": HISTORY_FEATURE_DIM,
            "memory_hidden_dim": 64,
            "hazard_embedding_dim": 32,
            "hazard_query_dim": 64,
            "phase10_query_fusion_policy": "projected_sum",
            "node_state_dim": 64,
            "message_passing_path": "disabled_passthrough",
            "readout": "bounded_regression",
        },
    )
    bundle.to(device=device, dtype=dtype)
    bundle.train(True)
    return bundle


def validate_all_adapter_variants(
    adapter: PresentPredictionV0Adapter,
    modules: RuntimeModuleBundle,
    *,
    graph_indices: tuple[int, ...],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for variant in RELATION_VARIANTS:
        inputs = adapter.build_complete_model_inputs(
            graph_indices,
            relation_variant=variant,
            hazard_embedding=modules.hazard_embedding,
            hazard_query_encoder=modules.hazard_query_encoder,
            require_model_eligible=True,
            include_targets=True,
        )
        graph = inputs.source_graph
        results[variant] = {
            "validated": True,
            "graph_count": graph.batch_size,
            "node_count": graph.num_nodes,
            "edge_count": graph.num_edges,
            "relation_names": list(
                inputs.compiled_relation_registry.relation_names
            ),
            "node_feature_shape": list(graph.node_features.shape),
            "history_shape": list(inputs.source_history.history.shape),
            "target_shape": list(graph.targets.shape),
            "hazard_query_shape": list(inputs.source_hazard_query.query.shape),
            "external_node_ids_unique": (
                len(graph.external_node_ids) == len(set(graph.external_node_ids))
            ),
        }
    return results


def run_complete_model_smoke(
    adapter: PresentPredictionV0Adapter,
    modules: RuntimeModuleBundle,
    *,
    graph_index: int,
    learning_rate: float,
) -> dict[str, Any]:
    inputs = adapter.build_complete_model_inputs(
        (graph_index,),
        relation_variant="no_edge",
        hazard_embedding=modules.hazard_embedding,
        hazard_query_encoder=modules.hazard_query_encoder,
        require_model_eligible=True,
        include_targets=True,
    )
    schemas = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.schemas"
    )
    RunMetadata = getattr(schemas, "RunMetadata")
    graph = inputs.source_graph
    config_hash = _fingerprint(
        {
            "stage": "03b",
            "script_version": SCRIPT_VERSION,
            "architecture": dict(modules.architecture),
            "relation_variant": "no_edge",
        }
    )
    run_metadata = RunMetadata(
        checkpoint_id="stage03b-untrained-smoke",
        run_id=f"stage03b-graph-{graph_index}",
        experiment_name=EXPERIMENT_NAME,
        random_seed=20260710,
        dataset_version=graph.metadata.dataset_version,
        graph_version=graph.metadata.graph_version,
        config_hash=config_hash,
    )

    parameters = [parameter for parameter in modules.parameters() if parameter.requires_grad]
    if not parameters:
        raise Stage03bError("Runtime smoke model contains no trainable parameters.")
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    optimizer.zero_grad(set_to_none=True)

    output = modules.complete_model(
        inputs,
        run_metadata=run_metadata,
        require_current_contract_versions=False,
    )
    prediction = output.prediction_mean
    target = graph.targets
    mask = graph.target_mask
    if target is None or mask is None:
        raise Stage03bError("Smoke batch unexpectedly has no targets.")
    if tuple(prediction.shape) != tuple(target.shape):
        raise Stage03bError(
            f"Prediction shape {tuple(prediction.shape)} differs from target "
            f"shape {tuple(target.shape)}."
        )
    if not bool(torch.isfinite(prediction).all().item()):
        raise Stage03bError("Complete-model prediction contains NaN or infinity.")
    selected_prediction = prediction[mask]
    selected_target = target[mask]
    if selected_prediction.numel() == 0:
        raise Stage03bError("Smoke batch contains no supervised target entries.")
    loss = torch.mean((selected_prediction - selected_target) ** 2)
    if not bool(torch.isfinite(loss).item()):
        raise Stage03bError("Smoke loss is not finite.")
    loss.backward()

    gradient_summaries = {
        "hazard_embedding": _gradient_summary(modules.hazard_embedding),
        "hazard_query_encoder": _gradient_summary(modules.hazard_query_encoder),
        "complete_model": _gradient_summary(modules.complete_model),
    }
    for name, summary in gradient_summaries.items():
        if summary["parameter_tensors_with_gradient"] == 0:
            raise Stage03bError(f"{name} received no gradients in the smoke test.")
        if (
            summary["parameter_tensors_with_finite_gradient"]
            != summary["parameter_tensors_with_gradient"]
        ):
            raise Stage03bError(f"{name} received a nonfinite gradient.")
        if summary["parameter_tensors_with_nonzero_gradient"] == 0:
            raise Stage03bError(f"{name} received only zero gradients.")

    before = [parameter.detach().clone() for parameter in parameters]
    optimizer.step()
    changed = sum(
        int(not torch.equal(old, new.detach()))
        for old, new in zip(before, parameters, strict=True)
    )
    if changed == 0:
        raise Stage03bError("Optimizer step did not change any trainable parameter.")

    return {
        "status": "PASS",
        "graph_index": graph_index,
        "target_period_month": str(
            adapter.graph_index.loc[graph_index, "target_period_month"]
        ),
        "node_count": graph.num_nodes,
        "edge_count": graph.num_edges,
        "prediction_shape": list(prediction.shape),
        "prediction_min": float(prediction.detach().min().item()),
        "prediction_max": float(prediction.detach().max().item()),
        "prediction_mean": float(prediction.detach().mean().item()),
        "target_mean": float(selected_target.detach().mean().item()),
        "mse_loss": float(loss.detach().item()),
        "gradient_summaries": gradient_summaries,
        "trainable_parameter_tensors_changed_by_optimizer": changed,
        "runtime_modules": {
            "hazard_embedding": _module_signature_payload(
                modules.hazard_embedding
            ),
            "hazard_query_encoder": _module_signature_payload(
                modules.hazard_query_encoder
            ),
            "complete_model": _module_signature_payload(modules.complete_model),
        },
    }


def capability_recommendation() -> dict[str, Any]:
    constants = importlib.import_module(
        "urban_resilience_models.v2_hazard_conditioned_functional_ugnn.constants"
    )
    return {
        "schema_version": "1.0",
        "status": "RECOMMENDATION_ONLY_NOT_APPLIED",
        "reason": (
            "Stage 03b validates the real adapter and all three materialized "
            "relation contracts. Functional-stack execution remains a separate "
            "controlled model patch and test boundary."
        ),
        "current_declarations": {
            "V2_0_IMPLEMENTED_HAZARD_NAMES": list(
                getattr(constants, "V2_0_IMPLEMENTED_HAZARD_NAMES", ())
            ),
            "V2_0_IMPLEMENTED_RELATION_NAMES": list(
                getattr(constants, "V2_0_IMPLEMENTED_RELATION_NAMES", ())
            ),
            "V2_0_IMPLEMENTED_HAZARD_CONDITIONING_MODES": list(
                getattr(
                    constants,
                    "V2_0_IMPLEMENTED_HAZARD_CONDITIONING_MODES",
                    (),
                )
            ),
        },
        "validated_data_contracts": {
            "hazard": [HAZARD_NAME],
            "relations": [
                "random_placebo",
                "centroid_knn",
                "spatial_adjacency",
            ],
            "topology_mode": ["no_edge"],
        },
        "next_model_patch_after_stage03b": {
            "activate_only_after_functional_stack_smoke": [
                "random_placebo",
                "centroid_knn",
                "spatial_adjacency",
            ],
            "hazard_path": HAZARD_NAME,
            "training_readiness_work": [
                "relation-enabled FunctionalMessagePassingStack builder",
                "controlled capability declaration update",
                "relation ablation parity test",
                "training wrapper and DataLoader",
            ],
        },
    }


def install_adapter_module(repo_root: Path, destination_relative: Path) -> Path:
    destination = (repo_root / destination_relative).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    init_path = destination.parent / "__init__.py"
    if not init_path.exists():
        init_path.write_text(
            '"""Real-data adapters for the V2 hazard-conditioned functional UGNN."""\n',
            encoding="utf-8",
        )
    source = Path(__file__).resolve()
    temporary = destination.with_name(destination.name + ".stage03b-tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)
    return destination


def build_archive(source_root: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_name(archive_path.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    with tarfile.open(temporary, "w:gz") as archive:
        archive.add(source_root, arcname=source_root.name)
    os.replace(temporary, archive_path)


def _build_report(audit: Mapping[str, Any]) -> str:
    variant_lines = []
    for name, record in audit["adapter_validation"]["variants"].items():
        variant_lines.append(
            f"- `{name}`: {record['graph_count']} graphs, "
            f"{record['node_count']} nodes, {record['edge_count']} edges"
        )
    smoke = audit["complete_model_smoke"]
    return "\n".join(
        [
            "# Stage 03b runtime-adapter report",
            "",
            f"Status: **{audit['status']}**",
            "",
            "## Adapter contracts",
            "",
            *variant_lines,
            "",
            "## Complete-model smoke",
            "",
            f"- graph index: `{smoke['graph_index']}`",
            f"- target month: `{smoke['target_period_month']}`",
            f"- prediction shape: `{smoke['prediction_shape']}`",
            f"- finite MSE loss: `{smoke['mse_loss']:.8f}`",
            "- backward propagation: PASS",
            "- optimizer step: PASS",
            "",
            "The complete-model smoke intentionally uses the no-edge disabled "
            "message-passing control. All three relation variants are converted "
            "to and validated as live `CompleteModelInputs`; relation-enabled "
            "stack execution is the next controlled model patch.",
            "",
        ]
    )


def run_stage03b(args: argparse.Namespace) -> tuple[Path, Path, dict[str, Any]]:
    repo_root = _resolve_repo_root(args.repo_root)
    _ensure_repo_importable(repo_root)

    stage03_root = (
        args.stage03_root
        if args.stage03_root.is_absolute()
        else repo_root / args.stage03_root
    ).resolve()
    output_root = (
        args.output_root
        if args.output_root.is_absolute()
        else repo_root / args.output_root
    ).resolve()
    archive_path = (
        args.archive
        if args.archive.is_absolute()
        else repo_root / args.archive
    ).resolve()

    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    adapter = PresentPredictionV0Adapter(
        stage03_root,
        device=device,
        dtype=dtype,
        verify_hashes=not args.skip_hash_verification,
    )
    modules = build_runtime_modules(
        device=device,
        dtype=dtype,
        random_seed=args.random_seed,
    )

    training_indices = adapter.default_training_graph_indices
    if not training_indices:
        raise Stage03bError("No default training graph is available.")
    smoke_graph_index = (
        args.smoke_graph_index
        if args.smoke_graph_index is not None
        else training_indices[0]
    )
    schema_graph_indices = tuple(training_indices[: args.schema_batch_graphs])

    adapter_validation = validate_all_adapter_variants(
        adapter,
        modules,
        graph_indices=schema_graph_indices,
    )
    smoke_result = run_complete_model_smoke(
        adapter,
        modules,
        graph_index=smoke_graph_index,
        learning_rate=args.learning_rate,
    )

    audit: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": {
            "name": Path(__file__).name,
            "canonical_name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "sha256": _sha256_file(Path(__file__).resolve()),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "source": {
            "stage03_root": str(stage03_root),
            "profile": STAGE03_PROFILE,
            "stage03_audit_sha256": _sha256_file(
                stage03_root / "metadata/training_input_audit.json"
            ),
            "stage03_manifest_sha256": _sha256_file(
                stage03_root / "metadata/dataset_manifest.json"
            ),
            "stage03_fingerprint": adapter.stage03_fingerprint,
            "hashes_verified": not args.skip_hash_verification,
        },
        "runtime": {
            "device": str(device),
            "dtype": str(dtype),
            "random_seed": args.random_seed,
            "schema_batch_graph_indices": list(schema_graph_indices),
            "smoke_graph_index": smoke_graph_index,
            "architecture": dict(modules.architecture),
        },
        "adapter_validation": {
            "status": "PASS",
            "variants": adapter_validation,
            "all_graph_history_alignments_valid": True,
            "all_hazard_id_alignments_valid": True,
            "all_relation_indices_valid": True,
        },
        "complete_model_smoke": smoke_result,
        "capability_activation": capability_recommendation(),
        "scientific_scope": {
            "hazard": HAZARD_NAME,
            "stable_hazard_id": STABLE_HAZARD_ID,
            "target": TARGET_NAME,
            "target_horizon": TARGET_HORIZON,
            "interpretation": (
                "next-month municipal water/drainage reporting burden proxy; "
                "not direct physical flood occurrence"
            ),
        },
    }

    parent = output_root.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.stage03b-building-",
            dir=parent,
        )
    )
    try:
        metadata_dir = staging / "metadata"
        source_dir = staging / "source"
        metadata_dir.mkdir(parents=True, exist_ok=True)
        source_dir.mkdir(parents=True, exist_ok=True)
        source_copy = source_dir / "present_prediction_v0_adapter.py"
        shutil.copyfile(Path(__file__).resolve(), source_copy)
        _write_json(
            metadata_dir / "capability_activation_recommendation.json",
            audit["capability_activation"],
        )
        _write_json(metadata_dir / "runtime_adapter_audit.json", audit)
        (metadata_dir / "runtime_adapter_report.md").write_text(
            _build_report(audit), encoding="utf-8"
        )

        output_records = {}
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                relative = path.relative_to(staging).as_posix()
                # The audit cannot contain a stable hash of itself. Record all
                # other Stage 03b artifacts and treat the audit as the
                # authoritative manifest that carries those records.
                if relative == "metadata/runtime_adapter_audit.json":
                    continue
                output_records[relative] = {
                    "relative_path": relative,
                    "sha256": _sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
        audit["outputs"] = output_records
        _write_json(metadata_dir / "runtime_adapter_audit.json", audit)
        _atomic_replace_directory(staging, output_root)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    # Recompute the final audit record after its content gained the outputs map.
    final_audit_path = output_root / "metadata/runtime_adapter_audit.json"
    audit = _read_json(final_audit_path)

    installed_module: Path | None = None
    if not args.no_install_adapter_module:
        installed_module = install_adapter_module(
            repo_root,
            args.package_module,
        )
        audit["installed_adapter_module"] = {
            "path": str(installed_module.relative_to(repo_root)),
            "sha256": _sha256_file(installed_module),
        }
        _write_json(final_audit_path, audit)

    build_archive(output_root, archive_path)
    return output_root, archive_path, audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and validate the Stage 03b live V2 runtime adapter, then run "
            "one real complete-model forward/backward optimizer smoke test."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--stage03-root", type=Path, default=DEFAULT_STAGE03_ROOT
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--package-module", type=Path, default=DEFAULT_PACKAGE_MODULE
    )
    parser.add_argument("--no-install-adapter-module", action="store_true")
    parser.add_argument("--skip-hash-verification", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype", choices=("float32", "float64"), default="float32"
    )
    parser.add_argument("--random-seed", type=int, default=20260710)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--smoke-graph-index", type=int, default=None)
    parser.add_argument("--schema-batch-graphs", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.schema_batch_graphs <= 0:
        print("FAIL: --schema-batch-graphs must be positive.", file=sys.stderr)
        return 2
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        print("FAIL: --learning-rate must be positive and finite.", file=sys.stderr)
        return 2

    try:
        output_root, archive_path, audit = run_stage03b(args)
    except Stage03bError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(
            f"FAIL: unexpected {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        traceback.print_exc()
        return 1

    variants = audit["adapter_validation"]["variants"]
    smoke = audit["complete_model_smoke"]
    print(
        "PASS: built the Stage 03b live V2 adapter; validated "
        f"{len(variants)} topology variants and completed one real "
        "forward/backward optimizer step."
    )
    print(
        "Packed schema smoke: "
        f"{next(iter(variants.values()))['graph_count']} graphs x "
        f"{NODE_COUNT_PER_GRAPH} tracts"
    )
    print(
        "Complete-model smoke: "
        f"graph {smoke['graph_index']} ({smoke['target_period_month']}), "
        f"loss={smoke['mse_loss']:.8f}"
    )
    print(f"Audit:   {output_root / 'metadata/runtime_adapter_audit.json'}")
    print(f"Archive: {archive_path}")
    if "installed_adapter_module" in audit:
        print(
            "Module:  "
            f"{audit['installed_adapter_module']['path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
