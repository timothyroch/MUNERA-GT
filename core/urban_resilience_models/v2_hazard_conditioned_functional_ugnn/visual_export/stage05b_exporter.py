"""Deterministic Stage 05b export primitives.

The module is deliberately export-only. It never performs optimization, model
training, dimensionality reduction, test evaluation, or source-array mutation.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping
import copy
import csv
import json
import os
import random
import shutil
import tempfile
import time
import io
import zipfile

import numpy as np
import torch
from torch.nn.utils.rnn import PackedSequence

ARCHITECTURE_CONFIG_HASH = "9a8a5b510323ed1d3d72d2c798ddbbece72c8f1a5112f920a40c50dcf1105f19"
LANDMARK_LABELS = ("epoch_0002", "epoch_0003", "epoch_0006", "epoch_0009", "best_safe")


@dataclass(frozen=True, slots=True)
class Stage05bExportConfig:
    schema_version: str = "1.0.0"
    architecture_config_hash: str = ARCHITECTURE_CONFIG_HASH
    graph_indices: tuple[int, ...] = (1, 2)
    tier1_every_epoch: bool = True
    tier2_landmarks: tuple[str, ...] = LANDMARK_LABELS
    projected_epoch_count: int = 10
    projected_graph_count: int = 53
    free_space_safety_factor: float = 1.25
    free_space_reserve_bytes: int = 1 << 30

    def validate(self) -> None:
        if self.architecture_config_hash != ARCHITECTURE_CONFIG_HASH:
            raise ValueError("Stage 05b architecture hash differs from Stage 05a.")
        if not self.graph_indices:
            raise ValueError("At least one graph index is required.")
        if self.projected_epoch_count <= 0 or self.projected_graph_count <= 0:
            raise ValueError("Projection cardinalities must be positive.")
        if self.free_space_safety_factor < 1.0:
            raise ValueError("free_space_safety_factor must be >= 1.")
        if self.free_space_reserve_bytes < 0:
            raise ValueError("free_space_reserve_bytes must be nonnegative.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "architecture_config_hash": self.architecture_config_hash,
            "graph_indices": list(self.graph_indices),
            "tier1_every_epoch": self.tier1_every_epoch,
            "tier2_landmarks": list(self.tier2_landmarks),
            "projected_epoch_count": self.projected_epoch_count,
            "projected_graph_count": self.projected_graph_count,
            "free_space_safety_factor": self.free_space_safety_factor,
            "free_space_reserve_bytes": self.free_space_reserve_bytes,
        }


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_fingerprint(value: torch.Tensor) -> str:
    detached = value.detach().cpu().contiguous()
    digest = sha256()
    digest.update(str(detached.dtype).encode())
    digest.update(canonical_json(list(detached.shape)).encode())
    digest.update(detached.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def tree_fingerprint(value: Any) -> str:
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {}
    flatten_tensor_tree("root", value, arrays, metadata)
    digest = sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(arrays[key])
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(canonical_json(list(array.shape)).encode())
        digest.update(array.tobytes())
    digest.update(canonical_json(metadata).encode())
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    return value.replace("/", "_").replace(".", "__").replace(" ", "_")


def flatten_tensor_tree(prefix: str, value: Any, arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
    key = _safe_name(prefix)
    if isinstance(value, torch.Tensor):
        arrays[key] = value.detach().cpu().contiguous().numpy()
        return
    if isinstance(value, PackedSequence):
        flatten_tensor_tree(f"{prefix}.data", value.data, arrays, metadata)
        flatten_tensor_tree(f"{prefix}.batch_sizes", value.batch_sizes, arrays, metadata)
        if value.sorted_indices is not None:
            flatten_tensor_tree(f"{prefix}.sorted_indices", value.sorted_indices, arrays, metadata)
        if value.unsorted_indices is not None:
            flatten_tensor_tree(f"{prefix}.unsorted_indices", value.unsorted_indices, arrays, metadata)
        metadata[key] = {"type": "PackedSequence"}
        return
    if is_dataclass(value) and not isinstance(value, type):
        metadata[key] = {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
        for field in fields(value):
            flatten_tensor_tree(f"{prefix}.{field.name}", getattr(value, field.name), arrays, metadata)
        return
    if isinstance(value, Mapping):
        metadata[key] = {"type": "mapping", "keys": [str(k) for k in value.keys()]}
        for child_key, child in value.items():
            flatten_tensor_tree(f"{prefix}.{child_key}", child, arrays, metadata)
        return
    if isinstance(value, (tuple, list)):
        metadata[key] = {"type": type(value).__name__, "length": len(value)}
        for index, child in enumerate(value):
            flatten_tensor_tree(f"{prefix}.{index}", child, arrays, metadata)
        return
    if value is None or isinstance(value, (str, int, float, bool)):
        metadata[key] = value
        return
    metadata[key] = {"type": f"{type(value).__module__}.{type(value).__qualname__}", "repr": repr(value)[:500]}




def compact_capture(capture_name: str, output: Any) -> Any:
    """Return only scientifically meaningful tensor payloads."""
    if isinstance(output, (torch.Tensor, PackedSequence)):
        return output
    if capture_name == "ordered_gru_hidden_sequence":
        return output
    field_preferences = {
        "base_temporal_sequence_output": ("encoded_sequence", "sequence_encoding", "values"),
        "base_pooled_urban_memory": ("pooled_memory",),
        "hazard_memory_cross_attention_output": ("retrieved_memory", "output", "values"),
        "pre_message_node_state": ("fused_state",),
        "relation_specific_transformed_edge_states": ("transformed_source_state",),
        "aggregated_messages": ("node_aggregate", "incoming_edge_count"),
        "post_message_node_state": ("output_state",),
    }
    names = field_preferences.get(capture_name, ())
    selected: dict[str, Any] = {}
    for name in names:
        if hasattr(output, name):
            selected[name] = getattr(output, name)
    if selected:
        return selected
    if isinstance(output, (tuple, list)):
        return output
    if is_dataclass(output) and not isinstance(output, type):
        shallow: dict[str, Any] = {}
        for field in fields(output):
            value = getattr(output, field.name)
            if isinstance(value, (torch.Tensor, PackedSequence)):
                shallow[field.name] = value
            elif isinstance(value, Mapping) and all(isinstance(child, torch.Tensor) for child in value.values()):
                shallow[field.name] = dict(value)
        if shallow:
            return shallow
    raise TypeError(f"Capture {capture_name!r} produced unsupported output type {type(output)!r}.")

def resolve_dotted(root: Any, path: str) -> Any:
    current = root
    for token in path.split("."):
        if isinstance(current, Mapping):
            current = current[token]
        elif token.isdigit() and isinstance(current, (tuple, list)):
            current = current[int(token)]
        else:
            current = getattr(current, token)
    return current


class HookCaptureSession:
    def __init__(self, modules: Mapping[str, torch.nn.Module], hook_registry: Iterable[Mapping[str, Any]]) -> None:
        self.modules = dict(modules)
        self.registry = [dict(row) for row in hook_registry]
        self.outputs: dict[str, Any] = {}
        self.executed: dict[str, int] = {}
        self._handles: list[Any] = []

    def __enter__(self) -> "HookCaptureSession":
        for row in self.registry:
            if not row.get("available") or row.get("capture_kind") != "module_output":
                continue
            path = str(row["module_path"])
            if path not in self.modules:
                raise KeyError(f"Frozen hook path is absent: {path}")
            name = str(row["capture_name"])
            def callback(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any, *, capture_name: str = name) -> None:
                self.outputs[capture_name] = compact_capture(capture_name, output)
                self.executed[capture_name] = self.executed.get(capture_name, 0) + 1
            self._handles.append(self.modules[path].register_forward_hook(callback))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def named_module_map(bundle: Any) -> dict[str, torch.nn.Module]:
    result: dict[str, torch.nn.Module] = {}
    for root_name, module in bundle.state_modules().items():
        result[root_name] = module
        for name, child in module.named_modules():
            result[f"{root_name}.{name}" if name else root_name] = child
    return result


def snapshot_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": copy.deepcopy(np.random.get_state()),
        "torch_cpu": torch.random.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def rng_states_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    if left["python"] != right["python"]:
        return False
    ln, rn = left["numpy"], right["numpy"]
    if ln[0] != rn[0] or not np.array_equal(ln[1], rn[1]) or ln[2:] != rn[2:]:
        return False
    if not torch.equal(left["torch_cpu"], right["torch_cpu"]):
        return False
    return len(left["torch_cuda"]) == len(right["torch_cuda"]) and all(torch.equal(a, b) for a, b in zip(left["torch_cuda"], right["torch_cuda"]))


@contextmanager
def preserve_rng_state() -> Iterable[None]:
    state = snapshot_rng_state()
    try:
        yield
    finally:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.random.set_rng_state(state["torch_cpu"])
        if torch.cuda.is_available() and state["torch_cuda"]:
            torch.cuda.set_rng_state_all(state["torch_cuda"])


def snapshot_gradients(bundle: Any) -> dict[str, torch.Tensor | None]:
    output: dict[str, torch.Tensor | None] = {}
    for root, module in bundle.state_modules().items():
        for name, parameter in module.named_parameters():
            key = f"{root}.{name}"
            output[key] = None if parameter.grad is None else parameter.grad.detach().cpu().clone()
    return output


def gradients_equal(left: Mapping[str, torch.Tensor | None], right: Mapping[str, torch.Tensor | None]) -> bool:
    if left.keys() != right.keys():
        return False
    for key in left:
        a, b = left[key], right[key]
        if a is None or b is None:
            if a is not None or b is not None:
                return False
        elif not torch.equal(a, b):
            return False
    return True


def snapshot_parameters(bundle: Any) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for root, module in bundle.state_modules().items():
        for name, value in module.state_dict().items():
            output[f"{root}.{name}"] = value.detach().cpu().clone()
    return output


def parameter_states_equal(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def rank_descending(values: torch.Tensor, node_batch_index: torch.Tensor, graph_count: int) -> torch.Tensor:
    ranks = torch.empty(values.shape[0], dtype=torch.long, device=values.device)
    flattened = values.reshape(-1)
    for graph_index in range(graph_count):
        rows = torch.nonzero(node_batch_index == graph_index, as_tuple=False).flatten()
        order = torch.argsort(flattened[rows], descending=True, stable=True)
        ranks[rows[order]] = torch.arange(1, rows.numel() + 1, device=values.device)
    return ranks


def node_time_rows(run: Any, source_inputs: Any, graph_indices: tuple[int, ...]) -> list[dict[str, Any]]:
    graph = source_inputs.source_graph
    prediction = run.public_output.prediction_mean.detach().cpu().reshape(-1)
    ranking = run.factorized_result.ranking_score.detach().cpu().reshape(-1)
    base_prediction = run.base_run.public_output.prediction_mean.detach().cpu().reshape(-1)
    tract = run.factorized_result.predicted_tract_score.detach().cpu().reshape(-1)
    month = run.factorized_result.predicted_month_level.detach().cpu().reshape(-1)
    node_batch = graph.node_batch_index.detach().cpu()
    ranks = rank_descending(ranking, node_batch, source_inputs.graph_count).cpu()
    targets = None if graph.targets is None else graph.targets.detach().cpu().reshape(-1)
    target_mask = None if graph.target_mask is None else graph.target_mask.detach().cpu().reshape(-1)
    origins = tuple(str(value) for value in graph.temporal.origin_time)
    rows: list[dict[str, Any]] = []
    for node_index, external_id in enumerate(graph.external_node_ids):
        local_graph = int(node_batch[node_index])
        target_valid = bool(target_mask[node_index]) if target_mask is not None else False
        target_value = float(targets[node_index]) if targets is not None and target_valid else None
        pred = float(prediction[node_index])
        rows.append({
            "global_graph_index": int(graph_indices[local_graph]),
            "packed_graph_index": local_graph,
            "origin_time": origins[local_graph],
            "packed_node_index": node_index,
            "external_node_id": str(external_id),
            "prediction": pred,
            "target": target_value,
            "target_observed": target_valid,
            "residual": None if target_value is None else pred - target_value,
            "ranking_score": float(ranking[node_index]),
            "descending_rank": int(ranks[node_index]),
            "base_prediction": float(base_prediction[node_index]),
            "predicted_month_level": float(month[local_graph]),
            "predicted_tract_score": float(tract[node_index]),
            "graph_delta_alpha": float(run.factorized_result.graph_delta_alpha.detach().cpu().item()),
        })
    return rows


def edge_identity_rows(source_inputs: Any, graph_indices: tuple[int, ...]) -> list[dict[str, Any]]:
    graph = source_inputs.source_graph
    edge_index = graph.edge_index.detach().cpu()
    relation_type = graph.edge_relation_type.detach().cpu()
    edge_batch = graph.edge_batch_index.detach().cpu()
    relation_names = tuple(source_inputs.compiled_relation_registry.relation_names)
    relation_ids = tuple(source_inputs.compiled_relation_registry.stable_relation_ids)
    rows: list[dict[str, Any]] = []
    external_edge_ids = getattr(graph, "external_edge_ids", None)
    for edge_row in range(int(edge_index.shape[1])):
        local_graph = int(edge_batch[edge_row])
        relation_index = int(relation_type[edge_row])
        source_row = int(edge_index[0, edge_row])
        target_row = int(edge_index[1, edge_row])
        rows.append({
            "edge_row": edge_row,
            "global_graph_index": int(graph_indices[local_graph]),
            "packed_graph_index": local_graph,
            "relation_index": relation_index,
            "relation_name": str(relation_names[relation_index]),
            "stable_relation_id": int(relation_ids[relation_index]),
            "source_packed_node_index": source_row,
            "target_packed_node_index": target_row,
            "source_external_node_id": str(graph.external_node_ids[source_row]),
            "target_external_node_id": str(graph.external_node_ids[target_row]),
            "external_edge_id": None if external_edge_ids is None else str(external_edge_ids[edge_row]),
        })
    return rows


def identity_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    return sha256("\n".join(canonical_json(dict(row)) for row in rows).encode()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write a byte-deterministic compressed NPZ archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for key, value in sorted(arrays.items()):
            buffer = io.BytesIO()
            np.save(buffer, np.ascontiguousarray(value), allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def directory_manifest(root: Path, *, exclude_manifest: bool = True) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if exclude_manifest and relative == "SHA256_MANIFEST.txt":
            continue
        result[relative] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    return result


def write_sha256_manifest(root: Path) -> None:
    records = directory_manifest(root)
    lines = [f"{record['sha256']}  {relative}" for relative, record in sorted(records.items())]
    (root / "SHA256_MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_sha256_manifest(root: Path) -> bool:
    manifest = root / "SHA256_MANIFEST.txt"
    if not manifest.is_file():
        return False
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            return False
    return True


def publish_idempotent(staging: Path, destination: Path) -> str:
    write_sha256_manifest(staging)
    if destination.exists():
        if not verify_sha256_manifest(destination):
            raise RuntimeError(f"Existing export manifest is invalid: {destination}")
        if directory_manifest(staging) != directory_manifest(destination):
            raise RuntimeError(f"Existing export differs from deterministic replay: {destination}")
        shutil.rmtree(staging)
        return "resumed_noop"
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, destination)
    return "created"




def verify_resume_noop(destination: Path) -> str:
    """Validate an existing export without rewriting any byte or timestamp."""
    if not destination.is_dir():
        raise FileNotFoundError(f"Export does not exist: {destination}")
    if not verify_sha256_manifest(destination):
        raise RuntimeError(f"Existing export manifest is invalid: {destination}")
    return "resumed_noop"

def make_staging(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging.", dir=destination.parent))


def free_space_gate(path: Path, required_payload_bytes: int, *, safety_factor: float, reserve_bytes: int) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    required = int(np.ceil(required_payload_bytes * safety_factor)) + int(reserve_bytes)
    passed = usage.free >= required
    record = {
        "path": str(path.resolve()),
        "payload_bytes": int(required_payload_bytes),
        "safety_factor": float(safety_factor),
        "reserve_bytes": int(reserve_bytes),
        "required_free_bytes": required,
        "observed_free_bytes": int(usage.free),
        "passed": bool(passed),
    }
    if not passed:
        raise RuntimeError(f"Fail-closed free-space gate rejected export: required={required}, free={usage.free}")
    return record


def capture_export_forward(bundle: Any, source_inputs: Any, run_metadata: Any, hook_registry: list[dict[str, Any]]) -> tuple[Any, dict[str, Any], dict[str, int], float]:
    modules = named_module_map(bundle)
    started = time.perf_counter()
    with preserve_rng_state(), torch.no_grad(), HookCaptureSession(modules, hook_registry) as session:
        run = bundle.complete_model.forward_with_run(source_inputs, run_metadata=run_metadata)
    elapsed = time.perf_counter() - started
    for row in hook_registry:
        if row.get("available") and row.get("required") and row.get("capture_kind") == "module_output":
            if session.executed.get(str(row["capture_name"]), 0) <= 0:
                raise RuntimeError(f"Required hook did not execute: {row['capture_name']}")
    return run, session.outputs, session.executed, elapsed


def tier1_payload(run: Any, source_inputs: Any, graph_indices: tuple[int, ...]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = node_time_rows(run, source_inputs, graph_indices)
    edges = edge_identity_rows(source_inputs, graph_indices)
    edge_summary: list[dict[str, Any]] = []
    for relation_name in source_inputs.compiled_relation_registry.relation_names:
        selected = [row for row in edges if row["relation_name"] == relation_name]
        edge_summary.append({"relation_name": relation_name, "edge_count": len(selected), "identity_sha256": identity_hash(selected)})
    contract = {
        "schema_version": "1.0.0",
        "row_count": len(rows),
        "columns": list(rows[0].keys()),
        "node_time_identity_sha256": identity_hash([{k: row[k] for k in ("global_graph_index", "origin_time", "external_node_id")} for row in rows]),
        "prediction_schema": {
            "prediction": "float32 node-level nonnegative count",
            "residual": "prediction-target when target_observed",
            "ranking_score": "node-level latent score; higher is riskier",
            "descending_rank": "stable rank within graph; 1 is highest risk",
            "base_prediction": "base UGNN readout before specialist correction",
            "predicted_month_level": "graph-level log-count component repeated by node",
            "predicted_tract_score": "node-level centered tract component",
        },
        "edge_identity_summary": edge_summary,
    }
    return rows, contract


def tier2_payload(run: Any, captures: Mapping[str, Any], source_inputs: Any, graph_indices: tuple[int, ...]) -> tuple[dict[str, np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {"schema_version": "1.0.0", "captures": {}}
    for name, value in sorted(captures.items()):
        local_metadata: dict[str, Any] = {}
        before = set(arrays)
        flatten_tensor_tree(f"capture.{name}", value, arrays, local_metadata)
        metadata["captures"][name] = {"array_keys": sorted(set(arrays) - before), "metadata": local_metadata, "fingerprint": tree_fingerprint(value)}
    run_fields = {
        "graph_candidate_state": run.base_run.message_passing_run.final_node_state,
        "mixed_graph_state": run.mixed_graph_state,
        "final_pre_head_representation": run.factorized_result.fused_node_state,
        "prediction": run.public_output.prediction_mean,
        "ranking_score": run.factorized_result.ranking_score,
        "predicted_month_level": run.factorized_result.predicted_month_level,
        "predicted_tract_score": run.factorized_result.predicted_tract_score,
        "autoregressive_features": run.autoregressive_features,
        "autoregressive_state": run.autoregressive_state,
        "ordered_pooled_state": run.ordered_state,
    }
    for name, value in run_fields.items():
        flatten_tensor_tree(f"run.{name}", value, arrays, metadata)
    edge_rows = edge_identity_rows(source_inputs, graph_indices)
    relation_type = source_inputs.source_graph.edge_relation_type.detach().cpu().numpy()
    transformed_keys = [key for key in arrays if "relation_specific_transformed_edge_states" in key]
    preferred = [key for key in transformed_keys if key.endswith("transformed_source_state")]
    if len(preferred) == 1:
        transformed_key = preferred[0]
    elif len(transformed_keys) == 1:
        transformed_key = transformed_keys[0]
    else:
        raise RuntimeError(f"Expected one transformed edge-state tensor, observed {transformed_keys}")
    transformed = arrays[transformed_key]
    relation_manifest: list[dict[str, Any]] = []
    for relation_index, (relation_name, relation_id) in enumerate(zip(source_inputs.compiled_relation_registry.relation_names, source_inputs.compiled_relation_registry.stable_relation_ids)):
        mask = relation_type == relation_index
        key = f"relation.{relation_name}.transformed_edge_state"
        arrays[key] = transformed[mask]
        relation_manifest.append({
            "relation_name": str(relation_name),
            "stable_relation_id": int(relation_id),
            "edge_count": int(mask.sum()),
            "trace_array_key": key,
            "trace_shape": list(arrays[key].shape),
            "edge_identity_sha256": identity_hash([row for row in edge_rows if row["relation_index"] == relation_index]),
        })
    metadata["relation_traces"] = relation_manifest
    metadata["array_contracts"] = {key: {"shape": list(value.shape), "dtype": str(value.dtype), "finite": bool(np.isfinite(value).all()) if np.issubdtype(value.dtype, np.floating) else True} for key, value in arrays.items()}
    return arrays, metadata, edge_rows


def write_tier1_export(destination: Path, run: Any, source_inputs: Any, graph_indices: tuple[int, ...], *, export_id: str) -> tuple[str, dict[str, Any]]:
    staging = make_staging(destination)
    rows, contract = tier1_payload(run, source_inputs, graph_indices)
    write_csv(staging / "predictions.csv", rows)
    write_json(staging / "tier1_contract.json", {**contract, "export_id": export_id, "architecture_config_hash": ARCHITECTURE_CONFIG_HASH})
    status = publish_idempotent(staging, destination)
    return status, {"bytes": sum(p.stat().st_size for p in destination.rglob("*") if p.is_file()), "manifest": directory_manifest(destination), "contract": contract}


def write_tier2_export(destination: Path, run: Any, captures: Mapping[str, Any], source_inputs: Any, graph_indices: tuple[int, ...], *, export_id: str) -> tuple[str, dict[str, Any]]:
    staging = make_staging(destination)
    arrays, metadata, edge_rows = tier2_payload(run, captures, source_inputs, graph_indices)
    write_npz(staging / "representations_and_relation_traces.npz", arrays)
    write_json(staging / "tier2_contract.json", {**metadata, "export_id": export_id, "architecture_config_hash": ARCHITECTURE_CONFIG_HASH})
    write_csv(staging / "edge_identity.csv", edge_rows)
    status = publish_idempotent(staging, destination)
    return status, {"bytes": sum(p.stat().st_size for p in destination.rglob("*") if p.is_file()), "manifest": directory_manifest(destination), "contract": metadata}


def write_checkpoint_geometry_replay(destination: Path, bundle: Any, *, config: Mapping[str, Any], graph_indices: tuple[int, ...], expected_prediction: torch.Tensor, source_identity: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    staging = make_staging(destination)
    state = {root: {name: value.detach().cpu() for name, value in module.state_dict().items()} for root, module in bundle.state_modules().items()}
    checkpoint_path = staging / "checkpoint_state.pt"
    torch.save(state, checkpoint_path)
    geometry_rows: list[dict[str, Any]] = []
    for root, module in bundle.state_modules().items():
        for name, parameter in module.named_parameters():
            geometry_rows.append({"parameter_name": f"{root}.{name}", "shape": list(parameter.shape), "dtype": str(parameter.dtype), "requires_grad": bool(parameter.requires_grad), "numel": int(parameter.numel())})
        for name, buffer in module.named_buffers():
            geometry_rows.append({"parameter_name": f"{root}.{name}", "shape": list(buffer.shape), "dtype": str(buffer.dtype), "requires_grad": False, "numel": int(buffer.numel()), "kind": "buffer"})
    write_json(staging / "checkpoint_geometry.json", {"schema_version": "1.0.0", "architecture_config_hash": ARCHITECTURE_CONFIG_HASH, "state_file": "checkpoint_state.pt", "state_sha256": sha256_file(checkpoint_path), "entries": geometry_rows})
    expected = expected_prediction.detach().cpu().numpy()
    write_npz(staging / "expected_replay_outputs.npz", {"prediction": expected})
    write_json(staging / "replay_contract.json", {"schema_version": "1.0.0", "architecture_config_hash": ARCHITECTURE_CONFIG_HASH, "graph_indices": list(graph_indices), "source_identity": dict(source_identity), "expected_prediction_sha256": sha256_file(staging / "expected_replay_outputs.npz"), "requires_test_loader": False})
    status = publish_idempotent(staging, destination)
    return status, {"bytes": sum(p.stat().st_size for p in destination.rglob("*") if p.is_file()), "manifest": directory_manifest(destination)}


def compare_optimizer_states(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    def equal(a: Any, b: Any) -> bool:
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            return torch.equal(a, b)
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b
    return equal(left, right)


__all__ = [
    "ARCHITECTURE_CONFIG_HASH", "LANDMARK_LABELS", "Stage05bExportConfig",
    "HookCaptureSession", "capture_export_forward", "compare_optimizer_states",
    "directory_manifest", "edge_identity_rows", "free_space_gate", "gradients_equal",
    "identity_hash", "named_module_map", "node_time_rows", "parameter_states_equal",
    "publish_idempotent", "rng_states_equal", "sha256_file", "snapshot_gradients",
    "snapshot_parameters", "snapshot_rng_state", "tier1_payload", "tier2_payload",
    "verify_sha256_manifest", "verify_resume_noop", "write_checkpoint_geometry_replay", "write_json",
    "write_sha256_manifest", "write_tier1_export", "write_tier2_export",
]
