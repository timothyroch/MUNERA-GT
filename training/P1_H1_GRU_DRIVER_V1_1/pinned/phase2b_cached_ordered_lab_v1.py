#!/usr/bin/env python3
"""
Phase 2B — exact cached ordered-specialist laboratory engineering + benchmark.

Scientific scope
----------------
This script is an implementation/preflight tool only. It does NOT select a
Transformer architecture, compute validation ranking metrics, access Phase-2
outer graphs, or touch the historical P1 test axis.

Estimand prepared for Phase 2C:
    identical frozen mature upstream/parallel P1 state
        -> fresh ordered encoder (GRU or Transformer)
        -> fresh identical complete FactorizedTemporalSpatialReadout
        -> prediction

Hard data firewall
------------------
Phase 2B/2C source construction is restricted to graph indices <= 31.
Any requested graph >= 32 raises BEFORE common.build_task_sources executes.
Graph >= 44 is additionally marked as violating the historical Paper-1 seal.

Benchmark-only suffixes
-----------------------
- GRU: exact incumbent OrderedTemporalEncoder configuration.
- T0: exact historical one-layer causal Transformer configuration.
- T2_BENCH_ONLY: representative two-layer causal forecast-token Transformer.
  It exists only to benchmark plausible improved-Transformer computational cost.
  This script never compares scientific performance across these suffixes.

The script depends on the already-completed/pinned P1 lineage used by the
tract-set preflight and reuses its exact F_cap reconstruction helper.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

SCRIPT_VERSION = "1.0.0"
SCHEMA_VERSION = "p1-phase2b-cached-ordered-lab-v1"

# Phase-2 firewall. Never relax inside this script.
PHASE2B_MAX_GRAPH = 31
PHASE2_OUTER_START = 32
P1_HISTORICAL_TEST_START = 44

TASKS = ("H1", "H2", "H3")
EXPECTED_ORIGINS = ("RO1_2024_JAN_APR", "RO2_2024_MAY_AUG")
EXPECTED_SEEDS = (101, 211)
EXPECTED_INNER_SPLITS = {
    "RO1_2024_JAN_APR": {
        "train": tuple(range(1, 24)),
        "development": tuple(range(24, 28)),
    },
    "RO2_2024_MAY_AUG": {
        "train": tuple(range(1, 28)),
        "development": tuple(range(28, 32)),
    },
}

EXPECTED_A_ARCH_SHA256 = (
    "9a8a5b510323ed1d3d72d2c798ddbbece72c8f1a5112f920a40c50dcf1105f19"
)
EXPECTED_FROZEN_CE_CONTRACT_SHA256 = (
    "b59e1f0c502ed8a904fc93f6b97b379104a0cf42afb903521c8fe793deef5ece"
)
EXPECTED_TRACT_PREFLIGHT09_SHA256 = (
    "2f508bd4baa32bb63ce8cf3c5059c0455e352954f3e0d0e4b3392c2ff3a4108a"
)
EXPECTED_COMMON_SHA256 = (
    "acc0384952c7c50fbeea6f02c8d184c383ee87534665bb3d1e089571d4df9dec"
)
EXPECTED_PREFLIGHT07_SHA256 = (
    "7ad004db55d4b52aad96ffe3aa9352fe42ca93d3b540aecef7be156c517db8c2"
)
EXPECTED_RUNNER07_SHA256 = (
    "c8d0b2e39cb0a78a28de60b4d22ccaaf4565cc3b6ebe993e0b0a2c97914d3d50"
)
EXPECTED_HYBRID_PREFLIGHT_SHA256 = (
    "deaa6c74bed9eab2bdd331e01fcb90d3a4aac41ed8088fdfe2b74e7785f18188"
)
EXPECTED_CANARY_PREFLIGHT_SHA256 = (
    "08b7729f164fad5fb86cd3e8778116413e9a04f5fe27f4ae68b612f966f14662"
)
EXPECTED_CANARY_RUNNER_SHA256 = (
    "18052240fa0fabb725c529950e946a25a63cc067a13358381f6ec491d779bba2"
)
EXPECTED_FACTORIAL_SHA256 = (
    "26712bd4ed39ecbb35da9f8fd5a3f7e0d3208f2d1e45c90936966143c553f8d3"
)
EXPECTED_ORDERED_SOURCE_SHA256 = (
    "41b4ffef2bc1d7dd41a63afd4ccccd53232609b9d90f3605818f3e07c8f1d695"
)
EXPECTED_FACTORIZED_SOURCE_SHA256 = (
    "b2cc8281b4308c18f3a9239ad57c7e3735381c6f067ee11d7a1ce26c457a46e1"
)

EXPECTED_HISTORY_WIDTH = 137
EXPECTED_SEQUENCE_LENGTH = 12
EXPECTED_ORDERED_DIM = 128
EXPECTED_GRAPH_DIM = 64
EXPECTED_AR_DIM = 64
EXPECTED_QUERY_DIM = 64
EXPECTED_GRU_PARAMETER_COUNT = 136_064
LEGACY_ORDERED_GROUP_COUNT = 118_400
EXPECTED_FACTORIZED_READOUT_PARAMETER_COUNT = 75_394
EXPECTED_T0_PARAMETER_COUNT = 169_472
EXPECTED_T2_BENCH_PARAMETER_COUNT = 302_080

BENCHMARK_WARMUP_STEPS = 20
BENCHMARK_TIMED_STEPS = 100
BENCHMARK_LR = 1.0e-3
BENCHMARK_WEIGHT_DECAY = 1.0e-2
BENCHMARK_CLIP_NORM = 1.0
BENCHMARK_EPOCHS = 10

MODEL_PACKAGE = "urban_resilience_models.v2_hazard_conditioned_functional_ugnn"
MEMORY_BASE = MODEL_PACKAGE + ".memory"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(str(tuple(x.shape)).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def canonical_hash(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def count_parameters(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters())


def named_parameter_audit(module: nn.Module) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "shape": list(parameter.shape),
            "numel": int(parameter.numel()),
            "dtype": str(parameter.dtype),
            "requires_grad": bool(parameter.requires_grad),
        }
        for name, parameter in module.named_parameters()
    ]


def clone_rng_state(device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": copy.deepcopy(np.random.get_state()),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if device.type == "cuda":
        out["torch_cuda"] = torch.cuda.get_rng_state(device).clone()
    return out


def restore_rng_state(state: Mapping[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def rng_fingerprint(state: Mapping[str, Any]) -> str:
    payload = {
        "python": repr(state["python"]),
        "numpy": repr(state["numpy"]),
        "torch_cpu": tensor_sha256(state["torch_cpu"]),
        "torch_cuda": None if "torch_cuda" not in state else tensor_sha256(state["torch_cuda"]),
    }
    return canonical_hash(payload)


def derived_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(x) for x in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


@contextlib.contextmanager
def isolated_seed(seed: int, device: torch.device):
    before = clone_rng_state(device)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    try:
        yield
    finally:
        restore_rng_state(before, device)


def configure_determinism(device: torch.device) -> dict[str, Any]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required by Phase 2B benchmark but unavailable.")
        torch.cuda.manual_seed_all(0)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


class FirewallViolation(RuntimeError):
    pass


class Phase2DataFirewall:
    """Guards the lowest source-construction helpers used by this lab."""

    def __init__(self, common: Any):
        self.common = common
        self.original_build_task_sources = common.build_task_sources
        self.original_batch_context = common.batch_context
        self.original_stack_release_rows = common.stack_release_rows
        self.access_log: list[dict[str, Any]] = []
        self.block_log: list[dict[str, Any]] = []
        self.underlying_build_calls = 0
        self.installed = False

    @staticmethod
    def validate_graphs(graph_indices: Sequence[int], *, operation: str) -> tuple[int, ...]:
        graphs = tuple(int(g) for g in graph_indices)
        if not graphs:
            raise FirewallViolation(f"{operation}: empty graph request")
        bad = tuple(g for g in graphs if g >= PHASE2_OUTER_START)
        if bad:
            seal = tuple(g for g in bad if g >= P1_HISTORICAL_TEST_START)
            detail = (
                f"{operation}: Phase-2B/2C graph firewall rejected {bad}; "
                f"permitted maximum is {PHASE2B_MAX_GRAPH}."
            )
            if seal:
                detail += f" Historical P1-sealed graphs present: {seal}."
            raise FirewallViolation(detail)
        if min(graphs) < 1:
            raise FirewallViolation(f"{operation}: graph indices must start at 1")
        return graphs

    def install(self) -> None:
        if self.installed:
            return
        guard = self

        build_signature = inspect.signature(guard.original_build_task_sources)

        def guarded_build_task_sources(*args: Any, **kwargs: Any):
            try:
                bound = build_signature.bind_partial(*args, **kwargs)
            except TypeError as exc:
                raise FirewallViolation(
                    f"Could not bind common.build_task_sources arguments before source construction: {exc}"
                ) from exc
            graphs = bound.arguments.get("graph_indices")
            if graphs is None:
                raise FirewallViolation(
                    "common.build_task_sources called without an explicit graph_indices argument; "
                    "Phase 2B refuses an unscoped source request."
                )
            try:
                checked = guard.validate_graphs(graphs, operation="build_task_sources")
            except FirewallViolation as exc:
                guard.block_log.append({"operation": "build_task_sources", "request": list(graphs), "reason": str(exc)})
                raise
            guard.access_log.append({"operation": "build_task_sources", "graphs": list(checked)})
            guard.underlying_build_calls += 1
            return guard.original_build_task_sources(*args, **kwargs)

        def guarded_batch_context(adapter: Any, graph_indices: Sequence[int], *args: Any, **kwargs: Any):
            try:
                checked = guard.validate_graphs(graph_indices, operation="batch_context")
            except FirewallViolation as exc:
                guard.block_log.append({"operation": "batch_context", "request": list(graph_indices), "reason": str(exc)})
                raise
            guard.access_log.append({"operation": "batch_context", "graphs": list(checked)})
            return guard.original_batch_context(adapter, graph_indices, *args, **kwargs)

        def guarded_stack_release_rows(helper: Any, array_mm: Any, graph_indices: Sequence[int], *args: Any, **kwargs: Any):
            try:
                checked = guard.validate_graphs(graph_indices, operation="stack_release_rows")
            except FirewallViolation as exc:
                guard.block_log.append({"operation": "stack_release_rows", "request": list(graph_indices), "reason": str(exc)})
                raise
            guard.access_log.append({"operation": "stack_release_rows", "graphs": list(checked)})
            return guard.original_stack_release_rows(helper, array_mm, graph_indices, *args, **kwargs)

        self.common.build_task_sources = guarded_build_task_sources
        self.common.batch_context = guarded_batch_context
        self.common.stack_release_rows = guarded_stack_release_rows
        self.installed = True

    def self_test(self) -> dict[str, Any]:
        before = self.underlying_build_calls
        blocked = {}
        for g in (32, 44):
            try:
                self.common.build_task_sources(graph_indices=(g,))
            except FirewallViolation as exc:
                blocked[str(g)] = str(exc)
            else:
                raise RuntimeError(f"Firewall failed to reject graph {g}.")
        after = self.underlying_build_calls
        if after != before:
            raise RuntimeError("Firewall rejection occurred after underlying source construction.")
        return {
            "status": "PASS",
            "phase2b_max_graph": PHASE2B_MAX_GRAPH,
            "phase2_outer_start": PHASE2_OUTER_START,
            "historical_p1_test_start": P1_HISTORICAL_TEST_START,
            "graph_32_rejected_before_underlying_build": True,
            "graph_44_rejected_before_underlying_build": True,
            "underlying_build_call_count_unchanged_during_negative_tests": True,
            "messages": blocked,
        }

    def uninstall(self) -> None:
        if self.installed:
            self.common.build_task_sources = self.original_build_task_sources
            self.common.batch_context = self.original_batch_context
            self.common.stack_release_rows = self.original_stack_release_rows
            self.installed = False


class FactorizedCapture:
    """Capture exact tensors entering the mature factorized readout."""

    def __init__(self, specialist: nn.Module):
        self.specialist = specialist
        self.fr = specialist.factorized_readout
        self.original = self.fr.forward
        self.last: dict[str, Any] | None = None
        self._pre_hook = None
        self._pending_fused: torch.Tensor | None = None

    def install(self) -> None:
        audit = self

        def pre_hook(_module: nn.Module, inputs: tuple[Any, ...]):
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise RuntimeError("tract_ranking_branch input signature changed")
            audit._pending_fused = inputs[0].detach().clone()

        self._pre_hook = self.fr.tract_ranking_branch.register_forward_pre_hook(pre_hook)

        def wrapped(this: nn.Module, *args: Any, **kwargs: Any):
            required_names = (
                "base_prediction", "graph_state", "ordered_state",
                "autoregressive_state", "hazard_query_state", "node_batch_index",
            )
            for name in required_names:
                if name not in kwargs or not isinstance(kwargs[name], torch.Tensor):
                    raise RuntimeError(f"factorized readout missing tensor kwarg {name}")
            expected = torch.cat(
                [
                    kwargs["graph_state"], kwargs["ordered_state"],
                    kwargs["autoregressive_state"], kwargs["hazard_query_state"],
                ],
                dim=-1,
            )
            audit._pending_fused = None
            result = audit.original(*args, **kwargs)
            if audit._pending_fused is None:
                raise RuntimeError("tract branch pre-hook did not fire")
            if not torch.equal(audit._pending_fused, expected):
                raise RuntimeError("native tract branch input != expected four-way concatenation")
            if not torch.equal(result.fused_node_state, expected):
                raise RuntimeError("FactorizedReadoutResult.fused_node_state mismatch")
            agg = kwargs.get("aggregation_mask")
            audit.last = {
                "base_prediction": kwargs["base_prediction"].detach().clone(),
                "graph_state": kwargs["graph_state"].detach().clone(),
                "ordered_state": kwargs["ordered_state"].detach().clone(),
                "autoregressive_state": kwargs["autoregressive_state"].detach().clone(),
                "hazard_query_state": kwargs["hazard_query_state"].detach().clone(),
                "node_batch_index": kwargs["node_batch_index"].detach().clone(),
                "aggregation_mask": None if agg is None else agg.detach().clone(),
                "graph_count": int(kwargs["graph_count"]),
                "fused_node": expected.detach().clone(),
                "result": result,
            }
            return result

        import types
        self.fr.forward = types.MethodType(wrapped, self.fr)

    def uninstall(self) -> None:
        self.fr.forward = self.original
        if self._pre_hook is not None:
            self._pre_hook.remove()
            self._pre_hook = None


def cache_common_path(cache_root: Path, origin: str, seed: int, graph: int) -> Path:
    return cache_root / f"{origin}__s{seed}" / f"graph_{graph:04d}" / "common.pt"


def cache_task_path(cache_root: Path, origin: str, seed: int, graph: int, task: str) -> Path:
    return cache_root / f"{origin}__s{seed}" / f"graph_{graph:04d}" / f"{task}.pt"


COMMON_TENSOR_FIELDS = (
    "history_values",
    "history_observed_mask",
    "history_timestep_mask",
    "autoregressive_state",
    "node_batch_index",
    "aggregation_mask",
)
TASK_TENSOR_FIELDS = (
    "base_prediction",
    "graph_state",
    "hazard_query_state",
    "target",
    "target_mask",
)


def atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), tmp)
    tmp.replace(path)


def save_and_verify_cache(path: Path, payload: Mapping[str, Any], tensor_fields: Sequence[str]) -> dict[str, Any]:
    before_rng = clone_rng_state(torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    atomic_torch_save(path, payload)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    after_rng = clone_rng_state(torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    # torch.save/load is not permitted to perturb the model RNG stream.
    if rng_fingerprint(before_rng) != rng_fingerprint(after_rng):
        raise RuntimeError(f"cache serialization mutated RNG state: {path}")
    for name in tensor_fields:
        a = payload[name].detach().cpu()
        b = loaded[name]
        if not torch.equal(a, b):
            raise RuntimeError(f"cache round-trip mismatch: {path}/{name}")
    if "external_node_ids" in payload and list(payload["external_node_ids"]) != list(loaded["external_node_ids"]):
        raise RuntimeError(f"cache node order round-trip mismatch: {path}")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "tensor_sha256": {name: tensor_sha256(payload[name]) for name in tensor_fields},
        "rng_isolation": True,
    }


def load_cache_pair(
    cache_root: Path,
    origin: str,
    seed: int,
    graph: int,
    task: str,
    device: torch.device,
) -> dict[str, Any]:
    common = torch.load(cache_common_path(cache_root, origin, seed, graph), map_location="cpu", weights_only=False)
    task_payload = torch.load(cache_task_path(cache_root, origin, seed, graph, task), map_location="cpu", weights_only=False)
    out = {**common, **task_payload}
    for name in (*COMMON_TENSOR_FIELDS, *TASK_TENSOR_FIELDS):
        out[name] = out[name].to(device)
    out["graph_count"] = 1
    return out


def combine_cached_graphs(
    cache_root: Path,
    origin: str,
    seed: int,
    graphs: Sequence[int],
    task: str,
    device: torch.device,
) -> dict[str, Any]:
    items = [load_cache_pair(cache_root, origin, seed, int(g), task, device=torch.device("cpu")) for g in graphs]
    out: dict[str, Any] = {}
    for name in (
        "history_values", "history_observed_mask", "history_timestep_mask",
        "base_prediction", "graph_state", "autoregressive_state",
        "hazard_query_state", "target", "target_mask", "aggregation_mask",
    ):
        out[name] = torch.cat([item[name] for item in items], dim=0).to(device)
    membership = []
    ext: list[str] = []
    for local_graph, item in enumerate(items):
        membership.append(torch.full((int(item["history_values"].shape[0]),), local_graph, dtype=torch.long))
        ext.extend(str(x) for x in item["external_node_ids"])
    out["node_batch_index"] = torch.cat(membership, dim=0).to(device)
    out["graph_count"] = len(items)
    out["external_node_ids"] = ext
    return out


class RepresentativeForecastTokenTransformer(nn.Module):
    """Two-layer causal forecast-token Transformer used ONLY for Phase-2B timing."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int = 128,
        max_sequence_length: int = 12,
        num_heads: int = 4,
        feedforward_dim: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_sequence_length = int(max_sequence_length)
        self.num_heads = int(num_heads)
        self.feedforward_dim = int(feedforward_dim)
        self.dropout_p = float(dropout)
        self.value_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.observed_projection = nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        self.lag_embedding = nn.Embedding(self.max_sequence_length, self.hidden_dim)
        self.input_dropout = nn.Dropout(self.dropout_p)
        self.forecast_token = nn.Parameter(torch.empty(self.hidden_dim))
        nn.init.normal_(self.forecast_token, mean=0.0, std=1.0 / math.sqrt(self.hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=self.feedforward_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(self.hidden_dim)

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    @staticmethod
    def causal_attention_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def forward(
        self,
        history: torch.Tensor,
        timestep_mask: torch.Tensor,
        feature_observed_mask: torch.Tensor | None = None,
    ) -> Any:
        if history.ndim != 3 or timestep_mask.shape != history.shape[:2]:
            raise ValueError("invalid history/timestep mask shape")
        if history.shape[-1] != self.input_dim:
            raise ValueError("history width mismatch")
        if history.shape[1] > self.max_sequence_length:
            raise ValueError("history exceeds max sequence length")
        if feature_observed_mask is None:
            observed = timestep_mask.unsqueeze(-1).expand_as(history).to(history.dtype)
        else:
            if feature_observed_mask.shape != history.shape or feature_observed_mask.dtype != torch.bool:
                raise ValueError("feature_observed_mask mismatch")
            observed = feature_observed_mask.to(history.dtype)
        lengths = timestep_mask.sum(dim=1, dtype=torch.long)
        sequences: list[torch.Tensor] = []
        forecast_positions: list[int] = []
        for row in range(int(history.shape[0])):
            valid = timestep_mask[row]
            values = history[row, valid]
            obs = observed[row, valid]
            length = int(values.shape[0])
            chronological = torch.arange(length, device=history.device)
            lag_index = (length - 1 - chronological).clamp(max=self.max_sequence_length - 1)
            encoded = self.value_projection(values) + self.observed_projection(obs) + self.lag_embedding(lag_index)
            encoded = self.input_dropout(encoded)
            token = self.forecast_token.to(dtype=history.dtype, device=history.device).unsqueeze(0)
            sequences.append(torch.cat([encoded, token], dim=0))
            forecast_positions.append(length)
        padded = pad_sequence(sequences, batch_first=True)
        valid_lengths_with_token = lengths + 1
        positions = torch.arange(int(padded.shape[1]), device=history.device)
        padding_mask = positions.unsqueeze(0) >= valid_lengths_with_token.unsqueeze(1)
        seq = self.transformer(
            padded,
            mask=self.causal_attention_mask(int(padded.shape[1]), history.device),
            src_key_padding_mask=padding_mask,
        )
        rows = torch.arange(int(history.shape[0]), device=history.device)
        pos = torch.as_tensor(forecast_positions, dtype=torch.long, device=history.device)
        last = self.output_norm(seq[rows, pos])
        # Match the public shape contract of OrderedTemporalEncoding without
        # importing its dataclass here.
        return type("ForecastTokenEncoding", (), {"last_valid_state": last, "valid_lengths": lengths})()


class CachedOrderedSuffix(nn.Module):
    def __init__(self, encoder: nn.Module, readout: nn.Module):
        super().__init__()
        self.ordered_encoder = encoder
        self.factorized_readout = readout

    def forward(self, sample: Mapping[str, Any]) -> Any:
        encoded = self.ordered_encoder(
            sample["history_values"],
            sample["history_timestep_mask"],
            sample["history_observed_mask"],
        )
        zero_alpha = sample["base_prediction"].new_zeros(())
        result = self.factorized_readout(
            base_prediction=sample["base_prediction"],
            graph_state=sample["graph_state"],
            ordered_state=encoded.last_valid_state,
            autoregressive_state=sample["autoregressive_state"],
            hazard_query_state=sample["hazard_query_state"],
            node_batch_index=sample["node_batch_index"],
            graph_count=int(sample["graph_count"]),
            graph_delta_alpha=zero_alpha,
            aggregation_mask=sample["aggregation_mask"],
        )
        return encoded, result


def construct_suffix(
    *,
    arm: str,
    dims: Mapping[str, int],
    ordered_cls: Any,
    ordered_config_cls: Any,
    factorized_cls: Any,
    device: torch.device,
    dtype: torch.dtype,
    encoder_seed: int,
    readout_seed: int,
) -> CachedOrderedSuffix:
    with isolated_seed(encoder_seed, device):
        if arm == "GRU":
            encoder = ordered_cls(
                ordered_config_cls(
                    input_dim=dims["history_width"], hidden_dim=dims["ordered_dim"],
                    encoder_type="gru", num_layers=1, dropout=0.05,
                    max_sequence_length=dims["sequence_length"],
                    transformer_num_heads=4, transformer_feedforward_dim=None,
                )
            )
        elif arm == "T0":
            encoder = ordered_cls(
                ordered_config_cls(
                    input_dim=dims["history_width"], hidden_dim=dims["ordered_dim"],
                    encoder_type="transformer", num_layers=1, dropout=0.05,
                    max_sequence_length=dims["sequence_length"],
                    transformer_num_heads=4, transformer_feedforward_dim=256,
                )
            )
        elif arm == "T2_BENCH_ONLY":
            encoder = RepresentativeForecastTokenTransformer(
                input_dim=dims["history_width"], hidden_dim=dims["ordered_dim"],
                max_sequence_length=dims["sequence_length"], num_heads=4,
                feedforward_dim=256, dropout=0.05,
            )
        else:
            raise ValueError(f"unknown benchmark arm {arm}")
    with isolated_seed(readout_seed, device):
        readout = factorized_cls(
            graph_state_dim=dims["graph_dim"],
            ordered_dim=dims["ordered_dim"],
            autoregressive_dim=dims["ar_dim"],
            hazard_query_dim=dims["query_dim"],
            hidden_dim=dims["readout_hidden_dim"],
            factorized=True,
        )
    suffix = CachedOrderedSuffix(encoder, readout).to(device=device, dtype=dtype)
    for p in suffix.parameters():
        p.requires_grad_(True)
    return suffix


def verify_zero_output_layers(readout: nn.Module) -> dict[str, Any]:
    rows = {}
    for name in ("tract_ranking_branch", "month_level_branch"):
        branch = getattr(readout, name)
        last = branch[-1]
        if not isinstance(last, nn.Linear):
            raise RuntimeError(f"{name} final module is no longer Linear")
        exact = (
            torch.equal(last.weight.detach(), torch.zeros_like(last.weight.detach()))
            and torch.equal(last.bias.detach(), torch.zeros_like(last.bias.detach()))
        )
        if not exact:
            raise RuntimeError(f"{name} final output layer is not exact-zero initialized")
        rows[name] = {"weight_exact_zero": True, "bias_exact_zero": True}
    return rows


def state_subset(module: nn.Module, prefixes: Sequence[str]) -> dict[str, torch.Tensor]:
    out = {}
    for name, tensor in module.state_dict().items():
        if any(name.startswith(prefix) for prefix in prefixes):
            out[name] = tensor.detach().cpu().clone()
    return out


def assert_state_equal(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor], label: str) -> None:
    if set(a) != set(b):
        raise RuntimeError(f"{label}: state name sets differ")
    for name in a:
        if not torch.equal(a[name], b[name]):
            raise RuntimeError(f"{label}: tensor differs at {name}")


def cache_loss(
    suffix: CachedOrderedSuffix,
    samples: Mapping[str, Mapping[str, Any]],
    mods: Mapping[str, Any],
    seed: int,
    global_step: int,
) -> torch.Tensor:
    losses = []
    for ti, task in enumerate(TASKS):
        _, result = suffix(samples[task])
        cfg = mods["losses"].CompositeRankingLossConfig(random_seed=seed)
        loss = mods["losses"].composite_temporal_ranking_loss(
            result.prediction,
            result.ranking_score,
            samples[task]["target"],
            samples[task]["target_mask"],
            samples[task]["node_batch_index"],
            config=cfg,
            sampling_step=global_step * len(TASKS) + ti,
        )
        losses.append(loss.total)
    return sum(losses) / float(len(losses))


def gradient_isolation_audit(
    suffix: CachedOrderedSuffix,
    samples: Mapping[str, Mapping[str, Any]],
    mods: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    suffix.train(True)
    params = list(suffix.parameters())
    optimizer = torch.optim.AdamW(
        params, lr=BENCHMARK_LR, weight_decay=BENCHMARK_WEIGHT_DECAY
    )
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    suffix_ids = {id(p) for p in params}
    if optimizer_ids != suffix_ids:
        raise RuntimeError("optimizer scope != exact ordered encoder + factorized readout")
    for sample in samples.values():
        for name in (*COMMON_TENSOR_FIELDS, *TASK_TENSOR_FIELDS):
            if sample[name].requires_grad or sample[name].grad_fn is not None:
                raise RuntimeError(f"cached tensor unexpectedly attached to autograd graph: {name}")

    optimizer.zero_grad(set_to_none=True)
    loss1 = cache_loss(suffix, samples, mods, seed, 0)
    loss1.backward()
    readout_grad_sq_1 = sum(
        float(p.grad.detach().float().square().sum().item())
        for p in suffix.factorized_readout.parameters() if p.grad is not None
    )
    ordered_grad_sq_1 = sum(
        float(p.grad.detach().float().square().sum().item())
        for p in suffix.ordered_encoder.parameters() if p.grad is not None
    )
    if readout_grad_sq_1 <= 0.0:
        raise RuntimeError("fresh readout received no gradient on first step")
    # Current exact-zero output initialization deliberately blocks ordered
    # encoder gradients on the first step.
    if ordered_grad_sq_1 != 0.0:
        raise RuntimeError("ordered encoder received nonzero first-step gradient despite exact-zero readout outputs")
    torch.nn.utils.clip_grad_norm_(params, BENCHMARK_CLIP_NORM)
    optimizer.step()

    optimizer.zero_grad(set_to_none=True)
    loss2 = cache_loss(suffix, samples, mods, seed, 1)
    loss2.backward()
    ordered_grad_sq_2 = sum(
        float(p.grad.detach().float().square().sum().item())
        for p in suffix.ordered_encoder.parameters() if p.grad is not None
    )
    if ordered_grad_sq_2 <= 0.0:
        raise RuntimeError("ordered encoder still has zero gradient after readout output-layer update")
    return {
        "status": "PASS",
        "optimizer_parameter_ids_exact_suffix_union": True,
        "cached_tensor_requires_grad_all_false": True,
        "cached_tensor_grad_fn_all_none": True,
        "readout_first_step_gradient_squared_norm": readout_grad_sq_1,
        "ordered_first_step_gradient_squared_norm": ordered_grad_sq_1,
        "ordered_second_step_gradient_squared_norm": ordered_grad_sq_2,
        "expected_first_step_ordered_blocking_observed": True,
        "expected_second_step_ordered_liveness_observed": True,
    }


def live_cache_suffix_equality(
    *,
    arm: str,
    suffix: CachedOrderedSuffix,
    live_sample: Mapping[str, Any],
    cached_sample: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    suffix.train(True)
    # Replay exact RNG so shared input dropout uses the same masks.
    state = clone_rng_state(device)
    encoded_live, out_live = suffix(live_sample)
    restore_rng_state(state, device)
    encoded_cache, out_cache = suffix(cached_sample)
    comparisons = {
        "ordered_state": torch.equal(encoded_live.last_valid_state, encoded_cache.last_valid_state),
        "prediction": torch.equal(out_live.prediction, out_cache.prediction),
        "ranking_score": torch.equal(out_live.ranking_score, out_cache.ranking_score),
        "fused_node_state": torch.equal(out_live.fused_node_state, out_cache.fused_node_state),
        "predicted_month_level": torch.equal(out_live.predicted_month_level, out_cache.predicted_month_level),
    }
    if not all(comparisons.values()):
        raise RuntimeError(f"live-vs-cache fresh-suffix equality failed for {arm}: {comparisons}")
    return {"status": "PASS", "train_mode_rng_replay": True, **comparisons}


def benchmark_suffix(
    *,
    arm: str,
    dims: Mapping[str, int],
    ordered_cls: Any,
    ordered_config_cls: Any,
    factorized_cls: Any,
    samples: Mapping[str, Mapping[str, Any]],
    mods: Mapping[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    estimated_steps_per_epoch: int,
) -> dict[str, Any]:
    encoder_seed = derived_seed("PHASE2B_BENCH_ENCODER", seed, arm)
    readout_seed = derived_seed("PHASE2B_BENCH_COMMON_READOUT", seed)
    suffix = construct_suffix(
        arm=arm, dims=dims, ordered_cls=ordered_cls, ordered_config_cls=ordered_config_cls,
        factorized_cls=factorized_cls, device=device, dtype=dtype,
        encoder_seed=encoder_seed, readout_seed=readout_seed,
    )
    params = list(suffix.parameters())
    optimizer = torch.optim.AdamW(params, lr=BENCHMARK_LR, weight_decay=BENCHMARK_WEIGHT_DECAY)
    suffix.train(True)

    def step(step_index: int) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss = cache_loss(suffix, samples, mods, seed, step_index)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, BENCHMARK_CLIP_NORM)
        optimizer.step()

    for i in range(BENCHMARK_WARMUP_STEPS):
        step(i)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for i in range(BENCHMARK_TIMED_STEPS):
        step(BENCHMARK_WARMUP_STEPS + i)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    per_step = elapsed / BENCHMARK_TIMED_STEPS
    peak_alloc = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    return {
        "arm": arm,
        "scientific_selection_performed": False,
        "warmup_steps": BENCHMARK_WARMUP_STEPS,
        "timed_steps": BENCHMARK_TIMED_STEPS,
        "timed_wall_seconds": elapsed,
        "seconds_per_optimizer_step": per_step,
        "estimated_steps_per_epoch": estimated_steps_per_epoch,
        "estimated_10_epoch_seconds": per_step * estimated_steps_per_epoch * BENCHMARK_EPOCHS,
        "trainable_parameter_count": count_parameters(suffix),
        "encoder_parameter_count": count_parameters(suffix.ordered_encoder),
        "readout_parameter_count": count_parameters(suffix.factorized_readout),
        "peak_cuda_memory_allocated_bytes": peak_alloc,
        "peak_cuda_memory_reserved_bytes": peak_reserved,
        "benchmark_optimizer": {
            "type": "AdamW",
            "lr": BENCHMARK_LR,
            "weight_decay": BENCHMARK_WEIGHT_DECAY,
            "gradient_clip_norm": BENCHMARK_CLIP_NORM,
            "scope": "ordered_encoder + exact_factorized_readout_only",
            "scientific_protocol_status": "BENCHMARK_ONLY_NOT_PHASE2C_FREEZE",
        },
    }


def full_train_only_timing(
    *,
    arm: str,
    dims: Mapping[str, int],
    ordered_cls: Any,
    ordered_config_cls: Any,
    factorized_cls: Any,
    cache_root: Path,
    origin: str,
    seed: int,
    train_graphs: Sequence[int],
    mods: Mapping[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    suffix = construct_suffix(
        arm=arm, dims=dims, ordered_cls=ordered_cls, ordered_config_cls=ordered_config_cls,
        factorized_cls=factorized_cls, device=device, dtype=dtype,
        encoder_seed=derived_seed("PHASE2B_FULL_TIMING_ENCODER", seed, arm),
        readout_seed=derived_seed("PHASE2B_FULL_TIMING_COMMON_READOUT", seed),
    )
    params = list(suffix.parameters())
    optimizer = torch.optim.AdamW(params, lr=BENCHMARK_LR, weight_decay=BENCHMARK_WEIGHT_DECAY)
    graph_batches = [tuple(train_graphs[i:i+2]) for i in range(0, len(train_graphs), 2)]
    step_index = 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _epoch in range(BENCHMARK_EPOCHS):
        for graphs in graph_batches:
            samples = {
                task: combine_cached_graphs(cache_root, origin, seed, graphs, task, device)
                for task in TASKS
            }
            optimizer.zero_grad(set_to_none=True)
            loss = cache_loss(suffix, samples, mods, seed, step_index)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, BENCHMARK_CLIP_NORM)
            optimizer.step()
            step_index += 1
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return {
        "arm": arm,
        "train_only": True,
        "validation_forward": False,
        "ranking_metrics_computed": False,
        "origin": origin,
        "seed": seed,
        "epochs": BENCHMARK_EPOCHS,
        "optimizer_steps": step_index,
        "wall_seconds": elapsed,
        "seconds_per_step": elapsed / step_index,
        "peak_cuda_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_cuda_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def audit_ordered_frontend_execution(
    encoder: nn.Module,
    history: torch.Tensor,
    timestep_mask: torch.Tensor,
    observed_mask: torch.Tensor,
) -> dict[str, Any]:
    values_seen: list[torch.Tensor] = []
    obs_seen: list[torch.Tensor] = []
    lag_seen: list[torch.Tensor] = []

    hooks = [
        encoder.value_projection.register_forward_pre_hook(lambda _m, inp: values_seen.append(inp[0].detach().clone())),
        encoder.observed_projection.register_forward_pre_hook(lambda _m, inp: obs_seen.append(inp[0].detach().clone())),
        encoder.lag_embedding.register_forward_pre_hook(lambda _m, inp: lag_seen.append(inp[0].detach().clone())),
    ]
    try:
        encoder.eval()
        with torch.no_grad():
            output = encoder(history, timestep_mask, observed_mask)
    finally:
        for hook in hooks:
            hook.remove()
    nonempty = torch.nonzero(timestep_mask.sum(dim=1) > 0, as_tuple=False).flatten().detach().cpu().tolist()
    if not (len(values_seen) == len(obs_seen) == len(lag_seen) == len(nonempty)):
        raise RuntimeError("ordered frontend call count does not match nonempty sequences")
    for call_index, node_index in enumerate(nonempty):
        valid = timestep_mask[node_index]
        expected_values = history[node_index, valid]
        expected_obs = observed_mask[node_index, valid].to(history.dtype)
        length = int(expected_values.shape[0])
        expected_lag = length - 1 - torch.arange(length, device=history.device)
        if not torch.equal(values_seen[call_index], expected_values):
            raise RuntimeError("value_projection did not receive compacted chronological history")
        if not torch.equal(obs_seen[call_index], expected_obs):
            raise RuntimeError("observed_projection input != compacted feature_observed_mask cast to float")
        if not torch.equal(lag_seen[call_index], expected_lag):
            raise RuntimeError("lag indexing differs from oldest=L-1 ... newest=0")
    if not torch.equal(output.valid_lengths, timestep_mask.sum(dim=1, dtype=torch.long)):
        raise RuntimeError("valid_lengths != timestep_mask sum")
    return {
        "status": "PASS",
        "history_shape": list(history.shape),
        "history_dtype": str(history.dtype),
        "timestep_mask_dtype": str(timestep_mask.dtype),
        "observed_mask_dtype": str(observed_mask.dtype),
        "compaction_preserves_valid_slot_chronology": True,
        "feature_observed_mask_projected_as_0_1_float": True,
        "lag_index_oldest_to_newest": "L-1,...,0",
        "lag_index_zero_is_most_recent": True,
        "valid_lengths_equal_timestep_mask_sum": True,
        "nonempty_sequence_count": len(nonempty),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--tract-preflight09-script", type=Path,
                        default=Path.home()/"Downloads/09a_tract_set_preflight_and_freeze_v1_2.py")
    parser.add_argument("--frozen-ce-freeze-bundle", type=Path,
                        default=Path.home()/"Downloads/P1_FROZEN_CE_RESIDUAL_FREEZE_v1_1")
    parser.add_argument("--frozen-ce-scientific-dir", type=Path,
                        default=Path.home()/"Downloads/P1_FROZEN_CE_RESIDUAL_SCIENTIFIC_v1")
    parser.add_argument("--preflight07-script", type=Path,
                        default=Path.home()/"Downloads/07a_frozen_ce_residual_preflight_and_freeze_v1_1.py")
    parser.add_argument("--runner07-script", type=Path,
                        default=Path.home()/"Downloads/07b_frozen_ce_residual_scientific_runner_v1_2.py")
    parser.add_argument("--hybrid-preflight-script", type=Path,
                        default=Path.home()/"Downloads/06a_ce_transformer_hybrid_preflight_and_freeze_v1_4.py")
    parser.add_argument("--canary-freeze-bundle", type=Path,
                        default=Path.home()/"Downloads/P1_TRANSFORMER_CANARY_FREEZE_v1")
    parser.add_argument("--canary-preflight-script", type=Path,
                        default=Path.home()/"Downloads/03b_transformer_canary_preflight_and_freeze_v1.py")
    parser.add_argument("--canary-runner-script", type=Path,
                        default=Path.home()/"Downloads/03c_transformer_canary_scientific_runner_v1_1.py")
    parser.add_argument("--factorial-freeze-script", type=Path,
                        default=Path.home()/"Downloads/05a_hazard_specialization_factorial_preflight_and_freeze_v1_1.py")
    parser.add_argument("--common-helper", type=Path,
                        default=Path.home()/"Downloads/P1_MULTIHazard_FINAL_ANALYSIS_v1_2/p1mh_common.py")
    parser.add_argument("--output-dir", type=Path,
                        default=Path.home()/"Downloads/P1_PHASE2B_CACHED_ORDERED_LAB_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--full-train-timing", action="store_true")
    args = parser.parse_args()

    repo = args.repo_root.expanduser().resolve()
    tract09_path = args.tract_preflight09_script.expanduser().resolve()
    prior_freeze = args.frozen_ce_freeze_bundle.expanduser().resolve()
    prior_scientific = args.frozen_ce_scientific_dir.expanduser().resolve()
    p07 = args.preflight07_script.expanduser().resolve()
    r07 = args.runner07_script.expanduser().resolve()
    hybrid_path = args.hybrid_preflight_script.expanduser().resolve()
    canary_freeze = args.canary_freeze_bundle.expanduser().resolve()
    canary_preflight_path = args.canary_preflight_script.expanduser().resolve()
    canary_runner_path = args.canary_runner_script.expanduser().resolve()
    factorial_path = args.factorial_freeze_script.expanduser().resolve()
    common_path = args.common_helper.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()

    if output.exists():
        raise RuntimeError(f"Output directory exists; refusing overwrite: {output}")
    output.mkdir(parents=True)

    pinned_dependencies = {
        "tract_preflight09": (tract09_path, EXPECTED_TRACT_PREFLIGHT09_SHA256),
        "common_helper": (common_path, EXPECTED_COMMON_SHA256),
        "preflight07": (p07, EXPECTED_PREFLIGHT07_SHA256),
        "runner07": (r07, EXPECTED_RUNNER07_SHA256),
        "hybrid_preflight": (hybrid_path, EXPECTED_HYBRID_PREFLIGHT_SHA256),
        "canary_preflight": (canary_preflight_path, EXPECTED_CANARY_PREFLIGHT_SHA256),
        "canary_runner": (canary_runner_path, EXPECTED_CANARY_RUNNER_SHA256),
        "factorial": (factorial_path, EXPECTED_FACTORIAL_SHA256),
    }
    dependency_sha_audit = {}
    for dependency_name, (dependency_path, expected_sha) in pinned_dependencies.items():
        if not dependency_path.is_file():
            raise RuntimeError(f"Pinned dependency missing: {dependency_name}: {dependency_path}")
        observed_sha = sha256_file(dependency_path)
        dependency_sha_audit[dependency_name] = {
            "path": str(dependency_path),
            "sha256": observed_sha,
            "expected_sha256": expected_sha,
            "exact": observed_sha == expected_sha,
        }
        if observed_sha != expected_sha:
            raise RuntimeError(
                f"Pinned dependency SHA drift for {dependency_name}: {observed_sha} != {expected_sha}"
            )

    tract09 = load_module(tract09_path, "_p1_phase2b_tract09")
    common = load_module(common_path, "_p1_phase2b_common")
    preflight07 = load_module(p07, "_p1_phase2b_preflight07")
    runner07 = load_module(r07, "_p1_phase2b_runner07")
    hybrid = load_module(hybrid_path, "_p1_phase2b_hybrid")
    canary_preflight = load_module(canary_preflight_path, "_p1_phase2b_canary_preflight")
    canary_runner = load_module(canary_runner_path, "_p1_phase2b_canary_runner")
    factorial = load_module(factorial_path, "_p1_phase2b_factorial")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Phase 2B requires the real CUDA workstation benchmark")
    dtype = torch.float32
    determinism = configure_determinism(device)

    mods = common.imports(repo)
    adapter = common.build_adapter(repo, mods, device=device, dtype=dtype)
    arch, arch_hash = common.architecture(repo, mods)
    rel = common.releases(repo, mods)
    if arch_hash != EXPECTED_A_ARCH_SHA256:
        raise RuntimeError(f"reference architecture hash changed: {arch_hash}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    provenance_module = importlib.import_module(MEMORY_BASE + ".schemas.provenance")
    canary_contract = read_json(canary_freeze / "FROZEN_CANARY_CONTRACT.json")
    if canary_contract.get("contract_sha256") != tract09.EXPECTED_CANARY_CONTRACT_SHA256:
        raise RuntimeError("canary contract drift")

    prior_contract = read_json(prior_freeze / "FROZEN_FROZEN_CE_RESIDUAL_CONTRACT.json")
    if prior_contract.get("contract_sha256") != EXPECTED_FROZEN_CE_CONTRACT_SHA256:
        raise RuntimeError("frozen-CE source contract drift")
    matrix = prior_contract["pretrained_CE_freeze"]["matrix"]
    if len(matrix) != 4:
        raise RuntimeError("expected four exact source trajectories")
    observed_pairs = {(str(r["origin_id"]), int(r["seed"])) for r in matrix}
    expected_pairs = {(o, s) for o in EXPECTED_ORIGINS for s in EXPECTED_SEEDS}
    if observed_pairs != expected_pairs:
        raise RuntimeError(f"source trajectory set changed: {observed_pairs}")

    # Validate every chronology field before any runtime/source construction.
    for row in matrix:
        origin = str(row["origin_id"])
        train = tuple(int(x) for x in row["train_graph_indices"])
        val = tuple(int(x) for x in row["validation_graph_indices"])
        if train != EXPECTED_INNER_SPLITS[origin]["train"]:
            raise RuntimeError(f"{origin}: train chronology changed: {train}")
        if val != EXPECTED_INNER_SPLITS[origin]["development"]:
            raise RuntimeError(f"{origin}: development chronology changed: {val}")
        Phase2DataFirewall.validate_graphs(train + val, operation=f"chronology:{origin}")

    firewall = Phase2DataFirewall(common)
    firewall.install()
    firewall_test = firewall.self_test()

    ordered_module = importlib.import_module(MODEL_PACKAGE + ".model.ordered_temporal_encoder")
    factorized_module = importlib.import_module(MODEL_PACKAGE + ".model.factorized_readout")
    ordered_source = Path(inspect.getsourcefile(ordered_module.OrderedTemporalEncoder) or "")
    factorized_source = Path(inspect.getsourcefile(factorized_module.FactorizedTemporalSpatialReadout) or "")
    if sha256_file(ordered_source) != EXPECTED_ORDERED_SOURCE_SHA256:
        raise RuntimeError(f"ordered_temporal_encoder source SHA drift: {sha256_file(ordered_source)}")
    if sha256_file(factorized_source) != EXPECTED_FACTORIZED_SOURCE_SHA256:
        raise RuntimeError(f"factorized_readout source SHA drift: {sha256_file(factorized_source)}")

    cache_root = output / "cache"
    cache_manifest: list[dict[str, Any]] = []
    trajectory_reports: list[dict[str, Any]] = []
    first_live_sample: dict[str, Any] | None = None
    first_cache_locator: tuple[str, int, int, str] | None = None
    live_dims: dict[str, int] | None = None
    ordered_parameter_report: dict[str, Any] | None = None
    factorized_parameter_report: dict[str, Any] | None = None
    frontend_execution_report: dict[str, Any] | None = None

    cache_generation_start = time.perf_counter()

    for row_index, row in enumerate(matrix, 1):
        origin = str(row["origin_id"])
        seed = int(row["seed"])
        allowed_graphs = tuple(row["train_graph_indices"]) + tuple(row["validation_graph_indices"])
        print(f"[{row_index}/4] cache {origin} seed={seed} graphs={allowed_graphs[0]}..{allowed_graphs[-1]}", flush=True)

        runtime, fcap_run_id, fcap_checkpoint, _payload = tract09.build_loaded_fcap_runtime(
            row=row,
            contract_sha_runtime=EXPECTED_FROZEN_CE_CONTRACT_SHA256,
            scientific_dir=prior_scientific,
            repo=repo,
            common=common,
            canary_preflight=canary_preflight,
            canary_runner=canary_runner,
            factorial=factorial,
            hybrid=hybrid,
            preflight07=preflight07,
            runner07=runner07,
            mods=mods,
            adapter=adapter,
            rel=rel,
            arch=arch,
            canary_contract=canary_contract,
            provenance_module=provenance_module,
            device=device,
            dtype=dtype,
        )
        specialist = runtime["bundle"].complete_model
        mature_ordered = specialist.ordered_temporal_encoder
        mature_readout = specialist.factorized_readout

        if ordered_parameter_report is None:
            params = named_parameter_audit(mature_ordered)
            total = sum(x["numel"] for x in params)
            value_projection_count = sum(
                x["numel"] for x in params if x["name"].startswith("value_projection.")
            )
            if total != EXPECTED_GRU_PARAMETER_COUNT:
                raise RuntimeError(f"live incumbent GRU parameter count {total} != {EXPECTED_GRU_PARAMETER_COUNT}")
            if total - LEGACY_ORDERED_GROUP_COUNT != value_projection_count:
                raise RuntimeError(
                    "118400-vs-live discrepancy is not exactly explained by value_projection"
                )
            ordered_parameter_report = {
                "source_path": str(ordered_source),
                "source_sha256": sha256_file(ordered_source),
                "class": mature_ordered.__class__.__qualname__,
                "config": mature_ordered.architecture_dict(),
                "named_parameters": params,
                "parameter_tensor_count": len(params),
                "parameter_count": total,
                "legacy_reported_group_count": LEGACY_ORDERED_GROUP_COUNT,
                "difference": total - LEGACY_ORDERED_GROUP_COUNT,
                "value_projection_parameter_count": value_projection_count,
                "resolution": (
                    "Legacy semantic map grouped only 8 ordered-encoder tensors; the exact "
                    "live nn.Module owns 10 tensors. The omitted/misclassified pair is "
                    "value_projection.weight+bias, whose numel exactly equals the 17,664 discrepancy."
                ),
            }

            fr_params = named_parameter_audit(mature_readout)
            fr_total = sum(x["numel"] for x in fr_params)
            if fr_total != EXPECTED_FACTORIZED_READOUT_PARAMETER_COUNT:
                raise RuntimeError(f"factorized readout count {fr_total} != {EXPECTED_FACTORIZED_READOUT_PARAMETER_COUNT}")
            factorized_parameter_report = {
                "source_path": str(factorized_source),
                "source_sha256": sha256_file(factorized_source),
                "class": mature_readout.__class__.__qualname__,
                "named_parameters": fr_params,
                "parameter_tensor_count": len(fr_params),
                "parameter_count": fr_total,
                "structural_rule": "every parameter owned by this exact object is fresh + trainable in every Phase-2 arm",
            }

        capture = FactorizedCapture(specialist)
        capture.install()
        canonical_zone_ids: list[str] | None = None
        trajectory_entries = 0
        try:
            for graph_index in allowed_graphs:
                graph_index = int(graph_index)
                Phase2DataFirewall.validate_graphs((graph_index,), operation="cache_loop")
                sources, _source_audit = common.build_task_sources(
                    repo=repo, mods=mods, adapter=adapter,
                    default_embedding=runtime["default_embedding"], bridge=runtime["bridge"],
                    query_encoder=runtime["query_encoder"], stable_by_task=runtime["stable_by_task"],
                    rel=rel, graph_indices=(graph_index,), arm_id="A_SHARED_CORRECT",
                    device=device, dtype=dtype,
                )
                _, _, periods = common.batch_context(adapter, (graph_index,))
                period = str(periods[0])

                common_candidate: dict[str, Any] | None = None
                graph_full_ids: list[str] | None = None
                task_entries = []
                for task in TASKS:
                    source = sources[task]
                    observed_task, stable_id = hybrid.infer_task_from_source(source)
                    if observed_task != task:
                        raise RuntimeError(f"task identity mismatch {origin}/{seed}/{graph_index}/{task}")
                    capture.last = None
                    meta = mods["stage05a"].run_metadata_for_inputs(
                        mods["schemas"], source, seed=seed, config_hash=arch_hash,
                        checkpoint_id=f"PHASE2B_CACHE_g{graph_index:04d}_{task}",
                    )
                    runtime["bundle"].train(False)
                    with torch.no_grad():
                        run = specialist.forward_with_run(source, run_metadata=meta)
                    if capture.last is None:
                        raise RuntimeError("factorized capture did not fire")
                    c = capture.last
                    history = source.source_history
                    if history.history.shape[1:] != (EXPECTED_SEQUENCE_LENGTH, EXPECTED_HISTORY_WIDTH):
                        raise RuntimeError(f"unexpected live history shape {tuple(history.history.shape)}")
                    if history.history.dtype != torch.float32:
                        raise RuntimeError(f"unexpected history dtype {history.history.dtype}")
                    if history.timestep_mask.dtype != torch.bool:
                        raise RuntimeError("timestep mask must be bool")
                    if history.feature_observed_mask is None or history.feature_observed_mask.dtype != torch.bool:
                        raise RuntimeError("feature_observed_mask must exist and be bool")
                    if c["graph_count"] != 1:
                        raise RuntimeError("cache source must be one graph at a time")
                    if c["graph_state"].shape[1] != EXPECTED_GRAPH_DIM:
                        raise RuntimeError("graph state width changed")
                    if c["ordered_state"].shape[1] != EXPECTED_ORDERED_DIM:
                        raise RuntimeError("ordered state width changed")
                    if c["autoregressive_state"].shape[1] != EXPECTED_AR_DIM:
                        raise RuntimeError("AR state width changed")
                    if c["hazard_query_state"].shape[1] != EXPECTED_QUERY_DIM:
                        raise RuntimeError("query state width changed")

                    membership = c["node_batch_index"]
                    if bool(torch.any(membership != 0).item()):
                        raise RuntimeError("single-graph membership changed")
                    agg = c["aggregation_mask"]
                    if agg is None:
                        agg = torch.ones_like(membership, dtype=torch.bool)
                    full_ids, zone_ids = tract09.split_period_qualified_node_ids(
                        source.source_graph.external_node_ids, period
                    )
                    full_ids = list(full_ids)
                    zone_ids = list(zone_ids)
                    if graph_full_ids is None:
                        graph_full_ids = full_ids
                    elif full_ids != graph_full_ids:
                        raise RuntimeError("external node order differs across hazards within graph")
                    if canonical_zone_ids is None:
                        canonical_zone_ids = zone_ids
                    elif zone_ids != canonical_zone_ids:
                        raise RuntimeError("zone-id suffix order differs across cached months")

                    candidate = {
                        "schema_version": SCHEMA_VERSION + "-common-cache",
                        "origin_id": origin,
                        "seed": seed,
                        "graph_index": graph_index,
                        "period": period,
                        "history_values": history.history.detach().cpu(),
                        "history_observed_mask": history.feature_observed_mask.detach().cpu(),
                        "history_timestep_mask": history.timestep_mask.detach().cpu(),
                        "autoregressive_state": c["autoregressive_state"].detach().cpu(),
                        "node_batch_index": membership.detach().cpu(),
                        "aggregation_mask": agg.detach().cpu(),
                        "external_node_ids": full_ids,
                        "source_fcap_run_id": fcap_run_id,
                        "source_fcap_checkpoint_sha256": sha256_file(fcap_checkpoint),
                        "test_access": False,
                    }
                    if common_candidate is None:
                        common_candidate = candidate
                    else:
                        for name in COMMON_TENSOR_FIELDS:
                            if not torch.equal(common_candidate[name], candidate[name]):
                                raise RuntimeError(
                                    f"field expected hazard-invariant differs: {origin}/{seed}/g{graph_index}/{name}"
                                )
                        if common_candidate["external_node_ids"] != candidate["external_node_ids"]:
                            raise RuntimeError("common external IDs differ across hazards")

                    task_payload = {
                        "schema_version": SCHEMA_VERSION + "-task-cache",
                        "origin_id": origin,
                        "seed": seed,
                        "graph_index": graph_index,
                        "period": period,
                        "task": task,
                        "stable_hazard_id": int(stable_id),
                        "base_prediction": c["base_prediction"].detach().cpu(),
                        "graph_state": c["graph_state"].detach().cpu(),
                        "hazard_query_state": c["hazard_query_state"].detach().cpu(),
                        "target": source.source_graph.targets.detach().cpu(),
                        "target_mask": source.source_graph.target_mask.detach().cpu(),
                        "external_node_ids_sha256": canonical_hash(full_ids),
                        "source_fcap_run_id": fcap_run_id,
                        "source_fcap_checkpoint_sha256": sha256_file(fcap_checkpoint),
                        "test_access": False,
                    }
                    task_path = cache_task_path(cache_root, origin, seed, graph_index, task)
                    task_entry = save_and_verify_cache(task_path, task_payload, TASK_TENSOR_FIELDS)
                    task_entry.update({"kind": "task", "origin_id": origin, "seed": seed, "graph_index": graph_index, "task": task})
                    cache_manifest.append(task_entry)
                    task_entries.append(task_entry)
                    trajectory_entries += 1

                    # First real source also provides live frontend semantic audit.
                    if frontend_execution_report is None:
                        frontend_execution_report = audit_ordered_frontend_execution(
                            mature_ordered,
                            history.history,
                            history.timestep_mask,
                            history.feature_observed_mask,
                        )

                    # Preserve one exact live source tensor set for live-vs-cache audit.
                    if first_live_sample is None:
                        first_live_sample = {
                            "history_values": history.history.detach().clone(),
                            "history_observed_mask": history.feature_observed_mask.detach().clone(),
                            "history_timestep_mask": history.timestep_mask.detach().clone(),
                            "base_prediction": c["base_prediction"].detach().clone(),
                            "graph_state": c["graph_state"].detach().clone(),
                            "autoregressive_state": c["autoregressive_state"].detach().clone(),
                            "hazard_query_state": c["hazard_query_state"].detach().clone(),
                            "node_batch_index": membership.detach().clone(),
                            "aggregation_mask": agg.detach().clone(),
                            "target": source.source_graph.targets.detach().clone(),
                            "target_mask": source.source_graph.target_mask.detach().clone(),
                            "graph_count": 1,
                        }
                        first_cache_locator = (origin, seed, graph_index, task)

                if common_candidate is None or graph_full_ids is None:
                    raise RuntimeError("failed to create common cache candidate")
                common_path = cache_common_path(cache_root, origin, seed, graph_index)
                common_entry = save_and_verify_cache(common_path, common_candidate, COMMON_TENSOR_FIELDS)
                common_entry.update({"kind": "common", "origin_id": origin, "seed": seed, "graph_index": graph_index})
                cache_manifest.append(common_entry)
                trajectory_entries += 1

                if live_dims is None:
                    live_dims = {
                        "history_width": int(common_candidate["history_values"].shape[-1]),
                        "sequence_length": int(common_candidate["history_values"].shape[1]),
                        "graph_dim": int(c["graph_state"].shape[1]),
                        "ordered_dim": int(c["ordered_state"].shape[1]),
                        "ar_dim": int(c["autoregressive_state"].shape[1]),
                        "query_dim": int(c["hazard_query_state"].shape[1]),
                        "readout_hidden_dim": int(mature_readout.tract_ranking_branch[1].out_features),
                    }

            trajectory_reports.append({
                "origin_id": origin,
                "seed": seed,
                "F_cap_run_id": fcap_run_id,
                "F_cap_checkpoint": str(fcap_checkpoint),
                "F_cap_checkpoint_sha256": sha256_file(fcap_checkpoint),
                "cached_train_graphs": list(row["train_graph_indices"]),
                "cached_inner_development_graphs": list(row["validation_graph_indices"]),
                "maximum_cached_graph": max(int(x) for x in allowed_graphs),
                "cache_file_count": trajectory_entries,
                "period_qualified_node_order_equal_across_hazards": True,
                "zone_id_suffix_order_stable_across_cached_months": True,
                "test_access": False,
                "outer_access": False,
            })
        finally:
            capture.uninstall()
            del runtime
            torch.cuda.empty_cache()

    torch.cuda.synchronize(device)
    cache_generation_seconds = time.perf_counter() - cache_generation_start
    if first_live_sample is None or first_cache_locator is None or live_dims is None:
        raise RuntimeError("cache generation produced no live sample")

    # Strong firewall postcondition.
    if any(any(int(g) >= PHASE2_OUTER_START for g in entry.get("graphs", [])) for entry in firewall.access_log):
        raise RuntimeError("firewall access log contains graph 32+")
    maximum_accessed = max(
        g for entry in firewall.access_log for g in entry.get("graphs", [])
    )
    if maximum_accessed > PHASE2B_MAX_GRAPH:
        raise RuntimeError("maximum source graph exceeded Phase-2B limit")

    cache_manifest_path = output / "CACHE_MANIFEST.json"
    write_json(cache_manifest_path, {
        "schema_version": SCHEMA_VERSION + "-cache-manifest",
        "entries": cache_manifest,
        "entry_count": len(cache_manifest),
        "maximum_source_graph": maximum_accessed,
        "graph_32_plus_access": False,
        "historical_test_access": False,
    })
    cache_bytes = sum(int(e["bytes"]) for e in cache_manifest)

    origin0, seed0, graph0, task0 = first_cache_locator
    first_cached_sample = load_cache_pair(cache_root, origin0, seed0, graph0, task0, device)

    # Exact live-vs-cache input equality before any fresh suffix execution.
    for name in (*COMMON_TENSOR_FIELDS, *TASK_TENSOR_FIELDS):
        if not torch.equal(first_live_sample[name], first_cached_sample[name]):
            raise RuntimeError(f"first live-vs-cache source tensor differs: {name}")

    # Build fresh suffixes under isolated arm encoder RNG and a COMMON readout RNG.
    suffixes: dict[str, CachedOrderedSuffix] = {}
    shared_frontends: dict[str, dict[str, torch.Tensor]] = {}
    fresh_audits: dict[str, Any] = {}
    common_encoder_seed = derived_seed("PHASE2B_EQUALITY_ENCODER", seed0)
    common_readout_seed = derived_seed("PHASE2B_EQUALITY_COMMON_READOUT", seed0)
    for arm in ("GRU", "T0", "T2_BENCH_ONLY"):
        suffix = construct_suffix(
            arm=arm,
            dims=live_dims,
            ordered_cls=ordered_module.OrderedTemporalEncoder,
            ordered_config_cls=ordered_module.OrderedTemporalEncoderConfig,
            factorized_cls=factorized_module.FactorizedTemporalSpatialReadout,
            device=device,
            dtype=dtype,
            encoder_seed=common_encoder_seed,
            readout_seed=common_readout_seed,
        )
        verify_zero_output_layers(suffix.factorized_readout)
        if count_parameters(suffix.factorized_readout) != EXPECTED_FACTORIZED_READOUT_PARAMETER_COUNT:
            raise RuntimeError("fresh factorized readout parameter count changed")
        expected_encoder_count = {
            "GRU": EXPECTED_GRU_PARAMETER_COUNT,
            "T0": EXPECTED_T0_PARAMETER_COUNT,
            "T2_BENCH_ONLY": EXPECTED_T2_BENCH_PARAMETER_COUNT,
        }[arm]
        if count_parameters(suffix.ordered_encoder) != expected_encoder_count:
            raise RuntimeError(
                f"{arm} encoder parameter count {count_parameters(suffix.ordered_encoder)} != {expected_encoder_count}"
            )
        suffixes[arm] = suffix
        shared_frontends[arm] = state_subset(
            suffix.ordered_encoder,
            ("value_projection.", "observed_projection.", "lag_embedding."),
        )
        fresh_audits[arm] = {
            "encoder_parameter_count": count_parameters(suffix.ordered_encoder),
            "factorized_readout_parameter_count": count_parameters(suffix.factorized_readout),
            "total_trainable_parameter_count": count_parameters(suffix),
            "readout_zero_output_initialization": verify_zero_output_layers(suffix.factorized_readout),
        }
    assert_state_equal(shared_frontends["GRU"], shared_frontends["T0"], "GRU-vs-T0 shared frontend initialization")
    assert_state_equal(shared_frontends["GRU"], shared_frontends["T2_BENCH_ONLY"], "GRU-vs-T2 shared frontend initialization")
    readout_state = {arm: {k: v.detach().cpu().clone() for k, v in s.factorized_readout.state_dict().items()} for arm, s in suffixes.items()}
    assert_state_equal(readout_state["GRU"], readout_state["T0"], "GRU-vs-T0 readout initialization")
    assert_state_equal(readout_state["GRU"], readout_state["T2_BENCH_ONLY"], "GRU-vs-T2 readout initialization")

    equality_results = {
        arm: live_cache_suffix_equality(
            arm=arm, suffix=suffixes[arm], live_sample=first_live_sample,
            cached_sample=first_cached_sample, device=device,
        )
        for arm in suffixes
    }

    # Gradient-isolation audit uses an actual two-graph TRAIN batch only.
    row0 = next(r for r in matrix if str(r["origin_id"]) == origin0 and int(r["seed"]) == seed0)
    train_graphs0 = tuple(int(x) for x in row0["train_graph_indices"])
    benchmark_graphs = train_graphs0[:2]
    benchmark_samples = {
        task: combine_cached_graphs(cache_root, origin0, seed0, benchmark_graphs, task, device)
        for task in TASKS
    }
    gradient_results = {}
    for arm in ("GRU", "T0", "T2_BENCH_ONLY"):
        audit_suffix = construct_suffix(
            arm=arm, dims=live_dims,
            ordered_cls=ordered_module.OrderedTemporalEncoder,
            ordered_config_cls=ordered_module.OrderedTemporalEncoderConfig,
            factorized_cls=factorized_module.FactorizedTemporalSpatialReadout,
            device=device, dtype=dtype,
            encoder_seed=derived_seed("PHASE2B_GRAD_ENCODER", seed0, arm),
            readout_seed=derived_seed("PHASE2B_GRAD_COMMON_READOUT", seed0),
        )
        gradient_results[arm] = gradient_isolation_audit(
            audit_suffix, benchmark_samples, mods, seed0
        )
        del audit_suffix
        torch.cuda.empty_cache()

    # Benchmark only. No validation/development metrics are computed.
    max_train_graph_count = max(len(EXPECTED_INNER_SPLITS[o]["train"]) for o in EXPECTED_ORIGINS)
    estimated_steps_per_epoch = math.ceil(max_train_graph_count / 2)
    benchmark_rows = []
    for arm in ("GRU", "T0", "T2_BENCH_ONLY"):
        row = benchmark_suffix(
            arm=arm, dims=live_dims,
            ordered_cls=ordered_module.OrderedTemporalEncoder,
            ordered_config_cls=ordered_module.OrderedTemporalEncoderConfig,
            factorized_cls=factorized_module.FactorizedTemporalSpatialReadout,
            samples=benchmark_samples, mods=mods, device=device, dtype=dtype,
            seed=seed0, estimated_steps_per_epoch=estimated_steps_per_epoch,
        )
        benchmark_rows.append(row)
        print(
            f"BENCH {arm}: params={row['trainable_parameter_count']:,} "
            f"step={row['seconds_per_optimizer_step']:.4f}s "
            f"est10ep={row['estimated_10_epoch_seconds']:.1f}s "
            f"peak={row['peak_cuda_memory_allocated_bytes']/2**20:.1f} MiB",
            flush=True,
        )

    full_timing = None
    if args.full_train_timing:
        full_timing = full_train_only_timing(
            arm="T2_BENCH_ONLY", dims=live_dims,
            ordered_cls=ordered_module.OrderedTemporalEncoder,
            ordered_config_cls=ordered_module.OrderedTemporalEncoderConfig,
            factorized_cls=factorized_module.FactorizedTemporalSpatialReadout,
            cache_root=cache_root, origin=origin0, seed=seed0,
            train_graphs=train_graphs0, mods=mods, device=device, dtype=dtype,
        )

    cache_manifest_sha = sha256_file(cache_manifest_path)
    max_estimated_10_epoch_seconds = max(
        float(row["estimated_10_epoch_seconds"]) for row in benchmark_rows
    )
    minute_scale_threshold_seconds = 300.0
    phase2c_engineering_recommended = (
        max_estimated_10_epoch_seconds <= minute_scale_threshold_seconds
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "status": "PASS",
        "scientific_scope": {
            "architecture_selection_performed": False,
            "validation_ranking_metrics_computed": False,
            "T_star_selected": False,
            "outer_adjudication_started": False,
            "DeepSets_modified_or_trained": False,
        },
        "safety": {
            "phase2b_max_graph": PHASE2B_MAX_GRAPH,
            "maximum_graph_accessed": maximum_accessed,
            "graph_32_plus_access": False,
            "graph_44_plus_access": False,
            "test_loader_constructed": False,
            "test_evaluation_performed": False,
            "firewall_self_test": firewall_test,
        },
        "determinism": determinism,
        "source_lineage": {
            "reference_architecture_sha256": arch_hash,
            "frozen_ce_contract_sha256": EXPECTED_FROZEN_CE_CONTRACT_SHA256,
            "tract_preflight09_path": str(tract09_path),
            "tract_preflight09_sha256": sha256_file(tract09_path),
            "common_helper_path": str(common_path),
            "common_helper_sha256": sha256_file(common_path),
            "pinned_dependency_sha_audit": dependency_sha_audit,
            "phase2b_script_path": str(Path(__file__).resolve()),
            "phase2b_script_sha256": sha256_file(Path(__file__).resolve()),
            "ordered_encoder_source_path": str(ordered_source),
            "ordered_encoder_source_sha256": sha256_file(ordered_source),
            "factorized_readout_source_path": str(factorized_source),
            "factorized_readout_source_sha256": sha256_file(factorized_source),
            "trajectories": trajectory_reports,
        },
        "ordered_encoder_live_audit": ordered_parameter_report,
        "ordered_frontend_execution_audit": frontend_execution_report,
        "factorized_readout_live_audit": factorized_parameter_report,
        "live_dimensions": live_dims,
        "cache": {
            "root": str(cache_root),
            "manifest_path": str(cache_manifest_path),
            "manifest_sha256": cache_manifest_sha,
            "file_count": len(cache_manifest),
            "bytes": cache_bytes,
            "gib": cache_bytes / (1024**3),
            "generation_wall_seconds": cache_generation_seconds,
            "live_to_disk_exact": True,
            "source_tensor_fields_exact": list(COMMON_TENSOR_FIELDS + TASK_TENSOR_FIELDS),
            "hazard_invariant_common_payload_proved_before_deduplication": True,
            "tract_order_integrity": True,
            "target_alignment_integrity": True,
            "rng_isolation": True,
        },
        "fresh_suffix_initialization": {
            "arms": fresh_audits,
            "common_readout_initialization_exact_across_arms": True,
            "common_history_frontend_initialization_exact_across_arms": True,
            "factorized_output_layers_exact_zero": True,
        },
        "gradient_isolation": gradient_results,
        "live_vs_cache_fresh_suffix_equality": equality_results,
        "benchmark": {
            "engineering_only": True,
            "scientific_selection_performed": False,
            "benchmark_graphs": list(benchmark_graphs),
            "rows": benchmark_rows,
            "full_train_only_timing": full_timing,
        },
        "phase2c_readiness": {
            "recommended": phase2c_engineering_recommended,
            "engineering_minute_scale_threshold_seconds": minute_scale_threshold_seconds,
            "maximum_measured_step_based_estimated_10_epoch_seconds": max_estimated_10_epoch_seconds,
            "conditions": [
                "all Phase2B status checks passed",
                "graph-32+ firewall remained closed",
                "live-vs-cache fresh-suffix equality exact",
                "gradient isolation exact",
                "runtime judged operationally minute-scale from measured benchmark",
            ],
            "note": "This report does not freeze the Phase-2C candidate family or optimization/selection protocol.",
        },
    }
    report_path = output / "PHASE2B_ENGINEERING_REPORT.json"
    write_json(report_path, report)
    script_copy = output / Path(__file__).name
    script_copy.write_bytes(Path(__file__).read_bytes())
    manifest = {
        "schema_version": SCHEMA_VERSION + "-artifact-manifest",
        "report": {"path": str(report_path), "sha256": sha256_file(report_path)},
        "cache_manifest": {"path": str(cache_manifest_path), "sha256": cache_manifest_sha},
        "executed_script": {"path": str(script_copy), "sha256": sha256_file(script_copy)},
    }
    write_json(output / "ARTIFACT_MANIFEST.json", manifest)

    print("=" * 96)
    print("PHASE 2B ENGINEERING PREFLIGHT: PASS")
    print(f"ordered encoder params: {ordered_parameter_report['parameter_count']:,}")
    print(f"legacy discrepancy resolved by value_projection: {ordered_parameter_report['difference']:,}")
    print(f"factorized readout params: {factorized_parameter_report['parameter_count']:,}")
    print(f"maximum graph accessed: {maximum_accessed} (graph 32+ access: NO)")
    print(f"cache: {cache_bytes/1024**3:.3f} GiB in {cache_generation_seconds:.1f}s")
    print(
        "Phase 2C engineering authorization recommendation: "
        + ("YES" if phase2c_engineering_recommended else "NO")
        + f" (max est. 10-epoch run {max_estimated_10_epoch_seconds:.1f}s; "
          f"engineering threshold {minute_scale_threshold_seconds:.0f}s)"
    )
    print(f"report: {report_path}")
    print(f"report sha256: {sha256_file(report_path)}")
    print("validation architecture comparison performed: NO")
    print("T*: NOT SELECTED")
    print("TEST ACCESS: NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
