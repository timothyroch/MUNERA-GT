#!/usr/bin/env python3
"""
09a_tract_set_preflight_and_freeze_v1_2.py

Live preflight, deterministic cache materialization, CUDA benchmark, and
prospective freeze for the P1 tract-set interaction experiment.

Scientific hypothesis
---------------------
Can learned permutation-equivariant content-dependent interaction across tracts
add predictive value where fixed graph topology did not?

Frozen baseline
---------------
The paired trained F_cap epoch-9 checkpoint from the completed frozen-CE
residual campaign. F_cap is never retrained in this experiment.

New arms
--------
S_DS   = frozen F_cap + exactly matched DeepSets residual
S_ATTN = frozen F_cap + Set-Transformer residual

Both branches operate on the native pre-tract-readout tensor

    x_i = [graph_state ; ordered_state ; autoregressive_state ; hazard_query]

and may only modify the centered tract coordinate. The month coordinate is
unchanged. The native width is audited from the frozen F_cap runtime/checkpoint
before branch construction (current authoritative lineage: 320 = 64 + 128 +
64 + 64), and the two new branches are required to have exactly equal trainable
parameter counts. Three hazard gates are initialized to exact zero. Added-branch
dropout is zero.

No new branch receives adjacency, graph edges, tract IDs, coordinates,
positional embeddings, or spatial-distance bias. This is NOT a geography-free
claim: x_i contains the frozen graph_state and may contain geographic/terrain/
hydrologic information encoded upstream.

Primary architecture authorization (all six required)
------------------------------------------------------
    S_attn - F_cap > 0 overall, RO1, RO2
    S_attn - S_DS   > 0 overall, RO1, RO2

Prospective mechanistic claim rule (separate from architecture authorization)
--------------------------------------------------------------------------
After training, same-checkpoint uniform-attention intervention:
    S_attn_full - S_attn_uniform > 0 overall, RO1, RO2
This is required only for an explicit claim that query-dependent/content-
dependent tract routing itself is useful.

This preflight:
- executes NO scientific optimizer step;
- uses training examples only for liveness/equivariance/benchmark audits;
- materializes deterministic frozen F_cap caches for the already-frozen
  training graph indices only; validation is neither cached nor inferred before
  the prospective freeze;
- never touches the sealed test axis.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import random
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SCRIPT_VERSION = "1.2.0"

# Frozen prior lineage.
EXPECTED_FROZEN_CE_CONTRACT_SHA256 = (
    "b59e1f0c502ed8a904fc93f6b97b379104a0cf42afb903521c8fe793deef5ece"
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
EXPECTED_FACTORIAL_FREEZE_SHA256 = (
    "26712bd4ed39ecbb35da9f8fd5a3f7e0d3208f2d1e45c90936966143c553f8d3"
)
EXPECTED_COMMON_SHA256 = (
    "acc0384952c7c50fbeea6f02c8d184c383ee87534665bb3d1e089571d4df9dec"
)
EXPECTED_CANARY_CONTRACT_SHA256 = (
    "1c072533834e2b69d9ca157d9df670375657c00e4e99b0586b5e581fa39cc666"
)
EXPECTED_A_ARCH_SHA256 = (
    "9a8a5b510323ed1d3d72d2c798ddbbece72c8f1a5112f920a40c50dcf1105f19"
)

MODEL_PACKAGE = "urban_resilience_models.v2_hazard_conditioned_functional_ugnn"
MEMORY_BASE = MODEL_PACKAGE + ".memory"

TASKS = ("H1", "H2", "H3")
ORIGINS = ("RO1_2024_JAN_APR", "RO2_2024_MAY_AUG")
F_CAP_ARM = "F_CAP_FROZEN_CE_POINTWISE_RESIDUAL"
S_DS_ARM = "S_DS_FROZEN_FCAP_DEEPSETS_RESIDUAL"
S_ATTN_ARM = "S_ATTN_FROZEN_FCAP_SET_TRANSFORMER_RESIDUAL"
NEW_ARMS = (S_DS_ARM, S_ATTN_ARM)

ORIGINAL_PROPOSED_INPUT_DIM = 384
LATENT_DIM = 64
SET_ATTN_HEADS = 4
SET_ATTN_FF = 256
DS_LOCAL_HIDDEN = 192
DS_GLOBAL_HIDDEN = 128
ORIGINAL_PROPOSED_BRANCH_PARAMETER_COUNT = 75_588
ZERO_DROPOUT = 0.0
PERM_ATOL = 2.0e-6
PERM_RTOL = 2.0e-6
TRACTS_PER_GRAPH = 484
PRIMARY_EPOCH = 9
EPOCHS = 10
FORBIDDEN_TEST_GRAPH_START = 52
BENCHMARK_WARMUP = 10
BENCHMARK_REPEATS = 50

# -----------------------------------------------------------------------------
# Basic I/O / hashing / determinism
# -----------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    x = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(json.dumps(list(x.shape)).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False, default=str,
    )


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def split_period_qualified_node_ids(
    external_node_ids: Sequence[Any], expected_period: str
) -> tuple[list[str], list[str]]:
    """Validate ``{target_period_month}::{zone_id}`` IDs without reordering nodes.

    The G2.2 adapter intentionally period-qualifies external node IDs, so full
    identifiers differ across graph months.  The scientifically relevant
    cross-month identity/order invariant is the 484-zone suffix sequence in the
    native tensor order.  This helper validates the period prefix and returns
    both the untouched full IDs and their tract identity suffixes.
    """
    full_ids = [str(x) for x in external_node_ids]
    if len(full_ids) != TRACTS_PER_GRAPH or len(set(full_ids)) != TRACTS_PER_GRAPH:
        raise RuntimeError("Expected 484 unique period-qualified external node IDs.")
    zone_ids: list[str] = []
    for raw in full_ids:
        prefix, sep, zone_id = raw.partition("::")
        if not sep or not zone_id:
            raise RuntimeError(
                f"External node ID does not follow '{{target_period_month}}::{{zone_id}}': {raw!r}"
            )
        if prefix != str(expected_period):
            raise RuntimeError(
                f"External node ID period prefix {prefix!r} != graph period {expected_period!r}."
            )
        zone_ids.append(zone_id)
    if len(set(zone_ids)) != TRACTS_PER_GRAPH:
        raise RuntimeError("Expected 484 unique tract zone IDs after removing period prefix.")
    return full_ids, zone_ids


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise RuntimeError(f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def configure_determinism(device: torch.device) -> dict[str, Any]:
    if device.type == "cuda":
        cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if cfg not in {":4096:8", ":16:8"}:
            raise RuntimeError(
                "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts."
            )
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda" else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def capture_rng() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": copy.deepcopy(np.random.get_state()),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [x.clone() for x in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available() else None,
    }


def rng_fingerprint(state: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(repr(state["python"]).encode())
    ns = state["numpy"]
    h.update(str(ns[0]).encode())
    h.update(np.asarray(ns[1]).tobytes())
    h.update(str(ns[2:]).encode())
    h.update(state["torch_cpu"].cpu().numpy().tobytes())
    if state["torch_cuda"] is not None:
        for x in state["torch_cuda"]:
            h.update(x.cpu().numpy().tobytes())
    return h.hexdigest()


def restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def derived_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def construct_isolated(factory, seed: int):
    before = capture_rng()
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        obj = factory()
    finally:
        restore_rng(before)
    after = capture_rng()
    if rng_fingerprint(before) != rng_fingerprint(after):
        raise RuntimeError("Construction RNG isolation failed.")
    return obj


def no_test_flags(obj: Mapping[str, Any], label: str) -> None:
    for key in (
        "test_access", "test_loader_constructed", "test_targets_accessed",
        "test_predictions_generated", "test_evaluation_performed",
    ):
        if bool(obj.get(key, False)):
            raise RuntimeError(f"{label}: forbidden test flag true: {key}")


# -----------------------------------------------------------------------------
# Exact matched branches
# -----------------------------------------------------------------------------


def graph_center(
    values: torch.Tensor,
    membership: torch.Tensor,
    graph_count: int,
    aggregation_mask: torch.Tensor | None,
) -> torch.Tensor:
    if values.ndim != 2 or values.shape[1] != 1:
        raise ValueError("values must have shape [node,1]")
    if membership.ndim != 1 or membership.shape[0] != values.shape[0]:
        raise ValueError("membership shape mismatch")
    mask = (
        torch.ones(values.shape[0], dtype=torch.bool, device=values.device)
        if aggregation_mask is None else aggregation_mask.to(torch.bool)
    )
    if mask.ndim != 1 or mask.shape[0] != values.shape[0]:
        raise ValueError("aggregation_mask shape mismatch")
    out = torch.empty_like(values)
    for g in range(int(graph_count)):
        idx = membership.eq(g)
        valid = idx & mask
        if int(valid.sum().item()) <= 0:
            raise RuntimeError(f"Graph {g} has no aggregation-valid tracts.")
        mu = values[valid].mean(dim=0, keepdim=True)
        out[idx] = values[idx] - mu
    return out


class _HazardGatedSetResidual(nn.Module):
    kind: str

    def __init__(self) -> None:
        super().__init__()
        self.gates = nn.ParameterDict({
            task: nn.Parameter(torch.zeros(1)) for task in TASKS
        })

    def processor_raw(
        self,
        x: torch.Tensor,
        membership: torch.Tensor,
        *,
        attention_mode: str = "full",
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        *,
        x: torch.Tensor,
        membership: torch.Tensor,
        graph_count: int,
        aggregation_mask: torch.Tensor | None,
        task: str,
        base_month: torch.Tensor,
        base_tract: torch.Tensor,
        attention_mode: str = "full",
    ) -> dict[str, torch.Tensor]:
        if task not in TASKS:
            raise ValueError(f"Unknown task {task}")
        raw = self.processor_raw(
            x, membership, attention_mode=attention_mode
        )
        centered = graph_center(raw, membership, graph_count, aggregation_mask)
        alpha = torch.tanh(self.gates[task])
        tract = base_tract + alpha * centered
        month_per_node = base_month[membership]
        prediction = torch.expm1(
            (month_per_node + tract).clamp(min=0.0, max=12.0)
        )
        return {
            "raw_residual": raw,
            "centered_residual": centered,
            "alpha": alpha,
            "tract_score": tract,
            "prediction": prediction,
        }


class SetTransformerResidual(_HazardGatedSetResidual):
    """One permutation-equivariant SAB, no positional/geographic inputs."""

    kind = "set_transformer"

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if int(input_dim) <= 0:
            raise ValueError("input_dim must be positive")
        self.input_dim = int(input_dim)
        self.input_ln = nn.LayerNorm(self.input_dim)
        self.input_proj = nn.Linear(self.input_dim, LATENT_DIM)
        self.ln_attn = nn.LayerNorm(LATENT_DIM)
        self.attn = nn.MultiheadAttention(
            LATENT_DIM,
            SET_ATTN_HEADS,
            dropout=ZERO_DROPOUT,
            batch_first=True,
        )
        self.ln_ff = nn.LayerNorm(LATENT_DIM)
        self.ff1 = nn.Linear(LATENT_DIM, SET_ATTN_FF)
        self.ff2 = nn.Linear(SET_ATTN_FF, LATENT_DIM)
        self.output_ln = nn.LayerNorm(LATENT_DIM)
        self.output = nn.Linear(LATENT_DIM, 1)

    def _uniform_attention(self, q: torch.Tensor) -> torch.Tensor:
        # Content-independent uniform routing while preserving trained V/out proj.
        d = int(self.attn.embed_dim)
        w = self.attn.in_proj_weight
        b = self.attn.in_proj_bias
        v = F.linear(
            q,
            w[2 * d : 3 * d],
            None if b is None else b[2 * d : 3 * d],
        )
        pooled = v.mean(dim=1, keepdim=True).expand_as(v)
        return F.linear(
            pooled,
            self.attn.out_proj.weight,
            self.attn.out_proj.bias,
        )

    def processor_raw(
        self,
        x: torch.Tensor,
        membership: torch.Tensor,
        *,
        attention_mode: str = "full",
    ) -> torch.Tensor:
        if x.ndim != 2 or int(x.shape[1]) != self.input_dim:
            raise ValueError(f"x must be [node,{self.input_dim}]")
        if attention_mode not in {"full", "uniform"}:
            raise ValueError("attention_mode must be full or uniform")
        outputs = torch.empty(
            (x.shape[0], 1), device=x.device, dtype=x.dtype
        )
        graph_ids = torch.unique(membership, sorted=True)
        for g in graph_ids.tolist():
            idx = membership.eq(int(g))
            xg = x[idx]
            h = self.input_proj(self.input_ln(xg)).unsqueeze(0)
            q = self.ln_attn(h)
            if attention_mode == "full":
                a, _ = self.attn(q, q, q, need_weights=False)
            else:
                a = self._uniform_attention(q)
            u = h + a
            ff = self.ff2(F.gelu(self.ff1(self.ln_ff(u)), approximate="none"))
            z = u + ff
            outputs[idx] = self.output(self.output_ln(z.squeeze(0)))
        return outputs


class DeepSetsResidual(_HazardGatedSetResidual):
    """Permutation-equivariant whole-set control with invariant mean context."""

    kind = "deepsets"

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if int(input_dim) <= 0:
            raise ValueError("input_dim must be positive")
        self.input_dim = int(input_dim)
        self.input_ln = nn.LayerNorm(self.input_dim)
        self.input_proj = nn.Linear(self.input_dim, LATENT_DIM)

        self.local_ln = nn.LayerNorm(LATENT_DIM)
        self.local1 = nn.Linear(LATENT_DIM, DS_LOCAL_HIDDEN)
        self.local2 = nn.Linear(DS_LOCAL_HIDDEN, LATENT_DIM)

        self.global_ln = nn.LayerNorm(LATENT_DIM * 2)
        self.global1 = nn.Linear(LATENT_DIM * 2, DS_GLOBAL_HIDDEN)
        self.global2 = nn.Linear(DS_GLOBAL_HIDDEN, LATENT_DIM)

        self.output_ln = nn.LayerNorm(LATENT_DIM)
        self.output = nn.Linear(LATENT_DIM, 1)

    def processor_raw(
        self,
        x: torch.Tensor,
        membership: torch.Tensor,
        *,
        attention_mode: str = "full",
    ) -> torch.Tensor:
        if attention_mode != "full":
            raise ValueError("DeepSets has no attention intervention mode.")
        if x.ndim != 2 or int(x.shape[1]) != self.input_dim:
            raise ValueError(f"x must be [node,{self.input_dim}]")
        outputs = torch.empty(
            (x.shape[0], 1), device=x.device, dtype=x.dtype
        )
        graph_ids = torch.unique(membership, sorted=True)
        for g in graph_ids.tolist():
            idx = membership.eq(int(g))
            xg = x[idx]
            h = self.input_proj(self.input_ln(xg))
            e = h + self.local2(
                F.gelu(self.local1(self.local_ln(h)), approximate="none")
            )
            pooled = e.mean(dim=0, keepdim=True).expand_as(e)
            c = torch.cat([e, pooled], dim=-1)
            r = e + self.global2(
                F.gelu(self.global1(self.global_ln(c)), approximate="none")
            )
            outputs[idx] = self.output(self.output_ln(r))
        return outputs


def branch_for_arm(
    arm: str, *, input_dim: int, device: torch.device, dtype: torch.dtype
) -> nn.Module:
    cls = DeepSetsResidual if arm == S_DS_ARM else SetTransformerResidual
    if arm not in NEW_ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    return cls(int(input_dim)).to(device=device, dtype=dtype)


def parameter_count(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters() if p.requires_grad)


def parameter_fingerprint(module: nn.Module) -> str:
    rows = []
    for name, p in sorted(module.named_parameters()):
        rows.append((name, tensor_sha256(p)))
    return canonical_hash(rows)


# -----------------------------------------------------------------------------
# Prior F_cap runtime/checkpoint loading
# -----------------------------------------------------------------------------


def load_fcap_checkpoint(
    checkpoint: Path,
    *,
    bundle: Any,
    run_id: str,
    identity_sha: str,
) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != "p1-frozen-ce-residual-checkpoint-v1":
        raise RuntimeError(f"{run_id}: unexpected F_cap checkpoint schema.")
    if int(payload.get("epoch", -1)) != PRIMARY_EPOCH:
        raise RuntimeError(f"{run_id}: expected epoch-9 F_cap checkpoint.")
    meta = payload.get("metadata", {})
    if meta.get("run_id") != run_id:
        raise RuntimeError(f"{run_id}: checkpoint run-id mismatch.")
    if meta.get("identity_sha256") != identity_sha:
        raise RuntimeError(f"{run_id}: checkpoint identity mismatch.")
    if meta.get("contract_sha256") != EXPECTED_FROZEN_CE_CONTRACT_SHA256:
        raise RuntimeError(f"{run_id}: source contract mismatch.")
    no_test_flags(meta, run_id + ".checkpoint")
    modules = bundle.state_modules()
    saved = payload["state_modules"]
    if set(modules) != set(saved):
        raise RuntimeError(f"{run_id}: F_cap state-module schema changed.")
    for name, module in modules.items():
        module.load_state_dict(saved[name], strict=True)
    bundle.train(False)
    return payload


def build_loaded_fcap_runtime(
    *,
    row: Mapping[str, Any],
    contract_sha_runtime: str,
    scientific_dir: Path,
    repo: Path,
    common: Any,
    canary_preflight: Any,
    canary_runner: Any,
    factorial: Any,
    hybrid: Any,
    preflight07: Any,
    runner07: Any,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    arch: Any,
    canary_contract: Mapping[str, Any],
    provenance_module: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Mapping[str, Any], str, Path, dict[str, Any]]:
    origin = str(row["origin_id"])
    seed = int(row["seed"])
    run_id = str(row["F_cap_run_id"])
    run_dir = scientific_dir / "runs" / run_id
    completed = read_json(run_dir / "COMPLETED.json")
    identity = read_json(run_dir / "RUN_IDENTITY.json")
    if completed.get("status") != "COMPLETED":
        raise RuntimeError(f"{run_id}: source F_cap run incomplete.")
    if completed.get("contract_sha256") != EXPECTED_FROZEN_CE_CONTRACT_SHA256:
        raise RuntimeError(f"{run_id}: source completion contract mismatch.")
    if completed.get("CE_reference_retrained") is not False:
        raise RuntimeError(f"{run_id}: source says CE was retrained.")
    no_test_flags(completed, run_id + ".COMPLETED")
    no_test_flags(identity, run_id + ".RUN_IDENTITY")

    runtime_row = dict(row)
    runtime_row["contract_sha256_runtime"] = contract_sha_runtime
    # runner07 treatment hash only uses this field; source checkpoint identity is
    # independently pinned/verified below.
    runtime, fcap_branch, _ = runner07.build_runtime(
        arm=F_CAP_ARM,
        row=runtime_row,
        repo=repo,
        common=common,
        canary_preflight=canary_preflight,
        canary_runner=canary_runner,
        factorial=factorial,
        hybrid=hybrid,
        preflight07=preflight07,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        canary_contract=canary_contract,
        provenance_module=provenance_module,
        device=device,
        dtype=dtype,
    )
    checkpoint = run_dir / "checkpoints" / "epoch_0009.pt"
    payload = load_fcap_checkpoint(
        checkpoint,
        bundle=runtime["bundle"],
        run_id=run_id,
        identity_sha=identity["identity_sha256"],
    )

    # Freeze the complete already-trained F_cap runtime. New tract-set branches
    # are external to this bundle during cache/training preflight.
    for _, p in preflight07.bundle_named_parameters(runtime["bundle"]):
        p.requires_grad_(False)
        p.grad = None
    runtime["bundle"].train(False)
    if any(p.requires_grad for p in runtime["bundle"].parameters()):
        raise RuntimeError(f"{run_id}: source F_cap runtime not completely frozen.")
    return runtime, run_id, checkpoint, payload


# -----------------------------------------------------------------------------
# Live factorized interface capture / branch insertion
# -----------------------------------------------------------------------------


def extract_factorized_result(run: Any) -> Any:
    candidates: dict[int, Any] = {}
    seen: set[int] = set()

    def visit(obj: Any, depth: int) -> None:
        if obj is None or depth > 8:
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if all(hasattr(obj, name) for name in (
            "prediction", "ranking_score", "predicted_month_level",
            "predicted_tract_score", "fused_node_state",
        )):
            candidates[oid] = obj
            return
        if dataclasses.is_dataclass(obj):
            for field in dataclasses.fields(obj):
                try:
                    visit(getattr(obj, field.name), depth + 1)
                except Exception:
                    pass
        elif isinstance(obj, Mapping):
            for v in obj.values():
                visit(v, depth + 1)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                visit(v, depth + 1)

    visit(run, 0)
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one FactorizedReadoutResult; found {len(candidates)}."
        )
    return next(iter(candidates.values()))


class FactorizedCapture:
    """Capture the exact tensor consumed by the native tract-ranking branch."""

    def __init__(self, specialist: nn.Module):
        self.specialist = specialist
        self.fr = specialist.factorized_readout
        self.original = self.fr.forward
        self.last: dict[str, Any] | None = None
        self._tract_pre_hook = None
        self._pending_tract_input: torch.Tensor | None = None

    def install(self) -> None:
        audit = self

        def tract_pre_hook(_module, inputs):
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise RuntimeError("tract_ranking_branch input signature changed.")
            audit._pending_tract_input = inputs[0].detach().clone()

        self._tract_pre_hook = self.fr.tract_ranking_branch.register_forward_pre_hook(
            tract_pre_hook
        )

        def wrapped(this, *args, **kwargs):
            graph = kwargs.get("graph_state")
            ordered = kwargs.get("ordered_state")
            ar = kwargs.get("autoregressive_state")
            query = kwargs.get("hazard_query_state")
            membership = kwargs.get("node_batch_index")
            graph_count = kwargs.get("graph_count")
            aggregation_mask = kwargs.get("aggregation_mask")
            required = (graph, ordered, ar, query, membership)
            if any(not isinstance(x, torch.Tensor) for x in required):
                raise RuntimeError("Factorized readout interface signature changed.")

            expected_fused = torch.cat([graph, ordered, ar, query], dim=-1)
            audit._pending_tract_input = None
            result = audit.original(*args, **kwargs)
            tract_input = audit._pending_tract_input
            if tract_input is None:
                raise RuntimeError("Native tract_ranking_branch pre-hook did not fire.")
            if not torch.equal(tract_input, expected_fused):
                raise RuntimeError(
                    "Native tract_ranking_branch input != four-way factorized concatenation."
                )
            if not hasattr(result, "fused_node_state") or not torch.equal(
                result.fused_node_state, tract_input
            ):
                raise RuntimeError(
                    "FactorizedReadoutResult.fused_node_state != native tract branch input."
                )
            audit.last = {
                "graph_state": graph.detach().clone(),
                "ordered_state": ordered.detach().clone(),
                "autoregressive_state": ar.detach().clone(),
                "hazard_query_state": query.detach().clone(),
                "tract_branch_input": tract_input,
                "membership": membership.detach().clone(),
                "graph_count": int(graph_count),
                "aggregation_mask": None if aggregation_mask is None
                else aggregation_mask.detach().clone(),
                "result": result,
            }
            return result

        self.fr.forward = types.MethodType(wrapped, self.fr)

    def uninstall(self) -> None:
        self.fr.forward = self.original
        if self._tract_pre_hook is not None:
            self._tract_pre_hook.remove()
            self._tract_pre_hook = None


def install_live_branch(
    *,
    runtime: Mapping[str, Any],
    branch: _HazardGatedSetResidual,
    hybrid: Any,
    attention_mode: str = "full",
) -> dict[str, Any]:
    """Patch only the factorized readout output; infer task at source boundary."""
    specialist = runtime["bundle"].complete_model
    fr = specialist.factorized_readout
    original_fr = fr.forward
    original_fw = specialist.forward_with_run
    state = {"task": None}

    def fw_wrapped(this, source, *args, **kwargs):
        task, _stable = hybrid.infer_task_from_source(source)
        state["task"] = task
        try:
            return original_fw(source, *args, **kwargs)
        finally:
            state["task"] = None

    def fr_wrapped(this, *args, **kwargs):
        result = original_fr(*args, **kwargs)
        task = state["task"]
        if task not in TASKS:
            raise RuntimeError("Live tract-set branch could not resolve task.")
        fused = result.fused_node_state
        if not isinstance(fused, torch.Tensor) or fused.ndim != 2:
            raise RuntimeError("Native fused_node_state contract changed.")
        if int(fused.shape[1]) != int(branch.input_dim):
            raise RuntimeError(
                f"Live fused-node width {int(fused.shape[1])} != frozen branch "
                f"input_dim {int(branch.input_dim)}."
            )
        out = branch(
            x=fused,
            membership=kwargs["node_batch_index"],
            graph_count=int(kwargs["graph_count"]),
            aggregation_mask=kwargs.get("aggregation_mask"),
            task=task,
            base_month=result.predicted_month_level,
            base_tract=result.predicted_tract_score,
            attention_mode=attention_mode,
        )
        if not dataclasses.is_dataclass(result):
            raise RuntimeError("Factorized readout result is no longer a dataclass.")
        return dataclasses.replace(
            result,
            prediction=out["prediction"],
            ranking_score=out["tract_score"],
            predicted_tract_score=out["tract_score"],
        )

    specialist.forward_with_run = types.MethodType(fw_wrapped, specialist)
    fr.forward = types.MethodType(fr_wrapped, fr)
    return {
        "specialist": specialist,
        "factorized_readout": fr,
        "original_forward_with_run": original_fw,
        "original_factorized_forward": original_fr,
    }


def uninstall_live_branch(handle: Mapping[str, Any]) -> None:
    handle["specialist"].forward_with_run = handle["original_forward_with_run"]
    handle["factorized_readout"].forward = handle["original_factorized_forward"]


# -----------------------------------------------------------------------------
# Cache
# -----------------------------------------------------------------------------


def cache_file_path(cache_root: Path, origin: str, seed: int, task: str, graph: int) -> Path:
    return cache_root / f"{origin}__s{seed}" / task / f"graph_{graph:04d}.pt"


def cache_tensor_fields() -> tuple[str, ...]:
    return (
        "x", "base_month", "base_tract", "baseline_prediction", "target",
        "target_mask", "membership", "aggregation_mask",
    )


def save_cache_exact(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    for name in cache_tensor_fields():
        a = payload[name].detach().cpu()
        b = loaded[name]
        if not torch.equal(a, b):
            raise RuntimeError(f"Cache round-trip tensor mismatch: {path}/{name}")
    if list(payload["external_node_ids"]) != list(loaded["external_node_ids"]):
        raise RuntimeError(f"Cache node-id round-trip mismatch: {path}")
    return {
        "path": str(path),
        "file_sha256": sha256_file(path),
        "tensor_sha256": {
            name: tensor_sha256(payload[name]) for name in cache_tensor_fields()
        },
        "external_node_ids_sha256": canonical_hash(list(payload["external_node_ids"])),
    }


def load_cache(path: Path, device: torch.device | None = None) -> dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if device is not None:
        for name in cache_tensor_fields():
            obj[name] = obj[name].to(device)
    return obj


def combine_cached_graphs(
    *,
    cache_root: Path,
    origin: str,
    seed: int,
    task: str,
    graphs: Sequence[int],
    device: torch.device,
) -> dict[str, Any]:
    items = [load_cache(cache_file_path(cache_root, origin, seed, task, int(g)))
             for g in graphs]
    xs, tracts, preds, ys, masks, aggs = [], [], [], [], [], []
    months = []
    membership = []
    ext = []
    for local_g, item in enumerate(items):
        xs.append(item["x"])
        tracts.append(item["base_tract"])
        preds.append(item["baseline_prediction"])
        ys.append(item["target"])
        masks.append(item["target_mask"])
        aggs.append(item["aggregation_mask"])
        months.append(item["base_month"])
        membership.append(torch.full(
            (item["x"].shape[0],), local_g, dtype=torch.long
        ))
        ext.extend(item["external_node_ids"])
    return {
        "x": torch.cat(xs, dim=0).to(device),
        "base_month": torch.cat(months, dim=0).to(device),
        "base_tract": torch.cat(tracts, dim=0).to(device),
        "baseline_prediction": torch.cat(preds, dim=0).to(device),
        "target": torch.cat(ys, dim=0).to(device),
        "target_mask": torch.cat(masks, dim=0).to(device),
        "membership": torch.cat(membership, dim=0).to(device),
        "aggregation_mask": torch.cat(aggs, dim=0).to(device),
        "graph_count": len(items),
        "external_node_ids": ext,
    }


def reconstruct_baseline(cache: Mapping[str, Any]) -> torch.Tensor:
    return torch.expm1(
        (cache["base_month"][cache["membership"]] + cache["base_tract"])
        .clamp(min=0.0, max=12.0)
    )


# -----------------------------------------------------------------------------
# Audits
# -----------------------------------------------------------------------------


def branch_capacity_audit(
    input_dim: int, device: torch.device, dtype: torch.dtype
) -> dict[str, Any]:
    rows = {}
    for arm in NEW_ARMS:
        b = construct_isolated(
            lambda arm=arm: branch_for_arm(
                arm, input_dim=int(input_dim), device=device, dtype=dtype
            ),
            derived_seed("TRACT_SET_CAPACITY", arm, int(input_dim)),
        )
        rows[arm] = {
            "parameter_count": parameter_count(b),
            "parameter_fingerprint": parameter_fingerprint(b),
            "dropout_modules": [
                {"name": name, "p": float(module.p)}
                for name, module in b.named_modules()
                if isinstance(module, nn.Dropout)
            ],
            "mha_dropout": float(b.attn.dropout)
            if isinstance(b, SetTransformerResidual) else None,
        }
        if rows[arm]["dropout_modules"]:
            raise RuntimeError(f"{arm}: unexpected Dropout module.")
        if rows[arm]["mha_dropout"] not in (None, 0.0):
            raise RuntimeError(f"{arm}: MHA dropout is nonzero.")
    if rows[S_DS_ARM]["parameter_count"] != rows[S_ATTN_ARM]["parameter_count"]:
        raise RuntimeError("Exact capacity matching failed.")
    matched = int(rows[S_DS_ARM]["parameter_count"])
    return {
        "status": "PASS",
        "matched_trainable_parameters_each": matched,
        "exactly_equal": True,
        "native_input_dim": int(input_dim),
        "original_proposal_input_dim": ORIGINAL_PROPOSED_INPUT_DIM,
        "original_proposal_parameter_count_each": ORIGINAL_PROPOSED_BRANCH_PARAMETER_COUNT,
        "pre_freeze_correction_reason": (
            "authoritative frozen F_cap runtime/checkpoint has 320-d native tract "
            "input; earlier 384-d design incorrectly assumed a 128-d AR state"
        ),
        "rows": rows,
    }


def branch_rng_audit(branch: nn.Module, sample: Mapping[str, Any], task: str) -> dict[str, Any]:
    branch.eval()
    before = capture_rng()
    with torch.no_grad():
        _ = branch(
            x=sample["x"], membership=sample["membership"],
            graph_count=int(sample["graph_count"]),
            aggregation_mask=sample["aggregation_mask"], task=task,
            base_month=sample["base_month"], base_tract=sample["base_tract"],
        )
    after = capture_rng()
    same = rng_fingerprint(before) == rng_fingerprint(after)
    if not same:
        raise RuntimeError("Added branch forward advanced global RNG.")
    return {"status": "PASS", "global_rng_unchanged": True}


def permutation_audit(
    branch: _HazardGatedSetResidual,
    sample: Mapping[str, Any],
    *,
    task: str,
    seed: int,
) -> dict[str, Any]:
    branch.eval()
    x = sample["x"]
    membership = sample["membership"]
    agg = sample["aggregation_mask"]
    base_tract = sample["base_tract"]
    base_month = sample["base_month"]
    if int(sample["graph_count"]) != 1:
        raise RuntimeError("Permutation audit expects one graph.")
    # Give the gate a nonzero diagnostic value so reconstruction/effect is live.
    original_gate = branch.gates[task].detach().clone()
    with torch.no_grad():
        branch.gates[task].fill_(0.173)
        ref = branch(
            x=x, membership=membership, graph_count=1, aggregation_mask=agg,
            task=task, base_month=base_month, base_tract=base_tract,
        )
    rows = []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    for k in range(3):
        perm_cpu = torch.randperm(x.shape[0], generator=gen)
        perm = perm_cpu.to(x.device)
        inv = torch.argsort(perm)
        with torch.no_grad():
            got = branch(
                x=x[perm], membership=membership[perm], graph_count=1,
                aggregation_mask=agg[perm], task=task,
                base_month=base_month, base_tract=base_tract[perm],
            )
        for key in ("raw_residual", "centered_residual", "tract_score", "prediction"):
            a = ref[key]
            b = got[key][inv]
            if not torch.allclose(a, b, atol=PERM_ATOL, rtol=PERM_RTOL):
                max_abs = float(torch.max(torch.abs(a - b)).detach().cpu().item())
                raise RuntimeError(
                    f"{branch.kind}/{key}: permutation equivariance failed; "
                    f"max_abs={max_abs}"
                )
        rows.append({
            "permutation_index": k,
            "raw_max_abs": float(torch.max(torch.abs(
                ref["raw_residual"] - got["raw_residual"][inv]
            )).detach().cpu().item()),
            "centered_max_abs": float(torch.max(torch.abs(
                ref["centered_residual"] - got["centered_residual"][inv]
            )).detach().cpu().item()),
            "prediction_max_abs": float(torch.max(torch.abs(
                ref["prediction"] - got["prediction"][inv]
            )).detach().cpu().item()),
        })
    with torch.no_grad():
        branch.gates[task].copy_(original_gate)
    return {
        "status": "PASS",
        "atol": PERM_ATOL,
        "rtol": PERM_RTOL,
        "three_random_permutations": rows,
        "raw_centered_reconstruction_equivariant": True,
    }


def zero_gate_equivalence(
    branch: _HazardGatedSetResidual,
    sample: Mapping[str, Any],
    task: str,
) -> dict[str, Any]:
    branch.eval()
    for gate in branch.gates.values():
        if not torch.equal(gate.detach(), torch.zeros_like(gate.detach())):
            raise RuntimeError("Branch gate no longer exact zero at initialization.")
    with torch.no_grad():
        out = branch(
            x=sample["x"], membership=sample["membership"],
            graph_count=int(sample["graph_count"]),
            aggregation_mask=sample["aggregation_mask"], task=task,
            base_month=sample["base_month"], base_tract=sample["base_tract"],
        )
    if not torch.equal(out["tract_score"], sample["base_tract"]):
        raise RuntimeError("Zero-gate ranking != frozen F_cap exactly.")
    if not torch.equal(out["prediction"], sample["baseline_prediction"]):
        max_abs = float(torch.max(torch.abs(
            out["prediction"] - sample["baseline_prediction"]
        )).detach().cpu().item())
        raise RuntimeError(
            f"Zero-gate prediction != frozen F_cap exactly; max_abs={max_abs}"
        )
    return {
        "status": "PASS",
        "ranking_exact": True,
        "prediction_exact": True,
    }


def cached_loss(
    *,
    branch: _HazardGatedSetResidual,
    samples: Mapping[str, Mapping[str, Any]],
    mods: Mapping[str, Any],
    seed: int,
    global_step: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    losses = []
    detail = {}
    for ti, task in enumerate(TASKS):
        s = samples[task]
        out = branch(
            x=s["x"], membership=s["membership"], graph_count=int(s["graph_count"]),
            aggregation_mask=s["aggregation_mask"], task=task,
            base_month=s["base_month"], base_tract=s["base_tract"],
        )
        cfg = mods["losses"].CompositeRankingLossConfig(random_seed=seed)
        loss = mods["losses"].composite_temporal_ranking_loss(
            out["prediction"], out["tract_score"], s["target"], s["target_mask"],
            s["membership"], config=cfg, sampling_step=global_step * 3 + ti,
        )
        losses.append(loss.total)
        detail[task] = float(loss.total.detach().cpu().item())
    total = sum(losses) / 3.0
    return total, detail


def gradient_liveness_audit(
    *,
    branch: _HazardGatedSetResidual,
    samples: Mapping[str, Mapping[str, Any]],
    mods: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    branch.train(True)
    for p in branch.parameters():
        p.grad = None
    total, detail = cached_loss(
        branch=branch, samples=samples, mods=mods, seed=seed, global_step=0
    )
    total.backward()
    gate_ids = {id(p) for p in branch.gates.values()}
    gate_sq = 0.0
    proc_sq = 0.0
    for p in branch.parameters():
        if p.grad is None:
            continue
        val = float(p.grad.detach().float().square().sum().cpu().item())
        if id(p) in gate_ids:
            gate_sq += val
        else:
            proc_sq += val
    # Processor gradient is mathematically exact zero behind the closed gate.
    if proc_sq != 0.0:
        raise RuntimeError("Processor gradient is nonzero at exact closed gate.")
    # Gate loss-gradient can cancel on a particular batch; structural derivative
    # is audited separately by the nonzero centered residual norm.
    structural = {}
    with torch.no_grad():
        for task in TASKS:
            s = samples[task]
            raw = branch.processor_raw(s["x"], s["membership"])
            centered = graph_center(
                raw, s["membership"], int(s["graph_count"]), s["aggregation_mask"]
            )
            structural[task] = float(centered.double().square().sum().sqrt().cpu().item())
            if structural[task] <= 0.0:
                raise RuntimeError(f"{branch.kind}/{task}: structurally dead branch.")
    return {
        "status": "PASS",
        "loss": float(total.detach().cpu().item()),
        "per_task_loss": detail,
        "gate_gradient_norm": math.sqrt(gate_sq),
        "processor_gradient_norm_exact_zero": math.sqrt(proc_sq),
        "structural_centered_residual_l2": structural,
    }


def benchmark_branch(
    *,
    branch: _HazardGatedSetResidual,
    samples: Mapping[str, Mapping[str, Any]],
    mods: Mapping[str, Any],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    if device.type != "cuda":
        raise RuntimeError("Requested campaign benchmark requires CUDA.")
    branch.train(True)

    def one() -> None:
        for p in branch.parameters():
            p.grad = None
        total, _ = cached_loss(
            branch=branch, samples=samples, mods=mods, seed=seed, global_step=0
        )
        total.backward()

    for _ in range(BENCHMARK_WARMUP):
        one()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(BENCHMARK_REPEATS):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        one()
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "warmup_repetitions": BENCHMARK_WARMUP,
        "timed_repetitions": BENCHMARK_REPEATS,
        "mean_seconds": float(arr.mean()),
        "median_seconds": float(np.median(arr)),
        "p95_seconds": float(np.quantile(arr, 0.95)),
        "min_seconds": float(arr.min()),
        "max_seconds": float(arr.max()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "optimizer_step_executed": False,
    }


def benchmark_live_inference_batch(
    *,
    runtime: Mapping[str, Any],
    branch: _HazardGatedSetResidual,
    first_batch: tuple[int, ...],
    repo: Path,
    common: Any,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    seed: int,
    arch_hash: str,
    hybrid: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    handle = install_live_branch(runtime=runtime, branch=branch, hybrid=hybrid)
    try:
        sources, _ = common.build_task_sources(
            repo=repo, mods=mods, adapter=adapter,
            default_embedding=runtime["default_embedding"], bridge=runtime["bridge"],
            query_encoder=runtime["query_encoder"], stable_by_task=runtime["stable_by_task"],
            rel=rel, graph_indices=first_batch, arm_id="A_SHARED_CORRECT",
            device=device, dtype=dtype,
        )
        runtime["bundle"].train(False)

        def one() -> None:
            with torch.no_grad():
                for task in TASKS:
                    source = sources[task]
                    meta = mods["stage05a"].run_metadata_for_inputs(
                        mods["schemas"], source, seed=seed, config_hash=arch_hash,
                        checkpoint_id=f"TRACT_SET_BENCH_{task}",
                    )
                    _ = runtime["bundle"].complete_model.forward_with_run(
                        source, run_metadata=meta
                    )

        for _ in range(3):
            one()
        torch.cuda.synchronize(device)
        ts = []
        for _ in range(10):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            one()
            torch.cuda.synchronize(device)
            ts.append(time.perf_counter() - t0)
        a = np.asarray(ts, dtype=np.float64)
        return {
            "batch_graph_count": len(first_batch),
            "includes_three_hazard_forwards": True,
            "mean_seconds": float(a.mean()),
            "median_seconds": float(np.median(a)),
            "p95_seconds": float(np.quantile(a, 0.95)),
            "optimizer_step_executed": False,
            "training_data_only": True,
        }
    finally:
        uninstall_live_branch(handle)


# -----------------------------------------------------------------------------
# Geography / lineage audit helpers
# -----------------------------------------------------------------------------


def flatten_strings(obj: Any, *, depth: int = 0) -> list[str]:
    if depth > 8:
        return []
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, Mapping):
        out = []
        for k, v in obj.items():
            out.extend(flatten_strings(str(k), depth=depth + 1))
            out.extend(flatten_strings(v, depth=depth + 1))
        return out
    if isinstance(obj, (list, tuple, set)):
        out = []
        for v in obj:
            out.extend(flatten_strings(v, depth=depth + 1))
        return out
    if dataclasses.is_dataclass(obj):
        return flatten_strings(dataclasses.asdict(obj), depth=depth + 1)
    if hasattr(obj, "__dict__"):
        try:
            return flatten_strings(vars(obj), depth=depth + 1)
        except Exception:
            return []
    return []


def geography_audit(arch: Any, component_dims: Mapping[str, int]) -> dict[str, Any]:
    strings = sorted(set(flatten_strings(arch)))
    tokens = (
        "centroid", "latitude", "longitude", "coord", "elevation", "slope",
        "terrain", "hydro", "river", "flood", "catchbasin", "distance", "dist_",
        "cuvette", "adjacency", "d8", "surface_flow",
    )
    hits = [s for s in strings if any(tok in s.lower() for tok in tokens)]
    return {
        "x_components": dict(component_dims),
        "upstream_graph_derived_information_definitely_present": True,
        "reason": (
            "x explicitly contains graph_state. The new branch itself receives no "
            "edge/topology/coordinate input, but the frozen upstream representation "
            "is therefore not geography-free."
        ),
        "architecture_strings_with_geographic_or_graph_tokens": hits[:250],
        "literal_centroid_coordinate_inclusion_in_selected_model_features": (
            "not asserted solely from this generic architecture-string scan"
        ),
        "claim_boundary": (
            "No explicit topology, adjacency, spatial-distance bias, tract ID, "
            "coordinate input, or message-passing constraint is imposed by the new "
            "set processor. Do not claim that x is geography-free."
        ),
    }


def lineage_audit() -> dict[str, Any]:
    # This is a claim-boundary audit based on already-completed P1 artifacts,
    # not a new experiment and not a new G2.1 training run.
    return {
        "status": "PASS_CLAIM_BOUNDARY",
        "new_G2_1_training_launched": False,
        "facts": {
            "historical_G2_1_frontier": (
                "The earlier G2.1 matrix established the strongest observed aligned "
                "validation-Spearman frontier under its own temporal-validation "
                "protocol; selected values were approximately 0.680466-0.681426."
            ),
            "direct_protocol_comparability_to_current_Fcap": False,
            "reason_not_direct": (
                "The historical G2.1 frontier used a different validation/selection "
                "protocol and does not constitute a paired origin/seed comparator to "
                "the current rolling-origin H1/H2/H3 F_cap trajectories."
            ),
            "matched_information_lineage": (
                "Core Full separately established an exact G2.1-information-parity "
                "arm inside the frozen G2.2 runtime; full G2.2 enrichment did not "
                "establish superiority over that parity arm."
            ),
            "Fcap_baseline_valid_for_set_experiment": True,
        },
        "claim_boundary": (
            "Any positive tract-set result is an incremental result relative to the "
            "current frozen multi-hazard F_cap baseline under the rolling-origin "
            "protocol. It must not be described as proving that the enriched G2.2 "
            "information package or F_cap is globally superior to the earlier G2.1 "
            "validation frontier."
        ),
        "scientific_blocker": False,
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True, type=Path)
    ap.add_argument("--frozen-ce-freeze-bundle", type=Path,
                    default=Path.home()/"Downloads/P1_FROZEN_CE_RESIDUAL_FREEZE_v1_1")
    ap.add_argument("--frozen-ce-scientific-dir", type=Path,
                    default=Path.home()/"Downloads/P1_FROZEN_CE_RESIDUAL_SCIENTIFIC_v1")
    ap.add_argument("--frozen-ce-adjudication-dir", type=Path,
                    default=Path.home()/"Downloads/P1_FROZEN_CE_RESIDUAL_ADJUDICATION_v1")
    ap.add_argument("--preflight07-script", type=Path,
                    default=Path.home()/"Downloads/07a_frozen_ce_residual_preflight_and_freeze_v1_1.py")
    ap.add_argument("--runner07-script", type=Path,
                    default=Path.home()/"Downloads/07b_frozen_ce_residual_scientific_runner_v1_2.py")
    ap.add_argument("--hybrid-preflight-script", type=Path,
                    default=Path.home()/"Downloads/06a_ce_transformer_hybrid_preflight_and_freeze_v1_4.py")
    ap.add_argument("--canary-freeze-bundle", type=Path,
                    default=Path.home()/"Downloads/P1_TRANSFORMER_CANARY_FREEZE_v1")
    ap.add_argument("--canary-preflight-script", type=Path,
                    default=Path.home()/"Downloads/03b_transformer_canary_preflight_and_freeze_v1.py")
    ap.add_argument("--canary-runner-script", type=Path,
                    default=Path.home()/"Downloads/03c_transformer_canary_scientific_runner_v1_1.py")
    ap.add_argument("--factorial-freeze-script", type=Path,
                    default=Path.home()/"Downloads/05a_hazard_specialization_factorial_preflight_and_freeze_v1_1.py")
    ap.add_argument("--common-helper", type=Path,
                    default=Path.home()/"Downloads/P1_MULTIHazard_FINAL_ANALYSIS_v1_2/p1mh_common.py")
    ap.add_argument("--scientific-runner09-script", type=Path,
                    default=Path.home()/"Downloads/09b_tract_set_scientific_runner_v1_1.py")
    ap.add_argument("--output-dir", type=Path,
                    default=Path.home()/"Downloads/P1_TRACT_SET_FREEZE_v1_1")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    repo = args.repo_root.expanduser().resolve()
    prior_freeze = args.frozen_ce_freeze_bundle.expanduser().resolve()
    prior_scientific = args.frozen_ce_scientific_dir.expanduser().resolve()
    prior_adj_dir = args.frozen_ce_adjudication_dir.expanduser().resolve()
    p07 = args.preflight07_script.expanduser().resolve()
    r07 = args.runner07_script.expanduser().resolve()
    hybrid_path = args.hybrid_preflight_script.expanduser().resolve()
    canary_freeze = args.canary_freeze_bundle.expanduser().resolve()
    canary_preflight_path = args.canary_preflight_script.expanduser().resolve()
    canary_runner_path = args.canary_runner_script.expanduser().resolve()
    factorial_path = args.factorial_freeze_script.expanduser().resolve()
    common_path = args.common_helper.expanduser().resolve()
    runner09_path = args.scientific_runner09_script.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()

    if output.exists():
        raise RuntimeError(f"Output exists; refusing overwrite: {output}")
    output.mkdir(parents=True)

    source_expectations = {
        "preflight07": (p07, EXPECTED_PREFLIGHT07_SHA256),
        "runner07": (r07, EXPECTED_RUNNER07_SHA256),
        "hybrid_preflight": (hybrid_path, EXPECTED_HYBRID_PREFLIGHT_SHA256),
        "canary_preflight": (canary_preflight_path, EXPECTED_CANARY_PREFLIGHT_SHA256),
        "canary_runner": (canary_runner_path, EXPECTED_CANARY_RUNNER_SHA256),
        "factorial_freeze": (factorial_path, EXPECTED_FACTORIAL_FREEZE_SHA256),
        "common": (common_path, EXPECTED_COMMON_SHA256),
    }
    for label, (path, expected) in source_expectations.items():
        if not path.is_file():
            raise RuntimeError(f"Missing pinned {label}: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(f"{label} SHA drift: {observed} != {expected}")
    if not runner09_path.is_file():
        raise RuntimeError(f"Missing scientific runner09: {runner09_path}")

    prior_contract = read_json(prior_freeze / "FROZEN_FROZEN_CE_RESIDUAL_CONTRACT.json")
    if prior_contract.get("contract_sha256") != EXPECTED_FROZEN_CE_CONTRACT_SHA256:
        raise RuntimeError("Prior frozen-CE contract changed.")
    prior_adj = read_json(prior_adj_dir / "FROZEN_CE_RESIDUAL_ADJUDICATION.json")
    if prior_adj.get("status") != "PASS":
        raise RuntimeError("Prior frozen-CE adjudication did not PASS.")
    no_test_flags(prior_adj.get("safety", {}), "prior_adjudication")
    if float(prior_adj["primary_contrast_means"]["F_cap_minus_CE"]) <= 0.0:
        raise RuntimeError("F_cap is no longer positive over CE in source adjudication.")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for the requested live benchmark.")
    dtype = torch.float32
    determinism = configure_determinism(device)

    preflight07 = load_module(p07, "_p1_preflight07_tract_set_v1")
    runner07 = load_module(r07, "_p1_runner07_tract_set_v1")
    hybrid = load_module(hybrid_path, "_p1_hybrid_tract_set_v1")
    canary_preflight = load_module(canary_preflight_path, "_p1_canary_preflight_tract_set_v1")
    canary_runner = load_module(canary_runner_path, "_p1_canary_runner_tract_set_v1")
    factorial = load_module(factorial_path, "_p1_factorial_tract_set_v1")
    common = load_module(common_path, "_p1mh_common_tract_set_v1")

    canary_contract = read_json(canary_freeze / "FROZEN_CANARY_CONTRACT.json")
    if canary_contract.get("contract_sha256") != EXPECTED_CANARY_CONTRACT_SHA256:
        raise RuntimeError("Canary contract changed.")

    mods = common.imports(repo)
    adapter = common.build_adapter(repo, mods, device=device, dtype=dtype)
    arch, arch_hash = common.architecture(repo, mods)
    rel = common.releases(repo, mods)
    if arch_hash != EXPECTED_A_ARCH_SHA256:
        raise RuntimeError("Reference architecture hash changed.")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    provenance_module = importlib.import_module(MEMORY_BASE + ".schemas.provenance")

    print("P1 TRACT-SET TRANSFORMER — LIVE PREFLIGHT + PROSPECTIVE FREEZE")
    print("=" * 96)
    print("scientific training executed: NO")
    print("validation metrics inspected by this preflight: NO")
    print("TEST ACCESS: NO")

    lineage = lineage_audit()
    capacity = None
    cache_root = output / "cache"
    cache_manifest_rows: list[dict[str, Any]] = []
    trajectory_audits = []
    component_dims_seen = None
    first_runtime_for_live_bench = None
    first_row_for_bench = None
    first_samples_for_bench = None

    matrix = prior_contract["pretrained_CE_freeze"]["matrix"]
    if len(matrix) != 4:
        raise RuntimeError("Expected four source F_cap trajectories.")

    for idx, row in enumerate(matrix, 1):
        origin = str(row["origin_id"])
        seed = int(row["seed"])
        print(f"[{idx}/4] {origin} s{seed}: live interface + cache + audits", flush=True)

        runtime, fcap_run_id, fcap_checkpoint, _payload = build_loaded_fcap_runtime(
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
        fr = runtime["bundle"].complete_model.factorized_readout
        declared_node_input_dim = int(fr.node_input_dim)
        if declared_node_input_dim <= 0:
            raise RuntimeError(f"{fcap_run_id}: invalid live factorized node_input_dim.")
        first_linear = next(
            (m for m in fr.tract_ranking_branch.modules() if isinstance(m, nn.Linear)),
            None,
        )
        if first_linear is None or int(first_linear.in_features) != declared_node_input_dim:
            raise RuntimeError(
                f"{fcap_run_id}: tract_ranking_branch first Linear input does not "
                "match factorized node_input_dim."
            )
        fr_source = Path(inspect.getsourcefile(fr.__class__) or "")
        if not fr_source.is_file():
            raise RuntimeError("Could not resolve live factorized_readout.py source path.")

        capture = FactorizedCapture(runtime["bundle"].complete_model)
        capture.install()
        try:
            # Cache TRAINING graphs only. Validation remains completely live and
            # is not inferred or metrically inspected before the prospective freeze.
            graph_indices = tuple(sorted(set(
                int(x) for x in row["train_graph_indices"]
            )))
            if any(g >= FORBIDDEN_TEST_GRAPH_START for g in graph_indices):
                raise RuntimeError("Cache request reaches sealed test graph axis.")

            canonical_zone_ids = None
            cache_entries = []
            first_task_cache = None
            dims_local = None

            for graph_index in graph_indices:
                sources, _audit = common.build_task_sources(
                    repo=repo, mods=mods, adapter=adapter,
                    default_embedding=runtime["default_embedding"], bridge=runtime["bridge"],
                    query_encoder=runtime["query_encoder"], stable_by_task=runtime["stable_by_task"],
                    rel=rel, graph_indices=(graph_index,), arm_id="A_SHARED_CORRECT",
                    device=device, dtype=dtype,
                )
                _, _, periods = common.batch_context(adapter, (graph_index,))
                graph_node_ids = None
                for task in TASKS:
                    capture.last = None
                    source = sources[task]
                    observed_task, stable_id = hybrid.infer_task_from_source(source)
                    if observed_task != task:
                        raise RuntimeError(f"{fcap_run_id}/{graph_index}: task mismatch.")
                    metadata = mods["stage05a"].run_metadata_for_inputs(
                        mods["schemas"], source, seed=seed, config_hash=arch_hash,
                        checkpoint_id=f"TRACT_SET_CACHE_g{graph_index:04d}_{task}",
                    )
                    runtime["bundle"].train(False)
                    with torch.no_grad():
                        run = runtime["bundle"].complete_model.forward_with_run(
                            source, run_metadata=metadata
                        )
                    if capture.last is None:
                        raise RuntimeError("Factorized capture hook did not fire.")
                    c = capture.last
                    result = c["result"]
                    x = c["tract_branch_input"]
                    if x.shape != (TRACTS_PER_GRAPH, declared_node_input_dim):
                        raise RuntimeError(
                            f"{fcap_run_id}/{graph_index}/{task}: native tract input "
                            f"shape {tuple(x.shape)} does not match declared "
                            f"[484,{declared_node_input_dim}]."
                        )
                    dims = {
                        "graph_state": int(c["graph_state"].shape[1]),
                        "ordered_state": int(c["ordered_state"].shape[1]),
                        "autoregressive_state": int(c["autoregressive_state"].shape[1]),
                        "hazard_query_state": int(c["hazard_query_state"].shape[1]),
                        "tract_branch_input": int(x.shape[1]),
                        "factorized_node_input_dim": declared_node_input_dim,
                        "tract_first_linear_in_features": int(first_linear.in_features),
                    }
                    expected_dims = {
                        "graph_state": 64, "ordered_state": 128,
                        "autoregressive_state": 64, "hazard_query_state": 64,
                        "tract_branch_input": 320,
                        "factorized_node_input_dim": 320,
                        "tract_first_linear_in_features": 320,
                    }
                    if dims != expected_dims:
                        raise RuntimeError(
                            f"Unexpected authoritative live component dimensions: {dims}; "
                            f"expected checkpoint lineage {expected_dims}."
                        )
                    dims_local = dims
                    rank = run.public_output.ranking_score
                    if rank is None:
                        raise RuntimeError("F_cap public output lost ranking_score.")
                    if not torch.equal(rank, result.predicted_tract_score):
                        raise RuntimeError("Public ranking != factorized tract coordinate.")
                    pred = run.public_output.prediction_mean
                    if not torch.equal(pred, result.prediction):
                        raise RuntimeError("Public prediction != factorized prediction.")
                    membership = source.source_graph.node_batch_index
                    if membership.shape != (TRACTS_PER_GRAPH,) or bool(torch.any(membership != 0).item()):
                        raise RuntimeError("Single-graph tract membership/order contract changed.")
                    full_ids, zone_ids = split_period_qualified_node_ids(
                        source.source_graph.external_node_ids, str(periods[0])
                    )
                    if graph_node_ids is None:
                        graph_node_ids = full_ids
                    elif full_ids != graph_node_ids:
                        raise RuntimeError(
                            "Native period-qualified tract ordering differs across hazards "
                            "within the same graph month."
                        )
                    if canonical_zone_ids is None:
                        canonical_zone_ids = zone_ids
                    elif zone_ids != canonical_zone_ids:
                        raise RuntimeError(
                            "Canonical tract zone-id order differs across graph months; "
                            "period prefixes were removed before this comparison."
                        )

                    agg = c["aggregation_mask"]
                    if agg is None:
                        agg = torch.ones(TRACTS_PER_GRAPH, dtype=torch.bool, device=device)
                    payload = {
                        "schema_version": "p1-tract-set-cache-v1",
                        "origin_id": origin,
                        "seed": seed,
                        "task": task,
                        "stable_hazard_id": int(stable_id),
                        "graph_index": int(graph_index),
                        "period": str(periods[0]),
                        "x": x.detach().cpu(),
                        "base_month": result.predicted_month_level.detach().cpu(),
                        "base_tract": result.predicted_tract_score.detach().cpu(),
                        "baseline_prediction": pred.detach().cpu(),
                        "target": source.source_graph.targets.detach().cpu(),
                        "target_mask": source.source_graph.target_mask.detach().cpu(),
                        "membership": membership.detach().cpu(),
                        "aggregation_mask": agg.detach().cpu(),
                        "external_node_ids": graph_node_ids,
                        "source_fcap_run_id": fcap_run_id,
                        "source_fcap_checkpoint_sha256": sha256_file(fcap_checkpoint),
                        "test_access": False,
                    }
                    # Exact reconstruction is audited on the SAME CUDA device as
                    # the live model. CPU and CUDA transcendental kernels need not be
                    # bitwise identical, so do not create a false cache failure by
                    # recomputing expm1 on CPU.
                    recon_live = torch.expm1(
                        (result.predicted_month_level[membership] + result.predicted_tract_score)
                        .clamp(min=0.0, max=12.0)
                    )
                    if not torch.equal(recon_live, pred):
                        max_abs = float(torch.max(torch.abs(recon_live - pred)).item())
                        raise RuntimeError(
                            f"{fcap_run_id}/{graph_index}/{task}: live month+tract "
                            f"does not exactly reconstruct baseline; max_abs={max_abs}"
                        )
                    cpath = cache_file_path(cache_root, origin, seed, task, graph_index)
                    entry = save_cache_exact(cpath, payload)
                    loaded_gpu = load_cache(cpath, device=device)
                    loaded_gpu["graph_count"] = 1
                    cache_recon_gpu = reconstruct_baseline(loaded_gpu)
                    if not torch.equal(cache_recon_gpu, loaded_gpu["baseline_prediction"]):
                        max_abs = float(torch.max(torch.abs(
                            cache_recon_gpu - loaded_gpu["baseline_prediction"]
                        )).item())
                        raise RuntimeError(
                            f"{fcap_run_id}/{graph_index}/{task}: cached CUDA "
                            f"reconstruction differs from live baseline; max_abs={max_abs}"
                        )
                    entry.update({
                        "origin_id": origin, "seed": seed, "task": task,
                        "graph_index": int(graph_index), "period": str(periods[0]),
                    })
                    cache_manifest_rows.append(entry)
                    cache_entries.append(entry)
                    if first_task_cache is None:
                        first_task_cache = load_cache(cpath, device=device)
                        first_task_cache["graph_count"] = 1
            if dims_local is None or canonical_zone_ids is None:
                raise RuntimeError("No cache entries produced.")
            if component_dims_seen is None:
                component_dims_seen = dims_local
                capacity = branch_capacity_audit(
                    int(component_dims_seen["tract_branch_input"]), device, dtype
                )
            elif component_dims_seen != dims_local:
                raise RuntimeError("Live fused-node component dimensions vary by trajectory.")

            # Every cached example: zero-gate exact baseline for both treatments.
            equivalence_counts = {S_DS_ARM: 0, S_ATTN_ARM: 0}
            initialization_fingerprints = {}
            for arm in NEW_ARMS:
                init_seed = derived_seed("P1_TRACT_SET_INIT_V1", arm, origin, seed)
                branch = construct_isolated(
                    lambda arm=arm: branch_for_arm(arm, input_dim=int(component_dims_seen["tract_branch_input"]), device=device, dtype=dtype),
                    init_seed,
                )
                initialization_fingerprints[arm] = {
                    "seed": init_seed,
                    "parameter_fingerprint": parameter_fingerprint(branch),
                }
                for graph_index in graph_indices:
                    for task in TASKS:
                        s = load_cache(
                            cache_file_path(cache_root, origin, seed, task, graph_index),
                            device=device,
                        )
                        s["graph_count"] = 1
                        zero_gate_equivalence(branch, s, task)
                        equivalence_counts[arm] += 1

            # First frozen schedule batch: liveness, permutation, RNG.
            first_batch = tuple(int(x) for x in row["first_training_batch"])
            first_samples = {
                task: combine_cached_graphs(
                    cache_root=cache_root, origin=origin, seed=seed, task=task,
                    graphs=first_batch, device=device,
                ) for task in TASKS
            }
            single_sample = load_cache(
                cache_file_path(cache_root, origin, seed, "H1", first_batch[0]),
                device=device,
            )
            single_sample["graph_count"] = 1
            arm_audits = {}
            for arm in NEW_ARMS:
                init_seed = initialization_fingerprints[arm]["seed"]
                branch = construct_isolated(
                    lambda arm=arm: branch_for_arm(arm, input_dim=int(component_dims_seen["tract_branch_input"]), device=device, dtype=dtype),
                    init_seed,
                )
                arm_audits[arm] = {
                    "rng": branch_rng_audit(branch, single_sample, "H1"),
                    "permutation": permutation_audit(
                        branch, single_sample, task="H1",
                        seed=derived_seed("PERM", arm, origin, seed),
                    ),
                    "gradient_liveness": gradient_liveness_audit(
                        branch=branch, samples=first_samples, mods=mods, seed=seed,
                    ),
                }

            # Live gradient isolation: attach each branch to the exact F_cap runtime,
            # compute one equal-mean first-batch loss, no optimizer step.
            live_gradient_audits = {}
            sources, _ = common.build_task_sources(
                repo=repo, mods=mods, adapter=adapter,
                default_embedding=runtime["default_embedding"], bridge=runtime["bridge"],
                query_encoder=runtime["query_encoder"], stable_by_task=runtime["stable_by_task"],
                rel=rel, graph_indices=first_batch, arm_id="A_SHARED_CORRECT",
                device=device, dtype=dtype,
            )
            for arm in NEW_ARMS:
                branch = construct_isolated(
                    lambda arm=arm: branch_for_arm(arm, input_dim=int(component_dims_seen["tract_branch_input"]), device=device, dtype=dtype),
                    initialization_fingerprints[arm]["seed"],
                )
                handle = install_live_branch(runtime=runtime, branch=branch, hybrid=hybrid)
                try:
                    for _, p in preflight07.bundle_named_parameters(runtime["bundle"]):
                        p.grad = None
                    for p in branch.parameters():
                        p.grad = None
                    losses = []
                    runtime["bundle"].train(False)
                    branch.train(True)
                    for ti, task in enumerate(TASKS):
                        source = sources[task]
                        meta = mods["stage05a"].run_metadata_for_inputs(
                            mods["schemas"], source, seed=seed,
                            config_hash=canonical_hash({"preflight": arm, "origin": origin, "seed": seed}),
                            checkpoint_id=f"TRACT_SET_LIVE_GRAD_{task}",
                        )
                        run = runtime["bundle"].complete_model.forward_with_run(
                            source, run_metadata=meta
                        )
                        cfg = mods["losses"].CompositeRankingLossConfig(random_seed=seed)
                        loss = common.task_loss(
                            mods=mods, run=run, source=source, loss_config=cfg,
                            sampling_step=ti,
                        )
                        losses.append(loss.total)
                    total = sum(losses) / 3.0
                    total.backward()
                    frozen_nonzero = []
                    branch_ids = {id(p) for p in branch.parameters()}
                    for name, p in preflight07.bundle_named_parameters(runtime["bundle"]):
                        if id(p) in branch_ids:
                            continue
                        if p.grad is not None and float(torch.max(torch.abs(p.grad)).cpu().item()) != 0.0:
                            frozen_nonzero.append(name)
                    if frozen_nonzero:
                        raise RuntimeError(
                            f"{arm}: frozen F_cap parameters received gradients: {frozen_nonzero[:8]}"
                        )
                    live_gradient_audits[arm] = {
                        "status": "PASS",
                        "frozen_nonzero_gradient_parameter_count": 0,
                        "scientific_optimizer_step_executed": False,
                    }
                finally:
                    uninstall_live_branch(handle)

            trajectory_audits.append({
                "origin_id": origin,
                "seed": seed,
                "source_fcap_run_id": fcap_run_id,
                "source_fcap_checkpoint_path": str(fcap_checkpoint),
                "source_fcap_checkpoint_sha256": sha256_file(fcap_checkpoint),
                "factorized_readout_source_path": str(fr_source),
                "factorized_readout_source_sha256": sha256_file(fr_source),
                "live_component_dimensions": dims_local,
                "tract_count": TRACTS_PER_GRAPH,
                "canonical_zone_id_order_sha256": canonical_hash(canonical_zone_ids),
                "period_qualified_external_ids_equal_across_hazards_within_month": True,
                "canonical_zone_id_order_stable_across_months": True,
                "node_reordering_performed_by_preflight": False,
                "cache_training_graph_indices": list(graph_indices),
                "cache_entry_count": len(cache_entries),
                "cache_roundtrip_exact_all": True,
                "baseline_reconstruction_exact_all": True,
                "zero_gate_equivalence_counts": equivalence_counts,
                "initialization": initialization_fingerprints,
                "arm_audits": arm_audits,
                "live_gradient_audits": live_gradient_audits,
                "test_access": False,
            })

            if first_runtime_for_live_bench is None:
                first_runtime_for_live_bench = runtime
                first_row_for_bench = row
                first_samples_for_bench = first_samples
            else:
                # This runtime is no longer needed on GPU.
                del runtime
                torch.cuda.empty_cache()
        finally:
            capture.uninstall()

    if component_dims_seen is None or first_samples_for_bench is None:
        raise RuntimeError("Preflight produced no valid live interface/cache sample.")

    # Cache manifest pinned before benchmark/contract.
    cache_manifest = {
        "schema_version": "p1-tract-set-cache-manifest-v1",
        "entry_count": len(cache_manifest_rows),
        "entries": cache_manifest_rows,
        "all_live_to_disk_roundtrips_exact": True,
        "test_access": False,
    }
    cache_manifest_path = output / "CACHE_MANIFEST.json"
    write_json(cache_manifest_path, cache_manifest)
    cache_manifest_sha = sha256_file(cache_manifest_path)

    # One real cached training batch benchmark for both arms, then a live frozen
    # training-data inference batch benchmark to estimate epoch-9 validation cost.
    benchmark_rows = {}
    live_benchmark_rows = {}
    first_origin = str(first_row_for_bench["origin_id"])
    first_seed = int(first_row_for_bench["seed"])
    first_batch = tuple(int(x) for x in first_row_for_bench["first_training_batch"])
    for arm in NEW_ARMS:
        branch = construct_isolated(
            lambda arm=arm: branch_for_arm(arm, input_dim=int(component_dims_seen["tract_branch_input"]), device=device, dtype=dtype),
            derived_seed("P1_TRACT_SET_INIT_V1", arm, first_origin, first_seed),
        )
        benchmark_rows[arm] = benchmark_branch(
            branch=branch, samples=first_samples_for_bench, mods=mods,
            seed=first_seed, device=device,
        )
        live_benchmark_rows[arm] = benchmark_live_inference_batch(
            runtime=first_runtime_for_live_bench, branch=branch,
            first_batch=first_batch, repo=repo, common=common, mods=mods,
            adapter=adapter, rel=rel, seed=first_seed, arch_hash=arch_hash,
            hybrid=hybrid, device=device, dtype=dtype,
        )

    # Derive exact scheduled training-batch counts from pinned schedules.
    training_batches_by_trajectory = {}
    validation_batches_by_trajectory = {}
    for row in matrix:
        origin = str(row["origin_id"]); seed = int(row["seed"])
        schedule_path = Path(row["schedule_path"])
        if not schedule_path.is_file():
            raise RuntimeError(f"Missing pinned source schedule: {schedule_path}")
        if sha256_file(schedule_path) != row["schedule_sha256"]:
            raise RuntimeError("Pinned training schedule SHA changed.")
        schedule = common.load_json(schedule_path)
        total = sum(len(e["observed_batches"]) for e in schedule["epochs"])
        training_batches_by_trajectory[f"{origin}__s{seed}"] = total
        validation_batches_by_trajectory[f"{origin}__s{seed}"] = math.ceil(
            len(row["validation_graph_indices"]) / 2
        )

    total_train_batches_per_arm = sum(training_batches_by_trajectory.values())
    # live benchmark uses a 2-graph batch; final singleton if present is conservatively
    # charged at full two-graph batch cost.
    total_live_val_batches_per_arm = sum(validation_batches_by_trajectory.values())
    runtime_estimate = {}
    for arm in NEW_ARMS:
        train_s = benchmark_rows[arm]["median_seconds"] * total_train_batches_per_arm
        val_s = live_benchmark_rows[arm]["median_seconds"] * total_live_val_batches_per_arm
        raw = train_s + val_s
        runtime_estimate[arm] = {
            "scheduled_cached_training_batches": total_train_batches_per_arm,
            "scheduled_live_epoch9_validation_batches_conservative": total_live_val_batches_per_arm,
            "estimated_training_seconds": train_s,
            "estimated_validation_seconds": val_s,
            "estimated_raw_seconds": raw,
            "estimated_with_25pct_io_checkpoint_margin_seconds": raw * 1.25,
        }
    total_campaign_estimate = sum(
        v["estimated_with_25pct_io_checkpoint_margin_seconds"]
        for v in runtime_estimate.values()
    )

    geography = geography_audit(arch, component_dims_seen)

    # Source-run matrix for the new campaign.
    scientific_matrix = []
    audit_by_key = {(a["origin_id"], int(a["seed"])): a for a in trajectory_audits}
    for row in matrix:
        origin = str(row["origin_id"]); seed = int(row["seed"])
        audit = audit_by_key[(origin, seed)]
        scientific_matrix.append({
            # Preserve the complete frozen-CE source row because reconstructing the
            # exact trained F_cap runtime later requires its pinned CE checkpoint,
            # CE fingerprint, first batch, and schedule metadata.
            **dict(row),
            "origin_id": origin,
            "seed": seed,
            "S_DS_run_id": f"{origin}__{S_DS_ARM}__s{seed}",
            "S_ATTN_run_id": f"{origin}__{S_ATTN_ARM}__s{seed}",
            "source_F_cap_run_id": audit["source_fcap_run_id"],
            "source_F_cap_checkpoint_path": audit["source_fcap_checkpoint_path"],
            "source_F_cap_checkpoint_sha256": audit["source_fcap_checkpoint_sha256"],
            "source_F_cap_primary_metric_path": str(
                prior_scientific / "runs" / audit["source_fcap_run_id"] /
                "metrics" / "epoch_0009.json"
            ),
            "train_graph_indices": [int(x) for x in row["train_graph_indices"]],
            "validation_graph_indices": [int(x) for x in row["validation_graph_indices"]],
            "first_training_batch": [int(x) for x in row["first_training_batch"]],
            "schedule_path": str(row["schedule_path"]),
            "schedule_sha256": str(row["schedule_sha256"]),
            "cache_trajectory_dir": str(cache_root / f"{origin}__s{seed}"),
            "cache_manifest_sha256": cache_manifest_sha,
            "initialization": audit["initialization"],
        })

    if component_dims_seen is None or capacity is None:
        raise RuntimeError("Authoritative tract interface/capacity audit did not execute.")

    preflight_script_sha = sha256_file(Path(__file__).resolve())
    runner09_sha = sha256_file(runner09_path)
    contract: dict[str, Any] = {
        "schema_version": "p1-tract-set-contract-v1",
        "status": "FROZEN_BEFORE_TRACT_SET_SCIENTIFIC_RESULTS",
        "script_version": SCRIPT_VERSION,
        "scientific_hypothesis": (
            "Can learned permutation-equivariant content-dependent interaction "
            "across tracts add predictive value where fixed graph topology did not?"
        ),
        "claim_boundary": {
            "new_processor_has_no_explicit_topology_or_geographic_inputs": True,
            "frozen_upstream_representation_is_geography_free": False,
            "wording": geography["claim_boundary"],
            "G2_1_G2_2_lineage": lineage,
        },
        "interface": {
            "x_definition": (
                "native factorized_readout fused_node_state = concat(graph_state, "
                "ordered_state, autoregressive_state, hazard_query_state)"
            ),
            "input_dim": int(component_dims_seen["tract_branch_input"]),
            "component_dimensions": component_dims_seen,
            "native_position": "immediately before factorized_readout.tract_ranking_branch",
            "tract_count_per_graph": TRACTS_PER_GRAPH,
            "month_hazard_grouping": "one set per graph-month and hazard; no cross-month or cross-hazard set mixing",
            "tract_ordering": (
                "native tensor order preserved; external IDs follow "
                "{target_period_month}::{zone_id}; full IDs are required identical "
                "across hazards within a month, while the 484 zone-id suffix order "
                "is required stable across graph months; no sorting/reordering"
            ),
        },
        "baseline": {
            "name": "paired trained F_cap epoch-9 checkpoint",
            "completely_frozen": True,
            "retrained": False,
            "source_contract_sha256": EXPECTED_FROZEN_CE_CONTRACT_SHA256,
            "scientific_matrix": scientific_matrix,
        },
        "arms": {
            S_ATTN_ARM: {
                "trainable_parameters": capacity["matched_trainable_parameters_each"],
                "input_dim": int(component_dims_seen["tract_branch_input"]),
                "latent_dim": LATENT_DIM,
                "blocks": 1,
                "heads": SET_ATTN_HEADS,
                "head_dim": LATENT_DIM // SET_ATTN_HEADS,
                "ffn_dim": SET_ATTN_FF,
                "activation": "GELU_exact",
                "dropout": 0.0,
                "position_embedding": None,
                "tract_id_embedding": None,
                "adjacency_or_graph_mask": None,
                "coordinate_input": None,
                "spatial_distance_bias": None,
                "normalization": "pre-LN attention + pre-LN FFN; input/output LN",
                "output": "one scalar raw tract residual per tract",
                "hazard_gates": list(TASKS),
            },
            S_DS_ARM: {
                "trainable_parameters": capacity["matched_trainable_parameters_each"],
                "input_dim": int(component_dims_seen["tract_branch_input"]),
                "latent_dim": LATENT_DIM,
                "local_mlp": f"64->{DS_LOCAL_HIDDEN}->64 residual",
                "set_context": "mean of local 64-d embeddings over all tracts",
                "global_mlp": f"concat(local,mean)=128->{DS_GLOBAL_HIDDEN}->64 residual",
                "activation": "GELU_exact",
                "dropout": 0.0,
                "output": "one scalar raw tract residual per tract",
                "hazard_gates": list(TASKS),
                "whole_set_control": True,
            },
        },
        "insertion": {
            "raw_residual": "r_i = processor(x_set)_i",
            "centering": "r_tilde_i = r_i - mean_g(r) using frozen factorized aggregation mask",
            "tract": "t_i_new = t_i_Fcap + tanh(gamma_h)*r_tilde_i",
            "month": "m_g_new = m_g_Fcap exactly",
            "prediction": "expm1(clip(m_g_new[node_batch]+t_i_new,0,12))",
            "ranking_score": "t_i_new",
            "zero_sum_tract_correction": True,
            "gate_initialization": 0.0,
        },
        "capacity_control": capacity,
        "preflight_audits": {
            "live_interface": "PASS",
            "lineage_claim_boundary": "PASS",
            "cache_roundtrip_and_live_reconstruction": "PASS",
            "zero_gate_baseline_equivalence": "PASS_ALL_CACHED_EXAMPLES_BOTH_ARMS",
            "permutation_equivariance": "PASS",
            "rng": "PASS",
            "frozen_gradient_isolation": "PASS",
            "trajectory_audits": trajectory_audits,
            "geography_upstream_audit": geography,
        },
        "cache": {
            "schema": "p1-tract-set-cache-v1",
            "root": str(cache_root),
            "manifest_path": str(cache_manifest_path),
            "manifest_sha256": cache_manifest_sha,
            "entry_count": len(cache_manifest_rows),
            "all_exact_roundtrip": True,
            "all_baseline_reconstruction_exact": True,
            "scientific_training_uses_cache": True,
            "validation_graphs_not_cached_or_inferred_in_preflight": True,
            "scientific_epoch9_validation_uses_live_frozen_Fcap_runtime": True,
        },
        "training_protocol": {
            "new_runs": 8,
            "new_arms": list(NEW_ARMS),
            "runs_per_arm": 4,
            "epochs": EPOCHS,
            "primary_epoch": PRIMARY_EPOCH,
            "primary_endpoint": "live epoch-9 mean_macro_spearman",
            "validation_evaluation": "epoch9_only_no_selection",
            "objective": "equal mean (L_H1 + L_H2 + L_H3)/3",
            "sampling_step": "global_optimizer_step*3 + hazard_index",
            "optimizer": {
                "name": "AdamW", "lr": 0.001, "betas": [0.9, 0.999],
                "eps": 1e-8, "weight_decay": 1e-4,
                "parameter_scope": "new set residual branch only",
            },
            "global_gradient_clip_norm": 1.0,
            "gradient_clip_scope": "new set residual branch only",
            "same_frozen_origin_seed_batch_schedules": True,
            "early_stopping": False,
            "architecture_tuning_after_freeze": False,
        },
        "primary_architecture_adjudication": {
            "all_required": [
                "mean paired S_attn_minus_F_cap > 0",
                "RO1 seed-averaged S_attn_minus_F_cap > 0",
                "RO2 seed-averaged S_attn_minus_F_cap > 0",
                "mean paired S_attn_minus_S_DS > 0",
                "RO1 seed-averaged S_attn_minus_S_DS > 0",
                "RO2 seed-averaged S_attn_minus_S_DS > 0",
            ],
            "hard_practical_significance_threshold": None,
        },
        "mechanistic_uniform_attention_adjudication": {
            "role": "separate mechanistic claim; does not alter primary architecture authorization",
            "intervention": (
                "same trained S_attn epoch-9 checkpoint; replace query-dependent attention "
                "weights by exact uniform 1/484 routing within each graph set; preserve all parameters"
            ),
            "all_required_for_content_dependent_routing_claim": [
                "mean paired S_attn_full_minus_uniform > 0",
                "RO1 seed-averaged S_attn_full_minus_uniform > 0",
                "RO2 seed-averaged S_attn_full_minus_uniform > 0",
            ],
            "retraining": False,
        },
        "runtime_benchmark": {
            "cached_train_batch": benchmark_rows,
            "live_training_data_inference_batch": live_benchmark_rows,
            "scheduled_training_batches_by_trajectory": training_batches_by_trajectory,
            "validation_batches_by_trajectory": validation_batches_by_trajectory,
            "per_arm_estimate": runtime_estimate,
            "estimated_total_8_run_campaign_seconds_with_25pct_margin": total_campaign_estimate,
            "estimated_total_8_run_campaign_hours_with_25pct_margin": total_campaign_estimate / 3600.0,
            "scientific_optimizer_step_executed_during_benchmark": False,
        },
        "safety": {
            "scientific_training_executed_in_preflight": False,
            "scientific_optimizer_step_executed_in_preflight": False,
            "validation_metrics_evaluated_in_preflight": False,
            "test_loader_constructed": False,
            "test_targets_accessed": False,
            "test_predictions_generated": False,
            "test_evaluation_performed": False,
            "forbidden_test_graph_start": FORBIDDEN_TEST_GRAPH_START,
        },
        "source_sha256": {
            **{label: sha256_file(path) for label, (path, _) in source_expectations.items()},
            "preflight09": preflight_script_sha,
            "scientific_runner09": runner09_sha,
            "prior_frozen_ce_contract_file": sha256_file(
                prior_freeze / "FROZEN_FROZEN_CE_RESIDUAL_CONTRACT.json"
            ),
            "prior_frozen_ce_adjudication_file": sha256_file(
                prior_adj_dir / "FROZEN_CE_RESIDUAL_ADJUDICATION.json"
            ),
            "cache_manifest": cache_manifest_sha,
        },
    }
    contract_hash = canonical_hash(contract)
    contract["contract_sha256"] = contract_hash

    write_json(output / "FROZEN_TRACT_SET_CONTRACT.json", contract)
    write_json(output / "PREFLIGHT_REPORT.json", {
        "schema_version": "p1-tract-set-preflight-report-v1",
        "status": "PASS",
        "contract_sha256": contract_hash,
        "determinism": determinism,
        "lineage": lineage,
        "capacity": capacity,
        "interface_dimensions": component_dims_seen,
        "geography": geography,
        "cache_manifest_sha256": cache_manifest_sha,
        "runtime_benchmark": contract["runtime_benchmark"],
        "trajectory_audits": trajectory_audits,
        "scientific_training_executed": False,
        "validation_metrics_evaluated": False,
        "test_access": False,
    })
    (output / "FROZEN").write_text(contract_hash + "\n", encoding="utf-8")

    print("")
    print("P1 TRACT-SET TRANSFORMER — PREFLIGHT + PROSPECTIVE FREEZE")
    print("=" * 96)
    print("STATUS: PASS")
    print(f"contract_sha256: {contract_hash}")
    print(f"preflight_script_sha256: {preflight_script_sha}")
    print(f"scientific_runner_sha256: {runner09_sha}")
    print("scientific training executed: NO")
    print("validation metrics evaluated: NO")
    print("TEST ACCESS: NO")
    print("")
    print("LIVE INTERFACE")
    print(f"x_i dimension: {component_dims_seen['tract_branch_input']}")
    print(
        "components: graph={} ordered={} AR={} query={}".format(
            component_dims_seen["graph_state"], component_dims_seen["ordered_state"],
            component_dims_seen["autoregressive_state"], component_dims_seen["hazard_query_state"],
        )
    )
    print("native location: immediately before tract_ranking_branch")
    print("tract identity/order: period-qualified IDs exact across hazards within month: PASS")
    print("tract identity/order: 484 zone-id suffix order stable across graph months: PASS")
    print("tract identity/order: preflight sorting/reordering performed: NO")
    print("")
    print("LINEAGE")
    print("historical G2.1 frontier directly paired/comparable to current F_cap: NO")
    print("G2.1-information parity inside frozen G2.2 runtime exists: YES")
    print("full G2.2 information superiority over parity established: NO")
    print("F_cap valid current multi-hazard baseline for incremental set test: YES")
    print("")
    print("CAPACITY")
    print(f"S_DS trainable parameters: {capacity['matched_trainable_parameters_each']}")
    print(f"S_attn trainable parameters: {capacity['matched_trainable_parameters_each']}")
    print("exact match: PASS")
    print("")
    print("CACHE / EQUIVALENCE")
    print(f"cache entries: {len(cache_manifest_rows)}")
    print(f"cache manifest sha256: {cache_manifest_sha}")
    print("live -> disk roundtrip exact: PASS")
    print("cached month+tract -> baseline prediction exact: PASS")
    print("zero-gate S_DS/S_attn -> F_cap exact on all cached examples: PASS")
    print("frozen F_cap nonzero gradients during live liveness audit: EXACT ZERO")
    print("permutation equivariance both processors: PASS")
    print("branch construction/forward RNG isolation: PASS")
    print("")
    print("GEOGRAPHY CLAIM BOUNDARY")
    print("new set processor explicit adjacency/topology/coordinates/tract IDs: NONE")
    print("frozen x_i contains upstream graph_state: YES")
    print("therefore x_i geography-free claim: NOT ALLOWED")
    print("")
    print("MEASURED RUNTIME")
    for arm in NEW_ARMS:
        b = benchmark_rows[arm]
        e = runtime_estimate[arm]
        print(
            f"{arm}: cached batch median={b['median_seconds']:.4f}s; "
            f"estimated 4-run arm={e['estimated_with_25pct_io_checkpoint_margin_seconds']/60:.1f} min"
        )
    print(
        "estimated 8-run campaign with 25% I/O/checkpoint margin: "
        f"{total_campaign_estimate/60:.1f} min ({total_campaign_estimate/3600:.2f} h)"
    )
    print("")
    print("FROZEN PRIMARY ARCHITECTURE RULE")
    print("S_attn > F_cap overall + RO1 + RO2")
    print("S_attn > S_DS overall + RO1 + RO2")
    print("")
    print("FROZEN SEPARATE MECHANISTIC RULE")
    print("S_attn_full > S_attn_uniform overall + RO1 + RO2")
    print("uniform intervention: inference-only, no retraining")
    print("")
    print(f"FROZEN CONTRACT: {output / 'FROZEN_TRACT_SET_CONTRACT.json'}")
    print("NEW SCIENTIFIC RUNS FROZEN: 8")
    print("TEST ACCESS: NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
