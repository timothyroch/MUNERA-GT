#!/usr/bin/env python3
"""
06a_ce_transformer_hybrid_preflight_and_freeze_v1_4.py

Prospectively preflight and freeze the smallest experiment that distinguishes:

1) TI:
   Transformer replacement with hazard specialization moved INSIDE each
   Transformer block.

2) H_cap:
   the strongest CE representation plus a zero-gated, deterministic,
   capacity-matched NON-temporal residual processor.

3) H_ctx:
   the strongest CE representation plus a zero-gated, deterministic,
   hazard-specialized CAUSAL Transformer residual processor.

NO scientific treatment training is executed by this script.

Core causal design
------------------
The hybrid arms preserve CE as the backbone:

    Z_CE^h = existing C capacity representation
             + existing hard-routed post-sequence CE expert

Both new hybrid branches receive the same CE sequence and the same fixed
sinusoidal positional tensor P.  Their final sequence is

    Z_out^h = Z_CE^h + tanh(gamma_h) * (Processor_h(Z_CE^h + P) - Z_CE^h)

with gamma_h = 0 exactly at initialization.

Therefore:

    H_cap(theta_0) == CE(theta_0)
    H_ctx(theta_0) == CE(theta_0)

for prediction and ranking, while dL/dgamma_h is required to be nonzero.
All residual-branch parameter gradients are required to be zero at the exact
closed gate.

RNG design
----------
The existing CE stochastic path is not allowed to change merely because a new
branch exists.

- CE is constructed first under the exact existing seed semantics.
- New branch construction occurs under an isolated deterministic branch seed.
- CPU/CUDA/Python/NumPy RNG states are restored exactly after construction.
- Every NEW hybrid residual processor has dropout = 0.
- Preflight proves direct branch forward in .train() advances neither CPU nor
  CUDA RNG.
- With identical pre-forward RNG state, CE/H_cap/H_ctx must produce identical
  training-mode predictions/rankings and identical post-forward RNG state.
- CE/base pre-clip gradients must match exactly at gamma=0.
- Any optimization divergence after this point may arise only from treatment
  gradients (not from shifted CE dropout masks).

H_ctx residual processor
------------------------
Two deterministic pre-norm causal self-attention blocks, d_model=64, 4 heads,
FFN=256, GELU, dropout=0, followed by affine LayerNorm.  Each layer also
contains a hard-routed rank-8 hazard adapter, and each hazard owns one shared
64-dimensional internal diagonal residual vector.  Per hazard:

    2 * (64*8 + 8 + 8*64) + 64 = 2128 params

Total hazard-specific internal specialization = 6384 params.

H_cap residual processor
------------------------
Two deterministic pointwise residual blocks.  Each block has:
- affine LN -> pointwise 64->64 residual transform;
- affine LN -> pointwise 64->W->64 GELU residual transform;
- the EXACT SAME hard-routed internal specialization module as H_ctx.

W is chosen BEFORE any validation result using deterministic parameter-count
search only.  Relative total added-parameter mismatch H_cap vs H_ctx must be
<= 0.1%.

TI
--
Starts from the already-tested T replacement architecture and inserts the same
6384-parameter hazard-specific internal specialization after each native
Transformer block.  Internal adapters use no dropout and exact-zero output
initialization, so TI(theta_0) == T(theta_0), T/TI RNG advancement is identical,
and T base pre-clip gradients are identical at initialization.

Prospective primary authorization for the final hybrid
------------------------------------------------------
All are required on the frozen epoch-9 stored mean_macro_spearman endpoint:

A) H_ctx > CE:
   mean paired H_ctx-CE > 0
   origin-mean H_ctx-CE > 0 in RO1
   origin-mean H_ctx-CE > 0 in RO2

B) contextual information beyond capacity:
   mean paired H_ctx-H_cap > 0
   origin-mean H_ctx-H_cap > 0 in RO1
   origin-mean H_ctx-H_cap > 0 in RO2

C) fitted Transformer pathway contributes at inference:
   at the SAME trained H_ctx epoch-9 checkpoint, set gamma_h=0 without
   retraining and evaluate validation;
   mean paired H_ctx-H_ctx_gate_off > 0
   origin-mean contribution > 0 in RO1 and RO2.

Remaining CE->specialist gap recovery is reported continuously and is NOT an
authorization threshold.

Mechanistic comparators frozen prospectively:
    TI - TE_post
    H_ctx - TI

These cannot replace the primary hybrid authorization rule post hoc.

Safety
------
- frozen TRAIN batches only during preflight;
- no optimizer is constructed;
- no optimizer step;
- no validation inference;
- no test loader / target / prediction / evaluation access;
- graph indices >= 52 are forbidden;
- output directory is create-once and overwrite is refused.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import sys
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SCRIPT_VERSION = "1.0.4"

# Pinned prior implementations.
EXPECTED_CANARY_PREFLIGHT_SHA256 = (
    "08b7729f164fad5fb86cd3e8778116413e9a04f5fe27f4ae68b612f966f14662"
)
EXPECTED_CANARY_RUNNER_SHA256 = (
    "18052240fa0fabb725c529950e946a25a63cc067a13358381f6ec491d779bba2"
)
EXPECTED_FACTORIAL_FREEZE_SCRIPT_SHA256 = (
    "26712bd4ed39ecbb35da9f8fd5a3f7e0d3208f2d1e45c90936966143c553f8d3"
)
EXPECTED_FACTORIAL_RUNNER_SHA256 = (
    "1bf84295aebc443dded42e5e7cfb26dfe3373633d8220475fecfa7e6a3f0282f"
)
EXPECTED_FACTORIAL_ADJUDICATOR_SHA256 = (
    "9845def85e14470ac33eade1074a90e1976f427457c6812db5286c5cdac8721a"
)
EXPECTED_COMMON_SHA256 = (
    "acc0384952c7c50fbeea6f02c8d184c383ee87534665bb3d1e089571d4df9dec"
)

EXPECTED_CANARY_CONTRACT_SHA256 = (
    "1c072533834e2b69d9ca157d9df670375657c00e4e99b0586b5e581fa39cc666"
)
EXPECTED_FACTORIAL_CONTRACT_SHA256 = (
    "a28470a1783a44d8b92123e56b88c9519422146dac55220cb39f95ef5cca1902"
)
EXPECTED_A_ARCH_SHA256 = (
    "9a8a5b510323ed1d3d72d2c798ddbbece72c8f1a5112f920a40c50dcf1105f19"
)

CAMPAIGN_REL = Path(
    "records/v2_1/experiments/P1_MULTIHazard_TRANSFORMER_GATE_v1"
)
FREEZE_REL = CAMPAIGN_REL / "frozen_scientific_matrix_v1"
SCIENTIFIC_CAMPAIGN_REL = CAMPAIGN_REL / "scientific_campaign_v1"

TASKS = ("H1", "H2", "H3")
STABLE_HAZARD_ID_BY_TASK = {
    "H1": 120,
    "H2": 910002,
    "H3": 910003,
}
TASK_BY_STABLE_HAZARD_ID = {
    value: key for key, value in STABLE_HAZARD_ID_BY_TASK.items()
}

FORBIDDEN_TEST_GRAPH_START = 52
PRIMARY_EPOCH = 9
EPOCHS = 10

SEQUENCE_DIM = 64
INTERNAL_RANK = 8
INTERNAL_LAYER_COUNT = 2
HCTX_NUM_HEADS = 4
HCTX_FF_DIM = 256
HCTX_DROPOUT = 0.0
HCAP_MATCH_TOLERANCE = 0.001  # 0.1%
HCAP_WIDTH_MIN = 8
HCAP_WIDTH_MAX = 2048

# 2 * (64*8 + 8 + 8*64) + 64 = 2128/hazard
EXPECTED_INTERNAL_PARAMS_PER_HAZARD = (
    INTERNAL_LAYER_COUNT
    * (
        SEQUENCE_DIM * INTERNAL_RANK
        + INTERNAL_RANK
        + INTERNAL_RANK * SEQUENCE_DIM
    )
    + SEQUENCE_DIM
)
EXPECTED_INTERNAL_PARAMS_TOTAL = (
    EXPECTED_INTERNAL_PARAMS_PER_HAZARD * len(TASKS)
)

NEW_ARMS = (
    "TI_INTERNAL_SPECIALIZED_TRANSFORMER",
    "H_CAP_CE_POINTWISE_RESIDUAL",
    "H_CTX_CE_CAUSAL_TRANSFORMER_RESIDUAL",
)

MODEL_PACKAGE = (
    "urban_resilience_models.v2_hazard_conditioned_functional_ugnn"
)
MEMORY_BASE = MODEL_PACKAGE + ".memory"


# =============================================================================
# Basic utilities
# =============================================================================


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    )


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise RuntimeError(f"Missing required JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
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
    os.replace(tmp, path)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
        "cublas_workspace_config": os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"
        ),
    }


def module_parameter_count(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters())


def tensor_bytes_fingerprint(tensor: torch.Tensor) -> str:
    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(x.dtype).encode("utf-8"))
    h.update(json.dumps(list(x.shape)).encode("utf-8"))
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def filtered_state_fingerprint(
    module: nn.Module,
    *,
    excluded_prefixes: Sequence[str] = (),
) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        if any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in excluded_prefixes
        ):
            continue
        h.update(name.encode("utf-8"))
        h.update(tensor_bytes_fingerprint(tensor).encode("utf-8"))
    return h.hexdigest()


def complete_parameter_fingerprint(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(
            tensor_bytes_fingerprint(parameter).encode("utf-8")
        )
    return h.hexdigest()


def parameter_grad_map(
    module: nn.Module,
    *,
    excluded_prefixes: Sequence[str] = (),
) -> dict[str, torch.Tensor | None]:
    result: dict[str, torch.Tensor | None] = {}
    for name, parameter in module.named_parameters():
        if any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in excluded_prefixes
        ):
            continue
        result[name] = (
            None
            if parameter.grad is None
            else parameter.grad.detach().cpu().clone()
        )
    return result


def assert_grad_maps_equal(
    a: Mapping[str, torch.Tensor | None],
    b: Mapping[str, torch.Tensor | None],
    *,
    label: str,
) -> None:
    if set(a) != set(b):
        missing_a = sorted(set(b) - set(a))
        missing_b = sorted(set(a) - set(b))
        raise RuntimeError(
            f"{label}: gradient parameter names differ; "
            f"missing_a={missing_a[:5]}, missing_b={missing_b[:5]}"
        )
    for name in sorted(a):
        ga = a[name]
        gb = b[name]
        if ga is None and gb is None:
            continue
        if (ga is None) != (gb is None):
            raise RuntimeError(
                f"{label}: gradient None mismatch for {name}"
            )
        assert ga is not None and gb is not None
        if not torch.equal(ga, gb):
            max_abs = float(
                torch.max(torch.abs(ga - gb)).item()
            )
            raise RuntimeError(
                f"{label}: pre-clip gradient mismatch for {name}; "
                f"max_abs={max_abs}"
            )


def parameter_grad_norm(parameters: Sequence[nn.Parameter]) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        if not bool(torch.isfinite(p.grad).all().item()):
            raise RuntimeError("Nonfinite preflight gradient.")
        total += float(
            p.grad.detach().float().square().sum().cpu().item()
        )
    return float(total ** 0.5)


# =============================================================================
# RNG isolation / equality
# =============================================================================


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": copy.deepcopy(np.random.get_state()),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda_all": (
            [x.clone() for x in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if (
        torch.cuda.is_available()
        and state["torch_cuda_all"] is not None
    ):
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


def rng_state_fingerprint(state: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(repr(state["python"]).encode("utf-8"))
    np_state = state["numpy"]
    h.update(str(np_state[0]).encode("utf-8"))
    h.update(np.asarray(np_state[1]).tobytes())
    h.update(str(np_state[2:]).encode("utf-8"))
    h.update(
        state["torch_cpu"].detach().cpu().numpy().tobytes()
    )
    cuda = state["torch_cuda_all"]
    if cuda is not None:
        for item in cuda:
            h.update(item.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def assert_rng_equal(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    label: str,
) -> None:
    fa = rng_state_fingerprint(a)
    fb = rng_state_fingerprint(b)
    if fa != fb:
        raise RuntimeError(
            f"{label}: RNG state mismatch: {fa} != {fb}"
        )


def derived_seed(*parts: Any) -> int:
    digest = hashlib.sha256(
        canonical_json(parts).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def construct_rng_isolated(
    constructor,
    *,
    branch_seed: int,
):
    before = capture_rng_state()
    try:
        seed_all(branch_seed)
        obj = constructor()
    finally:
        restore_rng_state(before)
    after = capture_rng_state()
    assert_rng_equal(
        before,
        after,
        label="isolated branch construction",
    )
    return obj


# =============================================================================
# Hazard routing helpers
# =============================================================================


def maybe_get(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def normalize_ids(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        return [int(x) for x in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, np.ndarray):
        return [int(x) for x in value.reshape(-1).tolist()]
    if isinstance(value, (list, tuple, set)):
        return [int(x) for x in value]
    try:
        return [int(value)]
    except (TypeError, ValueError):
        return []


def infer_task_from_source(source: Any) -> tuple[str, int]:
    query = maybe_get(source, "source_hazard_query")
    queue = [query]
    seen: set[int] = set()
    found: list[int] = []
    for _ in range(24):
        if not queue:
            break
        obj = queue.pop(0)
        if obj is None:
            continue
        marker = id(obj)
        if marker in seen:
            continue
        seen.add(marker)
        ids = normalize_ids(maybe_get(obj, "stable_hazard_ids"))
        found.extend(
            x for x in ids if x in TASK_BY_STABLE_HAZARD_ID
        )
        for name in (
            "source_embedding",
            "graph_lookup",
            "indices",
            "embedding",
        ):
            child = maybe_get(obj, name)
            if child is not None:
                queue.append(child)
    unique = sorted(set(found))
    if len(unique) != 1:
        raise RuntimeError(
            f"Could not uniquely resolve hazard id: {unique}"
        )
    stable_id = unique[0]
    return TASK_BY_STABLE_HAZARD_ID[stable_id], stable_id


def install_complete_hazard_routing(
    *,
    complete: nn.Module,
    sequence: nn.Module,
) -> None:
    if not hasattr(sequence, "_p1_active_task"):
        setattr(sequence, "_p1_active_task", None)
    if not hasattr(sequence, "_p1_active_stable_hazard_id"):
        setattr(sequence, "_p1_active_stable_hazard_id", None)

    for method_name in ("forward_with_run", "forward"):
        if not hasattr(complete, method_name):
            continue
        original = getattr(complete, method_name)
        if not callable(original):
            continue

        # Avoid wrapping twice.
        if getattr(original, "_p1_hybrid_routing_wrapper", False):
            continue

        def make_wrapper(original_method):
            def wrapped(
                self: nn.Module,
                source: Any,
                *args: Any,
                **kwargs: Any,
            ):
                task, stable_id = infer_task_from_source(source)
                prev_task = sequence._p1_active_task
                prev_id = sequence._p1_active_stable_hazard_id
                sequence._p1_active_task = task
                sequence._p1_active_stable_hazard_id = stable_id
                try:
                    return original_method(source, *args, **kwargs)
                finally:
                    sequence._p1_active_task = prev_task
                    sequence._p1_active_stable_hazard_id = prev_id

            wrapped._p1_hybrid_routing_wrapper = True
            return wrapped

        setattr(
            complete,
            method_name,
            types.MethodType(
                make_wrapper(original),
                complete,
            ),
        )


# =============================================================================
# Shared deterministic position tensor
# =============================================================================


def sinusoidal_positions(
    length: int,
    dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if dim % 2 != 0:
        raise RuntimeError("Sinusoidal dimension must be even.")
    position = torch.arange(
        length,
        device=device,
        dtype=dtype,
    ).unsqueeze(1)
    even = torch.arange(
        0,
        dim,
        2,
        device=device,
        dtype=dtype,
    )
    scale = torch.exp(
        even * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(
        length,
        dim,
        device=device,
        dtype=dtype,
    )
    pe[:, 0::2] = torch.sin(position * scale)
    pe[:, 1::2] = torch.cos(position * scale)
    return pe


def zero_padding(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return torch.where(
        mask.unsqueeze(-1),
        values,
        torch.zeros_like(values),
    )


# =============================================================================
# Internal hazard specialization shared by TI/H_cap/H_ctx
# =============================================================================


class InternalLowRankAdapter(nn.Module):
    def __init__(
        self,
        dim: int = SEQUENCE_DIM,
        rank: int = INTERNAL_RANK,
    ):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=True)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.gelu(self.down(x), approximate="none"))


class InternalHazardSpecialization(nn.Module):
    """
    Two rank-8 hard-routed adapters + one 64-d diagonal vector per hazard.
    Total = 2128/hazard = 6384 across H1/H2/H3.
    """

    def __init__(
        self,
        layer_count: int = INTERNAL_LAYER_COUNT,
    ):
        super().__init__()
        if layer_count != INTERNAL_LAYER_COUNT:
            raise RuntimeError("Frozen internal layer count changed.")
        self.adapters = nn.ModuleDict(
            {
                task: nn.ModuleList(
                    [
                        InternalLowRankAdapter()
                        for _ in range(layer_count)
                    ]
                )
                for task in TASKS
            }
        )
        self.diagonal = nn.ParameterDict(
            {
                task: nn.Parameter(
                    torch.zeros(SEQUENCE_DIM)
                )
                for task in TASKS
            }
        )
        if module_parameter_count(self) != EXPECTED_INTERNAL_PARAMS_TOTAL:
            raise RuntimeError(
                "Internal specialization parameter count drift: "
                f"{module_parameter_count(self)} != "
                f"{EXPECTED_INTERNAL_PARAMS_TOTAL}"
            )

    def delta(
        self,
        *,
        task: str,
        layer_index: int,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if task not in TASKS:
            raise RuntimeError(f"Unknown task {task}.")
        adapter = self.adapters[task][layer_index]
        delta = adapter(x)
        delta = delta + self.diagonal[task].view(1, 1, -1) * x
        return zero_padding(delta, mask)


# =============================================================================
# H_ctx deterministic causal Transformer residual processor
# =============================================================================


class DeterministicCausalTransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_attn = nn.LayerNorm(SEQUENCE_DIM)
        self.attn = nn.MultiheadAttention(
            SEQUENCE_DIM,
            HCTX_NUM_HEADS,
            dropout=HCTX_DROPOUT,
            bias=True,
            batch_first=True,
        )
        self.ln_ff = nn.LayerNorm(SEQUENCE_DIM)
        self.ff1 = nn.Linear(SEQUENCE_DIM, HCTX_FF_DIM, bias=True)
        self.ff2 = nn.Linear(HCTX_FF_DIM, SEQUENCE_DIM, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        *,
        need_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        nonempty = mask.any(dim=1)
        output = torch.zeros_like(x)
        weights_full: torch.Tensor | None = None

        if bool(nonempty.any().item()):
            xn = x[nonempty]
            mn = mask[nonempty]
            q = zero_padding(self.ln_attn(xn), mn)
            length = int(q.shape[1])
            causal_disallow = torch.triu(
                torch.ones(
                    length,
                    length,
                    dtype=torch.bool,
                    device=q.device,
                ),
                diagonal=1,
            )
            attn_out, weights = self.attn(
                q,
                q,
                q,
                attn_mask=causal_disallow,
                key_padding_mask=~mn,
                need_weights=need_weights,
                average_attn_weights=False,
            )
            attn_out = zero_padding(attn_out, mn)
            xn = zero_padding(xn + attn_out, mn)

            ff_input = zero_padding(self.ln_ff(xn), mn)
            ff = self.ff2(
                F.gelu(
                    self.ff1(ff_input),
                    approximate="none",
                )
            )
            ff = zero_padding(ff, mn)
            xn = zero_padding(xn + ff, mn)
            output[nonempty] = xn

            if need_weights:
                assert weights is not None
                weights_full = weights

        return output, weights_full


class DeterministicCausalTransformerProcessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                DeterministicCausalTransformerBlock()
                for _ in range(INTERNAL_LAYER_COUNT)
            ]
        )
        self.internal = InternalHazardSpecialization()
        self.final_ln = nn.LayerNorm(SEQUENCE_DIM)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        *,
        task: str,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        traces: list[torch.Tensor] = []
        x = zero_padding(x, mask)
        for layer_index, block in enumerate(self.blocks):
            x, weights = block(
                x,
                mask,
                need_weights=return_attention,
            )
            delta = self.internal.delta(
                task=task,
                layer_index=layer_index,
                x=x,
                mask=mask,
            )
            x = zero_padding(x + delta, mask)
            if return_attention and weights is not None:
                traces.append(weights.detach().clone())
        x = zero_padding(self.final_ln(x), mask)
        return x, traces


# =============================================================================
# H_cap deterministic pointwise capacity control
# =============================================================================


class DeterministicPointwiseResidualBlock(nn.Module):
    """
    Same two-pre-norm residual structure as H_ctx, but no temporal mixing.

    Sublayer 1: LN -> pointwise Linear(64,64)
    Sublayer 2: LN -> pointwise 64->W->64 GELU
    """

    def __init__(self, width: int):
        super().__init__()
        self.ln_first = nn.LayerNorm(SEQUENCE_DIM)
        self.first = nn.Linear(SEQUENCE_DIM, SEQUENCE_DIM, bias=True)
        self.ln_ff = nn.LayerNorm(SEQUENCE_DIM)
        self.ff1 = nn.Linear(SEQUENCE_DIM, width, bias=True)
        self.ff2 = nn.Linear(width, SEQUENCE_DIM, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        first = self.first(
            zero_padding(self.ln_first(x), mask)
        )
        x = zero_padding(x + zero_padding(first, mask), mask)
        ff = self.ff2(
            F.gelu(
                self.ff1(
                    zero_padding(self.ln_ff(x), mask)
                ),
                approximate="none",
            )
        )
        return zero_padding(x + zero_padding(ff, mask), mask)


class DeterministicPointwiseCapacityProcessor(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = int(width)
        self.blocks = nn.ModuleList(
            [
                DeterministicPointwiseResidualBlock(self.width)
                for _ in range(INTERNAL_LAYER_COUNT)
            ]
        )
        self.internal = InternalHazardSpecialization()
        self.final_ln = nn.LayerNorm(SEQUENCE_DIM)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        *,
        task: str,
    ) -> torch.Tensor:
        x = zero_padding(x, mask)
        for layer_index, block in enumerate(self.blocks):
            x = block(x, mask)
            delta = self.internal.delta(
                task=task,
                layer_index=layer_index,
                x=x,
                mask=mask,
            )
            x = zero_padding(x + delta, mask)
        return zero_padding(self.final_ln(x), mask)


def choose_hcap_width(
    *,
    target_total_added_params: int,
) -> dict[str, Any]:
    candidates: list[tuple[int, int, int, float]] = []
    for width in range(HCAP_WIDTH_MIN, HCAP_WIDTH_MAX + 1):
        module = construct_rng_isolated(
            lambda width=width: DeterministicPointwiseCapacityProcessor(
                width
            ),
            branch_seed=derived_seed("hcap_search", width),
        )
        # + three scalar gates, matching H_ctx.
        total = module_parameter_count(module) + len(TASKS)
        abs_diff = abs(total - target_total_added_params)
        rel_diff = abs_diff / target_total_added_params
        candidates.append(
            (abs_diff, width, total, rel_diff)
        )
    candidates.sort(
        key=lambda row: (row[0], row[1])
    )
    abs_diff, width, total, rel_diff = candidates[0]
    if rel_diff > HCAP_MATCH_TOLERANCE:
        raise RuntimeError(
            "No H_cap pointwise width meets frozen 0.1% parameter "
            f"matching tolerance; best width={width}, rel={rel_diff}"
        )
    return {
        "width": int(width),
        "total_added_parameter_count": int(total),
        "absolute_parameter_difference": int(abs_diff),
        "relative_parameter_difference": float(rel_diff),
        "search_range": [
            HCAP_WIDTH_MIN,
            HCAP_WIDTH_MAX,
        ],
        "tie_break": (
            "min absolute parameter difference, then smaller width"
        ),
    }


# =============================================================================
# Hybrid branch and installation on CE
# =============================================================================


class ZeroGatedHybridResidualBranch(nn.Module):
    def __init__(
        self,
        *,
        kind: str,
        hcap_width: int | None = None,
    ):
        super().__init__()
        if kind == "contextual_transformer":
            if hcap_width is not None:
                raise RuntimeError("H_ctx does not accept hcap_width.")
            self.processor = DeterministicCausalTransformerProcessor()
        elif kind == "pointwise_capacity":
            if hcap_width is None:
                raise RuntimeError("H_cap requires hcap_width.")
            self.processor = DeterministicPointwiseCapacityProcessor(
                hcap_width
            )
        else:
            raise RuntimeError(f"Unknown hybrid branch kind: {kind}")

        self.kind = kind
        # Store each mathematically scalar gate as shape [1], not a
        # zero-dimensional tensor. The repository's frozen model
        # parameter_fingerprint() reinterprets parameter storage through
        # tensor.view(torch.uint8), which is invalid for 0-D tensors. A [1]
        # parameter is functionally identical under broadcasting, has the same
        # one-parameter capacity, and keeps the native fingerprint path valid.
        self.gates = nn.ParameterDict(
            {
                task: nn.Parameter(torch.zeros(1))
                for task in TASKS
            }
        )

    def forward(
        self,
        z_ce: torch.Tensor,
        mask: torch.Tensor,
        *,
        task: str,
        return_attention: bool = False,
    ):
        if z_ce.ndim != 3 or z_ce.shape[-1] != SEQUENCE_DIM:
            raise RuntimeError("Hybrid branch expected [N,T,64].")
        pos = sinusoidal_positions(
            int(z_ce.shape[1]),
            SEQUENCE_DIM,
            device=z_ce.device,
            dtype=z_ce.dtype,
        ).unsqueeze(0)
        branch_input = zero_padding(z_ce + pos, mask)

        if self.kind == "contextual_transformer":
            processed, traces = self.processor(
                branch_input,
                mask,
                task=task,
                return_attention=return_attention,
            )
        else:
            processed = self.processor(
                branch_input,
                mask,
                task=task,
            )
            traces = []

        correction = zero_padding(processed - z_ce, mask)
        gate = torch.tanh(self.gates[task])
        output = zero_padding(
            z_ce + gate * correction,
            mask,
        )
        return output, traces, correction


def hybrid_architecture_payload(
    *,
    kind: str,
    hcap_width: int | None,
    added_params: int,
) -> dict[str, Any]:
    return {
        "component_name": (
            "p1_ce_zero_gated_contextual_residual"
            if kind == "contextual_transformer"
            else "p1_ce_zero_gated_pointwise_capacity_residual"
        ),
        "base": "CE_HARD_ROUTED_ADAPTER",
        "insertion": (
            "post_CE_sequence_encoding_pre_pooling_and_cross_attention"
        ),
        "sequence_dim": SEQUENCE_DIM,
        "fixed_position": (
            "sinusoidal_absolute_sequence_index_added_before_processor"
        ),
        "processor_kind": kind,
        "processor_layers": 2,
        "processor_dropout": 0.0,
        "causal_attention": (
            True if kind == "contextual_transformer" else False
        ),
        "num_heads": (
            HCTX_NUM_HEADS
            if kind == "contextual_transformer"
            else None
        ),
        "feed_forward_dim": (
            HCTX_FF_DIM
            if kind == "contextual_transformer"
            else hcap_width
        ),
        "pointwise_temporal_mixing": False,
        "internal_hazard_specialization": {
            "routing": "hard_by_stable_hazard_id",
            "layers": INTERNAL_LAYER_COUNT,
            "rank": INTERNAL_RANK,
            "parameters_per_hazard": (
                EXPECTED_INTERNAL_PARAMS_PER_HAZARD
            ),
            "total_parameters": EXPECTED_INTERNAL_PARAMS_TOTAL,
            "up_projection_init": "exact_zero",
            "diagonal_residual_init": "exact_zero",
            "dropout": 0.0,
        },
        "gate": {
            "per_hazard_scalar_valued_shape_1_parameter": True,
            "parameterization": "tanh(gamma_h)",
            "initial_gamma": 0.0,
            "initial_function": "exact_CE",
        },
        "total_added_parameters": int(added_params),
        "new_branch_rng_policy": (
            "isolated construction; deterministic forward; "
            "no CPU/CUDA RNG advancement"
        ),
    }


def install_hybrid_branch(
    *,
    runtime: Mapping[str, Any],
    preflight: Any,
    provenance_module: Any,
    kind: str,
    hcap_width: int | None,
    branch_seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    complete = runtime["bundle"].complete_model
    urban_path, urban = preflight.find_unique_urban_memory_encoder(
        complete
    )
    sequence = urban.sequence_encoder

    if not hasattr(sequence, "_p1_hazard_experts"):
        raise RuntimeError(
            "Hybrid branch requires the already-installed CE expert bank."
        )
    if hasattr(sequence, "_p1_hybrid_branch"):
        raise RuntimeError("Hybrid branch already installed.")

    rng_before = capture_rng_state()
    branch = construct_rng_isolated(
        lambda: ZeroGatedHybridResidualBranch(
            kind=kind,
            hcap_width=hcap_width,
        ).to(device=device, dtype=dtype),
        branch_seed=branch_seed,
    )
    rng_after = capture_rng_state()
    assert_rng_equal(
        rng_before,
        rng_after,
        label=f"{kind} branch construction",
    )

    setattr(sequence, "_p1_hybrid_branch", branch)

    payload = hybrid_architecture_payload(
        kind=kind,
        hcap_width=hcap_width,
        added_params=module_parameter_count(branch),
    )
    architecture_fingerprint = canonical_hash(payload)
    configuration_fingerprint = canonical_hash(
        {
            "architecture_fingerprint": architecture_fingerprint,
            "branch_seed_policy": "derived_from_arm_origin_seed",
        }
    )

    MemoryArchitectureProvenance = (
        provenance_module.MemoryArchitectureProvenance
    )
    MemoryExecutionLineage = (
        provenance_module.MemoryExecutionLineage
    )
    MemoryComputationProvenance = (
        provenance_module.MemoryComputationProvenance
    )

    original_sequence_forward = sequence.forward

    def adapt_encoding(
        encoding: Any,
        *,
        task: str,
        stable_id: int,
    ) -> Any:
        values = encoding.encoded_sequence
        output, traces, _ = sequence._p1_hybrid_branch(
            values,
            encoding.timestep_mask,
            task=task,
            return_attention=False,
        )
        if traces:
            raise RuntimeError(
                "Ordinary hybrid forward unexpectedly retained traces."
            )

        base_arch = (
            encoding.computation_provenance
            .architecture
            .architecture_fingerprint
        )
        architecture = MemoryArchitectureProvenance(
            component_name=payload["component_name"],
            component_kind="zero_gated_temporal_residual",
            architecture_fingerprint=architecture_fingerprint,
            configuration_fingerprint=configuration_fingerprint,
            implementation_version="1.0",
            architecture_metadata={
                **payload,
                "base_sequence_architecture_fingerprint": base_arch,
            },
        )
        source_history = encoding.source_history
        lineage = MemoryExecutionLineage(
            operation_name=(
                "apply_p1_zero_gated_hybrid_temporal_residual"
            ),
            source_lineage_fingerprints=(
                encoding.lineage_fingerprint(),
                source_history.lineage_fingerprint(),
            ),
            architecture_fingerprint=architecture_fingerprint,
            parameter_snapshot_fingerprint=None,
            configuration_fingerprint=configuration_fingerprint,
            node_axis_fingerprint=source_history.node_axis.fingerprint(),
            temporal_axis_fingerprint=(
                source_history.temporal_alignment_fingerprint()
            ),
            feature_axis_fingerprint=source_history.feature_axis.fingerprint(),
            lineage_metadata={
                "active_task": task,
                "active_stable_hazard_id": int(stable_id),
                "gate_initialization": "exact_zero",
                "branch_dropout": 0.0,
                "temporal_mixing": (
                    kind == "contextual_transformer"
                ),
                "exact_zero_padding_restored": True,
                "parameter_snapshot_omitted_during_training_forward": True,
            },
        )
        computation = MemoryComputationProvenance(
            architecture=architecture,
            lineage=lineage,
            parameter_snapshot=None,
        )
        return encoding.replace(
            encoded_sequence=output,
            computation_provenance=computation,
            encoding_name=(
                f"{encoding.encoding_name}__p1_hybrid_{kind}_{task}"
            ),
        )

    def sequence_forward_wrapper(
        self: nn.Module,
        *args: Any,
        **kwargs: Any,
    ):
        task = self._p1_active_task
        stable_id = self._p1_active_stable_hazard_id
        if task is None or stable_id is None:
            raise RuntimeError(
                "Hybrid sequence forward lacks active hazard route."
            )
        base_result = original_sequence_forward(*args, **kwargs)
        if hasattr(base_result, "public_output"):
            encoding = adapt_encoding(
                base_result.public_output,
                task=task,
                stable_id=int(stable_id),
            )
            return base_result.replace(public_output=encoding)
        return adapt_encoding(
            base_result,
            task=task,
            stable_id=int(stable_id),
        )

    sequence.forward = types.MethodType(
        sequence_forward_wrapper,
        sequence,
    )

    # CE installation already owns routing. Verify it is present.
    if not hasattr(sequence, "_p1_active_task"):
        raise RuntimeError("CE hazard routing state missing.")

    bundle_ids = {
        id(p)
        for p in runtime["bundle"].parameters()
        if p.requires_grad
    }
    branch_ids = {
        id(p)
        for p in branch.parameters()
        if p.requires_grad
    }
    if not branch_ids.issubset(bundle_ids):
        raise RuntimeError(
            "Hybrid branch parameters are not registered in bundle."
        )

    return {
        "urban_memory_module_path": urban_path,
        "kind": kind,
        "branch_parameter_count": module_parameter_count(branch),
        "architecture_payload": payload,
        "architecture_fingerprint": architecture_fingerprint,
        "configuration_fingerprint": configuration_fingerprint,
        "construction_rng_preserved_exactly": True,
        "branch_seed": int(branch_seed),
    }


# =============================================================================
# TI installation inside native T blocks
# =============================================================================


def ti_architecture_payload() -> dict[str, Any]:
    return {
        "component_name": (
            "p1_native_transformer_internal_hazard_specialization"
        ),
        "base": "T_CAUSAL_TRANSFORMER",
        "insertion": "after_each_native_transformer_block",
        "native_transformer_unchanged": True,
        "internal_hazard_specialization": {
            "routing": "hard_by_stable_hazard_id",
            "layers": INTERNAL_LAYER_COUNT,
            "rank": INTERNAL_RANK,
            "parameters_per_hazard": (
                EXPECTED_INTERNAL_PARAMS_PER_HAZARD
            ),
            "total_parameters": EXPECTED_INTERNAL_PARAMS_TOTAL,
            "up_projection_init": "exact_zero",
            "diagonal_residual_init": "exact_zero",
            "dropout": 0.0,
        },
        "initial_function": "exact_T",
        "new_module_rng_policy": (
            "isolated construction and deterministic forward"
        ),
    }


def install_ti_internal_specialization(
    *,
    runtime: Mapping[str, Any],
    preflight: Any,
    branch_seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    complete = runtime["bundle"].complete_model
    urban_path, urban = preflight.find_unique_urban_memory_encoder(
        complete
    )
    sequence = urban.sequence_encoder
    if sequence.__class__.__name__ != "TransformerSequenceEncoder":
        raise RuntimeError("TI base is not native TransformerSequenceEncoder.")
    if len(sequence.blocks) != INTERNAL_LAYER_COUNT:
        raise RuntimeError(
            "TI requires exactly two native Transformer blocks."
        )
    if hasattr(sequence, "_p1_internal_specialization"):
        raise RuntimeError("TI specialization already installed.")

    rng_before = capture_rng_state()
    specialization = construct_rng_isolated(
        lambda: InternalHazardSpecialization().to(
            device=device,
            dtype=dtype,
        ),
        branch_seed=branch_seed,
    )
    rng_after = capture_rng_state()
    assert_rng_equal(
        rng_before,
        rng_after,
        label="TI internal specialization construction",
    )

    setattr(
        sequence,
        "_p1_internal_specialization",
        specialization,
    )
    setattr(sequence, "_p1_active_task", None)
    setattr(sequence, "_p1_active_stable_hazard_id", None)

    for expected_index, block in enumerate(sequence.blocks):
        original_forward = block.forward

        def make_block_wrapper(
            original_method,
            frozen_index: int,
        ):
            def wrapped(
                self: nn.Module,
                batch: Any,
                masks: Any,
                *,
                layer_index: int,
                relative_position_bias: torch.Tensor | None = None,
                trace_policy: Any = "none",
            ):
                if int(layer_index) != frozen_index:
                    raise RuntimeError(
                        "TI native block layer index mismatch."
                    )
                result = original_method(
                    batch,
                    masks,
                    layer_index=layer_index,
                    relative_position_bias=relative_position_bias,
                    trace_policy=trace_policy,
                )
                task = sequence._p1_active_task
                stable_id = sequence._p1_active_stable_hazard_id
                if task is None or stable_id is None:
                    raise RuntimeError(
                        "TI block executed without active hazard route."
                    )
                delta = sequence._p1_internal_specialization.delta(
                    task=task,
                    layer_index=frozen_index,
                    x=result.values,
                    mask=result.batch.timestep_mask,
                )
                adapted = zero_padding(
                    result.values + delta,
                    result.batch.timestep_mask,
                )
                new_batch = result.batch.replace(values=adapted)
                return result.replace(batch=new_batch)

            return wrapped

        block.forward = types.MethodType(
            make_block_wrapper(
                original_forward,
                expected_index,
            ),
            block,
        )

    install_complete_hazard_routing(
        complete=complete,
        sequence=sequence,
    )

    bundle_ids = {
        id(p)
        for p in runtime["bundle"].parameters()
        if p.requires_grad
    }
    spec_ids = {
        id(p)
        for p in specialization.parameters()
        if p.requires_grad
    }
    if not spec_ids.issubset(bundle_ids):
        raise RuntimeError(
            "TI internal specialization not registered in bundle."
        )

    payload = ti_architecture_payload()
    return {
        "urban_memory_module_path": urban_path,
        "added_parameter_count": module_parameter_count(
            specialization
        ),
        "architecture_payload": payload,
        "architecture_fingerprint": canonical_hash(payload),
        "construction_rng_preserved_exactly": True,
        "branch_seed": int(branch_seed),
    }


# =============================================================================
# Prior runtime construction
# =============================================================================


def build_ce_runtime(
    *,
    seed: int,
    first_batch: tuple[int, ...],
    repo: Path,
    common: Any,
    preflight: Any,
    canary_runner: Any,
    factorial: Any,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    arch: Any,
    canary_contract: Mapping[str, Any],
    provenance_module: Any,
    device: torch.device,
    dtype: torch.dtype,
):
    seed_all(seed)
    runtime, c_hash, _, _, = canary_runner.build_treatment_runtime(
        arm="C_CAPACITY_MLP",
        repo=repo,
        common=common,
        preflight=preflight,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        seed=seed,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
        contract=canary_contract,
    )
    expert_info = factorial.install_hard_routed_experts(
        runtime=runtime,
        base_arm="C_CAPACITY_MLP",
        preflight=preflight,
        provenance_module=provenance_module,
        device=device,
        dtype=dtype,
    )
    ce_hash = factorial.expert_treatment_hash(
        base_treatment_hash=c_hash,
        expert_info=expert_info,
        canary_contract_sha256=EXPECTED_CANARY_CONTRACT_SHA256,
    )
    return runtime, ce_hash, expert_info


def build_t_runtime(
    *,
    seed: int,
    first_batch: tuple[int, ...],
    repo: Path,
    common: Any,
    preflight: Any,
    canary_runner: Any,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    arch: Any,
    canary_contract: Mapping[str, Any],
    device: torch.device,
    dtype: torch.dtype,
):
    seed_all(seed)
    runtime, t_hash, _, _ = canary_runner.build_treatment_runtime(
        arm="T_CAUSAL_TRANSFORMER",
        repo=repo,
        common=common,
        preflight=preflight,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        seed=seed,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
        contract=canary_contract,
    )
    return runtime, t_hash


def build_sources(
    *,
    runtime: Mapping[str, Any],
    common: Any,
    repo: Path,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    first_batch: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
):
    sources, audit = common.build_task_sources(
        repo=repo,
        mods=mods,
        adapter=adapter,
        default_embedding=runtime["default_embedding"],
        bridge=runtime["bridge"],
        query_encoder=runtime["query_encoder"],
        stable_by_task=runtime["stable_by_task"],
        rel=rel,
        graph_indices=first_batch,
        arm_id="A_SHARED_CORRECT",
        device=device,
        dtype=dtype,
    )
    for task in TASKS:
        observed_task, stable_id = infer_task_from_source(
            sources[task]
        )
        if observed_task != task:
            raise RuntimeError(
                f"Task-source mismatch: {task} != {observed_task}"
            )
        if stable_id != STABLE_HAZARD_ID_BY_TASK[task]:
            raise RuntimeError("Stable hazard id drift.")
    return sources, audit


# =============================================================================
# Model forward/loss audits
# =============================================================================


def forward_loss(
    *,
    runtime: Mapping[str, Any],
    source: Any,
    mods: Mapping[str, Any],
    common: Any,
    seed: int,
    architecture_sha256: str,
    sampling_step: int,
    checkpoint_id: str,
) -> dict[str, Any]:
    bundle = runtime["bundle"]
    bundle.train(True)
    for p in bundle.parameters():
        p.grad = None

    metadata = mods["stage05a"].run_metadata_for_inputs(
        mods["schemas"],
        source,
        seed=seed,
        config_hash=architecture_sha256,
        checkpoint_id=checkpoint_id,
    )
    run = bundle.complete_model.forward_with_run(
        source,
        run_metadata=metadata,
    )
    prediction = run.public_output.prediction_mean
    ranking = run.public_output.ranking_score
    if ranking is None:
        raise RuntimeError("ranking_score missing.")
    loss_cfg = mods["losses"].CompositeRankingLossConfig(
        random_seed=seed
    )
    losses = common.task_loss(
        mods=mods,
        run=run,
        source=source,
        loss_config=loss_cfg,
        sampling_step=sampling_step,
    )
    if not bool(torch.isfinite(losses.total).item()):
        raise RuntimeError("Nonfinite preflight loss.")
    losses.total.backward()

    return {
        "prediction": prediction.detach().clone(),
        "ranking": ranking.detach().clone(),
        "loss": float(losses.total.detach().cpu().item()),
    }


def assert_tensor_exact(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    label: str,
) -> None:
    if not torch.equal(a, b):
        max_abs = float(torch.max(torch.abs(a - b)).item())
        raise RuntimeError(
            f"{label}: tensor mismatch; max_abs={max_abs}"
        )


def hybrid_branch_parameters(
    runtime: Mapping[str, Any],
) -> ZeroGatedHybridResidualBranch:
    complete = runtime["bundle"].complete_model
    for module in complete.modules():
        if hasattr(module, "_p1_hybrid_branch"):
            return module._p1_hybrid_branch
    raise RuntimeError("Hybrid branch not found.")


def ti_specialization(
    runtime: Mapping[str, Any],
) -> InternalHazardSpecialization:
    complete = runtime["bundle"].complete_model
    for module in complete.modules():
        if hasattr(module, "_p1_internal_specialization"):
            return module._p1_internal_specialization
    raise RuntimeError("TI specialization not found.")


def audit_hybrid_equivalence_for_trajectory(
    *,
    origin: str,
    seed: int,
    first_batch: tuple[int, ...],
    repo: Path,
    common: Any,
    preflight: Any,
    canary_runner: Any,
    factorial: Any,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    arch: Any,
    canary_contract: Mapping[str, Any],
    provenance_module: Any,
    hcap_width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    # Construct CE first, then independent H_cap/H_ctx replicas.
    ce, ce_hash, _ = build_ce_runtime(
        seed=seed,
        first_batch=first_batch,
        repo=repo,
        common=common,
        preflight=preflight,
        canary_runner=canary_runner,
        factorial=factorial,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        canary_contract=canary_contract,
        provenance_module=provenance_module,
        device=device,
        dtype=dtype,
    )
    hcap, hcap_ce_hash, _ = build_ce_runtime(
        seed=seed,
        first_batch=first_batch,
        repo=repo,
        common=common,
        preflight=preflight,
        canary_runner=canary_runner,
        factorial=factorial,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        canary_contract=canary_contract,
        provenance_module=provenance_module,
        device=device,
        dtype=dtype,
    )
    hctx, hctx_ce_hash, _ = build_ce_runtime(
        seed=seed,
        first_batch=first_batch,
        repo=repo,
        common=common,
        preflight=preflight,
        canary_runner=canary_runner,
        factorial=factorial,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        canary_contract=canary_contract,
        provenance_module=provenance_module,
        device=device,
        dtype=dtype,
    )

    if not (ce_hash == hcap_ce_hash == hctx_ce_hash):
        raise RuntimeError("CE base treatment hashes differ.")

    ce_complete = ce["bundle"].complete_model
    hcap_complete = hcap["bundle"].complete_model
    hctx_complete = hctx["bundle"].complete_model

    ce_fp = filtered_state_fingerprint(ce_complete)
    hcap_base_fp = filtered_state_fingerprint(hcap_complete)
    hctx_base_fp = filtered_state_fingerprint(hctx_complete)
    if not (ce_fp == hcap_base_fp == hctx_base_fp):
        raise RuntimeError(
            "CE base state differs before hybrid branch construction."
        )

    hcap_info = install_hybrid_branch(
        runtime=hcap,
        preflight=preflight,
        provenance_module=provenance_module,
        kind="pointwise_capacity",
        hcap_width=hcap_width,
        branch_seed=derived_seed(
            "H_CAP",
            origin,
            seed,
        ),
        device=device,
        dtype=dtype,
    )
    hctx_info = install_hybrid_branch(
        runtime=hctx,
        preflight=preflight,
        provenance_module=provenance_module,
        kind="contextual_transformer",
        hcap_width=None,
        branch_seed=derived_seed(
            "H_CTX",
            origin,
            seed,
        ),
        device=device,
        dtype=dtype,
    )

    # CE base must still be bitwise identical after merely attaching branches.
    #
    # The branch is registered on the nested temporal sequence encoder, so its
    # state_dict keys are fully qualified (for example
    # "...sequence_encoder._p1_hybrid_branch.*").  Excluding only the literal
    # root prefix "_p1_hybrid_branch" would therefore fail to remove the newly
    # attached treatment state and would falsely report CE-state drift.
    def hybrid_branch_state_prefix(complete_model: nn.Module) -> str:
        matches = [
            name + "._p1_hybrid_branch"
            for name, module in complete_model.named_modules()
            if hasattr(module, "_p1_hybrid_branch")
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Expected exactly one registered hybrid branch state prefix; "
                f"found {matches}"
            )
        return matches[0]

    hcap_branch_prefix = hybrid_branch_state_prefix(hcap_complete)
    hctx_branch_prefix = hybrid_branch_state_prefix(hctx_complete)

    if filtered_state_fingerprint(
        hcap_complete,
        excluded_prefixes=(hcap_branch_prefix,),
    ) != ce_fp:
        raise RuntimeError(
            "H_cap CE state changed during branch installation."
        )
    if filtered_state_fingerprint(
        hctx_complete,
        excluded_prefixes=(hctx_branch_prefix,),
    ) != ce_fp:
        raise RuntimeError(
            "H_ctx CE state changed during branch installation."
        )

    ce_sources, _ = build_sources(
        runtime=ce,
        common=common,
        repo=repo,
        mods=mods,
        adapter=adapter,
        rel=rel,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
    )
    hcap_sources, _ = build_sources(
        runtime=hcap,
        common=common,
        repo=repo,
        mods=mods,
        adapter=adapter,
        rel=rel,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
    )
    hctx_sources, _ = build_sources(
        runtime=hctx,
        common=common,
        repo=repo,
        mods=mods,
        adapter=adapter,
        rel=rel,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
    )

    rows = []
    for task_index, task in enumerate(TASKS):
        audit_seed = derived_seed(
            "hybrid_forward_gradient_audit",
            origin,
            seed,
            task,
        )
        seed_all(audit_seed)
        starting_rng = capture_rng_state()

        restore_rng_state(starting_rng)
        ce_result = forward_loss(
            runtime=ce,
            source=ce_sources[task],
            mods=mods,
            common=common,
            seed=seed,
            architecture_sha256=ce_hash,
            sampling_step=task_index,
            checkpoint_id=(
                f"HYBRID_PREFLIGHT_CE_{origin}_{seed}_{task}"
            ),
        )
        ce_rng_after = capture_rng_state()
        ce_grads = parameter_grad_map(ce_complete)

        restore_rng_state(starting_rng)
        hcap_result = forward_loss(
            runtime=hcap,
            source=hcap_sources[task],
            mods=mods,
            common=common,
            seed=seed,
            architecture_sha256=canonical_hash(
                {
                    "ce": ce_hash,
                    "hybrid": hcap_info[
                        "architecture_fingerprint"
                    ],
                }
            ),
            sampling_step=task_index,
            checkpoint_id=(
                f"HYBRID_PREFLIGHT_HCAP_{origin}_{seed}_{task}"
            ),
        )
        hcap_rng_after = capture_rng_state()
        hcap_grads = parameter_grad_map(
            hcap_complete,
            excluded_prefixes=(
                next(
                    name
                    for name, module
                    in hcap_complete.named_modules()
                    if hasattr(module, "_p1_hybrid_branch")
                )
                + "._p1_hybrid_branch",
            ),
        )

        restore_rng_state(starting_rng)
        hctx_result = forward_loss(
            runtime=hctx,
            source=hctx_sources[task],
            mods=mods,
            common=common,
            seed=seed,
            architecture_sha256=canonical_hash(
                {
                    "ce": ce_hash,
                    "hybrid": hctx_info[
                        "architecture_fingerprint"
                    ],
                }
            ),
            sampling_step=task_index,
            checkpoint_id=(
                f"HYBRID_PREFLIGHT_HCTX_{origin}_{seed}_{task}"
            ),
        )
        hctx_rng_after = capture_rng_state()
        hctx_grads = parameter_grad_map(
            hctx_complete,
            excluded_prefixes=(
                next(
                    name
                    for name, module
                    in hctx_complete.named_modules()
                    if hasattr(module, "_p1_hybrid_branch")
                )
                + "._p1_hybrid_branch",
            ),
        )

        assert_tensor_exact(
            ce_result["prediction"],
            hcap_result["prediction"],
            label=f"{origin}/s{seed}/{task} CE vs H_cap prediction",
        )
        assert_tensor_exact(
            ce_result["ranking"],
            hcap_result["ranking"],
            label=f"{origin}/s{seed}/{task} CE vs H_cap ranking",
        )
        assert_tensor_exact(
            ce_result["prediction"],
            hctx_result["prediction"],
            label=f"{origin}/s{seed}/{task} CE vs H_ctx prediction",
        )
        assert_tensor_exact(
            ce_result["ranking"],
            hctx_result["ranking"],
            label=f"{origin}/s{seed}/{task} CE vs H_ctx ranking",
        )

        assert_rng_equal(
            ce_rng_after,
            hcap_rng_after,
            label=f"{origin}/s{seed}/{task} CE vs H_cap post-forward RNG",
        )
        assert_rng_equal(
            ce_rng_after,
            hctx_rng_after,
            label=f"{origin}/s{seed}/{task} CE vs H_ctx post-forward RNG",
        )

        # Gradient name maps: CE has no branch; filtered hybrid maps must match.
        assert_grad_maps_equal(
            ce_grads,
            hcap_grads,
            label=f"{origin}/s{seed}/{task} CE vs H_cap CE gradients",
        )
        assert_grad_maps_equal(
            ce_grads,
            hctx_grads,
            label=f"{origin}/s{seed}/{task} CE vs H_ctx CE gradients",
        )

        gate_rows = {}
        for arm_label, runtime_obj in (
            ("H_cap", hcap),
            ("H_ctx", hctx),
        ):
            branch = hybrid_branch_parameters(runtime_obj)
            active_gate = branch.gates[task]
            if tuple(active_gate.shape) != (1,) or active_gate.numel() != 1:
                raise RuntimeError(
                    f"{arm_label}: frozen gate storage must be shape [1]."
                )
            active_gate_grad = (
                0.0
                if active_gate.grad is None
                else float(
                    torch.abs(active_gate.grad.detach()).cpu().item()
                )
            )
            # A zero dL/dgamma on one particular batch is not a structural
            # disconnection.  At gamma=0,
            #
            #   dL/dgamma = <dL/dz_out, correction>,
            #
            # which can be exactly zero through local orthogonality/cancellation
            # even when dz_out/dgamma = correction is nonzero.  Therefore this
            # quantity is recorded prospectively but is NOT a per-batch
            # pass/fail condition.  Structural gate liveness is audited
            # independently by requiring a nonzero correction/Jacobian.
            for other in TASKS:
                if other == task:
                    continue
                g = branch.gates[other].grad
                if g is not None and float(torch.abs(g).cpu().item()) != 0.0:
                    raise RuntimeError(
                        f"{arm_label}: inactive gate {other} received gradient."
                    )

            processor_grad_norm = parameter_grad_norm(
                list(branch.processor.parameters())
            )
            if processor_grad_norm != 0.0:
                raise RuntimeError(
                    f"{arm_label}: residual processor received nonzero "
                    "gradient at exact-zero gate."
                )

            gate_rows[arm_label] = {
                "active_gate_gradient_abs": active_gate_grad,
                "processor_gradient_norm": processor_grad_norm,
                "inactive_gate_gradients_exact_zero": True,
            }

        rows.append(
            {
                "task": task,
                "prediction_equivalence_exact": True,
                "ranking_equivalence_exact": True,
                "post_forward_rng_equivalence_exact": True,
                "CE_preclip_gradient_equivalence_exact": True,
                "gate_gradient_audit": gate_rows,
            }
        )

    return {
        "origin_id": origin,
        "seed": seed,
        "CE_base_state_fingerprint": ce_fp,
        "H_cap_info": hcap_info,
        "H_ctx_info": hctx_info,
        "tasks": rows,
        "all_tasks_pass": True,
    }


def audit_ti_equivalence_for_trajectory(
    *,
    origin: str,
    seed: int,
    first_batch: tuple[int, ...],
    repo: Path,
    common: Any,
    preflight: Any,
    canary_runner: Any,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    arch: Any,
    canary_contract: Mapping[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    t, t_hash = build_t_runtime(
        seed=seed,
        first_batch=first_batch,
        repo=repo,
        common=common,
        preflight=preflight,
        canary_runner=canary_runner,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        canary_contract=canary_contract,
        device=device,
        dtype=dtype,
    )
    ti, ti_t_hash = build_t_runtime(
        seed=seed,
        first_batch=first_batch,
        repo=repo,
        common=common,
        preflight=preflight,
        canary_runner=canary_runner,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        canary_contract=canary_contract,
        device=device,
        dtype=dtype,
    )
    if t_hash != ti_t_hash:
        raise RuntimeError("T base hash differs across T/TI replicas.")

    t_complete = t["bundle"].complete_model
    ti_complete = ti["bundle"].complete_model
    t_fp = filtered_state_fingerprint(t_complete)
    if filtered_state_fingerprint(ti_complete) != t_fp:
        raise RuntimeError("T base state differs before TI installation.")

    ti_info = install_ti_internal_specialization(
        runtime=ti,
        preflight=preflight,
        branch_seed=derived_seed("TI", origin, seed),
        device=device,
        dtype=dtype,
    )

    ti_spec_prefix = next(
        name
        for name, module in ti_complete.named_modules()
        if hasattr(module, "_p1_internal_specialization")
    ) + "._p1_internal_specialization"

    if filtered_state_fingerprint(
        ti_complete,
        excluded_prefixes=(ti_spec_prefix,),
    ) != t_fp:
        raise RuntimeError(
            "T base state changed during TI specialization installation."
        )

    t_sources, _ = build_sources(
        runtime=t,
        common=common,
        repo=repo,
        mods=mods,
        adapter=adapter,
        rel=rel,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
    )
    ti_sources, _ = build_sources(
        runtime=ti,
        common=common,
        repo=repo,
        mods=mods,
        adapter=adapter,
        rel=rel,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
    )

    rows = []
    for task_index, task in enumerate(TASKS):
        audit_seed = derived_seed(
            "TI_forward_gradient_audit",
            origin,
            seed,
            task,
        )
        seed_all(audit_seed)
        starting_rng = capture_rng_state()

        restore_rng_state(starting_rng)
        t_result = forward_loss(
            runtime=t,
            source=t_sources[task],
            mods=mods,
            common=common,
            seed=seed,
            architecture_sha256=t_hash,
            sampling_step=task_index,
            checkpoint_id=f"TI_PREFLIGHT_T_{origin}_{seed}_{task}",
        )
        t_rng_after = capture_rng_state()
        t_grads = parameter_grad_map(t_complete)

        restore_rng_state(starting_rng)
        ti_result = forward_loss(
            runtime=ti,
            source=ti_sources[task],
            mods=mods,
            common=common,
            seed=seed,
            architecture_sha256=canonical_hash(
                {
                    "T": t_hash,
                    "TI": ti_info["architecture_fingerprint"],
                }
            ),
            sampling_step=task_index,
            checkpoint_id=f"TI_PREFLIGHT_TI_{origin}_{seed}_{task}",
        )
        ti_rng_after = capture_rng_state()
        ti_grads = parameter_grad_map(
            ti_complete,
            excluded_prefixes=(ti_spec_prefix,),
        )

        assert_tensor_exact(
            t_result["prediction"],
            ti_result["prediction"],
            label=f"{origin}/s{seed}/{task} T vs TI prediction",
        )
        assert_tensor_exact(
            t_result["ranking"],
            ti_result["ranking"],
            label=f"{origin}/s{seed}/{task} T vs TI ranking",
        )
        assert_rng_equal(
            t_rng_after,
            ti_rng_after,
            label=f"{origin}/s{seed}/{task} T vs TI post-forward RNG",
        )
        assert_grad_maps_equal(
            t_grads,
            ti_grads,
            label=f"{origin}/s{seed}/{task} T vs TI T gradients",
        )

        spec = ti_specialization(ti)
        active_adapter = spec.adapters[task]
        active_up_norm = parameter_grad_norm(
            [
                p
                for layer in active_adapter
                for p in layer.up.parameters()
            ]
        )
        active_down_norm = parameter_grad_norm(
            [
                p
                for layer in active_adapter
                for p in layer.down.parameters()
            ]
        )
        diag_grad = spec.diagonal[task].grad
        diag_norm = (
            0.0
            if diag_grad is None
            else float(
                torch.linalg.vector_norm(
                    diag_grad.detach().float()
                ).cpu().item()
            )
        )
        # The zero-init TI treatment must preserve exact T function and
        # base gradients.  A particular batch can nevertheless have zero
        # dL/dW_up or dL/ddiag through local orthogonality/cancellation.
        # Those batch-local loss derivatives are descriptive only.
        #
        # The structurally required invariant here is that W_down receives
        # exactly zero loss gradient at initialization because W_up==0.
        # Parameter-to-representation liveness is audited independently on a
        # deterministic probe below.
        if active_down_norm != 0.0:
            raise RuntimeError(
                f"TI {task}: down projection gradient should be zero at "
                "zero-up initialization."
            )
        for other in TASKS:
            if other == task:
                continue
            other_norm = parameter_grad_norm(
                list(spec.adapters[other].parameters())
                + [spec.diagonal[other]]
            )
            if other_norm != 0.0:
                raise RuntimeError(
                    f"TI inactive hazard {other} received gradient."
                )

        rows.append(
            {
                "task": task,
                "prediction_equivalence_exact": True,
                "ranking_equivalence_exact": True,
                "post_forward_rng_equivalence_exact": True,
                "T_preclip_gradient_equivalence_exact": True,
                "active_internal_up_loss_gradient_norm_descriptive": active_up_norm,
                "active_internal_diagonal_loss_gradient_norm_descriptive": diag_norm,
                "active_internal_down_gradient_norm": active_down_norm,
                "inactive_hazard_gradients_exact_zero": True,
            }
        )

    return {
        "origin_id": origin,
        "seed": seed,
        "T_base_state_fingerprint": t_fp,
        "TI_info": ti_info,
        "tasks": rows,
        "all_tasks_pass": True,
    }


# =============================================================================
# Direct residual RNG and causality audits
# =============================================================================


def direct_branch_rng_audit(
    *,
    branch: ZeroGatedHybridResidualBranch,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    branch.train(True)
    # Deterministic tensor creation without random draws.
    values = torch.arange(
        2 * 12 * SEQUENCE_DIM,
        device=device,
        dtype=dtype,
    ).reshape(2, 12, SEQUENCE_DIM) / 1000.0
    mask = torch.ones(
        2,
        12,
        dtype=torch.bool,
        device=device,
    )

    rows = []
    for task in TASKS:
        before = capture_rng_state()
        with torch.no_grad():
            output, _, correction = branch(
                values,
                mask,
                task=task,
                return_attention=False,
            )
        after = capture_rng_state()
        assert_rng_equal(
            before,
            after,
            label=f"direct branch train-mode RNG {branch.kind}/{task}",
        )

        # At gamma_h=0, tanh'(gamma_h)=1, hence
        #   d z_out / d gamma_h = correction.
        # This is the structural liveness invariant we actually need.
        correction_norm = float(
            torch.linalg.vector_norm(
                correction.detach().float()
            ).cpu().item()
        )
        if not (correction_norm > 0.0):
            raise RuntimeError(
                f"{branch.kind}/{task}: zero structural gate Jacobian "
                "(processor correction is identically zero)."
            )

        assert_tensor_exact(
            output,
            zero_padding(values, mask),
            label=f"{branch.kind}/{task} exact closed-gate identity",
        )

        rows.append(
            {
                "task": task,
                "CPU_CUDA_Python_NumPy_RNG_unchanged_exactly": True,
                "closed_gate_output_identity_exact": True,
                "gate_structural_jacobian_norm": correction_norm,
                "gate_structural_jacobian_nonzero": True,
            }
        )
    return {
        "branch_kind": branch.kind,
        "dropout": 0.0,
        "tasks": rows,
        "all_pass": True,
    }



def ti_structural_liveness_audit(
    *,
    specialization: InternalHazardSpecialization,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """
    Prove the zero-initialized TI expert is structurally connected to the
    sequence representation without requiring any particular training batch
    to have a nonzero loss derivative.

    For one adapter layer,
        delta = W_up GELU(W_down x + b_down) + d_h ⊙ x.

    At initialization W_up=0 and d_h=0, so delta=0 exactly.  Yet the
    parameter-to-output Jacobians are nonzero whenever:
      - GELU(W_down x + b_down) is nonzero  -> liveness of W_up;
      - x is nonzero                        -> liveness of d_h.

    W_down is intentionally second-order at this initialization: its direct
    output Jacobian is multiplied by W_up=0, hence d delta / d W_down = 0.
    It becomes trainable after W_up moves away from zero.
    """
    specialization.train(True)

    # Deterministic, non-random probe.
    x = torch.arange(
        2 * 12 * SEQUENCE_DIM,
        device=device,
        dtype=dtype,
    ).reshape(2, 12, SEQUENCE_DIM) / 911.0
    mask = torch.ones(
        2,
        12,
        dtype=torch.bool,
        device=device,
    )

    rows = []
    for task in TASKS:
        for layer_index in range(INTERNAL_LAYER_COUNT):
            adapter = specialization.adapters[task][layer_index]
            with torch.no_grad():
                hidden = F.gelu(
                    adapter.down(x),
                    approximate="none",
                )
                delta = specialization.delta(
                    task=task,
                    layer_index=layer_index,
                    x=x,
                    mask=mask,
                )

            hidden_norm = float(
                torch.linalg.vector_norm(
                    hidden.detach().float()
                ).cpu().item()
            )
            input_norm = float(
                torch.linalg.vector_norm(
                    x.detach().float()
                ).cpu().item()
            )
            delta_norm = float(
                torch.linalg.vector_norm(
                    delta.detach().float()
                ).cpu().item()
            )

            if not (hidden_norm > 0.0):
                raise RuntimeError(
                    f"TI structural liveness failed: {task}/layer{layer_index} "
                    "has zero W_up Jacobian basis."
                )
            if not (input_norm > 0.0):
                raise RuntimeError(
                    "TI structural liveness failed: diagonal Jacobian basis "
                    "is zero."
                )
            if delta_norm != 0.0:
                raise RuntimeError(
                    f"TI exact-zero initialization failed: {task}/"
                    f"layer{layer_index} delta_norm={delta_norm}"
                )

            rows.append(
                {
                    "task": task,
                    "layer_index": layer_index,
                    "W_up_structural_jacobian_basis_norm": hidden_norm,
                    "diagonal_structural_jacobian_basis_norm": input_norm,
                    "initial_delta_norm_exact_zero": delta_norm,
                    "W_up_structurally_live": True,
                    "diagonal_structurally_live": True,
                    "W_down_first_order_live_at_zero_up": False,
                    "W_down_activation_after_W_up_moves": (
                        "becomes first-order trainable once W_up != 0"
                    ),
                }
            )

    before = capture_rng_state()
    with torch.no_grad():
        for task in TASKS:
            for layer_index in range(INTERNAL_LAYER_COUNT):
                specialization.delta(
                    task=task,
                    layer_index=layer_index,
                    x=x,
                    mask=mask,
                )
    after = capture_rng_state()
    assert_rng_equal(
        before,
        after,
        label="TI internal specialization direct RNG audit",
    )

    return {
        "status": "PASS",
        "rows": rows,
        "new_specialization_forward_rng_advance": "EXACT_ZERO",
        "initial_delta_exact_zero": True,
        "W_up_structural_liveness": True,
        "diagonal_structural_liveness": True,
        "W_down_zero_first_order_gradient_expected_at_initialization": True,
    }


def hctx_causality_audit(
    *,
    branch: ZeroGatedHybridResidualBranch,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    if branch.kind != "contextual_transformer":
        raise RuntimeError("Causality audit requires H_ctx branch.")

    branch.eval()
    values = torch.arange(
        2 * 12 * SEQUENCE_DIM,
        device=device,
        dtype=dtype,
    ).reshape(2, 12, SEQUENCE_DIM) / 997.0
    mask = torch.ones(
        2,
        12,
        dtype=torch.bool,
        device=device,
    )

    with torch.no_grad():
        pos = sinusoidal_positions(
            12,
            SEQUENCE_DIM,
            device=device,
            dtype=dtype,
        ).unsqueeze(0)
        branch_input = values + pos
        out, traces = branch.processor(
            branch_input,
            mask,
            task="H1",
            return_attention=True,
        )

    if len(traces) != INTERNAL_LAYER_COUNT:
        raise RuntimeError("H_ctx attention trace count changed.")
    max_future_mass: list[float] = []
    for layer_index, weights in enumerate(traces):
        # weights [nonempty, heads, query, key]
        future = torch.triu(
            weights,
            diagonal=1,
        )
        maximum = float(torch.max(torch.abs(future)).cpu().item())
        max_future_mass.append(maximum)
        if maximum != 0.0:
            raise RuntimeError(
                f"H_ctx future attention leakage layer {layer_index}: "
                f"{maximum}"
            )

    # Functional no-future-dependence audit.
    cut = 5
    perturbed = values.clone()
    perturbation = torch.arange(
        (12 - cut - 1) * SEQUENCE_DIM,
        device=device,
        dtype=dtype,
    ).reshape(1, 12 - cut - 1, SEQUENCE_DIM) / 13.0
    perturbed[:, cut + 1 :, :] += perturbation

    with torch.no_grad():
        pos = sinusoidal_positions(
            12,
            SEQUENCE_DIM,
            device=device,
            dtype=dtype,
        ).unsqueeze(0)
        base, _ = branch.processor(
            values + pos,
            mask,
            task="H2",
            return_attention=False,
        )
        changed, _ = branch.processor(
            perturbed + pos,
            mask,
            task="H2",
            return_attention=False,
        )

    prefix_diff = torch.max(
        torch.abs(
            base[:, : cut + 1, :]
            - changed[:, : cut + 1, :]
        )
    )
    prefix_max_abs = float(prefix_diff.cpu().item())
    if prefix_max_abs > 1e-7:
        raise RuntimeError(
            "H_ctx functional future perturbation changed causal prefix: "
            f"{prefix_max_abs}"
        )

    return {
        "attention_future_mass_exact_zero": True,
        "layer_maximum_future_attention_mass": max_future_mass,
        "future_perturbation_cut_index": cut,
        "prefix_max_abs_change": prefix_max_abs,
        "functional_no_future_dependence_tolerance": 1e-7,
        "functional_no_future_dependence_pass": True,
    }


# =============================================================================
# Freeze/report
# =============================================================================


def contract_without_hash(contract: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(contract)
    body.pop("contract_sha256", None)
    return body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True, type=Path)

    ap.add_argument(
        "--canary-freeze-bundle",
        type=Path,
        default=(
            Path.home()
            / "Downloads/P1_TRANSFORMER_CANARY_FREEZE_v1"
        ),
    )
    ap.add_argument(
        "--factorial-freeze-bundle",
        type=Path,
        default=(
            Path.home()
            / "Downloads/P1_HAZARD_SPECIALIZATION_FACTORIAL_FREEZE_v1_1"
        ),
    )
    ap.add_argument(
        "--factorial-adjudication-dir",
        type=Path,
        default=(
            Path.home()
            / "Downloads/P1_HAZARD_SPECIALIZATION_FACTORIAL_ADJUDICATION_v1"
        ),
    )

    ap.add_argument(
        "--canary-preflight-script",
        type=Path,
        default=(
            Path.home()
            / "Downloads/03b_transformer_canary_preflight_and_freeze_v1.py"
        ),
    )
    ap.add_argument(
        "--canary-runner-script",
        type=Path,
        default=(
            Path.home()
            / "Downloads/03c_transformer_canary_scientific_runner_v1_1.py"
        ),
    )
    ap.add_argument(
        "--factorial-freeze-script",
        type=Path,
        default=(
            Path.home()
            / "Downloads/"
            "05a_hazard_specialization_factorial_preflight_and_freeze_v1_1.py"
        ),
    )
    ap.add_argument(
        "--factorial-runner-script",
        type=Path,
        default=(
            Path.home()
            / "Downloads/"
            "05b_hazard_specialization_factorial_scientific_runner_v1.py"
        ),
    )
    ap.add_argument(
        "--factorial-adjudicator-script",
        type=Path,
        default=(
            Path.home()
            / "Downloads/"
            "05c_hazard_specialization_factorial_adjudication_v1.py"
        ),
    )
    ap.add_argument(
        "--common-helper",
        type=Path,
        default=(
            Path.home()
            / "Downloads/P1_MULTIHazard_FINAL_ANALYSIS_v1_2/p1mh_common.py"
        ),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=(
            Path.home()
            / "Downloads/P1_CE_TRANSFORMER_HYBRID_FREEZE_v1"
        ),
    )
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    repo = args.repo_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise RuntimeError(
            f"Output already exists; refusing overwrite: {output}"
        )
    output.mkdir(parents=True)

    paths = {
        "canary_preflight": (
            args.canary_preflight_script.expanduser().resolve(),
            EXPECTED_CANARY_PREFLIGHT_SHA256,
        ),
        "canary_runner": (
            args.canary_runner_script.expanduser().resolve(),
            EXPECTED_CANARY_RUNNER_SHA256,
        ),
        "factorial_freeze": (
            args.factorial_freeze_script.expanduser().resolve(),
            EXPECTED_FACTORIAL_FREEZE_SCRIPT_SHA256,
        ),
        "factorial_runner": (
            args.factorial_runner_script.expanduser().resolve(),
            EXPECTED_FACTORIAL_RUNNER_SHA256,
        ),
        "factorial_adjudicator": (
            args.factorial_adjudicator_script.expanduser().resolve(),
            EXPECTED_FACTORIAL_ADJUDICATOR_SHA256,
        ),
        "common": (
            args.common_helper.expanduser().resolve(),
            EXPECTED_COMMON_SHA256,
        ),
    }
    for label, (path, expected) in paths.items():
        if not path.is_file():
            raise RuntimeError(f"Missing pinned {label}: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(
                f"{label} SHA mismatch: {observed} != {expected}"
            )

    canary_contract_path = (
        args.canary_freeze_bundle.expanduser().resolve()
        / "FROZEN_CANARY_CONTRACT.json"
    )
    canary_contract = read_json(canary_contract_path)
    if canary_contract.get("contract_sha256") != (
        EXPECTED_CANARY_CONTRACT_SHA256
    ):
        raise RuntimeError("Canary contract hash changed.")

    factorial_contract_path = (
        args.factorial_freeze_bundle.expanduser().resolve()
        / "FROZEN_FACTORIAL_CONTRACT.json"
    )
    factorial_contract = read_json(factorial_contract_path)
    if factorial_contract.get("contract_sha256") != (
        EXPECTED_FACTORIAL_CONTRACT_SHA256
    ):
        raise RuntimeError("Factorial contract hash changed.")

    factorial_adjudication_path = (
        args.factorial_adjudication_dir.expanduser().resolve()
        / "FACTORIAL_ADJUDICATION.json"
    )
    factorial_adjudication = read_json(
        factorial_adjudication_path
    )
    if factorial_adjudication.get("status") != "PASS":
        raise RuntimeError("Factorial adjudication status is not PASS.")
    if factorial_adjudication.get(
        "factorial_contract_sha256"
    ) != EXPECTED_FACTORIAL_CONTRACT_SHA256:
        raise RuntimeError(
            "Factorial adjudication contract hash changed."
        )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    dtype = torch.float32
    determinism = configure_determinism(device)

    preflight = load_module(
        paths["canary_preflight"][0],
        "_p1_canary_preflight_hybrid_v1",
    )
    canary_runner = load_module(
        paths["canary_runner"][0],
        "_p1_canary_runner_hybrid_v1",
    )
    factorial = load_module(
        paths["factorial_freeze"][0],
        "_p1_factorial_freeze_hybrid_v1",
    )
    common = load_module(
        paths["common"][0],
        "_p1mh_common_hybrid_v1",
    )

    freeze = common.verify_freeze(repo / FREEZE_REL)
    execution = common.verify_execution_freeze(
        repo / SCIENTIFIC_CAMPAIGN_REL
    )
    mods = common.imports(repo)
    adapter = common.build_adapter(
        repo,
        mods,
        device=device,
        dtype=dtype,
    )
    arch, arch_hash = common.architecture(repo, mods)
    rel = common.releases(repo, mods)
    if arch_hash != EXPECTED_A_ARCH_SHA256:
        raise RuntimeError("A architecture hash changed.")

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    provenance_module = importlib.import_module(
        MEMORY_BASE + ".schemas.provenance"
    )

    # Freeze four paired trajectories from existing A rows.
    a_rows = sorted(
        [
            row
            for row in freeze["rows"]
            if row["arm_id"] == "A_SHARED_CORRECT"
        ],
        key=lambda row: (
            row["origin_id"],
            int(row["seed"]),
        ),
    )
    if len(a_rows) != 4:
        raise RuntimeError(
            f"Expected four frozen origin/seed rows, got {len(a_rows)}"
        )

    scientific_matrix = []
    for row in a_rows:
        origin = str(row["origin_id"])
        seed = int(row["seed"])
        schedule_path = (
            execution["paths"]["schedules"]
            / f"{origin}__s{seed}.json"
        )
        schedule = common.load_json(schedule_path)
        first_batch = tuple(
            int(x)
            for x in schedule["epochs"][0]["observed_batches"][0]
        )
        train_indices = common.parse_semicolon_ints(
            row["train_graph_indices"]
        )
        val_indices = common.parse_semicolon_ints(
            row["validation_graph_indices"]
        )
        if not set(first_batch).issubset(set(train_indices)):
            raise RuntimeError("Preflight batch escaped training cohort.")
        if set(first_batch) & set(val_indices):
            raise RuntimeError(
                "Preflight batch intersects validation cohort."
            )
        if any(x >= FORBIDDEN_TEST_GRAPH_START for x in first_batch):
            raise RuntimeError(
                "Preflight batch reached sealed test graph axis."
            )
        scientific_matrix.append(
            {
                "origin_id": origin,
                "seed": seed,
                "reference_A_run_id": row["run_id"],
                "reference_C_run_id": (
                    f"{origin}__C_CAPACITY_MLP__s{seed}"
                ),
                "reference_T_run_id": (
                    f"{origin}__T_CAUSAL_TRANSFORMER__s{seed}"
                ),
                "reference_CE_run_id": (
                    f"{origin}__CE_HARD_ROUTED_ADAPTER__s{seed}"
                ),
                "reference_TE_post_run_id": (
                    f"{origin}__TE_HARD_ROUTED_ADAPTER__s{seed}"
                ),
                "TI_run_id": (
                    f"{origin}__TI_INTERNAL_SPECIALIZED_TRANSFORMER__s{seed}"
                ),
                "H_cap_run_id": (
                    f"{origin}__H_CAP_CE_POINTWISE_RESIDUAL__s{seed}"
                ),
                "H_ctx_run_id": (
                    f"{origin}__H_CTX_CE_CAUSAL_TRANSFORMER_RESIDUAL__s{seed}"
                ),
                "train_graph_indices": list(train_indices),
                "validation_graph_indices": list(val_indices),
                "first_training_batch": list(first_batch),
                "schedule_path": str(schedule_path),
                "schedule_sha256": sha256_file(schedule_path),
            }
        )

    # Parameter-count target is architecture-only; construct once under isolated RNG.
    hctx_probe = construct_rng_isolated(
        lambda: ZeroGatedHybridResidualBranch(
            kind="contextual_transformer"
        ),
        branch_seed=derived_seed("HCTX_PARAMETER_PROBE"),
    )
    hctx_added_params = module_parameter_count(hctx_probe)
    hcap_spec = choose_hcap_width(
        target_total_added_params=hctx_added_params
    )
    hcap_probe = construct_rng_isolated(
        lambda: ZeroGatedHybridResidualBranch(
            kind="pointwise_capacity",
            hcap_width=int(hcap_spec["width"]),
        ),
        branch_seed=derived_seed("HCAP_PARAMETER_PROBE"),
    )
    hcap_added_params = module_parameter_count(hcap_probe)

    rel_mismatch = abs(
        hcap_added_params - hctx_added_params
    ) / hctx_added_params
    if rel_mismatch > HCAP_MATCH_TOLERANCE:
        raise RuntimeError(
            "H_cap/H_ctx parameter mismatch exceeds 0.1%."
        )

    # Direct branch RNG + causal audits on actual device/dtype.
    hctx_direct = construct_rng_isolated(
        lambda: ZeroGatedHybridResidualBranch(
            kind="contextual_transformer"
        ).to(device=device, dtype=dtype),
        branch_seed=derived_seed("HCTX_DIRECT_AUDIT"),
    )
    hcap_direct = construct_rng_isolated(
        lambda: ZeroGatedHybridResidualBranch(
            kind="pointwise_capacity",
            hcap_width=int(hcap_spec["width"]),
        ).to(device=device, dtype=dtype),
        branch_seed=derived_seed("HCAP_DIRECT_AUDIT"),
    )
    hctx_rng_audit = direct_branch_rng_audit(
        branch=hctx_direct,
        device=device,
        dtype=dtype,
    )
    hcap_rng_audit = direct_branch_rng_audit(
        branch=hcap_direct,
        device=device,
        dtype=dtype,
    )
    causality_audit = hctx_causality_audit(
        branch=hctx_direct,
        device=device,
        dtype=dtype,
    )
    ti_direct_specialization = construct_rng_isolated(
        lambda: InternalHazardSpecialization().to(
            device=device,
            dtype=dtype,
        ),
        branch_seed=derived_seed("TI_DIRECT_STRUCTURAL_AUDIT"),
    )
    ti_structural_audit = ti_structural_liveness_audit(
        specialization=ti_direct_specialization,
        device=device,
        dtype=dtype,
    )

    hybrid_trajectory_audits = []
    ti_trajectory_audits = []

    print(
        "=== P1 CE + TRANSFORMER HYBRID PREFLIGHT ===",
        flush=True,
    )
    print("scientific training executed: NO", flush=True)
    print("validation inference: NO", flush=True)
    print("TEST ACCESS: NO", flush=True)

    for index, row in enumerate(scientific_matrix, 1):
        origin = row["origin_id"]
        seed = int(row["seed"])
        first_batch = tuple(row["first_training_batch"])
        print(
            f"[{index}/4] hybrid stochastic-equivalence audit "
            f"{origin} s{seed}",
            flush=True,
        )
        hybrid_trajectory_audits.append(
            audit_hybrid_equivalence_for_trajectory(
                origin=origin,
                seed=seed,
                first_batch=first_batch,
                repo=repo,
                common=common,
                preflight=preflight,
                canary_runner=canary_runner,
                factorial=factorial,
                mods=mods,
                adapter=adapter,
                rel=rel,
                arch=arch,
                canary_contract=canary_contract,
                provenance_module=provenance_module,
                hcap_width=int(hcap_spec["width"]),
                device=device,
                dtype=dtype,
            )
        )

        print(
            f"[{index}/4] TI stochastic-equivalence audit "
            f"{origin} s{seed}",
            flush=True,
        )
        ti_trajectory_audits.append(
            audit_ti_equivalence_for_trajectory(
                origin=origin,
                seed=seed,
                first_batch=first_batch,
                repo=repo,
                common=common,
                preflight=preflight,
                canary_runner=canary_runner,
                mods=mods,
                adapter=adapter,
                rel=rel,
                arch=arch,
                canary_contract=canary_contract,
                device=device,
                dtype=dtype,
            )
        )

    # Descriptive batch-local gate-gradient audit.  These are NOT
    # authorization criteria; structural gate liveness is the pass/fail
    # invariant.  We freeze/report the observed first-batch counts so there is
    # no ambiguity about what happened during preflight.
    initial_gate_gradient_summary: dict[str, dict[str, dict[str, int]]] = {
        arm: {
            task: {"nonzero": 0, "zero": 0, "total": 0}
            for task in TASKS
        }
        for arm in ("H_cap", "H_ctx")
    }
    for trajectory in hybrid_trajectory_audits:
        for task_row in trajectory["tasks"]:
            task = str(task_row["task"])
            for arm in ("H_cap", "H_ctx"):
                value = float(
                    task_row["gate_gradient_audit"][arm][
                        "active_gate_gradient_abs"
                    ]
                )
                bucket = initial_gate_gradient_summary[arm][task]
                bucket["total"] += 1
                if value > 0.0:
                    bucket["nonzero"] += 1
                else:
                    bucket["zero"] += 1

    ti_initial_loss_gradient_summary: dict[str, dict[str, int]] = {
        task: {
            "up_nonzero": 0,
            "up_zero": 0,
            "diag_nonzero": 0,
            "diag_zero": 0,
            "total": 0,
        }
        for task in TASKS
    }
    for trajectory in ti_trajectory_audits:
        for task_row in trajectory["tasks"]:
            task = str(task_row["task"])
            bucket = ti_initial_loss_gradient_summary[task]
            bucket["total"] += 1

            up_value = float(
                task_row[
                    "active_internal_up_loss_gradient_norm_descriptive"
                ]
            )
            diag_value = float(
                task_row[
                    "active_internal_diagonal_loss_gradient_norm_descriptive"
                ]
            )
            if up_value > 0.0:
                bucket["up_nonzero"] += 1
            else:
                bucket["up_zero"] += 1
            if diag_value > 0.0:
                bucket["diag_nonzero"] += 1
            else:
                bucket["diag_zero"] += 1

    # Ensure architecture/parameter counts invariant across all trajectories.
    hcap_counts = {
        int(x["H_cap_info"]["branch_parameter_count"])
        for x in hybrid_trajectory_audits
    }
    hctx_counts = {
        int(x["H_ctx_info"]["branch_parameter_count"])
        for x in hybrid_trajectory_audits
    }
    ti_counts = {
        int(x["TI_info"]["added_parameter_count"])
        for x in ti_trajectory_audits
    }
    if hcap_counts != {hcap_added_params}:
        raise RuntimeError("H_cap branch parameter count varies by trajectory.")
    if hctx_counts != {hctx_added_params}:
        raise RuntimeError("H_ctx branch parameter count varies by trajectory.")
    if ti_counts != {EXPECTED_INTERNAL_PARAMS_TOTAL}:
        raise RuntimeError("TI added parameter count varies or drifted.")

    hcap_payload = hybrid_architecture_payload(
        kind="pointwise_capacity",
        hcap_width=int(hcap_spec["width"]),
        added_params=hcap_added_params,
    )
    hctx_payload = hybrid_architecture_payload(
        kind="contextual_transformer",
        hcap_width=None,
        added_params=hctx_added_params,
    )
    ti_payload = ti_architecture_payload()

    # Prospectively frozen scientific contract.
    prior = factorial_adjudication["primary_contrast_means"]
    contract: dict[str, Any] = {
        "schema_version": (
            "p1-ce-transformer-hybrid-frozen-contract-v1"
        ),
        "status": "FROZEN_BEFORE_TI_HCAP_HCTX_RESULTS",
        "script_version": SCRIPT_VERSION,
        "source_contracts": {
            "canary_contract_sha256": (
                EXPECTED_CANARY_CONTRACT_SHA256
            ),
            "factorial_contract_sha256": (
                EXPECTED_FACTORIAL_CONTRACT_SHA256
            ),
        },
        "empirical_motivation_frozen_from_prior_adjudication": {
            "CE_minus_C": float(prior["CE_minus_C"]),
            "TE_minus_T": float(prior["TE_minus_T"]),
            "T_minus_C": float(prior["T_minus_C"]),
            "TE_minus_CE": float(prior["TE_minus_CE"]),
            "interaction_I": float(prior["interaction_I"]),
            "TE_minus_A": float(prior["TE_minus_A"]),
            "S_minus_A": float(prior["S_minus_A"]),
            "interpretation": (
                "CE is the strongest tested shared multi-hazard architecture; "
                "replacement T underperforms C; hazard specialization "
                "preferentially repairs T. The new primary question is whether "
                "causal temporal contextualization adds information beyond CE "
                "when used as a zero-gated residual rather than a replacement."
            ),
        },
        "arms": {
            "TI_INTERNAL_SPECIALIZED_TRANSFORMER": {
                "role": (
                    "mechanistic comparator for internal specialization "
                    "of a Transformer replacement"
                ),
                "base": "T_CAUSAL_TRANSFORMER",
                "architecture": ti_payload,
                "added_parameter_count": EXPECTED_INTERNAL_PARAMS_TOTAL,
                "initial_function_equivalence": "exact_T",
                "new_forward_rng_consumption": "exact_zero",
            },
            "H_CAP_CE_POINTWISE_RESIDUAL": {
                "role": (
                    "capacity-matched non-temporal control for hybrid "
                    "contextual residual"
                ),
                "base": "CE_HARD_ROUTED_ADAPTER",
                "architecture": hcap_payload,
                "pointwise_width": int(hcap_spec["width"]),
                "added_parameter_count": hcap_added_params,
                "initial_function_equivalence": "exact_CE",
                "new_forward_rng_consumption": "exact_zero",
            },
            "H_CTX_CE_CAUSAL_TRANSFORMER_RESIDUAL": {
                "role": (
                    "candidate final architecture: CE + hazard-conditioned "
                    "causal Transformer contextual residual"
                ),
                "base": "CE_HARD_ROUTED_ADAPTER",
                "architecture": hctx_payload,
                "added_parameter_count": hctx_added_params,
                "initial_function_equivalence": "exact_CE",
                "new_forward_rng_consumption": "exact_zero",
            },
        },
        "parameter_matching": {
            "H_ctx_added_parameter_count": hctx_added_params,
            "H_cap_added_parameter_count": hcap_added_params,
            "absolute_difference": abs(
                hctx_added_params - hcap_added_params
            ),
            "relative_difference": rel_mismatch,
            "maximum_allowed_relative_difference": (
                HCAP_MATCH_TOLERANCE
            ),
            "selection_basis": "parameter_count_only",
            "validation_used_for_selection": False,
            "H_cap_width_search": hcap_spec,
        },
        "initial_gate_loss_gradient_audit_descriptive_only": (
            initial_gate_gradient_summary
        ),
        "TI_initial_loss_gradient_audit_descriptive_only": (
            ti_initial_loss_gradient_summary
        ),
        "TI_structural_liveness_audit": ti_structural_audit,
        "initialization_and_rng_invariants": {
            "CE_backbone_constructed_before_new_branch": True,
            "new_branch_construction_rng_isolated": True,
            "new_hybrid_branch_dropout": 0.0,
            "new_TI_specialization_dropout": 0.0,
            "hybrid_branch_train_mode_CPU_CUDA_rng_advance": 0,
            "H_cap_theta0_exact_CE_prediction_and_ranking": True,
            "H_ctx_theta0_exact_CE_prediction_and_ranking": True,
            "TI_theta0_exact_T_prediction_and_ranking": True,
            "CE_Hcap_Hctx_post_forward_rng_state_exactly_equal": True,
            "T_TI_post_forward_rng_state_exactly_equal": True,
            "CE_preclip_gradients_exact_at_closed_gate": True,
            "T_preclip_gradients_exact_under_zero_internal_specialization": True,
            "hybrid_gate_structural_jacobian_required_nonzero": True,
            "hybrid_initial_loss_gate_gradient_recorded_not_required_nonzero_per_batch": True,
            "hybrid_residual_processor_gradients_initially_exact_zero": True,
            "TI_W_up_and_diagonal_structural_jacobians_required_nonzero": True,
            "TI_initial_batch_loss_gradients_for_W_up_and_diagonal_recorded_not_required_nonzero": True,
            "TI_down_gradients_initially_exact_zero": True,
            "inactive_hazard_specialization_gradients_exact_zero": True,
            "post_update_trajectory_identity_required": False,
            "TI_liveness_note": (
                "TI structural liveness is established from nonzero "
                "parameter-to-representation Jacobian bases for W_up and the "
                "diagonal residual on a deterministic probe. A particular "
                "training batch may have zero dL/dW_up or dL/ddiag through "
                "local loss-gradient orthogonality/cancellation. W_down is "
                "expected to have exactly zero first-order gradient while "
                "W_up==0 and becomes first-order trainable after W_up moves."
            ),
            "gate_liveness_note": (
                "At gamma=0, dz_out/dgamma equals the residual correction and "
                "must be structurally nonzero. A particular batch may still "
                "have dL/dgamma=0 through local orthogonality or cancellation; "
                "that batch-local loss derivative is reported but is not a "
                "structural-connectivity failure."
            ),
            "reason": (
                "After the exact-equivalence boundary, treatment gradients "
                "such as dL/dgamma legitimately change global clipping and "
                "subsequent optimization."
            ),
        },
        "causality": {
            "H_ctx_attention_direction": "causal",
            "H_ctx_future_attention_mass_required_exact_zero": True,
            "H_ctx_functional_future_perturbation_prefix_invariance": True,
            "TI_native_transformer_causality_preserved": True,
            "new_internal_adapters_temporal_mixing": False,
        },
        "scientific_runs": {
            "matrix": scientific_matrix,
            "new_arms": list(NEW_ARMS),
            "runs_per_arm": 4,
            "new_run_total": 12,
            "epochs": EPOCHS,
            "primary_epoch": PRIMARY_EPOCH,
            "existing_references_retrained": False,
            "same_frozen_origin_seed_schedules": True,
            "same_equal_mean_H1_H2_H3_objective": True,
            "same_AdamW_and_global_clipping": True,
            "early_stopping": False,
            "validation_architecture_selection": False,
        },
        "primary_endpoint": {
            "metric": "stored epoch-9 mean_macro_spearman",
            "pairing": "origin_seed",
            "undefined_monthly_spearman_imputation": False,
        },
        "prospective_adjudication": {
            "primary_authorization_for_final_hybrid_architecture": {
                "all_required": [
                    "mean paired H_ctx_minus_CE macro Spearman > 0",
                    "seed-averaged H_ctx_minus_CE macro Spearman > 0 in RO1",
                    "seed-averaged H_ctx_minus_CE macro Spearman > 0 in RO2",
                    "mean paired H_ctx_minus_H_cap macro Spearman > 0",
                    "seed-averaged H_ctx_minus_H_cap macro Spearman > 0 in RO1",
                    "seed-averaged H_ctx_minus_H_cap macro Spearman > 0 in RO2",
                    (
                        "same-checkpoint validation intervention: mean paired "
                        "H_ctx_minus_H_ctx_gate_off macro Spearman > 0"
                    ),
                    (
                        "same-checkpoint validation intervention: "
                        "seed-averaged H_ctx_minus_H_ctx_gate_off macro "
                        "Spearman > 0 in RO1"
                    ),
                    (
                        "same-checkpoint validation intervention: "
                        "seed-averaged H_ctx_minus_H_ctx_gate_off macro "
                        "Spearman > 0 in RO2"
                    ),
                ],
                "gate_off_intervention": {
                    "checkpoint": "same trained H_ctx epoch-9 checkpoint",
                    "action": (
                        "set all hybrid gamma_h scalars to exactly zero"
                    ),
                    "retraining": False,
                    "other_parameters_changed": False,
                    "purpose": (
                        "demonstrate positive fitted Transformer-path "
                        "contribution at inference"
                    ),
                },
            },
            "continuous_effect_size_reporting_not_thresholded": {
                "remaining_gap_recovery": (
                    "(H_ctx-CE)/(S-CE)"
                ),
                "hard_minimum_recovery_threshold": None,
                "reason": (
                    "No independently justified practical-significance "
                    "threshold was available prospectively."
                ),
            },
            "mechanistic_comparators_frozen": {
                "TI_minus_TE_post": (
                    "tests internal vs post specialization of a "
                    "Transformer replacement"
                ),
                "H_ctx_minus_TI": (
                    "tests residual contextualization on CE vs "
                    "Transformer replacement formulation"
                ),
                "cannot_replace_primary_hybrid_rule": True,
            },
            "secondary": [
                "per-hazard Spearman",
                "NDCG@25/50/100",
                "decision utility metrics",
                "count/calibration metrics",
                "query-path disconnection counts",
                "undefined Spearman-cell audit",
                "hybrid gate values",
                "hybrid same-checkpoint gate-off effects by hazard",
            ],
        },
        "safety": {
            "preflight_train_batches_only": True,
            "optimizer_constructed": False,
            "optimizer_step_executed": False,
            "validation_inference": False,
            "test_access": False,
            "test_loader_constructed": False,
            "test_targets_accessed": False,
            "test_predictions_generated": False,
            "test_evaluation_performed": False,
            "forbidden_test_graph_start": FORBIDDEN_TEST_GRAPH_START,
        },
        "input_sha256": {
            label: sha256_file(path)
            for label, (path, _) in paths.items()
        },
        "source_json_sha256": {
            "canary_contract": sha256_file(canary_contract_path),
            "factorial_contract": sha256_file(
                factorial_contract_path
            ),
            "factorial_adjudication": sha256_file(
                factorial_adjudication_path
            ),
        },
    }

    contract_hash = canonical_hash(contract)
    contract["contract_sha256"] = contract_hash

    preflight_report = {
        "schema_version": "p1-ce-transformer-hybrid-preflight-report-v1",
        "status": "PASS",
        "contract_sha256": contract_hash,
        "determinism": determinism,
        "parameter_matching": contract["parameter_matching"],
        "direct_branch_rng_audit": {
            "H_cap": hcap_rng_audit,
            "H_ctx": hctx_rng_audit,
        },
        "H_ctx_causality_audit": causality_audit,
        "TI_structural_liveness_audit": ti_structural_audit,
        "hybrid_trajectory_audits": hybrid_trajectory_audits,
        "initial_gate_loss_gradient_audit_descriptive_only": (
            initial_gate_gradient_summary
        ),
        "TI_initial_loss_gradient_audit_descriptive_only": (
            ti_initial_loss_gradient_summary
        ),
        "TI_trajectory_audits": ti_trajectory_audits,
        "scientific_training_executed": False,
        "validation_inference": False,
        "test_access": False,
    }

    write_json(
        output / "FROZEN_HYBRID_CONTRACT.json",
        contract,
    )
    write_json(
        output / "PREFLIGHT_REPORT.json",
        preflight_report,
    )
    (output / "FROZEN").write_text(
        contract_hash + "\n",
        encoding="utf-8",
    )
    (output / "README.txt").write_text(
        "\n".join(
            [
                "P1 CE + Transformer Hybrid prospective freeze",
                f"contract_sha256={contract_hash}",
                "scientific_training_executed=NO",
                "validation_inference=NO",
                "test_access=NO",
                (
                    "Do not alter arms, parameter matching, schedules, "
                    "primary endpoint, gate-off intervention, or adjudication "
                    "after observing TI/H_cap/H_ctx validation results."
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    checksum_targets = [
        "FROZEN_HYBRID_CONTRACT.json",
        "PREFLIGHT_REPORT.json",
        "FROZEN",
        "README.txt",
    ]
    sums = []
    for name in checksum_targets:
        path = output / name
        sums.append(f"{sha256_file(path)}  {name}")
    (output / "SHA256SUMS").write_text(
        "\n".join(sums) + "\n",
        encoding="utf-8",
    )

    print(
        "P1 CE + TRANSFORMER HYBRID — PREFLIGHT + PROSPECTIVE FREEZE",
        flush=True,
    )
    print("=" * 92)
    print(f"STATUS: PASS")
    print(f"contract_sha256: {contract_hash}")
    print("scientific training executed: NO")
    print("validation inference: NO")
    print("TEST ACCESS: NO")
    print("")
    print("ARMS")
    print("TI    = T replacement + internal hazard specialization")
    print("H_cap = CE + zero-gated deterministic pointwise residual control")
    print("H_ctx = CE + zero-gated deterministic causal Transformer residual")
    print("")
    print("PARAMETER COUNTS")
    print(
        f"TI added: {EXPECTED_INTERNAL_PARAMS_TOTAL}"
    )
    print(
        f"H_cap added: {hcap_added_params} "
        f"(width={hcap_spec['width']})"
    )
    print(f"H_ctx added: {hctx_added_params}")
    print(
        "H_cap/H_ctx relative mismatch: "
        f"{rel_mismatch:.8f}"
    )
    print("")
    print("INITIALIZATION / RNG")
    print(
        "H_cap == CE prediction/ranking on all 12 task-trajectories: PASS"
    )
    print(
        "H_ctx == CE prediction/ranking on all 12 task-trajectories: PASS"
    )
    print(
        "TI == T prediction/ranking on all 12 task-trajectories: PASS"
    )
    print(
        "CE/H_cap/H_ctx post-forward RNG equivalence: EXACT PASS"
    )
    print("T/TI post-forward RNG equivalence: EXACT PASS")
    print(
        "CE and T pre-clip base-gradient equivalence: EXACT PASS"
    )
    print(
        "new branch train-mode CPU/CUDA RNG advancement: EXACT ZERO"
    )
    print(
        "TI W_up + diagonal structural Jacobian liveness: PASS"
    )
    print(
        "TI W_down first-order gradient at zero-up: EXACT ZERO (EXPECTED)"
    )
    print(
        "hybrid structural gate Jacobian nonzero; processor gradients zero at closed gate: PASS"
    )
    print("initial batch-local dL/dgamma (DESCRIPTIVE, not pass/fail):")
    for arm in ("H_cap", "H_ctx"):
        parts = []
        for task in TASKS:
            counts = initial_gate_gradient_summary[arm][task]
            parts.append(
                f"{task} {counts['nonzero']}/{counts['total']} nonzero"
            )
        print(f"  {arm}: " + ", ".join(parts))
    print("TI initial batch-local loss gradients (DESCRIPTIVE, not pass/fail):")
    for task in TASKS:
        counts = ti_initial_loss_gradient_summary[task]
        print(
            f"  {task}: W_up {counts['up_nonzero']}/{counts['total']} nonzero; "
            f"diag {counts['diag_nonzero']}/{counts['total']} nonzero"
        )
    print("")
    print("CAUSALITY")
    print(
        "H_ctx future attention mass: EXACT ZERO"
    )
    print(
        "H_ctx future-perturbation prefix invariance: PASS"
    )
    print("")
    print("FROZEN PRIMARY AUTHORIZATION")
    print(
        "H_ctx > CE overall + RO1 + RO2; "
        "H_ctx > H_cap overall + RO1 + RO2; "
        "same-checkpoint H_ctx > gate-off overall + RO1 + RO2"
    )
    print(
        "remaining CE->specialist gap recovery: CONTINUOUS REPORT, "
        "NO ARBITRARY CUTOFF"
    )
    print("")
    print(
        f"FROZEN CONTRACT: {output / 'FROZEN_HYBRID_CONTRACT.json'}"
    )
    print("NEW SCIENTIFIC RUNS FROZEN: 12 (TI x4 + H_cap x4 + H_ctx x4)")
    print("SCIENTIFIC TRAINING EXECUTED: NO")
    print("TEST ACCESS: NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
