#!/usr/bin/env python3
"""
05a_hazard_specialization_factorial_preflight_and_freeze_v1_1.py

Prospectively freeze and preflight the second row of the P1 2x2 factorial:

                         SHARED                 HAZARD-SPECIALIZED
    pointwise MLP        C (completed)          CE (new)
    causal Transformer   T (completed)          TE (new)

The completed shared C/T cells are immutable references from the bounded
Transformer canary. This script performs NO scientific training. It adds the
same bounded hard-routed residual adapter bank to C and T, proves exact
function preservation at initialization, proves routing/gradient isolation on
a frozen TRAIN batch, verifies the Transformer's causal trace remains exact,
and freezes the scientific contrasts before any CE/TE result exists.

Expert intervention
-------------------
For task h in {H1,H2,H3}, after the base sequence encoding S [N,T,64]:

    A_h(S) = W_up,h GELU(W_down,h S + b_down,h) + b_up,h
    S_h    = S + A_h(S)

with rank 16, hard routing by the canonical stable hazard id, and exact-zero
initialization of W_up,h and b_up,h. Therefore CE == C and TE == T exactly at
initialization while W_up can receive gradient immediately.

The adapter is applied after the existing C/T temporal sequence encoder and
before generic temporal pooling and the existing hazard cross-attention. No
new cross-time operation is introduced by the adapter itself.

Safety
------
- train-safe preflight batch only;
- no optimizer step;
- no validation inference;
- no test loader / target / prediction / evaluation access;
- output directory is create-once; overwrite is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import sys
import types
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

SCRIPT_VERSION = "1.0.1"

EXPECTED_PREFLIGHT_SCRIPT_SHA256 = (
    "08b7729f164fad5fb86cd3e8778116413e9a04f5fe27f4ae68b612f966f14662"
)
EXPECTED_CANARY_RUNNER_SHA256 = (
    "18052240fa0fabb725c529950e946a25a63cc067a13358381f6ec491d779bba2"
)
EXPECTED_CANARY_ADJUDICATOR_SHA256 = (
    "969e8bcfce9d9f93bf8a1746466438fd9a7e96c5661518820191dcff79f9765f"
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

BASE_ARM_BY_EXPERT_ARM = {
    "CE_HARD_ROUTED_ADAPTER": "C_CAPACITY_MLP",
    "TE_HARD_ROUTED_ADAPTER": "T_CAUSAL_TRANSFORMER",
}
NEW_ARMS = tuple(BASE_ARM_BY_EXPERT_ARM)
EXPERT_RANK = 16
SEQUENCE_DIM = 64
EXPECTED_PER_EXPERT_PARAMS = (
    SEQUENCE_DIM * EXPERT_RANK
    + EXPERT_RANK
    + EXPERT_RANK * SEQUENCE_DIM
    + SEQUENCE_DIM
)
EXPECTED_TOTAL_EXPERT_PARAMS = EXPECTED_PER_EXPERT_PARAMS * len(TASKS)
FORBIDDEN_TEST_GRAPH_START = 52
PRIMARY_EPOCH = 9
EPOCHS = 10

MODEL_PACKAGE = (
    "urban_resilience_models.v2_hazard_conditioned_functional_ugnn"
)
MEMORY_BASE = MODEL_PACKAGE + ".memory"

TEST_FLAG_KEYS = (
    "test_loader_constructed",
    "test_targets_accessed",
    "test_predictions_generated",
    "test_evaluation_performed",
)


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
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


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


def verify_no_test_flags(obj: Mapping[str, Any], label: str) -> None:
    for key in TEST_FLAG_KEYS:
        if bool(obj.get(key, False)):
            raise RuntimeError(f"{label}: forbidden test flag true: {key}")


def verify_source_implementations(
    *,
    preflight_path: Path,
    runner_path: Path,
    adjudicator_path: Path,
    common_path: Path,
) -> dict[str, str]:
    expected = {
        str(preflight_path): EXPECTED_PREFLIGHT_SCRIPT_SHA256,
        str(runner_path): EXPECTED_CANARY_RUNNER_SHA256,
        str(adjudicator_path): EXPECTED_CANARY_ADJUDICATOR_SHA256,
        str(common_path): EXPECTED_COMMON_SHA256,
    }
    observed: dict[str, str] = {}
    for raw, expected_sha in expected.items():
        path = Path(raw)
        if not path.is_file():
            raise RuntimeError(f"Missing pinned implementation: {path}")
        sha = sha256_file(path)
        if sha != expected_sha:
            raise RuntimeError(
                f"Pinned implementation SHA changed: {path}\n"
                f"expected={expected_sha}\nobserved={sha}"
            )
        observed[str(path)] = sha
    return observed


def verify_canary_adjudication(path: Path) -> dict[str, Any]:
    report = read_json(path)
    if report.get("status") != "PASS":
        raise RuntimeError("Canary adjudication is not PASS.")
    if report.get("contract_sha256") != EXPECTED_CANARY_CONTRACT_SHA256:
        raise RuntimeError("Canary adjudication contract SHA changed.")
    verify_no_test_flags(report.get("safety", {}), "canary adjudication")

    safety = report.get("safety", {})
    for key in (
        "model_constructed",
        "checkpoint_loaded",
        "validation_rerun",
        "predictions_generated",
        "undefined_spearman_imputed",
    ):
        if bool(safety.get(key, False)):
            raise RuntimeError(
                f"Canary adjudication safety invariant changed: {key}"
            )

    primary = report.get("primary_results") or {}
    t_a = float(primary["mean_paired_T_minus_A"])
    t_c = float(primary["mean_paired_T_minus_C"])
    gap = float(primary["mean_paired_specialist_minus_A"])
    recovery = float(primary["specialist_gap_recovery"])
    if not (math.isfinite(t_a) and math.isfinite(t_c)):
        raise RuntimeError("Canary primary contrasts are nonfinite.")
    if not (math.isfinite(gap) and gap > 0.0):
        raise RuntimeError("Frozen specialist-A macro gap is not positive.")
    if not math.isfinite(recovery):
        raise RuntimeError("Canary gap recovery is nonfinite.")
    if not (t_a < 0.0 and t_c < 0.0):
        raise RuntimeError(
            "Factorial follow-up requires the observed shared Transformer "
            "canary failure T-A<0 and T-C<0."
        )
    if bool(primary.get("authorize_big_hazard_conditioned_transformer")):
        raise RuntimeError(
            "Canary unexpectedly already authorizes the larger Transformer."
        )

    qsec = report.get("query_disconnection_secondary", {})
    event_totals = qsec.get("event_totals", {})
    if int(event_totals.get("C_CAPACITY_MLP", -1)) != 2:
        raise RuntimeError("Expected two recorded C query disconnections.")
    if int(event_totals.get("T_CAUSAL_TRANSFORMER", -1)) != 0:
        raise RuntimeError("Expected zero recorded T query disconnections.")

    return {
        "adjudication_sha256": sha256_file(path),
        "mean_paired_T_minus_A": t_a,
        "mean_paired_T_minus_C": t_c,
        "mean_paired_specialist_minus_A": gap,
        "specialist_gap_recovery": recovery,
        "origin_seed_averaged_T_minus_A": primary[
            "origin_seed_averaged_T_minus_A"
        ],
        "C_query_disconnection_events": 2,
        "T_query_disconnection_events": 0,
        "authorization_passed": False,
        "test_access": False,
    }


def normalize_ids(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        return [int(x) for x in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, np.ndarray):
        return [int(x) for x in value.reshape(-1).tolist()]
    if isinstance(value, (list, tuple, set)):
        out: list[int] = []
        for item in value:
            out.extend(normalize_ids(item))
        return out
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return [int(value)]
    return []


def maybe_get(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def infer_task_from_source(source: Any) -> tuple[str, int, str]:
    """Resolve canonical task from source-hazard embedding metadata only."""
    root = maybe_get(source, "source_hazard_query")
    if root is None:
        raise RuntimeError("Source has no source_hazard_query contract.")

    queue: list[tuple[str, Any]] = [("source_hazard_query", root)]
    seen: set[int] = set()
    ids_found: list[tuple[str, list[int]]] = []

    for _ in range(20):
        if not queue:
            break
        path, obj = queue.pop(0)
        if obj is None:
            continue
        marker = id(obj)
        if marker in seen:
            continue
        seen.add(marker)

        direct = maybe_get(obj, "stable_hazard_ids")
        ids = normalize_ids(direct)
        if ids:
            ids_found.append((path + ".stable_hazard_ids", ids))

        for child_name in (
            "source_embedding",
            "graph_lookup",
            "indices",
            "embedding",
        ):
            child = maybe_get(obj, child_name)
            if child is not None:
                queue.append((path + "." + child_name, child))

    canonical: list[tuple[str, list[int]]] = []
    for path, ids in ids_found:
        recognized = [x for x in ids if x in TASK_BY_STABLE_HAZARD_ID]
        if recognized:
            canonical.append((path, recognized))

    if not canonical:
        raise RuntimeError(
            "Could not resolve stable hazard id from source_hazard_query "
            "metadata."
        )

    all_ids = [x for _, ids in canonical for x in ids]
    unique = sorted(set(all_ids))
    if len(unique) != 1:
        raise RuntimeError(
            "Packed source is not hazard-homogeneous or metadata disagree: "
            f"{canonical}"
        )
    stable_id = unique[0]
    task = TASK_BY_STABLE_HAZARD_ID[stable_id]
    return task, stable_id, canonical[0][0]


class HardRoutedResidualAdapter(nn.Module):
    """64 -> rank -> 64 pointwise residual expert with zero output init."""

    def __init__(self, dim: int = SEQUENCE_DIM, rank: int = EXPERT_RANK):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=True)
        self.up = nn.Linear(rank, dim, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(torch.nn.functional.gelu(self.down(x)))


def module_parameter_count(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters())


def parameter_grad_norm(parameters: Sequence[nn.Parameter]) -> tuple[float, int]:
    total = 0.0
    tensors = 0
    for p in parameters:
        if p.grad is None:
            continue
        if not bool(torch.isfinite(p.grad).all().item()):
            raise RuntimeError("Nonfinite gradient in specialization preflight.")
        total += float(p.grad.detach().float().square().sum().cpu().item())
        tensors += 1
    return float(total ** 0.5), tensors


def module_grad_norm(module: nn.Module) -> tuple[float, int]:
    return parameter_grad_norm(list(module.parameters()))


def tensor_state_fingerprint(module: nn.Module, *, exclude_experts: bool) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        if exclude_experts and name.startswith("_p1_hazard_experts."):
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(json.dumps(list(value.shape)).encode("utf-8"))
        # numpy.tobytes() is scalar-safe and preserves the exact raw tensor
        # storage bytes; dtype and shape are already hashed separately above.
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def complete_parameter_fingerprint(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, p in sorted(module.named_parameters()):
        value = p.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(json.dumps(list(value.shape)).encode("utf-8"))
        # numpy.tobytes() is scalar-safe and preserves the exact raw tensor
        # storage bytes; dtype and shape are already hashed separately above.
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def expert_architecture_payload(base_arm: str) -> dict[str, Any]:
    return {
        "component_name": "p1_hard_routed_temporal_expert_adapter_bank",
        "component_kind": "hard_routed_residual_adapter",
        "base_arm": base_arm,
        "insertion": "post_sequence_encoding_pre_pooling_and_cross_attention",
        "sequence_dim": SEQUENCE_DIM,
        "rank": EXPERT_RANK,
        "expert_count": len(TASKS),
        "tasks": list(TASKS),
        "stable_hazard_id_by_task": dict(STABLE_HAZARD_ID_BY_TASK),
        "routing": "hard_by_canonical_stable_hazard_id",
        "activation": "gelu",
        "down_projection": "64_to_16_with_bias_default_initialization",
        "up_projection": "16_to_64_with_bias_exact_zero_initialization",
        "output_initialization": "exact_zero",
        "residual": True,
        "dropout": 0.0,
        "temporal_mixing_inside_adapter": False,
        "shared_backbone_preserved": True,
        "existing_hazard_cross_attention_preserved": True,
        "parameters_per_expert": EXPECTED_PER_EXPERT_PARAMS,
        "total_added_parameters": EXPECTED_TOTAL_EXPERT_PARAMS,
    }


def install_hard_routed_experts(
    *,
    runtime: Mapping[str, Any],
    base_arm: str,
    preflight: Any,
    provenance_module: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    complete = runtime["bundle"].complete_model
    urban_path, urban = preflight.find_unique_urban_memory_encoder(complete)
    sequence = urban.sequence_encoder

    if hasattr(sequence, "_p1_hazard_experts"):
        raise RuntimeError("Expert bank already installed on sequence encoder.")

    base_parameter_count = module_parameter_count(sequence)
    base_state_fingerprint = tensor_state_fingerprint(
        sequence, exclude_experts=False
    )

    experts = nn.ModuleDict(
        {task: HardRoutedResidualAdapter() for task in TASKS}
    ).to(device=device, dtype=dtype)
    if module_parameter_count(experts) != EXPECTED_TOTAL_EXPERT_PARAMS:
        raise RuntimeError(
            "Expert parameter count changed: "
            f"{module_parameter_count(experts)} != {EXPECTED_TOTAL_EXPERT_PARAMS}"
        )

    setattr(sequence, "_p1_hazard_experts", experts)
    setattr(sequence, "_p1_active_task", None)
    setattr(sequence, "_p1_active_stable_hazard_id", None)

    architecture_payload = expert_architecture_payload(base_arm)
    architecture_fingerprint = canonical_hash(architecture_payload)
    configuration_fingerprint = canonical_hash(
        {
            "architecture_fingerprint": architecture_fingerprint,
            "stable_hazard_id_by_task": STABLE_HAZARD_ID_BY_TASK,
            "rank": EXPERT_RANK,
        }
    )

    MemoryArchitectureProvenance = provenance_module.MemoryArchitectureProvenance
    MemoryExecutionLineage = provenance_module.MemoryExecutionLineage
    MemoryComputationProvenance = provenance_module.MemoryComputationProvenance

    original_sequence_forward = sequence.forward

    def adapt_encoding(encoding: Any, task: str, stable_id: int) -> Any:
        if task not in TASKS:
            raise RuntimeError(f"Unknown active expert task: {task}")
        values = encoding.encoded_sequence
        delta = sequence._p1_hazard_experts[task](values)
        adapted = values + delta
        adapted = torch.where(
            encoding.timestep_mask.unsqueeze(-1),
            adapted,
            torch.zeros_like(adapted),
        )
        if not bool(torch.isfinite(adapted).all().item()):
            raise RuntimeError("Expert adapter produced nonfinite sequence.")

        base_arch = (
            encoding.computation_provenance.architecture.architecture_fingerprint
        )
        architecture = MemoryArchitectureProvenance(
            component_name="p1_hard_routed_temporal_expert_adapter_bank",
            component_kind="hard_routed_residual_adapter",
            architecture_fingerprint=architecture_fingerprint,
            configuration_fingerprint=configuration_fingerprint,
            implementation_version="1.0",
            architecture_metadata={
                **architecture_payload,
                "base_sequence_architecture_fingerprint": base_arch,
            },
        )
        source_history = encoding.source_history
        lineage = MemoryExecutionLineage(
            operation_name="apply_p1_hard_routed_temporal_expert_adapter",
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
                "hard_routing": True,
                "adapter_rank": EXPERT_RANK,
                "temporal_mixing_inside_adapter": False,
                "base_encoder_kind": encoding.encoder_kind.value,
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
            encoded_sequence=adapted,
            computation_provenance=computation,
            encoding_name=(
                f"{encoding.encoding_name}__p1_hard_routed_{task}_adapter"
            ),
        )

    def sequence_forward_wrapper(self: nn.Module, *args: Any, **kwargs: Any):
        task = self._p1_active_task
        stable_id = self._p1_active_stable_hazard_id
        if task is None or stable_id is None:
            raise RuntimeError(
                "Expert sequence encoder executed without an active hazard route."
            )
        base_result = original_sequence_forward(*args, **kwargs)
        if hasattr(base_result, "public_output"):
            base_encoding = base_result.public_output
            adapted_encoding = adapt_encoding(base_encoding, task, int(stable_id))
            if not hasattr(base_result, "replace"):
                raise RuntimeError(
                    "TransformerEncoderRun lacks immutable replace(...) support."
                )
            return base_result.replace(public_output=adapted_encoding)
        return adapt_encoding(base_result, task, int(stable_id))

    sequence.forward = types.MethodType(sequence_forward_wrapper, sequence)

    def wrap_complete_method(method_name: str) -> None:
        if not hasattr(complete, method_name):
            return
        original = getattr(complete, method_name)
        if not callable(original):
            return

        def wrapped(self: nn.Module, source: Any, *args: Any, **kwargs: Any):
            task, stable_id, _ = infer_task_from_source(source)
            prev_task = sequence._p1_active_task
            prev_id = sequence._p1_active_stable_hazard_id
            sequence._p1_active_task = task
            sequence._p1_active_stable_hazard_id = stable_id
            try:
                return original(source, *args, **kwargs)
            finally:
                sequence._p1_active_task = prev_task
                sequence._p1_active_stable_hazard_id = prev_id

        setattr(complete, method_name, types.MethodType(wrapped, complete))

    wrap_complete_method("forward_with_run")
    wrap_complete_method("forward")

    observed_total = module_parameter_count(sequence)
    if observed_total != base_parameter_count + EXPECTED_TOTAL_EXPERT_PARAMS:
        raise RuntimeError(
            "Sequence parameter count after expert installation changed: "
            f"{observed_total} != "
            f"{base_parameter_count + EXPECTED_TOTAL_EXPERT_PARAMS}"
        )

    bundle_param_ids = {
        id(p) for p in runtime["bundle"].parameters() if p.requires_grad
    }
    expert_param_ids = {id(p) for p in experts.parameters() if p.requires_grad}
    if not expert_param_ids.issubset(bundle_param_ids):
        raise RuntimeError(
            "Registered expert parameters are absent from bundle.parameters()."
        )

    return {
        "urban_memory_module_path": urban_path,
        "base_arm": base_arm,
        "base_sequence_class": sequence.__class__.__name__,
        "base_sequence_parameter_count": base_parameter_count,
        "base_sequence_state_fingerprint_before_experts": base_state_fingerprint,
        "expert_parameter_count": EXPECTED_TOTAL_EXPERT_PARAMS,
        "expert_parameter_count_per_hazard": EXPECTED_PER_EXPERT_PARAMS,
        "specialized_sequence_parameter_count": observed_total,
        "expert_architecture_fingerprint": architecture_fingerprint,
        "expert_configuration_fingerprint": configuration_fingerprint,
        "expert_architecture_payload": architecture_payload,
        "experts_registered_in_bundle": True,
    }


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
        observed_task, stable_id, source_path = infer_task_from_source(
            sources[task]
        )
        if observed_task != task:
            raise RuntimeError(
                f"Source routing mismatch: key={task}, metadata={observed_task}"
            )
        if stable_id != STABLE_HAZARD_ID_BY_TASK[task]:
            raise RuntimeError(f"Stable hazard id drift for {task}.")
        if not source_path:
            raise RuntimeError("Hazard routing source path was not recorded.")
    return sources, audit


def run_output(
    *,
    runtime: Mapping[str, Any],
    source: Any,
    mods: Mapping[str, Any],
    seed: int,
    architecture_sha256: str,
    checkpoint_id: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    bundle = runtime["bundle"]
    bundle.train(False)
    with torch.no_grad():
        metadata = mods["stage05a"].run_metadata_for_inputs(
            mods["schemas"],
            source,
            seed=seed,
            config_hash=architecture_sha256,
            checkpoint_id=checkpoint_id,
        )
        run = bundle.complete_model.forward_with_run(
            source, run_metadata=metadata
        )
        pred = run.public_output.prediction_mean.detach().clone()
        rank = run.public_output.ranking_score
        if rank is None:
            raise RuntimeError("ranking_score missing in factorial preflight.")
        rank = rank.detach().clone()
    if not bool(torch.isfinite(pred).all().item()):
        raise RuntimeError("Nonfinite prediction in factorial preflight.")
    if not bool(torch.isfinite(rank).all().item()):
        raise RuntimeError("Nonfinite ranking score in factorial preflight.")
    return pred, rank


def expert_treatment_hash(
    *,
    base_treatment_hash: str,
    expert_info: Mapping[str, Any],
    canary_contract_sha256: str,
) -> str:
    return canonical_hash(
        {
            "base_treatment_architecture_sha256": base_treatment_hash,
            "canary_contract_sha256": canary_contract_sha256,
            "expert_architecture_fingerprint": expert_info[
                "expert_architecture_fingerprint"
            ],
            "insertion_boundary": (
                "post_sequence_encoding_pre_pooling_and_cross_attention"
            ),
            "routing": "hard_by_canonical_stable_hazard_id",
        }
    )


def assert_training_batch(
    graphs: Sequence[int],
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
) -> None:
    batch = set(map(int, graphs))
    train = set(map(int, train_indices))
    val = set(map(int, validation_indices))
    if not batch or not batch.issubset(train):
        raise RuntimeError("Preflight batch escaped frozen training cohort.")
    if batch & val:
        raise RuntimeError("Preflight batch intersects validation cohort.")
    if any(int(x) >= FORBIDDEN_TEST_GRAPH_START for x in batch):
        raise RuntimeError("Preflight batch reached sealed test axis.")


def gradient_isolation_audit(
    *,
    runtime: Mapping[str, Any],
    sources: Mapping[str, Any],
    mods: Mapping[str, Any],
    common: Any,
    seed: int,
    architecture_sha256: str,
) -> dict[str, Any]:
    bundle = runtime["bundle"]
    complete = bundle.complete_model
    _, urban = next(
        (name, module)
        for name, module in complete.named_modules()
        if module.__class__.__name__ == "UrbanMemoryEncoder"
    )
    sequence = urban.sequence_encoder
    experts: nn.ModuleDict = sequence._p1_hazard_experts

    rows: list[dict[str, Any]] = []
    for task_index, task in enumerate(TASKS):
        bundle.train(True)
        for p in bundle.parameters():
            p.grad = None
        before = complete_parameter_fingerprint(complete)

        source = sources[task]
        metadata = mods["stage05a"].run_metadata_for_inputs(
            mods["schemas"],
            source,
            seed=seed,
            config_hash=architecture_sha256,
            checkpoint_id=f"P1_FACTORIAL_GRAD_PREFLIGHT_{task}",
        )
        run = complete.forward_with_run(source, run_metadata=metadata)
        loss_cfg = mods["losses"].CompositeRankingLossConfig(random_seed=seed)
        loss = common.task_loss(
            mods=mods,
            run=run,
            source=source,
            loss_config=loss_cfg,
            sampling_step=task_index,
        )
        if not bool(torch.isfinite(loss.total).item()):
            raise RuntimeError(f"{task}: nonfinite preflight objective.")
        loss.total.backward()

        active_norm, active_tensors = module_grad_norm(experts[task])
        inactive: dict[str, dict[str, Any]] = {}
        for other in TASKS:
            if other == task:
                continue
            norm, tensors = module_grad_norm(experts[other])
            inactive[other] = {
                "gradient_norm": norm,
                "gradient_tensor_count": tensors,
            }
            if norm != 0.0:
                raise RuntimeError(
                    f"Inactive expert {other} received gradient while {task} active."
                )

        base_params = [
            p
            for name, p in sequence.named_parameters()
            if not name.startswith("_p1_hazard_experts.")
        ]
        base_norm, base_tensors = parameter_grad_norm(base_params)
        up_norm, up_tensors = module_grad_norm(experts[task].up)
        down_norm, down_tensors = module_grad_norm(experts[task].down)

        if not (active_norm > 0.0 and active_tensors > 0):
            raise RuntimeError(f"{task}: active expert received no gradient.")
        if not (up_norm > 0.0 and up_tensors > 0):
            raise RuntimeError(
                f"{task}: zero-initialized up projection did not receive gradient."
            )
        if down_norm != 0.0:
            raise RuntimeError(
                f"{task}: down projection gradient should be exact zero at "
                "zero-up initialization."
            )
        if not (base_norm > 0.0 and base_tensors > 0):
            raise RuntimeError(f"{task}: shared base sequence received no gradient.")

        after = complete_parameter_fingerprint(complete)
        if before != after:
            raise RuntimeError(
                f"{task}: parameters changed despite no optimizer step."
            )
        if runtime["bridge"].table.weight.grad is not None:
            raise RuntimeError(
                f"{task}: frozen identity bridge accumulated gradient."
            )

        rows.append(
            {
                "task": task,
                "stable_hazard_id": STABLE_HAZARD_ID_BY_TASK[task],
                "active_expert_gradient_norm": active_norm,
                "active_expert_gradient_tensor_count": active_tensors,
                "up_projection_gradient_norm": up_norm,
                "up_projection_gradient_tensor_count": up_tensors,
                "down_projection_gradient_norm": down_norm,
                "down_projection_gradient_tensor_count": down_tensors,
                "shared_base_sequence_gradient_norm": base_norm,
                "shared_base_sequence_gradient_tensor_count": base_tensors,
                "inactive_experts": inactive,
                "inactive_experts_exact_zero_gradient": True,
                "parameters_exactly_unchanged": True,
            }
        )

    for p in bundle.parameters():
        p.grad = None
    return {
        "tasks": rows,
        "all_active_experts_receive_gradient": True,
        "all_inactive_experts_exact_zero_gradient": True,
        "shared_base_receives_gradient_for_all_tasks": True,
        "zero_up_initialization_gradient_semantics_verified": True,
        "optimizer_step_executed": False,
    }


def causal_trace_audit(
    *,
    runtime: Mapping[str, Any],
    source: Any,
) -> dict[str, Any]:
    _, stable_id, _ = infer_task_from_source(source)
    task = TASK_BY_STABLE_HAZARD_ID[stable_id]
    complete = runtime["bundle"].complete_model
    _, urban = next(
        (name, module)
        for name, module in complete.named_modules()
        if module.__class__.__name__ == "UrbanMemoryEncoder"
    )
    sequence = urban.sequence_encoder
    if sequence.__class__.__name__ != "TransformerSequenceEncoder":
        raise RuntimeError("TE base is not native TransformerSequenceEncoder.")

    previous_task = sequence._p1_active_task
    previous_id = sequence._p1_active_stable_hazard_id
    sequence._p1_active_task = task
    sequence._p1_active_stable_hazard_id = stable_id
    sequence.eval()
    try:
        with torch.no_grad():
            tx_run = sequence(
                source.source_history,
                trace_policy="summary",
            )
    finally:
        sequence._p1_active_task = previous_task
        sequence._p1_active_stable_hazard_id = previous_id

    direction = tx_run.execution_metadata.attention_direction.value
    if direction != "causal":
        raise RuntimeError("TE lost causal Transformer direction.")
    future_mass: list[float] = []
    for layer in tx_run.layer_traces:
        value = layer.attention.summary.maximum_future_mass
        if value is None:
            raise RuntimeError("TE causal trace lacks maximum_future_mass.")
        future_mass.append(float(value))
    if any(x != 0.0 for x in future_mass):
        raise RuntimeError(f"TE causal future leakage detected: {future_mass}")
    return {
        "attention_direction": direction,
        "trace_policy": "summary",
        "layer_maximum_future_mass": future_mass,
        "causal_future_leakage_exact_zero": True,
        "adapter_temporal_mixing": False,
    }


def preflight_expert_arm(
    *,
    expert_arm: str,
    repo: Path,
    common: Any,
    preflight: Any,
    canary_runner: Any,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    arch: Any,
    seed: int,
    first_batch: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    canary_contract: Mapping[str, Any],
    provenance_module: Any,
) -> dict[str, Any]:
    base_arm = BASE_ARM_BY_EXPERT_ARM[expert_arm]

    base_runtime, base_hash, base_urban_path, base_cfg_hash = (
        canary_runner.build_treatment_runtime(
            arm=base_arm,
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
    )
    expert_runtime, expert_base_hash, expert_urban_path, expert_cfg_hash = (
        canary_runner.build_treatment_runtime(
            arm=base_arm,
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
    )
    if base_hash != expert_base_hash:
        raise RuntimeError(f"{expert_arm}: base treatment hash differs.")
    if base_urban_path != expert_urban_path:
        raise RuntimeError(f"{expert_arm}: UrbanMemory path differs.")
    if base_cfg_hash != expert_cfg_hash:
        raise RuntimeError(f"{expert_arm}: UrbanMemory config hash differs.")

    _, base_urban = preflight.find_unique_urban_memory_encoder(
        base_runtime["bundle"].complete_model
    )
    _, expert_urban_before = preflight.find_unique_urban_memory_encoder(
        expert_runtime["bundle"].complete_model
    )
    base_seq_fp = tensor_state_fingerprint(
        base_urban.sequence_encoder, exclude_experts=False
    )
    expert_seq_fp_before = tensor_state_fingerprint(
        expert_urban_before.sequence_encoder, exclude_experts=False
    )
    if base_seq_fp != expert_seq_fp_before:
        raise RuntimeError(
            f"{expert_arm}: base temporal parameter state is not identical "
            "between paired preflight constructions."
        )

    expert_info = install_hard_routed_experts(
        runtime=expert_runtime,
        base_arm=base_arm,
        preflight=preflight,
        provenance_module=provenance_module,
        device=device,
        dtype=dtype,
    )
    expert_hash = expert_treatment_hash(
        base_treatment_hash=base_hash,
        expert_info=expert_info,
        canary_contract_sha256=EXPECTED_CANARY_CONTRACT_SHA256,
    )

    _, expert_urban_after = preflight.find_unique_urban_memory_encoder(
        expert_runtime["bundle"].complete_model
    )
    expert_base_fp_after = tensor_state_fingerprint(
        expert_urban_after.sequence_encoder,
        exclude_experts=True,
    )
    if expert_base_fp_after != base_seq_fp:
        raise RuntimeError(
            f"{expert_arm}: installing experts mutated base temporal state."
        )

    # Use expert-runtime sources for both models so the numerical source tensor
    # is literally identical in the zero-initialization equivalence proof.
    sources, source_audit = build_sources(
        runtime=expert_runtime,
        common=common,
        repo=repo,
        mods=mods,
        adapter=adapter,
        rel=rel,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
    )

    equivalence: dict[str, Any] = {}
    for task in TASKS:
        source = sources[task]
        base_pred, base_rank = run_output(
            runtime=base_runtime,
            source=source,
            mods=mods,
            seed=seed,
            architecture_sha256=base_hash,
            checkpoint_id=f"P1_FACTORIAL_BASE_{base_arm}_{task}",
        )
        expert_pred, expert_rank = run_output(
            runtime=expert_runtime,
            source=source,
            mods=mods,
            seed=seed,
            architecture_sha256=expert_hash,
            checkpoint_id=f"P1_FACTORIAL_EXPERT_{expert_arm}_{task}",
        )
        pred_equal = torch.equal(base_pred, expert_pred)
        rank_equal = torch.equal(base_rank, expert_rank)
        if not pred_equal or not rank_equal:
            pred_max = float((base_pred - expert_pred).abs().max().cpu().item())
            rank_max = float((base_rank - expert_rank).abs().max().cpu().item())
            raise RuntimeError(
                f"{expert_arm}/{task}: zero-init function preservation failed; "
                f"pred_max={pred_max}, rank_max={rank_max}"
            )
        equivalence[task] = {
            "prediction_torch_equal": pred_equal,
            "ranking_torch_equal": rank_equal,
            "maximum_absolute_prediction_difference": 0.0,
            "maximum_absolute_ranking_difference": 0.0,
        }

    gradient_audit = gradient_isolation_audit(
        runtime=expert_runtime,
        sources=sources,
        mods=mods,
        common=common,
        seed=seed,
        architecture_sha256=expert_hash,
    )

    attention_audit = None
    if expert_arm == "TE_HARD_ROUTED_ADAPTER":
        attention_audit = causal_trace_audit(
            runtime=expert_runtime,
            source=sources["H1"],
        )

    if base_runtime["bridge"].table.weight.requires_grad:
        raise RuntimeError("Base runtime identity bridge became trainable.")
    if expert_runtime["bridge"].table.weight.requires_grad:
        raise RuntimeError("Expert runtime identity bridge became trainable.")

    return {
        "expert_arm": expert_arm,
        "base_arm": base_arm,
        "base_treatment_architecture_sha256": base_hash,
        "expert_treatment_architecture_sha256": expert_hash,
        "urban_memory_module_path": expert_urban_path,
        "urban_memory_config_hash": expert_cfg_hash,
        "expert": expert_info,
        "base_sequence_state_fingerprint": base_seq_fp,
        "expert_base_sequence_state_fingerprint_after_install": (
            expert_base_fp_after
        ),
        "base_state_exactly_preserved": True,
        "zero_initialization_function_equivalence": equivalence,
        "all_three_hazards_exact_prediction_and_ranking_equivalence": True,
        "gradient_isolation": gradient_audit,
        "causal_attention_audit": attention_audit,
        "source_audit_present": source_audit is not None,
        "optimizer_step_executed": False,
        "validation_inference": False,
        "test_access": False,
    }


def write_sha_manifest(directory: Path) -> None:
    files = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    text = "\n".join(
        f"{sha256_file(p)}  {p.name}" for p in sorted(files)
    ) + "\n"
    (directory / "SHA256SUMS").write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True, type=Path)
    ap.add_argument(
        "--canary-freeze-bundle",
        type=Path,
        default=Path.home() / "Downloads/P1_TRANSFORMER_CANARY_FREEZE_v1",
    )
    ap.add_argument(
        "--canary-scientific-dir",
        type=Path,
        default=Path.home() / "Downloads/P1_TRANSFORMER_CANARY_SCIENTIFIC_v1",
    )
    ap.add_argument(
        "--canary-adjudication-dir",
        type=Path,
        default=(
            Path.home() / "Downloads/P1_TRANSFORMER_CANARY_ADJUDICATION_v1_1"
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
        "--canary-adjudicator-script",
        type=Path,
        default=(
            Path.home()
            / "Downloads/04_transformer_canary_adjudication_v1_1.py"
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
            / "Downloads/P1_HAZARD_SPECIALIZATION_FACTORIAL_FREEZE_v1"
        ),
    )
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    repo = args.repo_root.expanduser().resolve()
    canary_freeze = args.canary_freeze_bundle.expanduser().resolve()
    canary_scientific = args.canary_scientific_dir.expanduser().resolve()
    canary_adjudication = args.canary_adjudication_dir.expanduser().resolve()
    preflight_path = args.canary_preflight_script.expanduser().resolve()
    runner_path = args.canary_runner_script.expanduser().resolve()
    adjudicator_path = args.canary_adjudicator_script.expanduser().resolve()
    common_path = args.common_helper.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()

    if out.exists():
        raise RuntimeError(f"Output already exists; refusing overwrite: {out}")
    if not repo.is_dir():
        raise RuntimeError(f"Repository root missing: {repo}")

    implementation_hashes = verify_source_implementations(
        preflight_path=preflight_path,
        runner_path=runner_path,
        adjudicator_path=adjudicator_path,
        common_path=common_path,
    )

    preflight = load_module(
        preflight_path, "_p1_canary_preflight_for_factorial_v1"
    )
    canary_runner = load_module(
        runner_path, "_p1_canary_runner_for_factorial_v1"
    )
    common = load_module(common_path, "_p1mh_common_factorial_freeze_v1")

    canary_contract = canary_runner.verify_contract(
        canary_freeze / "FROZEN_CANARY_CONTRACT.json",
        preflight_path,
    )
    if canary_contract["contract_sha256"] != EXPECTED_CANARY_CONTRACT_SHA256:
        raise RuntimeError("Frozen canary contract drifted.")

    scientific_summary = read_json(
        canary_scientific / "SCIENTIFIC_RUN_SUMMARY.json"
    )
    if scientific_summary.get("status") != "PASS_ALL_8_COMPLETE":
        raise RuntimeError("Canary scientific runs are not PASS_ALL_8_COMPLETE.")
    if int(scientific_summary.get("completed_run_count", -1)) != 8:
        raise RuntimeError("Expected eight completed shared-canary runs.")
    if scientific_summary.get("contract_sha256") != (
        EXPECTED_CANARY_CONTRACT_SHA256
    ):
        raise RuntimeError("Canary scientific summary contract mismatch.")
    verify_no_test_flags(scientific_summary, "canary scientific summary")

    adjudication_path = canary_adjudication / "CANARY_ADJUDICATION.json"
    prior_result = verify_canary_adjudication(adjudication_path)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    dtype = torch.float32
    determinism = configure_determinism(device)

    freeze_dir = repo / FREEZE_REL
    campaign = repo / SCIENTIFIC_CAMPAIGN_REL
    freeze = common.verify_freeze(freeze_dir)
    execution = common.verify_execution_freeze(campaign)
    mods = common.imports(repo)
    adapter = common.build_adapter(repo, mods, device=device, dtype=dtype)
    arch, arch_hash = common.architecture(repo, mods)
    rel = common.releases(repo, mods)
    if arch_hash != EXPECTED_A_ARCH_SHA256:
        raise RuntimeError("Reference A architecture hash changed.")

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    provenance_module = importlib.import_module(
        MEMORY_BASE + ".schemas.provenance"
    )

    a_rows = sorted(
        [row for row in freeze["rows"] if row["arm_id"] == "A_SHARED_CORRECT"],
        key=lambda row: (row["origin_id"], int(row["seed"])),
    )
    if len(a_rows) != 4:
        raise RuntimeError(f"Expected four A rows; observed {len(a_rows)}")

    row0 = a_rows[0]
    seed = int(row0["seed"])
    train_indices = common.parse_semicolon_ints(row0["train_graph_indices"])
    validation_indices = common.parse_semicolon_ints(
        row0["validation_graph_indices"]
    )
    schedule_path = (
        execution["paths"]["schedules"]
        / f"{row0['origin_id']}__s{seed}.json"
    )
    schedule = common.load_json(schedule_path)
    first_batch = tuple(
        int(x) for x in schedule["epochs"][0]["observed_batches"][0]
    )
    assert_training_batch(first_batch, train_indices, validation_indices)

    out.mkdir(parents=True)

    preflight_rows = []
    for expert_arm in NEW_ARMS:
        print(f"Preflight: {expert_arm}", flush=True)
        preflight_rows.append(
            preflight_expert_arm(
                expert_arm=expert_arm,
                repo=repo,
                common=common,
                preflight=preflight,
                canary_runner=canary_runner,
                mods=mods,
                adapter=adapter,
                rel=rel,
                arch=arch,
                seed=seed,
                first_batch=first_batch,
                device=device,
                dtype=dtype,
                canary_contract=canary_contract,
                provenance_module=provenance_module,
            )
        )

    by_arm = {row["expert_arm"]: row for row in preflight_rows}
    ce = by_arm["CE_HARD_ROUTED_ADAPTER"]
    te = by_arm["TE_HARD_ROUTED_ADAPTER"]
    if ce["expert"]["expert_parameter_count"] != te["expert"][
        "expert_parameter_count"
    ]:
        raise RuntimeError("CE and TE do not receive identical expert capacity.")
    specialized_param_diff = abs(
        int(ce["expert"]["specialized_sequence_parameter_count"])
        - int(te["expert"]["specialized_sequence_parameter_count"])
    )
    if specialized_param_diff != 14:
        raise RuntimeError(
            "CE/TE specialized parameter mismatch no longer preserves the "
            f"14-parameter C/T difference; observed {specialized_param_diff}."
        )
    if te["causal_attention_audit"] is None or not te[
        "causal_attention_audit"
    ]["causal_future_leakage_exact_zero"]:
        raise RuntimeError("TE causal leakage preflight failed.")

    # Reuse the exact four origin/seed rows; only CE/TE are new.
    matrix = []
    for row in a_rows:
        matrix.append(
            {
                "origin_id": row["origin_id"],
                "seed": int(row["seed"]),
                "reference_A_run_id": row["run_id"],
                "reference_C_run_id": (
                    f"{row['origin_id']}__C_CAPACITY_MLP__s{int(row['seed'])}"
                ),
                "reference_T_run_id": (
                    f"{row['origin_id']}__T_CAUSAL_TRANSFORMER__s{int(row['seed'])}"
                ),
                "new_arms": list(NEW_ARMS),
                "train_graph_indices": list(
                    common.parse_semicolon_ints(row["train_graph_indices"])
                ),
                "validation_graph_indices": list(
                    common.parse_semicolon_ints(row["validation_graph_indices"])
                ),
                "test_graphs_allowed": False,
            }
        )

    shared_t_minus_c = prior_result["mean_paired_T_minus_C"]
    contract_body = {
        "schema_version": "p1-hazard-specialization-factorial-freeze-v1",
        "status": "FROZEN_BEFORE_CE_TE_RESULTS",
        "script_version": SCRIPT_VERSION,
        "scientific_objective": (
            "maximize the probability that Paper 1 becomes a standout AI "
            "research contribution: technically ambitious, conceptually "
            "memorable, scientifically strong, and impressive enough to "
            "materially strengthen a highly competitive AI/ML research "
            "application, while making only claims supported by prospectively "
            "frozen evidence"
        ),
        "scientific_question": (
            "Does bounded hazard specialization repair multi-hazard negative "
            "transfer, and does temporal self-attention become beneficial once "
            "the same specialization capacity is provided to both the "
            "pointwise and Transformer temporal representations?"
        ),
        "factorial": {
            "rows": {
                "pointwise_MLP": {
                    "shared": "C_CAPACITY_MLP",
                    "hazard_specialized": "CE_HARD_ROUTED_ADAPTER",
                },
                "causal_Transformer": {
                    "shared": "T_CAUSAL_TRANSFORMER",
                    "hazard_specialized": "TE_HARD_ROUTED_ADAPTER",
                },
            },
            "factors": {
                "temporal_contextualization": [
                    "pointwise_no_cross_time_mixing",
                    "causal_self_attention",
                ],
                "hazard_specialization": [
                    "fully_shared_temporal_parameters",
                    "shared_backbone_plus_hard_routed_rank16_residual_experts",
                ],
            },
            "completed_shared_contrast_T_minus_C": shared_t_minus_c,
        },
        "causal_contrasts": {
            "specialization_pointwise": "CE - C",
            "specialization_transformer": "TE - T",
            "contextualization_shared": "T - C",
            "contextualization_specialized": "TE - CE",
            "factorial_interaction": (
                "I = (TE - T) - (CE - C) = (TE - CE) - (T - C)"
            ),
            "interaction_interpretation": (
                "I > 0 means hazard specialization improves the relative "
                "value of Transformer temporal contextualization beyond the "
                "specialization effect observed for the pointwise control"
            ),
        },
        "architectures": {
            "C_SHARED": {
                "status": "completed_immutable_reference",
                "canary_arm": "C_CAPACITY_MLP",
                "temporal_encoder": canary_contract["architectures"][
                    "C_CAPACITY_MLP"
                ]["temporal_encoder"],
            },
            "T_SHARED": {
                "status": "completed_immutable_reference",
                "canary_arm": "T_CAUSAL_TRANSFORMER",
                "temporal_encoder": canary_contract["architectures"][
                    "T_CAUSAL_TRANSFORMER"
                ]["temporal_encoder"],
            },
            "CE_HARD_ROUTED_ADAPTER": {
                "status": "new_scientific_arm",
                "base_arm": "C_CAPACITY_MLP",
                "base_temporal_encoder_parameter_count": ce["expert"][
                    "base_sequence_parameter_count"
                ],
                "expert_spec": ce["expert"]["expert_architecture_payload"],
                "expert_architecture_fingerprint": ce["expert"][
                    "expert_architecture_fingerprint"
                ],
                "specialized_temporal_parameter_count": ce["expert"][
                    "specialized_sequence_parameter_count"
                ],
                "treatment_architecture_sha256": ce[
                    "expert_treatment_architecture_sha256"
                ],
                "urban_memory_config_hash": ce["urban_memory_config_hash"],
            },
            "TE_HARD_ROUTED_ADAPTER": {
                "status": "new_scientific_arm",
                "base_arm": "T_CAUSAL_TRANSFORMER",
                "base_temporal_encoder_parameter_count": te["expert"][
                    "base_sequence_parameter_count"
                ],
                "expert_spec": te["expert"]["expert_architecture_payload"],
                "expert_architecture_fingerprint": te["expert"][
                    "expert_architecture_fingerprint"
                ],
                "specialized_temporal_parameter_count": te["expert"][
                    "specialized_sequence_parameter_count"
                ],
                "treatment_architecture_sha256": te[
                    "expert_treatment_architecture_sha256"
                ],
                "urban_memory_config_hash": te["urban_memory_config_hash"],
            },
        },
        "specialization_intervention": {
            "location": (
                "after base TemporalSequenceEncoding [N,T,64], before generic "
                "pooling and existing hazard-conditioned cross-attention"
            ),
            "equation": (
                "S_h = S + W_up,h GELU(W_down,h S + b_down,h) + b_up,h"
            ),
            "rank": EXPERT_RANK,
            "hard_route": dict(STABLE_HAZARD_ID_BY_TASK),
            "expert_count": 3,
            "parameters_per_expert": EXPECTED_PER_EXPERT_PARAMS,
            "total_added_parameters": EXPECTED_TOTAL_EXPERT_PARAMS,
            "same_added_capacity_in_CE_and_TE": True,
            "up_weight_initialization": "exact_zero",
            "up_bias_initialization": "exact_zero",
            "down_initialization": "PyTorch nn.Linear default",
            "dropout": 0.0,
            "temporal_mixing_inside_adapter": False,
            "existing_hazard_query_encoder_changed": False,
            "existing_hazard_cross_attention_changed": False,
            "existing_graph_ordered_AR_readout_changed": False,
            "function_preserving_initialization": (
                "CE == C and TE == T exactly before optimization"
            ),
            "qualification": (
                "CE-C and TE-T each combine bounded conditional capacity with "
                "hazard specialization. TE-CE and the factorial interaction "
                "are the cleanest contextualization contrasts because CE and "
                "TE receive identical expert capacity and routing."
            ),
        },
        "source_contract": {
            "A_architecture_sha256": EXPECTED_A_ARCH_SHA256,
            "canary_contract_sha256": EXPECTED_CANARY_CONTRACT_SHA256,
            "canary_adjudication_sha256": prior_result[
                "adjudication_sha256"
            ],
            "pinned_implementation_hashes": implementation_hashes,
        },
        "prior_canary_result_frozen_as_rationale_not_selection_target": (
            prior_result
        ),
        "scientific_runs": {
            "completed_shared_reference_runs": 8,
            "new_CE_runs": 4,
            "new_TE_runs": 4,
            "new_run_total": 8,
            "matrix": matrix,
        },
        "training_protocol": {
            "epochs": EPOCHS,
            "primary_epoch": PRIMARY_EPOCH,
            "graph_batch_schedule": (
                "reuse exact frozen execution schedule for matching origin/seed"
            ),
            "tasks": list(TASKS),
            "shared_objective": (
                "equal arithmetic mean of H1/H2/H3 full composite losses"
            ),
            "per_hazard_sampling_step": (
                "global_optimizer_step*3 + hazard_index"
            ),
            "optimizer": {
                "kind": "AdamW",
                "lr": 0.001,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.0001,
                "global_gradient_clip_norm": 1.0,
            },
            "no_early_stopping": True,
            "no_validation_architecture_selection": True,
            "no_hyperparameter_search": True,
            "no_adapter_rank_search": True,
            "no_routing_search": True,
        },
        "primary_endpoint": {
            "metric": "stored epoch-9 mean_macro_spearman",
            "undefined_monthly_spearman_imputation": False,
            "pairing": "origin and seed",
            "equal_hazard_macro_semantics": True,
        },
        "prospective_adjudication": {
            "mechanistic_support_for_specialized_transformer_contextualization": {
                "all_required": [
                    "mean paired TE_minus_CE macro Spearman > 0",
                    (
                        "seed-averaged TE_minus_CE macro Spearman > 0 in both "
                        "rolling origins"
                    ),
                    "mean paired factorial interaction I > 0",
                ],
                "interpretation_if_pass": (
                    "With identical bounded hazard-specialization capacity in "
                    "both rows, temporal self-attention contributes positive "
                    "incremental value and is specifically rescued relative "
                    "to its shared-setting effect."
                ),
            },
            "authorization_for_full_hazard_conditioned_transformer_program": {
                "all_required": [
                    (
                        "all mechanistic_support_for_specialized_transformer_"
                        "contextualization criteria pass"
                    ),
                    "mean paired TE_minus_A macro Spearman > 0",
                    (
                        "TE specialist-gap recovery >= 0.25, where recovery is "
                        "mean(TE-A)/mean(S-A) using the already-frozen "
                        "single-hazard specialist reference"
                    ),
                ],
                "interpretation_if_pass": (
                    "Authorize the larger hazard-conditioned Transformer "
                    "architecture program; this does not predeclare the final "
                    "architecture or paper claim."
                ),
            },
            "secondary_predeclared_contrasts": [
                "mean paired CE_minus_C",
                "mean paired TE_minus_T",
                "per-origin CE_minus_C",
                "per-origin TE_minus_T",
                "per-hazard monthly Spearman where defined",
                "NDCG@25/50/100 where frozen metrics are defined",
                "decision/capture metrics where already available",
                "undefined-Spearman cell counts without imputation",
                "query-path disconnection event counts",
            ],
        },
        "safety": {
            "test_access": False,
            "preflight_train_batch_only": True,
            "validation_inference_in_preflight": False,
            "optimizer_step_in_preflight": False,
            "test_loader_constructed": False,
            "test_targets_accessed": False,
            "test_predictions_generated": False,
            "test_evaluation_performed": False,
        },
    }

    contract_sha = canonical_hash(contract_body)
    contract = {**contract_body, "contract_sha256": contract_sha}

    preflight_report = {
        "schema_version": "p1-hazard-specialization-factorial-preflight-v1",
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "contract_sha256": contract_sha,
        "device": determinism,
        "preflight_reference_origin": row0["origin_id"],
        "preflight_reference_seed": seed,
        "preflight_train_batch": list(first_batch),
        "prior_canary": prior_result,
        "arms": preflight_rows,
        "CE_TE_identical_added_expert_parameter_count": (
            EXPECTED_TOTAL_EXPERT_PARAMS
        ),
        "CE_TE_total_temporal_parameter_difference": specialized_param_diff,
        "all_function_preservation_checks_passed": True,
        "all_gradient_routing_checks_passed": True,
        "TE_causal_future_leakage_exact_zero": True,
        "validation_inference": False,
        "optimizer_step_executed": False,
        "test_loader_constructed": False,
        "test_targets_accessed": False,
        "test_predictions_generated": False,
        "test_evaluation_performed": False,
        "scientific_CE_TE_training_executed": False,
    }

    write_json(out / "FROZEN_FACTORIAL_CONTRACT.json", contract)
    write_json(out / "PREFLIGHT_REPORT.json", preflight_report)
    write_json(
        out / "FROZEN",
        {
            "status": "FROZEN_BEFORE_CE_TE_RESULTS",
            "contract_sha256": contract_sha,
            "new_scientific_run_count": 8,
            "new_arms": list(NEW_ARMS),
            "test_access": False,
        },
    )

    report_lines = [
        "P1 HAZARD SPECIALIZATION 2x2 FACTORIAL — PREFLIGHT + FREEZE v1",
        "=" * 92,
        f"prior canary contract: {EXPECTED_CANARY_CONTRACT_SHA256}",
        f"new factorial contract: {contract_sha}",
        "scientific training executed: NO",
        "validation inference: NO",
        "TEST ACCESS: NO",
        "",
        "FACTORIAL",
        "C  = shared capacity-matched pointwise MLP (completed)",
        "T  = shared causal Transformer (completed)",
        "CE = C + hard-routed rank-16 hazard residual adapters (new)",
        "TE = T + identical hard-routed rank-16 hazard residual adapters (new)",
        "",
        "EXPERT CAPACITY",
        f"per hazard: {EXPECTED_PER_EXPERT_PARAMS}",
        f"total added to CE: {EXPECTED_TOTAL_EXPERT_PARAMS}",
        f"total added to TE: {EXPECTED_TOTAL_EXPERT_PARAMS}",
        f"CE-vs-TE total temporal parameter difference: {specialized_param_diff}",
        "",
        "INITIALIZATION / ROUTING PREFLIGHT",
    ]
    for row in preflight_rows:
        report_lines += [
            (
                f"{row['expert_arm']}: exact base prediction/ranking "
                "equivalence H1/H2/H3 = PASS"
            ),
            (
                f"{row['expert_arm']}: active expert gradients + inactive "
                "expert isolation = PASS"
            ),
        ]
    report_lines += [
        "TE causal future leakage exact zero: PASS",
        "",
        "PROSPECTIVE PRIMARY MECHANISTIC TEST",
        "TE-CE > 0, positive in both origins, and interaction I > 0",
        "I = (TE-T) - (CE-C) = (TE-CE) - (T-C)",
        "",
        "NEW SCIENTIFIC RUNS: 8 (CE x4 + TE x4)",
        f"FROZEN CONTRACT: {out / 'FROZEN_FACTORIAL_CONTRACT.json'}",
        "TEST ACCESS: NO",
    ]
    (out / "REPORT.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    write_sha_manifest(out)

    print("\n".join(report_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
