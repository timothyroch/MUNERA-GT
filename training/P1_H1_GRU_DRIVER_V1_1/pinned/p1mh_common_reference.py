from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import socket
import sys
import time
import types
from dataclasses import replace as dc_replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch


SCHEMA = "p1-multihazard-transformer-gate-campaign-execution-v1"
EXPECTED_FREEZE_FINGERPRINT = "d767d55458e9e177ab03172d64603294e8239fdfe65cf38866e0f6f672cba171"
EXPECTED_ARCHITECTURE_SHA256 = "9a8a5b510323ed1d3d72d2c798ddbbece72c8f1a5112f920a40c50dcf1105f19"
EXPECTED_PRESERVED_ADAPTER_SHA256 = "e6cdaed5396585638387520b742a51b67e7761f52aee5cb195ac9de81789edd5"

CURRENT_VIEW = "g22_current_full"
HISTORY_VIEW = "full_311_era5_overflow"
RELATION_VIEW = "full_multi_relation"
EXPECTED_CURRENT_RAW = 445
EXPECTED_CURRENT_MODEL = 890
EXPECTED_HISTORY = 137
GRAPH_BATCH_SIZE = 2
EPOCHS = tuple(range(10))
PRIMARY_EPOCH = 9

OPTIMIZER = {
    "algorithm": "torch.optim.AdamW",
    "lr": 1.0e-3,
    "weight_decay": 1.0e-4,
    "betas": [0.9, 0.999],
    "eps": 1.0e-8,
    "gradient_clip_norm": 1.0,
}

TASKS = ("H1", "H2", "H3")
TASK_HAZARD = {
    "H1": "pluvial_flood",
    "H2": "sewer_overflow",
    "H3": "winter_snow_ice",
}
ARM_TASKS = {
    "A_SHARED_CORRECT": TASKS,
    "B_SHARED_QUERY_BLIND": TASKS,
    "D_SHARED_HAZARD_MEMORY_OFF": TASKS,
    "E_H1_SPECIALIST": ("H1",),
    "E_H2_SPECIALIST": ("H2",),
    "E_H3_SPECIALIST": ("H3",),
}
TRAINED_ARMS = tuple(ARM_TASKS)
SHARED_ARMS = (
    "A_SHARED_CORRECT",
    "B_SHARED_QUERY_BLIND",
    "D_SHARED_HAZARD_MEMORY_OFF",
)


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n")


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(value), sort_keys=True, allow_nan=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def parse_semicolon_ints(value: str) -> tuple[int, ...]:
    return tuple(int(x) for x in str(value).split(";") if str(x).strip())


def parse_semicolon_strs(value: str) -> tuple[str, ...]:
    return tuple(x for x in str(value).split(";") if x)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bundle_dir() -> Path:
    return Path(__file__).resolve().parent


def load_cpu_helper():
    return load_module(
        bundle_dir() / "p1_multihazard_g22_cpu_runtime_smoke_v1_10.py",
        "p1mh_cpu_helper_v1",
    )


def load_canary_helper():
    return load_module(
        bundle_dir() / "p1_multihazard_g22_rtx4060_timing_vram_canary_v1.py",
        "p1mh_canary_helper_v1",
    )


def load_bridge_module():
    return load_module(
        bundle_dir() / "p1_multihazard_identity_bridge_v1.py",
        "p1mh_identity_bridge_v1",
    )


def configure_determinism(device: torch.device) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.cuda.set_device(device)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor_sha256(tensor: torch.Tensor) -> str:
    t = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(t.dtype).encode())
    h.update(str(tuple(t.shape)).encode())
    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def l2(tensor: torch.Tensor | None) -> float | None:
    if tensor is None:
        return None
    return float(torch.linalg.vector_norm(tensor.detach()).cpu().item())


def parameter_fingerprint(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def acquire_lock(path: Path, purpose: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "purpose": purpose,
        "created_unix": time.time(),
    }
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise RuntimeError(
            f"Lock already exists: {path}. Remove it only after confirming the recorded process is dead."
        )
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def release_lock(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def ensure_campaign_layout(root: Path) -> None:
    for name in (
        "execution_frozen_v1",
        "preflight",
        "runs",
        "checkpoints",
        "predictions",
        "metrics",
        "training",
        "gradient_diagnostics",
        "intervention_audits",
        "optimizer_states",
        "logs",
        "locks",
        "queue",
        "reports",
        "failed",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)


def verify_manifest(directory: Path) -> dict[str, str]:
    manifest = directory / "SHA256SUMS"
    if not manifest.is_file():
        raise RuntimeError(f"Missing SHA256SUMS: {manifest}")
    result: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        path = directory / name
        if not path.is_file():
            raise RuntimeError(f"Frozen manifest member missing: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(f"Frozen manifest mismatch for {name}: {observed} != {expected}")
        result[name] = observed
    return result


def verify_freeze(freeze_dir: Path) -> dict[str, Any]:
    manifest = verify_manifest(freeze_dir)
    marker = load_json(freeze_dir / "FROZEN")
    provenance = load_json(freeze_dir / "SCIENTIFIC_FREEZE_PROVENANCE.json")
    if marker.get("status") != "FROZEN":
        raise RuntimeError("Scientific matrix marker is not FROZEN.")
    if marker.get("freeze_fingerprint") != EXPECTED_FREEZE_FINGERPRINT:
        raise RuntimeError("Scientific matrix freeze fingerprint changed.")
    if provenance.get("freeze_fingerprint") != EXPECTED_FREEZE_FINGERPRINT:
        raise RuntimeError("Scientific freeze provenance fingerprint changed.")
    rows = read_csv_rows(freeze_dir / "RUN_MATRIX_FROZEN_24.csv")
    if len(rows) != 24:
        raise RuntimeError(f"Frozen matrix row count changed: {len(rows)}")
    observed_arms = tuple(dict.fromkeys(row["arm_id"] for row in rows))
    if set(observed_arms) != set(TRAINED_ARMS):
        raise RuntimeError(f"Frozen matrix arms changed: {observed_arms}")
    for row in rows:
        if str(row["test_graphs_allowed"]).lower() not in {"false", "0"}:
            raise RuntimeError(f"Frozen row allows test access: {row['run_id']}")
        body = dict(row)
        stored = body.pop("row_sha256")
        # Freeze script hashed the row with native int/bool values before CSV serialization.
        reconstructed = {
            "run_id": body["run_id"],
            "origin_id": body["origin_id"],
            "arm_id": body["arm_id"],
            "family": body["family"],
            "seed": int(body["seed"]),
            "tasks": body["tasks"],
            "epochs": body["epochs"],
            "primary_epoch": int(body["primary_epoch"]),
            "train_graph_indices": body["train_graph_indices"],
            "validation_graph_indices": body["validation_graph_indices"],
            "test_graphs_allowed": False,
            "query_policy": body["query_policy"],
            "hazard_memory_policy": body["hazard_memory_policy"],
            "comparator": body["comparator"],
            "status": body["status"],
        }
        if canonical_hash(reconstructed) != stored:
            raise RuntimeError(f"Frozen row fingerprint changed: {row['run_id']}")
    return {
        "freeze_fingerprint": EXPECTED_FREEZE_FINGERPRINT,
        "manifest": manifest,
        "rows": rows,
        "provenance_sha256": sha256_file(freeze_dir / "SCIENTIFIC_FREEZE_PROVENANCE.json"),
        "matrix_sha256": sha256_file(freeze_dir / "RUN_MATRIX_FROZEN_24.csv"),
    }


def get_row(freeze_dir: Path, run_id: str) -> dict[str, str]:
    matches = [row for row in read_csv_rows(freeze_dir / "RUN_MATRIX_FROZEN_24.csv") if row["run_id"] == run_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one frozen row for {run_id}; found {len(matches)}")
    return matches[0]


def row_protocol(row: Mapping[str, str], *, schedule_sha256: str, architecture_sha256: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "freeze_fingerprint": EXPECTED_FREEZE_FINGERPRINT,
        "frozen_row_sha256": row["row_sha256"],
        "run_id": row["run_id"],
        "origin_id": row["origin_id"],
        "arm_id": row["arm_id"],
        "seed": int(row["seed"]),
        "tasks": list(parse_semicolon_strs(row["tasks"])),
        "epochs": list(EPOCHS),
        "primary_epoch": PRIMARY_EPOCH,
        "train_graph_indices": list(parse_semicolon_ints(row["train_graph_indices"])),
        "validation_graph_indices": list(parse_semicolon_ints(row["validation_graph_indices"])),
        "graph_batch_size": GRAPH_BATCH_SIZE,
        "schedule_sha256": schedule_sha256,
        "architecture_sha256": architecture_sha256,
        "information_contract": {
            "current_view": CURRENT_VIEW,
            "current_raw_features": EXPECTED_CURRENT_RAW,
            "current_model_channels": EXPECTED_CURRENT_MODEL,
            "history_view": HISTORY_VIEW,
            "history_features": EXPECTED_HISTORY,
            "relation_view": RELATION_VIEW,
        },
        "objective": {
            "name": "G2.2 full-composite default per hazard",
            "loss_class": "CompositeRankingLossConfig(random_seed=seed)",
            "shared_aggregation": "equal arithmetic mean of per-hazard total losses before one backward/optimizer step",
            "sampling_step": "shared: global_optimizer_step*3 + hazard_index; specialist: global_optimizer_step",
            "H2_mask": "exact frozen target_mask only",
        },
        "optimizer": OPTIMIZER,
        "validation": {
            "interval_epochs": 1,
            "checkpoint_selection": False,
            "primary_epoch": PRIMARY_EPOCH,
            "per_hazard_primary": "monthly Spearman",
            "macro_primary": "equal-hazard mean monthly Spearman",
        },
        "query_policy": row["query_policy"],
        "hazard_memory_policy": row["hazard_memory_policy"],
        "bridge_policy": "three-row experiment-local embedding; fixed by current G2.2 runtime; existing query encoder trainable",
        "test_access": False,
    }


def runtime_paths(repo: Path) -> dict[str, Path]:
    base = repo / "data/ville_ai_unified_484_v0_ugnnv2"
    return {
        "base": base,
        "stage04": base / "model_inputs/v2_pluvial_drainage_graph_v22_information_enriched_v1_1",
        "stage04b": base / "v22_information_enrichment/tensor_equivalence_validation_v1_1_ulp_patch",
        "stage05a": base / "v22_information_enrichment/05a_freeze_v22_architecture.py",
        "h2": base / "multihazard_targets/H2_rain_overflow_event_days_v1",
        "preserved_adapter": Path("workspace/PRE_P1_CORE_PHASE6_PRESERVATION_20260823/information_enriched_history_adapter.PHASE6_WORKING.py"),
    }


def imports(repo: Path) -> dict[str, Any]:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    p = runtime_paths(repo)
    cpu = load_cpu_helper()
    canary = load_canary_helper()
    bridge_mod = load_bridge_module()
    adapter_mod = load_module(p["preserved_adapter"], "p1mh_preserved_phase6_adapter_v1")
    stage05a = load_module(p["stage05a"], "p1mh_stage05a_v1")
    return {
        "cpu": cpu,
        "canary": canary,
        "bridge_mod": bridge_mod,
        "adapter_mod": adapter_mod,
        "stage05a": stage05a,
        "g22": importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.g22_architecture_factory"),
        "query_mod": importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.hazard_query_encoder"),
        "embedding_mod": importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.hazard_embeddings"),
        "schedule": importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.v22_schedule_smoke"),
        "losses": importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.ranking_losses"),
        "metrics": importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.metrics"),
        "schemas": importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.schemas"),
        "checkpoint": importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.checkpoint"),
    }


def build_adapter(repo: Path, mods: Mapping[str, Any], *, device: torch.device, dtype: torch.dtype):
    p = runtime_paths(repo)
    if sha256_file(p["preserved_adapter"]) != EXPECTED_PRESERVED_ADAPTER_SHA256:
        raise RuntimeError("Preserved Phase-6 adapter SHA changed.")
    adapter = mods["adapter_mod"].InformationEnrichedHistoryAdapter(
        stage04_root=p["stage04"],
        current_view=CURRENT_VIEW,
        history_view=HISTORY_VIEW,
        relation_view=RELATION_VIEW,
        stage04b_root=p["stage04b"],
        device=device,
        dtype=dtype,
        verify_hashes=True,
        allow_zero_history=True,
    )
    if int(adapter.current_contract["feature_count"]) != EXPECTED_CURRENT_RAW:
        raise RuntimeError("Current raw feature width changed.")
    if int(adapter.current_contract["model_channel_count"]) != EXPECTED_CURRENT_MODEL:
        raise RuntimeError("Current model channel width changed.")
    if len(adapter.current_feature_names) != EXPECTED_CURRENT_MODEL:
        raise RuntimeError("Current feature-name count changed.")
    if len(adapter.history_feature_names) != EXPECTED_HISTORY:
        raise RuntimeError("History width changed.")
    return adapter


def architecture(repo: Path, mods: Mapping[str, Any]) -> tuple[Any, str]:
    arch = mods["g22"].G22FirstExperimentArchitectureConfig()
    arch.validate()
    observed = mods["stage05a"].canonical_hash(arch.to_dict())
    if observed != EXPECTED_ARCHITECTURE_SHA256:
        raise RuntimeError(f"Current G2.2 architecture hash changed: {observed}")
    return arch, observed


def releases(repo: Path, mods: Mapping[str, Any]) -> dict[str, Any]:
    p = runtime_paths(repo)
    cpu = mods["cpu"]
    h3_release, h3_history = cpu.unique_h3_recovery(repo)
    h2_target_path, h2_mask_path = cpu.resolve_target_files(p["h2"])
    h3_target_path, h3_mask_path = cpu.resolve_target_files(h3_release)
    return {
        "h2_release": p["h2"],
        "h2_target_path": h2_target_path,
        "h2_mask_path": h2_mask_path,
        "h2_target": np.load(h2_target_path, mmap_mode="r"),
        "h2_mask": np.load(h2_mask_path, mmap_mode="r"),
        "h3_release": h3_release,
        "h3_history": h3_history,
        "h3_target_path": h3_target_path,
        "h3_mask_path": h3_mask_path,
        "h3_target": np.load(h3_target_path, mmap_mode="r"),
        "h3_mask": np.load(h3_mask_path, mmap_mode="r"),
    }


def create_bridge_and_query(
    *, mods: Mapping[str, Any], arch: Any, seed: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module, dict[str, int]]:
    default_embedding, query_encoder = mods["g22"].build_g22_hazard_modules(
        arch, random_seed=seed, device=device, dtype=dtype
    )
    default_h1 = default_embedding.lookup_names(("pluvial_flood",))
    h1_embedding = default_h1.embeddings[0].detach().clone()
    h1_stable_id = int(default_h1.indices.stable_hazard_ids[0].item())
    canonical_ids = tuple(int(x) for x in default_embedding.vocabulary.stable_hazard_ids)
    bridge = mods["bridge_mod"].ExperimentLocalHazardIdentityLayer(
        h1_canonical_stable_id=h1_stable_id,
        h1_canonical_embedding=h1_embedding,
        embedding_mode=default_embedding.mode,
        hazard_index_batch_cls=mods["embedding_mod"].HazardIndexBatch,
        hazard_embedding_lookup_cls=mods["embedding_mod"].HazardEmbeddingLookup,
        canonical_stable_ids=canonical_ids,
        initialization_std=float(getattr(default_embedding, "initialization_std", 0.02)),
    ).to(device=device, dtype=dtype)
    stable = {identity.task_id: int(identity.stable_id) for identity in bridge.identities}
    return default_embedding, query_encoder, bridge, stable


def batch_context(adapter: Any, graph_indices: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[float, ...], tuple[str, ...]]:
    batch = adapter.build_adapter_batch(
        graph_indices,
        require_model_eligible=True,
        include_targets=True,
    )
    if tuple(int(x) for x in batch.graph_indices) != tuple(int(x) for x in graph_indices):
        raise RuntimeError("Adapter changed graph order.")
    months: list[int] = []
    horizons: list[float] = []
    periods: list[str] = []
    for _, row in batch.graph_rows.iterrows():
        period = str(row["prediction_origin_period_month"])
        periods.append(period)
        months.append(int(pd.Period(period, freq="M").month))
        horizon = float(row["forecast_horizon_months"])
        if not math.isfinite(horizon) or horizon <= 0:
            raise RuntimeError("Forecast horizon is not finite/positive.")
        horizons.append(horizon)
    return tuple(months), tuple(horizons), tuple(periods)


def make_batch_query(
    *, bridge: torch.nn.Module, query_encoder: torch.nn.Module, mods: Mapping[str, Any],
    node_batch_index: torch.Tensor, hazard_name: str, months: tuple[int, ...],
    horizons: tuple[float, ...], device: torch.device, dtype: torch.dtype,
):
    graph_count = len(months)
    graph_lookup = bridge.lookup_names(tuple(hazard_name for _ in range(graph_count)))
    membership = node_batch_index.to(device=graph_lookup.embeddings.device)
    if membership.ndim != 1 or membership.dtype != torch.long:
        raise RuntimeError("node_batch_index contract changed.")
    if int(membership.min().item()) != 0 or int(membership.max().item()) != graph_count - 1:
        raise RuntimeError("node_batch_index no longer matches graph cardinality.")
    node_lookup = mods["embedding_mod"].NodeAlignedHazardEmbeddingLookup(
        node_embeddings=graph_lookup.embeddings[membership],
        graph_lookup=graph_lookup,
        node_batch_index=membership,
    )
    context = mods["query_mod"].HazardQueryContext(
        month_indices=mods["query_mod"].ScopedHazardQueryTensor(
            values=torch.tensor(months, dtype=torch.long, device=device),
            scope="graph",
            name="month_indices",
        ),
        forecast_horizon_steps=mods["query_mod"].ScopedHazardQueryTensor(
            values=torch.tensor(horizons, dtype=dtype, device=device),
            scope="graph",
            name="forecast_horizon_steps",
        ),
    )
    query = query_encoder(node_lookup, context=context)
    if int(query.query.shape[0]) != int(node_batch_index.numel()):
        raise RuntimeError("Node-aligned hazard-query row count changed.")
    if not bool(torch.isfinite(query.query).all().item()):
        raise RuntimeError("Nonfinite hazard query.")
    return query


def stack_release_rows(helper: Any, array_mm: np.ndarray, graph_indices: tuple[int, ...], *, mask: bool) -> np.ndarray:
    rows = []
    for g in graph_indices:
        rows.append(np.asarray(helper.mask_row(array_mm, int(g)) if mask else helper.target_row(array_mm, int(g))))
    return np.concatenate(rows, axis=0)


def identity_task_for_arm(arm_id: str, task: str) -> str:
    if arm_id == "B_SHARED_QUERY_BLIND":
        return "H1"
    return task


def build_task_sources(
    *, repo: Path, mods: Mapping[str, Any], adapter: Any, default_embedding: torch.nn.Module,
    bridge: torch.nn.Module, query_encoder: torch.nn.Module, stable_by_task: Mapping[str, int],
    rel: Mapping[str, Any], graph_indices: tuple[int, ...], arm_id: str,
    device: torch.device, dtype: torch.dtype,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if arm_id not in ARM_TASKS:
        raise RuntimeError(f"Unknown frozen arm: {arm_id}")
    canonical = adapter.build_complete_model_inputs(
        graph_indices,
        hazard_embedding=default_embedding,
        hazard_query_encoder=query_encoder,
        include_targets=True,
    )
    months, horizons, periods = batch_context(adapter, graph_indices)
    target_names = tuple(canonical.source_graph.target_names)
    target_horizons = tuple(canonical.source_graph.target_horizons)
    if len(target_names) != 1 or len(target_horizons) != 1:
        raise RuntimeError("Frozen scalar readout target slot changed.")
    helper = mods["cpu"]
    raw_targets = {
        "H1": canonical.source_graph.targets.detach().clone(),
        "H2": torch.from_numpy(stack_release_rows(helper, rel["h2_target"], graph_indices, mask=False).astype(np.float32, copy=True)).to(device=device, dtype=dtype),
        "H3": torch.from_numpy(stack_release_rows(helper, rel["h3_target"], graph_indices, mask=False).astype(np.float32, copy=True)).to(device=device, dtype=dtype),
    }
    masks = {
        "H1": canonical.source_graph.target_mask.detach().clone().to(torch.bool),
        "H2": torch.from_numpy(stack_release_rows(helper, rel["h2_mask"], graph_indices, mask=True).astype(np.bool_, copy=True)).to(device=device),
        "H3": torch.from_numpy(stack_release_rows(helper, rel["h3_mask"], graph_indices, mask=True).astype(np.bool_, copy=True)).to(device=device),
    }
    sources: dict[str, Any] = {}
    audits: dict[str, Any] = {"periods": list(periods), "tasks": {}}
    for task in ARM_TASKS[arm_id]:
        runtime_target, target_audit = helper.sanitize_target_for_schema(
            task=task,
            raw_target=raw_targets[task],
            target_mask=masks[task],
        )
        identity_task = identity_task_for_arm(arm_id, task)
        identity_hazard = TASK_HAZARD[identity_task]
        query = make_batch_query(
            bridge=bridge,
            query_encoder=query_encoder,
            mods=mods,
            node_batch_index=canonical.source_graph.node_batch_index,
            hazard_name=identity_hazard,
            months=months,
            horizons=horizons,
            device=device,
            dtype=dtype,
        )
        graph = dc_replace(
            canonical.source_graph,
            hazard_ids=torch.full(
                (len(graph_indices),),
                int(stable_by_task[identity_task]),
                dtype=torch.long,
                device=device,
            ),
            targets=runtime_target,
            target_mask=masks[task],
            target_names=target_names,
            target_horizons=target_horizons,
        )
        source = canonical.replace(source_graph=graph, source_hazard_query=query)
        if source.source_history is not canonical.source_history:
            raise RuntimeError("History object identity changed at task wrapper boundary.")
        if source.compiled_relation_registry is not canonical.compiled_relation_registry:
            raise RuntimeError("Relation registry identity changed at task wrapper boundary.")
        sources[task] = source
        audits["tasks"][task] = {
            "scientific_hazard": TASK_HAZARD[task],
            "query_identity_task": identity_task,
            "query_identity_hazard": identity_hazard,
            "stable_id": int(stable_by_task[identity_task]),
            "valid_count": int(masks[task].sum().item()),
            "target_runtime": target_audit,
            "query_sha256": tensor_sha256(query.query),
        }
    if arm_id == "B_SHARED_QUERY_BLIND":
        queries = [sources[t].source_hazard_query.query for t in TASKS]
        if not (torch.equal(queries[0], queries[1]) and torch.equal(queries[0], queries[2])):
            raise RuntimeError("Query-blind arm leaks hazard identity: H1/H2/H3 queries differ under identical context.")
        hazard_ids = [sources[t].source_graph.hazard_ids for t in TASKS]
        if not (torch.equal(hazard_ids[0], hazard_ids[1]) and torch.equal(hazard_ids[0], hazard_ids[2])):
            raise RuntimeError("Query-blind arm leaks hazard identity through source_graph.hazard_ids.")
        audits["query_blind_exact"] = True
    return sources, audits


def apply_hazard_memory_off(bundle: Any) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "arm": "D_SHARED_HAZARD_MEMORY_OFF",
        "boundary": None,
        "call_count": 0,
        "post_exact_zero": False,
        "fusion_input_preserved_exact": False,
    }
    fusion = bundle.complete_model.base_model.node_state_pipeline.node_state_fusion
    original_extract = fusion.extract_component_tensors

    def wrapped_extract(self, inputs):
        original_components = original_extract(inputs)
        if "hazard_memory_state" not in original_components:
            raise RuntimeError("Frozen node fusion no longer extracts hazard_memory_state.")
        pre = original_components["hazard_memory_state"]
        post = torch.zeros_like(pre)
        components = dict(original_components)
        components["hazard_memory_state"] = post
        direct = inputs.hazard_context.query if inputs.hazard_context is not None else None
        generic_obj = inputs.memory_state
        if generic_obj is None:
            generic = None
        elif hasattr(generic_obj, "values"):
            generic = generic_obj.values
        else:
            generic = generic_obj.memory_state
        audit.update(
            boundary="node_state_fusion.extracted_components.hazard_memory_state",
            call_count=int(audit.get("call_count", 0)) + 1,
            pre_shape=list(pre.shape),
            pre_l2=l2(pre),
            pre_sha256=tensor_sha256(pre),
            post_sha256=tensor_sha256(post),
            post_exact_zero=bool(torch.equal(post, torch.zeros_like(pre))),
            fusion_input_preserved_exact=bool(
                inputs.hazard_memory_state is not None
                and inputs.hazard_memory_state.values is pre
            ),
            direct_hazard_query_sha256=None if direct is None else tensor_sha256(direct),
            direct_hazard_query_l2=l2(direct),
            generic_memory_sha256=None if generic is None else tensor_sha256(generic),
            generic_memory_l2=l2(generic),
        )
        return types.MappingProxyType(components)

    fusion.extract_component_tensors = types.MethodType(wrapped_extract, fusion)
    return audit


def build_runtime(
    *, repo: Path, mods: Mapping[str, Any], adapter: Any, rel: Mapping[str, Any],
    arch: Any, arm_id: str, seed: int, first_batch: tuple[int, ...],
    device: torch.device, dtype: torch.dtype,
) -> dict[str, Any]:
    seed_all(seed)
    default_embedding, query_encoder, bridge, stable = create_bridge_and_query(
        mods=mods, arch=arch, seed=seed, device=device, dtype=dtype
    )
    template_arm = "A_SHARED_CORRECT" if arm_id == "D_SHARED_HAZARD_MEMORY_OFF" else arm_id
    template_sources, _ = build_task_sources(
        repo=repo,
        mods=mods,
        adapter=adapter,
        default_embedding=default_embedding,
        bridge=bridge,
        query_encoder=query_encoder,
        stable_by_task=stable,
        rel=rel,
        graph_indices=first_batch,
        arm_id=template_arm,
        device=device,
        dtype=dtype,
    )
    template_task = ARM_TASKS[template_arm][0]
    p = runtime_paths(repo)
    history_mean, history_std = mods["stage05a"].load_history_stats(
        p["stage04"], adapter.history_feature_names, device, dtype
    )
    bundle = mods["g22"].build_g22_first_experiment_runtime(
        config=arch,
        source_inputs=template_sources[template_task],
        history_feature_names=adapter.history_feature_names,
        history_mean=history_mean,
        history_std=history_std,
        random_seed=seed,
        device=device,
        dtype=dtype,
        hazard_embedding=bridge,
        hazard_query_encoder=query_encoder,
    )
    if bundle.hazard_embedding is not bridge or bundle.hazard_query_encoder is not query_encoder:
        raise RuntimeError("G2.2 runtime did not preserve exact bridge/query module objects.")
    if bridge.table.weight.requires_grad:
        raise RuntimeError("Current G2.2 no longer freezes the experiment-local bridge.")
    if not any(p.requires_grad for p in query_encoder.parameters()):
        raise RuntimeError("Existing hazard-query encoder unexpectedly has no trainable parameters.")
    intervention_audit = None
    if arm_id == "D_SHARED_HAZARD_MEMORY_OFF":
        intervention_audit = apply_hazard_memory_off(bundle)
    return {
        "bundle": bundle,
        "default_embedding": default_embedding,
        "query_encoder": query_encoder,
        "bridge": bridge,
        "stable_by_task": stable,
        "intervention_audit": intervention_audit,
    }


def build_optimizer(bundle: Any) -> torch.optim.AdamW:
    params = [p for p in bundle.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("Runtime exposes no trainable parameters.")
    if len({id(p) for p in params}) != len(params):
        raise RuntimeError("Runtime trainable parameter list contains duplicates.")
    return torch.optim.AdamW(
        params,
        lr=float(OPTIMIZER["lr"]),
        weight_decay=float(OPTIMIZER["weight_decay"]),
        betas=tuple(float(x) for x in OPTIMIZER["betas"]),
        eps=float(OPTIMIZER["eps"]),
    )


def task_loss(
    *, mods: Mapping[str, Any], run: Any, source: Any, loss_config: Any, sampling_step: int
):
    ranking_score = getattr(run.public_output, "ranking_score", None)
    if ranking_score is None:
        raise RuntimeError("Current G2.2 public output no longer exposes ranking_score.")
    return mods["losses"].composite_temporal_ranking_loss(
        run.public_output.prediction_mean,
        ranking_score,
        source.source_graph.targets,
        source.source_graph.target_mask,
        source.source_graph.node_batch_index,
        config=loss_config,
        sampling_step=int(sampling_step),
    )


def training_step(
    *, repo: Path, mods: Mapping[str, Any], adapter: Any, rel: Mapping[str, Any],
    runtime: Mapping[str, Any], optimizer: torch.optim.Optimizer, arm_id: str,
    seed: int, graph_indices: tuple[int, ...], epoch: int, batch_index: int,
    global_optimizer_step: int, architecture_sha256: str, device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    bundle = runtime["bundle"]
    bundle.train(True)
    sources, source_audit = build_task_sources(
        repo=repo,
        mods=mods,
        adapter=adapter,
        default_embedding=runtime["default_embedding"],
        bridge=runtime["bridge"],
        query_encoder=runtime["query_encoder"],
        stable_by_task=runtime["stable_by_task"],
        rel=rel,
        graph_indices=graph_indices,
        arm_id=arm_id,
        device=device,
        dtype=dtype,
    )
    loss_config = mods["losses"].CompositeRankingLossConfig(random_seed=seed)
    optimizer.zero_grad(set_to_none=True)
    tasks = ARM_TASKS[arm_id]
    components = []
    started = time.perf_counter()
    for ti, task in enumerate(tasks):
        source = sources[task]
        metadata = mods["stage05a"].run_metadata_for_inputs(
            mods["schemas"],
            source,
            seed=seed,
            config_hash=architecture_sha256,
            checkpoint_id=f"{arm_id}_e{epoch:02d}_b{batch_index:03d}_{task}",
        )
        run = bundle.complete_model.forward_with_run(source, run_metadata=metadata)
        sampling_step = (
            global_optimizer_step * 3 + ti
            if len(tasks) == 3
            else global_optimizer_step
        )
        losses = task_loss(
            mods=mods,
            run=run,
            source=source,
            loss_config=loss_config,
            sampling_step=sampling_step,
        )
        if not bool(torch.isfinite(losses.total).item()):
            raise RuntimeError(f"{arm_id}/{task}: composite total loss is nonfinite.")
        (losses.total / float(len(tasks))).backward()
        components.append(
            {
                "task": task,
                "valid_labels": int(source.source_graph.target_mask.sum().item()),
                "total": float(losses.total.detach().cpu().item()),
                "calibration": float(losses.log_count_calibration.detach().cpu().item()),
                "within_month_ranking": float(losses.within_month_ranking.detach().cpu().item()),
                "month_level": float(losses.month_level.detach().cpu().item()),
                "sampled_pair_count": int(losses.sampled_pair_count),
                "sampling_step": sampling_step,
            }
        )
    trainable = [p for p in bundle.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(
        trainable, max_norm=float(OPTIMIZER["gradient_clip_norm"])
    )
    if not bool(torch.isfinite(grad_norm).item()):
        raise RuntimeError("Nonfinite global gradient norm.")
    query_grad_sq = 0.0
    query_grad_tensors = 0
    for p in runtime["query_encoder"].parameters():
        if p.grad is not None:
            if not bool(torch.isfinite(p.grad).all().item()):
                raise RuntimeError("Nonfinite query-encoder gradient.")
            query_grad_sq += float(torch.sum(p.grad.detach().float().square()).cpu().item())
            query_grad_tensors += 1

    # A zero query gradient is normally a fail-closed mechanistic error.
    # There is exactly one legitimate exception: the complete frozen training
    # objective for the scheduled batch is mathematically zero and the complete
    # model gradient is also exactly zero. H3 all-calendar training can produce
    # such batches when both target and prediction are exactly zero. In that
    # case there is no information-bearing gradient for any pathway to carry.
    #
    # We still execute the frozen AdamW optimizer step. This preserves the
    # prospectively frozen "one backward + one AdamW step per scheduled batch"
    # protocol, including AdamW state/weight-decay semantics. Skipping the step
    # would change optimizer exposure and is therefore not allowed.
    zero_query_gradient = query_grad_tensors <= 0 or query_grad_sq <= 0.0
    component_fields = ("total", "calibration", "within_month_ranking", "month_level")
    exact_zero_objective = all(
        float(component[field]) == 0.0
        for component in components
        for field in component_fields
    )
    exact_zero_global_gradient = float(grad_norm.detach().cpu().item()) == 0.0
    legitimate_zero_objective_step = (
        zero_query_gradient
        and exact_zero_objective
        and exact_zero_global_gradient
    )

    if zero_query_gradient and not legitimate_zero_objective_step:
        raise RuntimeError(
            "Existing query encoder received no nonzero gradient on a "
            "nonzero-objective or nonzero-global-gradient batch."
        )
    if runtime["bridge"].table.weight.grad is not None:
        raise RuntimeError("Frozen bridge unexpectedly accumulated gradient.")
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    ia = runtime.get("intervention_audit")
    if arm_id == "D_SHARED_HAZARD_MEMORY_OFF":
        if not ia or int(ia.get("call_count", 0)) <= 0:
            raise RuntimeError("Hazard-memory-off hook was not consumed.")
        if ia.get("post_exact_zero") is not True or ia.get("fusion_input_preserved_exact") is not True:
            raise RuntimeError(f"Hazard-memory-off boundary audit failed: {ia}")
    return {
        "epoch": int(epoch),
        "batch_index": int(batch_index),
        "global_optimizer_step": int(global_optimizer_step),
        "graph_indices": list(map(int, graph_indices)),
        "arm_id": arm_id,
        "tasks": list(tasks),
        "task_losses": components,
        "global_gradient_norm_before_clip": float(grad_norm.detach().cpu().item()),
        "query_encoder_gradient_l2": math.sqrt(query_grad_sq),
        "zero_query_gradient": bool(zero_query_gradient),
        "exact_zero_objective": bool(exact_zero_objective),
        "exact_zero_global_gradient": bool(exact_zero_global_gradient),
        "legitimate_zero_objective_step": bool(legitimate_zero_objective_step),
        "query_gradient_gate": (
            "PASS_NONZERO"
            if not zero_query_gradient
            else "PASS_NOT_APPLICABLE_EXACT_ZERO_OBJECTIVE"
        ),
        "optimizer_step_executed": True,
        "bridge_frozen": True,
        "runtime_seconds": float(elapsed),
        "source_audit": source_audit,
        "hazard_memory_off_audit": dict(ia) if ia is not None else None,
    }


def validation_batches(indices: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(indices[i : i + GRAPH_BATCH_SIZE]) for i in range(0, len(indices), GRAPH_BATCH_SIZE))


def monthly_metrics_for_task(
    *, mods: Mapping[str, Any], prediction: torch.Tensor, target: torch.Tensor,
    mask: torch.Tensor, graph_membership: torch.Tensor, graph_indices: tuple[int, ...],
    periods: tuple[str, ...], task: str,
) -> list[dict[str, Any]]:
    pred = prediction.reshape(-1)
    truth = target.reshape(-1)
    valid_mask = mask.reshape(-1).to(torch.bool)
    membership = graph_membership.reshape(-1)
    rows: list[dict[str, Any]] = []
    for local_g, graph_index in enumerate(graph_indices):
        select = membership.eq(local_g)
        local_pred = pred[select]
        local_target = truth[select]
        local_mask = valid_mask[select]
        count = int(local_mask.sum().item())
        if count <= 0:
            raise RuntimeError(f"Validation {task} graph {graph_index} has no valid targets.")
        selected_pred = local_pred[local_mask]
        selected_target = local_target[local_mask]
        target_unique_count = int(torch.unique(selected_target).numel())
        prediction_unique_count = int(torch.unique(selected_pred).numel())
        spearman_defined = bool(
            count >= 2 and target_unique_count >= 2 and prediction_unique_count >= 2
        )
        ndcg_informative = bool(torch.any(selected_target > 0).item())
        reg = mods["metrics"].regression_metrics(local_pred, local_target, local_mask)
        spearman_raw = float(mods["metrics"].spearman_correlation(local_pred, local_target, local_mask))
        if not math.isfinite(spearman_raw):
            raise FloatingPointError("Repository Spearman metric returned nonfinite output.")
        k = min(100, count)
        ndcg_raw = float(mods["metrics"].ndcg_at_k(local_pred, local_target, local_mask, k=k))
        if not math.isfinite(ndcg_raw):
            raise FloatingPointError("Repository NDCG metric returned nonfinite output.")
        period = periods[local_g]
        month = int(pd.Period(period, freq="M").month)
        rows.append(
            {
                "task": task,
                "graph_index": int(graph_index),
                "period_month": period,
                "valid_count": count,
                "target_unique_count": target_unique_count,
                "prediction_unique_count": prediction_unique_count,
                "spearman": spearman_raw,
                "spearman_defined": spearman_defined,
                "ndcg_at_k": ndcg_raw,
                "ndcg_informative": ndcg_informative,
                "ndcg_k": k,
                "mae": float(reg["mae"]),
                "rmse": float(reg["rmse"]),
                "h3_winter_active_secondary": bool(task == "H3" and month in {11, 12, 1, 2, 3}),
            }
        )
    return rows


def evaluate_validation(
    *, repo: Path, mods: Mapping[str, Any], adapter: Any, rel: Mapping[str, Any],
    runtime: Mapping[str, Any], arm_id: str, seed: int, validation_indices: tuple[int, ...],
    epoch: int, architecture_sha256: str, output_prediction_path: Path,
    device: torch.device, dtype: torch.dtype,
) -> dict[str, Any]:
    bundle = runtime["bundle"]
    bundle.train(False)
    monthly_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_no, graph_indices in enumerate(validation_batches(validation_indices)):
            sources, _ = build_task_sources(
                repo=repo,
                mods=mods,
                adapter=adapter,
                default_embedding=runtime["default_embedding"],
                bridge=runtime["bridge"],
                query_encoder=runtime["query_encoder"],
                stable_by_task=runtime["stable_by_task"],
                rel=rel,
                graph_indices=graph_indices,
                arm_id=arm_id,
                device=device,
                dtype=dtype,
            )
            _, _, periods = batch_context(adapter, graph_indices)
            for task in ARM_TASKS[arm_id]:
                source = sources[task]
                metadata = mods["stage05a"].run_metadata_for_inputs(
                    mods["schemas"],
                    source,
                    seed=seed,
                    config_hash=architecture_sha256,
                    checkpoint_id=f"validation_{arm_id}_e{epoch:02d}_b{batch_no:02d}_{task}",
                )
                run = bundle.complete_model.forward_with_run(source, run_metadata=metadata)
                prediction = run.public_output.prediction_mean
                if not bool(torch.isfinite(prediction).all().item()):
                    raise RuntimeError(f"Nonfinite validation prediction: {arm_id}/{task}")
                monthly_rows.extend(
                    monthly_metrics_for_task(
                        mods=mods,
                        prediction=prediction,
                        target=source.source_graph.targets,
                        mask=source.source_graph.target_mask,
                        graph_membership=source.source_graph.node_batch_index,
                        graph_indices=graph_indices,
                        periods=periods,
                        task=task,
                    )
                )
                pred_cpu = prediction.detach().cpu().reshape(-1).numpy()
                target_cpu = source.source_graph.targets.detach().cpu().reshape(-1).numpy()
                mask_cpu = source.source_graph.target_mask.detach().cpu().reshape(-1).numpy().astype(bool)
                membership = source.source_graph.node_batch_index.detach().cpu().numpy().astype(int)
                ext_ids = tuple(str(x) for x in source.source_graph.external_node_ids)
                if len(ext_ids) != len(pred_cpu):
                    ext_ids = tuple(str(i) for i in range(len(pred_cpu)))
                for i in range(len(pred_cpu)):
                    local_g = int(membership[i])
                    prediction_rows.append(
                        {
                            "arm_id": arm_id,
                            "task": task,
                            "seed": seed,
                            "epoch": epoch,
                            "graph_index": int(graph_indices[local_g]),
                            "period_month": periods[local_g],
                            "node_id": ext_ids[i],
                            "prediction": float(pred_cpu[i]),
                            "target": float(target_cpu[i]),
                            "target_valid": bool(mask_cpu[i]),
                        }
                    )
    write_csv(output_prediction_path, prediction_rows)
    if len(monthly_rows) != len(validation_indices) * len(ARM_TASKS[arm_id]):
        raise RuntimeError("Validation monthly metric coverage mismatch.")
    per_hazard = monthly_rows
    macro_rows: list[dict[str, Any]] = []
    by_period: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in per_hazard:
        by_period.setdefault((int(row["graph_index"]), str(row["period_month"])), []).append(row)
    for (graph_index, period), rows in sorted(by_period.items()):
        expected_tasks = set(ARM_TASKS[arm_id])
        if set(r["task"] for r in rows) != expected_tasks:
            raise RuntimeError("Macro validation task coverage mismatch.")
        macro_spearman = float(np.mean([float(r["spearman"]) for r in rows]))
        macro_ndcg = float(np.mean([float(r["ndcg_at_k"]) for r in rows]))
        defined_spearman_count = sum(bool(r["spearman_defined"]) for r in rows)
        informative_ndcg_count = sum(bool(r["ndcg_informative"]) for r in rows)
        macro_rows.append(
            {
                "graph_index": graph_index,
                "period_month": period,
                "hazard_count": len(rows),
                "macro_spearman": macro_spearman,
                "all_hazard_spearman_defined": defined_spearman_count == len(rows),
                "defined_spearman_hazard_count": defined_spearman_count,
                "macro_ndcg": macro_ndcg,
                "all_hazard_ndcg_informative": informative_ndcg_count == len(rows),
                "informative_ndcg_hazard_count": informative_ndcg_count,
                "macro_mae_descriptive": float(np.mean([float(r["mae"]) for r in rows])),
                "macro_rmse_descriptive": float(np.mean([float(r["rmse"]) for r in rows])),
            }
        )
    mean_macro_spearman = (
        float(np.mean([float(r["macro_spearman"]) for r in macro_rows]))
        if macro_rows
        else None
    )
    summary = {
        "arm_id": arm_id,
        "seed": seed,
        "epoch": epoch,
        "validation_graph_indices": list(validation_indices),
        "per_hazard_monthly": per_hazard,
        "macro_monthly": macro_rows,
        "mean_macro_spearman": mean_macro_spearman,
        "all_macro_months_spearman_defined": bool(
            macro_rows and all(r["all_hazard_spearman_defined"] for r in macro_rows)
        ),
        "macro_month_count": len(macro_rows),
        "test_loader_constructed": False,
        "test_targets_accessed": False,
        "test_predictions_generated": False,
        "test_evaluation_performed": False,
    }
    return summary


def _full_coverage_epoch_order(
    train_indices: tuple[int, ...],
    *,
    seed: int,
    epoch: int,
) -> tuple[int, ...]:
    """
    Deterministically permute a frozen rolling-origin training cohort.

    The historical v22 smoke scheduler was designed for the fixed 36-graph
    schedule and requires every batch to have exactly GRAPH_BATCH_SIZE graphs.
    The frozen rolling origins in this campaign contain 23 and 27 graphs, so
    forcing that helper with ceil(n/2) would require 24 or 28 graph slots.

    We must neither drop a frozen training graph nor duplicate/overweight one.
    Therefore the campaign uses a full-coverage deterministic permutation with
    one final singleton batch for odd-sized origins.

    SHA-256 ordering avoids dependence on Python/NumPy/PyTorch RNG algorithms.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer.")
    indices = tuple(int(x) for x in train_indices)
    if not indices:
        raise RuntimeError("Frozen training cohort is empty.")
    if len(set(indices)) != len(indices):
        raise RuntimeError("Frozen training cohort contains duplicate graph indices.")

    def key(graph_index: int) -> bytes:
        payload = (
            f"p1mh-full-coverage-hash-shuffle-v1|"
            f"seed={seed}|epoch={epoch}|graph={graph_index}"
        )
        return hashlib.sha256(payload.encode("utf-8")).digest()

    return tuple(sorted(indices, key=key))


def schedule_for(
    *, mods: Mapping[str, Any], train_indices: tuple[int, ...], seed: int
) -> dict[str, Any]:
    # ``mods`` remains in the signature so the runner/preflight API stays
    # unchanged. The canonical smoke scheduler is intentionally not called:
    # it rejects odd full-coverage rolling-origin cohorts.
    _ = mods

    indices = tuple(int(x) for x in train_indices)
    batches_per_epoch = math.ceil(len(indices) / GRAPH_BATCH_SIZE)
    expected_singletons = len(indices) % GRAPH_BATCH_SIZE

    epochs = []
    for epoch in EPOCHS:
        order = _full_coverage_epoch_order(
            indices,
            seed=int(seed),
            epoch=int(epoch),
        )
        batches = [
            list(order[i : i + GRAPH_BATCH_SIZE])
            for i in range(0, len(order), GRAPH_BATCH_SIZE)
        ]

        if len(batches) != batches_per_epoch:
            raise RuntimeError(
                f"Full-coverage schedule batch count changed at epoch {epoch}."
            )
        flat = tuple(int(g) for batch in batches for g in batch)
        if len(flat) != len(indices):
            raise RuntimeError(
                f"Full-coverage schedule size changed at epoch {epoch}."
            )
        if set(flat) != set(indices) or len(set(flat)) != len(indices):
            raise RuntimeError(
                f"Full-coverage schedule does not use each frozen train graph "
                f"exactly once at epoch {epoch}."
            )

        singleton_count = 0
        for batch in batches:
            if not batch or len(batch) > GRAPH_BATCH_SIZE:
                raise RuntimeError(f"Invalid scheduled batch: {batch}")
            if len(batch) == 1:
                singleton_count += 1
            if not set(map(int, batch)).issubset(set(indices)):
                raise RuntimeError(
                    f"Schedule escaped frozen train indices: {batch}"
                )
        if singleton_count != expected_singletons:
            raise RuntimeError(
                f"Singleton-batch count changed at epoch {epoch}: "
                f"{singleton_count} != {expected_singletons}."
            )

        epochs.append(
            {
                "epoch": int(epoch),
                "observed_batches": batches,
                "full_coverage": True,
                "graph_count": len(indices),
                "singleton_batch_count": singleton_count,
            }
        )

    body = {
        "schema_version": "p1mh-full-coverage-hash-shuffle-v1",
        "builder": "p1mh_common.full_coverage_hash_shuffle_v1",
        "seed": int(seed),
        "epoch_count": len(EPOCHS),
        "graph_batch_size": GRAPH_BATCH_SIZE,
        "batches_per_epoch": batches_per_epoch,
        "train_graph_indices": list(indices),
        "coverage_policy": "each_frozen_train_graph_exactly_once_per_epoch",
        "odd_cohort_policy": "one_final_singleton_batch_after_deterministic_permutation",
        "epochs": epochs,
    }
    body["schedule_sha256"] = canonical_hash(body)
    return body


def schedule_sha(schedule: Mapping[str, Any]) -> str:
    body = dict(schedule)
    stored = body.pop("schedule_sha256", None)
    observed = canonical_hash(body)
    if stored is not None and str(stored) != observed:
        raise RuntimeError(
            "Frozen schedule semantic SHA does not match its contents."
        )
    return observed


def execution_freeze_paths(campaign_root: Path) -> dict[str, Path]:
    root = campaign_root / "execution_frozen_v1"
    return {
        "root": root,
        "protocol": root / "EXECUTION_PROTOCOL_FROZEN.json",
        "schedules": root / "schedules",
        "manifest": root / "SHA256SUMS",
        "marker": root / "FROZEN",
    }


def verify_execution_freeze(campaign_root: Path) -> dict[str, Any]:
    p = execution_freeze_paths(campaign_root)
    if not p["marker"].is_file() or not p["protocol"].is_file() or not p["manifest"].is_file():
        raise RuntimeError("Execution preflight/freeze is missing. Run p1mh_preflight.py first.")
    verify_manifest(p["root"])
    marker = load_json(p["marker"])
    protocol = load_json(p["protocol"])
    if marker.get("status") != "FROZEN_EXECUTION_READY":
        raise RuntimeError("Execution freeze marker is not ready.")
    if protocol.get("scientific_matrix_freeze_fingerprint") != EXPECTED_FREEZE_FINGERPRINT:
        raise RuntimeError("Execution protocol references wrong scientific freeze.")
    if marker.get("execution_protocol_sha256") != sha256_file(p["protocol"]):
        raise RuntimeError("Execution protocol SHA mismatch.")
    return {"marker": marker, "protocol": protocol, "paths": p}


def run_identity(
    *, row: Mapping[str, str], protocol_hash: str, schedule_hash: str,
    architecture_sha256: str, repo: Path, rel: Mapping[str, Any], freeze_dir: Path,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "scientific_freeze_fingerprint": EXPECTED_FREEZE_FINGERPRINT,
        "frozen_row_sha256": row["row_sha256"],
        "row_run_id": row["run_id"],
        "origin_id": row["origin_id"],
        "arm_id": row["arm_id"],
        "seed": int(row["seed"]),
        "execution_protocol_sha256": protocol_hash,
        "schedule_sha256": schedule_hash,
        "architecture_sha256": architecture_sha256,
        "freeze_matrix_sha256": sha256_file(freeze_dir / "RUN_MATRIX_FROZEN_24.csv"),
        "h2_target_sha256": sha256_file(rel["h2_target_path"]),
        "h2_mask_sha256": sha256_file(rel["h2_mask_path"]),
        "h3_target_sha256": sha256_file(rel["h3_target_path"]),
        "h3_mask_sha256": sha256_file(rel["h3_mask_path"]),
        "preserved_adapter_sha256": sha256_file(runtime_paths(repo)["preserved_adapter"]),
        "test_access": False,
    }


def run_directories(campaign_root: Path, run_id: str) -> dict[str, Path]:
    return {
        "run": campaign_root / "runs" / run_id,
        "checkpoints": campaign_root / "checkpoints" / run_id,
        "predictions": campaign_root / "predictions" / run_id,
        "metrics": campaign_root / "metrics" / run_id,
        "training": campaign_root / "training" / run_id,
        "gradients": campaign_root / "gradient_diagnostics" / run_id,
        "intervention": campaign_root / "intervention_audits" / run_id,
        "optimizer": campaign_root / "optimizer_states" / run_id,
    }


def ensure_run_dirs(paths: Mapping[str, Path]) -> None:
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)


def task_query_separation(sources: Mapping[str, Any]) -> dict[str, float]:
    keys = [t for t in TASKS if t in sources]
    out: dict[str, float] = {}
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            ql = sources[left].source_hazard_query.query.detach()
            qr = sources[right].source_hazard_query.query.detach()
            out[f"{left}_{right}"] = float(torch.linalg.vector_norm(ql - qr).cpu().item())
    return out
