#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch

SCRIPT_VERSION = "1.0.0"
TASKS = ("H1", "H2", "H3")
SEEDS = (101, 211)
SOURCE_ORIGIN = "RO2_2024_MAY_AUG"
ORIGINS = {
    "O1": {"validation": (32, 33, 34, 35)},
    "O2": {"validation": (36, 37, 38, 39)},
    "O3": {"validation": (40, 41, 42, 43)},
}
ARMS = ("G", "R_STATIC", "R_ATTN")
MAX_GRAPH = 43
P1_TEST_START = 44
EXPECTED_ORDERED_SOURCE_SHA256 = "41b4ffef2bc1d7dd41a63afd4ccccd53232609b9d90f3605818f3e07c8f1d695"
EXPECTED_FACTORIZED_SOURCE_SHA256 = "b2cc8281b4308c18f3a9239ad57c7e3735381c6f067ee11d7a1ce26c457a46e1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical_json(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def canonical_hash(v: Any) -> str:
    return hashlib.sha256(canonical_json(v).encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def require_graphs(graphs: Sequence[int], operation: str) -> tuple[int, ...]:
    gs = tuple(int(g) for g in graphs)
    if not gs or min(gs) < 32:
        raise RuntimeError(f"{operation}: replay is restricted to held-forward graphs 32..43")
    if any(g >= P1_TEST_START for g in gs):
        raise RuntimeError(f"{operation}: historical Paper-1 graph seal rejects graph >=44")
    if max(gs) > MAX_GRAPH:
        raise RuntimeError(f"{operation}: maximum permitted graph is {MAX_GRAPH}")
    return gs


def derived_seed(*parts: Any) -> int:
    d = hashlib.sha256("|".join(str(x) for x in parts).encode()).digest()
    return int.from_bytes(d[:8], "big") % (2**31 - 1)


def configure_determinism(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("exact prediction-fingerprint replay requires the CUDA workstation used by Phase 2D")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def load_samples(p2b: Any, cache_root: Path, seed: int, graphs: Sequence[int], device: torch.device) -> dict[str, dict[str, Any]]:
    gs = require_graphs(graphs, "cache_load")
    out = {t: p2b.combine_cached_graphs(cache_root, SOURCE_ORIGIN, seed, gs, t, device) for t in TASKS}
    for sample in out.values():
        for name, value in sample.items():
            if torch.is_tensor(value) and (value.requires_grad or value.grad_fn is not None):
                raise RuntimeError(f"cache tensor unexpectedly attached to autograd graph: {name}")
    return out


def graph_periods(p2b: Any, cache_root: Path, seed: int, graphs: Sequence[int]) -> tuple[str, ...]:
    gs = require_graphs(graphs, "period_lookup")
    periods = []
    for g in gs:
        x = torch.load(p2b.cache_common_path(cache_root, SOURCE_ORIGIN, seed, g), map_location="cpu", weights_only=False)
        if int(x["graph_index"]) != g:
            raise RuntimeError("cache graph identity mismatch")
        periods.append(str(x["period"]))
    return tuple(periods)


def state_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode())
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def build_g(arch: Any, ordered_module: Any, factorized_module: Any, dims: Mapping[str, int], device: torch.device, dtype: torch.dtype, origin: str, seed: int):
    return arch.build_pure_suffix(
        "G",
        ordered_cls=ordered_module.OrderedTemporalEncoder,
        ordered_config_cls=ordered_module.OrderedTemporalEncoderConfig,
        factorized_cls=factorized_module.FactorizedTemporalSpatialReadout,
        dims=dict(dims),
        device=device,
        dtype=dtype,
        encoder_seed=derived_seed("P1_PHASE2C_ENCODER", origin, seed),
        readout_seed=derived_seed("P1_PHASE2C_COMMON_READOUT", origin, seed),
    )


def load_g_checkpoint(arch: Any, ordered_module: Any, factorized_module: Any, dims: Mapping[str, int], device: torch.device, dtype: torch.dtype, origin: str, seed: int, checkpoint: Path):
    model = build_g(arch, ordered_module, factorized_module, dims, device, dtype, origin, seed)
    x = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if x.get("schema_version") != "p1-phase2d-checkpoint-v1" or x["arm"] != "G" or x["origin"] != origin or int(x["seed"]) != seed or int(x["epoch"]) != 9:
        raise RuntimeError("mature G checkpoint identity mismatch")
    if bool(x.get("graph_44_plus_access")) or bool(x.get("deepsets_used")):
        raise RuntimeError("checkpoint safety metadata invalid")
    model.load_state_dict(x["state_dict"], strict=True)
    model.eval()
    return model


def load_residual_checkpoint(arch: Any, arm: str, ordered_module: Any, factorized_module: Any, dims: Mapping[str, int], device: torch.device, dtype: torch.dtype, origin: str, seed: int, gcp: Path, rcp: Path):
    mature = load_g_checkpoint(arch, ordered_module, factorized_module, dims, device, dtype, origin, seed, gcp)
    model = arch.build_residual_suffix_from_mature_g(
        arm,
        mature_g_suffix=mature,
        branch_seed=derived_seed("P1_PHASE2R_RESIDUAL_BRANCH", origin, seed),
        device=device,
        dtype=dtype,
    )
    x = torch.load(rcp, map_location="cpu", weights_only=False)
    if x.get("schema_version") != "p1-phase2d-checkpoint-v1" or x["arm"] != arm or x["origin"] != origin or int(x["seed"]) != seed or int(x["epoch"]) != 4:
        raise RuntimeError(f"{arm} checkpoint identity mismatch")
    if bool(x.get("graph_44_plus_access")) or bool(x.get("deepsets_used")):
        raise RuntimeError("checkpoint safety metadata invalid")
    model.load_state_dict(x["state_dict"], strict=True)
    model.eval()
    return model


def prediction_result(suffix: torch.nn.Module, sample: Mapping[str, Any]):
    return suffix(sample)


def tie_aware_dcg_at_k(relevance: np.ndarray, scores: np.ndarray, k: int) -> float:
    relevance = np.asarray(relevance, dtype=np.float64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if relevance.shape != scores.shape or relevance.size == 0:
        raise RuntimeError("NDCG inputs have invalid shapes")
    if not np.isfinite(relevance).all() or not np.isfinite(scores).all():
        raise RuntimeError("NDCG inputs contain nonfinite values")
    if np.any(relevance < 0):
        raise RuntimeError("NDCG relevance must be nonnegative")
    K = min(int(k), int(relevance.size))
    if K <= 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_rel = relevance[order]
    discounts = 1.0 / np.log2(np.arange(2, K + 2, dtype=np.float64))
    dcg = 0.0
    start = 0
    n = len(sorted_scores)
    while start < n and start < K:
        end = start + 1
        while end < n and sorted_scores[end] == sorted_scores[start]:
            end += 1
        use_end = min(end, K)
        mean_rel = float(sorted_rel[start:end].mean())
        dcg += mean_rel * float(discounts[start:use_end].sum())
        start = end
    return float(dcg)


def idcg_at_k(relevance: np.ndarray, k: int) -> float:
    relevance = np.asarray(relevance, dtype=np.float64).reshape(-1)
    if relevance.size == 0:
        return 0.0
    if not np.isfinite(relevance).all() or np.any(relevance < 0):
        raise RuntimeError("IDCG relevance invalid")
    K = min(int(k), int(relevance.size))
    ideal = np.sort(relevance)[::-1][:K]
    discounts = 1.0 / np.log2(np.arange(2, K + 2, dtype=np.float64))
    return float(np.dot(ideal, discounts))


def ndcg_at_100(relevance: np.ndarray, scores: np.ndarray) -> tuple[float | None, float, bool]:
    idcg = idcg_at_k(relevance, 100)
    if idcg == 0.0:
        return None, 0.0, False
    dcg = tie_aware_dcg_at_k(relevance, scores, 100)
    value = dcg / idcg
    if value < -1e-12 or value > 1.0 + 1e-12:
        raise RuntimeError(f"NDCG outside expected range: {value}")
    value = min(1.0, max(0.0, float(value)))
    return value, idcg, True


def selected_arrays(mods: Mapping[str, Any], prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    metrics_mod = mods["metrics"]
    if not hasattr(metrics_mod, "_selected"):
        raise RuntimeError("authoritative metrics module no longer exposes _selected; refusing to guess mask semantics")
    values, truth = metrics_mod._selected(prediction, target, mask)
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    if torch.is_tensor(truth):
        truth = truth.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64).reshape(-1), np.asarray(truth, dtype=np.float64).reshape(-1)


def checkpoint_map_from_preflight(preflight: Mapping[str, Any]) -> dict[tuple[str, int, str], Path]:
    out: dict[tuple[str, int, str], Path] = {}
    for rec in preflight["checkpoints"]:
        out[(str(rec["origin"]), int(rec["seed"]), str(rec["arm"]))] = Path(rec["path"]).expanduser().resolve()
    if len(out) != 18:
        raise RuntimeError("preflight checkpoint map must contain 18 entries")
    return out


def original_metric_entry(metrics: Mapping[str, Any], arm: str, origin: str, seed: int) -> Mapping[str, Any]:
    return metrics[arm][origin][str(seed)]


def original_row_map(entry: Mapping[str, Any]) -> dict[tuple[int, str], Mapping[str, Any]]:
    out = {}
    for row in entry["per_hazard_monthly"]:
        key = (int(row["graph_index"]), str(row["task"]))
        if key in out:
            raise RuntimeError(f"duplicate original metric row {key}")
        out[key] = row
    return out


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in ARMS}

    def traj_metric(arm: str, origin: str, seed: int, metric: str) -> float | None:
        rr = [r for r in by_arm[arm] if r["origin"] == origin and r["seed"] == seed]
        month_vals = []
        for g in ORIGINS[origin]["validation"]:
            gr = [r for r in rr if r["graph_index"] == g]
            if metric == "ndcg100":
                vals = [float(r["ndcg100"]) for r in gr if r["rank_applicable"]]
            else:
                vals = [float(r["spearman"]) for r in gr if r["spearman_defined"]]
            if vals:
                month_vals.append(sum(vals) / len(vals))
        return None if not month_vals else sum(month_vals) / len(month_vals)

    trajectories = []
    for origin in ORIGINS:
        for seed in SEEDS:
            item = {"origin": origin, "seed": seed, "arms": {}}
            for arm in ARMS:
                item["arms"][arm] = {
                    "mean_macro_ndcg100": traj_metric(arm, origin, seed, "ndcg100"),
                    "mean_macro_spearman": traj_metric(arm, origin, seed, "spearman"),
                }
            for arm in ("R_STATIC", "R_ATTN"):
                item.setdefault("paired_gru_relative", {})[arm] = {
                    "ndcg100": item["arms"][arm]["mean_macro_ndcg100"] - item["arms"]["G"]["mean_macro_ndcg100"],
                    "spearman": item["arms"][arm]["mean_macro_spearman"] - item["arms"]["G"]["mean_macro_spearman"],
                }
            trajectories.append(item)

    overall = {"arms": {}, "paired_gru_relative": {}}
    for arm in ARMS:
        nd = [t["arms"][arm]["mean_macro_ndcg100"] for t in trajectories]
        sp = [t["arms"][arm]["mean_macro_spearman"] for t in trajectories]
        overall["arms"][arm] = {"mean_macro_ndcg100": sum(nd) / len(nd), "mean_macro_spearman": sum(sp) / len(sp)}
    for arm in ("R_STATIC", "R_ATTN"):
        overall["paired_gru_relative"][arm] = {
            "ndcg100": sum(t["paired_gru_relative"][arm]["ndcg100"] for t in trajectories) / len(trajectories),
            "spearman": sum(t["paired_gru_relative"][arm]["spearman"] for t in trajectories) / len(trajectories),
        }

    per_origin = {}
    for origin in ORIGINS:
        ts = [t for t in trajectories if t["origin"] == origin]
        per_origin[origin] = {"arms": {}, "paired_gru_relative": {}}
        for arm in ARMS:
            per_origin[origin]["arms"][arm] = {
                "mean_macro_ndcg100": sum(t["arms"][arm]["mean_macro_ndcg100"] for t in ts) / len(ts),
                "mean_macro_spearman": sum(t["arms"][arm]["mean_macro_spearman"] for t in ts) / len(ts),
            }
        for arm in ("R_STATIC", "R_ATTN"):
            per_origin[origin]["paired_gru_relative"][arm] = {
                "ndcg100": sum(t["paired_gru_relative"][arm]["ndcg100"] for t in ts) / len(ts),
                "spearman": sum(t["paired_gru_relative"][arm]["spearman"] for t in ts) / len(ts),
            }

    per_hazard = {}
    for hazard in TASKS:
        per_hazard[hazard] = {"arms": {}, "paired_gru_relative": {}}
        traj_h: dict[tuple[str, int, str], dict[str, float | None]] = {}
        for origin in ORIGINS:
            for seed in SEEDS:
                for arm in ARMS:
                    rr = [r for r in by_arm[arm] if r["origin"] == origin and r["seed"] == seed and r["hazard"] == hazard]
                    nd = [float(r["ndcg100"]) for r in rr if r["rank_applicable"]]
                    sp = [float(r["spearman"]) for r in rr if r["spearman_defined"]]
                    traj_h[(origin, seed, arm)] = {
                        "ndcg100": None if not nd else sum(nd) / len(nd),
                        "spearman": None if not sp else sum(sp) / len(sp),
                    }
        for arm in ARMS:
            nd = [traj_h[(o, s, arm)]["ndcg100"] for o in ORIGINS for s in SEEDS if traj_h[(o, s, arm)]["ndcg100"] is not None]
            sp = [traj_h[(o, s, arm)]["spearman"] for o in ORIGINS for s in SEEDS if traj_h[(o, s, arm)]["spearman"] is not None]
            per_hazard[hazard]["arms"][arm] = {
                "mean_ndcg100": None if not nd else sum(nd) / len(nd),
                "mean_spearman": None if not sp else sum(sp) / len(sp),
            }
        for arm in ("R_STATIC", "R_ATTN"):
            nd_d, sp_d = [], []
            for o in ORIGINS:
                for s in SEEDS:
                    a = traj_h[(o, s, arm)]
                    g = traj_h[(o, s, "G")]
                    if a["ndcg100"] is not None and g["ndcg100"] is not None:
                        nd_d.append(a["ndcg100"] - g["ndcg100"])
                    if a["spearman"] is not None and g["spearman"] is not None:
                        sp_d.append(a["spearman"] - g["spearman"])
            per_hazard[hazard]["paired_gru_relative"][arm] = {
                "ndcg100": None if not nd_d else sum(nd_d) / len(nd_d),
                "spearman": None if not sp_d else sum(sp_d) / len(sp_d),
            }

    graph_to_origin = {g: o for o, spec in ORIGINS.items() for g in spec["validation"]}
    per_month = []
    for g in range(32, 44):
        origin = graph_to_origin[g]
        period = next(r["period_month"] for r in rows if r["graph_index"] == g)
        month_item = {"graph_index": g, "period_month": period, "origin": origin, "macro": {"arms": {}, "paired_gru_relative": {}}, "by_hazard": {}}
        for arm in ARMS:
            seed_macro_nd, seed_macro_sp = [], []
            for seed in SEEDS:
                gr = [r for r in by_arm[arm] if r["graph_index"] == g and r["seed"] == seed]
                nd = [float(r["ndcg100"]) for r in gr if r["rank_applicable"]]
                sp = [float(r["spearman"]) for r in gr if r["spearman_defined"]]
                if nd:
                    seed_macro_nd.append(sum(nd) / len(nd))
                if sp:
                    seed_macro_sp.append(sum(sp) / len(sp))
            month_item["macro"]["arms"][arm] = {
                "ndcg100": None if not seed_macro_nd else sum(seed_macro_nd) / len(seed_macro_nd),
                "spearman": None if not seed_macro_sp else sum(seed_macro_sp) / len(seed_macro_sp),
            }
        for arm in ("R_STATIC", "R_ATTN"):
            a_nd = month_item["macro"]["arms"][arm]["ndcg100"]
            g_nd = month_item["macro"]["arms"]["G"]["ndcg100"]
            a_sp = month_item["macro"]["arms"][arm]["spearman"]
            g_sp = month_item["macro"]["arms"]["G"]["spearman"]
            month_item["macro"]["paired_gru_relative"][arm] = {
                "ndcg100": None if a_nd is None or g_nd is None else a_nd - g_nd,
                "spearman": None if a_sp is None or g_sp is None else a_sp - g_sp,
            }
        for hazard in TASKS:
            hi = {"arms": {}, "paired_gru_relative": {}}
            for arm in ARMS:
                rr = [r for r in by_arm[arm] if r["graph_index"] == g and r["hazard"] == hazard]
                nd = [float(r["ndcg100"]) for r in rr if r["rank_applicable"]]
                sp = [float(r["spearman"]) for r in rr if r["spearman_defined"]]
                hi["arms"][arm] = {"ndcg100": None if not nd else sum(nd) / len(nd), "spearman": None if not sp else sum(sp) / len(sp)}
            for arm in ("R_STATIC", "R_ATTN"):
                a = hi["arms"][arm]
                gg = hi["arms"]["G"]
                hi["paired_gru_relative"][arm] = {
                    "ndcg100": None if a["ndcg100"] is None or gg["ndcg100"] is None else a["ndcg100"] - gg["ndcg100"],
                    "spearman": None if a["spearman"] is None or gg["spearman"] is None else a["spearman"] - gg["spearman"],
                }
            month_item["by_hazard"][hazard] = hi
        per_month.append(month_item)

    return {"overall": overall, "per_origin": per_origin, "per_hazard": per_hazard, "per_month": per_month, "paired_trajectories": trajectories}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True, type=Path)
    ap.add_argument("--phase2d-bundle", required=True, type=Path)
    ap.add_argument("--phase2d-exec-dir", required=True, type=Path)
    ap.add_argument("--phase2d-science-dir", required=True, type=Path)
    ap.add_argument("--phase2b-script", required=True, type=Path)
    ap.add_argument("--common-helper", required=True, type=Path)
    ap.add_argument("--sensitivity-bundle", required=True, type=Path)
    ap.add_argument("--preflight-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, v.expanduser().resolve())
    if args.output_dir.exists():
        raise RuntimeError(f"output exists; refusing overwrite: {args.output_dir}")

    contract = read_json(args.sensitivity_bundle / "FROZEN_METRIC_SENSITIVITY_CONTRACT.json")
    expected_contract_sha = (args.sensitivity_bundle / "CONTRACT_SHA256.txt").read_text().strip().split()[0]
    if sha256_file(args.sensitivity_bundle / "FROZEN_METRIC_SENSITIVITY_CONTRACT.json") != expected_contract_sha:
        raise RuntimeError("metric-sensitivity contract SHA mismatch")
    if contract.get("status") != "FROZEN_BEFORE_METRIC_SENSITIVITY_MODEL_OUTCOMES":
        raise RuntimeError("metric-sensitivity contract status mismatch")
    if contract["graphs"]["evaluated"] != list(range(32, 44)) or contract["graphs"]["hard_test_start"] != 44:
        raise RuntimeError("frozen graph scope changed")
    if contract["capture_at_25"]["status"] != "OMITTED_NO_EXACT_HISTORICAL_DEFINITION_PROVEN":
        raise RuntimeError("unexpected Capture@25 policy")

    preflight = read_json(args.preflight_dir / "PREFLIGHT_REPORT.json")
    if preflight.get("status") != "PASS" or preflight.get("sensitivity_contract_sha256") != expected_contract_sha:
        raise RuntimeError("matching sensitivity preflight PASS is required")

    device = torch.device(args.device)
    dtype = torch.float32
    determinism = configure_determinism(device)

    phase2d_report = read_json(args.phase2d_science_dir / "PHASE2D_OUTER_REPORT.json")
    if phase2d_report.get("status") != "COMPLETED":
        raise RuntimeError("Phase-2D report is not completed")
    safety = phase2d_report["safety"]
    if safety.get("maximum_graph_accessed") != 43 or safety.get("graph_44_plus_access") is not False or safety.get("historical_p1_test_access") is not False:
        raise RuntimeError("original Phase-2D safety state invalid")
    metrics_path = args.phase2d_science_dir / "PHASE2D_OUTER_METRICS.json"
    if sha256_file(metrics_path) != phase2d_report["metrics_sha256"]:
        raise RuntimeError("original Phase-2D metrics file SHA mismatch")
    original_metrics = read_json(metrics_path)

    exec_contract = read_json(args.phase2d_exec_dir / "FROZEN_PHASE2D_EXECUTION_CONTRACT.json")
    cache_root = Path(exec_contract["cache"]["root"]).expanduser().resolve()
    cache_manifest = Path(exec_contract["cache"]["manifest"]).expanduser().resolve()
    if sha256_file(cache_manifest) != exec_contract["cache"]["manifest_sha256"]:
        raise RuntimeError("Phase-2D cache manifest SHA mismatch")

    arch_path = args.phase2d_bundle / "phase2r_architectures_v1.py"
    static_contract = read_json(args.phase2d_bundle / "FROZEN_PHASE2D_STATIC_CONTRACT.json")
    if sha256_file(arch_path) != static_contract["artifacts"]["architectures_sha256"]:
        raise RuntimeError("Phase-2D architecture source changed")
    if sha256_file(args.phase2b_script) != static_contract["dependencies"]["phase2b_script_sha256"]:
        raise RuntimeError("Phase-2B cache helper changed")
    if sha256_file(args.common_helper) != static_contract["dependencies"]["common_helper_sha256"]:
        raise RuntimeError("common helper changed")

    arch = load_module(arch_path, "_p2d_arch_metric_sensitivity")
    p2b = load_module(args.phase2b_script, "_p2d_p2b_metric_sensitivity")
    common = load_module(args.common_helper, "_p2d_common_metric_sensitivity")
    mods = common.imports(args.repo_root)
    if str(args.repo_root) not in sys.path:
        sys.path.insert(0, str(args.repo_root))
    ordered_module = importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.ordered_temporal_encoder")
    factorized_module = importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.factorized_readout")
    if sha256_file(Path(ordered_module.__file__).resolve()) != EXPECTED_ORDERED_SOURCE_SHA256:
        raise RuntimeError("live ordered encoder source changed")
    if sha256_file(Path(factorized_module.__file__).resolve()) != EXPECTED_FACTORIZED_SOURCE_SHA256:
        raise RuntimeError("live factorized readout source changed")

    dims = {"history_width": 137, "sequence_length": 12, "graph_dim": 64, "ordered_dim": 128, "ar_dim": 64, "query_dim": 64, "readout_hidden_dim": 128}
    checkpoint_map = checkpoint_map_from_preflight(preflight)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, Any]] = []
    replay_checks: list[dict[str, Any]] = []
    h3_support_by_graph: dict[int, dict[str, Any]] = {}

    # Target-only H3 support census. Seed 101 and 211 must agree exactly.
    for origin, spec in ORIGINS.items():
        for start in range(0, 4, 2):
            batch = spec["validation"][start:start + 2]
            require_graphs(batch, "h3_support")
            support_seed = {}
            period_seed = {}
            for seed in SEEDS:
                samples = load_samples(p2b, cache_root, seed, batch, device)
                periods = graph_periods(p2b, cache_root, seed, batch)
                sample = samples["H3"]
                membership = sample["node_batch_index"]
                for local_i, g in enumerate(batch):
                    idx = membership == local_i
                    dummy = torch.zeros_like(sample["target"])[idx]
                    _, truth = selected_arrays(mods, dummy, sample["target"][idx], sample["target_mask"][idx])
                    support_seed[(seed, g)] = {
                        "n_valid": int(truth.size),
                        "k_positive": int(np.sum(truth > 0)),
                        "target_sum": float(np.sum(truth)),
                        "target_unique_count": int(np.unique(truth).size),
                        "idcg100": idcg_at_k(truth, 100),
                    }
                    period_seed[(seed, g)] = periods[local_i]
            for g in batch:
                a = support_seed[(101, g)]
                b = support_seed[(211, g)]
                if a != b or period_seed[(101, g)] != period_seed[(211, g)]:
                    raise RuntimeError(f"H3 target support differs by seed for graph {g}")
                h3_support_by_graph[g] = {"graph_index": g, "period_month": period_seed[(101, g)], **a, "rank_applicable": a["idcg100"] > 0.0}

    with torch.no_grad():
        for origin, spec in ORIGINS.items():
            for seed in SEEDS:
                gcp = checkpoint_map[(origin, seed, "G")]
                models = {
                    "G": load_g_checkpoint(arch, ordered_module, factorized_module, dims, device, dtype, origin, seed, gcp),
                    "R_STATIC": load_residual_checkpoint(arch, "R_STATIC", ordered_module, factorized_module, dims, device, dtype, origin, seed, gcp, checkpoint_map[(origin, seed, "R_STATIC")]),
                    "R_ATTN": load_residual_checkpoint(arch, "R_ATTN", ordered_module, factorized_module, dims, device, dtype, origin, seed, gcp, checkpoint_map[(origin, seed, "R_ATTN")]),
                }
                before_state = {arm: state_sha256(model) for arm, model in models.items()}
                original_entries = {arm: original_metric_entry(original_metrics, arm, origin, seed) for arm in ARMS}
                original_rows = {arm: original_row_map(original_entries[arm]) for arm in ARMS}

                for start in range(0, 4, 2):
                    batch = spec["validation"][start:start + 2]
                    require_graphs(batch, "held_forward_replay")
                    samples = load_samples(p2b, cache_root, seed, batch, device)
                    periods = graph_periods(p2b, cache_root, seed, batch)
                    for arm, model in models.items():
                        entry = original_entries[arm]
                        for task in TASKS:
                            _, result = prediction_result(model, samples[task])
                            if not torch.isfinite(result.prediction).all():
                                raise RuntimeError("nonfinite replay prediction")
                            fp_key = f"{task}:{','.join(map(str, batch))}"
                            replay_fp = p2b.tensor_sha256(result.prediction)
                            original_fp = entry["prediction_fingerprints"][fp_key]
                            if replay_fp != original_fp:
                                raise RuntimeError(f"prediction fingerprint mismatch: {arm} {origin} s{seed} {fp_key}")
                            replay_checks.append({"arm": arm, "origin": origin, "seed": seed, "task": task, "graphs": list(batch), "prediction_fingerprint": replay_fp, "match_original": True})

                            sample = samples[task]
                            membership = sample["node_batch_index"]
                            for local_i, g in enumerate(batch):
                                idx = membership == local_i
                                pred, truth = selected_arrays(mods, result.prediction[idx], sample["target"][idx], sample["target_mask"][idx])
                                ndcg, idcg, applicable = ndcg_at_100(truth, pred)
                                orow = original_rows[arm][(g, task)]
                                if str(orow["period_month"]) != periods[local_i]:
                                    raise RuntimeError("period mismatch against original metric row")
                                row = {
                                    "arm": arm,
                                    "origin": origin,
                                    "seed": seed,
                                    "graph_index": g,
                                    "period_month": periods[local_i],
                                    "hazard": task,
                                    "n_valid": int(truth.size),
                                    "k_positive": int(np.sum(truth > 0)),
                                    "target_sum": float(np.sum(truth)),
                                    "idcg100": float(idcg),
                                    "rank_applicable": bool(applicable),
                                    "ndcg100": ndcg,
                                    "spearman": None if not bool(orow["spearman_defined"]) else float(orow["spearman"]),
                                    "spearman_defined": bool(orow["spearman_defined"]),
                                    "capture25": None,
                                }
                                rows.append(row)

                after_state = {arm: state_sha256(model) for arm, model in models.items()}
                if before_state != after_state:
                    raise RuntimeError(f"parameter/state mutation detected in replay: {origin} s{seed}")
                for model in models.values():
                    for p in model.parameters():
                        if p.grad is not None:
                            raise RuntimeError("gradient appeared during inference-only replay")
                del models
                torch.cuda.empty_cache()

    if len(rows) != 3 * 6 * 4 * 3:
        raise RuntimeError(f"unexpected raw-row count {len(rows)}")

    support = [h3_support_by_graph[g] for g in sorted(h3_support_by_graph)]
    summary = summarize_rows(rows)
    integrity = {
        "status": "PASS",
        "prediction_batch_hazard_checks": len(replay_checks),
        "all_prediction_fingerprints_match_original_phase2d": all(x["match_original"] for x in replay_checks),
        "parameter_state_unchanged_before_after_replay": True,
        "gradients_created": False,
        "optimizer_created": False,
        "training_executed": False,
        "parameter_mutation": False,
        "maximum_graph_loaded": 43,
        "graph_44_plus_access": False,
        "replay_checks": replay_checks,
    }
    report = {
        "schema_version": "p1-phase2d-metric-semantic-sensitivity-v1",
        "status": "COMPLETED",
        "epistemic_status": "POST_PHASE2D_METRIC_SEMANTIC_SENSITIVITY_ONLY",
        "retroactive_change_to_original_spearman_adjudication": False,
        "sensitivity_contract_sha256": expected_contract_sha,
        "phase2d_metrics_sha256": sha256_file(metrics_path),
        "determinism": determinism,
        "evaluator": contract["evaluator"],
        "aggregation": contract["aggregation"],
        "capture_at_25": contract["capture_at_25"],
        "h3_support": support,
        "summary": summary,
        "integrity": {k: v for k, v in integrity.items() if k != "replay_checks"},
        "safety": {"evaluated_graphs": list(range(32, 44)), "maximum_graph_accessed": 43, "graph_44_plus_access": False, "training": False, "optimizer": False, "parameter_mutation": False},
    }

    write_json(args.output_dir / "H3_SUPPORT_BY_MONTH.json", support)
    write_json(args.output_dir / "METRIC_SENSITIVITY_RAW_ROWS.json", rows)
    write_json(args.output_dir / "PREDICTION_REPLAY_INTEGRITY.json", integrity)
    write_json(args.output_dir / "METRIC_SENSITIVITY_SUMMARY.json", summary)
    write_json(args.output_dir / "METRIC_SENSITIVITY_REPORT.json", report)

    with (args.output_dir / "METRIC_SENSITIVITY_RAW_ROWS.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["arm", "origin", "seed", "graph_index", "period_month", "hazard", "n_valid", "k_positive", "target_sum", "idcg100", "rank_applicable", "ndcg100", "spearman", "spearman_defined", "capture25"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("P1 PHASE-2D METRIC-SEMANTIC SENSITIVITY REPLAY")
    print("STATUS: PASS")
    print("training: NO | optimizer: NO | backward: NO | parameter mutation: NO")
    print("replayed graphs: 32..43 only | graph 44+ access: NO")
    print("prediction fingerprints vs original Phase-2D: EXACT PASS")
    print("Capture@25: OMITTED (exact historical definition not proven in frozen bundle)")
    print(f"report: {args.output_dir / 'METRIC_SENSITIVITY_REPORT.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
