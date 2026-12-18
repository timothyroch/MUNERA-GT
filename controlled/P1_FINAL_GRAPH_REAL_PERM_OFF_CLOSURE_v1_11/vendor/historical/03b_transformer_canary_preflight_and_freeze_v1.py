#!/usr/bin/env python3
"""
03b_transformer_canary_preflight_and_freeze_v1.py

P1 bounded temporal-Transformer treatment canary:
read/train-safe preflight + prospective scientific contract freeze.

NO treatment training is performed by this script.

The freeze creates the next causal experiment:

    A_REFERENCE
        existing G2.2 pointwise temporal MLP, already completed/frozen

    C_CAPACITY_MLP
        a non-temporal pointwise MLP chosen BEFORE results solely to match
        the Transformer temporal encoder's parameter count as closely as
        possible

    T_CAUSAL_TRANSFORMER
        native repository causal Transformer temporal encoder

Everything downstream of the UrbanMemoryEncoder is left unchanged.

Transformer treatment frozen here:
    input_dim = 137
    model_dim = 64
    layers = 2
    heads = 4
    FF = 256
    dropout = 0.1
    attention_dropout = 0.0
    activation = GELU
    positional_encoding = sinusoidal
    causal_attention = True
    norm_first = True
    use_bias = True
    max_sequence_length = 12

The capacity control width/depth is selected by a deterministic parameter-count
search, NEVER by validation performance.

Safety:
- only frozen training graph indices are used for forward/gradient preflight;
- no validation inference;
- no test loader/targets/predictions/evaluation;
- no optimizer step;
- preflight parameter fingerprints must remain unchanged;
- existing stage-localization and tomography evidence are verified first.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_VERSION = "1.0.0"

EXPECTED_COMMON_SHA256 = (
    "acc0384952c7c50fbeea6f02c8d184c383ee87534665bb3d1e089571d4df9dec"
)
EXPECTED_A_ARCH_SHA256 = (
    "9a8a5b510323ed1d3d72d2c798ddbbece72c8f1a5112f920a40c50dcf1105f19"
)

EXPECTED_SOURCE_HASHES = {
    "memory/config.py":
        "b7f412638f62c2272c4a07d1c28eb2bbf229b3b2ff25cfef3f20fb57af533c37",
    "memory/baseline_encoders/pointwise_mlp_sequence_encoder.py":
        "22c956b81ab1a5a632ee6da85cdca795011344cfa2fd6eb3dc2a9c67816b49ff",
    "memory/transformer_encoder/transformer_encoder.py":
        "3db62df3cb022ce2208b8339e99df1f5390a1a45f19f28a47006d1752aae350c",
    "memory/transformer_encoder/transformer_block.py":
        "8021f26c3824644041ce9b3857fde95ff89e4df6665c2d334daecfea66f25fa8",
    "memory/urban_memory_encoder/urban_memory_encoder.py":
        "07a2df336c55298b29f3833eaec62345cf699cb496fc96f1327d517b8b41cb15",
    "memory/urban_memory_encoder/encoder_dispatch.py":
        "0239aa85a380f43304321c9e7a2ea617fae2222a1c0bbd0961281ef0616d91ab",
}

MODEL_PACKAGE = (
    "urban_resilience_models.v2_hazard_conditioned_functional_ugnn"
)
MEMORY_BASE = MODEL_PACKAGE + ".memory"

CAMPAIGN_REL = Path(
    "records/v2_1/experiments/P1_MULTIHazard_TRANSFORMER_GATE_v1"
)
FREEZE_REL = CAMPAIGN_REL / "frozen_scientific_matrix_v1"
SCIENTIFIC_CAMPAIGN_REL = CAMPAIGN_REL / "scientific_campaign_v1"

STAGE_REPORT_REL = (
    SCIENTIFIC_CAMPAIGN_REL
    / "stage_localization_ladder_v1/STAGE_LADDER_REPORT.json"
)
LATE_REPORT_REL = (
    SCIENTIFIC_CAMPAIGN_REL
    / "negative_transfer_localization_v1_2/LOCALIZATION_REPORT.json"
)

EXPECTED_STAGE_ADJUDICATION = (
    "TEMPORAL REPRESENTATION BOTTLENECK — AUTHORIZE BOUNDED "
    "TRANSFORMER TEMPORAL-ENCODER TREATMENT CANARY"
)
EXPECTED_LATE_ADJUDICATION = (
    "LATE REPRESENTATION INSUFFICIENT — LOCALIZE EARLIER "
    "(PRE-MESSAGE-PASSING/TEMPORAL); TRANSFORMER RATIONALE "
    "INCREASES BUT IS NOT YET PROVEN"
)

TASKS = ("H1", "H2", "H3")
FORBIDDEN_TEST_GRAPH_START = 52

TRANSFORMER_SPEC = {
    "input_dim": 137,
    "model_dim": 64,
    "num_layers": 2,
    "num_heads": 4,
    "feed_forward_dim": 256,
    "dropout": 0.1,
    "attention_dropout": 0.0,
    "activation": "gelu",
    "positional_encoding": "sinusoidal",
    "causal_attention": True,
    "norm_first": True,
    "use_bias": True,
    "max_sequence_length": 12,
}

CONTROL_SEARCH = {
    "hidden_dim_min": 8,
    "hidden_dim_max": 1024,
    "num_hidden_layers": (1, 2, 3, 4),
    "dropout": 0.1,
    "tie_break": (
        "minimum_absolute_parameter_difference",
        "then_minimum_relative_parameter_difference",
        "then_fewer_hidden_layers",
        "then_smaller_hidden_dim",
    ),
}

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
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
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


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def seed_all(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_determinism(device: Any) -> dict[str, Any]:
    import torch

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
        if bool(obj.get(key)):
            raise RuntimeError(f"{label}: forbidden test flag is true: {key}")


def verify_evidence(
    *,
    repo: Path,
    tomography_report: Path,
) -> dict[str, Any]:
    stage_path = repo / STAGE_REPORT_REL
    late_path = repo / LATE_REPORT_REL

    for path in (stage_path, late_path, tomography_report):
        if not path.is_file():
            raise RuntimeError(f"Missing prerequisite evidence: {path}")

    stage = read_json(stage_path)
    late = read_json(late_path)
    tomo = read_json(tomography_report)

    if stage.get("status") != "PASS":
        raise RuntimeError("Stage-ladder prerequisite is not PASS.")
    if stage.get("adjudication") != EXPECTED_STAGE_ADJUDICATION:
        raise RuntimeError(
            "Stage-ladder adjudication does not authorize this canary."
        )
    if not bool(stage.get("base_frozen_all_runs")):
        raise RuntimeError("Stage-ladder A backbone was not frozen.")
    if float(stage.get("maximum_cached_A_replay_error", 1.0)) != 0.0:
        raise RuntimeError("Stage-ladder A replay error is not exactly zero.")
    verify_no_test_flags(stage, "stage_ladder")

    if late.get("status") != "PASS":
        raise RuntimeError("Late-localization prerequisite is not PASS.")
    if late.get("adjudication") != EXPECTED_LATE_ADJUDICATION:
        raise RuntimeError("Late-localization adjudication changed.")
    if not bool(late.get("base_frozen_all_runs")):
        raise RuntimeError("Late-localization A backbone was not frozen.")
    if float(late.get("maximum_cached_A_replay_error", 1.0)) != 0.0:
        raise RuntimeError("Late-localization A replay error is not zero.")
    verify_no_test_flags(late, "late_localization")

    if tomo.get("status") != "PASS":
        raise RuntimeError("Gradient tomography prerequisite is not PASS.")
    if int(tomo.get("case_count", -1)) != 24:
        raise RuntimeError("Gradient tomography does not contain 24 cases.")
    if not bool(tomo.get("all_parameters_exactly_unchanged")):
        raise RuntimeError("Tomography reports parameter mutation.")
    if not bool(tomo.get("all_optimizer_steps_blocked")):
        raise RuntimeError("Tomography did not block every optimizer step.")
    if not bool(tomo.get("all_bridge_gradients_absent")):
        raise RuntimeError("Tomography frozen bridge audit failed.")
    verify_no_test_flags(tomo, "tomography")
    if bool(tomo.get("validation_inference")):
        raise RuntimeError("Tomography unexpectedly used validation inference.")

    return {
        "stage_ladder": {
            "path": str(stage_path),
            "sha256": sha256_file(stage_path),
            "contract_sha256": stage.get("contract_sha256"),
            "adjudication": stage.get("adjudication"),
            "temporal_sequence_macro_gap_closure": (
                stage["ladder"]["TEMPORAL_SEQUENCE_RESIDUAL"][
                    "macro_gap_closure"
                ]
            ),
        },
        "late_localization": {
            "path": str(late_path),
            "sha256": sha256_file(late_path),
            "contract_sha256": late.get("contract_sha256"),
            "adjudication": late.get("adjudication"),
            "late_residual_macro_gap_closure": (
                late["summary"]["LATE_RESIDUAL"]["macro_gap_closure"]
            ),
        },
        "gradient_tomography": {
            "path": str(tomography_report),
            "sha256": sha256_file(tomography_report),
            "architecture_sha256": tomo.get("architecture_sha256"),
            "case_count": tomo.get("case_count"),
            "history_sequence_encoder": (
                tomo["aggregate"]["groups"]["history_sequence_encoder"]
            ),
            "all_trainable": (
                tomo["aggregate"]["groups"]["ALL_TRAINABLE"]
            ),
        },
    }


def verify_source_hashes(repo: Path) -> dict[str, dict[str, str]]:
    base = (
        repo
        / "urban_resilience_models"
        / "v2_hazard_conditioned_functional_ugnn"
    )
    out: dict[str, dict[str, str]] = {}
    for rel, expected in EXPECTED_SOURCE_HASHES.items():
        path = base / rel
        if not path.is_file():
            raise RuntimeError(f"Required source file missing: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(
                f"Source hash changed for {rel}: {observed} != {expected}"
            )
        out[rel] = {"path": str(path), "sha256": observed}
    return out


def count_parameters(module: Any, *, trainable_only: bool = False) -> int:
    return sum(
        int(p.numel())
        for p in module.parameters()
        if (p.requires_grad or not trainable_only)
    )


def tensor_sha256(tensor: Any) -> str:
    import torch

    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(x.shape)).encode())
    h.update(str(x.dtype).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def parameter_fingerprint(module: Any) -> str:
    rows = []
    for name, p in module.named_parameters():
        rows.append((name, tensor_sha256(p)))
    payload = canonical_json(rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def module_tree_signature(module: Any, *, exclude_prefix: str | None = None):
    rows = []
    for name, child in module.named_modules():
        if exclude_prefix and (
            name == exclude_prefix or name.startswith(exclude_prefix + ".")
        ):
            continue
        rows.append((name, child.__class__.__module__, child.__class__.__name__))
    return rows


def state_signature(
    module: Any,
    *,
    exclude_prefix: str | None = None,
) -> list[tuple[str, tuple[int, ...], str, str]]:
    rows = []
    for name, tensor in module.state_dict().items():
        if exclude_prefix and (
            name == exclude_prefix
            or name.startswith(exclude_prefix + ".")
        ):
            continue
        rows.append(
            (
                name,
                tuple(int(x) for x in tensor.shape),
                str(tensor.dtype),
                tensor_sha256(tensor),
            )
        )
    return rows


def find_unique_urban_memory_encoder(complete_model: Any):
    hits = [
        (name, module)
        for name, module in complete_model.named_modules()
        if module.__class__.__name__ == "UrbanMemoryEncoder"
    ]
    if len(hits) != 1:
        observed = [
            f"{name}:{module.__class__.__module__}.{module.__class__.__name__}"
            for name, module in hits
        ]
        raise RuntimeError(
            "Expected exactly one UrbanMemoryEncoder in complete_model; "
            f"found {len(hits)}: {observed}"
        )
    return hits[0]


def resolve_parent(root: Any, dotted_path: str):
    parts = dotted_path.split(".")
    current = root
    for part in parts[:-1]:
        if part.isdigit():
            current = current[int(part)]
        else:
            current = getattr(current, part)
    return current, parts[-1]


def replace_child(root: Any, dotted_path: str, new_module: Any) -> None:
    parent, leaf = resolve_parent(root, dotted_path)
    if leaf.isdigit():
        parent[int(leaf)] = new_module
    else:
        setattr(parent, leaf, new_module)


def build_transformer_sequence_config(memory_config_module: Any):
    cfg = memory_config_module.TransformerSequenceEncoderConfig(
        input_dim=int(TRANSFORMER_SPEC["input_dim"]),
        model_dim=int(TRANSFORMER_SPEC["model_dim"]),
        num_layers=int(TRANSFORMER_SPEC["num_layers"]),
        num_heads=int(TRANSFORMER_SPEC["num_heads"]),
        feed_forward_dim=int(TRANSFORMER_SPEC["feed_forward_dim"]),
        dropout=float(TRANSFORMER_SPEC["dropout"]),
        attention_dropout=float(
            TRANSFORMER_SPEC["attention_dropout"]
        ),
        activation=str(TRANSFORMER_SPEC["activation"]),
        positional_encoding=str(
            TRANSFORMER_SPEC["positional_encoding"]
        ),
        causal_attention=bool(
            TRANSFORMER_SPEC["causal_attention"]
        ),
        norm_first=bool(TRANSFORMER_SPEC["norm_first"]),
        use_bias=bool(TRANSFORMER_SPEC["use_bias"]),
        max_sequence_length=int(
            TRANSFORMER_SPEC["max_sequence_length"]
        ),
    )
    return memory_config_module.TemporalSequenceEncoderConfig.transformer_encoder(
        cfg
    )


def build_control_sequence_config(
    memory_config_module: Any,
    *,
    hidden_dim: int,
    num_hidden_layers: int,
):
    return memory_config_module.TemporalSequenceEncoderConfig.temporal_mlp(
        input_dim=137,
        hidden_dim=int(hidden_dim),
        output_dim=64,
        num_hidden_layers=int(num_hidden_layers),
        dropout=float(CONTROL_SEARCH["dropout"]),
    )


def build_replacement_urban(
    *,
    old_urban: Any,
    sequence_config: Any,
    urban_module: Any,
    device: Any,
    dtype: Any,
):
    new_config = old_urban.config.replace(
        sequence_encoder=sequence_config
    )
    new_urban = urban_module.build_urban_memory_encoder(new_config)
    new_urban = new_urban.to(device=device, dtype=dtype)
    return new_urban, new_config


def choose_capacity_control(
    *,
    old_urban: Any,
    target_params: int,
    memory_config_module: Any,
    urban_module: Any,
) -> dict[str, Any]:
    """
    Monotone binary search within each frozen depth, then deterministic global
    tie-break. Search is based only on parameter count.
    """

    def count_candidate(width: int, depth: int) -> int:
        seq = build_control_sequence_config(
            memory_config_module,
            hidden_dim=width,
            num_hidden_layers=depth,
        )
        cfg = old_urban.config.replace(sequence_encoder=seq)
        candidate = urban_module.build_urban_memory_encoder(cfg)
        return count_parameters(candidate.sequence_encoder)

    candidates: dict[tuple[int, int], int] = {}

    for depth in CONTROL_SEARCH["num_hidden_layers"]:
        lo = int(CONTROL_SEARCH["hidden_dim_min"])
        hi = int(CONTROL_SEARCH["hidden_dim_max"])

        while lo <= hi:
            mid = (lo + hi) // 2
            count = count_candidate(mid, depth)
            candidates[(depth, mid)] = count
            if count < target_params:
                lo = mid + 1
            elif count > target_params:
                hi = mid - 1
            else:
                lo = mid
                hi = mid
                break

        for width in {lo - 2, lo - 1, lo, lo + 1, hi - 1, hi, hi + 1}:
            if (
                int(CONTROL_SEARCH["hidden_dim_min"])
                <= width
                <= int(CONTROL_SEARCH["hidden_dim_max"])
            ):
                candidates[(depth, width)] = count_candidate(width, depth)

    if not candidates:
        raise RuntimeError("Capacity-control search generated no candidates.")

    ranked = []
    for (depth, width), count in candidates.items():
        abs_diff = abs(count - target_params)
        rel_diff = abs_diff / target_params
        ranked.append(
            (
                abs_diff,
                rel_diff,
                depth,
                width,
                count,
            )
        )
    ranked.sort()
    abs_diff, rel_diff, depth, width, count = ranked[0]

    return {
        "hidden_dim": int(width),
        "num_hidden_layers": int(depth),
        "parameter_count": int(count),
        "target_transformer_parameter_count": int(target_params),
        "absolute_parameter_difference": int(abs_diff),
        "relative_parameter_difference": float(rel_diff),
        "candidate_count_evaluated": len(candidates),
        "search_contract": {
            "hidden_dim_min": CONTROL_SEARCH["hidden_dim_min"],
            "hidden_dim_max": CONTROL_SEARCH["hidden_dim_max"],
            "num_hidden_layers": list(
                CONTROL_SEARCH["num_hidden_layers"]
            ),
            "dropout": CONTROL_SEARCH["dropout"],
            "tie_break": list(CONTROL_SEARCH["tie_break"]),
        },
    }


def assert_training_batch(
    graphs: Sequence[int],
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
) -> None:
    g = set(map(int, graphs))
    tr = set(map(int, train_indices))
    va = set(map(int, validation_indices))
    if not g or not g.issubset(tr):
        raise RuntimeError("Preflight batch escaped frozen training cohort.")
    if g & va:
        raise RuntimeError("Preflight batch intersects validation graphs.")
    if any(int(x) >= FORBIDDEN_TEST_GRAPH_START for x in graphs):
        raise RuntimeError("Preflight batch reached sealed test graph axis.")


def preflight_arm(
    *,
    arm: str,
    repo: Path,
    common: Any,
    mods: Mapping[str, Any],
    adapter: Any,
    rel: Mapping[str, Any],
    arch: Any,
    arch_hash: str,
    seed: int,
    first_batch: tuple[int, ...],
    device: Any,
    dtype: Any,
    memory_config_module: Any,
    urban_module: Any,
    control_spec: Mapping[str, Any],
) -> dict[str, Any]:
    import torch

    seed_all(seed)
    runtime = common.build_runtime(
        repo=repo,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        arm_id="A_SHARED_CORRECT",
        seed=seed,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
    )
    bundle = runtime["bundle"]
    complete = bundle.complete_model

    urban_path, old_urban = find_unique_urban_memory_encoder(complete)
    if old_urban.sequence_dim != 64:
        raise RuntimeError(
            f"Current urban memory sequence dim changed: {old_urban.sequence_dim}"
        )
    if old_urban.input_dim != 137:
        raise RuntimeError(
            f"Current urban memory input dim changed: {old_urban.input_dim}"
        )

    old_sequence = old_urban.sequence_encoder
    old_kind = old_sequence.__class__.__name__

    outside_tree_before = module_tree_signature(
        complete, exclude_prefix=urban_path
    )
    outside_state_before = state_signature(
        complete, exclude_prefix=urban_path
    )

    treatment_spec: dict[str, Any]
    inserted_urban = old_urban

    if arm == "A_REFERENCE":
        treatment_spec = {
            "kind": "existing",
            "sequence_encoder_class": old_kind,
            "temporal_interaction": bool(
                getattr(old_sequence, "has_temporal_interaction", False)
            ),
            "sequence_parameter_count": count_parameters(old_sequence),
        }

    elif arm == "C_CAPACITY_MLP":
        seq_cfg = build_control_sequence_config(
            memory_config_module,
            hidden_dim=int(control_spec["hidden_dim"]),
            num_hidden_layers=int(
                control_spec["num_hidden_layers"]
            ),
        )
        inserted_urban, new_cfg = build_replacement_urban(
            old_urban=old_urban,
            sequence_config=seq_cfg,
            urban_module=urban_module,
            device=device,
            dtype=dtype,
        )
        replace_child(complete, urban_path, inserted_urban)
        treatment_spec = {
            "kind": "capacity_mlp",
            "hidden_dim": int(control_spec["hidden_dim"]),
            "num_hidden_layers": int(
                control_spec["num_hidden_layers"]
            ),
            "dropout": CONTROL_SEARCH["dropout"],
            "temporal_interaction": bool(
                getattr(
                    inserted_urban.sequence_encoder,
                    "has_temporal_interaction",
                    False,
                )
            ),
            "sequence_parameter_count": count_parameters(
                inserted_urban.sequence_encoder
            ),
            "urban_memory_config_hash": new_cfg.config_hash(),
        }
        if treatment_spec["temporal_interaction"]:
            raise RuntimeError(
                "Capacity MLP unexpectedly reports temporal interaction."
            )

    elif arm == "T_CAUSAL_TRANSFORMER":
        seq_cfg = build_transformer_sequence_config(
            memory_config_module
        )
        inserted_urban, new_cfg = build_replacement_urban(
            old_urban=old_urban,
            sequence_config=seq_cfg,
            urban_module=urban_module,
            device=device,
            dtype=dtype,
        )
        replace_child(complete, urban_path, inserted_urban)
        tx = inserted_urban.sequence_encoder
        treatment_spec = {
            "kind": "causal_transformer",
            **TRANSFORMER_SPEC,
            "sequence_encoder_class": tx.__class__.__name__,
            "sequence_parameter_count": count_parameters(tx),
            "urban_memory_config_hash": new_cfg.config_hash(),
        }
        if not bool(tx.config.causal_attention):
            raise RuntimeError("Transformer treatment is not causal.")
        if int(tx.output_dim) != 64:
            raise RuntimeError("Transformer output width is not 64.")

    else:
        raise RuntimeError(f"Unknown preflight arm: {arm}")

    outside_tree_after = module_tree_signature(
        complete, exclude_prefix=urban_path
    )
    outside_state_after = state_signature(
        complete, exclude_prefix=urban_path
    )
    if outside_tree_before != outside_tree_after:
        raise RuntimeError(
            f"{arm}: downstream/upstream module tree changed outside urban memory."
        )
    if outside_state_before != outside_state_after:
        raise RuntimeError(
            f"{arm}: parameters/buffers changed outside urban-memory treatment."
        )

    sources, source_audit = common.build_task_sources(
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
    source = sources["H1"]

    # Eval forward: contract / shape / finiteness only, on frozen TRAIN batch.
    bundle.train(False)
    with torch.no_grad():
        metadata = mods["stage05a"].run_metadata_for_inputs(
            mods["schemas"],
            source,
            seed=seed,
            config_hash=arch_hash,
            checkpoint_id=f"CANARY_PREFLIGHT_{arm}",
        )
        run = bundle.complete_model.forward_with_run(
            source, run_metadata=metadata
        )
        pred = run.public_output.prediction_mean
        rank = run.public_output.ranking_score
        if rank is None:
            raise RuntimeError(f"{arm}: ranking_score missing.")
        if pred.shape[0] != source.source_graph.targets.shape[0]:
            raise RuntimeError(f"{arm}: prediction node count mismatch.")
        if rank.shape[0] != source.source_graph.targets.shape[0]:
            raise RuntimeError(f"{arm}: ranking node count mismatch.")
        if not bool(torch.isfinite(pred).all().item()):
            raise RuntimeError(f"{arm}: nonfinite prediction.")
        if not bool(torch.isfinite(rank).all().item()):
            raise RuntimeError(f"{arm}: nonfinite ranking score.")

    attention_audit = None
    if arm == "T_CAUSAL_TRANSFORMER":
        tx = inserted_urban.sequence_encoder
        tx.eval()
        with torch.no_grad():
            tx_run = tx(
                source.source_history,
                trace_policy="summary",
            )
        direction = (
            tx_run.execution_metadata.attention_direction.value
        )
        if direction != "causal":
            raise RuntimeError(
                f"Transformer execution direction changed: {direction}"
            )
        layer_future_mass = []
        for layer in tx_run.layer_traces:
            value = layer.attention.summary.maximum_future_mass
            if value is None:
                raise RuntimeError(
                    "Causal Transformer summary lacks future-mass audit."
                )
            layer_future_mass.append(float(value))
        if any(value != 0.0 for value in layer_future_mass):
            raise RuntimeError(
                f"Causal future leakage detected: {layer_future_mass}"
            )
        attention_audit = {
            "trace_policy": "summary",
            "attention_direction": direction,
            "layer_maximum_future_mass": layer_future_mass,
            "causal_future_leakage_exact_zero": True,
        }

    # Gradient-flow audit without an optimizer step.
    bundle.train(True)
    for p in bundle.parameters():
        p.grad = None
    before = parameter_fingerprint(complete)

    metadata = mods["stage05a"].run_metadata_for_inputs(
        mods["schemas"],
        source,
        seed=seed,
        config_hash=arch_hash,
        checkpoint_id=f"CANARY_GRAD_PREFLIGHT_{arm}",
    )
    run = bundle.complete_model.forward_with_run(
        source, run_metadata=metadata
    )
    loss_cfg = mods["losses"].CompositeRankingLossConfig(
        random_seed=seed
    )
    loss = common.task_loss(
        mods=mods,
        run=run,
        source=source,
        loss_config=loss_cfg,
        sampling_step=0,
    )
    if not bool(torch.isfinite(loss.total).item()):
        raise RuntimeError(f"{arm}: nonfinite preflight objective.")
    loss.total.backward()

    seq = inserted_urban.sequence_encoder
    grad_sq = 0.0
    grad_tensors = 0
    for p in seq.parameters():
        if p.grad is not None:
            if not bool(torch.isfinite(p.grad).all().item()):
                raise RuntimeError(
                    f"{arm}: nonfinite temporal-encoder gradient."
                )
            grad_sq += float(
                p.grad.detach().float().square().sum().cpu().item()
            )
            grad_tensors += 1
    grad_norm = math.sqrt(grad_sq)

    if grad_tensors <= 0 or grad_norm <= 0.0:
        raise RuntimeError(
            f"{arm}: temporal encoder received no nonzero gradient."
        )

    after = parameter_fingerprint(complete)
    if before != after:
        raise RuntimeError(
            f"{arm}: parameters changed despite no optimizer step."
        )

    if runtime["bridge"].table.weight.grad is not None:
        raise RuntimeError(
            f"{arm}: frozen identity bridge accumulated gradient."
        )

    return {
        "arm": arm,
        "urban_memory_module_path": urban_path,
        "original_sequence_encoder_class": old_kind,
        "treatment": treatment_spec,
        "whole_runtime_trainable_parameter_count": sum(
            int(p.numel())
            for p in bundle.parameters()
            if p.requires_grad
        ),
        "temporal_gradient_norm_H1_train_batch": grad_norm,
        "temporal_gradient_tensor_count": grad_tensors,
        "parameter_fingerprint_before_backward": before,
        "parameter_fingerprint_after_backward": after,
        "parameters_exactly_unchanged": before == after,
        "outside_treatment_module_tree_exactly_unchanged": True,
        "outside_treatment_state_exactly_unchanged": True,
        "prediction_shape": list(pred.shape),
        "ranking_shape": list(rank.shape),
        "prediction_finite": True,
        "ranking_finite": True,
        "attention_audit": attention_audit,
        "source_audit": source_audit,
        "optimizer_constructed": False,
        "optimizer_step_executed": False,
        "train_graph_indices": list(first_batch),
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
        "--common-helper",
        type=Path,
        default=(
            Path.home()
            / "Downloads/P1_MULTIHazard_FINAL_ANALYSIS_v1_2/p1mh_common.py"
        ),
    )
    ap.add_argument(
        "--tomography-report",
        type=Path,
        default=(
            Path.home()
            / "Downloads/P1_HAZARD_GRADIENT_TOMOGRAPHY_v1_6/REPORT.json"
        ),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=(
            Path.home()
            / "Downloads/P1_TRANSFORMER_CANARY_FREEZE_v1"
        ),
    )
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch

    repo = args.repo_root.expanduser().resolve()
    common_path = args.common_helper.expanduser().resolve()
    tomography_path = args.tomography_report.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()

    if out.exists():
        raise SystemExit(
            f"Output already exists; refusing overwrite: {out}"
        )
    out.mkdir(parents=True)

    if not repo.is_dir():
        raise RuntimeError(f"Repository root missing: {repo}")
    if not common_path.is_file():
        raise RuntimeError(f"Common helper missing: {common_path}")
    if sha256_file(common_path) != EXPECTED_COMMON_SHA256:
        raise RuntimeError("p1mh_common.py SHA mismatch.")

    evidence = verify_evidence(
        repo=repo,
        tomography_report=tomography_path,
    )
    source_hashes = verify_source_hashes(repo)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    dtype = torch.float32
    determinism = configure_determinism(device)

    common = load_module(
        common_path,
        "_p1mh_common_canary_preflight_v1",
    )

    freeze_dir = repo / FREEZE_REL
    campaign = repo / SCIENTIFIC_CAMPAIGN_REL

    freeze = common.verify_freeze(freeze_dir)
    execution = common.verify_execution_freeze(campaign)

    mods = common.imports(repo)
    adapter = common.build_adapter(
        repo, mods, device=device, dtype=dtype
    )
    arch, arch_hash = common.architecture(repo, mods)
    rel = common.releases(repo, mods)

    if arch_hash != EXPECTED_A_ARCH_SHA256:
        raise RuntimeError(
            f"Reference A architecture hash changed: {arch_hash}"
        )

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    memory_config_module = importlib.import_module(
        MEMORY_BASE + ".config"
    )
    urban_module = importlib.import_module(
        MEMORY_BASE
        + ".urban_memory_encoder.urban_memory_encoder"
    )

    a_rows = sorted(
        [
            row
            for row in freeze["rows"]
            if row["arm_id"] == "A_SHARED_CORRECT"
        ],
        key=lambda row: (row["origin_id"], int(row["seed"])),
    )
    if len(a_rows) != 4:
        raise RuntimeError(
            f"Expected 4 frozen A rows; observed {len(a_rows)}"
        )

    row0 = a_rows[0]
    seed = int(row0["seed"])
    train_indices = common.parse_semicolon_ints(
        row0["train_graph_indices"]
    )
    validation_indices = common.parse_semicolon_ints(
        row0["validation_graph_indices"]
    )
    schedule_path = (
        execution["paths"]["schedules"]
        / f"{row0['origin_id']}__s{seed}.json"
    )
    schedule = common.load_json(schedule_path)
    first_batch = tuple(
        int(x)
        for x in schedule["epochs"][0]["observed_batches"][0]
    )
    assert_training_batch(
        first_batch, train_indices, validation_indices
    )

    # Build one untouched A runtime solely to discover the exact current Urban
    # Memory config and determine Transformer/control parameter counts.
    seed_all(seed)
    discovery_runtime = common.build_runtime(
        repo=repo,
        mods=mods,
        adapter=adapter,
        rel=rel,
        arch=arch,
        arm_id="A_SHARED_CORRECT",
        seed=seed,
        first_batch=first_batch,
        device=device,
        dtype=dtype,
    )
    urban_path, old_urban = find_unique_urban_memory_encoder(
        discovery_runtime["bundle"].complete_model
    )

    if old_urban.input_dim != 137 or old_urban.sequence_dim != 64:
        raise RuntimeError(
            "Current A temporal interface changed; expected 137 -> 64."
        )
    if old_urban.sequence_encoder.__class__.__name__ != (
        "PointwiseMLPSequenceEncoder"
    ):
        raise RuntimeError(
            "Current A is no longer the expected pointwise MLP encoder."
        )
    if bool(
        getattr(
            old_urban.sequence_encoder,
            "has_temporal_interaction",
            True,
        )
    ):
        raise RuntimeError(
            "Current A pointwise encoder unexpectedly mixes time."
        )

    transformer_seq_config = build_transformer_sequence_config(
        memory_config_module
    )
    transformer_urban, transformer_urban_config = (
        build_replacement_urban(
            old_urban=old_urban,
            sequence_config=transformer_seq_config,
            urban_module=urban_module,
            device=device,
            dtype=dtype,
        )
    )
    transformer_params = count_parameters(
        transformer_urban.sequence_encoder
    )

    control_spec = choose_capacity_control(
        old_urban=old_urban,
        target_params=transformer_params,
        memory_config_module=memory_config_module,
        urban_module=urban_module,
    )

    control_seq_config = build_control_sequence_config(
        memory_config_module,
        hidden_dim=control_spec["hidden_dim"],
        num_hidden_layers=control_spec["num_hidden_layers"],
    )
    control_urban_config = old_urban.config.replace(
        sequence_encoder=control_seq_config
    )

    # Freeze architecture choice BEFORE treatment results.
    architecture_choice = {
        "A_REFERENCE": {
            "status": "existing_completed_reference_no_retraining",
            "reference_arm": "A_SHARED_CORRECT",
            "architecture_sha256": arch_hash,
            "temporal_encoder_class": (
                old_urban.sequence_encoder.__class__.__name__
            ),
            "temporal_encoder_parameter_count": count_parameters(
                old_urban.sequence_encoder
            ),
            "temporal_interaction": False,
        },
        "C_CAPACITY_MLP": {
            "status": "new_scientific_arm",
            "temporal_encoder": {
                "kind": "temporal_mlp",
                "input_dim": 137,
                "hidden_dim": int(control_spec["hidden_dim"]),
                "output_dim": 64,
                "num_hidden_layers": int(
                    control_spec["num_hidden_layers"]
                ),
                "dropout": float(CONTROL_SEARCH["dropout"]),
                "temporal_interaction": False,
                "parameter_count": int(
                    control_spec["parameter_count"]
                ),
                "urban_memory_config_hash": (
                    control_urban_config.config_hash()
                ),
            },
            "capacity_match": control_spec,
        },
        "T_CAUSAL_TRANSFORMER": {
            "status": "new_scientific_arm",
            "temporal_encoder": {
                **TRANSFORMER_SPEC,
                "parameter_count": int(transformer_params),
                "urban_memory_config_hash": (
                    transformer_urban_config.config_hash()
                ),
                "temporal_interaction": True,
            },
        },
    }

    # Scientific preflight on train-safe batch only.
    preflights = []
    for arm in (
        "A_REFERENCE",
        "C_CAPACITY_MLP",
        "T_CAUSAL_TRANSFORMER",
    ):
        print(f"Preflight: {arm}", flush=True)
        preflights.append(
            preflight_arm(
                arm=arm,
                repo=repo,
                common=common,
                mods=mods,
                adapter=adapter,
                rel=rel,
                arch=arch,
                arch_hash=arch_hash,
                seed=seed,
                first_batch=first_batch,
                device=device,
                dtype=dtype,
                memory_config_module=memory_config_module,
                urban_module=urban_module,
                control_spec=control_spec,
            )
        )

    if not all(
        row["parameters_exactly_unchanged"] for row in preflights
    ):
        raise RuntimeError("Preflight parameter immutability failed.")

    t_preflight = next(
        row
        for row in preflights
        if row["arm"] == "T_CAUSAL_TRANSFORMER"
    )
    if not t_preflight["attention_audit"][
        "causal_future_leakage_exact_zero"
    ]:
        raise RuntimeError("Transformer causal leakage audit failed.")

    run_matrix = [
        {
            "origin_id": row["origin_id"],
            "seed": int(row["seed"]),
            "reference_A_run_id": row["run_id"],
            "new_arms": [
                "C_CAPACITY_MLP",
                "T_CAUSAL_TRANSFORMER",
            ],
            "train_graph_indices": list(
                common.parse_semicolon_ints(
                    row["train_graph_indices"]
                )
            ),
            "validation_graph_indices": list(
                common.parse_semicolon_ints(
                    row["validation_graph_indices"]
                )
            ),
            "test_graphs_allowed": False,
        }
        for row in a_rows
    ]

    contract_body = {
        "schema_version": "p1-transformer-canary-freeze-v1",
        "status": "FROZEN_BEFORE_CANARY_RESULTS",
        "script_version": SCRIPT_VERSION,
        "scientific_question": (
            "Does causal cross-time contextualization improve the fully "
            "shared multi-hazard G2.2 trajectory beyond both the existing "
            "pointwise temporal encoder and an approximately capacity-matched "
            "non-temporal pointwise MLP?"
        ),
        "causal_contrast": {
            "A_vs_C": (
                "additional temporal-encoder capacity without temporal mixing"
            ),
            "C_vs_T": (
                "temporal contextualization versus approximately matched "
                "non-temporal capacity"
            ),
            "A_vs_T": (
                "total effect of replacing the existing pointwise temporal "
                "representation with the frozen causal Transformer treatment"
            ),
        },
        "rationale_evidence": evidence,
        "source_contract": {
            "p1mh_common_path": str(common_path),
            "p1mh_common_sha256": EXPECTED_COMMON_SHA256,
            "A_architecture_sha256": arch_hash,
            "treatment_source_hashes": source_hashes,
        },
        "insertion_boundary": {
            "module": "UrbanMemoryEncoder.sequence_encoder",
            "live_complete_model_path": urban_path,
            "input_shape_semantics": "[N,T,137]",
            "output_shape_semantics": "[N,T,64]",
            "downstream_frozen_architecture": (
                "existing hazard retrieval -> node fusion -> graph -> "
                "ordered GRU -> AR -> factorized readout"
            ),
        },
        "architectures": architecture_choice,
        "scientific_runs": {
            "existing_reference_runs": 4,
            "new_control_runs": 4,
            "new_transformer_runs": 4,
            "new_run_total": 8,
            "matrix": run_matrix,
        },
        "training_protocol": {
            "epochs": 10,
            "primary_epoch": 9,
            "graph_batch_schedule": (
                "reuse exact frozen execution schedule for matching "
                "origin/seed"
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
        },
        "primary_endpoint": {
            "metric": "macro equal-hazard mean monthly Spearman",
            "checkpoint": "epoch_0009",
            "aggregation": (
                "paired by origin and seed against existing A reference"
            ),
        },
        "authorization_rule_for_big_hazard_conditioned_transformer": {
            "all_required": [
                "mean paired T_minus_A macro Spearman > 0",
                (
                    "seed-averaged T_minus_A macro Spearman > 0 in both "
                    "rolling origins"
                ),
                "mean paired T_minus_C macro Spearman > 0",
                (
                    "T specialist-gap recovery >= 0.25, where recovery is "
                    "(T-A)/(specialist-A) using the already-frozen specialist "
                    "reference"
                ),
            ],
            "interpretation": (
                "Passing authorizes the larger hazard-conditioned Transformer "
                "program; it does not by itself establish the final architecture."
            ),
        },
        "secondary_endpoints": [
            "per-hazard monthly Spearman",
            "NDCG@25/50/100 where defined",
            "decision/capture metrics where already frozen and available",
            "calibration/count metrics",
            "attention numerical diagnostics for T",
            "post-training gradient tomography at the same semantic groups",
        ],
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

    contract_hash = canonical_hash(contract_body)
    contract = {
        **contract_body,
        "contract_sha256": contract_hash,
    }

    preflight_report = {
        "schema_version": "p1-transformer-canary-preflight-v1",
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "contract_sha256": contract_hash,
        "device": determinism,
        "preflight_reference_origin": row0["origin_id"],
        "preflight_reference_seed": seed,
        "preflight_train_batch": list(first_batch),
        "capacity_control": control_spec,
        "arms": preflights,
        "validation_inference": False,
        "test_loader_constructed": False,
        "test_targets_accessed": False,
        "test_predictions_generated": False,
        "test_evaluation_performed": False,
        "transformer_scientific_training_executed": False,
    }

    write_json(out / "FROZEN_CANARY_CONTRACT.json", contract)
    write_json(out / "PREFLIGHT_REPORT.json", preflight_report)
    write_json(
        out / "FROZEN",
        {
            "status": "FROZEN_BEFORE_CANARY_RESULTS",
            "contract_sha256": contract_hash,
            "new_scientific_run_count": 8,
            "test_access": False,
        },
    )

    summary = [
        "P1 TRANSFORMER CANARY PREFLIGHT + FREEZE v1",
        "=" * 88,
        "STATUS: PASS",
        f"contract_sha256: {contract_hash}",
        f"insertion_boundary: {urban_path}",
        "",
        "TEMPORAL ENCODER PARAMETER COUNTS",
        (
            "A existing pointwise MLP: "
            f"{architecture_choice['A_REFERENCE']['temporal_encoder_parameter_count']}"
        ),
        (
            "C capacity MLP: "
            f"{control_spec['parameter_count']} "
            f"(hidden={control_spec['hidden_dim']}, "
            f"layers={control_spec['num_hidden_layers']})"
        ),
        f"T causal Transformer: {transformer_params}",
        (
            "C-vs-T relative parameter mismatch: "
            f"{control_spec['relative_parameter_difference']:.6f}"
        ),
        "",
        "TRANSFORMER",
        canonical_json(TRANSFORMER_SPEC),
        "",
        "PREFLIGHT",
    ]
    for row in preflights:
        summary.append(
            f"{row['arm']}: grad_norm="
            f"{row['temporal_gradient_norm_H1_train_batch']:.6g} | "
            f"params_unchanged={row['parameters_exactly_unchanged']} | "
            f"outside_state_unchanged="
            f"{row['outside_treatment_state_exactly_unchanged']}"
        )
    summary.extend(
        [
            "",
            "SCIENTIFIC RUNS FROZEN",
            "4 existing A references + 4 C + 4 T = 8 new runs",
            "Primary: epoch-9 macro monthly Spearman",
            "No validation-driven tuning or architecture selection",
            "TEST ACCESS: NO",
        ]
    )
    (out / "README.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )

    write_sha_manifest(out)

    print("=== P1 TRANSFORMER CANARY PREFLIGHT + FREEZE ===")
    print("STATUS: PASS")
    print(
        f"A params={architecture_choice['A_REFERENCE']['temporal_encoder_parameter_count']}"
    )
    print(
        f"C params={control_spec['parameter_count']} "
        f"(hidden={control_spec['hidden_dim']}, "
        f"layers={control_spec['num_hidden_layers']})"
    )
    print(f"T params={transformer_params}")
    print(
        "C/T relative mismatch="
        f"{control_spec['relative_parameter_difference']:.6f}"
    )
    print("Transformer causal future leakage: EXACT ZERO")
    print(f"FROZEN CONTRACT: {out / 'FROZEN_CANARY_CONTRACT.json'}")
    print(f"contract_sha256: {contract_hash}")
    print("NEW SCIENTIFIC TRAINING EXECUTED: NO")
    print("TEST ACCESS: NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
