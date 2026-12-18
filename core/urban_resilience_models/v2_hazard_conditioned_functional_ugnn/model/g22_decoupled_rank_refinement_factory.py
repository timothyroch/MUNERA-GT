"""Frozen architecture identity and construction for Stage 05n."""
from __future__ import annotations

from hashlib import sha256
import json
from typing import Any

import torch

from ..rank_correction.decoupled_rank_refinement import (
    DecoupledRankRefinementSpec,
    DecoupledRankRefinementSpecialist,
)

SOURCE_STAGE05L_CHECKPOINT_SHA256 = "8616a5f683f6cc2f9b1fe9f6684528ed777c4290428ed27d6fafb82fad74ca76"
SOURCE_STAGE05M_CALIBRATOR_SHA256 = "c3635eec3863a8dcb8345b7482071f581a9edd456f852669a6f71d82ce61fec1"
SOURCE_STAGE05L_PROTOCOL_SHA256 = "a27823df842506b551721026e027dd05e9015e2fea5c7e9fe13d8bfa09c936ce"
SOURCE_STAGE05M_PROTOCOL_SHA256 = "acd8c3b9379267edaacc13ac4dc3d588275dc78645a3d6dfd592d2006b6ff02f"
SOURCE_RANK_ARCHITECTURE_SHA256 = "edf78f8c934eeb2d0fdd35d13fc1e4dd9c7dd19dd889bdf2524d73a90b81a9e6"

PAIR_MEMORY_CONFIG = {
    "max_within_month_pairs": 4096,
    "max_cross_month_pairs": 8192,
    "max_high_risk_pairs": 4096,
    "high_risk_quantile": 0.90,
    "minimum_target_separation": 0.0,
}
OBJECTIVE_CONFIG = {
    "pairwise": 1.0,
    "global_rank_correlation": 0.75,
    "within_month_rank_correlation": 0.50,
    "correction_l2": 0.02,
    "pairwise_temperature": 0.15,
}
TRAINING_CONFIG = {
    "epochs": list(range(15)),
    "optimizer_steps_per_epoch": 8,
    "specialist_learning_rate": 3.0e-4,
    "weight_decay": 1.0e-4,
    "gradient_clip_norm": 1.0,
    "source_model_frozen": True,
    "calibrator_fit_split": "train",
    "validation_target_used_for_fit": False,
}


def _canonical_hash(value: Any) -> str:
    return sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False, default=str,
    ).encode("utf-8")).hexdigest()


def architecture_identity(specialist: DecoupledRankRefinementSpecialist) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "architecture": "stage05n_decoupled_global_rank_then_calibrate",
        "source_stage05l_checkpoint_sha256": SOURCE_STAGE05L_CHECKPOINT_SHA256,
        "source_stage05m_calibrator_sha256": SOURCE_STAGE05M_CALIBRATOR_SHA256,
        "source_stage05l_protocol_sha256": SOURCE_STAGE05L_PROTOCOL_SHA256,
        "source_stage05m_protocol_sha256": SOURCE_STAGE05M_PROTOCOL_SHA256,
        "source_rank_architecture_sha256": SOURCE_RANK_ARCHITECTURE_SHA256,
        "specialist": specialist.architecture_dict(),
        "pair_memory_config": dict(PAIR_MEMORY_CONFIG),
        "objective_config": dict(OBJECTIVE_CONFIG),
        "training_config": dict(TRAINING_CONFIG),
    }


def architecture_sha256(specialist: DecoupledRankRefinementSpecialist) -> str:
    return _canonical_hash(architecture_identity(specialist))


def build_decoupled_rank_refinement_specialist(
    *,
    device: torch.device,
    dtype: torch.dtype,
    random_seed: int = 42,
    spec: DecoupledRankRefinementSpec | None = None,
) -> tuple[DecoupledRankRefinementSpecialist, str]:
    devices: list[int] = []
    if device.type == "cuda":
        devices = [device.index or torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(int(random_seed) + 50031)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(random_seed) + 50031)
        specialist = DecoupledRankRefinementSpecialist(spec).to(device=device, dtype=dtype)
    return specialist, architecture_sha256(specialist)
