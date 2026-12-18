"""Additive G2.2 family-structured current-encoder runtime factory.

The frozen control factory is called first.  Only after the complete control
runtime has been initialized is its ``static_state`` projection replaced in the
treatment bundle.  This preserves identical initialization for every shared
downstream parameter while leaving the control factory and source files
unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch import nn

from ..fusion.component_projection import ComponentProjection
from ..fusion.family_structured_current_encoder import (
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_REGISTRY_SEMANTIC_SHA256,
    EXPECTED_TAXONOMY_SEMANTIC_SHA256,
    FamilyDefinition,
    FamilyEncoderSpec,
    FamilyStructuredCurrentEncoder,
)
from .g22_architecture_factory import (
    G22FirstExperimentArchitectureConfig,
    build_g22_first_experiment_runtime,
)

CONTROL_ARCHITECTURE_SHA256 = "9a8a5b510323ed1d3d72d2c798ddbbece72c8f1a5112f920a40c50dcf1105f19"
CONTROL_STATIC_PROJECTION_ARCHITECTURE_SHA256 = "6527511cb0f17e93488cd68d1a2650e0e0108e50dc2cdd0993409acbb06c5a07"
STATIC_ENCODER_MODULE_PATH = (
    "complete_model.base_model.node_state_pipeline.node_state_fusion."
    "fusion_algorithm.component_projections.static_state"
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str)


def _canonical_hash(value: Any) -> str:
    return sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_manifest(root: Path) -> None:
    manifest = root / "SHA256_MANIFEST.txt"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing SHA256_MANIFEST.txt: {root}")
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected, relative = line.split(None, 1)
        relative = relative.lstrip("* ")
        path = root / relative
        if not path.is_file() or _sha256_file(path) != expected:
            raise RuntimeError(f"Stage 05e manifest verification failed for {relative}.")


def load_family_encoder_spec(
    registry_root: Path,
    *,
    dropout: float = 0.0,
) -> FamilyEncoderSpec:
    registry_root = Path(registry_root).resolve()
    _verify_manifest(registry_root)
    audit = json.loads((registry_root / "stage05e_family_registry_freeze_audit.json").read_text(encoding="utf-8"))
    contract = json.loads((registry_root / "family_channel_contract.json").read_text(encoding="utf-8"))
    capacity = json.loads((registry_root / "family_capacity_recommendation.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("ready_for_family_encoder_implementation") is not True:
        raise RuntimeError("Stage 05e registry is not implementation-ready.")
    registry_hash = str(audit.get("registry_semantic_sha256"))
    taxonomy_hash = str(audit.get("taxonomy_semantic_sha256"))
    if registry_hash != EXPECTED_REGISTRY_SEMANTIC_SHA256:
        raise RuntimeError("Stage 05e registry identity changed.")
    if taxonomy_hash != EXPECTED_TAXONOMY_SEMANTIC_SHA256:
        raise RuntimeError("Stage 05e taxonomy identity changed.")

    recommended: dict[str, int] = {}
    for row in capacity.get("families", capacity.get("family_recommendations", [])):
        if isinstance(row, Mapping):
            name = str(row.get("family_name"))
            dim = row.get("recommended_embedding_dim", row.get("embedding_dim"))
            if name and dim is not None:
                recommended[name] = int(dim)
    if not recommended:
        for name, row in contract["families"].items():
            recommended[name] = int(row["recommended_embedding_dim"])

    families: list[FamilyDefinition] = []
    for name, row in sorted(contract["families"].items(), key=lambda item: int(item[1]["family_id"])):
        families.append(FamilyDefinition(
            family_id=int(row["family_id"]),
            family_name=str(name),
            input_positions=tuple(int(v) for v in row["input_model_channel_positions"]),
            raw_positions=tuple(int(v) for v in row["raw_model_channel_positions"]),
            indicator_positions=tuple(int(v) for v in row["indicator_model_channel_positions"]),
            embedding_dim=int(recommended[name]),
            description=str(row.get("description", "")),
        ))
    spec = FamilyEncoderSpec(
        families=tuple(families),
        registry_semantic_sha256=registry_hash,
        taxonomy_semantic_sha256=taxonomy_hash,
        dropout=float(dropout),
    )
    spec.validate()
    return spec


def _family_seed(random_seed: int, spec: FamilyEncoderSpec) -> int:
    material = f"stage05g|{int(random_seed)}|{spec.fingerprint()}".encode("utf-8")
    return int.from_bytes(sha256(material).digest()[:8], "big") % (2**63 - 1)


def _construct_without_advancing_outer_rng(
    *, spec: FamilyEncoderSpec, random_seed: int, device: torch.device, dtype: torch.dtype
) -> tuple[FamilyStructuredCurrentEncoder, int]:
    seed = _family_seed(random_seed, spec)
    devices: list[int] = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        encoder = FamilyStructuredCurrentEncoder(spec=spec).to(device=device, dtype=dtype)
    return encoder, seed


def replace_static_state_projection(
    complete_model: nn.Module,
    encoder: FamilyStructuredCurrentEncoder,
) -> ComponentProjection:
    fusion = complete_model.base_model.node_state_pipeline.node_state_fusion.fusion_algorithm
    current = fusion.component_projections["static_state"]
    if not isinstance(current, ComponentProjection):
        raise TypeError("Frozen static_state projection is not a ComponentProjection.")
    if current.input_dim != encoder.input_dim or current.output_dim != encoder.output_dim:
        raise ValueError("Family encoder does not preserve the frozen static-state boundary.")
    fusion.component_projections["static_state"] = encoder
    if fusion.component_projections["static_state"] is not encoder:
        raise RuntimeError("Family encoder replacement did not register.")
    return current


@dataclass(slots=True)
class G22FamilyEncoderRuntimeBundle:
    hazard_embedding: nn.Module
    hazard_query_encoder: nn.Module
    complete_model: nn.Module
    config: G22FirstExperimentArchitectureConfig
    family_encoder_spec: FamilyEncoderSpec
    family_encoder_initialization_seed: int
    treatment_architecture_sha256: str

    def state_modules(self) -> dict[str, nn.Module]:
        return {
            "hazard_embedding": self.hazard_embedding,
            "hazard_query_encoder": self.hazard_query_encoder,
            "complete_model": self.complete_model,
        }

    def parameters(self) -> Iterable[nn.Parameter]:
        seen: set[int] = set()
        for module in self.state_modules().values():
            for parameter in module.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield parameter

    def train(self, mode: bool = True) -> "G22FamilyEncoderRuntimeBundle":
        for module in self.state_modules().values():
            module.train(mode)
        return self

    @property
    def family_encoder(self) -> FamilyStructuredCurrentEncoder:
        encoder = (
            self.complete_model.base_model.node_state_pipeline.node_state_fusion
            .fusion_algorithm.component_projections["static_state"]
        )
        if not isinstance(encoder, FamilyStructuredCurrentEncoder):
            raise RuntimeError("Treatment bundle no longer contains the family encoder.")
        return encoder




def family_treatment_architecture_identity(
    encoder: FamilyStructuredCurrentEncoder,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "control_architecture_sha256": CONTROL_ARCHITECTURE_SHA256,
        "replacement_module_path": STATIC_ENCODER_MODULE_PATH,
        "replaced_control_projection_architecture_sha256": (
            CONTROL_STATIC_PROJECTION_ARCHITECTURE_SHA256
        ),
        "family_encoder_architecture": encoder.architecture_dict(),
    }


def family_treatment_architecture_sha256(
    encoder: FamilyStructuredCurrentEncoder,
) -> str:
    return _canonical_hash(family_treatment_architecture_identity(encoder))


def build_g22_family_structured_experiment_runtime(
    *,
    config: G22FirstExperimentArchitectureConfig,
    source_inputs: Any,
    history_feature_names: tuple[str, ...],
    history_mean: torch.Tensor,
    history_std: torch.Tensor,
    random_seed: int,
    device: torch.device,
    dtype: torch.dtype,
    hazard_embedding: nn.Module,
    hazard_query_encoder: nn.Module,
    registry_root: Path,
    family_dropout: float = 0.0,
) -> G22FamilyEncoderRuntimeBundle:
    """Build the frozen control runtime and additively replace static_state."""
    control = build_g22_first_experiment_runtime(
        config=config,
        source_inputs=source_inputs,
        history_feature_names=history_feature_names,
        history_mean=history_mean,
        history_std=history_std,
        random_seed=random_seed,
        device=device,
        dtype=dtype,
        hazard_embedding=hazard_embedding,
        hazard_query_encoder=hazard_query_encoder,
    )
    spec = load_family_encoder_spec(registry_root, dropout=family_dropout)
    encoder, family_seed = _construct_without_advancing_outer_rng(
        spec=spec, random_seed=random_seed, device=torch.device(device), dtype=dtype
    )
    replaced = replace_static_state_projection(control.complete_model, encoder)
    if sum(p.numel() for p in encoder.parameters()) != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("Treatment parameter count differs from the frozen Stage 05f budget.")

    replaced_hash = replaced.architecture_fingerprint()
    if replaced_hash != CONTROL_STATIC_PROJECTION_ARCHITECTURE_SHA256:
        raise RuntimeError(
            "Frozen control static-state projection architecture changed: "
            f"observed={replaced_hash}, "
            f"expected={CONTROL_STATIC_PROJECTION_ARCHITECTURE_SHA256}."
        )
    treatment_hash = family_treatment_architecture_sha256(encoder)
    bundle = G22FamilyEncoderRuntimeBundle(
        hazard_embedding=control.hazard_embedding,
        hazard_query_encoder=control.hazard_query_encoder,
        complete_model=control.complete_model,
        config=control.config,
        family_encoder_spec=spec,
        family_encoder_initialization_seed=family_seed,
        treatment_architecture_sha256=treatment_hash,
    )
    bundle.train(True)
    return bundle


__all__ = (
    "CONTROL_ARCHITECTURE_SHA256",
    "CONTROL_STATIC_PROJECTION_ARCHITECTURE_SHA256",
    "G22FamilyEncoderRuntimeBundle",
    "STATIC_ENCODER_MODULE_PATH",
    "build_g22_family_structured_experiment_runtime",
    "family_treatment_architecture_identity",
    "family_treatment_architecture_sha256",
    "load_family_encoder_spec",
    "replace_static_state_projection",
)
