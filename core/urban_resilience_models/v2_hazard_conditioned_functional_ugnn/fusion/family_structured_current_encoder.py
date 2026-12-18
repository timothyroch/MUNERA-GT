"""Additive family-structured current-feature encoder for G2.2.

This module implements a projection-compatible replacement for only the
``static_state`` component of the frozen G2.2 node-state fusion stack.  It is
intentionally a subclass of :class:`ComponentProjection` so the existing
``ConcatProjectionFusion`` validation and fingerprint interfaces remain valid.

The encoder never reads files.  A validated :class:`FamilyEncoderSpec` is
constructed by the additive family factory from the sealed Stage 05e registry.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Any, Final, Mapping, Sequence

import torch
from torch import nn

from .component_projection import ComponentProjection

FAMILY_STRUCTURED_CURRENT_ENCODER_SCHEMA_VERSION: Final[str] = "1.0.0"
EXPECTED_REGISTRY_SEMANTIC_SHA256: Final[str] = (
    "2e2c8c56dc1bf43724202250579a0c7cc9fd4e142a9d12d126b7e96122905c73"
)
EXPECTED_TAXONOMY_SEMANTIC_SHA256: Final[str] = (
    "04535263cb41b02b963eb7ebf39cd4d617fe8e5b3cce79b62ce96c9df4fd8235"
)
EXPECTED_INPUT_DIM: Final[int] = 890
EXPECTED_OUTPUT_DIM: Final[int] = 64
EXPECTED_FAMILY_COUNT: Final[int] = 9
EXPECTED_CONCATENATED_DIM: Final[int] = 272
EXPECTED_PARAMETER_COUNT: Final[int] = 60473


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    )


def _canonical_hash(value: Any) -> str:
    return sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _tensor_fingerprint(tensors: Mapping[str, torch.Tensor]) -> str:
    digest = sha256()
    for name in sorted(tensors):
        tensor = tensors[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(_canonical_json(list(tensor.shape)).encode("utf-8"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _require_sha256(name: str, value: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 string.")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} is not hexadecimal.") from exc
    return value.lower()


def _assert_finite(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype.is_floating_point and not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains NaN or infinity.")


@dataclass(frozen=True, slots=True)
class FamilyDefinition:
    family_id: int
    family_name: str
    input_positions: tuple[int, ...]
    raw_positions: tuple[int, ...]
    indicator_positions: tuple[int, ...]
    embedding_dim: int
    description: str = ""

    def validate(self) -> None:
        if isinstance(self.family_id, bool) or not isinstance(self.family_id, int) or self.family_id < 0:
            raise ValueError("family_id must be a nonnegative integer.")
        if not isinstance(self.family_name, str) or not self.family_name.strip():
            raise ValueError("family_name must be non-empty.")
        if not self.family_name.replace("_", "").isalnum():
            raise ValueError(f"Unsafe family_name: {self.family_name!r}.")
        if isinstance(self.embedding_dim, bool) or not isinstance(self.embedding_dim, int) or self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if not self.raw_positions or not self.indicator_positions:
            raise ValueError(f"Family {self.family_name!r} must contain raw and indicator positions.")
        if len(self.raw_positions) != len(self.indicator_positions):
            raise ValueError(f"Family {self.family_name!r} raw/indicator counts differ.")
        expected = self.raw_positions + self.indicator_positions
        if self.input_positions != expected:
            raise ValueError(
                f"Family {self.family_name!r} input_positions must concatenate raw then indicator positions."
            )
        if len(set(self.input_positions)) != len(self.input_positions):
            raise ValueError(f"Family {self.family_name!r} contains duplicate channel positions.")
        if min(self.input_positions) < 0 or max(self.input_positions) >= EXPECTED_INPUT_DIM:
            raise ValueError(f"Family {self.family_name!r} contains an out-of-range channel.")

    @property
    def input_dim(self) -> int:
        return len(self.input_positions)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "family_id": self.family_id,
            "family_name": self.family_name,
            "input_positions": list(self.input_positions),
            "raw_positions": list(self.raw_positions),
            "indicator_positions": list(self.indicator_positions),
            "input_dim": self.input_dim,
            "embedding_dim": self.embedding_dim,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class FamilyEncoderSpec:
    families: tuple[FamilyDefinition, ...]
    registry_semantic_sha256: str
    taxonomy_semantic_sha256: str
    input_dim: int = EXPECTED_INPUT_DIM
    output_dim: int = EXPECTED_OUTPUT_DIM
    dropout: float = 0.0
    component_name: str = "static_state"
    schema_version: str = FAMILY_STRUCTURED_CURRENT_ENCODER_SCHEMA_VERSION

    def validate(self) -> None:
        _require_sha256("registry_semantic_sha256", self.registry_semantic_sha256)
        _require_sha256("taxonomy_semantic_sha256", self.taxonomy_semantic_sha256)
        if self.registry_semantic_sha256 != EXPECTED_REGISTRY_SEMANTIC_SHA256:
            raise ValueError("Unexpected Stage 05e registry semantic hash.")
        if self.taxonomy_semantic_sha256 != EXPECTED_TAXONOMY_SEMANTIC_SHA256:
            raise ValueError("Unexpected Stage 05e taxonomy semantic hash.")
        if self.input_dim != EXPECTED_INPUT_DIM or self.output_dim != EXPECTED_OUTPUT_DIM:
            raise ValueError("Family encoder must preserve the frozen 890 -> 64 boundary.")
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool):
            raise TypeError("dropout must be numeric.")
        if not math.isfinite(float(self.dropout)) or not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must lie in [0, 1).")
        if len(self.families) != EXPECTED_FAMILY_COUNT:
            raise ValueError(f"Expected {EXPECTED_FAMILY_COUNT} families.")
        ids = tuple(f.family_id for f in self.families)
        if ids != tuple(range(EXPECTED_FAMILY_COUNT)):
            raise ValueError("Families must be ordered by exact IDs 0 through 8.")
        names = tuple(f.family_name for f in self.families)
        if len(set(names)) != len(names):
            raise ValueError("Family names must be unique.")
        for family in self.families:
            family.validate()
        covered = tuple(position for family in self.families for position in family.input_positions)
        if len(covered) != EXPECTED_INPUT_DIM or set(covered) != set(range(EXPECTED_INPUT_DIM)):
            raise ValueError("Family registry must cover every model channel exactly once.")
        if len(set(covered)) != EXPECTED_INPUT_DIM:
            raise ValueError("Family registry contains duplicated model channels.")
        if sum(f.embedding_dim for f in self.families) != EXPECTED_CONCATENATED_DIM:
            raise ValueError("Family embedding dimensions must concatenate to 272.")

    @property
    def concatenated_dim(self) -> int:
        return sum(f.embedding_dim for f in self.families)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "component_name": self.component_name,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "dropout": float(self.dropout),
            "registry_semantic_sha256": self.registry_semantic_sha256,
            "taxonomy_semantic_sha256": self.taxonomy_semantic_sha256,
            "concatenated_dim": self.concatenated_dim,
            "families": [family.to_dict() for family in self.families],
        }

    def fingerprint(self) -> str:
        return _canonical_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class FamilyEncoderDiagnostics:
    family_pre_gate_embeddings: Mapping[str, torch.Tensor]
    family_gates: Mapping[str, torch.Tensor]
    family_post_gate_embeddings: Mapping[str, torch.Tensor]
    observed_fractions: Mapping[str, torch.Tensor]
    concatenated_family_state: torch.Tensor
    fused_current_representation: torch.Tensor

    def __post_init__(self) -> None:
        for field_name in (
            "family_pre_gate_embeddings",
            "family_gates",
            "family_post_gate_embeddings",
            "observed_fractions",
        ):
            mapping = getattr(self, field_name)
            object.__setattr__(self, field_name, MappingProxyType(dict(mapping)))


class _FamilyBlock(nn.Module):
    def __init__(self, input_dim: int, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.GELU(),
            nn.LayerNorm(self.embedding_dim),
            nn.Dropout(float(dropout)),
            nn.Linear(self.embedding_dim, self.embedding_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class FamilyStructuredCurrentEncoder(ComponentProjection):
    """Projection-compatible 890 -> 64 family encoder.

    The class deliberately inherits from ``ComponentProjection`` because the
    frozen concat-fusion stack performs an explicit compatibility type check.
    No monolithic ``Linear(890, 64)`` parameters are constructed.
    """

    def __init__(self, *, spec: FamilyEncoderSpec) -> None:
        nn.Module.__init__(self)
        spec.validate()
        self.spec = spec
        self.input_dim = spec.input_dim
        self.output_dim = spec.output_dim
        self.component_name = spec.component_name
        self.dropout = float(spec.dropout)

        self.family_encoders = nn.ModuleDict()
        self.family_gates = nn.ModuleDict()
        for family in spec.families:
            self.register_buffer(
                f"channel_indices__{family.family_name}",
                torch.tensor(family.input_positions, dtype=torch.int64),
                persistent=True,
            )
            self.register_buffer(
                f"indicator_indices__{family.family_name}",
                torch.tensor(family.indicator_positions, dtype=torch.int64),
                persistent=True,
            )
            self.family_encoders[family.family_name] = _FamilyBlock(
                family.input_dim, family.embedding_dim, self.dropout
            )
            gate = nn.Linear(family.embedding_dim, 1)
            nn.init.normal_(gate.weight, mean=0.0, std=0.02)
            nn.init.zeros_(gate.bias)
            self.family_gates[family.family_name] = gate

        self.fusion_projection = nn.Sequential(
            nn.Linear(spec.concatenated_dim, spec.output_dim),
            nn.LayerNorm(spec.output_dim),
        )
        observed = sum(parameter.numel() for parameter in self.parameters())
        if observed != EXPECTED_PARAMETER_COUNT:
            raise RuntimeError(
                f"Family encoder parameter count changed: observed={observed}, "
                f"expected={EXPECTED_PARAMETER_COUNT}."
            )

    @property
    def device(self) -> torch.device:
        return self.fusion_projection[0].weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.fusion_projection[0].weight.dtype

    def _validate_input(self, values: torch.Tensor) -> None:
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"{self.component_name} values must be a tensor.")
        if values.ndim != 2:
            raise ValueError(f"{self.component_name} values must have shape [items, 890].")
        if int(values.shape[1]) != self.input_dim:
            raise ValueError(
                f"{self.component_name} width {int(values.shape[1])} differs from {self.input_dim}."
            )
        if not values.dtype.is_floating_point:
            raise ValueError(f"{self.component_name} values must be floating point.")
        if values.device != self.device:
            raise ValueError(f"{self.component_name} values and encoder must share one device.")
        _assert_finite(f"{self.component_name} values", values)

    def _forward_impl(
        self, values: torch.Tensor, *, diagnostics: bool
    ) -> tuple[torch.Tensor, FamilyEncoderDiagnostics | None]:
        self._validate_input(values)
        values = values.to(dtype=self.dtype)
        pre_gate: dict[str, torch.Tensor] = {}
        gates: dict[str, torch.Tensor] = {}
        post_gate: dict[str, torch.Tensor] = {}
        observed: dict[str, torch.Tensor] = {}
        ordered_post: list[torch.Tensor] = []

        for family in self.spec.families:
            name = family.family_name
            indices = getattr(self, f"channel_indices__{name}")
            indicator_indices = getattr(self, f"indicator_indices__{name}")
            family_values = values.index_select(1, indices)
            embedding = self.family_encoders[name](family_values)
            gate = torch.sigmoid(self.family_gates[name](embedding))
            gated = gate * embedding
            ordered_post.append(gated)
            if diagnostics:
                pre_gate[name] = embedding
                gates[name] = gate
                post_gate[name] = gated
                observed[name] = values.index_select(1, indicator_indices).mean(dim=1, keepdim=True)

        concatenated = torch.cat(ordered_post, dim=1)
        if tuple(concatenated.shape) != (int(values.shape[0]), EXPECTED_CONCATENATED_DIM):
            raise RuntimeError("Concatenated family state violates the 272-dimensional contract.")
        fused = self.fusion_projection(concatenated)
        if tuple(fused.shape) != (int(values.shape[0]), self.output_dim):
            raise RuntimeError("Fused current representation violates the 64-dimensional contract.")
        _assert_finite("fused current representation", fused)

        if not diagnostics:
            return fused, None
        return fused, FamilyEncoderDiagnostics(
            family_pre_gate_embeddings=pre_gate,
            family_gates=gates,
            family_post_gate_embeddings=post_gate,
            observed_fractions=observed,
            concatenated_family_state=concatenated,
            fused_current_representation=fused,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        fused, _ = self._forward_impl(values, diagnostics=False)
        return fused

    def forward_with_diagnostics(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, FamilyEncoderDiagnostics]:
        fused, diagnostics = self._forward_impl(values, diagnostics=True)
        assert diagnostics is not None
        return fused, diagnostics

    def family_gradient_norms(self) -> Mapping[str, float]:
        norms: dict[str, float] = {}
        for family in self.spec.families:
            name = family.family_name
            tensors = list(self.family_encoders[name].parameters()) + list(self.family_gates[name].parameters())
            squared = 0.0
            observed = False
            for parameter in tensors:
                if parameter.grad is None:
                    continue
                observed = True
                _assert_finite(f"gradient for {name}", parameter.grad)
                squared += float(parameter.grad.detach().pow(2).sum().item())
            norms[name] = math.sqrt(squared) if observed else 0.0
        return MappingProxyType(norms)

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "schema_version": FAMILY_STRUCTURED_CURRENT_ENCODER_SCHEMA_VERSION,
            "architecture": "family_structured_current_encoder",
            "component_name": self.component_name,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "dropout": self.dropout,
            "registry_semantic_sha256": self.spec.registry_semantic_sha256,
            "taxonomy_semantic_sha256": self.spec.taxonomy_semantic_sha256,
            "spec_fingerprint": self.spec.fingerprint(),
            "gate_initialization": {"weight": "normal_std_0.02", "bias": 0.0},
            "families": [family.to_dict() for family in self.spec.families],
            "family_block": ["linear", "gelu", "layer_norm", "dropout", "linear"],
            "gate": ["linear_to_scalar", "sigmoid", "multiply_embedding"],
            "concatenated_dim": self.spec.concatenated_dim,
            "fusion_projection": ["linear_272_to_64", "layer_norm_64"],
            "parameter_count": sum(parameter.numel() for parameter in self.parameters()),
        }

    def architecture_fingerprint(self) -> str:
        return _canonical_hash(self.architecture_dict())

    def parameter_fingerprint(self) -> str:
        return _tensor_fingerprint({name: tensor for name, tensor in self.state_dict().items()})

    def assert_finite_parameters(self) -> None:
        for name, tensor in self.state_dict().items():
            _assert_finite(f"FamilyStructuredCurrentEncoder tensor {name!r}", tensor)

    def extra_repr(self) -> str:
        return (
            f"component_name={self.component_name!r}, input_dim={self.input_dim}, "
            f"output_dim={self.output_dim}, families={len(self.spec.families)}, "
            f"concatenated_dim={self.spec.concatenated_dim}, dropout={self.dropout}"
        )


__all__ = (
    "EXPECTED_CONCATENATED_DIM",
    "EXPECTED_FAMILY_COUNT",
    "EXPECTED_INPUT_DIM",
    "EXPECTED_OUTPUT_DIM",
    "EXPECTED_PARAMETER_COUNT",
    "EXPECTED_REGISTRY_SEMANTIC_SHA256",
    "EXPECTED_TAXONOMY_SEMANTIC_SHA256",
    "FAMILY_STRUCTURED_CURRENT_ENCODER_SCHEMA_VERSION",
    "FamilyDefinition",
    "FamilyEncoderDiagnostics",
    "FamilyEncoderSpec",
    "FamilyStructuredCurrentEncoder",
)
