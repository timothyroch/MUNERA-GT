"""Zero-output residual family adapter for the G2.2 current-state projection.

This module is additive.  It preserves a mature monolithic ``ComponentProjection``
as an anchor and adds a Stage-05g family-structured correction:

    current_state = anchor_projection(current_features)
                    + residual_family_encoder(current_features)

The family encoder's final affine projection is initialized exactly to zero, so
construction is prediction-identical to the anchor.  The zero output layer gets
gradients on the first backward pass; upstream family blocks begin receiving
gradients after the output layer has moved away from zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Any, Final, Mapping

import torch
from torch import nn

from .component_projection import ComponentProjection
from .family_structured_current_encoder import (
    FamilyEncoderDiagnostics,
    FamilyEncoderSpec,
    FamilyStructuredCurrentEncoder,
)

RESIDUAL_FAMILY_ADAPTER_SCHEMA_VERSION: Final[str] = "1.0.0"
EXPECTED_INPUT_DIM: Final[int] = 890
EXPECTED_OUTPUT_DIM: Final[int] = 64


def _canonical_hash(value: Any) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _assert_finite(name: str, value: torch.Tensor) -> None:
    if value.dtype.is_floating_point and not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} contains NaN or infinity.")


@dataclass(frozen=True, slots=True)
class ResidualFamilyDiagnostics:
    anchor_representation: torch.Tensor
    residual_representation: torch.Tensor
    combined_representation: torch.Tensor
    family: FamilyEncoderDiagnostics
    residual_enabled: bool


class ResidualFamilyCurrentEncoder(ComponentProjection):
    """Projection-compatible monolithic anchor plus family residual branch."""

    def __init__(
        self,
        *,
        anchor_projection: ComponentProjection,
        family_spec: FamilyEncoderSpec,
        residual_enabled: bool = True,
        freeze_anchor: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        if not isinstance(anchor_projection, ComponentProjection):
            raise TypeError("anchor_projection must be a ComponentProjection.")
        family_spec.validate()
        if anchor_projection.input_dim != EXPECTED_INPUT_DIM:
            raise ValueError("Anchor input width must remain 890.")
        if anchor_projection.output_dim != EXPECTED_OUTPUT_DIM:
            raise ValueError("Anchor output width must remain 64.")
        if family_spec.input_dim != EXPECTED_INPUT_DIM or family_spec.output_dim != EXPECTED_OUTPUT_DIM:
            raise ValueError("Family branch must preserve the 890 -> 64 boundary.")

        self.input_dim = EXPECTED_INPUT_DIM
        self.output_dim = EXPECTED_OUTPUT_DIM
        self.component_name = "static_state"
        self.anchor_projection = anchor_projection
        self.family_spec = family_spec
        self.residual_encoder = FamilyStructuredCurrentEncoder(spec=family_spec)
        self._residual_enabled = bool(residual_enabled)
        self._freeze_anchor = bool(freeze_anchor)
        self.zero_residual_output_projection()
        self.set_anchor_trainable(not freeze_anchor)

    @property
    def device(self) -> torch.device:
        return self.anchor_projection.device

    @property
    def dtype(self) -> torch.dtype:
        return self.anchor_projection.dtype

    @property
    def residual_enabled(self) -> bool:
        return self._residual_enabled

    @property
    def anchor_frozen(self) -> bool:
        return not any(parameter.requires_grad for parameter in self.anchor_projection.parameters())

    def set_residual_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be Boolean.")
        self._residual_enabled = enabled

    def set_anchor_trainable(self, trainable: bool) -> None:
        if not isinstance(trainable, bool):
            raise TypeError("trainable must be Boolean.")
        for parameter in self.anchor_projection.parameters():
            parameter.requires_grad_(trainable)
        self._freeze_anchor = not trainable

    def set_residual_trainable(self, trainable: bool) -> None:
        if not isinstance(trainable, bool):
            raise TypeError("trainable must be Boolean.")
        for parameter in self.residual_encoder.parameters():
            parameter.requires_grad_(trainable)

    def zero_residual_output_projection(self) -> None:
        projection = self.residual_encoder.fusion_projection
        linear = projection[0]
        normalization = projection[1]
        if not isinstance(linear, nn.Linear) or not isinstance(normalization, nn.LayerNorm):
            raise RuntimeError("Stage 05g family fusion projection contract changed.")
        with torch.no_grad():
            linear.weight.zero_()
            linear.bias.zero_()
            normalization.weight.fill_(1.0)
            normalization.bias.zero_()

    def residual_output_is_exact_zero(self) -> bool:
        projection = self.residual_encoder.fusion_projection
        linear = projection[0]
        normalization = projection[1]
        tensors = (linear.weight, linear.bias, normalization.bias)
        return all(bool(torch.count_nonzero(tensor.detach()).item() == 0) for tensor in tensors)

    def _validate_input(self, values: torch.Tensor) -> None:
        if not isinstance(values, torch.Tensor):
            raise TypeError("static_state values must be a tensor.")
        if values.ndim != 2 or int(values.shape[1]) != self.input_dim:
            raise ValueError("static_state values must have shape [items, 890].")
        if not values.dtype.is_floating_point:
            raise ValueError("static_state values must be floating point.")
        if values.device != self.device:
            raise ValueError("static_state values and adapter must share one device.")
        _assert_finite("static_state values", values)

    def anchor_output(self, values: torch.Tensor) -> torch.Tensor:
        self._validate_input(values)
        output = self.anchor_projection(values)
        _assert_finite("anchor current representation", output)
        return output

    def residual_output(self, values: torch.Tensor) -> torch.Tensor:
        self._validate_input(values)
        output = self.residual_encoder(values)
        _assert_finite("residual family representation", output)
        return output

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        anchor = self.anchor_output(values)
        if not self._residual_enabled:
            return anchor
        residual = self.residual_output(values)
        combined = anchor + residual
        _assert_finite("combined current representation", combined)
        return combined

    def forward_with_diagnostics(
        self,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, ResidualFamilyDiagnostics]:
        anchor = self.anchor_output(values)
        residual, family_diagnostics = self.residual_encoder.forward_with_diagnostics(values)
        combined = anchor + residual if self._residual_enabled else anchor
        _assert_finite("combined current representation", combined)
        return combined, ResidualFamilyDiagnostics(
            anchor_representation=anchor,
            residual_representation=residual,
            combined_representation=combined,
            family=family_diagnostics,
            residual_enabled=self._residual_enabled,
        )

    def residual_gradient_norms(self) -> Mapping[str, float]:
        norms = dict(self.residual_encoder.family_gradient_norms())
        linear = self.residual_encoder.fusion_projection[0]
        normalization = self.residual_encoder.fusion_projection[1]
        for name, module in (
            ("residual_output_linear", linear),
            ("residual_output_layer_norm", normalization),
        ):
            squared = 0.0
            observed = False
            for parameter in module.parameters():
                if parameter.grad is None:
                    continue
                observed = True
                _assert_finite(f"gradient for {name}", parameter.grad)
                squared += float(parameter.grad.detach().pow(2).sum().item())
            norms[name] = math.sqrt(squared) if observed else 0.0
        return MappingProxyType(norms)

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RESIDUAL_FAMILY_ADAPTER_SCHEMA_VERSION,
            "architecture": "zero_output_residual_family_current_encoder",
            "formula": "anchor_projection(x) + residual_family_encoder(x)",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "anchor_architecture": self.anchor_projection.architecture_dict(),
            "family_architecture": self.residual_encoder.architecture_dict(),
            "zero_output_initialization": {
                "family_fusion_linear_weight": 0.0,
                "family_fusion_linear_bias": 0.0,
                "family_fusion_layer_norm_weight": 1.0,
                "family_fusion_layer_norm_bias": 0.0,
            },
            "runtime_residual_enable_is_not_architecture_identity": True,
        }

    def architecture_fingerprint(self) -> str:
        return _canonical_hash(self.architecture_dict())

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, output_dim={self.output_dim}, "
            f"residual_enabled={self.residual_enabled}, anchor_frozen={self.anchor_frozen}"
        )


__all__ = (
    "RESIDUAL_FAMILY_ADAPTER_SCHEMA_VERSION",
    "ResidualFamilyCurrentEncoder",
    "ResidualFamilyDiagnostics",
)
