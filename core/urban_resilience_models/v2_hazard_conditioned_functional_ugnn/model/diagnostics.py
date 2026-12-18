"""
Detached diagnostics for completed Phase 12 model runs.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                diagnostics.py

Diagnostic boundary
-------------------
Diagnostics consume one already completed ``CompleteModelRun``:

    CompleteModelRun
        -> detached tensor summaries
        -> stage-transition summaries
        -> per-target prediction summaries
        -> immutable tensor-free report

No numerical model stage is rerun. The module never invokes:

- urban-memory encoding;
- hazard-queried retrieval;
- node-state fusion;
- functional message passing;
- readout prediction;
- loss calculation;
- uncertainty estimation.

Memory and gradient discipline
------------------------------
Every tensor statistic is computed from a detached CPU ``float64`` copy.
Reports retain no tensors, modules, parameters, buffers, or autograd graph
references. Reports are frozen and JSON-compatible.

Diagnostic scope
----------------
The report summarizes:

- complete graph, history, hazard-query, memory, fusion, message-passing, and
  prediction tensor scales;
- current-state-to-fusion and fusion-to-message-passing transitions;
- disabled versus enabled message-passing execution;
- optional functional-stack retention and trace coverage;
- per-target prediction distribution summaries;
- zero-history row counts;
- stage and model fingerprints;
- configurable descriptive alerts.

Boundary
-------------------
These diagnostics describe software execution and numerical behavior. They are
not evidence of:

- causal influence;
- explanation faithfulness;
- calibrated uncertainty;
- mechanistic identifiability;
- counterfactual validity;
- out-of-distribution robustness;
- data sufficiency or absence of leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace as dataclass_replace
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Any, Final, Mapping, Self

import torch

from .schemas import (
    CompleteModelRun,
    MessagePassingExecutionPath,
)


# =============================================================================
# Public identity and frozen policies
# =============================================================================


MODEL_DIAGNOSTICS_IMPLEMENTATION_VERSION: Final[str] = "0.1"

MODEL_DIAGNOSTIC_THRESHOLDS_SCHEMA_VERSION: Final[str] = "0.1"

MODEL_TENSOR_DIAGNOSTIC_SCHEMA_VERSION: Final[str] = "0.1"

MODEL_TRANSITION_DIAGNOSTIC_SCHEMA_VERSION: Final[str] = "0.1"

MODEL_TARGET_DIAGNOSTIC_SCHEMA_VERSION: Final[str] = "0.1"

COMPLETE_MODEL_DIAGNOSTIC_REPORT_SCHEMA_VERSION: Final[str] = "0.1"

COMPLETE_MODEL_RUN_WITH_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"

MODEL_DIAGNOSTICS_COMPLETED_RUN_POLICY: Final[str] = (
    "consume_completed_model_run_without_rerunning_any_model_stage"
)

MODEL_DIAGNOSTICS_TENSOR_POLICY: Final[str] = (
    "detached_cpu_float64_statistics_with_tensor_free_immutable_report"
)

MODEL_DIAGNOSTICS_TRANSITION_POLICY: Final[str] = (
    "descriptive_stage_scale_and_same_shape_update_statistics"
)

MODEL_DIAGNOSTICS_PREDICTION_POLICY: Final[str] = (
    "descriptive_per_target_distribution_statistics_without_calibration_claim"
)

MODEL_DIAGNOSTICS_MESSAGE_PASSING_POLICY: Final[str] = (
    "preserve_disabled_passthrough_or_report_existing_stack_coverage"
)

MODEL_DIAGNOSTICS_ALERT_POLICY: Final[str] = (
    "configurable_descriptive_labels_that_do_not_change_numerical_results"
)

MODEL_DIAGNOSTICS_AFFECT_NUMERICAL_RESULTS: Final[bool] = False

MODEL_DIAGNOSTICS_RETAIN_AUTOGRAD_REFERENCES: Final[bool] = False

MODEL_DIAGNOSTICS_RETURN_TENSORS: Final[bool] = False

MODEL_DIAGNOSTICS_ESTABLISH_CAUSALITY: Final[bool] = False

MODEL_DIAGNOSTICS_ESTABLISH_FAITHFULNESS: Final[bool] = False

MODEL_DIAGNOSTICS_ESTABLISH_CALIBRATION: Final[bool] = False

MODEL_DIAGNOSTICS_ESTABLISH_IDENTIFIABILITY: Final[bool] = False

MODEL_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "numerical_and_structural_model_diagnostics_not_causal_explanation_or_"
    "calibrated_uncertainty"
)


# =============================================================================
# Canonical diagnostic names and alerts
# =============================================================================


MODEL_DIAGNOSTIC_TENSOR_CURRENT_STATE: Final[str] = (
    "current_node_representation"
)

MODEL_DIAGNOSTIC_TENSOR_HISTORY: Final[str] = (
    "historical_sequence"
)

MODEL_DIAGNOSTIC_TENSOR_HAZARD_QUERY: Final[str] = (
    "hazard_query"
)

MODEL_DIAGNOSTIC_TENSOR_GENERIC_MEMORY: Final[str] = (
    "generic_memory"
)

MODEL_DIAGNOSTIC_TENSOR_HAZARD_MEMORY: Final[str] = (
    "hazard_queried_memory"
)

MODEL_DIAGNOSTIC_TENSOR_FUSED_STATE: Final[str] = (
    "fused_node_state"
)

MODEL_DIAGNOSTIC_TENSOR_FINAL_STATE: Final[str] = (
    "final_node_state"
)

MODEL_DIAGNOSTIC_TENSOR_PREDICTION_MEAN: Final[str] = (
    "prediction_mean"
)

MODEL_DIAGNOSTIC_TENSOR_COUNT_RATE: Final[str] = (
    "count_rate"
)

MODEL_DIAGNOSTIC_TENSOR_RANKING_SCORE: Final[str] = (
    "ranking_score"
)

MODEL_DIAGNOSTIC_TRANSITION_CURRENT_TO_FUSION: Final[str] = (
    "current_state_to_fused_state"
)

MODEL_DIAGNOSTIC_TRANSITION_FUSION_TO_MESSAGE_PASSING: Final[str] = (
    "fused_state_to_final_node_state"
)

MODEL_DIAGNOSTIC_TRANSITION_STATE_TO_PREDICTION: Final[str] = (
    "final_node_state_to_prediction"
)

MODEL_DIAGNOSTIC_ALERT_CURRENT_TO_FUSION_COLLAPSE: Final[str] = (
    "current_to_fusion_rms_collapse"
)

MODEL_DIAGNOSTIC_ALERT_CURRENT_TO_FUSION_EXPLOSION: Final[str] = (
    "current_to_fusion_rms_explosion"
)

MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_COLLAPSE: Final[str] = (
    "message_passing_state_rms_collapse"
)

MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_EXPLOSION: Final[str] = (
    "message_passing_state_rms_explosion"
)

MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_UPDATE_TINY: Final[str] = (
    "message_passing_update_ratio_tiny"
)

MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_UPDATE_LARGE: Final[str] = (
    "message_passing_update_ratio_large"
)

MODEL_DIAGNOSTIC_ALERT_DISABLED_PASSTHROUGH_IDENTITY_LOST: Final[str] = (
    "disabled_message_passing_passthrough_identity_lost"
)

MODEL_DIAGNOSTIC_ALERT_PREDICTION_SCALE_LARGE: Final[str] = (
    "prediction_to_state_rms_ratio_large"
)

MODEL_DIAGNOSTIC_ALERT_PREDICTION_TARGET_NEAR_CONSTANT: Final[str] = (
    "prediction_target_near_constant"
)

MODEL_DIAGNOSTIC_ALERT_ZERO_HISTORY_ROWS_PRESENT: Final[str] = (
    "zero_history_rows_present"
)

MODEL_DIAGNOSTIC_ALERT_INCOMPLETE_STACK_DEPTH_COVERAGE: Final[str] = (
    "incomplete_stack_depth_diagnostic_coverage"
)

CANONICAL_MODEL_DIAGNOSTIC_TENSOR_NAMES: Final[
    tuple[str, ...]
] = (
    MODEL_DIAGNOSTIC_TENSOR_CURRENT_STATE,
    MODEL_DIAGNOSTIC_TENSOR_HISTORY,
    MODEL_DIAGNOSTIC_TENSOR_HAZARD_QUERY,
    MODEL_DIAGNOSTIC_TENSOR_GENERIC_MEMORY,
    MODEL_DIAGNOSTIC_TENSOR_HAZARD_MEMORY,
    MODEL_DIAGNOSTIC_TENSOR_FUSED_STATE,
    MODEL_DIAGNOSTIC_TENSOR_FINAL_STATE,
    MODEL_DIAGNOSTIC_TENSOR_PREDICTION_MEAN,
    MODEL_DIAGNOSTIC_TENSOR_COUNT_RATE,
    MODEL_DIAGNOSTIC_TENSOR_RANKING_SCORE,
)

CANONICAL_MODEL_DIAGNOSTIC_TRANSITION_NAMES: Final[
    tuple[str, ...]
] = (
    MODEL_DIAGNOSTIC_TRANSITION_CURRENT_TO_FUSION,
    MODEL_DIAGNOSTIC_TRANSITION_FUSION_TO_MESSAGE_PASSING,
    MODEL_DIAGNOSTIC_TRANSITION_STATE_TO_PREDICTION,
)

MODEL_DIAGNOSTIC_SCIENTIFIC_CLAIMS: Final[
    Mapping[str, bool]
] = MappingProxyType(
    {
        "descriptive_tensor_statistics": True,
        "descriptive_stage_transition_statistics": True,
        "descriptive_prediction_statistics": True,
        "descriptive_stack_coverage": True,
        "causal_attribution": False,
        "faithful_explanation": False,
        "calibrated_uncertainty": False,
        "counterfactual_validity": False,
        "mechanistic_identifiability": False,
        "data_sufficiency": False,
        "absence_of_leakage": False,
        "out_of_distribution_robustness": False,
    }
)


# =============================================================================
# Generic helpers
# =============================================================================


def _to_plain_json_value(
    value: Any,
) -> Any:
    if isinstance(
        value,
        Mapping,
    ):
        return {
            str(
                key
            ): _to_plain_json_value(
                child
            )
            for key, child in value.items()
        }

    if isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        return [
            _to_plain_json_value(
                child
            )
            for child in value
        ]

    return value


def _canonical_json(
    payload: Mapping[str, Any],
) -> str:
    return json.dumps(
        _to_plain_json_value(
            payload
        ),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(
    payload: Mapping[str, Any],
) -> str:
    return sha256(
        _canonical_json(
            payload
        ).encode(
            "utf-8"
        )
    ).hexdigest()


def _require_nonempty_string(
    name: str,
    value: str,
) -> None:
    if not isinstance(
        value,
        str,
    ):
        raise TypeError(
            f"{name} must be a string."
        )

    if not value.strip():
        raise ValueError(
            f"{name} must be a non-empty string."
        )


def _require_boolean(
    name: str,
    value: bool,
) -> None:
    if not isinstance(
        value,
        bool,
    ):
        raise TypeError(
            f"{name} must be Boolean."
        )


def _require_nonnegative_int(
    name: str,
    value: int,
) -> None:
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            int,
        )
    ):
        raise TypeError(
            f"{name} must be an integer."
        )

    if value < 0:
        raise ValueError(
            f"{name} must be nonnegative."
        )


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    _require_nonnegative_int(
        name,
        value,
    )

    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
        )


def _require_finite_float(
    name: str,
    value: float,
    *,
    nonnegative: bool = False,
    strictly_positive: bool = False,
    unit_interval: bool = False,
) -> None:
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            (
                int,
                float,
            ),
        )
    ):
        raise TypeError(
            f"{name} must be numeric."
        )

    converted = float(
        value
    )

    if not math.isfinite(
        converted
    ):
        raise ValueError(
            f"{name} must be finite."
        )

    if (
        nonnegative
        and converted < 0.0
    ):
        raise ValueError(
            f"{name} must be nonnegative."
        )

    if (
        strictly_positive
        and converted <= 0.0
    ):
        raise ValueError(
            f"{name} must be strictly positive."
        )

    if (
        unit_interval
        and not (
            0.0
            <= converted
            <= 1.0
        )
    ):
        raise ValueError(
            f"{name} must lie in [0, 1]."
        )


def _require_optional_finite_float(
    name: str,
    value: float | None,
    *,
    nonnegative: bool = False,
) -> None:
    if value is None:
        return

    _require_finite_float(
        name,
        value,
        nonnegative=nonnegative,
    )


def _require_string_tuple(
    name: str,
    values: tuple[str, ...],
) -> None:
    if not isinstance(
        values,
        tuple,
    ):
        raise TypeError(
            f"{name} must be a tuple."
        )

    for index, value in enumerate(
        values
    ):
        _require_nonempty_string(
            f"{name}[{index}]",
            value,
        )


def _require_int_tuple(
    name: str,
    values: tuple[int, ...],
) -> None:
    if not isinstance(
        values,
        tuple,
    ):
        raise TypeError(
            f"{name} must be a tuple."
        )

    for index, value in enumerate(
        values
    ):
        _require_nonnegative_int(
            f"{name}[{index}]",
            value,
        )


def _assert_tensor_free(
    value: Any,
    *,
    path: str,
) -> None:
    if isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{path} must not contain tensors."
        )

    if isinstance(
        value,
        torch.nn.Module,
    ):
        raise TypeError(
            f"{path} must not contain modules."
        )

    if value is None or isinstance(
        value,
        (
            str,
            bool,
            int,
            float,
        ),
    ):
        return

    if isinstance(
        value,
        Mapping,
    ):
        for key, child in value.items():
            if not isinstance(
                key,
                str,
            ):
                raise TypeError(
                    f"{path} mapping keys must be strings."
                )

            _assert_tensor_free(
                child,
                path=f"{path}.{key}",
            )
        return

    if isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        for index, child in enumerate(
            value
        ):
            _assert_tensor_free(
                child,
                path=f"{path}[{index}]",
            )
        return

    raise TypeError(
        f"{path} contains unsupported value type "
        f"{type(value).__name__!r}."
    )


def _freeze_tensor_free(
    value: Any,
    *,
    path: str,
) -> Any:
    _assert_tensor_free(
        value,
        path=path,
    )

    if isinstance(
        value,
        Mapping,
    ):
        return MappingProxyType(
            {
                key: _freeze_tensor_free(
                    child,
                    path=f"{path}.{key}",
                )
                for key, child in value.items()
            }
        )

    if isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        return tuple(
            _freeze_tensor_free(
                child,
                path=f"{path}[{index}]",
            )
            for index, child in enumerate(
                value
            )
        )

    return value


def _tensor_as_cpu_float64(
    value: torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    if not isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{name} must be a tensor."
        )

    if not value.dtype.is_floating_point:
        raise ValueError(
            f"{name} must use a floating-point dtype."
        )

    detached = (
        value
        .detach()
        .to(
            device="cpu",
            dtype=torch.float64,
        )
        .contiguous()
    )

    if not bool(
        torch.isfinite(
            detached
        ).all().item()
    ):
        raise FloatingPointError(
            f"{name} must contain only finite values."
        )

    return detached


def _safe_ratio(
    numerator: float,
    denominator: float,
    *,
    epsilon: float,
) -> float:
    _require_finite_float(
        "numerator",
        numerator,
        nonnegative=True,
    )
    _require_finite_float(
        "denominator",
        denominator,
        nonnegative=True,
    )
    _require_finite_float(
        "epsilon",
        epsilon,
        strictly_positive=True,
    )

    return float(
        numerator
        / max(
            denominator,
            epsilon,
        )
    )


def _cosine_similarity(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    epsilon: float,
    name: str,
) -> float:
    left_tensor = (
        _tensor_as_cpu_float64(
            left,
            name=f"{name}.left",
        ).reshape(-1)
    )
    right_tensor = (
        _tensor_as_cpu_float64(
            right,
            name=f"{name}.right",
        ).reshape(-1)
    )

    if left_tensor.shape != (
        right_tensor.shape
    ):
        raise ValueError(
            f"{name} tensors must have the same shape."
        )

    left_norm = float(
        torch.linalg.vector_norm(
            left_tensor,
            ord=2,
        ).item()
    )
    right_norm = float(
        torch.linalg.vector_norm(
            right_tensor,
            ord=2,
        ).item()
    )

    return float(
        torch.dot(
            left_tensor,
            right_tensor,
        ).item()
        / max(
            left_norm
            * right_norm,
            epsilon,
        )
    )


def _resolve_current_node_representation(
    run: CompleteModelRun,
) -> tuple[
    torch.Tensor,
    str,
]:
    graph = run.source_inputs.source_graph

    if graph.node_state is not None:
        return (
            graph.node_state,
            "node_state",
        )

    if graph.node_features is not None:
        return (
            graph.node_features,
            "node_features",
        )

    raise ValueError(
        "Complete-model diagnostics require a dense current node "
        "representation in source_graph.node_state or "
        "source_graph.node_features."
    )


# =============================================================================
# Diagnostic thresholds
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class ModelDiagnosticThresholds:
    """
    Numerical thresholds used only to emit descriptive warning labels.
    """

    norm_epsilon: float = 1.0e-12

    collapse_output_to_input_rms_ratio: float = 1.0e-3
    explosion_output_to_input_rms_ratio: float = 1.0e2

    tiny_update_to_input_l2_ratio: float = 1.0e-8
    large_update_to_input_l2_ratio: float = 1.0e1

    near_zero_absolute_value: float = 1.0e-12
    near_constant_prediction_std: float = 1.0e-8
    large_prediction_to_state_rms_ratio: float = 1.0e2

    schema_version: str = (
        MODEL_DIAGNOSTIC_THRESHOLDS_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_finite_float(
            "norm_epsilon",
            self.norm_epsilon,
            strictly_positive=True,
        )
        _require_finite_float(
            "collapse_output_to_input_rms_ratio",
            self
            .collapse_output_to_input_rms_ratio,
            strictly_positive=True,
        )
        _require_finite_float(
            "explosion_output_to_input_rms_ratio",
            self
            .explosion_output_to_input_rms_ratio,
            strictly_positive=True,
        )
        _require_finite_float(
            "tiny_update_to_input_l2_ratio",
            self
            .tiny_update_to_input_l2_ratio,
            nonnegative=True,
        )
        _require_finite_float(
            "large_update_to_input_l2_ratio",
            self
            .large_update_to_input_l2_ratio,
            strictly_positive=True,
        )
        _require_finite_float(
            "near_zero_absolute_value",
            self.near_zero_absolute_value,
            nonnegative=True,
        )
        _require_finite_float(
            "near_constant_prediction_std",
            self
            .near_constant_prediction_std,
            nonnegative=True,
        )
        _require_finite_float(
            "large_prediction_to_state_rms_ratio",
            self
            .large_prediction_to_state_rms_ratio,
            strictly_positive=True,
        )

        if (
            self
            .collapse_output_to_input_rms_ratio
            >= self
            .explosion_output_to_input_rms_ratio
        ):
            raise ValueError(
                "collapse_output_to_input_rms_ratio must be smaller than "
                "explosion_output_to_input_rms_ratio."
            )

        if (
            self
            .tiny_update_to_input_l2_ratio
            >= self
            .large_update_to_input_l2_ratio
        ):
            raise ValueError(
                "tiny_update_to_input_l2_ratio must be smaller than "
                "large_update_to_input_l2_ratio."
            )

        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    def as_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": (
                self.schema_version
            ),
            "norm_epsilon": float(
                self.norm_epsilon
            ),
            "collapse_output_to_input_rms_ratio": float(
                self
                .collapse_output_to_input_rms_ratio
            ),
            "explosion_output_to_input_rms_ratio": float(
                self
                .explosion_output_to_input_rms_ratio
            ),
            "tiny_update_to_input_l2_ratio": float(
                self
                .tiny_update_to_input_l2_ratio
            ),
            "large_update_to_input_l2_ratio": float(
                self
                .large_update_to_input_l2_ratio
            ),
            "near_zero_absolute_value": float(
                self.near_zero_absolute_value
            ),
            "near_constant_prediction_std": float(
                self.near_constant_prediction_std
            ),
            "large_prediction_to_state_rms_ratio": float(
                self
                .large_prediction_to_state_rms_ratio
            ),
        }

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.as_dict()
        )

    def replace(
        self,
        **changes: Any,
    ) -> Self:
        return dataclass_replace(
            self,
            **changes,
        )


# =============================================================================
# Tensor diagnostic
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class ModelTensorDiagnostic:
    """Tensor-free descriptive summary of one completed-stage tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    device: str

    numel: int

    minimum: float
    maximum: float
    mean: float
    standard_deviation: float

    mean_absolute: float
    maximum_absolute: float
    root_mean_square: float
    l2_norm: float

    row_l2_mean: float
    row_l2_minimum: float
    row_l2_maximum: float

    zero_row_count: int
    near_zero_fraction: float

    schema_version: str = (
        MODEL_TENSOR_DIAGNOSTIC_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_nonempty_string(
            "name",
            self.name,
        )

        if not isinstance(
            self.shape,
            tuple,
        ):
            raise TypeError(
                "shape must be a tuple."
            )

        if not self.shape:
            raise ValueError(
                "shape must contain at least one dimension."
            )

        for index, dimension in enumerate(
            self.shape
        ):
            _require_nonnegative_int(
                f"shape[{index}]",
                dimension,
            )

        _require_nonempty_string(
            "dtype",
            self.dtype,
        )
        _require_nonempty_string(
            "device",
            self.device,
        )
        _require_nonnegative_int(
            "numel",
            self.numel,
        )

        for name, value in (
            (
                "minimum",
                self.minimum,
            ),
            (
                "maximum",
                self.maximum,
            ),
            (
                "mean",
                self.mean,
            ),
            (
                "standard_deviation",
                self.standard_deviation,
            ),
            (
                "mean_absolute",
                self.mean_absolute,
            ),
            (
                "maximum_absolute",
                self.maximum_absolute,
            ),
            (
                "root_mean_square",
                self.root_mean_square,
            ),
            (
                "l2_norm",
                self.l2_norm,
            ),
            (
                "row_l2_mean",
                self.row_l2_mean,
            ),
            (
                "row_l2_minimum",
                self.row_l2_minimum,
            ),
            (
                "row_l2_maximum",
                self.row_l2_maximum,
            ),
        ):
            _require_finite_float(
                name,
                value,
                nonnegative=(
                    name
                    not in {
                        "minimum",
                        "maximum",
                        "mean",
                    }
                ),
            )

        if self.minimum > self.maximum:
            raise ValueError(
                "minimum cannot exceed maximum."
            )

        _require_nonnegative_int(
            "zero_row_count",
            self.zero_row_count,
        )

        if self.zero_row_count > (
            self.shape[0]
        ):
            raise ValueError(
                "zero_row_count cannot exceed the first tensor dimension."
            )

        _require_finite_float(
            "near_zero_fraction",
            self.near_zero_fraction,
            unit_interval=True,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    @property
    def rank(
        self,
    ) -> int:
        return len(
            self.shape
        )

    @property
    def row_count(
        self,
    ) -> int:
        return self.shape[0]

    def as_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "shape": list(
                self.shape
            ),
            "rank": self.rank,
            "dtype": self.dtype,
            "device": self.device,
            "numel": self.numel,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "mean": self.mean,
            "standard_deviation": (
                self.standard_deviation
            ),
            "mean_absolute": (
                self.mean_absolute
            ),
            "maximum_absolute": (
                self.maximum_absolute
            ),
            "root_mean_square": (
                self.root_mean_square
            ),
            "l2_norm": self.l2_norm,
            "row_l2_mean": (
                self.row_l2_mean
            ),
            "row_l2_minimum": (
                self.row_l2_minimum
            ),
            "row_l2_maximum": (
                self.row_l2_maximum
            ),
            "zero_row_count": (
                self.zero_row_count
            ),
            "near_zero_fraction": (
                self.near_zero_fraction
            ),
        }

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.as_dict()
        )


def summarize_model_tensor(
    name: str,
    value: torch.Tensor,
    *,
    near_zero_absolute_value: float = 1.0e-12,
) -> ModelTensorDiagnostic:
    """Create one detached tensor-free summary."""

    _require_nonempty_string(
        "name",
        name,
    )
    _require_finite_float(
        "near_zero_absolute_value",
        near_zero_absolute_value,
        nonnegative=True,
    )

    tensor = _tensor_as_cpu_float64(
        value,
        name=name,
    )

    if tensor.ndim <= 0:
        raise ValueError(
            f"{name} must have at least one dimension."
        )

    if tensor.numel() <= 0:
        raise ValueError(
            f"{name} must contain at least one value."
        )

    flat = tensor.reshape(-1)
    row_matrix = tensor.reshape(
        int(
            tensor.shape[0]
        ),
        -1,
    )
    row_norms = torch.linalg.vector_norm(
        row_matrix,
        ord=2,
        dim=1,
    )

    near_zero_mask = (
        flat.abs()
        <= near_zero_absolute_value
    )
    zero_rows = (
        row_norms
        <= near_zero_absolute_value
    )

    return ModelTensorDiagnostic(
        name=name,
        shape=tuple(
            int(
                dimension
            )
            for dimension in tensor.shape
        ),
        dtype=str(
            value.dtype
        ),
        device=str(
            value.device
        ),
        numel=int(
            tensor.numel()
        ),
        minimum=float(
            flat.min().item()
        ),
        maximum=float(
            flat.max().item()
        ),
        mean=float(
            flat.mean().item()
        ),
        standard_deviation=float(
            flat.std(
                unbiased=False
            ).item()
        ),
        mean_absolute=float(
            flat.abs().mean().item()
        ),
        maximum_absolute=float(
            flat.abs().max().item()
        ),
        root_mean_square=float(
            torch.sqrt(
                flat.square().mean()
            ).item()
        ),
        l2_norm=float(
            torch.linalg.vector_norm(
                flat,
                ord=2,
            ).item()
        ),
        row_l2_mean=float(
            row_norms.mean().item()
        ),
        row_l2_minimum=float(
            row_norms.min().item()
        ),
        row_l2_maximum=float(
            row_norms.max().item()
        ),
        zero_row_count=int(
            zero_rows.sum().item()
        ),
        near_zero_fraction=float(
            near_zero_mask
            .to(
                dtype=torch.float64
            )
            .mean()
            .item()
        ),
    )


# =============================================================================
# Stage-transition diagnostic
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class ModelTransitionDiagnostic:
    """Tensor-free descriptive comparison between two completed tensors."""

    name: str
    source_name: str
    target_name: str

    source_shape: tuple[int, ...]
    target_shape: tuple[int, ...]

    exact_identity: bool
    same_shape: bool

    source_l2_norm: float
    target_l2_norm: float
    target_to_source_l2_ratio: float

    source_rms: float
    target_rms: float
    target_to_source_rms_ratio: float

    update_l2_norm: float | None
    update_to_source_l2_ratio: float | None
    cosine_similarity: float | None

    alerts: tuple[str, ...] = ()

    schema_version: str = (
        MODEL_TRANSITION_DIAGNOSTIC_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_nonempty_string(
            "name",
            self.name,
        )
        _require_nonempty_string(
            "source_name",
            self.source_name,
        )
        _require_nonempty_string(
            "target_name",
            self.target_name,
        )

        for shape_name, shape in (
            (
                "source_shape",
                self.source_shape,
            ),
            (
                "target_shape",
                self.target_shape,
            ),
        ):
            if not isinstance(
                shape,
                tuple,
            ):
                raise TypeError(
                    f"{shape_name} must be a tuple."
                )

            for index, dimension in enumerate(
                shape
            ):
                _require_nonnegative_int(
                    f"{shape_name}[{index}]",
                    dimension,
                )

        _require_boolean(
            "exact_identity",
            self.exact_identity,
        )
        _require_boolean(
            "same_shape",
            self.same_shape,
        )

        if self.same_shape != (
            self.source_shape
            == self.target_shape
        ):
            raise ValueError(
                "same_shape must agree with source_shape and target_shape."
            )

        for name, value in (
            (
                "source_l2_norm",
                self.source_l2_norm,
            ),
            (
                "target_l2_norm",
                self.target_l2_norm,
            ),
            (
                "target_to_source_l2_ratio",
                self.target_to_source_l2_ratio,
            ),
            (
                "source_rms",
                self.source_rms,
            ),
            (
                "target_rms",
                self.target_rms,
            ),
            (
                "target_to_source_rms_ratio",
                self.target_to_source_rms_ratio,
            ),
        ):
            _require_finite_float(
                name,
                value,
                nonnegative=True,
            )

        _require_optional_finite_float(
            "update_l2_norm",
            self.update_l2_norm,
            nonnegative=True,
        )
        _require_optional_finite_float(
            "update_to_source_l2_ratio",
            self.update_to_source_l2_ratio,
            nonnegative=True,
        )
        _require_optional_finite_float(
            "cosine_similarity",
            self.cosine_similarity,
        )

        if self.same_shape:
            if (
                self.update_l2_norm is None
                or self.update_to_source_l2_ratio is None
                or self.cosine_similarity is None
            ):
                raise ValueError(
                    "Same-shape transitions require update and cosine "
                    "statistics."
                )
        else:
            if (
                self.update_l2_norm is not None
                or self.update_to_source_l2_ratio is not None
                or self.cosine_similarity is not None
            ):
                raise ValueError(
                    "Different-shape transitions cannot report direct update "
                    "or cosine statistics."
                )

        _require_string_tuple(
            "alerts",
            self.alerts,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    def as_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": (
                self.schema_version
            ),
            "name": self.name,
            "source_name": self.source_name,
            "target_name": self.target_name,
            "source_shape": list(
                self.source_shape
            ),
            "target_shape": list(
                self.target_shape
            ),
            "exact_identity": (
                self.exact_identity
            ),
            "same_shape": self.same_shape,
            "source_l2_norm": (
                self.source_l2_norm
            ),
            "target_l2_norm": (
                self.target_l2_norm
            ),
            "target_to_source_l2_ratio": (
                self
                .target_to_source_l2_ratio
            ),
            "source_rms": (
                self.source_rms
            ),
            "target_rms": (
                self.target_rms
            ),
            "target_to_source_rms_ratio": (
                self
                .target_to_source_rms_ratio
            ),
            "update_l2_norm": (
                self.update_l2_norm
            ),
            "update_to_source_l2_ratio": (
                self
                .update_to_source_l2_ratio
            ),
            "cosine_similarity": (
                self.cosine_similarity
            ),
            "alerts": list(
                self.alerts
            ),
        }

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.as_dict()
        )


def summarize_model_transition(
    name: str,
    *,
    source_name: str,
    source: torch.Tensor,
    target_name: str,
    target: torch.Tensor,
    thresholds: ModelDiagnosticThresholds,
    collapse_alert: str | None = None,
    explosion_alert: str | None = None,
    tiny_update_alert: str | None = None,
    large_update_alert: str | None = None,
) -> ModelTransitionDiagnostic:
    """Create one detached transition summary."""

    _require_nonempty_string(
        "name",
        name,
    )
    _require_nonempty_string(
        "source_name",
        source_name,
    )
    _require_nonempty_string(
        "target_name",
        target_name,
    )

    if not isinstance(
        thresholds,
        ModelDiagnosticThresholds,
    ):
        raise TypeError(
            "thresholds must be ModelDiagnosticThresholds."
        )

    for alert_name, alert_value in (
        (
            "collapse_alert",
            collapse_alert,
        ),
        (
            "explosion_alert",
            explosion_alert,
        ),
        (
            "tiny_update_alert",
            tiny_update_alert,
        ),
        (
            "large_update_alert",
            large_update_alert,
        ),
    ):
        if alert_value is not None:
            _require_nonempty_string(
                alert_name,
                alert_value,
            )

    source_tensor = (
        _tensor_as_cpu_float64(
            source,
            name=source_name,
        )
    )
    target_tensor = (
        _tensor_as_cpu_float64(
            target,
            name=target_name,
        )
    )

    source_flat = (
        source_tensor.reshape(-1)
    )
    target_flat = (
        target_tensor.reshape(-1)
    )

    source_l2 = float(
        torch.linalg.vector_norm(
            source_flat,
            ord=2,
        ).item()
    )
    target_l2 = float(
        torch.linalg.vector_norm(
            target_flat,
            ord=2,
        ).item()
    )
    source_rms = float(
        torch.sqrt(
            source_flat.square().mean()
        ).item()
    )
    target_rms = float(
        torch.sqrt(
            target_flat.square().mean()
        ).item()
    )

    l2_ratio = _safe_ratio(
        target_l2,
        source_l2,
        epsilon=(
            thresholds.norm_epsilon
        ),
    )
    rms_ratio = _safe_ratio(
        target_rms,
        source_rms,
        epsilon=(
            thresholds.norm_epsilon
        ),
    )

    alerts: list[str] = []

    if (
        collapse_alert is not None
        and rms_ratio
        < thresholds
        .collapse_output_to_input_rms_ratio
    ):
        alerts.append(
            collapse_alert
        )

    if (
        explosion_alert is not None
        and rms_ratio
        > thresholds
        .explosion_output_to_input_rms_ratio
    ):
        alerts.append(
            explosion_alert
        )

    same_shape = (
        source_tensor.shape
        == target_tensor.shape
    )

    update_l2: float | None = None
    update_ratio: float | None = None
    cosine: float | None = None

    if same_shape:
        update = (
            target_tensor
            - source_tensor
        )
        update_l2 = float(
            torch.linalg.vector_norm(
                update.reshape(-1),
                ord=2,
            ).item()
        )
        update_ratio = _safe_ratio(
            update_l2,
            source_l2,
            epsilon=(
                thresholds.norm_epsilon
            ),
        )
        cosine = _cosine_similarity(
            source,
            target,
            epsilon=(
                thresholds.norm_epsilon
            ),
            name=name,
        )

        if (
            tiny_update_alert is not None
            and update_ratio
            < thresholds
            .tiny_update_to_input_l2_ratio
        ):
            alerts.append(
                tiny_update_alert
            )

        if (
            large_update_alert is not None
            and update_ratio
            > thresholds
            .large_update_to_input_l2_ratio
        ):
            alerts.append(
                large_update_alert
            )

    return ModelTransitionDiagnostic(
        name=name,
        source_name=source_name,
        target_name=target_name,
        source_shape=tuple(
            int(
                dimension
            )
            for dimension in source_tensor.shape
        ),
        target_shape=tuple(
            int(
                dimension
            )
            for dimension in target_tensor.shape
        ),
        exact_identity=(
            source is target
        ),
        same_shape=same_shape,
        source_l2_norm=source_l2,
        target_l2_norm=target_l2,
        target_to_source_l2_ratio=(
            l2_ratio
        ),
        source_rms=source_rms,
        target_rms=target_rms,
        target_to_source_rms_ratio=(
            rms_ratio
        ),
        update_l2_norm=update_l2,
        update_to_source_l2_ratio=(
            update_ratio
        ),
        cosine_similarity=cosine,
        alerts=tuple(
            alerts
        ),
    )


# =============================================================================
# Per-target prediction diagnostic
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class ModelTargetDiagnostic:
    """Tensor-free descriptive summary for one prediction target."""

    target_index: int
    target_name: str
    target_horizon: str

    minimum: float
    maximum: float
    mean: float
    standard_deviation: float
    mean_absolute: float
    maximum_absolute: float
    root_mean_square: float

    near_constant: bool
    alerts: tuple[str, ...] = ()

    schema_version: str = (
        MODEL_TARGET_DIAGNOSTIC_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_nonnegative_int(
            "target_index",
            self.target_index,
        )
        _require_nonempty_string(
            "target_name",
            self.target_name,
        )
        _require_nonempty_string(
            "target_horizon",
            self.target_horizon,
        )

        for name, value in (
            (
                "minimum",
                self.minimum,
            ),
            (
                "maximum",
                self.maximum,
            ),
            (
                "mean",
                self.mean,
            ),
            (
                "standard_deviation",
                self.standard_deviation,
            ),
            (
                "mean_absolute",
                self.mean_absolute,
            ),
            (
                "maximum_absolute",
                self.maximum_absolute,
            ),
            (
                "root_mean_square",
                self.root_mean_square,
            ),
        ):
            _require_finite_float(
                name,
                value,
                nonnegative=(
                    name
                    not in {
                        "minimum",
                        "maximum",
                        "mean",
                    }
                ),
            )

        if self.minimum > self.maximum:
            raise ValueError(
                "minimum cannot exceed maximum."
            )

        _require_boolean(
            "near_constant",
            self.near_constant,
        )
        _require_string_tuple(
            "alerts",
            self.alerts,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    def as_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "target_index": self.target_index,
            "target_name": self.target_name,
            "target_horizon": (
                self.target_horizon
            ),
            "minimum": self.minimum,
            "maximum": self.maximum,
            "mean": self.mean,
            "standard_deviation": (
                self.standard_deviation
            ),
            "mean_absolute": (
                self.mean_absolute
            ),
            "maximum_absolute": (
                self.maximum_absolute
            ),
            "root_mean_square": (
                self.root_mean_square
            ),
            "near_constant": (
                self.near_constant
            ),
            "alerts": list(
                self.alerts
            ),
        }

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.as_dict()
        )


def summarize_prediction_targets(
    prediction_mean: torch.Tensor,
    *,
    target_names: tuple[str, ...],
    target_horizons: tuple[str, ...],
    thresholds: ModelDiagnosticThresholds,
) -> tuple[
    ModelTargetDiagnostic,
    ...,
]:
    """Create one detached summary per prediction target."""

    if not isinstance(
        thresholds,
        ModelDiagnosticThresholds,
    ):
        raise TypeError(
            "thresholds must be ModelDiagnosticThresholds."
        )

    if not isinstance(
        target_names,
        tuple,
    ):
        raise TypeError(
            "target_names must be a tuple."
        )

    if not isinstance(
        target_horizons,
        tuple,
    ):
        raise TypeError(
            "target_horizons must be a tuple."
        )

    tensor = _tensor_as_cpu_float64(
        prediction_mean,
        name=(
            MODEL_DIAGNOSTIC_TENSOR_PREDICTION_MEAN
        ),
    )

    if tensor.ndim != 2:
        raise ValueError(
            "prediction_mean must have shape [nodes, targets]."
        )

    target_count = int(
        tensor.shape[1]
    )

    if len(
        target_names
    ) != target_count:
        raise ValueError(
            "target_names must match prediction width."
        )

    if len(
        target_horizons
    ) != target_count:
        raise ValueError(
            "target_horizons must match prediction width."
        )

    summaries: list[
        ModelTargetDiagnostic
    ] = []

    for index, (
        target_name,
        target_horizon,
    ) in enumerate(
        zip(
            target_names,
            target_horizons,
            strict=True,
        )
    ):
        _require_nonempty_string(
            f"target_names[{index}]",
            target_name,
        )
        _require_nonempty_string(
            f"target_horizons[{index}]",
            target_horizon,
        )

        values = tensor[
            :,
            index,
        ]
        standard_deviation = float(
            values.std(
                unbiased=False
            ).item()
        )
        near_constant = (
            standard_deviation
            <= thresholds
            .near_constant_prediction_std
        )
        alerts = (
            (
                f"{MODEL_DIAGNOSTIC_ALERT_PREDICTION_TARGET_NEAR_CONSTANT}:"
                f"{target_name}"
            ),
        ) if near_constant else ()

        summaries.append(
            ModelTargetDiagnostic(
                target_index=index,
                target_name=(
                    target_name
                ),
                target_horizon=(
                    target_horizon
                ),
                minimum=float(
                    values.min().item()
                ),
                maximum=float(
                    values.max().item()
                ),
                mean=float(
                    values.mean().item()
                ),
                standard_deviation=(
                    standard_deviation
                ),
                mean_absolute=float(
                    values.abs().mean().item()
                ),
                maximum_absolute=float(
                    values.abs().max().item()
                ),
                root_mean_square=float(
                    torch.sqrt(
                        values.square().mean()
                    ).item()
                ),
                near_constant=(
                    near_constant
                ),
                alerts=alerts,
            )
        )

    return tuple(
        summaries
    )


# =============================================================================
# Stack, history, and fingerprint summaries
# =============================================================================


def _history_summary(
    run: CompleteModelRun,
) -> Mapping[str, Any]:
    history = (
        run
        .source_inputs
        .source_history
    )
    valid_lengths = (
        history
        .valid_lengths
        .detach()
        .to(
            device="cpu",
            dtype=torch.long,
        )
    )

    zero_count = int(
        (
            valid_lengths == 0
        ).sum().item()
    )
    full_count = int(
        (
            valid_lengths
            == history.sequence_length
        ).sum().item()
    )

    summary = {
        "node_count": (
            history.node_count
        ),
        "graph_count": (
            history.graph_count
        ),
        "sequence_length": (
            history.sequence_length
        ),
        "feature_dim": (
            history.feature_dim
        ),
        "zero_valid_history_node_count": (
            zero_count
        ),
        "zero_valid_history_node_fraction": float(
            zero_count
            / history.node_count
        ),
        "full_valid_history_node_count": (
            full_count
        ),
        "minimum_valid_length": int(
            valid_lengths.min().item()
        ),
        "maximum_valid_length": int(
            valid_lengths.max().item()
        ),
        "mean_valid_length": float(
            valid_lengths
            .to(
                dtype=torch.float64
            )
            .mean()
            .item()
        ),
        "alignment_fingerprint": (
            history.alignment_fingerprint()
        ),
    }

    return _freeze_tensor_free(
        summary,
        path="history_summary",
    )


def _stack_summary(
    run: CompleteModelRun,
) -> Mapping[str, Any]:
    message_run = (
        run.message_passing_run
    )

    if not message_run.message_passing_enabled:
        return _freeze_tensor_free(
            {
                "enabled": False,
                "execution_path": (
                    message_run
                    .execution_path
                    .value
                ),
                "stack_run_present": False,
                "num_layers": 0,
                "sharing_policy": None,
                "retention_policy": None,
                "layer_trace_mode": None,
                "audit_mode": False,
                "audit_trace_available": False,
                "retained_layer_indices": (),
                "available_depth_indices": (),
                "complete_depth_coverage": True,
                "stack_architecture_fingerprint": None,
                "execution_contract_fingerprint": None,
                "stack_lineage_fingerprint": None,
            },
            path="stack_summary",
        )

    stack_run = message_run.stack_run

    if stack_run is None:
        raise ValueError(
            "Enabled message passing must preserve a stack_run."
        )

    stack_inputs = (
        stack_run.stack_inputs
    )
    public_output = (
        stack_run.public_output
    )
    trace = stack_run.trace

    if trace is not None:
        available_depth_indices = tuple(
            record.layer_index
            for record in (
                trace.depth_records
            )
        )
    else:
        available_depth_indices = (
            public_output
            .retained_layer_indices
        )

    expected_depth_indices = tuple(
        range(
            stack_inputs.num_layers
        )
    )
    complete_coverage = (
        available_depth_indices
        == expected_depth_indices
    )

    return _freeze_tensor_free(
        {
            "enabled": True,
            "execution_path": (
                message_run
                .execution_path
                .value
            ),
            "stack_run_present": True,
            "num_layers": (
                stack_inputs.num_layers
            ),
            "sharing_policy": (
                stack_inputs.sharing_policy
            ),
            "retention_policy": (
                stack_inputs.retention_policy
            ),
            "layer_trace_mode": (
                stack_inputs
                .layer_trace_policy
                .mode
            ),
            "audit_mode": (
                stack_inputs.audit_mode
            ),
            "audit_trace_available": (
                trace is not None
            ),
            "retained_layer_indices": (
                public_output
                .retained_layer_indices
            ),
            "available_depth_indices": (
                available_depth_indices
            ),
            "complete_depth_coverage": (
                complete_coverage
            ),
            "stack_architecture_fingerprint": (
                public_output
                .encoder_architecture_fingerprint
            ),
            "execution_contract_fingerprint": (
                public_output
                .execution_contract_fingerprint
            ),
            "stack_lineage_fingerprint": (
                public_output
                .lineage_fingerprint
            ),
        },
        path="stack_summary",
    )


def _fingerprint_inventory(
    run: CompleteModelRun,
) -> Mapping[str, Any]:
    return _freeze_tensor_free(
        {
            "complete_model_run_fingerprint": (
                run.fingerprint()
            ),
            "source_inputs_fingerprint": (
                run
                .source_inputs
                .fingerprint()
            ),
            "node_state_lineage_fingerprint": (
                run
                .node_state_run
                .lineage_fingerprint()
            ),
            "message_passing_lineage_fingerprint": (
                run
                .message_passing_run
                .lineage_fingerprint()
            ),
            "readout_run_fingerprint": (
                run
                .readout_run
                .fingerprint()
            ),
            "readout_architecture_fingerprint": (
                run
                .readout_run
                .readout_architecture_fingerprint
            ),
            "readout_parameter_fingerprint": (
                run
                .readout_run
                .readout_parameter_fingerprint
            ),
            "readout_lineage_fingerprint": (
                run
                .readout_run
                .readout_lineage_fingerprint
            ),
            "model_architecture_fingerprint": (
                run
                .model_architecture_fingerprint
            ),
            "model_parameter_fingerprint": (
                run
                .model_parameter_fingerprint
            ),
            "model_lineage_fingerprint": (
                run
                .model_lineage_fingerprint
            ),
        },
        path="fingerprint_inventory",
    )


# =============================================================================
# Complete diagnostic report
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class CompleteModelDiagnosticReport:
    """
    Complete immutable tensor-free diagnostic report for one model run.
    """

    report_name: str

    node_count: int
    graph_count: int
    edge_count: int
    target_count: int

    dtype: str
    device: str

    message_passing_enabled: bool
    execution_path: str

    current_node_representation_source: str
    generic_memory_present: bool
    relation_family_alignment_present: bool
    compiled_relation_priors_present: bool

    history_summary: Mapping[str, Any]
    stack_summary: Mapping[str, Any]

    tensor_summaries: Mapping[
        str,
        ModelTensorDiagnostic,
    ]
    transition_summaries: Mapping[
        str,
        ModelTransitionDiagnostic,
    ]
    target_summaries: tuple[
        ModelTargetDiagnostic,
        ...,
    ]

    fingerprint_inventory: Mapping[str, Any]

    output_transformation: str
    higher_is_riskier: bool
    prediction_metadata_keys: tuple[str, ...]

    thresholds: ModelDiagnosticThresholds
    alerts: tuple[str, ...]

    scientific_claims: Mapping[str, bool] = field(
        default_factory=lambda: (
            MODEL_DIAGNOSTIC_SCIENTIFIC_CLAIMS
        )
    )

    schema_version: str = (
        COMPLETE_MODEL_DIAGNOSTIC_REPORT_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_nonempty_string(
            "report_name",
            self.report_name,
        )
        _require_positive_int(
            "node_count",
            self.node_count,
        )
        _require_positive_int(
            "graph_count",
            self.graph_count,
        )
        _require_nonnegative_int(
            "edge_count",
            self.edge_count,
        )
        _require_positive_int(
            "target_count",
            self.target_count,
        )
        _require_nonempty_string(
            "dtype",
            self.dtype,
        )
        _require_nonempty_string(
            "device",
            self.device,
        )
        _require_boolean(
            "message_passing_enabled",
            self.message_passing_enabled,
        )
        _require_nonempty_string(
            "execution_path",
            self.execution_path,
        )

        canonical_paths = tuple(
            member.value
            for member in (
                MessagePassingExecutionPath
            )
        )

        if self.execution_path not in (
            canonical_paths
        ):
            raise ValueError(
                "execution_path must be a canonical message-passing path."
            )

        if (
            self.message_passing_enabled
            != (
                self.execution_path
                == MessagePassingExecutionPath
                .FUNCTIONAL_STACK
                .value
            )
        ):
            raise ValueError(
                "message_passing_enabled must agree with execution_path."
            )

        _require_nonempty_string(
            "current_node_representation_source",
            self.current_node_representation_source,
        )

        if (
            self.current_node_representation_source
            not in {
                "node_state",
                "node_features",
            }
        ):
            raise ValueError(
                "current_node_representation_source must be node_state or "
                "node_features."
            )

        for name, value in (
            (
                "generic_memory_present",
                self.generic_memory_present,
            ),
            (
                "relation_family_alignment_present",
                self
                .relation_family_alignment_present,
            ),
            (
                "compiled_relation_priors_present",
                self
                .compiled_relation_priors_present,
            ),
            (
                "higher_is_riskier",
                self.higher_is_riskier,
            ),
        ):
            _require_boolean(
                name,
                value,
            )

        frozen_history = _freeze_tensor_free(
            dict(
                self.history_summary
            ),
            path="history_summary",
        )
        object.__setattr__(
            self,
            "history_summary",
            frozen_history,
        )

        frozen_stack = _freeze_tensor_free(
            dict(
                self.stack_summary
            ),
            path="stack_summary",
        )
        object.__setattr__(
            self,
            "stack_summary",
            frozen_stack,
        )

        if not isinstance(
            self.tensor_summaries,
            Mapping,
        ):
            raise TypeError(
                "tensor_summaries must be a mapping."
            )

        frozen_tensor_summaries: dict[
            str,
            ModelTensorDiagnostic
        ] = {}

        for name, summary in (
            self.tensor_summaries.items()
        ):
            _require_nonempty_string(
                "tensor_summaries key",
                name,
            )

            if not isinstance(
                summary,
                ModelTensorDiagnostic,
            ):
                raise TypeError(
                    "tensor_summaries values must be "
                    "ModelTensorDiagnostic."
                )

            if summary.name != name:
                raise ValueError(
                    "Each tensor summary name must match its mapping key."
                )

            frozen_tensor_summaries[
                name
            ] = summary

        required_tensor_names = {
            MODEL_DIAGNOSTIC_TENSOR_CURRENT_STATE,
            MODEL_DIAGNOSTIC_TENSOR_HISTORY,
            MODEL_DIAGNOSTIC_TENSOR_HAZARD_QUERY,
            MODEL_DIAGNOSTIC_TENSOR_HAZARD_MEMORY,
            MODEL_DIAGNOSTIC_TENSOR_FUSED_STATE,
            MODEL_DIAGNOSTIC_TENSOR_FINAL_STATE,
            MODEL_DIAGNOSTIC_TENSOR_PREDICTION_MEAN,
        }

        missing_tensor_names = sorted(
            required_tensor_names
            - set(
                frozen_tensor_summaries
            )
        )

        if missing_tensor_names:
            raise ValueError(
                "tensor_summaries is missing required entries: "
                f"{missing_tensor_names}."
            )

        if (
            self.generic_memory_present
            != (
                MODEL_DIAGNOSTIC_TENSOR_GENERIC_MEMORY
                in frozen_tensor_summaries
            )
        ):
            raise ValueError(
                "generic_memory_present must agree with tensor_summaries."
            )

        object.__setattr__(
            self,
            "tensor_summaries",
            MappingProxyType(
                frozen_tensor_summaries
            ),
        )

        if not isinstance(
            self.transition_summaries,
            Mapping,
        ):
            raise TypeError(
                "transition_summaries must be a mapping."
            )

        frozen_transition_summaries: dict[
            str,
            ModelTransitionDiagnostic
        ] = {}

        for name, summary in (
            self.transition_summaries.items()
        ):
            _require_nonempty_string(
                "transition_summaries key",
                name,
            )

            if not isinstance(
                summary,
                ModelTransitionDiagnostic,
            ):
                raise TypeError(
                    "transition_summaries values must be "
                    "ModelTransitionDiagnostic."
                )

            if summary.name != name:
                raise ValueError(
                    "Each transition summary name must match its mapping key."
                )

            frozen_transition_summaries[
                name
            ] = summary

        missing_transitions = sorted(
            set(
                CANONICAL_MODEL_DIAGNOSTIC_TRANSITION_NAMES
            )
            - set(
                frozen_transition_summaries
            )
        )

        if missing_transitions:
            raise ValueError(
                "transition_summaries is missing canonical entries: "
                f"{missing_transitions}."
            )

        object.__setattr__(
            self,
            "transition_summaries",
            MappingProxyType(
                frozen_transition_summaries
            ),
        )

        if not isinstance(
            self.target_summaries,
            tuple,
        ):
            raise TypeError(
                "target_summaries must be a tuple."
            )

        if len(
            self.target_summaries
        ) != self.target_count:
            raise ValueError(
                "target_summaries length must equal target_count."
            )

        for index, summary in enumerate(
            self.target_summaries
        ):
            if not isinstance(
                summary,
                ModelTargetDiagnostic,
            ):
                raise TypeError(
                    "target_summaries values must be "
                    "ModelTargetDiagnostic."
                )

            if summary.target_index != index:
                raise ValueError(
                    "target_summaries must preserve dense target ordering."
                )

        frozen_fingerprints = (
            _freeze_tensor_free(
                dict(
                    self.fingerprint_inventory
                ),
                path="fingerprint_inventory",
            )
        )
        object.__setattr__(
            self,
            "fingerprint_inventory",
            frozen_fingerprints,
        )

        _require_nonempty_string(
            "output_transformation",
            self.output_transformation,
        )
        _require_string_tuple(
            "prediction_metadata_keys",
            self.prediction_metadata_keys,
        )

        if tuple(
            sorted(
                self.prediction_metadata_keys
            )
        ) != self.prediction_metadata_keys:
            raise ValueError(
                "prediction_metadata_keys must be sorted."
            )

        if not isinstance(
            self.thresholds,
            ModelDiagnosticThresholds,
        ):
            raise TypeError(
                "thresholds must be ModelDiagnosticThresholds."
            )

        _require_string_tuple(
            "alerts",
            self.alerts,
        )

        if len(
            self.alerts
        ) != len(
            set(
                self.alerts
            )
        ):
            raise ValueError(
                "alerts must not contain duplicates."
            )

        frozen_claims = _freeze_tensor_free(
            dict(
                self.scientific_claims
            ),
            path="scientific_claims",
        )
        object.__setattr__(
            self,
            "scientific_claims",
            frozen_claims,
        )

        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        _assert_tensor_free(
            self.as_dict(),
            path="CompleteModelDiagnosticReport",
        )

    @property
    def complete_model_run_fingerprint(
        self,
    ) -> str:
        value = (
            self
            .fingerprint_inventory[
                "complete_model_run_fingerprint"
            ]
        )

        if not isinstance(
            value,
            str,
        ):
            raise TypeError(
                "complete_model_run_fingerprint must be a string."
            )

        return value

    @property
    def model_lineage_fingerprint(
        self,
    ) -> str:
        value = (
            self
            .fingerprint_inventory[
                "model_lineage_fingerprint"
            ]
        )

        if not isinstance(
            value,
            str,
        ):
            raise TypeError(
                "model_lineage_fingerprint must be a string."
            )

        return value

    @property
    def zero_history_node_count(
        self,
    ) -> int:
        value = self.history_summary[
            "zero_valid_history_node_count"
        ]

        if not isinstance(
            value,
            int,
        ):
            raise TypeError(
                "zero_valid_history_node_count must be an integer."
            )

        return value

    @property
    def has_alerts(
        self,
    ) -> bool:
        return bool(
            self.alerts
        )

    def as_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "report_name": self.report_name,
            "implementation_version": (
                MODEL_DIAGNOSTICS_IMPLEMENTATION_VERSION
            ),
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "edge_count": self.edge_count,
            "target_count": (
                self.target_count
            ),
            "dtype": self.dtype,
            "device": self.device,
            "message_passing_enabled": (
                self.message_passing_enabled
            ),
            "execution_path": (
                self.execution_path
            ),
            "current_node_representation_source": (
                self
                .current_node_representation_source
            ),
            "generic_memory_present": (
                self.generic_memory_present
            ),
            "relation_family_alignment_present": (
                self
                .relation_family_alignment_present
            ),
            "compiled_relation_priors_present": (
                self
                .compiled_relation_priors_present
            ),
            "history_summary": dict(
                self.history_summary
            ),
            "stack_summary": dict(
                self.stack_summary
            ),
            "tensor_summaries": {
                name: summary.as_dict()
                for name, summary
                in self.tensor_summaries.items()
            },
            "transition_summaries": {
                name: summary.as_dict()
                for name, summary
                in self
                .transition_summaries
                .items()
            },
            "target_summaries": [
                summary.as_dict()
                for summary
                in self.target_summaries
            ],
            "fingerprint_inventory": dict(
                self.fingerprint_inventory
            ),
            "output_transformation": (
                self.output_transformation
            ),
            "higher_is_riskier": (
                self.higher_is_riskier
            ),
            "prediction_metadata_keys": list(
                self.prediction_metadata_keys
            ),
            "thresholds": (
                self.thresholds.as_dict()
            ),
            "alerts": list(
                self.alerts
            ),
            "scientific_claims": dict(
                self.scientific_claims
            ),
            "completed_run_policy": (
                MODEL_DIAGNOSTICS_COMPLETED_RUN_POLICY
            ),
            "tensor_policy": (
                MODEL_DIAGNOSTICS_TENSOR_POLICY
            ),
            "transition_policy": (
                MODEL_DIAGNOSTICS_TRANSITION_POLICY
            ),
            "prediction_policy": (
                MODEL_DIAGNOSTICS_PREDICTION_POLICY
            ),
            "message_passing_policy": (
                MODEL_DIAGNOSTICS_MESSAGE_PASSING_POLICY
            ),
            "alert_policy": (
                MODEL_DIAGNOSTICS_ALERT_POLICY
            ),
            "affects_numerical_results": (
                MODEL_DIAGNOSTICS_AFFECT_NUMERICAL_RESULTS
            ),
            "retains_autograd_references": (
                MODEL_DIAGNOSTICS_RETAIN_AUTOGRAD_REFERENCES
            ),
            "returns_tensors": (
                MODEL_DIAGNOSTICS_RETURN_TENSORS
            ),
            "scientific_interpretation": (
                MODEL_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.as_dict()
        )

    def replace(
        self,
        **changes: Any,
    ) -> Self:
        return dataclass_replace(
            self,
            **changes,
        )


# =============================================================================
# Complete diagnostic assembly
# =============================================================================


def build_complete_model_diagnostic_report(
    run: CompleteModelRun,
    *,
    thresholds: ModelDiagnosticThresholds | None = None,
    report_name: str = "complete_model_diagnostic_report",
) -> CompleteModelDiagnosticReport:
    """
    Build one immutable tensor-free report from a completed model run.
    """

    if not isinstance(
        run,
        CompleteModelRun,
    ):
        raise TypeError(
            "run must be a CompleteModelRun."
        )

    resolved_thresholds = (
        ModelDiagnosticThresholds()
        if thresholds is None
        else thresholds
    )

    if not isinstance(
        resolved_thresholds,
        ModelDiagnosticThresholds,
    ):
        raise TypeError(
            "thresholds must be ModelDiagnosticThresholds or None."
        )

    _require_nonempty_string(
        "report_name",
        report_name,
    )

    source_inputs = run.source_inputs
    graph = source_inputs.source_graph
    history = source_inputs.source_history
    hazard_query = (
        source_inputs
        .source_hazard_query
        .query
    )

    current_state, current_source = (
        _resolve_current_node_representation(
            run
        )
    )

    urban_memory = (
        run
        .node_state_run
        .urban_memory_run
        .public_output
    )
    generic_memory = (
        urban_memory
        .generic_pooled_memory
    )
    hazard_memory = (
        run
        .node_state_run
        .hazard_queried_memory_run
        .final_memory
    )
    fused_state = (
        run
        .node_state_run
        .final_node_state
    )
    final_state = (
        run.final_node_state
    )
    prediction_mean = (
        run.prediction_mean
    )

    tensor_values: dict[
        str,
        torch.Tensor
    ] = {
        MODEL_DIAGNOSTIC_TENSOR_CURRENT_STATE: (
            current_state
        ),
        MODEL_DIAGNOSTIC_TENSOR_HISTORY: (
            history.history
        ),
        MODEL_DIAGNOSTIC_TENSOR_HAZARD_QUERY: (
            hazard_query
        ),
        MODEL_DIAGNOSTIC_TENSOR_HAZARD_MEMORY: (
            hazard_memory
        ),
        MODEL_DIAGNOSTIC_TENSOR_FUSED_STATE: (
            fused_state
        ),
        MODEL_DIAGNOSTIC_TENSOR_FINAL_STATE: (
            final_state
        ),
        MODEL_DIAGNOSTIC_TENSOR_PREDICTION_MEAN: (
            prediction_mean
        ),
    }

    if generic_memory is not None:
        tensor_values[
            MODEL_DIAGNOSTIC_TENSOR_GENERIC_MEMORY
        ] = generic_memory

    if run.public_output.count_rate is not None:
        tensor_values[
            MODEL_DIAGNOSTIC_TENSOR_COUNT_RATE
        ] = (
            run.public_output.count_rate
        )

    if run.public_output.ranking_score is not None:
        tensor_values[
            MODEL_DIAGNOSTIC_TENSOR_RANKING_SCORE
        ] = (
            run.public_output.ranking_score
        )

    tensor_summaries = {
        name: summarize_model_tensor(
            name,
            value,
            near_zero_absolute_value=(
                resolved_thresholds
                .near_zero_absolute_value
            ),
        )
        for name, value in (
            tensor_values.items()
        )
    }

    current_to_fusion = (
        summarize_model_transition(
            MODEL_DIAGNOSTIC_TRANSITION_CURRENT_TO_FUSION,
            source_name=(
                MODEL_DIAGNOSTIC_TENSOR_CURRENT_STATE
            ),
            source=current_state,
            target_name=(
                MODEL_DIAGNOSTIC_TENSOR_FUSED_STATE
            ),
            target=fused_state,
            thresholds=(
                resolved_thresholds
            ),
            collapse_alert=(
                MODEL_DIAGNOSTIC_ALERT_CURRENT_TO_FUSION_COLLAPSE
            ),
            explosion_alert=(
                MODEL_DIAGNOSTIC_ALERT_CURRENT_TO_FUSION_EXPLOSION
            ),
        )
    )

    message_passing_enabled = (
        run.message_passing_enabled
    )

    fusion_to_message = (
        summarize_model_transition(
            MODEL_DIAGNOSTIC_TRANSITION_FUSION_TO_MESSAGE_PASSING,
            source_name=(
                MODEL_DIAGNOSTIC_TENSOR_FUSED_STATE
            ),
            source=fused_state,
            target_name=(
                MODEL_DIAGNOSTIC_TENSOR_FINAL_STATE
            ),
            target=final_state,
            thresholds=(
                resolved_thresholds
            ),
            collapse_alert=(
                MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_COLLAPSE
                if message_passing_enabled
                else None
            ),
            explosion_alert=(
                MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_EXPLOSION
                if message_passing_enabled
                else None
            ),
            tiny_update_alert=(
                MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_UPDATE_TINY
                if message_passing_enabled
                else None
            ),
            large_update_alert=(
                MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_UPDATE_LARGE
                if message_passing_enabled
                else None
            ),
        )
    )

    state_to_prediction = (
        summarize_model_transition(
            MODEL_DIAGNOSTIC_TRANSITION_STATE_TO_PREDICTION,
            source_name=(
                MODEL_DIAGNOSTIC_TENSOR_FINAL_STATE
            ),
            source=final_state,
            target_name=(
                MODEL_DIAGNOSTIC_TENSOR_PREDICTION_MEAN
            ),
            target=prediction_mean,
            thresholds=(
                resolved_thresholds
            ),
        )
    )

    transition_summaries = {
        MODEL_DIAGNOSTIC_TRANSITION_CURRENT_TO_FUSION: (
            current_to_fusion
        ),
        MODEL_DIAGNOSTIC_TRANSITION_FUSION_TO_MESSAGE_PASSING: (
            fusion_to_message
        ),
        MODEL_DIAGNOSTIC_TRANSITION_STATE_TO_PREDICTION: (
            state_to_prediction
        ),
    }

    alignment = (
        run
        .public_output
        .alignment
    )
    target_summaries = (
        summarize_prediction_targets(
            prediction_mean,
            target_names=(
                alignment.target_names
            ),
            target_horizons=(
                alignment.target_horizons
            ),
            thresholds=(
                resolved_thresholds
            ),
        )
    )

    history_summary = _history_summary(
        run
    )
    stack_summary = _stack_summary(
        run
    )
    fingerprint_inventory = (
        _fingerprint_inventory(
            run
        )
    )

    alerts: list[str] = []

    for transition in (
        transition_summaries.values()
    ):
        alerts.extend(
            transition.alerts
        )

    for target in target_summaries:
        alerts.extend(
            target.alerts
        )

    zero_history_count = (
        history_summary[
            "zero_valid_history_node_count"
        ]
    )

    if (
        isinstance(
            zero_history_count,
            int,
        )
        and zero_history_count > 0
    ):
        alerts.append(
            MODEL_DIAGNOSTIC_ALERT_ZERO_HISTORY_ROWS_PRESENT
        )

    if (
        not message_passing_enabled
        and not fusion_to_message
        .exact_identity
    ):
        alerts.append(
            MODEL_DIAGNOSTIC_ALERT_DISABLED_PASSTHROUGH_IDENTITY_LOST
        )

    prediction_to_state_rms_ratio = (
        state_to_prediction
        .target_to_source_rms_ratio
    )

    if (
        prediction_to_state_rms_ratio
        > resolved_thresholds
        .large_prediction_to_state_rms_ratio
    ):
        alerts.append(
            MODEL_DIAGNOSTIC_ALERT_PREDICTION_SCALE_LARGE
        )

    complete_stack_coverage = (
        stack_summary[
            "complete_depth_coverage"
        ]
    )

    if (
        message_passing_enabled
        and complete_stack_coverage
        is False
    ):
        alerts.append(
            MODEL_DIAGNOSTIC_ALERT_INCOMPLETE_STACK_DEPTH_COVERAGE
        )

    unique_alerts = tuple(
        dict.fromkeys(
            alerts
        )
    )

    prediction_metadata = (
        run.public_output.metadata
    )

    if not isinstance(
        prediction_metadata,
        Mapping,
    ):
        raise TypeError(
            "PredictionOutput.metadata must be a mapping."
        )

    return CompleteModelDiagnosticReport(
        report_name=report_name,
        node_count=run.node_count,
        graph_count=(
            source_inputs.graph_count
        ),
        edge_count=(
            source_inputs.edge_count
        ),
        target_count=(
            run.target_count
        ),
        dtype=str(
            run.dtype
        ),
        device=str(
            run.device
        ),
        message_passing_enabled=(
            message_passing_enabled
        ),
        execution_path=(
            run
            .message_passing_run
            .execution_path
            .value
        ),
        current_node_representation_source=(
            current_source
        ),
        generic_memory_present=(
            generic_memory is not None
        ),
        relation_family_alignment_present=(
            source_inputs
            .relation_family_alignment
            is not None
        ),
        compiled_relation_priors_present=(
            source_inputs
            .compiled_relation_priors
            is not None
        ),
        history_summary=(
            history_summary
        ),
        stack_summary=(
            stack_summary
        ),
        tensor_summaries=(
            tensor_summaries
        ),
        transition_summaries=(
            transition_summaries
        ),
        target_summaries=(
            target_summaries
        ),
        fingerprint_inventory=(
            fingerprint_inventory
        ),
        output_transformation=(
            run
            .public_output
            .output_transformation
        ),
        higher_is_riskier=(
            run
            .public_output
            .higher_is_riskier
        ),
        prediction_metadata_keys=tuple(
            sorted(
                str(
                    key
                )
                for key in (
                    prediction_metadata
                    .keys()
                )
            )
        ),
        thresholds=(
            resolved_thresholds
        ),
        alerts=unique_alerts,
    )


# =============================================================================
# Completed run plus diagnostics
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class CompleteModelRunWithDiagnostics:
    """
    Exact completed model run plus one detached diagnostic report.
    """

    run: CompleteModelRun
    diagnostic_report: (
        CompleteModelDiagnosticReport
    )

    schema_version: str = (
        COMPLETE_MODEL_RUN_WITH_DIAGNOSTICS_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.run,
            CompleteModelRun,
        ):
            raise TypeError(
                "run must be a CompleteModelRun."
            )

        if not isinstance(
            self.diagnostic_report,
            CompleteModelDiagnosticReport,
        ):
            raise TypeError(
                "diagnostic_report must be a "
                "CompleteModelDiagnosticReport."
            )

        if (
            self
            .diagnostic_report
            .complete_model_run_fingerprint
            != self.run.fingerprint()
        ):
            raise ValueError(
                "diagnostic_report must describe the exact completed model "
                "run."
            )

        if (
            self
            .diagnostic_report
            .model_lineage_fingerprint
            != self
            .run
            .model_lineage_fingerprint
        ):
            raise ValueError(
                "diagnostic_report model lineage differs from the completed "
                "model run."
            )

        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    @property
    def public_output(
        self,
    ) -> Any:
        return self.run.public_output

    @property
    def prediction_mean(
        self,
    ) -> torch.Tensor:
        return self.run.prediction_mean

    @property
    def final_node_state(
        self,
    ) -> torch.Tensor:
        return self.run.final_node_state

    @property
    def alerts(
        self,
    ) -> tuple[str, ...]:
        return (
            self
            .diagnostic_report
            .alerts
        )


def attach_complete_model_diagnostics(
    run: CompleteModelRun,
    *,
    thresholds: ModelDiagnosticThresholds | None = None,
    report_name: str = "complete_model_diagnostic_report",
) -> CompleteModelRunWithDiagnostics:
    """Attach one detached report to an exact completed model run."""

    report = (
        build_complete_model_diagnostic_report(
            run,
            thresholds=thresholds,
            report_name=report_name,
        )
    )

    return CompleteModelRunWithDiagnostics(
        run=run,
        diagnostic_report=report,
    )


# Compact aliases.
ModelDiagnosticReport = (
    CompleteModelDiagnosticReport
)

ModelRunWithDiagnostics = (
    CompleteModelRunWithDiagnostics
)

build_model_diagnostic_report = (
    build_complete_model_diagnostic_report
)

diagnose_complete_model_run = (
    build_complete_model_diagnostic_report
)

attach_model_diagnostics = (
    attach_complete_model_diagnostics
)


__all__ = (
    # Public identity and policies.
    "MODEL_DIAGNOSTICS_IMPLEMENTATION_VERSION",
    "MODEL_DIAGNOSTIC_THRESHOLDS_SCHEMA_VERSION",
    "MODEL_TENSOR_DIAGNOSTIC_SCHEMA_VERSION",
    "MODEL_TRANSITION_DIAGNOSTIC_SCHEMA_VERSION",
    "MODEL_TARGET_DIAGNOSTIC_SCHEMA_VERSION",
    "COMPLETE_MODEL_DIAGNOSTIC_REPORT_SCHEMA_VERSION",
    "COMPLETE_MODEL_RUN_WITH_DIAGNOSTICS_SCHEMA_VERSION",
    "MODEL_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "MODEL_DIAGNOSTICS_TENSOR_POLICY",
    "MODEL_DIAGNOSTICS_TRANSITION_POLICY",
    "MODEL_DIAGNOSTICS_PREDICTION_POLICY",
    "MODEL_DIAGNOSTICS_MESSAGE_PASSING_POLICY",
    "MODEL_DIAGNOSTICS_ALERT_POLICY",
    "MODEL_DIAGNOSTICS_AFFECT_NUMERICAL_RESULTS",
    "MODEL_DIAGNOSTICS_RETAIN_AUTOGRAD_REFERENCES",
    "MODEL_DIAGNOSTICS_RETURN_TENSORS",
    "MODEL_DIAGNOSTICS_ESTABLISH_CAUSALITY",
    "MODEL_DIAGNOSTICS_ESTABLISH_FAITHFULNESS",
    "MODEL_DIAGNOSTICS_ESTABLISH_CALIBRATION",
    "MODEL_DIAGNOSTICS_ESTABLISH_IDENTIFIABILITY",
    "MODEL_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",
    # Tensor and transition names.
    "MODEL_DIAGNOSTIC_TENSOR_CURRENT_STATE",
    "MODEL_DIAGNOSTIC_TENSOR_HISTORY",
    "MODEL_DIAGNOSTIC_TENSOR_HAZARD_QUERY",
    "MODEL_DIAGNOSTIC_TENSOR_GENERIC_MEMORY",
    "MODEL_DIAGNOSTIC_TENSOR_HAZARD_MEMORY",
    "MODEL_DIAGNOSTIC_TENSOR_FUSED_STATE",
    "MODEL_DIAGNOSTIC_TENSOR_FINAL_STATE",
    "MODEL_DIAGNOSTIC_TENSOR_PREDICTION_MEAN",
    "MODEL_DIAGNOSTIC_TENSOR_COUNT_RATE",
    "MODEL_DIAGNOSTIC_TENSOR_RANKING_SCORE",
    "MODEL_DIAGNOSTIC_TRANSITION_CURRENT_TO_FUSION",
    "MODEL_DIAGNOSTIC_TRANSITION_FUSION_TO_MESSAGE_PASSING",
    "MODEL_DIAGNOSTIC_TRANSITION_STATE_TO_PREDICTION",
    "CANONICAL_MODEL_DIAGNOSTIC_TENSOR_NAMES",
    "CANONICAL_MODEL_DIAGNOSTIC_TRANSITION_NAMES",
    # Alerts and claim boundary.
    "MODEL_DIAGNOSTIC_ALERT_CURRENT_TO_FUSION_COLLAPSE",
    "MODEL_DIAGNOSTIC_ALERT_CURRENT_TO_FUSION_EXPLOSION",
    "MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_COLLAPSE",
    "MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_EXPLOSION",
    "MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_UPDATE_TINY",
    "MODEL_DIAGNOSTIC_ALERT_MESSAGE_PASSING_UPDATE_LARGE",
    "MODEL_DIAGNOSTIC_ALERT_DISABLED_PASSTHROUGH_IDENTITY_LOST",
    "MODEL_DIAGNOSTIC_ALERT_PREDICTION_SCALE_LARGE",
    "MODEL_DIAGNOSTIC_ALERT_PREDICTION_TARGET_NEAR_CONSTANT",
    "MODEL_DIAGNOSTIC_ALERT_ZERO_HISTORY_ROWS_PRESENT",
    "MODEL_DIAGNOSTIC_ALERT_INCOMPLETE_STACK_DEPTH_COVERAGE",
    "MODEL_DIAGNOSTIC_SCIENTIFIC_CLAIMS",
    # Diagnostic schemas.
    "ModelDiagnosticThresholds",
    "ModelTensorDiagnostic",
    "ModelTransitionDiagnostic",
    "ModelTargetDiagnostic",
    "CompleteModelDiagnosticReport",
    "ModelDiagnosticReport",
    "CompleteModelRunWithDiagnostics",
    "ModelRunWithDiagnostics",
    # Public assembly helpers.
    "summarize_model_tensor",
    "summarize_model_transition",
    "summarize_prediction_targets",
    "build_complete_model_diagnostic_report",
    "build_model_diagnostic_report",
    "diagnose_complete_model_run",
    "attach_complete_model_diagnostics",
    "attach_model_diagnostics",
)
