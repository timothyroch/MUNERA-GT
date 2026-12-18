"""
Detached diagnostics for completed Phase 7 Transformer encoder runs.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    diagnostics.py

The diagnostic boundary is intentionally post hoc:

    TransformerSequenceEncoder + TransformerEncoderRun
        -> TransformerEncoderDiagnostics

The module never reruns the encoder and never reconstructs attention
probabilities from output activations.

Availability boundary
---------------------
Always available:

- source-node and history-length statistics;
- explicitly declared all-features-missing timestep count;
- final-output finiteness, padding leakage, and norm summaries;
- all-zero shortcut and attention execution status;
- module parameter counts.

Available only when summary or full attention traces were retained and
probabilities were actually computed:

- entropy;
- normalized entropy;
- maximum-probability concentration;
- row-normalization error;
- invalid-key, padded-query, and causal-future leakage;
- near-one-hot fraction.

Unavailable attention metrics are ``None``. They are never fabricated from
the encoded output.

Compatibility boundary
----------------------
Diagnostics validate that:

- the module is a ``TransformerSequenceEncoder``;
- the run was produced by the same mathematical architecture;
- configured model/layer/head dimensions match execution metadata and traces;
- trace counts and per-layer row counts match the source history.

The current parameter values are deliberately not compared with the historical
run. A module may legitimately have been updated after the run was produced.
Explicit parameter snapshot validation remains a separate provenance operation.

Data boundary
-------------
Diagnostic dataclasses are immutable and tensor-free. They contain only Python
scalars, strings, controlled enum values, and tuples of other tensor-free
diagnostic records.

Interpretation
--------------
Attention diagnostics describe concentration and numerical integrity of model
internals. They are not feature importance, causal explanation, mechanistic
evidence, or calibrated uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from hashlib import sha256
import json
import math
from typing import Any, Final, Self

import torch

from ._provenance import (
    count_module_parameters,
    transformer_architecture_fingerprint,
)
from .schemas import (
    TransformerAttentionDirection,
    TransformerAttentionExecutionPath,
    TransformerEncoderRun,
    TransformerTracePolicy,
)
from .transformer_encoder import (
    TRANSFORMER_SEQUENCE_ENCODER_IMPLEMENTATION_VERSION,
    TransformerSequenceEncoder,
)


# =============================================================================
# Module identity and frozen diagnostic policies
# =============================================================================


TRANSFORMER_DIAGNOSTICS_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TRANSFORMER_LAYER_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"

TRANSFORMER_ENCODER_DIAGNOSTICS_SCHEMA_VERSION: Final[str] = "0.1"

TRANSFORMER_DIAGNOSTICS_ATTENTION_AVERAGING_POLICY: Final[str] = (
    "valid_query_count_weighted_layer_means"
)

TRANSFORMER_DIAGNOSTICS_ATTENTION_MAXIMUM_POLICY: Final[str] = (
    "maximum_across_computed_layers"
)

TRANSFORMER_DIAGNOSTICS_MISSINGNESS_POLICY: Final[str] = (
    "count_explicit_all_features_missing_valid_timesteps_only"
)

TRANSFORMER_DIAGNOSTICS_OUTPUT_NORM_POLICY: Final[str] = (
    "euclidean_norm_per_valid_node_timestep"
)

TRANSFORMER_DIAGNOSTICS_NO_VALID_OUTPUT_POLICY: Final[str] = (
    "zero_mean_and_maximum_output_norm"
)

TRANSFORMER_DIAGNOSTICS_TRACE_MEMORY_POLICY: Final[str] = (
    "retained_full_probability_tensor_storage_only"
)

TRANSFORMER_DIAGNOSTICS_PARAMETER_POLICY: Final[str] = (
    "count_current_module_parameters_without_requiring_snapshot_equality"
)

TRANSFORMER_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "descriptive_numerical_and_attention_concentration_diagnostics_not_causal_explanation"
)


# =============================================================================
# Generic scalar validation and fingerprints
# =============================================================================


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
            f"{name} must be nonempty."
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
            f"{name} must be a Boolean."
        )


def _require_nonnegative_int(
    name: str,
    value: int,
) -> None:
    if isinstance(
        value,
        bool,
    ) or not isinstance(
        value,
        int,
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

    if value == 0:
        raise ValueError(
            f"{name} must be strictly positive."
        )


def _require_nonnegative_finite_float(
    name: str,
    value: int | float,
) -> float:
    if isinstance(
        value,
        bool,
    ) or not isinstance(
        value,
        (
            int,
            float,
        ),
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

    if converted < 0.0:
        raise ValueError(
            f"{name} must be nonnegative."
        )

    return converted


def _require_optional_nonnegative_finite_float(
    name: str,
    value: int | float | None,
) -> float | None:
    if value is None:
        return None

    return _require_nonnegative_finite_float(
        name,
        value,
    )


def _require_optional_unit_interval(
    name: str,
    value: int | float | None,
) -> float | None:
    converted = _require_optional_nonnegative_finite_float(
        name,
        value,
    )

    if converted is not None and converted > 1.0:
        raise ValueError(
            f"{name} must lie in [0, 1]."
        )

    return converted


def _normalize_trace_policy(
    value: TransformerTracePolicy | str,
) -> TransformerTracePolicy:
    if isinstance(
        value,
        TransformerTracePolicy,
    ):
        return value

    try:
        return TransformerTracePolicy(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TransformerTracePolicy
        )
        raise ValueError(
            f"Unknown Transformer trace policy {value!r}; "
            f"expected one of {allowed}."
        ) from error


def _normalize_execution_path(
    value: TransformerAttentionExecutionPath | str,
) -> TransformerAttentionExecutionPath:
    if isinstance(
        value,
        TransformerAttentionExecutionPath,
    ):
        return value

    try:
        return TransformerAttentionExecutionPath(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TransformerAttentionExecutionPath
        )
        raise ValueError(
            f"Unknown Transformer attention execution path {value!r}; "
            f"expected one of {allowed}."
        ) from error


def _fingerprint(
    payload: dict[str, Any],
) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(
            ",",
            ":",
        ),
        ensure_ascii=True,
        allow_nan=False,
    ).encode(
        "utf-8"
    )

    return sha256(
        serialized
    ).hexdigest()


# =============================================================================
# Per-layer tensor-free attention diagnostics
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerLayerAttentionDiagnostics:
    """
    Tensor-free attention diagnostics for one Transformer layer.

    Probability-derived metrics are ``None`` when attention probabilities were
    not computed, including all-zero-history placeholder traces.
    """

    layer_index: int
    valid_query_count: int

    mean_entropy: float | None
    mean_normalized_entropy: float | None
    mean_max_probability: float | None

    maximum_row_normalization_error: float | None
    maximum_invalid_key_mass: float | None
    maximum_padded_query_mass: float | None
    maximum_future_mass: float | None

    near_one_hot_fraction: float | None
    near_one_hot_threshold: float

    contains_computed_probabilities: bool
    full_probability_tensor_retained: bool

    full_probability_element_count: int
    full_probability_bytes: int

    schema_version: str = (
        TRANSFORMER_LAYER_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_nonnegative_int(
            "layer_index",
            self.layer_index,
        )
        _require_nonnegative_int(
            "valid_query_count",
            self.valid_query_count,
        )
        _require_boolean(
            "contains_computed_probabilities",
            self.contains_computed_probabilities,
        )
        _require_boolean(
            "full_probability_tensor_retained",
            self.full_probability_tensor_retained,
        )
        _require_nonnegative_int(
            "full_probability_element_count",
            self.full_probability_element_count,
        )
        _require_nonnegative_int(
            "full_probability_bytes",
            self.full_probability_bytes,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        mean_entropy = _require_optional_nonnegative_finite_float(
            "mean_entropy",
            self.mean_entropy,
        )
        mean_normalized_entropy = _require_optional_unit_interval(
            "mean_normalized_entropy",
            self.mean_normalized_entropy,
        )
        mean_max_probability = _require_optional_unit_interval(
            "mean_max_probability",
            self.mean_max_probability,
        )
        maximum_row_normalization_error = (
            _require_optional_nonnegative_finite_float(
                "maximum_row_normalization_error",
                self.maximum_row_normalization_error,
            )
        )
        maximum_invalid_key_mass = (
            _require_optional_nonnegative_finite_float(
                "maximum_invalid_key_mass",
                self.maximum_invalid_key_mass,
            )
        )
        maximum_padded_query_mass = (
            _require_optional_nonnegative_finite_float(
                "maximum_padded_query_mass",
                self.maximum_padded_query_mass,
            )
        )
        maximum_future_mass = (
            _require_optional_nonnegative_finite_float(
                "maximum_future_mass",
                self.maximum_future_mass,
            )
        )
        near_one_hot_fraction = _require_optional_unit_interval(
            "near_one_hot_fraction",
            self.near_one_hot_fraction,
        )
        near_one_hot_threshold = _require_optional_unit_interval(
            "near_one_hot_threshold",
            self.near_one_hot_threshold,
        )

        assert near_one_hot_threshold is not None

        probability_metrics = (
            mean_entropy,
            mean_normalized_entropy,
            mean_max_probability,
            maximum_row_normalization_error,
            maximum_invalid_key_mass,
            maximum_padded_query_mass,
            near_one_hot_fraction,
        )

        if self.contains_computed_probabilities:
            if self.valid_query_count <= 0:
                raise ValueError(
                    "Computed attention diagnostics require a positive "
                    "valid_query_count."
                )

            if any(
                value is None
                for value in probability_metrics
            ):
                raise ValueError(
                    "Computed attention diagnostics require every standard "
                    "probability metric."
                )
        else:
            if self.valid_query_count != 0:
                raise ValueError(
                    "Uncomputed attention diagnostics require "
                    "valid_query_count=0."
                )

            if any(
                value is not None
                for value in (
                    *probability_metrics,
                    maximum_future_mass,
                )
            ):
                raise ValueError(
                    "Probability-derived metrics must be None when "
                    "probabilities were not computed."
                )

        if self.full_probability_tensor_retained:
            if self.full_probability_element_count <= 0:
                raise ValueError(
                    "A retained full probability tensor requires a positive "
                    "element count."
                )

            if self.full_probability_bytes <= 0:
                raise ValueError(
                    "A retained full probability tensor requires positive "
                    "storage bytes."
                )
        else:
            if self.full_probability_element_count != 0:
                raise ValueError(
                    "No retained full probability tensor requires zero "
                    "element count."
                )

            if self.full_probability_bytes != 0:
                raise ValueError(
                    "No retained full probability tensor requires zero "
                    "storage bytes."
                )

        object.__setattr__(
            self,
            "mean_entropy",
            mean_entropy,
        )
        object.__setattr__(
            self,
            "mean_normalized_entropy",
            mean_normalized_entropy,
        )
        object.__setattr__(
            self,
            "mean_max_probability",
            mean_max_probability,
        )
        object.__setattr__(
            self,
            "maximum_row_normalization_error",
            maximum_row_normalization_error,
        )
        object.__setattr__(
            self,
            "maximum_invalid_key_mass",
            maximum_invalid_key_mass,
        )
        object.__setattr__(
            self,
            "maximum_padded_query_mass",
            maximum_padded_query_mass,
        )
        object.__setattr__(
            self,
            "maximum_future_mass",
            maximum_future_mass,
        )
        object.__setattr__(
            self,
            "near_one_hot_fraction",
            near_one_hot_fraction,
        )
        object.__setattr__(
            self,
            "near_one_hot_threshold",
            near_one_hot_threshold,
        )

    @property
    def has_probability_metrics(
        self,
    ) -> bool:
        return self.contains_computed_probabilities

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "layer_index": self.layer_index,
            "valid_query_count": self.valid_query_count,
            "mean_entropy": self.mean_entropy,
            "mean_normalized_entropy": self.mean_normalized_entropy,
            "mean_max_probability": self.mean_max_probability,
            "maximum_row_normalization_error": (
                self.maximum_row_normalization_error
            ),
            "maximum_invalid_key_mass": self.maximum_invalid_key_mass,
            "maximum_padded_query_mass": self.maximum_padded_query_mass,
            "maximum_future_mass": self.maximum_future_mass,
            "near_one_hot_fraction": self.near_one_hot_fraction,
            "near_one_hot_threshold": self.near_one_hot_threshold,
            "contains_computed_probabilities": (
                self.contains_computed_probabilities
            ),
            "full_probability_tensor_retained": (
                self.full_probability_tensor_retained
            ),
            "full_probability_element_count": (
                self.full_probability_element_count
            ),
            "full_probability_bytes": self.full_probability_bytes,
            "scientific_interpretation": (
                TRANSFORMER_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.semantic_dict()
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
# Complete tensor-free encoder diagnostics
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerEncoderDiagnostics:
    """
    Immutable tensor-free diagnostics for one completed Transformer run.
    """

    architecture_fingerprint: str

    num_nodes: int
    num_nonempty_nodes: int
    num_zero_history_nodes: int

    storage_sequence_length: int
    minimum_valid_length: int
    mean_valid_length: float
    maximum_valid_length: int

    feature_observation_mask_available: bool
    all_features_missing_valid_timestep_count: int

    nonfinite_final_output_count: int
    maximum_padded_output_magnitude: float
    mean_valid_output_norm: float
    maximum_valid_output_norm: float

    all_zero_history_short_circuit: bool
    attention_kernel_executed: bool

    attention_execution_path: (
        TransformerAttentionExecutionPath
        | str
    )

    trace_policy: (
        TransformerTracePolicy
        | str
    )

    num_layers: int
    num_heads: int

    parameter_count: int
    trainable_parameter_count: int

    layer_attention: tuple[
        TransformerLayerAttentionDiagnostics,
        ...,
    ]

    mean_entropy: float | None
    mean_normalized_entropy: float | None
    mean_max_probability: float | None

    maximum_row_normalization_error: float | None
    maximum_invalid_key_mass: float | None
    maximum_padded_query_mass: float | None
    maximum_future_mass: float | None

    near_one_hot_fraction: float | None

    full_trace_element_count: int
    full_trace_bytes: int

    schema_version: str = (
        TRANSFORMER_ENCODER_DIAGNOSTICS_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_nonempty_string(
            "architecture_fingerprint",
            self.architecture_fingerprint,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        for name, value in (
            (
                "num_nodes",
                self.num_nodes,
            ),
            (
                "num_nonempty_nodes",
                self.num_nonempty_nodes,
            ),
            (
                "num_zero_history_nodes",
                self.num_zero_history_nodes,
            ),
            (
                "storage_sequence_length",
                self.storage_sequence_length,
            ),
            (
                "minimum_valid_length",
                self.minimum_valid_length,
            ),
            (
                "maximum_valid_length",
                self.maximum_valid_length,
            ),
            (
                "all_features_missing_valid_timestep_count",
                self.all_features_missing_valid_timestep_count,
            ),
            (
                "nonfinite_final_output_count",
                self.nonfinite_final_output_count,
            ),
            (
                "num_layers",
                self.num_layers,
            ),
            (
                "num_heads",
                self.num_heads,
            ),
            (
                "parameter_count",
                self.parameter_count,
            ),
            (
                "trainable_parameter_count",
                self.trainable_parameter_count,
            ),
            (
                "full_trace_element_count",
                self.full_trace_element_count,
            ),
            (
                "full_trace_bytes",
                self.full_trace_bytes,
            ),
        ):
            _require_nonnegative_int(
                name,
                value,
            )

        _require_positive_int(
            "storage_sequence_length",
            self.storage_sequence_length,
        )
        _require_positive_int(
            "num_layers",
            self.num_layers,
        )
        _require_positive_int(
            "num_heads",
            self.num_heads,
        )

        for name, value in (
            (
                "feature_observation_mask_available",
                self.feature_observation_mask_available,
            ),
            (
                "all_zero_history_short_circuit",
                self.all_zero_history_short_circuit,
            ),
            (
                "attention_kernel_executed",
                self.attention_kernel_executed,
            ),
        ):
            _require_boolean(
                name,
                value,
            )

        mean_valid_length = _require_nonnegative_finite_float(
            "mean_valid_length",
            self.mean_valid_length,
        )
        maximum_padded_output_magnitude = (
            _require_nonnegative_finite_float(
                "maximum_padded_output_magnitude",
                self.maximum_padded_output_magnitude,
            )
        )
        mean_valid_output_norm = _require_nonnegative_finite_float(
            "mean_valid_output_norm",
            self.mean_valid_output_norm,
        )
        maximum_valid_output_norm = (
            _require_nonnegative_finite_float(
                "maximum_valid_output_norm",
                self.maximum_valid_output_norm,
            )
        )

        execution_path = _normalize_execution_path(
            self.attention_execution_path
        )
        trace_policy = _normalize_trace_policy(
            self.trace_policy
        )

        if (
            self.num_nonempty_nodes
            + self.num_zero_history_nodes
            != self.num_nodes
        ):
            raise ValueError(
                "Nonempty and zero-history node counts must partition "
                "num_nodes."
            )

        if self.minimum_valid_length > self.maximum_valid_length:
            raise ValueError(
                "minimum_valid_length cannot exceed maximum_valid_length."
            )

        if self.maximum_valid_length > self.storage_sequence_length:
            raise ValueError(
                "maximum_valid_length cannot exceed storage_sequence_length."
            )

        if mean_valid_length > float(
            self.storage_sequence_length
        ):
            raise ValueError(
                "mean_valid_length cannot exceed storage_sequence_length."
            )

        if self.trainable_parameter_count > self.parameter_count:
            raise ValueError(
                "trainable_parameter_count cannot exceed parameter_count."
            )

        if not isinstance(
            self.layer_attention,
            tuple,
        ):
            raise TypeError(
                "layer_attention must be a tuple."
            )

        for diagnostic in self.layer_attention:
            if not isinstance(
                diagnostic,
                TransformerLayerAttentionDiagnostics,
            ):
                raise TypeError(
                    "Every layer_attention item must be a "
                    "TransformerLayerAttentionDiagnostics."
                )

        observed_layer_indices = tuple(
            diagnostic.layer_index
            for diagnostic in self.layer_attention
        )

        if trace_policy == TransformerTracePolicy.NONE:
            if self.layer_attention:
                raise ValueError(
                    "trace_policy='none' requires no layer diagnostics."
                )
        else:
            expected_layer_indices = tuple(
                range(
                    self.num_layers
                )
            )

            if observed_layer_indices != expected_layer_indices:
                raise ValueError(
                    "Summary/full diagnostics require exactly one ordered "
                    "layer diagnostic per configured layer."
                )

        if self.all_zero_history_short_circuit:
            if self.num_nonempty_nodes != 0:
                raise ValueError(
                    "All-zero short circuit requires zero nonempty nodes."
                )

            if self.attention_kernel_executed:
                raise ValueError(
                    "All-zero short circuit cannot execute attention."
                )

            if (
                execution_path
                != TransformerAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
            ):
                raise ValueError(
                    "All-zero short circuit requires the matching execution "
                    "path."
                )
        else:
            if self.num_nonempty_nodes <= 0:
                raise ValueError(
                    "A non-short-circuit run requires a nonempty history."
                )

            if not self.attention_kernel_executed:
                raise ValueError(
                    "A non-short-circuit run must execute attention."
                )

            expected_path = (
                TransformerAttentionExecutionPath.SDPA_FAST
                if trace_policy == TransformerTracePolicy.NONE
                else TransformerAttentionExecutionPath.MANUAL_PROBABILITY
            )

            if execution_path != expected_path:
                raise ValueError(
                    "Attention execution path does not match trace policy."
                )

        aggregate_metrics = (
            self.mean_entropy,
            self.mean_normalized_entropy,
            self.mean_max_probability,
            self.maximum_row_normalization_error,
            self.maximum_invalid_key_mass,
            self.maximum_padded_query_mass,
            self.near_one_hot_fraction,
        )

        normalized_mean_entropy = (
            _require_optional_nonnegative_finite_float(
                "mean_entropy",
                self.mean_entropy,
            )
        )
        normalized_mean_normalized_entropy = (
            _require_optional_unit_interval(
                "mean_normalized_entropy",
                self.mean_normalized_entropy,
            )
        )
        normalized_mean_max_probability = (
            _require_optional_unit_interval(
                "mean_max_probability",
                self.mean_max_probability,
            )
        )
        normalized_maximum_row_normalization_error = (
            _require_optional_nonnegative_finite_float(
                "maximum_row_normalization_error",
                self.maximum_row_normalization_error,
            )
        )
        normalized_maximum_invalid_key_mass = (
            _require_optional_nonnegative_finite_float(
                "maximum_invalid_key_mass",
                self.maximum_invalid_key_mass,
            )
        )
        normalized_maximum_padded_query_mass = (
            _require_optional_nonnegative_finite_float(
                "maximum_padded_query_mass",
                self.maximum_padded_query_mass,
            )
        )
        normalized_maximum_future_mass = (
            _require_optional_nonnegative_finite_float(
                "maximum_future_mass",
                self.maximum_future_mass,
            )
        )
        normalized_near_one_hot_fraction = (
            _require_optional_unit_interval(
                "near_one_hot_fraction",
                self.near_one_hot_fraction,
            )
        )

        computed_layers = tuple(
            diagnostic
            for diagnostic in self.layer_attention
            if diagnostic.contains_computed_probabilities
        )

        if computed_layers:
            if any(
                value is None
                for value in aggregate_metrics
            ):
                raise ValueError(
                    "Computed layer diagnostics require aggregate attention "
                    "metrics."
                )
        else:
            if any(
                value is not None
                for value in (
                    *aggregate_metrics,
                    self.maximum_future_mass,
                )
            ):
                raise ValueError(
                    "Aggregate attention metrics must be None when no layer "
                    "contains computed probabilities."
                )

        expected_elements = sum(
            diagnostic.full_probability_element_count
            for diagnostic in self.layer_attention
        )
        expected_bytes = sum(
            diagnostic.full_probability_bytes
            for diagnostic in self.layer_attention
        )

        if self.full_trace_element_count != expected_elements:
            raise ValueError(
                "full_trace_element_count must equal the sum of retained "
                "layer trace elements."
            )

        if self.full_trace_bytes != expected_bytes:
            raise ValueError(
                "full_trace_bytes must equal the sum of retained layer trace "
                "storage."
            )

        object.__setattr__(
            self,
            "mean_valid_length",
            mean_valid_length,
        )
        object.__setattr__(
            self,
            "maximum_padded_output_magnitude",
            maximum_padded_output_magnitude,
        )
        object.__setattr__(
            self,
            "mean_valid_output_norm",
            mean_valid_output_norm,
        )
        object.__setattr__(
            self,
            "maximum_valid_output_norm",
            maximum_valid_output_norm,
        )
        object.__setattr__(
            self,
            "attention_execution_path",
            execution_path,
        )
        object.__setattr__(
            self,
            "trace_policy",
            trace_policy,
        )
        object.__setattr__(
            self,
            "mean_entropy",
            normalized_mean_entropy,
        )
        object.__setattr__(
            self,
            "mean_normalized_entropy",
            normalized_mean_normalized_entropy,
        )
        object.__setattr__(
            self,
            "mean_max_probability",
            normalized_mean_max_probability,
        )
        object.__setattr__(
            self,
            "maximum_row_normalization_error",
            normalized_maximum_row_normalization_error,
        )
        object.__setattr__(
            self,
            "maximum_invalid_key_mass",
            normalized_maximum_invalid_key_mass,
        )
        object.__setattr__(
            self,
            "maximum_padded_query_mass",
            normalized_maximum_padded_query_mass,
        )
        object.__setattr__(
            self,
            "maximum_future_mass",
            normalized_maximum_future_mass,
        )
        object.__setattr__(
            self,
            "near_one_hot_fraction",
            normalized_near_one_hot_fraction,
        )

    @property
    def has_attention_metrics(
        self,
    ) -> bool:
        return self.mean_entropy is not None

    @property
    def full_trace_retained(
        self,
    ) -> bool:
        return self.full_trace_element_count > 0

    @property
    def valid_timestep_count(
        self,
    ) -> int:
        return int(
            round(
                self.mean_valid_length
                * self.num_nodes
            )
        )

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "architecture_fingerprint": self.architecture_fingerprint,
            "num_nodes": self.num_nodes,
            "num_nonempty_nodes": self.num_nonempty_nodes,
            "num_zero_history_nodes": self.num_zero_history_nodes,
            "storage_sequence_length": self.storage_sequence_length,
            "minimum_valid_length": self.minimum_valid_length,
            "mean_valid_length": self.mean_valid_length,
            "maximum_valid_length": self.maximum_valid_length,
            "feature_observation_mask_available": (
                self.feature_observation_mask_available
            ),
            "all_features_missing_valid_timestep_count": (
                self.all_features_missing_valid_timestep_count
            ),
            "nonfinite_final_output_count": (
                self.nonfinite_final_output_count
            ),
            "maximum_padded_output_magnitude": (
                self.maximum_padded_output_magnitude
            ),
            "mean_valid_output_norm": self.mean_valid_output_norm,
            "maximum_valid_output_norm": self.maximum_valid_output_norm,
            "all_zero_history_short_circuit": (
                self.all_zero_history_short_circuit
            ),
            "attention_kernel_executed": self.attention_kernel_executed,
            "attention_execution_path": (
                self.attention_execution_path.value
            ),
            "trace_policy": self.trace_policy.value,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "parameter_count": self.parameter_count,
            "trainable_parameter_count": self.trainable_parameter_count,
            "layer_attention": [
                diagnostic.semantic_dict()
                for diagnostic in self.layer_attention
            ],
            "mean_entropy": self.mean_entropy,
            "mean_normalized_entropy": self.mean_normalized_entropy,
            "mean_max_probability": self.mean_max_probability,
            "maximum_row_normalization_error": (
                self.maximum_row_normalization_error
            ),
            "maximum_invalid_key_mass": self.maximum_invalid_key_mass,
            "maximum_padded_query_mass": self.maximum_padded_query_mass,
            "maximum_future_mass": self.maximum_future_mass,
            "near_one_hot_fraction": self.near_one_hot_fraction,
            "full_trace_element_count": self.full_trace_element_count,
            "full_trace_bytes": self.full_trace_bytes,
            "attention_averaging_policy": (
                TRANSFORMER_DIAGNOSTICS_ATTENTION_AVERAGING_POLICY
            ),
            "attention_maximum_policy": (
                TRANSFORMER_DIAGNOSTICS_ATTENTION_MAXIMUM_POLICY
            ),
            "missingness_policy": (
                TRANSFORMER_DIAGNOSTICS_MISSINGNESS_POLICY
            ),
            "output_norm_policy": (
                TRANSFORMER_DIAGNOSTICS_OUTPUT_NORM_POLICY
            ),
            "scientific_interpretation": (
                TRANSFORMER_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.semantic_dict()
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
# Module/run compatibility validation
# =============================================================================


def validate_transformer_diagnostics_compatibility(
    module: TransformerSequenceEncoder,
    run: TransformerEncoderRun,
) -> None:
    """
    Validate mathematical architecture and trace dimensions without rerunning.

    Current parameter values are intentionally not compared with the run.
    """

    if not isinstance(
        module,
        TransformerSequenceEncoder,
    ):
        raise TypeError(
            "module must be a TransformerSequenceEncoder."
        )

    if not isinstance(
        run,
        TransformerEncoderRun,
    ):
        raise TypeError(
            "run must be a TransformerEncoderRun."
        )

    expected_architecture_fingerprint = (
        transformer_architecture_fingerprint(
            module.config,
            implementation_version=(
                TRANSFORMER_SEQUENCE_ENCODER_IMPLEMENTATION_VERSION
            ),
        )
    )

    if (
        run.architecture_fingerprint
        != expected_architecture_fingerprint
    ):
        raise ValueError(
            "Transformer module and run architecture fingerprints do not "
            "match."
        )

    metadata = run.execution_metadata
    source_history = run.public_output.source_history
    config = module.config

    if metadata.num_layers != config.num_layers:
        raise ValueError(
            "Execution metadata num_layers does not match module config."
        )

    if metadata.num_heads != config.num_heads:
        raise ValueError(
            "Execution metadata num_heads does not match module config."
        )

    if run.hidden_dim != config.model_dim:
        raise ValueError(
            "Run hidden dimension does not match module model_dim."
        )

    if source_history.feature_dim != config.input_dim:
        raise ValueError(
            "Run source feature dimension does not match module input_dim."
        )

    expected_trace_count = (
        0
        if metadata.trace_policy == TransformerTracePolicy.NONE
        else config.num_layers
    )

    if len(
        run.layer_traces
    ) != expected_trace_count:
        raise ValueError(
            "Run layer trace count does not match trace policy and module "
            "num_layers."
        )

    expected_indices = tuple(
        range(
            expected_trace_count
        )
    )
    observed_indices = tuple(
        trace.layer_index
        for trace in run.layer_traces
    )

    if observed_indices != expected_indices:
        raise ValueError(
            "Run layer trace indices do not match configured layer order."
        )

    expected_valid_query_count = (
        0
        if metadata.all_zero_history_short_circuit
        else metadata.total_valid_timestep_count
        * config.num_heads
    )

    for trace in run.layer_traces:
        attention = trace.attention
        summary = attention.summary

        if attention.trace_policy != metadata.trace_policy:
            raise ValueError(
                "Layer trace policy does not match execution metadata."
            )

        if attention.contains_computed_probabilities:
            if summary.valid_query_count != expected_valid_query_count:
                raise ValueError(
                    "Layer attention valid_query_count does not match "
                    "configured head count and source valid timesteps."
                )
        elif summary.valid_query_count != 0:
            raise ValueError(
                "Uncomputed layer attention diagnostics require zero valid "
                "query count."
            )

        probabilities = attention.probabilities

        if probabilities is not None:
            expected_shape = (
                run.node_count,
                config.num_heads,
                run.sequence_length,
                run.sequence_length,
            )

            if tuple(
                probabilities.shape
            ) != expected_shape:
                raise ValueError(
                    "Full attention trace shape does not match configured "
                    "layer/head/source dimensions."
                )


# =============================================================================
# Diagnostic extraction helpers
# =============================================================================


def _history_length_statistics(
    run: TransformerEncoderRun,
) -> tuple[
    int,
    float,
    int,
]:
    lengths = run.execution_metadata.history_lengths

    if lengths.numel() == 0:
        return (
            0,
            0.0,
            0,
        )

    return (
        int(
            lengths.min().item()
        ),
        float(
            lengths.to(
                dtype=torch.float64
            ).mean().item()
        ),
        int(
            lengths.max().item()
        ),
    )


def _all_features_missing_valid_timestep_count(
    run: TransformerEncoderRun,
) -> tuple[
    bool,
    int,
]:
    source_history = run.public_output.source_history
    observed = source_history.feature_observed_mask

    if observed is None:
        return (
            False,
            0,
        )

    all_missing = (
        source_history.timestep_mask
        & ~observed.any(
            dim=-1
        )
    )

    return (
        True,
        int(
            all_missing.sum().item()
        ),
    )


def _output_diagnostics(
    run: TransformerEncoderRun,
) -> tuple[
    int,
    float,
    float,
    float,
]:
    output = run.public_output.encoded_sequence
    timestep_mask = run.public_output.source_history.timestep_mask

    nonfinite_count = int(
        (
            ~torch.isfinite(
                output
            )
        ).sum().item()
    )

    padded_values = output.masked_select(
        (~timestep_mask)
        .unsqueeze(
            -1
        )
        .expand_as(
            output
        )
    )

    if padded_values.numel() == 0:
        maximum_padded_output_magnitude = 0.0
    else:
        maximum_padded_output_magnitude = float(
            padded_values.abs().max().item()
        )

    valid_values = output.masked_select(
        timestep_mask
        .unsqueeze(
            -1
        )
        .expand_as(
            output
        )
    )

    if valid_values.numel() == 0:
        return (
            nonfinite_count,
            maximum_padded_output_magnitude,
            0.0,
            0.0,
        )

    valid_values = valid_values.reshape(
        -1,
        output.shape[-1],
    )
    norms = torch.linalg.vector_norm(
        valid_values,
        ord=2,
        dim=-1,
    )

    return (
        nonfinite_count,
        maximum_padded_output_magnitude,
        float(
            norms.mean().item()
        ),
        float(
            norms.max().item()
        ),
    )


def _layer_diagnostics(
    run: TransformerEncoderRun,
) -> tuple[
    TransformerLayerAttentionDiagnostics,
    ...,
]:
    diagnostics: list[
        TransformerLayerAttentionDiagnostics
    ] = []

    for layer_trace in run.layer_traces:
        attention = layer_trace.attention
        summary = attention.summary
        probabilities = attention.probabilities

        if probabilities is None:
            retained = False
            element_count = 0
            storage_bytes = 0
        else:
            retained = True
            element_count = int(
                probabilities.numel()
            )
            storage_bytes = (
                element_count
                * int(
                    probabilities.element_size()
                )
            )

        diagnostics.append(
            TransformerLayerAttentionDiagnostics(
                layer_index=layer_trace.layer_index,
                valid_query_count=summary.valid_query_count,
                mean_entropy=summary.mean_entropy,
                mean_normalized_entropy=(
                    summary.mean_normalized_entropy
                ),
                mean_max_probability=(
                    summary.mean_max_probability
                ),
                maximum_row_normalization_error=(
                    summary.maximum_row_normalization_error
                ),
                maximum_invalid_key_mass=(
                    summary.maximum_invalid_key_mass
                ),
                maximum_padded_query_mass=(
                    summary.maximum_padded_query_mass
                ),
                maximum_future_mass=(
                    summary.maximum_future_mass
                ),
                near_one_hot_fraction=(
                    summary.near_one_hot_fraction
                ),
                near_one_hot_threshold=(
                    summary.near_one_hot_threshold
                ),
                contains_computed_probabilities=(
                    attention.contains_computed_probabilities
                ),
                full_probability_tensor_retained=retained,
                full_probability_element_count=element_count,
                full_probability_bytes=storage_bytes,
            )
        )

    return tuple(
        diagnostics
    )


def _weighted_layer_mean(
    layers: tuple[
        TransformerLayerAttentionDiagnostics,
        ...,
    ],
    attribute_name: str,
) -> float | None:
    numerator = 0.0
    denominator = 0

    for layer in layers:
        if not layer.contains_computed_probabilities:
            continue

        value = getattr(
            layer,
            attribute_name,
        )

        if value is None:
            raise RuntimeError(
                f"Computed layer is missing diagnostic {attribute_name!r}."
            )

        numerator += (
            float(
                value
            )
            * layer.valid_query_count
        )
        denominator += layer.valid_query_count

    if denominator == 0:
        return None

    return numerator / denominator


def _maximum_layer_metric(
    layers: tuple[
        TransformerLayerAttentionDiagnostics,
        ...,
    ],
    attribute_name: str,
) -> float | None:
    values: list[float] = []

    for layer in layers:
        if not layer.contains_computed_probabilities:
            continue

        value = getattr(
            layer,
            attribute_name,
        )

        if value is not None:
            values.append(
                float(
                    value
                )
            )

    if not values:
        return None

    return max(
        values
    )


def _aggregate_attention_diagnostics(
    layers: tuple[
        TransformerLayerAttentionDiagnostics,
        ...,
    ],
    *,
    attention_direction: TransformerAttentionDirection,
) -> tuple[
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    mean_entropy = _weighted_layer_mean(
        layers,
        "mean_entropy",
    )
    mean_normalized_entropy = _weighted_layer_mean(
        layers,
        "mean_normalized_entropy",
    )
    mean_max_probability = _weighted_layer_mean(
        layers,
        "mean_max_probability",
    )
    near_one_hot_fraction = _weighted_layer_mean(
        layers,
        "near_one_hot_fraction",
    )

    maximum_row_normalization_error = _maximum_layer_metric(
        layers,
        "maximum_row_normalization_error",
    )
    maximum_invalid_key_mass = _maximum_layer_metric(
        layers,
        "maximum_invalid_key_mass",
    )
    maximum_padded_query_mass = _maximum_layer_metric(
        layers,
        "maximum_padded_query_mass",
    )

    if attention_direction == TransformerAttentionDirection.CAUSAL:
        maximum_future_mass = _maximum_layer_metric(
            layers,
            "maximum_future_mass",
        )
    else:
        maximum_future_mass = None

    return (
        mean_entropy,
        mean_normalized_entropy,
        mean_max_probability,
        maximum_row_normalization_error,
        maximum_invalid_key_mass,
        maximum_padded_query_mass,
        maximum_future_mass,
        near_one_hot_fraction,
    )


# =============================================================================
# Public diagnostic API
# =============================================================================


def compute_transformer_encoder_diagnostics(
    module: TransformerSequenceEncoder,
    run: TransformerEncoderRun,
) -> TransformerEncoderDiagnostics:
    """
    Compute detached diagnostics without rerunning or mutating the encoder.

    The current module parameter values may differ from the historical run.
    Only mathematical architecture compatibility and current parameter counts
    are required.
    """

    validate_transformer_diagnostics_compatibility(
        module,
        run,
    )

    metadata = run.execution_metadata

    (
        minimum_valid_length,
        mean_valid_length,
        maximum_valid_length,
    ) = _history_length_statistics(
        run
    )

    (
        feature_observation_mask_available,
        all_features_missing_valid_timestep_count,
    ) = _all_features_missing_valid_timestep_count(
        run
    )

    (
        nonfinite_final_output_count,
        maximum_padded_output_magnitude,
        mean_valid_output_norm,
        maximum_valid_output_norm,
    ) = _output_diagnostics(
        run
    )

    parameter_count, trainable_parameter_count = (
        count_module_parameters(
            module
        )
    )

    layer_attention = _layer_diagnostics(
        run
    )

    (
        mean_entropy,
        mean_normalized_entropy,
        mean_max_probability,
        maximum_row_normalization_error,
        maximum_invalid_key_mass,
        maximum_padded_query_mass,
        maximum_future_mass,
        near_one_hot_fraction,
    ) = _aggregate_attention_diagnostics(
        layer_attention,
        attention_direction=metadata.attention_direction,
    )

    full_trace_element_count = sum(
        diagnostic.full_probability_element_count
        for diagnostic in layer_attention
    )
    full_trace_bytes = sum(
        diagnostic.full_probability_bytes
        for diagnostic in layer_attention
    )

    return TransformerEncoderDiagnostics(
        architecture_fingerprint=run.architecture_fingerprint,
        num_nodes=run.node_count,
        num_nonempty_nodes=metadata.nonempty_node_count,
        num_zero_history_nodes=metadata.zero_history_count,
        storage_sequence_length=run.sequence_length,
        minimum_valid_length=minimum_valid_length,
        mean_valid_length=mean_valid_length,
        maximum_valid_length=maximum_valid_length,
        feature_observation_mask_available=(
            feature_observation_mask_available
        ),
        all_features_missing_valid_timestep_count=(
            all_features_missing_valid_timestep_count
        ),
        nonfinite_final_output_count=(
            nonfinite_final_output_count
        ),
        maximum_padded_output_magnitude=(
            maximum_padded_output_magnitude
        ),
        mean_valid_output_norm=mean_valid_output_norm,
        maximum_valid_output_norm=maximum_valid_output_norm,
        all_zero_history_short_circuit=(
            metadata.all_zero_history_short_circuit
        ),
        attention_kernel_executed=(
            metadata.attention_kernel_executed
        ),
        attention_execution_path=(
            metadata.attention_execution_path
        ),
        trace_policy=metadata.trace_policy,
        num_layers=metadata.num_layers,
        num_heads=metadata.num_heads,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
        layer_attention=layer_attention,
        mean_entropy=mean_entropy,
        mean_normalized_entropy=mean_normalized_entropy,
        mean_max_probability=mean_max_probability,
        maximum_row_normalization_error=(
            maximum_row_normalization_error
        ),
        maximum_invalid_key_mass=maximum_invalid_key_mass,
        maximum_padded_query_mass=maximum_padded_query_mass,
        maximum_future_mass=maximum_future_mass,
        near_one_hot_fraction=near_one_hot_fraction,
        full_trace_element_count=full_trace_element_count,
        full_trace_bytes=full_trace_bytes,
    )


def diagnose_transformer_encoder_run(
    module: TransformerSequenceEncoder,
    run: TransformerEncoderRun,
) -> TransformerEncoderDiagnostics:
    """Readable alias for ``compute_transformer_encoder_diagnostics``."""

    return compute_transformer_encoder_diagnostics(
        module,
        run,
    )


# Compact aliases for local and downstream code.
TransformerDiagnostics = TransformerEncoderDiagnostics
TransformerLayerDiagnostics = TransformerLayerAttentionDiagnostics
compute_transformer_diagnostics = compute_transformer_encoder_diagnostics
diagnose_transformer_run = diagnose_transformer_encoder_run


# =============================================================================
# Public module surface
# =============================================================================


__all__ = (
    # Identity and frozen policies.
    "TRANSFORMER_DIAGNOSTICS_IMPLEMENTATION_VERSION",
    "TRANSFORMER_LAYER_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION",
    "TRANSFORMER_ENCODER_DIAGNOSTICS_SCHEMA_VERSION",
    "TRANSFORMER_DIAGNOSTICS_ATTENTION_AVERAGING_POLICY",
    "TRANSFORMER_DIAGNOSTICS_ATTENTION_MAXIMUM_POLICY",
    "TRANSFORMER_DIAGNOSTICS_MISSINGNESS_POLICY",
    "TRANSFORMER_DIAGNOSTICS_OUTPUT_NORM_POLICY",
    "TRANSFORMER_DIAGNOSTICS_NO_VALID_OUTPUT_POLICY",
    "TRANSFORMER_DIAGNOSTICS_TRACE_MEMORY_POLICY",
    "TRANSFORMER_DIAGNOSTICS_PARAMETER_POLICY",
    "TRANSFORMER_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",

    # Immutable diagnostic records.
    "TransformerLayerAttentionDiagnostics",
    "TransformerEncoderDiagnostics",

    # Compatibility and computation.
    "validate_transformer_diagnostics_compatibility",
    "compute_transformer_encoder_diagnostics",
    "diagnose_transformer_encoder_run",

    # Compact aliases.
    "TransformerDiagnostics",
    "TransformerLayerDiagnostics",
    "compute_transformer_diagnostics",
    "diagnose_transformer_run",
)
