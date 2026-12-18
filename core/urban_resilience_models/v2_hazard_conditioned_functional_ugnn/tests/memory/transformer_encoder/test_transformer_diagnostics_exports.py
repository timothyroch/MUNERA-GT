"""
Consolidated Phase 7 tests for diagnostics and package exports.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    transformer_encoder/
                        test_transformer_diagnostics_exports.py

Modules under test:
    memory/transformer_encoder/diagnostics.py
    memory/transformer_encoder/__init__.py

The suite validates:

- tensor-free immutable diagnostic records;
- no-trace, summary, full-trace, and all-zero diagnostics;
- weighted attention aggregation and maximum leakage aggregation;
- explicit missingness counting and output norm summaries;
- full-trace storage accounting;
- architecture compatibility without requiring parameter equality;
- deterministic semantic dictionaries and fingerprints;
- alias and signature stability;
- package-level re-exports;
- private helper exclusion;
- duplicate-free ``__all__``;
- import-time absence of model construction.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from dataclasses import fields
import importlib
import inspect
import math
from typing import Any

import pytest
import torch

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder as transformer_encoder_package
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.diagnostics as diagnostics_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    TransformerPositionalEncodingKind,
    TransformerSequenceEncoderConfig,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.history_inputs import (
    HistoricalSequenceInputs,
    HistoryZeroLengthPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.provenance import (
    MemorySourceProvenance,
    TemporalFeatureAxis,
    TemporalNodeAxis,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_coordinates import (
    RelativeTemporalCoordinates,
    TemporalPaddingDirection,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.diagnostics import (
    TRANSFORMER_DIAGNOSTICS_ATTENTION_AVERAGING_POLICY,
    TRANSFORMER_DIAGNOSTICS_ATTENTION_MAXIMUM_POLICY,
    TRANSFORMER_DIAGNOSTICS_IMPLEMENTATION_VERSION,
    TRANSFORMER_DIAGNOSTICS_MISSINGNESS_POLICY,
    TRANSFORMER_DIAGNOSTICS_NO_VALID_OUTPUT_POLICY,
    TRANSFORMER_DIAGNOSTICS_OUTPUT_NORM_POLICY,
    TRANSFORMER_DIAGNOSTICS_PARAMETER_POLICY,
    TRANSFORMER_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    TRANSFORMER_DIAGNOSTICS_TRACE_MEMORY_POLICY,
    TRANSFORMER_ENCODER_DIAGNOSTICS_SCHEMA_VERSION,
    TRANSFORMER_LAYER_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION,
    TransformerDiagnostics,
    TransformerEncoderDiagnostics,
    TransformerLayerAttentionDiagnostics,
    TransformerLayerDiagnostics,
    compute_transformer_diagnostics,
    compute_transformer_encoder_diagnostics,
    diagnose_transformer_encoder_run,
    diagnose_transformer_run,
    validate_transformer_diagnostics_compatibility,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.schemas import (
    TransformerAttentionExecutionPath,
    TransformerTracePolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.transformer_encoder.transformer_encoder import (
    TransformerSequenceEncoder,
)


T = 5
D = 3
MODEL_DIM = 8
HEADS = 2
LAYERS = 2
FF_DIM = 24


# =============================================================================
# Shared factories
# =============================================================================


def _mask_from_lengths(
    lengths: torch.Tensor,
    *,
    padding_direction: TemporalPaddingDirection,
) -> torch.Tensor:
    slots = torch.arange(
        T,
        dtype=torch.long,
        device=lengths.device,
    ).unsqueeze(0)

    if padding_direction == TemporalPaddingDirection.RIGHT:
        return slots < lengths.unsqueeze(1)

    if padding_direction == TemporalPaddingDirection.LEFT:
        return slots >= (
            T - lengths
        ).unsqueeze(1)

    if bool(
        torch.any(
            lengths != T
        ).item()
    ):
        raise ValueError(
            "NONE padding requires full-length histories."
        )

    return torch.ones(
        int(lengths.numel()),
        T,
        dtype=torch.bool,
        device=lengths.device,
    )


def _history(
    *,
    lengths: tuple[int, ...] = (3, 0, 5, 2),
    padding_direction: TemporalPaddingDirection = TemporalPaddingDirection.RIGHT,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    include_observed_mask: bool = False,
    all_missing_valid_positions: tuple[tuple[int, int], ...] = (),
    source_suffix: str = "base",
) -> HistoricalSequenceInputs:
    length_tensor = torch.tensor(
        lengths,
        dtype=torch.long,
        device=device,
    )
    node_count = int(
        length_tensor.numel()
    )
    mask = _mask_from_lengths(
        length_tensor,
        padding_direction=padding_direction,
    )

    values = torch.zeros(
        node_count,
        T,
        D,
        dtype=dtype,
        device=device,
    )
    coordinates = torch.zeros(
        node_count,
        T,
        dtype=dtype,
        device=device,
    )

    for node_index in range(
        node_count
    ):
        valid_slots = torch.nonzero(
            mask[node_index],
            as_tuple=False,
        ).flatten()
        valid_length = int(
            valid_slots.numel()
        )

        for logical_index, source_slot in enumerate(
            valid_slots.tolist()
        ):
            base = (
                100.0 * node_index
                + 10.0 * logical_index
            )
            values[
                node_index,
                source_slot,
            ] = torch.tensor(
                (
                    base + 1.0,
                    base + 2.0,
                    base + 3.0,
                ),
                dtype=dtype,
                device=device,
            )
            coordinates[
                node_index,
                source_slot,
            ] = float(
                logical_index - valid_length
            )

    if include_observed_mask:
        observed = (
            mask
            .unsqueeze(
                -1
            )
            .expand(
                node_count,
                T,
                D,
            )
            .clone()
        )

        for node_index, source_slot in all_missing_valid_positions:
            if not bool(
                mask[
                    node_index,
                    source_slot,
                ].item()
            ):
                raise ValueError(
                    "Requested all-missing position must be valid."
                )

            observed[
                node_index,
                source_slot,
            ] = False
    else:
        observed = None

    return HistoricalSequenceInputs(
        history=values,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=tuple(
                f"node-{index}"
                for index in range(
                    node_count
                )
            ),
            node_batch_index=torch.zeros(
                node_count,
                dtype=torch.long,
                device=device,
            ),
            graph_count=1,
            graph_ids=("graph-0",),
            source_fingerprint=(
                f"diagnostics-node-axis-{source_suffix}"
            ),
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=("feature-0", "feature-1", "feature-2"),
            source_fingerprint=(
                f"diagnostics-feature-axis-{source_suffix}"
            ),
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="diagnostics-test-panel",
            source_kind="historical-node-sequence",
            source_fingerprint=(
                f"diagnostics-source-{source_suffix}"
            ),
            preprocessing_fingerprint=(
                f"diagnostics-preprocessing-{source_suffix}"
            ),
        ),
        feature_observed_mask=observed,
        padding_direction=padding_direction,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            if any(
                length == 0
                for length in lengths
            )
            else HistoryZeroLengthPolicy.ERROR
        ),
    )


def _config(
    *,
    num_layers: int = LAYERS,
    num_heads: int = HEADS,
    model_dim: int = MODEL_DIM,
    positional_encoding: TransformerPositionalEncodingKind = (
        TransformerPositionalEncodingKind.SINUSOIDAL
    ),
    max_sequence_length: int | None = None,
    causal_attention: bool = True,
) -> TransformerSequenceEncoderConfig:
    return TransformerSequenceEncoderConfig(
        input_dim=D,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        feed_forward_dim=max(
            FF_DIM,
            model_dim,
        ),
        dropout=0.0,
        attention_dropout=0.0,
        positional_encoding=positional_encoding,
        causal_attention=causal_attention,
        norm_first=True,
        use_bias=True,
        max_sequence_length=max_sequence_length,
    )


def _encoder(
    config: TransformerSequenceEncoderConfig | None = None,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> TransformerSequenceEncoder:
    if config is None:
        config = _config()

    encoder = TransformerSequenceEncoder(
        config
    ).to(
        device=device,
        dtype=dtype,
    )
    encoder.eval()
    return encoder


def _diagnostics(
    trace_policy: TransformerTracePolicy | str,
    *,
    source: HistoricalSequenceInputs | None = None,
    config: TransformerSequenceEncoderConfig | None = None,
) -> tuple[
    TransformerSequenceEncoder,
    Any,
    TransformerEncoderDiagnostics,
]:
    if source is None:
        source = _history()

    encoder = _encoder(
        config,
        dtype=source.dtype,
        device=source.device,
    )
    run = encoder(
        source,
        trace_policy=trace_policy,
    )
    diagnostic = compute_transformer_encoder_diagnostics(
        encoder,
        run,
    )
    return (
        encoder,
        run,
        diagnostic,
    )


def _assert_tensor_free(
    value: Any,
) -> None:
    if isinstance(
        value,
        torch.Tensor,
    ):
        raise AssertionError(
            "Diagnostic values must not contain tensors."
        )

    if hasattr(
        value,
        "__dataclass_fields__",
    ):
        for field in fields(
            value
        ):
            _assert_tensor_free(
                getattr(
                    value,
                    field.name,
                )
            )
        return

    if isinstance(
        value,
        dict,
    ):
        for key, item in value.items():
            _assert_tensor_free(
                key
            )
            _assert_tensor_free(
                item
            )
        return

    if isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        for item in value:
            _assert_tensor_free(
                item
            )


# =============================================================================
# Constants, aliases, signatures, and private boundaries
# =============================================================================


@pytest.mark.parametrize(
    "value",
    (
        TRANSFORMER_DIAGNOSTICS_IMPLEMENTATION_VERSION,
        TRANSFORMER_LAYER_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION,
        TRANSFORMER_ENCODER_DIAGNOSTICS_SCHEMA_VERSION,
        TRANSFORMER_DIAGNOSTICS_ATTENTION_AVERAGING_POLICY,
        TRANSFORMER_DIAGNOSTICS_ATTENTION_MAXIMUM_POLICY,
        TRANSFORMER_DIAGNOSTICS_MISSINGNESS_POLICY,
        TRANSFORMER_DIAGNOSTICS_OUTPUT_NORM_POLICY,
        TRANSFORMER_DIAGNOSTICS_NO_VALID_OUTPUT_POLICY,
        TRANSFORMER_DIAGNOSTICS_TRACE_MEMORY_POLICY,
        TRANSFORMER_DIAGNOSTICS_PARAMETER_POLICY,
        TRANSFORMER_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    ),
)
def test_diagnostic_identity_and_policy_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(
        value,
        str,
    )
    assert value.strip()


def test_diagnostic_aliases_are_exact() -> None:
    assert TransformerDiagnostics is TransformerEncoderDiagnostics
    assert TransformerLayerDiagnostics is (
        TransformerLayerAttentionDiagnostics
    )
    assert compute_transformer_diagnostics is (
        compute_transformer_encoder_diagnostics
    )
    assert diagnose_transformer_run is diagnose_transformer_encoder_run


def test_compute_diagnostics_signature_is_compact() -> None:
    assert tuple(
        inspect.signature(
            compute_transformer_encoder_diagnostics
        ).parameters
    ) == (
        "module",
        "run",
    )


def test_compatibility_signature_is_compact() -> None:
    assert tuple(
        inspect.signature(
            validate_transformer_diagnostics_compatibility
        ).parameters
    ) == (
        "module",
        "run",
    )


@pytest.mark.parametrize(
    "private_name",
    (
        "_history_length_statistics",
        "_all_features_missing_valid_timestep_count",
        "_output_diagnostics",
        "_layer_diagnostics",
        "_weighted_layer_mean",
        "_maximum_layer_metric",
        "_aggregate_attention_diagnostics",
    ),
)
def test_private_diagnostic_helpers_are_not_exported(
    private_name: str,
) -> None:
    assert private_name not in diagnostics_module.__all__


# =============================================================================
# No-trace diagnostics
# =============================================================================


def test_no_trace_diagnostics_have_no_attention_metrics() -> None:
    _, run, diagnostic = _diagnostics(
        "none"
    )

    assert diagnostic.trace_policy == TransformerTracePolicy.NONE
    assert diagnostic.attention_execution_path == (
        TransformerAttentionExecutionPath.SDPA_FAST
    )
    assert diagnostic.layer_attention == ()
    assert not diagnostic.has_attention_metrics
    assert diagnostic.mean_entropy is None
    assert diagnostic.mean_normalized_entropy is None
    assert diagnostic.mean_max_probability is None
    assert diagnostic.maximum_row_normalization_error is None
    assert diagnostic.maximum_invalid_key_mass is None
    assert diagnostic.maximum_padded_query_mass is None
    assert diagnostic.maximum_future_mass is None
    assert diagnostic.near_one_hot_fraction is None
    assert diagnostic.full_trace_element_count == 0
    assert diagnostic.full_trace_bytes == 0
    assert not diagnostic.full_trace_retained
    assert not run.has_attention_traces


def test_no_trace_basic_history_statistics_are_exact() -> None:
    _, _, diagnostic = _diagnostics(
        "none"
    )

    assert diagnostic.num_nodes == 4
    assert diagnostic.num_nonempty_nodes == 3
    assert diagnostic.num_zero_history_nodes == 1
    assert diagnostic.storage_sequence_length == T
    assert diagnostic.minimum_valid_length == 0
    assert diagnostic.mean_valid_length == 2.5
    assert diagnostic.maximum_valid_length == 5
    assert diagnostic.valid_timestep_count == 10


def test_no_trace_output_diagnostics_are_exactly_padding_safe() -> None:
    _, _, diagnostic = _diagnostics(
        "none"
    )

    assert diagnostic.nonfinite_final_output_count == 0
    assert diagnostic.maximum_padded_output_magnitude == 0.0
    assert diagnostic.mean_valid_output_norm > 0.0
    assert diagnostic.maximum_valid_output_norm >= (
        diagnostic.mean_valid_output_norm
    )


def test_no_trace_parameter_counts_match_module() -> None:
    encoder, _, diagnostic = _diagnostics(
        "none"
    )

    expected_parameter_count = sum(
        parameter.numel()
        for parameter in encoder.parameters()
    )
    expected_trainable_count = sum(
        parameter.numel()
        for parameter in encoder.parameters()
        if parameter.requires_grad
    )

    assert diagnostic.parameter_count == expected_parameter_count
    assert diagnostic.trainable_parameter_count == expected_trainable_count


# =============================================================================
# Missingness and output diagnostics
# =============================================================================


def test_missingness_unavailable_is_recorded_without_guessing() -> None:
    _, _, diagnostic = _diagnostics(
        "none",
        source=_history(
            include_observed_mask=False
        ),
    )

    assert not diagnostic.feature_observation_mask_available
    assert diagnostic.all_features_missing_valid_timestep_count == 0


def test_explicit_all_features_missing_valid_timesteps_are_counted() -> None:
    source = _history(
        include_observed_mask=True,
        all_missing_valid_positions=(
            (
                0,
                1,
            ),
            (
                2,
                4,
            ),
        ),
    )
    _, _, diagnostic = _diagnostics(
        "none",
        source=source,
    )

    assert diagnostic.feature_observation_mask_available
    assert diagnostic.all_features_missing_valid_timestep_count == 2


def test_partial_feature_missingness_is_not_counted_as_all_missing() -> None:
    source = _history(
        include_observed_mask=True
    )

    observed = source.feature_observed_mask
    assert observed is not None

    modified = observed.clone()
    modified[
        0,
        0,
        0,
    ] = False

    source = source.replace(
        feature_observed_mask=modified
    )

    _, _, diagnostic = _diagnostics(
        "none",
        source=source,
    )

    assert diagnostic.feature_observation_mask_available
    assert diagnostic.all_features_missing_valid_timestep_count == 0


def test_valid_output_norm_matches_manual_computation() -> None:
    encoder, run, diagnostic = _diagnostics(
        "none"
    )
    del encoder

    output = run.public_output.encoded_sequence
    mask = run.public_output.source_history.timestep_mask
    valid = output[
        mask
    ]
    norms = torch.linalg.vector_norm(
        valid,
        ord=2,
        dim=-1,
    )

    assert diagnostic.mean_valid_output_norm == pytest.approx(
        float(
            norms.mean().item()
        )
    )
    assert diagnostic.maximum_valid_output_norm == pytest.approx(
        float(
            norms.max().item()
        )
    )


# =============================================================================
# Summary and full attention diagnostics
# =============================================================================


def test_summary_diagnostics_have_one_computed_record_per_layer() -> None:
    _, run, diagnostic = _diagnostics(
        "summary"
    )

    assert diagnostic.trace_policy == TransformerTracePolicy.SUMMARY
    assert diagnostic.attention_execution_path == (
        TransformerAttentionExecutionPath.MANUAL_PROBABILITY
    )
    assert len(
        diagnostic.layer_attention
    ) == LAYERS
    assert len(
        run.layer_traces
    ) == LAYERS

    for layer_index, layer in enumerate(
        diagnostic.layer_attention
    ):
        assert layer.layer_index == layer_index
        assert layer.contains_computed_probabilities
        assert layer.valid_query_count == 20
        assert layer.mean_entropy is not None
        assert layer.mean_normalized_entropy is not None
        assert layer.mean_max_probability is not None
        assert layer.maximum_row_normalization_error is not None
        assert layer.maximum_invalid_key_mass == 0.0
        assert layer.maximum_padded_query_mass == 0.0
        assert layer.maximum_future_mass == 0.0
        assert layer.near_one_hot_fraction is not None
        assert not layer.full_probability_tensor_retained
        assert layer.full_probability_element_count == 0
        assert layer.full_probability_bytes == 0


def test_summary_aggregate_means_equal_valid_query_weighted_layer_means() -> None:
    _, _, diagnostic = _diagnostics(
        "summary"
    )

    total_queries = sum(
        layer.valid_query_count
        for layer in diagnostic.layer_attention
    )

    expected_entropy = sum(
        layer.mean_entropy
        * layer.valid_query_count
        for layer in diagnostic.layer_attention
        if layer.mean_entropy is not None
    ) / total_queries

    expected_normalized_entropy = sum(
        layer.mean_normalized_entropy
        * layer.valid_query_count
        for layer in diagnostic.layer_attention
        if layer.mean_normalized_entropy is not None
    ) / total_queries

    expected_max_probability = sum(
        layer.mean_max_probability
        * layer.valid_query_count
        for layer in diagnostic.layer_attention
        if layer.mean_max_probability is not None
    ) / total_queries

    expected_near_one_hot = sum(
        layer.near_one_hot_fraction
        * layer.valid_query_count
        for layer in diagnostic.layer_attention
        if layer.near_one_hot_fraction is not None
    ) / total_queries

    assert diagnostic.mean_entropy == pytest.approx(
        expected_entropy
    )
    assert diagnostic.mean_normalized_entropy == pytest.approx(
        expected_normalized_entropy
    )
    assert diagnostic.mean_max_probability == pytest.approx(
        expected_max_probability
    )
    assert diagnostic.near_one_hot_fraction == pytest.approx(
        expected_near_one_hot
    )


def test_summary_aggregate_maxima_equal_layer_maxima() -> None:
    _, _, diagnostic = _diagnostics(
        "summary"
    )

    for attribute_name in (
        "maximum_row_normalization_error",
        "maximum_invalid_key_mass",
        "maximum_padded_query_mass",
        "maximum_future_mass",
    ):
        expected = max(
            getattr(
                layer,
                attribute_name,
            )
            for layer in diagnostic.layer_attention
            if getattr(
                layer,
                attribute_name,
            ) is not None
        )
        assert getattr(
            diagnostic,
            attribute_name,
        ) == expected


def test_full_diagnostics_account_for_retained_probability_storage() -> None:
    source = _history()
    _, _, diagnostic = _diagnostics(
        "full",
        source=source,
    )

    expected_per_layer_elements = (
        source.node_count
        * HEADS
        * T
        * T
    )
    expected_total_elements = (
        LAYERS
        * expected_per_layer_elements
    )
    expected_bytes = (
        expected_total_elements
        * torch.tensor(
            0.0,
            dtype=source.dtype,
        ).element_size()
    )

    assert diagnostic.full_trace_retained
    assert diagnostic.full_trace_element_count == expected_total_elements
    assert diagnostic.full_trace_bytes == expected_bytes

    for layer in diagnostic.layer_attention:
        assert layer.full_probability_tensor_retained
        assert layer.full_probability_element_count == (
            expected_per_layer_elements
        )
        assert layer.full_probability_bytes == (
            expected_per_layer_elements
            * torch.tensor(
                0.0,
                dtype=source.dtype,
            ).element_size()
        )


def test_summary_and_full_attention_metrics_match_exactly() -> None:
    source = _history()
    encoder = _encoder()
    summary_run = encoder(
        source,
        trace_policy="summary",
    )
    full_run = encoder(
        source,
        trace_policy="full",
    )

    summary = compute_transformer_encoder_diagnostics(
        encoder,
        summary_run,
    )
    full = compute_transformer_encoder_diagnostics(
        encoder,
        full_run,
    )

    assert summary.mean_entropy == full.mean_entropy
    assert summary.mean_normalized_entropy == (
        full.mean_normalized_entropy
    )
    assert summary.mean_max_probability == full.mean_max_probability
    assert summary.maximum_row_normalization_error == (
        full.maximum_row_normalization_error
    )
    assert summary.maximum_invalid_key_mass == (
        full.maximum_invalid_key_mass
    )
    assert summary.maximum_padded_query_mass == (
        full.maximum_padded_query_mass
    )
    assert summary.maximum_future_mass == full.maximum_future_mass
    assert summary.near_one_hot_fraction == full.near_one_hot_fraction


def test_bidirectional_diagnostics_leave_future_mass_unavailable() -> None:
    _, _, diagnostic = _diagnostics(
        "summary",
        config=_config(
            causal_attention=False
        ),
    )

    assert diagnostic.maximum_future_mass is None
    assert all(
        layer.maximum_future_mass is None
        for layer in diagnostic.layer_attention
    )


# =============================================================================
# All-zero-history diagnostics
# =============================================================================


@pytest.mark.parametrize(
    "trace_policy",
    tuple(
        TransformerTracePolicy
    ),
)
def test_all_zero_run_reports_short_circuit_and_zero_output_norms(
    trace_policy: TransformerTracePolicy,
) -> None:
    source = _history(
        lengths=(0, 0, 0)
    )
    _, _, diagnostic = _diagnostics(
        trace_policy,
        source=source,
    )

    assert diagnostic.all_zero_history_short_circuit
    assert not diagnostic.attention_kernel_executed
    assert diagnostic.attention_execution_path == (
        TransformerAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert diagnostic.num_nonempty_nodes == 0
    assert diagnostic.num_zero_history_nodes == 3
    assert diagnostic.minimum_valid_length == 0
    assert diagnostic.mean_valid_length == 0.0
    assert diagnostic.maximum_valid_length == 0
    assert diagnostic.valid_timestep_count == 0
    assert diagnostic.mean_valid_output_norm == 0.0
    assert diagnostic.maximum_valid_output_norm == 0.0
    assert diagnostic.maximum_padded_output_magnitude == 0.0
    assert diagnostic.nonfinite_final_output_count == 0
    assert not diagnostic.has_attention_metrics


def test_all_zero_none_trace_has_no_layer_diagnostics() -> None:
    _, _, diagnostic = _diagnostics(
        "none",
        source=_history(
            lengths=(0, 0)
        ),
    )
    assert diagnostic.layer_attention == ()
    assert diagnostic.full_trace_element_count == 0
    assert diagnostic.full_trace_bytes == 0


def test_all_zero_summary_has_uncomputed_layer_diagnostics() -> None:
    _, _, diagnostic = _diagnostics(
        "summary",
        source=_history(
            lengths=(0, 0)
        ),
    )

    assert len(
        diagnostic.layer_attention
    ) == LAYERS

    for layer in diagnostic.layer_attention:
        assert not layer.contains_computed_probabilities
        assert layer.valid_query_count == 0
        assert layer.mean_entropy is None
        assert layer.mean_normalized_entropy is None
        assert layer.mean_max_probability is None
        assert layer.maximum_row_normalization_error is None
        assert layer.maximum_invalid_key_mass is None
        assert layer.maximum_padded_query_mass is None
        assert layer.maximum_future_mass is None
        assert layer.near_one_hot_fraction is None
        assert not layer.full_probability_tensor_retained


def test_all_zero_full_counts_placeholder_trace_storage() -> None:
    source = _history(
        lengths=(0, 0, 0)
    )
    _, _, diagnostic = _diagnostics(
        "full",
        source=source,
    )

    expected_elements = (
        LAYERS
        * source.node_count
        * HEADS
        * T
        * T
    )
    expected_bytes = (
        expected_elements
        * torch.tensor(
            0.0,
            dtype=source.dtype,
        ).element_size()
    )

    assert diagnostic.full_trace_element_count == expected_elements
    assert diagnostic.full_trace_bytes == expected_bytes
    assert diagnostic.full_trace_retained

    for layer in diagnostic.layer_attention:
        assert not layer.contains_computed_probabilities
        assert layer.full_probability_tensor_retained


# =============================================================================
# Compatibility and parameter mutation semantics
# =============================================================================


def test_same_architecture_different_instance_is_compatible() -> None:
    source = _history()
    first_encoder = _encoder()
    run = first_encoder(
        source,
        trace_policy="full",
    )

    second_encoder = _encoder()
    diagnostic = compute_transformer_encoder_diagnostics(
        second_encoder,
        run,
    )

    assert diagnostic.architecture_fingerprint == (
        run.architecture_fingerprint
    )


def test_parameter_value_mutation_after_run_remains_diagnosable() -> None:
    source = _history()
    encoder = _encoder()
    run = encoder(
        source,
        trace_policy="full",
    )

    with torch.no_grad():
        encoder.final_layer_norm.bias.add_(
            100.0
        )

    diagnostic = compute_transformer_encoder_diagnostics(
        encoder,
        run,
    )

    assert diagnostic.architecture_fingerprint == (
        run.architecture_fingerprint
    )


@pytest.mark.parametrize(
    "config",
    (
        _config(
            num_layers=1
        ),
        _config(
            num_heads=1
        ),
        _config(
            model_dim=12,
            num_heads=3,
        ),
        _config(
            causal_attention=False
        ),
        _config(
            positional_encoding=(
                TransformerPositionalEncodingKind.NONE
            )
        ),
    ),
)
def test_incompatible_architecture_is_rejected(
    config: TransformerSequenceEncoderConfig,
) -> None:
    source = _history()
    encoder = _encoder()
    run = encoder(
        source,
        trace_policy="summary",
    )

    incompatible = _encoder(
        config
    )

    with pytest.raises(
        ValueError,
        match="architecture fingerprints",
    ):
        compute_transformer_encoder_diagnostics(
            incompatible,
            run,
        )


def test_compatibility_rejects_wrong_types() -> None:
    encoder = _encoder()
    run = encoder(
        _history()
    )

    with pytest.raises(
        TypeError
    ):
        validate_transformer_diagnostics_compatibility(
            object(),  # type: ignore[arg-type]
            run,
        )

    with pytest.raises(
        TypeError
    ):
        validate_transformer_diagnostics_compatibility(
            encoder,
            object(),  # type: ignore[arg-type]
        )


# =============================================================================
# Immutable records, validation, semantic dictionaries, fingerprints
# =============================================================================


def test_layer_diagnostics_are_frozen_and_replace_is_validated() -> None:
    _, _, diagnostic = _diagnostics(
        "summary"
    )
    layer = diagnostic.layer_attention[
        0
    ]

    with pytest.raises(
        FrozenInstanceError
    ):
        layer.layer_index = 3  # type: ignore[misc]

    replaced = layer.replace(
        layer_index=7
    )
    assert replaced.layer_index == 7

    with pytest.raises(
        ValueError
    ):
        layer.replace(
            valid_query_count=0
        )


def test_encoder_diagnostics_are_frozen_and_replace_is_validated() -> None:
    _, _, diagnostic = _diagnostics(
        "summary"
    )

    with pytest.raises(
        FrozenInstanceError
    ):
        diagnostic.num_nodes = 99  # type: ignore[misc]

    replaced = diagnostic.replace(
        architecture_fingerprint=(
            diagnostic.architecture_fingerprint
        )
    )
    assert replaced == diagnostic

    with pytest.raises(
        ValueError
    ):
        diagnostic.replace(
            num_nonempty_nodes=99
        )


def test_layer_diagnostics_reject_uncomputed_metrics_with_values() -> None:
    with pytest.raises(
        ValueError
    ):
        TransformerLayerAttentionDiagnostics(
            layer_index=0,
            valid_query_count=0,
            mean_entropy=1.0,
            mean_normalized_entropy=None,
            mean_max_probability=None,
            maximum_row_normalization_error=None,
            maximum_invalid_key_mass=None,
            maximum_padded_query_mass=None,
            maximum_future_mass=None,
            near_one_hot_fraction=None,
            near_one_hot_threshold=0.99,
            contains_computed_probabilities=False,
            full_probability_tensor_retained=False,
            full_probability_element_count=0,
            full_probability_bytes=0,
        )


def test_layer_diagnostics_reject_retained_tensor_without_storage() -> None:
    with pytest.raises(
        ValueError
    ):
        TransformerLayerAttentionDiagnostics(
            layer_index=0,
            valid_query_count=0,
            mean_entropy=None,
            mean_normalized_entropy=None,
            mean_max_probability=None,
            maximum_row_normalization_error=None,
            maximum_invalid_key_mass=None,
            maximum_padded_query_mass=None,
            maximum_future_mass=None,
            near_one_hot_fraction=None,
            near_one_hot_threshold=0.99,
            contains_computed_probabilities=False,
            full_probability_tensor_retained=True,
            full_probability_element_count=0,
            full_probability_bytes=0,
        )


def test_diagnostic_records_are_tensor_free() -> None:
    _, _, diagnostic = _diagnostics(
        "full"
    )
    _assert_tensor_free(
        diagnostic
    )
    _assert_tensor_free(
        diagnostic.semantic_dict()
    )


def test_semantic_dict_contains_controlled_enum_values_as_strings() -> None:
    _, _, diagnostic = _diagnostics(
        "summary"
    )
    payload = diagnostic.semantic_dict()

    assert payload[
        "attention_execution_path"
    ] == TransformerAttentionExecutionPath.MANUAL_PROBABILITY.value
    assert payload[
        "trace_policy"
    ] == TransformerTracePolicy.SUMMARY.value
    assert isinstance(
        payload[
            "layer_attention"
        ],
        list,
    )


def test_fingerprints_are_stable_for_same_diagnostic() -> None:
    _, _, diagnostic = _diagnostics(
        "full"
    )

    assert diagnostic.fingerprint() == diagnostic.fingerprint()

    for layer in diagnostic.layer_attention:
        assert layer.fingerprint() == layer.fingerprint()


def test_different_trace_policies_change_diagnostic_fingerprint() -> None:
    source = _history()
    encoder = _encoder()

    none = compute_transformer_encoder_diagnostics(
        encoder,
        encoder(
            source,
            trace_policy="none",
        ),
    )
    full = compute_transformer_encoder_diagnostics(
        encoder,
        encoder(
            source,
            trace_policy="full",
        ),
    )

    assert none.fingerprint() != full.fingerprint()


def test_diagnose_alias_matches_compute_function() -> None:
    source = _history()
    encoder = _encoder()
    run = encoder(
        source,
        trace_policy="summary",
    )

    computed = compute_transformer_encoder_diagnostics(
        encoder,
        run,
    )
    diagnosed = diagnose_transformer_encoder_run(
        encoder,
        run,
    )

    assert computed == diagnosed


# =============================================================================
# Package exports
# =============================================================================


def test_package_identity_constants_are_public() -> None:
    assert transformer_encoder_package.TRANSFORMER_ENCODER_PACKAGE_VERSION == (
        "0.1"
    )
    assert transformer_encoder_package.TRANSFORMER_ENCODER_PUBLIC_API_POLICY
    assert transformer_encoder_package.TRANSFORMER_ENCODER_PRIVATE_API_POLICY
    assert (
        transformer_encoder_package
        .TRANSFORMER_ENCODER_IMPORT_SIDE_EFFECT_POLICY
    )


def test_package_public_modules_are_exact() -> None:
    assert transformer_encoder_package.TRANSFORMER_ENCODER_PUBLIC_MODULES == (
        "schemas",
        "sequence_layout",
        "input_adapter",
        "positional_encoding",
        "masking",
        "multihead_self_attention",
        "feed_forward",
        "transformer_block",
        "transformer_encoder",
        "diagnostics",
    )
    assert transformer_encoder_package.TRANSFORMER_ENCODER_PRIVATE_MODULES == (
        "_provenance",
    )


def test_package_all_is_duplicate_free_and_resolvable() -> None:
    exported = transformer_encoder_package.__all__

    assert len(
        exported
    ) == len(
        set(
            exported
        )
    )

    for name in exported:
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            transformer_encoder_package,
            name,
        )


def test_every_public_submodule_export_is_reexported_exactly() -> None:
    package = transformer_encoder_package

    for module_name in package.TRANSFORMER_ENCODER_PUBLIC_MODULES:
        module = getattr(
            package,
            module_name,
        )

        for name in module.__all__:
            assert name in package.__all__
            assert getattr(
                package,
                name,
            ) is getattr(
                module,
                name,
            )


def test_diagnostic_api_is_available_from_package_root() -> None:
    assert transformer_encoder_package.TransformerEncoderDiagnostics is (
        TransformerEncoderDiagnostics
    )
    assert (
        transformer_encoder_package
        .TransformerLayerAttentionDiagnostics
        is TransformerLayerAttentionDiagnostics
    )
    assert (
        transformer_encoder_package
        .compute_transformer_encoder_diagnostics
        is compute_transformer_encoder_diagnostics
    )
    assert (
        transformer_encoder_package
        .validate_transformer_diagnostics_compatibility
        is validate_transformer_diagnostics_compatibility
    )


@pytest.mark.parametrize(
    "private_name",
    (
        "_CanonicalTransformerBatch",
        "build_transformer_architecture_provenance",
        "build_transformer_computation_provenance",
        "build_parameter_snapshot_provenance",
        "validate_parameter_snapshot_provenance",
        "validate_transformer_module_source_compatibility",
    ),
)
def test_private_symbols_are_not_package_exports(
    private_name: str,
) -> None:
    assert private_name not in transformer_encoder_package.__all__


def test_package_import_allocates_no_encoder_instance() -> None:
    assert not any(
        isinstance(
            value,
            TransformerSequenceEncoder,
        )
        for value in vars(
            transformer_encoder_package
        ).values()
    )


def test_package_reimport_preserves_public_identity() -> None:
    reloaded = importlib.reload(
        transformer_encoder_package
    )

    assert reloaded.TransformerSequenceEncoder is (
        TransformerSequenceEncoder
    )
    assert reloaded.TransformerEncoderDiagnostics is (
        TransformerEncoderDiagnostics
    )
    assert len(
        reloaded.__all__
    ) == len(
        set(
            reloaded.__all__
        )
    )


# =============================================================================
# CUDA device behavior
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
@pytest.mark.parametrize(
    "trace_policy",
    tuple(
        TransformerTracePolicy
    ),
)
def test_diagnostics_support_cuda_runs_without_retaining_tensors(
    trace_policy: TransformerTracePolicy,
) -> None:
    requested_device = torch.device(
        "cuda"
    )
    source = _history(
        device=requested_device,
        dtype=torch.float32,
    )
    device = source.device
    encoder = _encoder(
        dtype=torch.float32,
        device=device,
    )
    run = encoder(
        source,
        trace_policy=trace_policy,
    )

    diagnostic = compute_transformer_encoder_diagnostics(
        encoder,
        run,
    )

    _assert_tensor_free(
        diagnostic
    )
    assert diagnostic.nonfinite_final_output_count == 0
