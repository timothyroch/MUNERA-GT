"""
Consolidated diagnostics and export tests for the Phase 9 urban-memory encoder.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    urban_memory_encoder/
                        test_urban_memory_diagnostics_exports.py

Scope
-----
This file combines the two originally planned suites:

- ``test_urban_memory_diagnostics.py``;
- ``test_urban_memory_exports.py``.

It validates that diagnostics:

- consume completed ``UrbanMemory`` or ``UrbanMemoryAssemblyRun`` objects;
- never rerun the facade, sequence encoder, pooler, or assembly path;
- produce frozen, detached, tensor-free, JSON-compatible reports;
- preserve exact architecture, alignment, and lineage fingerprints;
- summarize sequence-only and pooled memories;
- report mixed and all-zero histories safely;
- detect post-construction numerical corruption;
- optionally report current module parameter counts;
- reject incompatible completed runs and facade modules.

It also validates that the package:

- re-exports exactly the names declared by its five public submodules;
- has a duplicate-free, non-private ``__all__``;
- retains exact object identity for re-exported symbols;
- excludes implementation-local helpers and dependency names;
- imports in a fresh interpreter without constructing parameters or executing
  an ``nn.Module``.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder as urban_memory_package
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder import (
    diagnostics as diagnostics_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder import (
    encoder_dispatch as encoder_dispatch_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder import (
    output_assembly as output_assembly_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder import (
    pooling_policy as pooling_policy_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder import (
    urban_memory_encoder as facade_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    BaselineSequenceEncoderConfig,
    BaselineSequenceEncoderKind,
    HistoryInputConfig,
    TemporalAttentionConfig,
    TemporalAttentionScoreMode,
    TemporalSequenceEncoderConfig,
    UrbanMemoryConfig,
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
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.sequence_encoding import (
    TemporalSequenceEncoderKind,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_coordinates import (
    RelativeTemporalCoordinates,
    TemporalPaddingDirection,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_pooling import (
    TemporalPoolingHeadReduction,
    TemporalPoolingKind,
    TemporalPoolingZeroHistoryPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.urban_memory import (
    UrbanMemoryAssemblyPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.diagnostics import (
    URBAN_MEMORY_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD,
    UrbanMemoryDiagnosticReport,
    UrbanMemoryDiagnostics,
    collect_urban_memory_diagnostics,
    compute_urban_memory_diagnostics,
    diagnose_completed_urban_memory,
    diagnose_urban_memory,
    diagnose_urban_memory_run,
    validate_diagnostics_compatibility,
    validate_urban_memory_diagnostics_compatibility,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.urban_memory_encoder import (
    UrbanMemoryEncoder,
)


N = 3
T = 4
D = 4
H = 4


# =============================================================================
# Shared factories
# =============================================================================


def _history(
    *,
    lengths: tuple[int, ...] = (
        2,
        3,
        4,
    ),
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    suffix: str = "default",
) -> HistoricalSequenceInputs:
    if len(
        lengths
    ) != N:
        raise ValueError(
            f"lengths must contain exactly {N} entries."
        )

    device = torch.device(
        device
    )

    history = torch.zeros(
        N,
        T,
        D,
        dtype=dtype,
        device=device,
    )
    timestep_mask = torch.zeros(
        N,
        T,
        dtype=torch.bool,
        device=device,
    )
    coordinates = torch.zeros(
        N,
        T,
        dtype=dtype,
        device=device,
    )

    for node_index, length in enumerate(
        lengths
    ):
        if length < 0 or length > T:
            raise ValueError(
                f"Each length must lie in [0, {T}]."
            )

        for temporal_index in range(
            length
        ):
            timestep_mask[
                node_index,
                temporal_index,
            ] = True

            history[
                node_index,
                temporal_index,
            ] = (
                torch.arange(
                    1,
                    D + 1,
                    dtype=dtype,
                    device=device,
                )
                + 100.0 * node_index
                + 10.0 * temporal_index
            )

            coordinates[
                node_index,
                temporal_index,
            ] = float(
                temporal_index
                - length
            )

    return HistoricalSequenceInputs(
        history=history,
        timestep_mask=timestep_mask,
        node_axis=TemporalNodeAxis(
            node_ids=tuple(
                f"node-{index}"
                for index in range(
                    N
                )
            ),
            node_batch_index=torch.tensor(
                (
                    0,
                    0,
                    1,
                ),
                dtype=torch.long,
                device=device,
            ),
            graph_count=2,
            graph_ids=(
                "graph-0",
                "graph-1",
            ),
            source_fingerprint=(
                f"phase9-diagnostics-node-axis-{suffix}"
            ),
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=tuple(
                f"feature-{index}"
                for index in range(
                    D
                )
            ),
            source_fingerprint=(
                f"phase9-diagnostics-feature-axis-{suffix}"
            ),
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=coordinates,
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="phase9-diagnostics-panel",
            source_kind="historical-node-sequence",
            source_fingerprint=(
                f"phase9-diagnostics-source-{suffix}"
            ),
            preprocessing_fingerprint=(
                f"phase9-diagnostics-preprocessing-{suffix}"
            ),
        ),
        padding_direction=TemporalPaddingDirection.RIGHT,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
            if any(
                length == 0
                for length in lengths
            )
            else HistoryZeroLengthPolicy.ERROR
        ),
    )


def _identity_sequence_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig.identity(
        input_dim=D
    )


def _linear_sequence_config() -> TemporalSequenceEncoderConfig:
    return TemporalSequenceEncoderConfig(
        encoder_kind=(
            TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
        ),
        baseline=BaselineSequenceEncoderConfig(
            kind=(
                BaselineSequenceEncoderKind.LINEAR_PROJECTION
            ),
            input_dim=D,
            output_dim=H,
            use_bias=True,
        ),
        recurrent=None,
        transformer=None,
    )


def _uniform_attention_config() -> TemporalAttentionConfig:
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=TemporalAttentionScoreMode.UNIFORM,
        num_heads=1,
        head_reduction=(
            TemporalPoolingHeadReduction.SINGLE_HEAD
        ),
        zero_history_policy=(
            TemporalPoolingZeroHistoryPolicy.ZERO
        ),
    )


def _learned_attention_config() -> TemporalAttentionConfig:
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=(
            TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
        ),
        num_heads=2,
        head_reduction=(
            TemporalPoolingHeadReduction.MEAN
        ),
        zero_history_policy=(
            TemporalPoolingZeroHistoryPolicy.ZERO
        ),
    )


def _sequence_only_config(
    *,
    linear: bool = False,
    allow_zero_history: bool = False,
) -> UrbanMemoryConfig:
    return UrbanMemoryConfig(
        history_inputs=HistoryInputConfig(
            zero_length_policy=(
                HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
                if allow_zero_history
                else HistoryZeroLengthPolicy.ERROR
            ),
        ),
        sequence_encoder=(
            _linear_sequence_config()
            if linear
            else _identity_sequence_config()
        ),
        assembly_policy=(
            UrbanMemoryAssemblyPolicy.SEQUENCE_ONLY
        ),
        temporal_pooling=None,
    )


def _attention_config(
    *,
    learned: bool = False,
    allow_zero_history: bool = False,
) -> UrbanMemoryConfig:
    return UrbanMemoryConfig(
        history_inputs=HistoryInputConfig(
            zero_length_policy=(
                HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
                if allow_zero_history
                else HistoryZeroLengthPolicy.ERROR
            ),
        ),
        sequence_encoder=(
            _linear_sequence_config()
            if learned
            else _identity_sequence_config()
        ),
        assembly_policy=(
            UrbanMemoryAssemblyPolicy
            .SEQUENCE_WITH_GENERIC_POOLING
        ),
        temporal_pooling=(
            _learned_attention_config()
            if learned
            else _uniform_attention_config()
        ),
    )


def _contains_tensor(
    value: Any,
) -> bool:
    if isinstance(
        value,
        torch.Tensor,
    ):
        return True

    if isinstance(
        value,
        dict,
    ):
        return any(
            _contains_tensor(
                nested
            )
            for nested in value.values()
        )

    if isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        return any(
            _contains_tensor(
                nested
            )
            for nested in value
        )

    return False


def _repository_root() -> Path:
    for parent in Path(
        __file__
    ).resolve().parents:
        if (
            parent
            / "urban_resilience_models"
        ).is_dir():
            return parent

    raise RuntimeError(
        "Could not locate repository root."
    )


# =============================================================================
# Alias and immutable-report contracts
# =============================================================================


def test_diagnostic_aliases_preserve_exact_objects() -> None:
    assert (
        UrbanMemoryDiagnosticReport
        is UrbanMemoryDiagnostics
    )
    assert (
        collect_urban_memory_diagnostics
        is compute_urban_memory_diagnostics
    )
    assert (
        diagnose_urban_memory
        is compute_urban_memory_diagnostics
    )
    assert (
        diagnose_urban_memory_run
        is compute_urban_memory_diagnostics
    )
    assert (
        diagnose_completed_urban_memory
        is compute_urban_memory_diagnostics
    )
    assert (
        validate_diagnostics_compatibility
        is validate_urban_memory_diagnostics_compatibility
    )


def test_report_is_frozen_tensor_free_json_compatible_and_fingerprint_stable() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config()
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            suffix="immutable-report"
        )
    )

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    payload = report.to_dict()

    assert not _contains_tensor(
        payload
    )
    assert isinstance(
        json.dumps(
            payload,
            sort_keys=True,
            allow_nan=False,
        ),
        str,
    )

    assert report.fingerprint() == report.fingerprint()

    with pytest.raises(
        FrozenInstanceError,
    ):
        report.node_count = 99

    changed = report.replace(
        memory_name="replacement-memory"
    )

    assert changed.memory_name == "replacement-memory"
    assert report.memory_name != changed.memory_name
    assert report.fingerprint() != changed.fingerprint()


# =============================================================================
# Sequence-only diagnostics
# =============================================================================


def test_sequence_only_rich_run_diagnostics_are_complete() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config()
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            lengths=(
                2,
                3,
                4,
            ),
            suffix="sequence-only-rich",
        ),
        memory_name="sequence_only_memory",
    )

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    assert report.memory_name == "sequence_only_memory"
    assert report.assembly_policy == "sequence_only"

    assert report.encoder_schema_kind == "identity_sequence"
    assert report.encoder_implementation_kind == "identity"
    assert report.encoder_family == "baseline"

    assert report.pooling_schema_kind is None
    assert report.pooling_implementation_kind == "none"
    assert report.pooling_family == "none"
    assert report.pooling_head_reduction is None
    assert report.pooling_zero_history_policy is None

    assert report.training is False

    assert report.retains_encoder_dispatch_run
    assert report.retains_pooling_policy_run
    assert not report.retains_transformer_run
    assert not report.retains_temporal_attention_run

    assert report.node_count == N
    assert report.graph_count == 2
    assert report.storage_sequence_length == T
    assert report.source_feature_dim == D
    assert report.sequence_dim == H
    assert report.pooled_dim is None
    assert report.num_pooling_heads is None

    assert report.nonempty_node_count == 3
    assert report.zero_history_node_count == 0
    assert report.minimum_valid_length == 2
    assert report.mean_valid_length == pytest.approx(
        3.0
    )
    assert report.maximum_valid_length == 4
    assert report.valid_timestep_count == 9

    assert not report.feature_observation_mask_available
    assert (
        report.all_features_missing_valid_timestep_count
        == 0
    )

    assert report.parameter_count == 0
    assert report.trainable_parameter_count == 0
    assert report.sequence_parameter_count == 0
    assert report.sequence_trainable_parameter_count == 0
    assert report.pooling_parameter_count == 0
    assert report.pooling_trainable_parameter_count == 0

    assert not report.sequence_parameter_snapshot_available
    assert not report.pooling_parameter_snapshot_available

    assert report.nonfinite_sequence_value_count == 0
    assert report.maximum_sequence_padding_magnitude == 0.0
    assert report.maximum_zero_history_sequence_magnitude == 0.0
    assert report.mean_valid_timestep_sequence_norm is not None
    assert report.maximum_valid_timestep_sequence_norm is not None

    assert report.nonfinite_pooled_value_count is None
    assert report.nonfinite_pooling_weight_count is None
    assert report.maximum_invalid_timestep_weight_mass is None
    assert report.maximum_pooling_row_normalization_error is None
    assert report.maximum_zero_history_pooled_magnitude is None
    assert report.mean_pooled_memory_norm is None
    assert report.maximum_pooled_memory_norm is None

    assert report.valid_node_head_row_count == 0
    assert report.mean_pooling_entropy is None
    assert report.mean_normalized_pooling_entropy is None
    assert report.mean_maximum_pooling_weight is None
    assert report.near_one_hot_fraction is None
    assert report.mean_pooling_entropy_by_head == ()
    assert report.mean_maximum_pooling_weight_by_head == ()

    memory = run.public_output

    assert (
        report.memory_architecture_fingerprint
        == memory.architecture_fingerprint
    )
    assert (
        report.memory_computation_lineage_fingerprint
        == memory.computation_lineage_fingerprint
    )
    assert (
        report.memory_semantic_fingerprint
        == memory.semantic_fingerprint()
    )
    assert (
        report.memory_lineage_fingerprint
        == memory.lineage_fingerprint()
    )
    assert (
        report.sequence_lineage_fingerprint
        == memory.sequence_encoding.lineage_fingerprint()
    )
    assert report.pooling_lineage_fingerprint is None
    assert (
        report.alignment_fingerprint
        == memory.alignment_fingerprint()
    )
    assert (
        report.temporal_alignment_fingerprint
        == memory.temporal_alignment_fingerprint()
    )

    assert not report.has_generic_pooling
    assert report.has_module_parameter_counts
    assert report.numerical_integrity_ok


def test_plain_urban_memory_diagnostics_do_not_invent_exact_run_identity() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config()
    )
    encoder.eval()

    memory = encoder(
        _history(
            suffix="plain-memory"
        )
    )

    report = compute_urban_memory_diagnostics(
        memory
    )

    assert report.encoder_implementation_kind is None
    assert report.encoder_family is None
    assert report.pooling_implementation_kind is None
    assert report.pooling_family is None

    assert not report.retains_encoder_dispatch_run
    assert not report.retains_pooling_policy_run
    assert not report.retains_transformer_run
    assert not report.retains_temporal_attention_run

    assert report.parameter_count is None
    assert report.trainable_parameter_count is None
    assert report.sequence_parameter_count is None
    assert report.pooling_parameter_count is None
    assert not report.has_module_parameter_counts

    # Facade execution records this value in assembly lineage even when the
    # facade itself is not supplied to the diagnostic call.
    assert report.training is False
    assert report.numerical_integrity_ok


# =============================================================================
# Pooled diagnostics
# =============================================================================


def test_uniform_attention_diagnostics_have_known_concentration_statistics() -> None:
    encoder = UrbanMemoryEncoder(
        _attention_config(
            allow_zero_history=True
        )
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            lengths=(
                2,
                0,
                4,
            ),
            suffix="uniform-attention",
        )
    )

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    assert report.encoder_implementation_kind == "identity"
    assert report.encoder_family == "baseline"

    # Uniform Phase 8 attention retains exact implementation identity while
    # mapping to the shared masked-mean pooling semantics.
    assert report.pooling_schema_kind == (
        TemporalPoolingKind.MASKED_MEAN.value
    )
    assert report.pooling_implementation_kind == "temporal_attention"
    assert report.pooling_family == "temporal_attention"
    assert report.pooling_head_reduction == "single_head"
    assert report.pooling_zero_history_policy == "zero"

    assert report.retains_temporal_attention_run
    assert report.pooled_dim == H
    assert report.num_pooling_heads == 1

    assert report.nonempty_node_count == 2
    assert report.zero_history_node_count == 1
    assert report.minimum_valid_length == 0
    assert report.mean_valid_length == pytest.approx(
        2.0
    )
    assert report.maximum_valid_length == 4
    assert report.valid_timestep_count == 6

    assert report.nonfinite_sequence_value_count == 0
    assert report.nonfinite_pooled_value_count == 0
    assert report.nonfinite_pooling_weight_count == 0
    assert report.maximum_sequence_padding_magnitude == 0.0
    assert report.maximum_zero_history_sequence_magnitude == 0.0
    assert report.maximum_invalid_timestep_weight_mass == 0.0
    assert (
        report.maximum_pooling_row_normalization_error
        == pytest.approx(
            0.0,
            abs=1e-7,
        )
    )
    assert report.maximum_zero_history_pooled_magnitude == 0.0

    expected_entropy = (
        math.log(
            2.0
        )
        + math.log(
            4.0
        )
    ) / 2.0

    assert report.valid_node_head_row_count == 2
    assert report.mean_pooling_entropy == pytest.approx(
        expected_entropy,
        abs=1e-6,
    )
    assert (
        report.mean_normalized_pooling_entropy
        == pytest.approx(
            1.0,
            abs=1e-6,
        )
    )
    assert report.mean_maximum_pooling_weight == pytest.approx(
        0.375,
        abs=1e-7,
    )
    assert report.near_one_hot_fraction == pytest.approx(
        0.0
    )
    assert report.near_one_hot_threshold == (
        URBAN_MEMORY_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD
    )
    assert report.mean_pooling_entropy_by_head == pytest.approx(
        (
            expected_entropy,
        ),
        abs=1e-6,
    )
    assert (
        report.mean_maximum_pooling_weight_by_head
        == pytest.approx(
            (
                0.375,
            ),
            abs=1e-7,
        )
    )

    assert report.has_generic_pooling
    assert report.numerical_integrity_ok


def test_all_zero_attention_diagnostics_use_none_concentration_statistics() -> None:
    encoder = UrbanMemoryEncoder(
        _attention_config(
            allow_zero_history=True
        )
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            lengths=(
                0,
                0,
                0,
            ),
            suffix="all-zero",
        )
    )

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    assert report.nonempty_node_count == 0
    assert report.zero_history_node_count == N
    assert report.minimum_valid_length == 0
    assert report.mean_valid_length == 0.0
    assert report.maximum_valid_length == 0
    assert report.valid_timestep_count == 0

    assert report.mean_valid_timestep_sequence_norm is None
    assert report.maximum_valid_timestep_sequence_norm is None

    assert report.valid_node_head_row_count == 0
    assert report.mean_pooling_entropy is None
    assert report.mean_normalized_pooling_entropy is None
    assert report.mean_maximum_pooling_weight is None
    assert report.near_one_hot_fraction is None
    assert report.mean_pooling_entropy_by_head == (
        None,
    )
    assert report.mean_maximum_pooling_weight_by_head == (
        None,
    )

    assert report.maximum_sequence_padding_magnitude == 0.0
    assert report.maximum_zero_history_sequence_magnitude == 0.0
    assert report.maximum_invalid_timestep_weight_mass == 0.0
    assert report.maximum_pooling_row_normalization_error == 0.0
    assert report.maximum_zero_history_pooled_magnitude == 0.0
    assert report.numerical_integrity_ok


def test_optional_module_parameter_counts_cover_both_registered_stages() -> None:
    encoder = UrbanMemoryEncoder(
        _attention_config(
            learned=True
        )
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            suffix="parameter-counts"
        )
    )

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    assert report.parameter_count is not None
    assert report.trainable_parameter_count is not None
    assert report.sequence_parameter_count is not None
    assert report.sequence_trainable_parameter_count is not None
    assert report.pooling_parameter_count is not None
    assert report.pooling_trainable_parameter_count is not None

    assert report.sequence_parameter_count > 0
    assert report.pooling_parameter_count > 0

    assert report.parameter_count == (
        report.sequence_parameter_count
        + report.pooling_parameter_count
    )
    assert report.trainable_parameter_count == (
        report.sequence_trainable_parameter_count
        + report.pooling_trainable_parameter_count
    )

    assert report.parameter_count == sum(
        parameter.numel()
        for parameter in encoder.parameters()
    )
    assert report.trainable_parameter_count == sum(
        parameter.numel()
        for parameter in encoder.parameters()
        if parameter.requires_grad
    )


# =============================================================================
# Completed-output-only and compatibility boundaries
# =============================================================================


def test_diagnostics_never_rerun_facade_or_registered_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = UrbanMemoryEncoder(
        _attention_config(
            learned=True
        )
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            suffix="no-rerun"
        )
    )

    def _fail_execution(
        *_args: Any,
        **_kwargs: Any,
    ) -> None:
        raise AssertionError(
            "Diagnostics attempted to rerun a model stage."
        )

    monkeypatch.setattr(
        encoder,
        "forward",
        _fail_execution,
    )
    monkeypatch.setattr(
        encoder.sequence_encoder,
        "forward",
        _fail_execution,
    )
    assert encoder.temporal_pooler is not None
    monkeypatch.setattr(
        encoder.temporal_pooler,
        "forward",
        _fail_execution,
    )

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    assert isinstance(
        report,
        UrbanMemoryDiagnostics,
    )
    assert report.numerical_integrity_ok


def test_rich_run_exact_implementation_mismatch_is_rejected() -> None:
    identity_encoder = UrbanMemoryEncoder(
        _sequence_only_config()
    )
    identity_encoder.eval()

    run = identity_encoder.encode_with_run(
        _history(
            suffix="exact-mismatch"
        )
    )

    linear_encoder = UrbanMemoryEncoder(
        _sequence_only_config(
            linear=True
        )
    )
    linear_encoder.eval()

    # Both map to the broad shared identity-sequence schema kind. The rich run
    # must still detect that the exact concrete implementation differs.
    assert (
        run.sequence_encoding.encoder_kind
        == linear_encoder.config.sequence_encoder.encoder_kind
        == TemporalSequenceEncoderKind.IDENTITY_SEQUENCE
    )

    with pytest.raises(
        ValueError,
        match="exact encoder implementation",
    ):
        compute_urban_memory_diagnostics(
            run,
            linear_encoder,
        )


@pytest.mark.parametrize(
    "source",
    (
        None,
        object(),
        "not-an-urban-memory",
    ),
)
def test_invalid_diagnostic_source_type_is_rejected(
    source: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="UrbanMemory or UrbanMemoryAssemblyRun",
    ):
        compute_urban_memory_diagnostics(
            source
        )


def test_invalid_encoder_and_threshold_are_rejected() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config()
    )
    memory = encoder(
        _history(
            suffix="invalid-arguments"
        )
    )

    with pytest.raises(
        TypeError,
        match="UrbanMemoryEncoder",
    ):
        compute_urban_memory_diagnostics(
            memory,
            object(),
        )

    for invalid in (
        0.0,
        -0.5,
        1.1,
        float(
            "nan"
        ),
        float(
            "inf"
        ),
        True,
    ):
        with pytest.raises(
            ValueError,
            match="near_one_hot_threshold",
        ):
            compute_urban_memory_diagnostics(
                memory,
                near_one_hot_threshold=invalid,
            )


# =============================================================================
# Numerical-integrity detection after output construction
# =============================================================================


def test_diagnostics_detect_mutated_sequence_padding_without_reexecution() -> None:
    encoder = UrbanMemoryEncoder(
        _sequence_only_config()
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            lengths=(
                2,
                3,
                4,
            ),
            suffix="corrupt-padding",
        )
    )

    with torch.no_grad():
        run.sequence_encoding.encoded_sequence[
            0,
            3,
            0,
        ] = 7.5

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    assert report.maximum_sequence_padding_magnitude == pytest.approx(
        7.5
    )
    assert not report.numerical_integrity_ok


def test_diagnostics_detect_mutated_invalid_pooling_mass_and_row_sum() -> None:
    encoder = UrbanMemoryEncoder(
        _attention_config()
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            lengths=(
                2,
                3,
                4,
            ),
            suffix="corrupt-pooling",
        )
    )

    assert run.temporal_pooling is not None

    with torch.no_grad():
        run.temporal_pooling.pooling_weights[
            0,
            0,
            3,
        ] = 0.25

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    assert report.maximum_invalid_timestep_weight_mass == pytest.approx(
        0.25
    )
    assert report.maximum_pooling_row_normalization_error == pytest.approx(
        0.25,
        abs=1e-7,
    )
    assert not report.numerical_integrity_ok


# =============================================================================
# Device behavior
# =============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
def test_cuda_diagnostics_are_tensor_free_and_device_independent() -> None:
    device = torch.device(
        "cuda",
        torch.cuda.current_device(),
    )

    encoder = UrbanMemoryEncoder(
        _attention_config(
            allow_zero_history=True
        )
    ).to(
        device=device
    )
    encoder.eval()

    run = encoder.encode_with_run(
        _history(
            lengths=(
                2,
                0,
                4,
            ),
            device=device,
            suffix="cuda",
        )
    )

    report = compute_urban_memory_diagnostics(
        run,
        encoder,
    )

    assert not _contains_tensor(
        report.to_dict()
    )
    assert report.numerical_integrity_ok
    assert json.loads(
        json.dumps(
            report.to_dict(),
            allow_nan=False,
        )
    )["node_count"] == N


# =============================================================================
# Diagnostics-module export contract
# =============================================================================


def test_diagnostics_module_exports_are_complete_and_private_free() -> None:
    exports = diagnostics_module.__all__

    assert isinstance(
        exports,
        tuple,
    )
    assert len(
        exports
    ) == len(
        set(
            exports
        )
    )

    for name in exports:
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            diagnostics_module,
            name,
        )

    for private_name in (
        "_resolve_source",
        "_pooling_concentration",
        "_count_parameters",
        "_assert_tensor_free",
        "_fingerprint",
    ):
        assert private_name not in exports

    for dependency_name in (
        "torch",
        "nn",
        "json",
        "math",
        "UrbanMemory",
        "UrbanMemoryAssemblyRun",
    ):
        assert dependency_name not in exports


def test_package_public_module_list_is_exact() -> None:
    assert urban_memory_package.URBAN_MEMORY_ENCODER_PUBLIC_MODULES == (
        "encoder_dispatch",
        "pooling_policy",
        "output_assembly",
        "urban_memory_encoder",
        "diagnostics",
    )
    assert (
        urban_memory_package.URBAN_MEMORY_ENCODER_PRIVATE_MODULES
        == ()
    )

    assert (
        urban_memory_package.encoder_dispatch
        is encoder_dispatch_module
    )
    assert (
        urban_memory_package.pooling_policy
        is pooling_policy_module
    )
    assert (
        urban_memory_package.output_assembly
        is output_assembly_module
    )
    assert (
        urban_memory_package.urban_memory_encoder
        is facade_module
    )
    assert (
        urban_memory_package.diagnostics
        is diagnostics_module
    )


def test_package_all_is_exact_duplicate_free_and_resolvable() -> None:
    identity_exports = (
        "URBAN_MEMORY_ENCODER_PACKAGE_VERSION",
        "URBAN_MEMORY_ENCODER_PUBLIC_API_POLICY",
        "URBAN_MEMORY_ENCODER_PRIVATE_API_POLICY",
        "URBAN_MEMORY_ENCODER_IMPORT_SIDE_EFFECT_POLICY",
        "URBAN_MEMORY_ENCODER_PACKAGE_OUTPUT_POLICY",
        "URBAN_MEMORY_ENCODER_PUBLIC_MODULES",
        "URBAN_MEMORY_ENCODER_PRIVATE_MODULES",
    )

    module_exports = (
        "encoder_dispatch",
        "pooling_policy",
        "output_assembly",
        "urban_memory_encoder",
        "diagnostics",
    )

    expected = (
        *identity_exports,
        *module_exports,
        *encoder_dispatch_module.__all__,
        *pooling_policy_module.__all__,
        *output_assembly_module.__all__,
        *facade_module.__all__,
        *diagnostics_module.__all__,
    )

    assert urban_memory_package.__all__ == expected
    assert len(
        urban_memory_package.__all__
    ) == len(
        set(
            urban_memory_package.__all__
        )
    )

    for name in urban_memory_package.__all__:
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            urban_memory_package,
            name,
        )


def test_every_submodule_export_is_reexported_with_exact_identity() -> None:
    for module in (
        encoder_dispatch_module,
        pooling_policy_module,
        output_assembly_module,
        facade_module,
        diagnostics_module,
    ):
        for name in module.__all__:
            assert (
                getattr(
                    urban_memory_package,
                    name,
                )
                is getattr(
                    module,
                    name,
                )
            )


def test_package_excludes_private_helpers_and_dependency_names() -> None:
    for private_name in (
        "_normalize_encoder_family",
        "_normalize_implementation_kind",
        "_normalize_pooling_family",
        "_validate_dispatched_output",
        "_validate_pooling_output",
        "_merge_metadata",
        "_merge_facade_metadata",
        "_resolve_source",
        "_pooling_concentration",
    ):
        assert private_name not in urban_memory_package.__all__

    for dependency_name in (
        "torch",
        "nn",
        "json",
        "math",
        "Any",
        "Final",
        "UrbanMemory",
        "TemporalPoolingOutput",
    ):
        assert dependency_name not in urban_memory_package.__all__


def test_package_import_has_no_parameter_allocation_or_module_execution() -> None:
    root = _repository_root()

    script = r"""
import sys
import torch

class ImportSideEffectError(RuntimeError):
    pass

def forbidden_parameter_new(*args, **kwargs):
    raise ImportSideEffectError(
        "Urban-memory package import allocated a trainable parameter."
    )

def forbidden_module_call(self, *args, **kwargs):
    raise ImportSideEffectError(
        "Urban-memory package import executed an nn.Module."
    )

torch.nn.Parameter.__new__ = staticmethod(forbidden_parameter_new)
torch.nn.Module._call_impl = forbidden_module_call

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder as package

assert package.URBAN_MEMORY_ENCODER_PACKAGE_VERSION == "0.1"
assert len(package.__all__) == len(set(package.__all__))
"""

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
        ],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, (
        completed.stdout
        + completed.stderr
    )
