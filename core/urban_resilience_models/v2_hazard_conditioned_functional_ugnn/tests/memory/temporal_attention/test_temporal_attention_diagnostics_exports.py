"""
Consolidated Phase 8 tests for detached diagnostics and package exports.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                memory/
                    temporal_attention/
                        test_temporal_attention_diagnostics_exports.py

Modules under test:
    memory/temporal_attention/diagnostics.py
    memory/temporal_attention/__init__.py

The suite validates:

- immutable tensor-free diagnostic records;
- diagnostics computed only from completed runs;
- no pooler rerun;
- structural, numerical, and concentration statistics;
- uniform-pooling entropy calculations;
- all-zero diagnostics;
- per-head summaries;
- explicit missingness counting;
- architecture compatibility without parameter equality;
- stable semantic dictionaries and fingerprints;
- aliases and signatures;
- package-level re-exports;
- private provenance exclusion;
- duplicate-free ``__all__``;
- import-time absence of model construction;
- CUDA diagnostics without tensor retention.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib
import inspect
import math
from typing import Any

import pytest
import torch

import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention as attention_package
import urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.diagnostics as diagnostics_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config import (
    TemporalAttentionConfig,
    TemporalAttentionScoreMode,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.history_inputs import (
    HistoricalSequenceInputs,
    HistoryZeroLengthPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.provenance import (
    MemoryArchitectureProvenance,
    MemoryComputationProvenance,
    MemoryExecutionLineage,
    MemorySourceProvenance,
    TemporalFeatureAxis,
    TemporalNodeAxis,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.sequence_encoding import (
    TemporalSequenceEncoderKind,
    TemporalSequenceEncoding,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_coordinates import (
    RelativeTemporalCoordinates,
    TemporalPaddingDirection,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_pooling import (
    TemporalPoolingHeadReduction,
    TemporalPoolingZeroHistoryPolicy,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.diagnostics import (
    TEMPORAL_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY,
    TEMPORAL_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION,
    TEMPORAL_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD,
    TEMPORAL_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY,
    TEMPORAL_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY,
    TEMPORAL_ATTENTION_DIAGNOSTICS_OUTPUT_NORM_POLICY,
    TEMPORAL_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY,
    TEMPORAL_ATTENTION_DIAGNOSTICS_PER_HEAD_POLICY,
    TEMPORAL_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION,
    TEMPORAL_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    TEMPORAL_ATTENTION_DIAGNOSTICS_SCORE_FINITE_POLICY,
    TEMPORAL_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY,
    TemporalAttentionDiagnosticReport,
    TemporalAttentionDiagnostics,
    compute_temporal_attention_diagnostics,
    compute_temporal_attention_pooling_diagnostics,
    diagnose_temporal_attention,
    diagnose_temporal_attention_run,
    validate_diagnostics_compatibility,
    validate_temporal_attention_diagnostics_compatibility,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.schemas import (
    TemporalAttentionExecutionPath,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.temporal_attention.temporal_attention import (
    TemporalAttentionPooler,
)


N = 3
T = 4
H = 4


def _history(
    *,
    all_zero: bool = False,
    include_observed_mask: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> HistoricalSequenceInputs:
    mask = (
        torch.zeros(
            N,
            T,
            dtype=torch.bool,
            device=device,
        )
        if all_zero
        else torch.tensor(
            [
                [True, True, False, False],
                [False, False, False, False],
                [True, True, True, True],
            ],
            dtype=torch.bool,
            device=device,
        )
    )

    values = torch.zeros(
        N,
        T,
        H,
        dtype=dtype,
        device=device,
    )
    for node_index in range(
        N
    ):
        valid_slots = torch.nonzero(
            mask[
                node_index
            ],
            as_tuple=False,
        ).flatten()
        for logical_index, storage_index in enumerate(
            valid_slots.tolist()
        ):
            values[
                node_index,
                storage_index,
            ] = torch.tensor(
                [
                    100.0 * node_index + 10.0 * logical_index + 1.0,
                    100.0 * node_index + 10.0 * logical_index + 2.0,
                    100.0 * node_index + 10.0 * logical_index + 3.0,
                    100.0 * node_index + 10.0 * logical_index + 4.0,
                ],
                dtype=dtype,
                device=device,
            )

    observed = None
    if include_observed_mask:
        observed = mask.unsqueeze(
            -1
        ).expand(
            -1,
            -1,
            H,
        ).clone()
        if not all_zero:
            observed[
                0,
                1,
            ] = False

    return HistoricalSequenceInputs(
        history=values,
        timestep_mask=mask,
        node_axis=TemporalNodeAxis(
            node_ids=(
                "n0",
                "n1",
                "n2",
            ),
            node_batch_index=torch.tensor(
                [0, 0, 1],
                dtype=torch.long,
                device=device,
            ),
            graph_count=2,
            graph_ids=(
                "g0",
                "g1",
            ),
            source_fingerprint="diagnostics-node-axis",
        ),
        feature_axis=TemporalFeatureAxis(
            feature_names=(
                "f0",
                "f1",
                "f2",
                "f3",
            ),
            source_fingerprint="diagnostics-feature-axis",
        ),
        temporal_coordinates=RelativeTemporalCoordinates(
            values=torch.zeros(
                N,
                T,
                dtype=dtype,
                device=device,
            ),
            unit="months",
        ),
        source_provenance=MemorySourceProvenance(
            source_name="diagnostics-panel",
            source_kind="history",
            source_fingerprint="diagnostics-source",
        ),
        padding_direction=TemporalPaddingDirection.RIGHT,
        zero_length_policy=(
            HistoryZeroLengthPolicy.ALLOW_ZERO_HISTORY
        ),
        feature_observed_mask=observed,
    )


def _encoding(
    **kwargs: Any,
) -> TemporalSequenceEncoding:
    history = _history(
        **kwargs
    )
    architecture = MemoryArchitectureProvenance(
        component_name="identity",
        component_kind="identity_sequence",
        architecture_fingerprint="diagnostics-identity-architecture",
    )
    lineage = MemoryExecutionLineage(
        operation_name="identity",
        source_lineage_fingerprints=(
            history.lineage_fingerprint(),
        ),
        architecture_fingerprint="diagnostics-identity-architecture",
        node_axis_fingerprint=history.node_axis.fingerprint(),
        temporal_axis_fingerprint=(
            history.temporal_alignment_fingerprint()
        ),
        feature_axis_fingerprint=history.feature_axis.fingerprint(),
    )
    return TemporalSequenceEncoding(
        encoded_sequence=history.history,
        source_history=history,
        encoder_kind=TemporalSequenceEncoderKind.IDENTITY_SEQUENCE,
        computation_provenance=MemoryComputationProvenance(
            architecture=architecture,
            lineage=lineage,
        ),
    )


def _config(
    mode: TemporalAttentionScoreMode,
) -> TemporalAttentionConfig:
    if mode == TemporalAttentionScoreMode.UNIFORM:
        return TemporalAttentionConfig(
            sequence_dim=H,
            score_mode=mode,
            num_heads=1,
            head_reduction=TemporalPoolingHeadReduction.SINGLE_HEAD,
            zero_history_policy=TemporalPoolingZeroHistoryPolicy.ZERO,
        )
    if mode == TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY:
        return TemporalAttentionConfig(
            sequence_dim=H,
            score_mode=mode,
            num_heads=2,
            head_reduction=TemporalPoolingHeadReduction.MEAN,
            zero_history_policy=TemporalPoolingZeroHistoryPolicy.ZERO,
        )
    return TemporalAttentionConfig(
        sequence_dim=H,
        score_mode=mode,
        num_heads=2,
        head_reduction=TemporalPoolingHeadReduction.CONCAT,
        zero_history_policy=TemporalPoolingZeroHistoryPolicy.ZERO,
    )


def _module_and_run(
    mode: TemporalAttentionScoreMode = TemporalAttentionScoreMode.UNIFORM,
    *,
    all_zero: bool = False,
    include_observed_mask: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
):
    source = _encoding(
        all_zero=all_zero,
        include_observed_mask=include_observed_mask,
        dtype=dtype,
        device=device,
    )
    module = TemporalAttentionPooler(
        _config(
            mode
        )
    )
    if mode != TemporalAttentionScoreMode.UNIFORM:
        module = module.to(
            dtype=dtype,
            device=device,
        )
    else:
        module = module.to(
            device=device,
        )
    run = module(
        source
    )
    return module, run


def _assert_tensor_free(
    value: Any,
) -> None:
    assert not isinstance(
        value,
        torch.Tensor,
    )
    if isinstance(
        value,
        dict,
    ):
        for nested in value.values():
            _assert_tensor_free(
                nested
            )
    elif isinstance(
        value,
        (
            tuple,
            list,
        ),
    ):
        for nested in value:
            _assert_tensor_free(
                nested
            )
    elif hasattr(
        value,
        "__dataclass_fields__",
    ):
        for field_name in value.__dataclass_fields__:
            _assert_tensor_free(
                getattr(
                    value,
                    field_name,
                )
            )


@pytest.mark.parametrize(
    "value",
    (
        TEMPORAL_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION,
        TEMPORAL_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION,
        TEMPORAL_ATTENTION_DIAGNOSTICS_SCORE_FINITE_POLICY,
        TEMPORAL_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY,
        TEMPORAL_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY,
        TEMPORAL_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY,
        TEMPORAL_ATTENTION_DIAGNOSTICS_PER_HEAD_POLICY,
        TEMPORAL_ATTENTION_DIAGNOSTICS_OUTPUT_NORM_POLICY,
        TEMPORAL_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY,
        TEMPORAL_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY,
        TEMPORAL_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    ),
)
def test_diagnostic_policy_strings_are_nonempty(
    value: str,
) -> None:
    assert isinstance(
        value,
        str,
    )
    assert value


def test_near_one_hot_threshold_is_frozen() -> None:
    assert TEMPORAL_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD == 0.99


def test_diagnostic_aliases_are_exact() -> None:
    assert TemporalAttentionDiagnosticReport is TemporalAttentionDiagnostics
    assert compute_temporal_attention_pooling_diagnostics is (
        compute_temporal_attention_diagnostics
    )
    assert diagnose_temporal_attention_run is (
        compute_temporal_attention_diagnostics
    )
    assert diagnose_temporal_attention is (
        compute_temporal_attention_diagnostics
    )
    assert validate_diagnostics_compatibility is (
        validate_temporal_attention_diagnostics_compatibility
    )


def test_diagnostic_record_is_frozen_and_tensor_free() -> None:
    module, run = _module_and_run()
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    _assert_tensor_free(
        diagnostic
    )
    _assert_tensor_free(
        diagnostic.semantic_dict()
    )

    with pytest.raises(
        FrozenInstanceError
    ):
        diagnostic.num_nodes = 99  # type: ignore[misc]


def test_diagnostics_do_not_rerun_pooler_or_stages() -> None:
    module, run = _module_and_run(
        TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
    )
    calls = {
        "module": 0,
        "scorer": 0,
    }
    handles = (
        module.register_forward_hook(
            lambda *_: calls.__setitem__(
                "module",
                calls[
                    "module"
                ] + 1,
            )
        ),
        module.scorer.register_forward_hook(
            lambda *_: calls.__setitem__(
                "scorer",
                calls[
                    "scorer"
                ] + 1,
            )
        ),
    )
    try:
        compute_temporal_attention_diagnostics(
            module,
            run,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert calls == {
        "module": 0,
        "scorer": 0,
    }


def test_structural_statistics_are_exact() -> None:
    module, run = _module_and_run()
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    assert diagnostic.num_nodes == 3
    assert diagnostic.num_attention_heads == 1
    assert diagnostic.storage_sequence_length == 4
    assert diagnostic.sequence_dim == 4
    assert diagnostic.output_dim == 4
    assert diagnostic.num_nonempty_nodes == 2
    assert diagnostic.num_zero_history_nodes == 1
    assert diagnostic.minimum_valid_length == 0
    assert diagnostic.mean_valid_length == pytest.approx(
        2.0
    )
    assert diagnostic.maximum_valid_length == 4
    assert diagnostic.valid_timestep_count == 6
    assert diagnostic.valid_node_head_row_count == 2


def test_uniform_concentration_statistics_are_exact() -> None:
    module, run = _module_and_run()
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    expected_entropy = (
        math.log(
            2.0
        )
        + math.log(
            4.0
        )
    ) / 2.0

    assert diagnostic.mean_entropy == pytest.approx(
        expected_entropy
    )
    assert diagnostic.mean_normalized_entropy == pytest.approx(
        1.0
    )
    assert diagnostic.mean_maximum_weight == pytest.approx(
        (
            0.5
            + 0.25
        )
        / 2.0
    )
    assert diagnostic.near_one_hot_fraction == pytest.approx(
        0.0
    )
    assert diagnostic.mean_entropy_by_head == pytest.approx(
        (
            expected_entropy,
        )
    )
    assert diagnostic.mean_maximum_weight_by_head == pytest.approx(
        (
            0.375,
        )
    )


@pytest.mark.parametrize(
    "mode",
    tuple(
        TemporalAttentionScoreMode
    ),
)
def test_numerical_integrity_metrics_are_clean(
    mode: TemporalAttentionScoreMode,
) -> None:
    module, run = _module_and_run(
        mode
    )
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    assert diagnostic.nonfinite_score_count == 0
    assert diagnostic.nonfinite_weight_count == 0
    assert diagnostic.nonfinite_pooled_output_count == 0
    assert diagnostic.maximum_invalid_timestep_mass == 0.0
    assert diagnostic.maximum_row_normalization_error <= 1e-6
    assert diagnostic.maximum_zero_history_output_magnitude == 0.0
    assert diagnostic.mean_pooled_output_norm >= 0.0
    assert diagnostic.maximum_pooled_output_norm >= (
        diagnostic.mean_pooled_output_norm
    )


def test_explicit_all_features_missing_timestep_is_counted() -> None:
    module, run = _module_and_run(
        include_observed_mask=True
    )
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    assert diagnostic.feature_observation_mask_available
    assert diagnostic.all_features_missing_valid_timestep_count == 1


def test_missingness_unavailable_is_not_guessed() -> None:
    module, run = _module_and_run(
        include_observed_mask=False
    )
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    assert not diagnostic.feature_observation_mask_available
    assert diagnostic.all_features_missing_valid_timestep_count == 0


@pytest.mark.parametrize(
    "mode",
    tuple(
        TemporalAttentionScoreMode
    ),
)
def test_parameter_counts_match_module(
    mode: TemporalAttentionScoreMode,
) -> None:
    module, run = _module_and_run(
        mode
    )
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    assert diagnostic.parameter_count == sum(
        parameter.numel()
        for parameter in module.parameters()
    )
    assert diagnostic.trainable_parameter_count == sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def test_all_zero_diagnostics_use_no_valid_row_semantics() -> None:
    module, run = _module_and_run(
        TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY,
        all_zero=True,
    )
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    assert diagnostic.execution_path == (
        TemporalAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
    )
    assert diagnostic.num_nonempty_nodes == 0
    assert diagnostic.num_zero_history_nodes == 3
    assert diagnostic.valid_node_head_row_count == 0
    assert diagnostic.mean_entropy is None
    assert diagnostic.mean_normalized_entropy is None
    assert diagnostic.mean_maximum_weight is None
    assert diagnostic.near_one_hot_fraction is None
    assert diagnostic.mean_entropy_by_head == (
        None,
        None,
    )
    assert diagnostic.mean_maximum_weight_by_head == (
        None,
        None,
    )
    assert diagnostic.mean_pooled_state_norm_by_head == (
        None,
        None,
    )
    assert diagnostic.mean_pooled_output_norm == 0.0
    assert diagnostic.maximum_pooled_output_norm == 0.0


def test_custom_near_one_hot_threshold_is_recorded() -> None:
    module, run = _module_and_run()
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
        near_one_hot_threshold=0.4,
    )

    assert diagnostic.near_one_hot_threshold == 0.4
    assert diagnostic.near_one_hot_fraction == pytest.approx(
        0.5
    )


@pytest.mark.parametrize(
    "bad_threshold",
    (
        0.0,
        -1.0,
        1.1,
        float(
            "nan"
        ),
        True,
    ),
)
def test_invalid_near_one_hot_threshold_is_rejected(
    bad_threshold: Any,
) -> None:
    module, run = _module_and_run()

    with pytest.raises(
        ValueError
    ):
        compute_temporal_attention_diagnostics(
            module,
            run,
            near_one_hot_threshold=bad_threshold,
        )


def test_diagnostic_fingerprint_is_stable() -> None:
    module, run = _module_and_run()
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    assert diagnostic.fingerprint() == diagnostic.fingerprint()


def test_different_modes_change_diagnostic_fingerprint() -> None:
    uniform_module, uniform_run = _module_and_run()
    learned_module, learned_run = _module_and_run(
        TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
    )

    uniform = compute_temporal_attention_diagnostics(
        uniform_module,
        uniform_run,
    )
    learned = compute_temporal_attention_diagnostics(
        learned_module,
        learned_run,
    )

    assert uniform.fingerprint() != learned.fingerprint()


def test_parameter_updates_after_run_do_not_break_compatibility() -> None:
    module, run = _module_and_run(
        TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
    )

    with torch.no_grad():
        next(
            module.parameters()
        ).add_(
            1.0
        )

    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    assert diagnostic.architecture_fingerprint == (
        run.architecture_fingerprint
    )


def test_architecture_mismatch_is_rejected() -> None:
    _, run = _module_and_run()
    incompatible = TemporalAttentionPooler(
        _config(
            TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
        )
    ).to(
        dtype=torch.float64
    )

    with pytest.raises(
        ValueError,
        match="architecture",
    ):
        compute_temporal_attention_diagnostics(
            incompatible,
            run,
        )


def test_wrong_diagnostic_types_are_rejected() -> None:
    module, run = _module_and_run()

    with pytest.raises(
        TypeError
    ):
        compute_temporal_attention_diagnostics(
            object(),  # type: ignore[arg-type]
            run,
        )

    with pytest.raises(
        TypeError
    ):
        compute_temporal_attention_diagnostics(
            module,
            object(),  # type: ignore[arg-type]
        )


def test_primary_diagnostic_signature_is_explicit() -> None:
    assert tuple(
        inspect.signature(
            compute_temporal_attention_diagnostics
        ).parameters
    ) == (
        "module",
        "run",
        "near_one_hot_threshold",
    )


# =============================================================================
# Package exports
# =============================================================================


def test_package_public_modules_include_diagnostics() -> None:
    assert attention_package.TEMPORAL_ATTENTION_PUBLIC_MODULES == (
        "schemas",
        "score_functions",
        "masked_normalization",
        "pooling",
        "head_reduction",
        "temporal_attention",
        "diagnostics",
    )
    assert attention_package.TEMPORAL_ATTENTION_PRIVATE_MODULES == (
        "_provenance",
    )


def test_package_all_is_duplicate_free_and_resolvable() -> None:
    exported = attention_package.__all__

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
            attention_package,
            name,
        )


def test_every_public_submodule_export_is_reexported_exactly() -> None:
    for module_name in attention_package.TEMPORAL_ATTENTION_PUBLIC_MODULES:
        module = getattr(
            attention_package,
            module_name,
        )

        for name in module.__all__:
            assert name in attention_package.__all__
            assert getattr(
                attention_package,
                name,
            ) is getattr(
                module,
                name,
            )


def test_diagnostic_api_is_available_from_package_root() -> None:
    assert attention_package.TemporalAttentionDiagnostics is (
        TemporalAttentionDiagnostics
    )
    assert attention_package.compute_temporal_attention_diagnostics is (
        compute_temporal_attention_diagnostics
    )
    assert (
        attention_package
        .validate_temporal_attention_diagnostics_compatibility
        is validate_temporal_attention_diagnostics_compatibility
    )


@pytest.mark.parametrize(
    "private_name",
    (
        "build_temporal_attention_computation_provenance",
        "build_temporal_attention_architecture_provenance",
        "build_parameter_snapshot_provenance",
        "validate_parameter_snapshot_provenance",
        "validate_temporal_attention_module_source_compatibility",
    ),
)
def test_private_provenance_symbols_are_not_package_exports(
    private_name: str,
) -> None:
    assert private_name not in attention_package.__all__
    assert not hasattr(
        attention_package,
        private_name,
    )


def test_package_import_allocates_no_pooler_instance() -> None:
    assert not any(
        isinstance(
            value,
            TemporalAttentionPooler,
        )
        for value in vars(
            attention_package
        ).values()
    )


def test_package_reimport_preserves_public_identity() -> None:
    reloaded = importlib.reload(
        attention_package
    )

    assert reloaded.TemporalAttentionPooler is TemporalAttentionPooler
    assert reloaded.TemporalAttentionDiagnostics is (
        TemporalAttentionDiagnostics
    )
    assert len(
        reloaded.__all__
    ) == len(
        set(
            reloaded.__all__
        )
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available.",
)
@pytest.mark.parametrize(
    "mode",
    tuple(
        TemporalAttentionScoreMode
    ),
)
def test_cuda_diagnostics_are_tensor_free(
    mode: TemporalAttentionScoreMode,
) -> None:
    module, run = _module_and_run(
        mode,
        dtype=torch.float32,
        device="cuda",
    )
    diagnostic = compute_temporal_attention_diagnostics(
        module,
        run,
    )

    _assert_tensor_free(
        diagnostic
    )
    assert diagnostic.nonfinite_weight_count == 0
    assert diagnostic.nonfinite_pooled_output_count == 0
