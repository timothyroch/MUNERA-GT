"""
Focused tests for the bounded Phase 12 node-level regression readout.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                model/
                    test_readout.py

Implementation under test:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                readout.py

The suite freezes:

- direct-linear and hidden-MLP architectures;
- exact prediction shape and numerical execution;
- gradients to the source node state and every readout parameter;
- train/eval dropout behavior and deterministic evaluation;
- float32, float64, and optional CUDA execution;
- state-dict serialization;
- exact PredictionAlignment assembly;
- explicit RunMetadata validation;
- target-axis compatibility;
- ReadoutRun object-identity continuity;
- output metadata protection and immutability;
- architecture, parameter, and lineage fingerprints;
- strict rejection of unsupported heads and invalid runtime contracts;
- exactly one numerical readout execution per rich forward call.

The fixtures construct one already completed disabled message-passing run without
executing Phase 9, Phase 11, fusion, or functional message passing. Those
subsystems retain their own focused suites.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from torch.nn import functional as functional

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.config import (
    PredictionHeadConfig,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.constants import (
    PREDICTION_HEAD_MULTI_HORIZON,
    PREDICTION_HEAD_NONNEGATIVE_REGRESSION,
    PREDICTION_HEAD_POISSON_RATE,
    PREDICTION_HEAD_REGRESSION,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    readout as readout_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.readout import (
    READOUT_ACTIVATION_NAME,
    READOUT_ALIGNMENT_POLICY,
    READOUT_COMPONENT_KIND,
    READOUT_COMPONENT_NAME,
    READOUT_COUNT_RATE_POLICY,
    READOUT_IMPLEMENTATION_VERSION,
    READOUT_OUTPUT_TRANSFORMATION,
    READOUT_PARAMETER_OWNERSHIP_POLICY,
    READOUT_RANKING_SCORE_POLICY,
    READOUT_RESERVED_OUTPUT_METADATA_KEYS,
    READOUT_RUN_METADATA_POLICY,
    READOUT_SCIENTIFIC_INTERPRETATION,
    READOUT_STAGE_ORDER,
    READOUT_SUPPORTED_HEAD_TYPES,
    ModelReadout,
    NodeRegressionReadout,
    RegressionReadout,
    assemble_regression_prediction_output,
    build_node_regression_readout,
    build_prediction_alignment,
    run_readout,
    run_readout_with_run,
    validate_readout_run_metadata,
    validate_readout_target_contract,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.schemas import (
    MessagePassingExecutionPath,
    MessagePassingPipelineRun,
    NodeStatePipelineRun,
    ReadoutRun,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.schemas import (
    ContractVersions,
    PredictionAlignment,
    PredictionOutput,
    RunMetadata,
)


NODE_COUNT = 5
GRAPH_COUNT = 2
INPUT_DIM = 7
TARGET_COUNT = 2

NODE_IDS = tuple(
    f"node-{index}"
    for index in range(
        NODE_COUNT
    )
)
NODE_BATCH_INDEX_VALUES = (
    0,
    0,
    1,
    1,
    1,
)
HAZARD_ID_VALUES = (
    11,
    17,
)

TARGET_NAMES = (
    "water_drainage_count",
    "road_disruption_count",
)
TARGET_HORIZONS = (
    "next_1_month",
    "next_3_months",
)

ORIGIN_TIME = (
    date(
        2026,
        1,
        1,
    ),
    date(
        2026,
        2,
        1,
    ),
)
TARGET_START_TIME = (
    (
        date(
            2026,
            2,
            1,
        ),
        date(
            2026,
            2,
            1,
        ),
    ),
    (
        date(
            2026,
            3,
            1,
        ),
        date(
            2026,
            3,
            1,
        ),
    ),
)



TARGET_END_TIME = (
    (
        date(
            2026,
            2,
            28,
        ),
        date(
            2026,
            4,
            30,
        ),
    ),
    (
        date(
            2026,
            3,
            31,
        ),
        date(
            2026,
            5,
            31,
        ),
    ),
)

DATASET_VERSION = "dataset-v1"
GRAPH_VERSION = "graph-v1"
EXPERIMENT_NAME = "phase12-readout-tests"


# =============================================================================
# Isolated completed-run fixtures
# =============================================================================


def _allocate(
    cls: type[Any],
    /,
    **attributes: Any,
) -> Any:
    """
    Allocate one exact runtime type without executing its constructor.

    Only ``NodeStatePipelineRun`` is allocated this way. The readout boundary
    needs an already completed typed source run, while the full node-state
    construction is owned by another focused suite.
    """

    instance = object.__new__(
        cls
    )

    for name, value in attributes.items():
        object.__setattr__(
            instance,
            name,
            value,
        )

    return instance


@pytest.fixture(autouse=True)
def _stable_node_state_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        NodeStatePipelineRun,
        "lineage_fingerprint",
        lambda self: "node-state-lineage",
    )


def _config(
    *,
    head_type: str = PREDICTION_HEAD_REGRESSION,
    hidden_dims: tuple[int, ...] = (
        11,
        5,
    ),
    dropout: float = 0.0,
    output_bias: bool = True,
    higher_is_riskier: bool = True,
    num_targets: int = TARGET_COUNT,
    target_names: tuple[str, ...] = TARGET_NAMES,
    target_horizons: tuple[str, ...] = (
        TARGET_HORIZONS
    ),
) -> PredictionHeadConfig:
    return PredictionHeadConfig(
        head_type=head_type,
        num_targets=num_targets,
        target_names=target_names,
        target_horizons=(
            target_horizons
        ),
        hidden_dims=hidden_dims,
        dropout=dropout,
        output_bias=output_bias,
        higher_is_riskier=(
            higher_is_riskier
        ),
    )


def _run_metadata(
    *,
    checkpoint_id: str = "checkpoint-001",
    run_id: str = "run-001",
    experiment_name: str = (
        EXPERIMENT_NAME
    ),
    random_seed: int = 42,
    dataset_version: str = (
        DATASET_VERSION
    ),
    graph_version: str = (
        GRAPH_VERSION
    ),
    config_hash: str = "config-hash-001",
) -> RunMetadata:
    return RunMetadata(
        checkpoint_id=checkpoint_id,
        run_id=run_id,
        experiment_name=(
            experiment_name
        ),
        random_seed=random_seed,
        dataset_version=(
            dataset_version
        ),
        graph_version=graph_version,
        config_hash=config_hash,
    )


def _state(
    *,
    node_count: int = NODE_COUNT,
    width: int = INPUT_DIM,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
) -> torch.Tensor:
    values = torch.linspace(
        -1.0,
        1.0,
        steps=node_count * width,
        dtype=dtype,
        device=device,
    ).reshape(
        node_count,
        width,
    )

    return (
        values
        .clone()
        .detach()
        .requires_grad_(
            requires_grad
        )
    )


def _graph(
    *,
    device: torch.device | str = "cpu",
    target_names: tuple[str, ...] = (
        TARGET_NAMES
    ),
    target_horizons: tuple[str, ...] = (
        TARGET_HORIZONS
    ),
    targets: torch.Tensor | None = None,
    dataset_version: str = (
        DATASET_VERSION
    ),
    graph_version: str = (
        GRAPH_VERSION
    ),
    experiment_name: str | None = (
        EXPERIMENT_NAME
    ),
    target_start_time: (
        tuple[
            tuple[str, ...],
            ...,
        ]
        | None
    ) = TARGET_START_TIME,
    target_end_time: (
        tuple[
            tuple[str, ...],
            ...,
        ]
        | None
    ) = TARGET_END_TIME,
) -> SimpleNamespace:
    node_batch_index = torch.tensor(
        NODE_BATCH_INDEX_VALUES,
        dtype=torch.long,
        device=device,
    )
    hazard_ids = torch.tensor(
        HAZARD_ID_VALUES,
        dtype=torch.long,
        device=device,
    )
    contract_versions = (
        ContractVersions.current()
    )

    temporal = SimpleNamespace(
        origin_time=ORIGIN_TIME,
        target_start_time_by_graph_target=(
            target_start_time
        ),
        target_end_time_by_graph_target=(
            target_end_time
        ),
    )
    metadata = SimpleNamespace(
        dataset_version=dataset_version,
        graph_version=graph_version,
        experiment_name=(
            experiment_name
        ),
    )

    return SimpleNamespace(
        external_node_ids=NODE_IDS,
        node_batch_index=(
            node_batch_index
        ),
        hazard_ids=hazard_ids,
        hazard_scope="graph",
        temporal=temporal,
        contract_versions=(
            contract_versions
        ),
        metadata=metadata,
        target_names=target_names,
        target_horizons=(
            target_horizons
        ),
        targets=targets,
    )


def _message_run(
    *,
    final_node_state: torch.Tensor | None = None,
    graph: SimpleNamespace | None = None,
) -> MessagePassingPipelineRun:
    state = (
        _state()
        if final_node_state is None
        else final_node_state
    )
    source_graph = (
        _graph(
            device=state.device
        )
        if graph is None
        else graph
    )
    fusion_output = SimpleNamespace(
        fused_state=state,
        item_count=int(
            state.shape[0]
        ),
        output_dim=int(
            state.shape[1]
        ),
    )
    source_inputs = SimpleNamespace(
        source_graph=source_graph
    )
    node_state_run = _allocate(
        NodeStatePipelineRun,
        source_inputs=source_inputs,
        fusion_output=fusion_output,
    )

    return MessagePassingPipelineRun(
        source_node_state_run=(
            node_state_run
        ),
        execution_path=(
            MessagePassingExecutionPath
            .DISABLED_PASSTHROUGH
        ),
        final_node_state=state,
    )


def _unchecked_message_run(
    *,
    final_node_state: torch.Tensor,
    graph: SimpleNamespace | None = None,
) -> MessagePassingPipelineRun:
    """
    Build an exact MessagePassingPipelineRun type while bypassing its schema.

    This is used only to prove that the readout independently rejects invalid
    source matrices that a valid upstream run would normally prevent.
    """

    source_graph = (
        _graph(
            device=(
                final_node_state
                .device
            )
        )
        if graph is None
        else graph
    )
    fusion_output = SimpleNamespace(
        fused_state=(
            final_node_state
        ),
        item_count=int(
            final_node_state
            .shape[0]
        )
        if final_node_state.ndim >= 1
        else 0,
        output_dim=int(
            final_node_state
            .shape[1]
        )
        if final_node_state.ndim == 2
        else 0,
    )
    node_state_run = _allocate(
        NodeStatePipelineRun,
        source_inputs=(
            SimpleNamespace(
                source_graph=(
                    source_graph
                )
            )
        ),
        fusion_output=(
            fusion_output
        ),
    )

    return _allocate(
        MessagePassingPipelineRun,
        source_node_state_run=(
            node_state_run
        ),
        execution_path=(
            MessagePassingExecutionPath
            .DISABLED_PASSTHROUGH
        ),
        final_node_state=(
            final_node_state
        ),
        functional_inputs=None,
        stack_run=None,
        run_name=(
            "unchecked_message_run"
        ),
        schema_version="0.1",
    )


def _readout(
    *,
    input_dim: int = INPUT_DIM,
    config: PredictionHeadConfig | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> NodeRegressionReadout:
    module = NodeRegressionReadout(
        input_dim=input_dim,
        config=(
            _config()
            if config is None
            else config
        ),
    )
    return module.to(
        device=device,
        dtype=dtype,
    )


# =============================================================================
# Public identity and architecture construction
# =============================================================================


def test_readout_public_identity_is_frozen() -> None:
    assert READOUT_IMPLEMENTATION_VERSION == "0.1"
    assert READOUT_COMPONENT_NAME == (
        "node_regression_readout"
    )
    assert READOUT_COMPONENT_KIND == (
        "node_level_multi_target_regression_projection"
    )
    assert READOUT_ACTIVATION_NAME == "gelu"
    assert READOUT_OUTPUT_TRANSFORMATION == (
        "identity"
    )
    assert READOUT_SUPPORTED_HEAD_TYPES == (
        PREDICTION_HEAD_REGRESSION,
        PREDICTION_HEAD_NONNEGATIVE_REGRESSION,
        PREDICTION_HEAD_POISSON_RATE,
    )
    assert READOUT_STAGE_ORDER == (
        "source_message_passing_validation",
        "hidden_projection",
        "regression_projection",
        "prediction_alignment_assembly",
        "prediction_output_assembly",
        "completed_run_assembly",
    )


def test_readout_policy_strings_remain_bounded() -> None:
    assert "not_produced" in (
        READOUT_COUNT_RATE_POLICY
    )
    assert "not_produced" in (
        READOUT_RANKING_SCORE_POLICY
    )
    assert "explicit_run_metadata" in (
        READOUT_RUN_METADATA_POLICY
    )
    assert "preserve_exact_graph" in (
        READOUT_ALIGNMENT_POLICY
    )
    assert "readout_owns" in (
        READOUT_PARAMETER_OWNERSHIP_POLICY
    )
    assert "not_causal" in (
        READOUT_SCIENTIFIC_INTERPRETATION
    )


def test_readout_aliases_preserve_exact_class_identity() -> None:
    assert RegressionReadout is (
        NodeRegressionReadout
    )
    assert ModelReadout is (
        NodeRegressionReadout
    )


def test_readout_exports_are_unique_and_resolved() -> None:
    assert len(
        readout_module.__all__
    ) == len(
        set(
            readout_module.__all__
        )
    )

    for name in (
        readout_module.__all__
    ):
        assert isinstance(
            name,
            str,
        )
        assert name
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            readout_module,
            name,
        )


def test_direct_linear_readout_has_no_hidden_modules() -> None:
    config = _config(
        hidden_dims=(),
        output_bias=True,
    )
    readout = _readout(
        config=config
    )

    assert len(
        readout.hidden_layers
    ) == 0
    assert len(
        readout.hidden_dropouts
    ) == 0
    assert (
        readout
        .output_layer
        .in_features
        == INPUT_DIM
    )
    assert (
        readout
        .output_layer
        .out_features
        == TARGET_COUNT
    )
    assert (
        readout.output_layer.bias
        is not None
    )

    expected = (
        TARGET_COUNT * INPUT_DIM
        + TARGET_COUNT
    )
    assert readout.parameter_count == expected


def test_direct_linear_readout_without_output_bias() -> None:
    readout = _readout(
        config=_config(
            hidden_dims=(),
            output_bias=False,
        )
    )

    assert (
        readout.output_layer.bias
        is None
    )
    assert (
        readout.parameter_count
        == TARGET_COUNT * INPUT_DIM
    )


def test_hidden_mlp_construction_matches_config() -> None:
    config = _config(
        hidden_dims=(
            13,
            9,
            4,
        ),
        dropout=0.25,
    )
    readout = _readout(
        config=config
    )

    assert len(
        readout.hidden_layers
    ) == 3
    assert len(
        readout.hidden_dropouts
    ) == 3

    expected_pairs = (
        (
            INPUT_DIM,
            13,
        ),
        (
            13,
            9,
        ),
        (
            9,
            4,
        ),
    )

    for index, (
        layer,
        expected,
    ) in enumerate(
        zip(
            readout.hidden_layers,
            expected_pairs,
            strict=True,
        )
    ):
        assert isinstance(
            layer,
            nn.Linear,
        )
        assert (
            layer.in_features,
            layer.out_features,
        ) == expected
        assert isinstance(
            readout
            .hidden_dropouts[
                index
            ],
            nn.Dropout,
        )
        assert (
            readout
            .hidden_dropouts[
                index
            ]
            .p
            == pytest.approx(
                0.25
            )
        )

    assert (
        readout
        .output_layer
        .in_features
        == 4
    )


@pytest.mark.parametrize(
    (
        "input_dim",
        "exception_type",
        "message",
    ),
    (
        (
            0,
            ValueError,
            "strictly positive",
        ),
        (
            -1,
            ValueError,
            "strictly positive",
        ),
        (
            True,
            TypeError,
            "integer",
        ),
        (
            3.5,
            TypeError,
            "integer",
        ),
    ),
)
def test_readout_rejects_invalid_input_dim(
    input_dim: Any,
    exception_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(
        exception_type,
        match=message,
    ):
        NodeRegressionReadout(
            input_dim=input_dim,
            config=_config(),
        )


def test_readout_rejects_wrong_config_type() -> None:
    with pytest.raises(
        TypeError,
        match="PredictionHeadConfig",
    ):
        NodeRegressionReadout(
            input_dim=INPUT_DIM,
            config=object(),  # type: ignore[arg-type]
        )


def test_readout_rejects_canonical_but_unsupported_head() -> None:
    config = _config(
        head_type=(
            PREDICTION_HEAD_MULTI_HORIZON
        ),
    )

    with pytest.raises(
        NotImplementedError,
        match="not implemented",
    ):
        NodeRegressionReadout(
            input_dim=INPUT_DIM,
            config=config,
        )


def test_builder_returns_valid_readout() -> None:
    config = _config()

    readout = (
        build_node_regression_readout(
            input_dim=INPUT_DIM,
            config=config,
        )
    )

    assert isinstance(
        readout,
        NodeRegressionReadout,
    )
    assert readout.config is config
    assert readout.input_dim == INPUT_DIM


# =============================================================================
# Numerical execution
# =============================================================================


def test_direct_linear_numerics_match_torch_linear() -> None:
    readout = _readout(
        config=_config(
            hidden_dims=(),
        )
    )
    source = _state()

    with torch.no_grad():
        readout.output_layer.weight.copy_(
            torch.tensor(
                (
                    (
                        0.5,
                        -0.25,
                        0.1,
                        0.2,
                        -0.4,
                        0.3,
                        0.7,
                    ),
                    (
                        -0.1,
                        0.4,
                        0.2,
                        -0.3,
                        0.6,
                        0.5,
                        -0.2,
                    ),
                ),
                dtype=source.dtype,
            )
        )
        assert (
            readout.output_layer.bias
            is not None
        )
        readout.output_layer.bias.copy_(
            torch.tensor(
                (
                    0.3,
                    -0.2,
                ),
                dtype=source.dtype,
            )
        )

    observed = readout.predict_tensor(
        source
    )
    expected = functional.linear(
        source,
        readout.output_layer.weight,
        readout.output_layer.bias,
    )

    assert torch.equal(
        observed,
        expected,
    )


@pytest.mark.parametrize(
    "hidden_dims",
    (
        (),
        (
            8,
        ),
        (
            12,
            6,
        ),
    ),
)
def test_prediction_shape_matches_node_and_target_axes(
    hidden_dims: tuple[int, ...],
) -> None:
    readout = _readout(
        config=_config(
            hidden_dims=hidden_dims
        )
    )
    output = readout.predict_tensor(
        _state()
    )

    assert output.shape == (
        NODE_COUNT,
        TARGET_COUNT,
    )
    assert bool(
        torch.isfinite(
            output
        ).all().item()
    )


def test_gradient_reaches_source_and_every_parameter() -> None:
    source = _state(
        requires_grad=True
    )
    run = _message_run(
        final_node_state=source
    )
    readout = _readout(
        config=_config(
            hidden_dims=(
                10,
                6,
            ),
            dropout=0.0,
        )
    )
    readout.train()

    result = readout.forward_with_run(
        run,
        run_metadata=(
            _run_metadata()
        ),
    )

    weights = torch.arange(
        1,
        TARGET_COUNT + 1,
        dtype=result.prediction_mean.dtype,
        device=(
            result
            .prediction_mean
            .device
        ),
    )
    loss = (
        result.prediction_mean
        * weights
    ).sum()
    loss.backward()

    assert source.grad is not None
    assert bool(
        torch.isfinite(
            source.grad
        ).all().item()
    )
    assert bool(
        (
            source.grad.abs() > 0
        ).any().item()
    )

    for name, parameter in (
        readout.named_parameters()
    ):
        assert parameter.grad is not None, name
        assert bool(
            torch.isfinite(
                parameter.grad
            ).all().item()
        ), name


def test_eval_mode_is_deterministic_with_dropout_configured() -> None:
    readout = _readout(
        config=_config(
            hidden_dims=(
                32,
                16,
            ),
            dropout=0.75,
        )
    )
    source = torch.ones(
        64,
        INPUT_DIM,
    )

    readout.eval()
    first = readout.predict_tensor(
        source
    )
    second = readout.predict_tensor(
        source
    )

    assert torch.equal(
        first,
        second,
    )


def test_training_dropout_changes_outputs_across_masks() -> None:
    readout = _readout(
        config=_config(
            hidden_dims=(
                64,
            ),
            dropout=0.8,
        )
    )
    source = torch.ones(
        128,
        INPUT_DIM,
    )

    readout.train()

    torch.manual_seed(
        11
    )
    first = readout.predict_tensor(
        source
    )

    torch.manual_seed(
        29
    )
    second = readout.predict_tensor(
        source
    )

    assert not torch.equal(
        first,
        second,
    )


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
def test_readout_supports_float_runtime(
    dtype: torch.dtype,
) -> None:
    readout = _readout(
        dtype=dtype
    )
    source = _state(
        dtype=dtype
    )
    run = _message_run(
        final_node_state=source
    )

    result = readout.forward_with_run(
        run,
        run_metadata=(
            _run_metadata()
        ),
    )

    assert (
        result.prediction_mean.dtype
        == dtype
    )
    assert result.dtype == dtype
    assert result.device == source.device


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for this runtime contract test.",
)
def test_readout_supports_cuda() -> None:
    device = torch.device(
        "cuda",
        torch.cuda.current_device(),
    )
    readout = _readout(
        device=device
    )
    source = _state(
        device=device
    )
    graph = _graph(
        device=device
    )
    run = _message_run(
        final_node_state=source,
        graph=graph,
    )

    result = readout.forward_with_run(
        run,
        run_metadata=(
            _run_metadata()
        ),
    )

    assert result.device == device
    assert (
        result
        .public_output
        .alignment
        .node_batch_index
        .device
        == device
    )
    assert (
        result
        .public_output
        .alignment
        .hazard_ids
        .device
        == device
    )


def test_state_dict_round_trip_preserves_eval_output() -> None:
    config = _config(
        hidden_dims=(
            9,
            4,
        ),
        dropout=0.4,
    )
    first = _readout(
        config=config
    )
    second = _readout(
        config=config
    )

    first.eval()
    second.eval()

    second.load_state_dict(
        first.state_dict()
    )

    source = _state()

    first_output = (
        first.predict_tensor(
            source
        )
    )
    second_output = (
        second.predict_tensor(
            source
        )
    )

    assert torch.equal(
        first_output,
        second_output,
    )
    assert (
        first.parameter_fingerprint()
        == second.parameter_fingerprint()
    )


def test_forward_with_run_executes_prediction_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readout = _readout()
    run = _message_run()
    calls = 0

    original = (
        NodeRegressionReadout
        .predict_tensor
    )

    def wrapped(
        self: NodeRegressionReadout,
        source_node_state: torch.Tensor,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original(
            self,
            source_node_state,
        )

    monkeypatch.setattr(
        NodeRegressionReadout,
        "predict_tensor",
        wrapped,
    )

    result = readout.forward_with_run(
        run,
        run_metadata=(
            _run_metadata()
        ),
    )

    assert calls == 1
    assert isinstance(
        result,
        ReadoutRun,
    )


# =============================================================================
# Prediction alignment and provenance
# =============================================================================


def test_build_prediction_alignment_preserves_exact_graph_identity() -> None:
    graph = _graph()
    run = _message_run(
        graph=graph
    )
    config = _config()
    metadata = _run_metadata()

    alignment = (
        build_prediction_alignment(
            run,
            config=config,
            run_metadata=metadata,
        )
    )

    assert isinstance(
        alignment,
        PredictionAlignment,
    )
    assert (
        alignment.external_node_ids
        == graph.external_node_ids
    )
    assert (
        alignment.node_batch_index
        is graph.node_batch_index
    )
    assert (
        alignment.hazard_ids
        is graph.hazard_ids
    )
    assert (
        alignment.contract_versions
        is graph.contract_versions
    )
    assert (
        alignment.run_metadata
        is metadata
    )
    assert (
        alignment.origin_time
        is graph.temporal.origin_time
    )
    assert (
        alignment
        .target_start_time_by_graph_target
        is graph
        .temporal
        .target_start_time_by_graph_target
    )
    assert (
        alignment
        .target_end_time_by_graph_target
        is graph
        .temporal
        .target_end_time_by_graph_target
    )
    assert (
        alignment.target_names
        == config.target_names
    )
    assert (
        alignment.target_horizons
        == config.target_horizons
    )


def test_build_prediction_alignment_uses_config_axis_for_inference_graph() -> None:
    graph = _graph(
        target_names=(),
        target_horizons=(),
        target_start_time=None,
        target_end_time=None,
    )
    run = _message_run(
        graph=graph
    )
    config = _config()

    alignment = (
        build_prediction_alignment(
            run,
            config=config,
            run_metadata=(
                _run_metadata()
            ),
        )
    )

    assert (
        alignment.target_names
        == config.target_names
    )
    assert (
        alignment.target_horizons
        == config.target_horizons
    )


@pytest.mark.parametrize(
    (
        "metadata",
        "message",
    ),
    (
        (
            _run_metadata(
                dataset_version=(
                    "different-dataset"
                )
            ),
            "dataset_version",
        ),
        (
            _run_metadata(
                graph_version=(
                    "different-graph"
                )
            ),
            "graph_version",
        ),
        (
            _run_metadata(
                experiment_name=(
                    "different-experiment"
                )
            ),
            "experiment_name",
        ),
    ),
)
def test_run_metadata_must_match_batch_metadata(
    metadata: RunMetadata,
    message: str,
) -> None:
    run = _message_run()

    with pytest.raises(
        ValueError,
        match=message,
    ):
        validate_readout_run_metadata(
            run,
            metadata,
        )


def test_batch_without_experiment_name_accepts_run_experiment() -> None:
    graph = _graph(
        experiment_name=None
    )
    run = _message_run(
        graph=graph
    )

    validate_readout_run_metadata(
        run,
        _run_metadata(),
    )


def test_run_metadata_validation_rejects_wrong_types() -> None:
    run = _message_run()

    with pytest.raises(
        TypeError,
        match="MessagePassingPipelineRun",
    ):
        validate_readout_run_metadata(
            object(),  # type: ignore[arg-type]
            _run_metadata(),
        )

    with pytest.raises(
        TypeError,
        match="RunMetadata",
    ):
        validate_readout_run_metadata(
            run,
            object(),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    (
        "graph",
        "message",
    ),
    (
        (
            _graph(
                target_names=(
                    "different-a",
                    "different-b",
                )
            ),
            "target_names",
        ),
        (
            _graph(
                target_horizons=(
                    "different-a",
                    "different-b",
                )
            ),
            "target_horizons",
        ),
        (
            _graph(
                targets=torch.zeros(
                    NODE_COUNT,
                    TARGET_COUNT + 1,
                )
            ),
            "targets width",
        ),
    ),
)
def test_target_contract_rejects_graph_config_mismatch(
    graph: SimpleNamespace,
    message: str,
) -> None:
    run = _message_run(
        graph=graph
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        validate_readout_target_contract(
            run,
            _config(),
        )


def test_target_contract_rejects_wrong_types() -> None:
    run = _message_run()

    with pytest.raises(
        TypeError,
        match="MessagePassingPipelineRun",
    ):
        validate_readout_target_contract(
            object(),  # type: ignore[arg-type]
            _config(),
        )

    with pytest.raises(
        TypeError,
        match="PredictionHeadConfig",
    ):
        validate_readout_target_contract(
            run,
            object(),  # type: ignore[arg-type]
        )


# =============================================================================
# PredictionOutput and ReadoutRun assembly
# =============================================================================


def test_prediction_output_assembly_preserves_tensor_and_contract() -> None:
    run = _message_run()
    config = _config(
        higher_is_riskier=False
    )
    prediction_mean = torch.zeros(
        NODE_COUNT,
        TARGET_COUNT,
    )

    output = (
        assemble_regression_prediction_output(
            source_message_passing_run=run,
            prediction_mean=prediction_mean,
            config=config,
            run_metadata=(
                _run_metadata()
            ),
            metadata={
                "custom": {
                    "fold": 2
                }
            },
        )
    )

    assert isinstance(
        output,
        PredictionOutput,
    )
    assert (
        output.prediction_mean
        is prediction_mean
    )
    assert output.count_rate is None
    assert output.ranking_score is None
    assert (
        output.output_transformation
        == "identity"
    )
    assert output.higher_is_riskier is False
    assert output.metadata[
        "custom"
    ] == {
        "fold": 2
    }


@pytest.mark.parametrize(
    (
        "prediction_mean",
        "exception_type",
        "message",
    ),
    (
        (
            torch.zeros(
                NODE_COUNT,
            ),
            ValueError,
            "shape",
        ),
        (
            torch.zeros(
                NODE_COUNT + 1,
                TARGET_COUNT,
            ),
            ValueError,
            "rows",
        ),
        (
            torch.zeros(
                NODE_COUNT,
                TARGET_COUNT + 1,
            ),
            ValueError,
            "columns",
        ),
        (
            torch.zeros(
                NODE_COUNT,
                TARGET_COUNT,
                dtype=torch.long,
            ),
            ValueError,
            "floating-point",
        ),
        (
            torch.full(
                (
                    NODE_COUNT,
                    TARGET_COUNT,
                ),
                float("nan"),
            ),
            ValueError,
            "finite",
        ),
    ),
)
def test_prediction_output_assembly_rejects_invalid_predictions(
    prediction_mean: torch.Tensor,
    exception_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(
        exception_type,
        match=message,
    ):
        assemble_regression_prediction_output(
            source_message_passing_run=(
                _message_run()
            ),
            prediction_mean=(
                prediction_mean
            ),
            config=_config(),
            run_metadata=(
                _run_metadata()
            ),
        )


def test_forward_with_run_preserves_complete_identity_chain() -> None:
    message_run = _message_run()
    metadata = _run_metadata()
    readout = _readout()
    readout.eval()

    result = readout.forward_with_run(
        message_run,
        run_metadata=metadata,
        run_name="custom-readout-run",
    )

    assert isinstance(
        result,
        ReadoutRun,
    )
    assert (
        result
        .source_message_passing_run
        is message_run
    )
    assert (
        result.source_node_state
        is message_run.final_node_state
    )
    assert (
        result.public_output
        is not None
    )
    assert (
        result.prediction_mean
        is result
        .public_output
        .prediction_mean
    )
    assert result.run_name == (
        "custom-readout-run"
    )
    assert (
        result
        .readout_architecture_fingerprint
        == readout
        .architecture_fingerprint()
    )
    assert (
        result
        .readout_parameter_fingerprint
        == readout
        .parameter_fingerprint()
    )
    assert (
        result
        .readout_lineage_fingerprint
        == readout
        .lineage_fingerprint(
            message_run,
            run_metadata=metadata,
        )
    )


def test_forward_returns_existing_prediction_output() -> None:
    readout = _readout()
    output = readout(
        _message_run(),
        run_metadata=(
            _run_metadata()
        ),
    )

    assert isinstance(
        output,
        PredictionOutput,
    )


def test_read_aliases_match_primary_execution_paths() -> None:
    readout = _readout()
    readout.eval()
    run = _message_run()
    metadata = _run_metadata()

    rich = readout.read_with_run(
        run,
        run_metadata=metadata,
    )
    public = readout.read(
        run,
        run_metadata=metadata,
    )

    assert isinstance(
        rich,
        ReadoutRun,
    )
    assert isinstance(
        public,
        PredictionOutput,
    )
    assert torch.equal(
        rich.prediction_mean,
        public.prediction_mean,
    )


def test_output_metadata_contains_frozen_readout_identity() -> None:
    readout = _readout()
    readout.eval()
    message_run = _message_run()

    result = readout.forward_with_run(
        message_run,
        run_metadata=(
            _run_metadata()
        ),
        extra_output_metadata={
            "fold": 3,
            "labels": [
                "a",
                "b",
            ],
        },
    )
    metadata = (
        result
        .public_output
        .metadata
    )

    assert metadata[
        "readout_component_name"
    ] == READOUT_COMPONENT_NAME
    assert metadata[
        "readout_implementation_version"
    ] == READOUT_IMPLEMENTATION_VERSION
    assert metadata[
        "head_type"
    ] == PREDICTION_HEAD_REGRESSION
    assert metadata[
        "input_dim"
    ] == INPUT_DIM
    assert metadata[
        "num_targets"
    ] == TARGET_COUNT
    assert metadata[
        "target_names"
    ] == list(
        TARGET_NAMES
    )
    assert metadata[
        "target_horizons"
    ] == list(
        TARGET_HORIZONS
    )
    assert metadata[
        "fold"
    ] == 3
    assert metadata[
        "labels"
    ] == [
        "a",
        "b",
    ]


def test_extra_output_metadata_is_copied_and_immutable() -> None:
    supplied = {
        "fold": 1
    }
    result = _readout().forward_with_run(
        _message_run(),
        run_metadata=(
            _run_metadata()
        ),
        extra_output_metadata=supplied,
    )

    supplied[
        "fold"
    ] = 9

    assert (
        result
        .public_output
        .metadata[
            "fold"
        ]
        == 1
    )

    with pytest.raises(
        TypeError
    ):
        result.public_output.metadata[
            "new_key"
        ] = 3  # type: ignore[index]


@pytest.mark.parametrize(
    "reserved_key",
    READOUT_RESERVED_OUTPUT_METADATA_KEYS,
)
def test_extra_output_metadata_cannot_replace_reserved_keys(
    reserved_key: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="reserved",
    ):
        _readout().forward_with_run(
            _message_run(),
            run_metadata=(
                _run_metadata()
            ),
            extra_output_metadata={
                reserved_key: "replacement"
            },
        )


@pytest.mark.parametrize(
    (
        "metadata",
        "exception_type",
        "message",
    ),
    (
        (
            {
                "": 1
            },
            ValueError,
            "non-empty string",
        ),
        (
            {
                "bad": float(
                    "nan"
                )
            },
            ValueError,
            "NaN or infinity",
        ),
        (
            {
                "bad": torch.tensor(
                    1.0
                )
            },
            TypeError,
            "unsupported value type",
        ),
    ),
)
def test_extra_output_metadata_rejects_invalid_values(
    metadata: dict[str, Any],
    exception_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(
        exception_type,
        match=message,
    ):
        _readout().forward_with_run(
            _message_run(),
            run_metadata=(
                _run_metadata()
            ),
            extra_output_metadata=(
                metadata
            ),
        )


# =============================================================================
# Strict runtime rejection
# =============================================================================


def test_readout_rejects_wrong_message_run_type() -> None:
    with pytest.raises(
        TypeError,
        match="MessagePassingPipelineRun",
    ):
        _readout().forward_with_run(
            object(),  # type: ignore[arg-type]
            run_metadata=(
                _run_metadata()
            ),
        )


def test_readout_rejects_source_width_mismatch() -> None:
    state = _state(
        width=INPUT_DIM + 1
    )
    run = _message_run(
        final_node_state=state
    )

    with pytest.raises(
        ValueError,
        match="columns",
    ):
        _readout().forward_with_run(
            run,
            run_metadata=(
                _run_metadata()
            ),
        )


def test_readout_rejects_source_dtype_mismatch() -> None:
    state = _state(
        dtype=torch.float64
    )
    run = _message_run(
        final_node_state=state
    )

    with pytest.raises(
        ValueError,
        match="one dtype",
    ):
        _readout(
            dtype=torch.float32
        ).forward_with_run(
            run,
            run_metadata=(
                _run_metadata()
            ),
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for a real device mismatch.",
)
def test_readout_rejects_source_device_mismatch() -> None:
    state = _state(
        device="cuda"
    )
    graph = _graph(
        device="cuda"
    )
    run = _message_run(
        final_node_state=state,
        graph=graph,
    )

    with pytest.raises(
        ValueError,
        match="one device",
    ):
        _readout(
            device="cpu"
        ).forward_with_run(
            run,
            run_metadata=(
                _run_metadata()
            ),
        )


@pytest.mark.parametrize(
    (
        "state",
        "message",
    ),
    (
        (
            torch.zeros(
                NODE_COUNT,
                dtype=torch.float32,
            ),
            "shape",
        ),
        (
            torch.zeros(
                NODE_COUNT,
                INPUT_DIM,
                dtype=torch.long,
            ),
            "floating-point",
        ),
        (
            torch.full(
                (
                    NODE_COUNT,
                    INPUT_DIM,
                ),
                float("inf"),
            ),
            "finite",
        ),
    ),
)
def test_readout_independently_rejects_invalid_source_state(
    state: torch.Tensor,
    message: str,
) -> None:
    run = _unchecked_message_run(
        final_node_state=state
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        _readout().forward_with_run(
            run,
            run_metadata=(
                _run_metadata()
            ),
        )


def test_readout_rejects_nonfinite_parameters() -> None:
    readout = _readout()

    with torch.no_grad():
        readout.output_layer.weight[
            0,
            0,
        ] = float(
            "nan"
        )

    with pytest.raises(
        FloatingPointError,
        match="non-finite",
    ):
        readout.forward_with_run(
            _message_run(),
            run_metadata=(
                _run_metadata()
            ),
        )


def test_predict_tensor_rejects_wrong_width() -> None:
    with pytest.raises(
        ValueError,
        match="columns",
    ):
        _readout().predict_tensor(
            _state(
                width=INPUT_DIM + 1
            )
        )


def test_forward_rejects_empty_run_name() -> None:
    with pytest.raises(
        ValueError,
        match="run_name",
    ):
        _readout().forward_with_run(
            _message_run(),
            run_metadata=(
                _run_metadata()
            ),
            run_name=" ",
        )


# =============================================================================
# Fingerprints, helpers, and serialization-facing identity
# =============================================================================


def test_architecture_fingerprint_is_deterministic_and_parameter_independent() -> None:
    config = _config(
        hidden_dims=(
            10,
            4,
        )
    )
    first = _readout(
        config=config
    )
    second = _readout(
        config=config
    )

    with torch.no_grad():
        second.output_layer.weight.add_(
            1.0
        )

    assert (
        first.architecture_fingerprint()
        == first.architecture_fingerprint()
    )
    assert (
        first.architecture_fingerprint()
        == second.architecture_fingerprint()
    )
    assert len(
        first.architecture_fingerprint()
    ) == 64


def test_architecture_fingerprint_changes_with_architecture() -> None:
    first = _readout(
        config=_config(
            hidden_dims=(
                8,
            )
        )
    )
    second = _readout(
        config=_config(
            hidden_dims=(
                9,
            )
        )
    )

    assert (
        first.architecture_fingerprint()
        != second.architecture_fingerprint()
    )


def test_parameter_fingerprint_is_deterministic_and_value_sensitive() -> None:
    readout = _readout()

    first = readout.parameter_fingerprint()
    second = readout.parameter_fingerprint()

    assert first == second
    assert len(first) == 64

    with torch.no_grad():
        readout.output_layer.weight.add_(
            0.5
        )

    assert (
        readout.parameter_fingerprint()
        != first
    )


def test_lineage_fingerprint_is_deterministic_and_run_sensitive() -> None:
    readout = _readout()
    run = _message_run()
    first_metadata = _run_metadata(
        run_id="run-a"
    )
    second_metadata = _run_metadata(
        run_id="run-b"
    )

    first = readout.lineage_fingerprint(
        run,
        run_metadata=(
            first_metadata
        ),
    )
    repeated = (
        readout.lineage_fingerprint(
            run,
            run_metadata=(
                first_metadata
            ),
        )
    )
    second = readout.lineage_fingerprint(
        run,
        run_metadata=(
            second_metadata
        ),
    )

    assert first == repeated
    assert first != second
    assert len(first) == 64


def test_architecture_dict_is_tensor_free() -> None:
    architecture = (
        _readout()
        .architecture_dict()
    )

    def contains_tensor(
        value: Any,
    ) -> bool:
        if isinstance(
            value,
            torch.Tensor,
        ):
            return True

        if isinstance(
            value,
            Mapping,
        ):
            return any(
                contains_tensor(
                    nested
                )
                for nested in (
                    value.values()
                )
            )

        if isinstance(
            value,
            (
                tuple,
                list,
            ),
        ):
            return any(
                contains_tensor(
                    nested
                )
                for nested in value
            )

        return False

    assert not contains_tensor(
        architecture
    )
    assert architecture[
        "component_name"
    ] == READOUT_COMPONENT_NAME
    assert architecture[
        "prediction_config"
    ][
        "target_names"
    ] == list(
        TARGET_NAMES
    )


def test_helpers_reject_wrong_readout_type() -> None:
    run = _message_run()
    metadata = _run_metadata()

    with pytest.raises(
        TypeError,
        match="NodeRegressionReadout",
    ):
        run_readout_with_run(
            object(),  # type: ignore[arg-type]
            run,
            run_metadata=metadata,
        )

    with pytest.raises(
        TypeError,
        match="NodeRegressionReadout",
    ):
        run_readout(
            object(),  # type: ignore[arg-type]
            run,
            run_metadata=metadata,
        )


def test_execution_helpers_return_expected_contracts() -> None:
    readout = _readout()
    readout.eval()
    run = _message_run()
    metadata = _run_metadata()

    rich = run_readout_with_run(
        readout,
        run,
        run_metadata=metadata,
    )
    public = run_readout(
        readout,
        run,
        run_metadata=metadata,
    )

    assert isinstance(
        rich,
        ReadoutRun,
    )
    assert isinstance(
        public,
        PredictionOutput,
    )
    assert torch.equal(
        rich.prediction_mean,
        public.prediction_mean,
    )


def test_extra_repr_contains_key_architecture_fields() -> None:
    text = repr(
        _readout(
            config=_config(
                hidden_dims=(
                    9,
                    4,
                ),
                dropout=0.2,
                output_bias=False,
            )
        )
    )

    assert "input_dim=7" in text
    assert "hidden_dims=(9, 4)" in text
    assert "num_targets=2" in text
    assert "dropout=0.2" in text
    assert "output_bias=False" in text
