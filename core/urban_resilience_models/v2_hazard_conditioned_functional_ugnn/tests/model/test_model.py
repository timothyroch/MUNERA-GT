"""
Focused tests for the complete Phase 12 model assembly.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                model/
                    test_model.py

Implementation under test:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                model.py

The suite freezes:

- exact top-level child ownership and execution order;
- disabled and enabled message-passing routes;
- one execution per configured numerical stage;
- exact completed-run identity continuity;
- public ``PredictionOutput`` compatibility;
- explicit run-metadata and target-axis validation;
- model-level output metadata and reserved-key protection;
- train/eval, dtype, device, and dimensional compatibility;
- gradient flow through the complete enabled route;
- state-dict round trips;
- architecture, parameter, and lineage fingerprints;
- post-run diagnostics attachment without numerical re-execution;
- builders, aliases, helpers, and exports.

The fixtures intentionally replace Phase 9, Phase 11, fusion, FMP, and readout
internals with small subclasses of the real Phase 12 child types. Their own
mathematical and schema behavior remains covered by focused upstream suites.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import (
    model as model_module,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.diagnostics import (
    ModelDiagnosticThresholds,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.message_passing_pipeline import (
    MessagePassingPipeline,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.model import (
    COMPLETE_MODEL_COMPONENT_KIND,
    COMPLETE_MODEL_COMPONENT_NAME,
    COMPLETE_MODEL_DIAGNOSTICS_POLICY,
    COMPLETE_MODEL_EXECUTION_COUNT_POLICY,
    COMPLETE_MODEL_IMPLEMENTATION_VERSION,
    COMPLETE_MODEL_PARAMETER_OWNERSHIP_POLICY,
    COMPLETE_MODEL_PROVENANCE_POLICY,
    COMPLETE_MODEL_PUBLIC_OUTPUT_POLICY,
    COMPLETE_MODEL_REGISTERED_CHILDREN,
    COMPLETE_MODEL_RESERVED_OUTPUT_METADATA_KEYS,
    COMPLETE_MODEL_SCIENTIFIC_INTERPRETATION,
    COMPLETE_MODEL_STAGE_ORDER,
    COMPLETE_MODEL_TRAINING_STATE_POLICY,
    CompleteModel,
    HazardConditionedFunctionalUGNN,
    Model,
    UrbanResilienceModel,
    build_complete_model,
    run_complete_model,
    run_complete_model_with_diagnostics,
    run_complete_model_with_run,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.node_state_pipeline import (
    NodeStatePipeline,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.readout import (
    NodeRegressionReadout,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.schemas import (
    CompleteModelInputs,
    CompleteModelRun,
    MessagePassingExecutionPath,
    MessagePassingPipelineRun,
    NodeStatePipelineRun,
    ReadoutRun,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.schemas import (
    ContractVersions,
    PredictionOutput,
    RunMetadata,
)


NODE_COUNT = 5
CURRENT_DIM = 4
HISTORY_DIM = 3
NODE_STATE_DIM = 6
TARGET_COUNT = 2

TARGET_NAMES = (
    "water_drainage_count",
    "road_disruption_count",
)
TARGET_HORIZONS = (
    "next_1_month",
    "next_3_months",
)

DATASET_VERSION = "dataset-v1"
GRAPH_VERSION = "graph-v1"
EXPERIMENT_NAME = "phase12-model-tests"


# =============================================================================
# Exact-type allocation and stable fingerprint fixtures
# =============================================================================


def _allocate(
    cls: type[Any],
    /,
    **attributes: Any,
) -> Any:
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
def _stable_run_fingerprints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        CompleteModelInputs,
        "fingerprint",
        lambda self: (
            "source-inputs:"
            f"{self.source_graph.metadata.dataset_version}:"
            f"{self.source_graph.metadata.graph_version}"
        ),
    )
    monkeypatch.setattr(
        NodeStatePipelineRun,
        "lineage_fingerprint",
        lambda self: "node-state-lineage",
    )
    monkeypatch.setattr(
        MessagePassingPipelineRun,
        "lineage_fingerprint",
        lambda self: (
            "message-lineage:"
            f"{self.execution_path.value}"
        ),
    )
    monkeypatch.setattr(
        ReadoutRun,
        "fingerprint",
        lambda self: "readout-run-fingerprint",
    )


# =============================================================================
# Source inputs and metadata
# =============================================================================


def _current_state(
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    requires_grad: bool = False,
) -> torch.Tensor:
    values = torch.linspace(
        -1.0,
        1.0,
        steps=NODE_COUNT * CURRENT_DIM,
        dtype=dtype,
        device=device,
    ).reshape(
        NODE_COUNT,
        CURRENT_DIM,
    )

    return (
        values
        .clone()
        .detach()
        .requires_grad_(
            requires_grad
        )
    )


def _source_inputs(
    *,
    node_state: torch.Tensor | None = None,
    dataset_version: str = DATASET_VERSION,
    graph_version: str = GRAPH_VERSION,
    experiment_name: str | None = EXPERIMENT_NAME,
    target_names: tuple[str, ...] = TARGET_NAMES,
    target_horizons: tuple[str, ...] = TARGET_HORIZONS,
    targets: torch.Tensor | None = None,
) -> CompleteModelInputs:
    current = (
        _current_state()
        if node_state is None
        else node_state
    )
    graph = SimpleNamespace(
        node_state=current,
        node_features=None,
        metadata=SimpleNamespace(
            dataset_version=dataset_version,
            graph_version=graph_version,
            experiment_name=experiment_name,
        ),
        contract_versions=(
            ContractVersions.current()
        ),
        target_names=target_names,
        target_horizons=target_horizons,
        targets=targets,
    )

    return _allocate(
        CompleteModelInputs,
        source_graph=graph,
    )


def _run_metadata(
    *,
    checkpoint_id: str = "checkpoint-001",
    run_id: str = "run-001",
    experiment_name: str = EXPERIMENT_NAME,
    random_seed: int = 42,
    dataset_version: str = DATASET_VERSION,
    graph_version: str = GRAPH_VERSION,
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


# =============================================================================
# Lightweight real-type child modules
# =============================================================================


class StubNodeStatePipeline(
    NodeStatePipeline
):
    def __init__(
        self,
        *,
        current_dim: int = CURRENT_DIM,
        history_input_dim: int = HISTORY_DIM,
        output_dim: int = NODE_STATE_DIM,
        events: list[str] | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        nn.Module.__init__(
            self
        )
        self.projection = nn.Linear(
            current_dim,
            output_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )

        with torch.no_grad():
            self.projection.weight.fill_(
                0.125
            )

        self._history_input_dim = (
            history_input_dim
        )
        self._output_dim = output_dim
        self.events = events
        self.call_count = 0
        self.last_kwargs: dict[
            str,
            Any,
        ] | None = None
        self.last_run: (
            NodeStatePipelineRun
            | None
        ) = None

    @property
    def input_dim(
        self,
    ) -> int:
        return self._history_input_dim

    @property
    def output_dim(
        self,
    ) -> int:
        return self._output_dim

    @property
    def device(
        self,
    ) -> torch.device:
        return self.projection.weight.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.projection.weight.dtype

    def validate_configuration(
        self,
    ) -> None:
        return None

    def architecture_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "component": "stub_node_state_pipeline",
            "history_input_dim": (
                self.input_dim
            ),
            "output_dim": self.output_dim,
        }

    def extra_repr(
        self,
    ) -> str:
        return (
            f"history_input_dim={self.input_dim}, "
            f"output_dim={self.output_dim}"
        )

    def forward_with_run(
        self,
        source_inputs: CompleteModelInputs,
        **kwargs: Any,
    ) -> NodeStatePipelineRun:
        self.call_count += 1
        self.last_kwargs = dict(
            kwargs
        )

        if self.events is not None:
            self.events.append(
                "node_state"
            )

        current = (
            source_inputs
            .source_graph
            .node_state
        )
        fused_state = self.projection(
            current
        )
        fusion_output = SimpleNamespace(
            fused_state=fused_state,
            item_count=int(
                fused_state.shape[0]
            ),
            output_dim=int(
                fused_state.shape[1]
            ),
        )

        run = _allocate(
            NodeStatePipelineRun,
            source_inputs=source_inputs,
            urban_memory_run=(
                SimpleNamespace()
            ),
            hazard_queried_memory_run=(
                SimpleNamespace()
            ),
            fusion_inputs=(
                SimpleNamespace()
            ),
            fusion_output=fusion_output,
            run_name=kwargs.get(
                "run_name",
                "node_state_pipeline_run",
            ),
            schema_version="0.1",
        )
        self.last_run = run
        return run


class StubMessagePassingPipeline(
    MessagePassingPipeline
):
    def __init__(
        self,
        *,
        enabled: bool,
        hidden_dim: int = NODE_STATE_DIM,
        events: list[str] | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        nn.Module.__init__(
            self
        )
        self._enabled = enabled
        self._hidden_dim = (
            hidden_dim
            if enabled
            else None
        )
        self.events = events
        self.call_count = 0
        self.last_kwargs: dict[
            str,
            Any,
        ] | None = None
        self.last_run: (
            MessagePassingPipelineRun
            | None
        ) = None

        self.register_parameter(
            "message_scale",
            (
                nn.Parameter(
                    torch.tensor(
                        [
                            1.25
                        ],
                        dtype=dtype,
                        device=device,
                    )
                )
                if enabled
                else None
            ),
        )

    @property
    def message_passing_enabled(
        self,
    ) -> bool:
        return self._enabled

    @property
    def execution_path(
        self,
    ) -> MessagePassingExecutionPath:
        if self._enabled:
            return (
                MessagePassingExecutionPath
                .FUNCTIONAL_STACK
            )

        return (
            MessagePassingExecutionPath
            .DISABLED_PASSTHROUGH
        )

    @property
    def hidden_dim(
        self,
    ) -> int | None:
        return self._hidden_dim

    @property
    def num_layers(
        self,
    ) -> int:
        return 2 if self._enabled else 0

    @property
    def device(
        self,
    ) -> torch.device | None:
        if self.message_scale is None:
            return None

        return self.message_scale.device

    @property
    def dtype(
        self,
    ) -> torch.dtype | None:
        if self.message_scale is None:
            return None

        return self.message_scale.dtype

    def validate_configuration(
        self,
    ) -> None:
        return None

    def architecture_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "component": (
                "stub_message_passing_pipeline"
            ),
            "enabled": self._enabled,
            "hidden_dim": self._hidden_dim,
            "num_layers": self.num_layers,
        }

    def extra_repr(
        self,
    ) -> str:
        return (
            f"enabled={self._enabled}, "
            f"hidden_dim={self._hidden_dim}"
        )

    def forward_with_run(
        self,
        source_node_state_run: NodeStatePipelineRun,
        **kwargs: Any,
    ) -> MessagePassingPipelineRun:
        self.call_count += 1
        self.last_kwargs = dict(
            kwargs
        )

        if self.events is not None:
            self.events.append(
                "message_passing"
            )

        source_state = (
            source_node_state_run
            .final_node_state
        )

        if not self._enabled:
            run = MessagePassingPipelineRun(
                source_node_state_run=(
                    source_node_state_run
                ),
                execution_path=(
                    MessagePassingExecutionPath
                    .DISABLED_PASSTHROUGH
                ),
                final_node_state=(
                    source_state
                ),
                run_name=kwargs.get(
                    "run_name",
                    "message_passing_pipeline_run",
                ),
            )
        else:
            assert (
                self.message_scale
                is not None
            )
            final_state = (
                source_state
                * self.message_scale
            )
            run = _allocate(
                MessagePassingPipelineRun,
                source_node_state_run=(
                    source_node_state_run
                ),
                execution_path=(
                    MessagePassingExecutionPath
                    .FUNCTIONAL_STACK
                ),
                final_node_state=(
                    final_state
                ),
                functional_inputs=(
                    SimpleNamespace()
                ),
                stack_run=(
                    SimpleNamespace()
                ),
                run_name=kwargs.get(
                    "run_name",
                    "message_passing_pipeline_run",
                ),
                schema_version="0.1",
            )

        self.last_run = run
        return run


class StubReadout(
    NodeRegressionReadout
):
    def __init__(
        self,
        *,
        input_dim: int = NODE_STATE_DIM,
        num_targets: int = TARGET_COUNT,
        target_names: tuple[str, ...] = TARGET_NAMES,
        target_horizons: tuple[str, ...] = TARGET_HORIZONS,
        events: list[str] | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        nn.Module.__init__(
            self
        )
        self.input_dim = input_dim
        self._num_targets = num_targets
        self._target_names = target_names
        self._target_horizons = (
            target_horizons
        )
        self.projection = nn.Linear(
            input_dim,
            num_targets,
            bias=True,
            device=device,
            dtype=dtype,
        )

        with torch.no_grad():
            self.projection.weight.fill_(
                0.2
            )
            self.projection.bias.fill_(
                0.05
            )

        self.events = events
        self.call_count = 0
        self.last_kwargs: dict[
            str,
            Any,
        ] | None = None
        self.last_output_metadata: (
            dict[str, Any]
            | None
        ) = None
        self.last_run: ReadoutRun | None = None
        self.last_output: (
            PredictionOutput
            | None
        ) = None

    @property
    def num_targets(
        self,
    ) -> int:
        return self._num_targets

    @property
    def target_names(
        self,
    ) -> tuple[str, ...]:
        return self._target_names

    @property
    def target_horizons(
        self,
    ) -> tuple[str, ...]:
        return self._target_horizons

    @property
    def device(
        self,
    ) -> torch.device:
        return self.projection.weight.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.projection.weight.dtype

    def validate_configuration(
        self,
    ) -> None:
        return None

    def architecture_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "component": "stub_readout",
            "input_dim": self.input_dim,
            "num_targets": (
                self.num_targets
            ),
            "target_names": list(
                self.target_names
            ),
            "target_horizons": list(
                self.target_horizons
            ),
        }

    def extra_repr(
        self,
    ) -> str:
        return (
            f"input_dim={self.input_dim}, "
            f"num_targets={self.num_targets}"
        )

    def forward_with_run(
        self,
        source_message_passing_run: MessagePassingPipelineRun,
        *,
        run_metadata: RunMetadata,
        extra_output_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        run_name: str = "readout_run",
    ) -> ReadoutRun:
        self.call_count += 1
        self.last_kwargs = {
            "run_metadata": run_metadata,
            "run_name": run_name,
        }

        if self.events is not None:
            self.events.append(
                "readout"
            )

        source_state = (
            source_message_passing_run
            .final_node_state
        )
        prediction_mean = self.projection(
            source_state
        )
        metadata = (
            {}
            if extra_output_metadata is None
            else dict(
                extra_output_metadata
            )
        )
        self.last_output_metadata = (
            metadata
        )

        alignment = SimpleNamespace(
            target_names=(
                self.target_names
            ),
            target_horizons=(
                self.target_horizons
            ),
            run_metadata=run_metadata,
        )
        output = _allocate(
            PredictionOutput,
            prediction_mean=(
                prediction_mean
            ),
            alignment=alignment,
            count_rate=None,
            ranking_score=None,
            output_transformation=(
                "identity"
            ),
            higher_is_riskier=True,
            metadata=metadata,
        )
        run = _allocate(
            ReadoutRun,
            source_message_passing_run=(
                source_message_passing_run
            ),
            source_node_state=(
                source_state
            ),
            public_output=output,
            readout_architecture_fingerprint=(
                "readout-architecture"
            ),
            readout_parameter_fingerprint=(
                "readout-parameters"
            ),
            readout_lineage_fingerprint=(
                "readout-lineage"
            ),
            run_name=run_name,
            schema_version="0.1",
        )

        self.last_output = output
        self.last_run = run
        return run


def _model(
    *,
    enabled: bool = False,
    events: list[str] | None = None,
    node_state_dim: int = NODE_STATE_DIM,
    message_hidden_dim: int | None = None,
    readout_input_dim: int | None = None,
    node_dtype: torch.dtype = torch.float32,
    message_dtype: torch.dtype = torch.float32,
    readout_dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> HazardConditionedFunctionalUGNN:
    node = StubNodeStatePipeline(
        output_dim=node_state_dim,
        events=events,
        dtype=node_dtype,
        device=device,
    )
    message = (
        StubMessagePassingPipeline(
            enabled=enabled,
            hidden_dim=(
                node_state_dim
                if message_hidden_dim is None
                else message_hidden_dim
            ),
            events=events,
            dtype=message_dtype,
            device=device,
        )
    )
    readout = StubReadout(
        input_dim=(
            node_state_dim
            if readout_input_dim is None
            else readout_input_dim
        ),
        events=events,
        dtype=readout_dtype,
        device=device,
    )

    return HazardConditionedFunctionalUGNN(
        node_state_pipeline=node,
        message_passing_pipeline=(
            message
        ),
        readout=readout,
    )


# =============================================================================
# Public identity, aliases, exports, and construction
# =============================================================================


def test_complete_model_public_identity_is_frozen() -> None:
    assert COMPLETE_MODEL_IMPLEMENTATION_VERSION == "0.1"
    assert COMPLETE_MODEL_COMPONENT_NAME == (
        "hazard_conditioned_functional_urban_gnn"
    )
    assert COMPLETE_MODEL_COMPONENT_KIND == (
        "complete_node_memory_graph_and_regression_model"
    )
    assert COMPLETE_MODEL_STAGE_ORDER == (
        "node_state_pipeline",
        "message_passing_pipeline",
        "readout",
        "complete_run_assembly",
    )
    assert COMPLETE_MODEL_REGISTERED_CHILDREN == (
        "node_state_pipeline",
        "message_passing_pipeline",
        "readout",
    )


def test_complete_model_policy_strings_remain_bounded() -> None:
    assert "exactly_once" in (
        COMPLETE_MODEL_EXECUTION_COUNT_POLICY
    )
    assert "existing_prediction_output" in (
        COMPLETE_MODEL_PUBLIC_OUTPUT_POLICY
    )
    assert "completed_model_run" in (
        COMPLETE_MODEL_DIAGNOSTICS_POLICY
    )
    assert "owns_no_direct_parameters" in (
        COMPLETE_MODEL_PARAMETER_OWNERSHIP_POLICY
    )
    assert "share_one_train_eval_state" in (
        COMPLETE_MODEL_TRAINING_STATE_POLICY
    )
    assert "explicit_run_metadata" in (
        COMPLETE_MODEL_PROVENANCE_POLICY
    )
    assert "not_causal" in (
        COMPLETE_MODEL_SCIENTIFIC_INTERPRETATION
    )


def test_complete_model_aliases_preserve_exact_class_identity() -> None:
    assert CompleteModel is (
        HazardConditionedFunctionalUGNN
    )
    assert UrbanResilienceModel is (
        HazardConditionedFunctionalUGNN
    )
    assert Model is (
        HazardConditionedFunctionalUGNN
    )


def test_complete_model_exports_are_unique_and_resolved() -> None:
    assert len(
        model_module.__all__
    ) == len(
        set(
            model_module.__all__
        )
    )

    for name in model_module.__all__:
        assert isinstance(
            name,
            str,
        )
        assert name
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            model_module,
            name,
        )


def test_builder_returns_complete_model() -> None:
    node = StubNodeStatePipeline()
    message = StubMessagePassingPipeline(
        enabled=False
    )
    readout = StubReadout()

    model = build_complete_model(
        node_state_pipeline=node,
        message_passing_pipeline=(
            message
        ),
        readout=readout,
    )

    assert isinstance(
        model,
        HazardConditionedFunctionalUGNN,
    )
    assert model.node_state_pipeline is node
    assert (
        model.message_passing_pipeline
        is message
    )
    assert model.readout is readout


@pytest.mark.parametrize(
    (
        "field_name",
        "replacement",
        "message",
    ),
    (
        (
            "node_state_pipeline",
            object(),
            "NodeStatePipeline",
        ),
        (
            "message_passing_pipeline",
            object(),
            "MessagePassingPipeline",
        ),
        (
            "readout",
            object(),
            "NodeRegressionReadout",
        ),
    ),
)
def test_constructor_rejects_wrong_child_types(
    field_name: str,
    replacement: object,
    message: str,
) -> None:
    values: dict[str, object] = {
        "node_state_pipeline": (
            StubNodeStatePipeline()
        ),
        "message_passing_pipeline": (
            StubMessagePassingPipeline(
                enabled=False
            )
        ),
        "readout": StubReadout(),
    }
    values[
        field_name
    ] = replacement

    with pytest.raises(
        TypeError,
        match=message,
    ):
        HazardConditionedFunctionalUGNN(
            node_state_pipeline=values[
                "node_state_pipeline"
            ],  # type: ignore[arg-type]
            message_passing_pipeline=values[
                "message_passing_pipeline"
            ],  # type: ignore[arg-type]
            readout=values[
                "readout"
            ],  # type: ignore[arg-type]
        )


def test_constructor_rejects_mixed_training_states() -> None:
    node = StubNodeStatePipeline()
    message = StubMessagePassingPipeline(
        enabled=False
    )
    readout = StubReadout()
    readout.eval()

    with pytest.raises(
        ValueError,
        match="train/eval",
    ):
        HazardConditionedFunctionalUGNN(
            node_state_pipeline=node,
            message_passing_pipeline=(
                message
            ),
            readout=readout,
        )


# =============================================================================
# Configuration ownership and compatibility
# =============================================================================


@pytest.mark.parametrize(
    "enabled",
    (
        False,
        True,
    ),
)
def test_registered_children_and_parameter_ownership(
    enabled: bool,
) -> None:
    model = _model(
        enabled=enabled
    )

    assert tuple(
        model._modules
    ) == COMPLETE_MODEL_REGISTERED_CHILDREN
    assert tuple(
        model._parameters
    ) == ()
    assert (
        model.parameter_count
        == model.expected_parameter_count
    )
    assert (
        model.trainable_parameter_count
        == model.parameter_count
    )


def test_disabled_architecture_properties() -> None:
    model = _model(
        enabled=False
    )

    assert model.message_passing_enabled is False
    assert model.execution_path == (
        MessagePassingExecutionPath
        .DISABLED_PASSTHROUGH
    )
    assert model.history_input_dim == HISTORY_DIM
    assert model.node_state_dim == NODE_STATE_DIM
    assert model.final_state_dim == NODE_STATE_DIM
    assert model.num_message_passing_layers == 0
    assert model.num_targets == TARGET_COUNT
    assert model.target_names == TARGET_NAMES
    assert (
        model.target_horizons
        == TARGET_HORIZONS
    )


def test_enabled_architecture_properties() -> None:
    model = _model(
        enabled=True
    )

    assert model.message_passing_enabled is True
    assert model.execution_path == (
        MessagePassingExecutionPath
        .FUNCTIONAL_STACK
    )
    assert model.final_state_dim == NODE_STATE_DIM
    assert model.num_message_passing_layers == 2


def test_model_train_and_eval_propagate_to_children() -> None:
    model = _model(
        enabled=True
    )

    model.eval()

    assert model.training is False
    assert (
        model.node_state_pipeline.training
        is False
    )
    assert (
        model
        .message_passing_pipeline
        .training
        is False
    )
    assert model.readout.training is False

    model.train()

    assert model.training is True
    assert (
        model.node_state_pipeline.training
        is True
    )
    assert (
        model
        .message_passing_pipeline
        .training
        is True
    )
    assert model.readout.training is True


def test_validate_configuration_rejects_training_drift() -> None:
    model = _model(
        enabled=False
    )
    model.readout.eval()

    with pytest.raises(
        ValueError,
        match="train/eval",
    ):
        model.validate_configuration()


def test_validate_configuration_rejects_enabled_hidden_width_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="hidden width",
    ):
        _model(
            enabled=True,
            message_hidden_dim=(
                NODE_STATE_DIM + 1
            ),
        )


def test_validate_configuration_rejects_readout_width_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="Readout input_dim",
    ):
        _model(
            enabled=False,
            readout_input_dim=(
                NODE_STATE_DIM + 1
            ),
        )


def test_validate_configuration_rejects_dtype_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="dtype",
    ):
        _model(
            enabled=False,
            node_dtype=torch.float32,
            readout_dtype=torch.float64,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for a real device mismatch.",
)
def test_validate_configuration_rejects_device_mismatch() -> None:
    node = StubNodeStatePipeline(
        device="cuda"
    )
    message = StubMessagePassingPipeline(
        enabled=False
    )
    readout = StubReadout(
        device="cpu"
    )

    with pytest.raises(
        ValueError,
        match="device",
    ):
        HazardConditionedFunctionalUGNN(
            node_state_pipeline=node,
            message_passing_pipeline=(
                message
            ),
            readout=readout,
        )


def test_validate_configuration_rejects_direct_parameter() -> None:
    model = _model(
        enabled=False
    )
    model.register_parameter(
        "rogue_parameter",
        nn.Parameter(
            torch.tensor(
                1.0
            )
        ),
    )

    with pytest.raises(
        ValueError,
        match="direct parameters",
    ):
        model.validate_configuration()


# =============================================================================
# Execution metadata validation
# =============================================================================


def test_validate_execution_metadata_accepts_matching_contract() -> None:
    model = _model()
    model.validate_execution_metadata(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    )


def test_validate_execution_metadata_rejects_wrong_types() -> None:
    model = _model()

    with pytest.raises(
        TypeError,
        match="CompleteModelInputs",
    ):
        model.validate_execution_metadata(
            object(),  # type: ignore[arg-type]
            run_metadata=(
                _run_metadata()
            ),
        )

    with pytest.raises(
        TypeError,
        match="RunMetadata",
    ):
        model.validate_execution_metadata(
            _source_inputs(),
            run_metadata=object(),  # type: ignore[arg-type]
        )

    with pytest.raises(
        TypeError,
        match="Boolean",
    ):
        model.validate_execution_metadata(
            _source_inputs(),
            run_metadata=(
                _run_metadata()
            ),
            require_current_contract_versions=1,  # type: ignore[arg-type]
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
def test_validate_execution_metadata_rejects_run_batch_mismatch(
    metadata: RunMetadata,
    message: str,
) -> None:
    with pytest.raises(
        ValueError,
        match=message,
    ):
        _model().validate_execution_metadata(
            _source_inputs(),
            run_metadata=metadata,
        )


def test_missing_batch_experiment_name_accepts_run_experiment() -> None:
    _model().validate_execution_metadata(
        _source_inputs(
            experiment_name=None
        ),
        run_metadata=(
            _run_metadata()
        ),
    )


@pytest.mark.parametrize(
    (
        "source_inputs",
        "message",
    ),
    (
        (
            _source_inputs(
                target_names=(
                    "wrong-a",
                    "wrong-b",
                )
            ),
            "target_names",
        ),
        (
            _source_inputs(
                target_horizons=(
                    "wrong-a",
                    "wrong-b",
                )
            ),
            "target_horizons",
        ),
        (
            _source_inputs(
                targets=torch.zeros(
                    NODE_COUNT,
                    TARGET_COUNT + 1,
                )
            ),
            "targets width",
        ),
    ),
)
def test_validate_execution_metadata_rejects_target_mismatch(
    source_inputs: CompleteModelInputs,
    message: str,
) -> None:
    with pytest.raises(
        ValueError,
        match=message,
    ):
        _model().validate_execution_metadata(
            source_inputs,
            run_metadata=(
                _run_metadata()
            ),
        )


def test_empty_graph_target_declarations_are_allowed() -> None:
    _model().validate_execution_metadata(
        _source_inputs(
            target_names=(),
            target_horizons=(),
        ),
        run_metadata=(
            _run_metadata()
        ),
    )


def test_contract_version_policy_is_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[bool] = []

    def validate(
        self: ContractVersions,
        *,
        require_current: bool = False,
    ) -> None:
        observed.append(
            require_current
        )

    monkeypatch.setattr(
        ContractVersions,
        "validate",
        validate,
    )

    _model().validate_execution_metadata(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
        require_current_contract_versions=True,
    )

    assert observed == [
        True
    ]


def test_invalid_metadata_prevents_numerical_execution() -> None:
    events: list[str] = []
    model = _model(
        events=events
    )

    with pytest.raises(
        ValueError,
        match="dataset_version",
    ):
        model.forward_with_run(
            _source_inputs(),
            run_metadata=(
                _run_metadata(
                    dataset_version=(
                        "wrong"
                    )
                )
            ),
        )

    assert events == []


# =============================================================================
# Complete disabled and enabled execution
# =============================================================================


@pytest.mark.parametrize(
    "enabled",
    (
        False,
        True,
    ),
)
def test_forward_with_run_executes_each_stage_once_in_order(
    enabled: bool,
) -> None:
    events: list[str] = []
    model = _model(
        enabled=enabled,
        events=events,
    )

    run = model.forward_with_run(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    )

    assert events == [
        "node_state",
        "message_passing",
        "readout",
    ]
    assert (
        model
        .node_state_pipeline
        .call_count
        == 1
    )
    assert (
        model
        .message_passing_pipeline
        .call_count
        == 1
    )
    assert model.readout.call_count == 1
    assert isinstance(
        run,
        CompleteModelRun,
    )


@pytest.mark.parametrize(
    "enabled",
    (
        False,
        True,
    ),
)
def test_complete_run_preserves_exact_stage_identity(
    enabled: bool,
) -> None:
    model = _model(
        enabled=enabled
    )
    source_inputs = _source_inputs()

    run = model.forward_with_run(
        source_inputs,
        run_metadata=(
            _run_metadata()
        ),
    )

    assert run.source_inputs is source_inputs
    assert (
        run.node_state_run
        is model
        .node_state_pipeline
        .last_run
    )
    assert (
        run.message_passing_run
        is model
        .message_passing_pipeline
        .last_run
    )
    assert (
        run.readout_run
        is model.readout.last_run
    )
    assert (
        run.public_output
        is model.readout.last_output
    )
    assert (
        run.readout_run.public_output
        is run.public_output
    )
    assert (
        run
        .message_passing_run
        .source_node_state_run
        is run.node_state_run
    )
    assert (
        run
        .readout_run
        .source_message_passing_run
        is run.message_passing_run
    )


def test_disabled_message_passing_preserves_exact_tensor_identity() -> None:
    run = _model(
        enabled=False
    ).forward_with_run(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    )

    assert (
        run.message_passing_enabled
        is False
    )
    assert (
        run
        .message_passing_run
        .final_node_state
        is run
        .node_state_run
        .final_node_state
    )


def test_enabled_message_passing_produces_functional_path() -> None:
    run = _model(
        enabled=True
    ).forward_with_run(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    )

    assert (
        run.message_passing_enabled
        is True
    )
    assert (
        run
        .message_passing_run
        .execution_path
        == MessagePassingExecutionPath
        .FUNCTIONAL_STACK
    )
    assert (
        run
        .message_passing_run
        .final_node_state
        is not run
        .node_state_run
        .final_node_state
    )


def test_forward_returns_existing_prediction_output() -> None:
    output = _model()(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    )

    assert isinstance(
        output,
        PredictionOutput,
    )


def test_predict_aliases_match_primary_contracts() -> None:
    model = _model()
    source_inputs = _source_inputs()
    metadata = _run_metadata()

    rich = model.predict_with_run(
        source_inputs,
        run_metadata=metadata,
    )
    public = model.predict(
        source_inputs,
        run_metadata=metadata,
    )

    assert isinstance(
        rich,
        CompleteModelRun,
    )
    assert isinstance(
        public,
        PredictionOutput,
    )


def test_custom_run_names_are_forwarded() -> None:
    model = _model()

    run = model.forward_with_run(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
        node_state_run_name="node-custom",
        message_passing_run_name=(
            "message-custom"
        ),
        readout_run_name="readout-custom",
        run_name="model-custom",
    )

    assert run.run_name == "model-custom"
    assert (
        run.node_state_run.run_name
        == "node-custom"
    )
    assert (
        run.message_passing_run.run_name
        == "message-custom"
    )
    assert (
        run.readout_run.run_name
        == "readout-custom"
    )


def test_stack_receives_model_lineage_fingerprint() -> None:
    model = _model(
        enabled=True
    )

    run = model.forward_with_run(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    )

    kwargs = (
        model
        .message_passing_pipeline
        .last_kwargs
    )
    assert kwargs is not None
    assert kwargs[
        "source_model_fingerprint"
    ] == run.model_lineage_fingerprint


def test_functional_input_fingerprint_is_forwarded() -> None:
    model = _model(
        enabled=True
    )

    model.forward_with_run(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
        functional_input_source_fingerprint=(
            "functional-source"
        ),
    )

    kwargs = (
        model
        .message_passing_pipeline
        .last_kwargs
    )
    assert kwargs is not None
    assert kwargs[
        "functional_input_source_fingerprint"
    ] == "functional-source"


# =============================================================================
# Model output metadata and invalid execution options
# =============================================================================


def test_output_metadata_contains_model_identity_and_user_metadata() -> None:
    model = _model(
        enabled=True
    )
    source_inputs = _source_inputs()

    run = model.forward_with_run(
        source_inputs,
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
    metadata = run.public_output.metadata

    assert metadata[
        "model_component_name"
    ] == COMPLETE_MODEL_COMPONENT_NAME
    assert metadata[
        "model_implementation_version"
    ] == COMPLETE_MODEL_IMPLEMENTATION_VERSION
    assert metadata[
        "model_architecture_fingerprint"
    ] == run.model_architecture_fingerprint
    assert metadata[
        "model_parameter_fingerprint"
    ] == run.model_parameter_fingerprint
    assert metadata[
        "model_lineage_fingerprint"
    ] == run.model_lineage_fingerprint
    assert metadata[
        "source_inputs_fingerprint"
    ] == source_inputs.fingerprint()
    assert metadata[
        "message_passing_enabled"
    ] is True
    assert metadata[
        "message_passing_execution_path"
    ] == "functional_stack"
    assert metadata[
        "fold"
    ] == 3
    assert metadata[
        "labels"
    ] == [
        "a",
        "b",
    ]


@pytest.mark.parametrize(
    "reserved_key",
    COMPLETE_MODEL_RESERVED_OUTPUT_METADATA_KEYS,
)
def test_extra_output_metadata_cannot_replace_model_keys(
    reserved_key: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="reserved model keys",
    ):
        _model().forward_with_run(
            _source_inputs(),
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
        _model().forward_with_run(
            _source_inputs(),
            run_metadata=(
                _run_metadata()
            ),
            extra_output_metadata=metadata,
        )


@pytest.mark.parametrize(
    (
        "kwargs",
        "exception_type",
        "message",
    ),
    (
        (
            {
                "functional_input_source_fingerprint": " "
            },
            ValueError,
            "functional_input_source_fingerprint",
        ),
        (
            {
                "message_passing_audit_mode": 1
            },
            TypeError,
            "Boolean",
        ),
        (
            {
                "urban_memory_name": ""
            },
            ValueError,
            "urban_memory_name",
        ),
        (
            {
                "run_name": " "
            },
            ValueError,
            "run_name",
        ),
    ),
)
def test_forward_with_run_rejects_invalid_execution_options(
    kwargs: dict[str, Any],
    exception_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(
        exception_type,
        match=message,
    ):
        _model().forward_with_run(
            _source_inputs(),
            run_metadata=(
                _run_metadata()
            ),
            **kwargs,
        )


# =============================================================================
# Gradients, dtype, device, and serialization
# =============================================================================


def test_enabled_complete_route_propagates_gradients_everywhere() -> None:
    source_state = _current_state(
        requires_grad=True
    )
    source_inputs = _source_inputs(
        node_state=source_state
    )
    model = _model(
        enabled=True
    )
    model.train()

    run = model.forward_with_run(
        source_inputs,
        run_metadata=(
            _run_metadata()
        ),
    )
    loss = run.prediction_mean.square().sum()
    loss.backward()

    assert source_state.grad is not None
    assert bool(
        torch.isfinite(
            source_state.grad
        ).all().item()
    )
    assert bool(
        (
            source_state.grad.abs() > 0
        ).any().item()
    )

    for name, parameter in (
        model.named_parameters()
    ):
        assert parameter.grad is not None, name
        assert bool(
            torch.isfinite(
                parameter.grad
            ).all().item()
        ), name


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float32,
        torch.float64,
    ),
)
@pytest.mark.parametrize(
    "enabled",
    (
        False,
        True,
    ),
)
def test_complete_model_supports_float_runtime(
    dtype: torch.dtype,
    enabled: bool,
) -> None:
    model = _model(
        enabled=enabled,
        node_dtype=dtype,
        message_dtype=dtype,
        readout_dtype=dtype,
    )
    source_inputs = _source_inputs(
        node_state=_current_state(
            dtype=dtype
        )
    )

    run = model.forward_with_run(
        source_inputs,
        run_metadata=(
            _run_metadata()
        ),
    )

    assert run.dtype == dtype
    assert model.dtype == dtype


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for this runtime contract test.",
)
@pytest.mark.parametrize(
    "enabled",
    (
        False,
        True,
    ),
)
def test_complete_model_supports_cuda(
    enabled: bool,
) -> None:
    device = torch.device(
        "cuda",
        torch.cuda.current_device(),
    )
    model = _model(
        enabled=enabled,
        device=device,
    )
    source_inputs = _source_inputs(
        node_state=_current_state(
            device=device
        )
    )

    run = model.forward_with_run(
        source_inputs,
        run_metadata=(
            _run_metadata()
        ),
    )

    assert run.device == device
    assert model.device == device


@pytest.mark.parametrize(
    "enabled",
    (
        False,
        True,
    ),
)
def test_state_dict_round_trip_preserves_eval_prediction(
    enabled: bool,
) -> None:
    first = _model(
        enabled=enabled
    )
    second = _model(
        enabled=enabled
    )
    first.eval()
    second.eval()

    with torch.no_grad():
        for parameter in second.parameters():
            parameter.add_(
                0.75
            )

    second.load_state_dict(
        first.state_dict()
    )

    first_output = first(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    ).prediction_mean
    second_output = second(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    ).prediction_mean

    assert torch.equal(
        first_output,
        second_output,
    )
    assert (
        first.parameter_fingerprint()
        == second.parameter_fingerprint()
    )


# =============================================================================
# Fingerprints and architecture inventory
# =============================================================================


def test_architecture_fingerprint_is_deterministic_and_parameter_independent() -> None:
    first = _model(
        enabled=True
    )
    second = _model(
        enabled=True
    )

    with torch.no_grad():
        for parameter in second.parameters():
            parameter.add_(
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


def test_architecture_fingerprint_changes_with_execution_path() -> None:
    disabled = _model(
        enabled=False
    )
    enabled = _model(
        enabled=True
    )

    assert (
        disabled.architecture_fingerprint()
        != enabled.architecture_fingerprint()
    )


def test_parameter_fingerprint_is_deterministic_and_value_sensitive() -> None:
    model = _model(
        enabled=True
    )

    first = model.parameter_fingerprint()
    repeated = model.parameter_fingerprint()

    assert first == repeated
    assert len(first) == 64

    with torch.no_grad():
        next(
            model.parameters()
        ).add_(
            0.5
        )

    assert (
        model.parameter_fingerprint()
        != first
    )


def test_lineage_fingerprint_is_deterministic_and_run_sensitive() -> None:
    model = _model(
        enabled=True
    )
    source_inputs = _source_inputs()
    first_metadata = _run_metadata(
        run_id="run-a"
    )
    second_metadata = _run_metadata(
        run_id="run-b"
    )

    first = model.lineage_fingerprint(
        source_inputs,
        run_metadata=(
            first_metadata
        ),
    )
    repeated = model.lineage_fingerprint(
        source_inputs,
        run_metadata=(
            first_metadata
        ),
    )
    second = model.lineage_fingerprint(
        source_inputs,
        run_metadata=(
            second_metadata
        ),
    )

    assert first == repeated
    assert first != second
    assert len(first) == 64


def test_lineage_fingerprint_changes_with_source_identity() -> None:
    model = _model()

    first = model.lineage_fingerprint(
        _source_inputs(
            dataset_version="dataset-a"
        ),
        run_metadata=(
            _run_metadata(
                dataset_version="dataset-a"
            )
        ),
    )
    second = model.lineage_fingerprint(
        _source_inputs(
            dataset_version="dataset-b"
        ),
        run_metadata=(
            _run_metadata(
                dataset_version="dataset-b"
            )
        ),
    )

    assert first != second


def test_architecture_dict_is_tensor_free() -> None:
    architecture = (
        _model(
            enabled=True
        )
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
                    child
                )
                for child in (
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
                    child
                )
                for child in value
            )

        return False

    assert not contains_tensor(
        architecture
    )
    assert architecture[
        "component_name"
    ] == COMPLETE_MODEL_COMPONENT_NAME
    assert architecture[
        "stage_order"
    ] == list(
        COMPLETE_MODEL_STAGE_ORDER
    )


def test_extra_repr_contains_key_architecture_fields() -> None:
    text = repr(
        _model(
            enabled=True
        )
    )

    assert "history_input_dim=3" in text
    assert "node_state_dim=6" in text
    assert (
        "message_passing_enabled=True"
        in text
    )
    assert (
        "num_message_passing_layers=2"
        in text
    )
    assert "final_state_dim=6" in text
    assert "num_targets=2" in text


# =============================================================================
# Diagnostics attachment
# =============================================================================


def test_forward_with_diagnostics_executes_model_once_then_attaches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    model = _model(
        enabled=True,
        events=events,
    )
    observed: dict[str, Any] = {}

    def attach(
        run: CompleteModelRun,
        *,
        thresholds: (
            ModelDiagnosticThresholds
            | None
        ) = None,
        report_name: str,
    ) -> SimpleNamespace:
        events.append(
            "diagnostics"
        )
        observed[
            "run"
        ] = run
        observed[
            "thresholds"
        ] = thresholds
        observed[
            "report_name"
        ] = report_name
        return SimpleNamespace(
            run=run,
            diagnostic_report=(
                "diagnostic-report"
            ),
        )

    monkeypatch.setattr(
        model_module,
        "attach_complete_model_diagnostics",
        attach,
    )

    thresholds = (
        ModelDiagnosticThresholds()
    )
    result = model.forward_with_diagnostics(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
        diagnostic_thresholds=(
            thresholds
        ),
        diagnostic_report_name=(
            "custom-diagnostics"
        ),
    )

    assert events == [
        "node_state",
        "message_passing",
        "readout",
        "diagnostics",
    ]
    assert (
        model
        .node_state_pipeline
        .call_count
        == 1
    )
    assert (
        model
        .message_passing_pipeline
        .call_count
        == 1
    )
    assert model.readout.call_count == 1
    assert result.run is observed[
        "run"
    ]
    assert observed[
        "thresholds"
    ] is thresholds
    assert observed[
        "report_name"
    ] == "custom-diagnostics"


def test_attach_diagnostics_does_not_execute_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model()
    run = model.forward_with_run(
        _source_inputs(),
        run_metadata=(
            _run_metadata()
        ),
    )
    counts_before = (
        model
        .node_state_pipeline
        .call_count,
        model
        .message_passing_pipeline
        .call_count,
        model.readout.call_count,
    )
    sentinel = object()

    monkeypatch.setattr(
        model_module,
        "attach_complete_model_diagnostics",
        lambda run, thresholds, report_name: (
            sentinel
        ),
    )

    observed = model.attach_diagnostics(
        run,
        report_name="diagnostics",
    )

    assert observed is sentinel
    assert counts_before == (
        model
        .node_state_pipeline
        .call_count,
        model
        .message_passing_pipeline
        .call_count,
        model.readout.call_count,
    )


def test_forward_with_diagnostics_rejects_invalid_options_before_execution() -> None:
    events: list[str] = []
    model = _model(
        events=events
    )

    with pytest.raises(
        TypeError,
        match="ModelDiagnosticThresholds",
    ):
        model.forward_with_diagnostics(
            _source_inputs(),
            run_metadata=(
                _run_metadata()
            ),
            diagnostic_thresholds=object(),  # type: ignore[arg-type]
        )

    with pytest.raises(
        ValueError,
        match="diagnostic_report_name",
    ):
        model.forward_with_diagnostics(
            _source_inputs(),
            run_metadata=(
                _run_metadata()
            ),
            diagnostic_report_name=" ",
        )

    assert events == []


def test_attach_diagnostics_rejects_wrong_run_type() -> None:
    with pytest.raises(
        TypeError,
        match="CompleteModelRun",
    ):
        _model().attach_diagnostics(
            object(),  # type: ignore[arg-type]
        )


# =============================================================================
# Public helper functions
# =============================================================================


@pytest.mark.parametrize(
    "helper_name",
    (
        "run_complete_model_with_run",
        "run_complete_model",
        "run_complete_model_with_diagnostics",
    ),
)
def test_execution_helpers_reject_wrong_model_type(
    helper_name: str,
) -> None:
    helper = getattr(
        model_module,
        helper_name,
    )

    with pytest.raises(
        TypeError,
        match="HazardConditionedFunctionalUGNN",
    ):
        helper(
            object(),
            _source_inputs(),
            run_metadata=(
                _run_metadata()
            ),
        )


def test_execution_helpers_return_expected_contracts() -> None:
    model = _model()
    source_inputs = _source_inputs()
    metadata = _run_metadata()

    rich = run_complete_model_with_run(
        model,
        source_inputs,
        run_metadata=metadata,
    )
    public = run_complete_model(
        model,
        source_inputs,
        run_metadata=metadata,
    )

    assert isinstance(
        rich,
        CompleteModelRun,
    )
    assert isinstance(
        public,
        PredictionOutput,
    )


def test_diagnostics_helper_delegates_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model()
    sentinel = object()
    calls = 0

    def forward_with_diagnostics(
        source_inputs: CompleteModelInputs,
        *,
        run_metadata: RunMetadata,
        **kwargs: Any,
    ) -> object:
        nonlocal calls
        calls += 1
        assert isinstance(
            source_inputs,
            CompleteModelInputs,
        )
        assert isinstance(
            run_metadata,
            RunMetadata,
        )
        assert kwargs[
            "diagnostic_report_name"
        ] == "helper-diagnostics"
        return sentinel

    monkeypatch.setattr(
        model,
        "forward_with_diagnostics",
        forward_with_diagnostics,
    )

    observed = (
        run_complete_model_with_diagnostics(
            model,
            _source_inputs(),
            run_metadata=(
                _run_metadata()
            ),
            diagnostic_report_name=(
                "helper-diagnostics"
            ),
        )
    )

    assert observed is sentinel
    assert calls == 1
