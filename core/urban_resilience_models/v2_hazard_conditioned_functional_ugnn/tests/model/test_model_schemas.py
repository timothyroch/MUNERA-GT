"""
Contract tests for Phase 12 complete-model orchestration schemas.

Target repository path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            tests/
                model/
                    test_model_schemas.py

Implementation under test:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                schemas.py

This suite freezes only the schema and completed-run assembly layer. It does
not execute temporal encoders, hazard retrieval, node-state fusion, functional
message passing, or readout mathematics.

The fixtures deliberately allocate already validated upstream schema classes
without rerunning their constructors. Upstream packages own their own extensive
contract suites. These tests isolate Phase 12 and verify:

- exact upstream object retention;
- complete stage-chain identity;
- disabled and enabled message-passing representation;
- node, graph, device, dtype, and prediction alignment;
- strict runtime types and controlled execution paths;
- immutable dataclass contracts;
- deterministic, tensor-free semantic fingerprints;
- reconstruction through validated ``replace`` methods;
- absence of numerical execution during schema construction.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any, Callable

import pytest
import torch

from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.functional_message_passing.schemas import (
    FunctionalMessagePassingInputs,
    RelationFamilyAlignment,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.functional_message_passing.stack.schemas import (
    FunctionalMessagePassingStackRun,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.fusion.schemas import (
    NodeStateComponent,
    NodeStateFusionInputs,
    NodeStateFusionOutput,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.hazard_query_encoder import (
    HazardQueryEncoding,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.hazard_queried_memory.schemas import (
    HazardQueriedMemoryRun,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.history_inputs import (
    HistoricalSequenceInputs,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.output_assembly import (
    UrbanMemoryAssemblyRun,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model import schemas as schemas_module
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.schemas import (
    CANONICAL_MESSAGE_PASSING_EXECUTION_PATHS,
    COMPLETE_MODEL_ASSEMBLY_SCIENTIFIC_INTERPRETATION,
    COMPLETE_MODEL_INPUTS_SCHEMA_VERSION,
    COMPLETE_MODEL_RUN_SCHEMA_VERSION,
    COMPLETE_MODEL_STAGE_ORDER,
    MESSAGE_PASSING_PIPELINE_RUN_SCHEMA_VERSION,
    MODEL_SCHEMAS_VERSION,
    NODE_STATE_PIPELINE_RUN_SCHEMA_VERSION,
    READOUT_RUN_SCHEMA_VERSION,
    CompleteModelInputs,
    CompleteModelRun,
    MessagePassingExecutionPath,
    MessagePassingPipelineRun,
    ModelInputs,
    ModelRun,
    NodeStatePipelineRun,
    ReadoutRun,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.relations.hazard_relation_priors import (
    CompiledHazardRelationPriors,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.relations.relation_registry import (
    CompiledRelationRegistry,
)
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.schemas import (
    PredictionOutput,
    UrbanGraphBatch,
)


NODE_COUNT = 4
GRAPH_COUNT = 2
EDGE_COUNT = 3

CURRENT_DIM = 5
GENERIC_MEMORY_DIM = 6
HAZARD_MEMORY_DIM = 7
FUSED_DIM = 8
TARGET_COUNT = 2

NODE_IDS = tuple(
    f"node-{index}"
    for index in range(NODE_COUNT)
)
NODE_BATCH_INDEX = torch.tensor(
    [0, 0, 1, 1],
    dtype=torch.long,
)
HAZARD_IDS = torch.tensor(
    [11, 17],
    dtype=torch.long,
)
TARGET_NAMES = (
    "water_drainage_count",
    "road_disruption_count",
)
TARGET_HORIZONS = (
    "one_month",
    "three_months",
)


# =============================================================================
# Isolated upstream-object fixtures
# =============================================================================


def _allocate(
    cls: type[Any],
    /,
    **attributes: Any,
) -> Any:
    """
    Allocate one exact upstream runtime type without invoking its constructor.

    Phase 12 must validate completed typed objects, while the owning upstream
    suites already validate how those objects are numerically produced.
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
def _stable_upstream_fingerprint_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        HistoricalSequenceInputs,
        "alignment_fingerprint",
        lambda self: "history-alignment-fingerprint",
    )
    monkeypatch.setattr(
        CompiledRelationRegistry,
        "fingerprint",
        lambda self: "compiled-relation-registry-fingerprint",
    )
    monkeypatch.setattr(
        RelationFamilyAlignment,
        "fingerprint",
        lambda self: "relation-family-alignment-fingerprint",
    )
    monkeypatch.setattr(
        NodeStateFusionInputs,
        "lineage_fingerprint",
        lambda self: "fusion-inputs-lineage-fingerprint",
    )
    monkeypatch.setattr(
        FunctionalMessagePassingInputs,
        "lineage_fingerprint",
        lambda self: "functional-inputs-lineage-fingerprint",
    )


def _current_state(
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    return (
        torch.arange(
            NODE_COUNT * CURRENT_DIM,
            dtype=dtype,
            device=device,
        )
        .reshape(
            NODE_COUNT,
            CURRENT_DIM,
        )
        / 10.0
    )


def _graph(
    *,
    current_source: str = "node_state",
    current_values: torch.Tensor | None = None,
    target_names: tuple[str, ...] = TARGET_NAMES,
    target_horizons: tuple[str, ...] = TARGET_HORIZONS,
    node_batch_index: torch.Tensor = NODE_BATCH_INDEX,
    hazard_ids: torch.Tensor = HAZARD_IDS,
    hazard_scope: str = "graph",
) -> UrbanGraphBatch:
    values = (
        _current_state()
        if current_values is None
        else current_values
    )

    if current_source == "node_state":
        node_state = values
        node_features = None
    elif current_source == "node_features":
        node_state = None
        node_features = values
    elif current_source == "typed_blocks":
        node_state = None
        node_features = None
    else:
        raise ValueError(
            f"Unknown current_source {current_source!r}."
        )

    edge_index = torch.tensor(
        (
            (0, 1, 2),
            (1, 0, 3),
        ),
        dtype=torch.long,
        device=node_batch_index.device,
    )

    return _allocate(
        UrbanGraphBatch,
        external_node_ids=NODE_IDS,
        node_batch_index=node_batch_index,
        hazard_ids=hazard_ids,
        hazard_scope=hazard_scope,
        edge_index=edge_index,
        edge_relation_type=torch.tensor(
            [0, 0, 1],
            dtype=torch.long,
            device=node_batch_index.device,
        ),
        temporal=SimpleNamespace(
            origin_time=(
                "2026-01-01",
                "2026-02-01",
            )
        ),
        target_names=target_names,
        target_horizons=target_horizons,
        node_features=node_features,
        node_state=node_state,
        node_feature_blocks=(),
    )


def _history() -> HistoricalSequenceInputs:
    return _allocate(
        HistoricalSequenceInputs
    )


def _hazard_query(
    *,
    lineage_fingerprint: str = (
        "hazard-query-lineage-fingerprint"
    ),
) -> HazardQueryEncoding:
    return _allocate(
        HazardQueryEncoding,
        lineage_fingerprint=lineage_fingerprint,
    )


def _compiled_registry() -> CompiledRelationRegistry:
    return _allocate(
        CompiledRelationRegistry
    )


def _relation_families() -> RelationFamilyAlignment:
    return _allocate(
        RelationFamilyAlignment
    )


def _compiled_priors() -> CompiledHazardRelationPriors:
    return _allocate(
        CompiledHazardRelationPriors,
        source_compiled_relation_fingerprint=(
            "compiled-relation-registry-fingerprint"
        ),
    )


def _complete_input_kwargs(
    *,
    source_graph: UrbanGraphBatch | None = None,
    source_history: HistoricalSequenceInputs | None = None,
    source_hazard_query: HazardQueryEncoding | None = None,
    compiled_relation_registry: (
        CompiledRelationRegistry
        | None
    ) = None,
    relation_family_alignment: (
        RelationFamilyAlignment
        | None
    ) = None,
    compiled_relation_priors: (
        CompiledHazardRelationPriors
        | None
    ) = None,
) -> dict[str, Any]:
    return {
        "source_graph": (
            _graph()
            if source_graph is None
            else source_graph
        ),
        "source_history": (
            _history()
            if source_history is None
            else source_history
        ),
        "source_hazard_query": (
            _hazard_query()
            if source_hazard_query is None
            else source_hazard_query
        ),
        "compiled_relation_registry": (
            _compiled_registry()
            if compiled_relation_registry is None
            else compiled_relation_registry
        ),
        "relation_family_alignment": (
            relation_family_alignment
        ),
        "compiled_relation_priors": (
            compiled_relation_priors
        ),
    }


def _complete_inputs(
    **overrides: Any,
) -> CompleteModelInputs:
    values = _complete_input_kwargs()
    values.update(
        overrides
    )
    return CompleteModelInputs(
        **values
    )


def _urban_memory_run(
    generic_memory: torch.Tensor | None,
    *,
    lineage: str = "urban-memory-lineage",
) -> UrbanMemoryAssemblyRun:
    public_output = SimpleNamespace(
        generic_pooled_memory=generic_memory,
        lineage_fingerprint=(
            lambda: lineage
        ),
    )
    return _allocate(
        UrbanMemoryAssemblyRun,
        public_output=public_output,
    )


def _hazard_memory_run(
    *,
    source_urban_memory: Any,
    source_hazard_query: HazardQueryEncoding,
    final_memory: torch.Tensor,
    lineage: str = "hazard-memory-lineage",
) -> HazardQueriedMemoryRun:
    public_output = SimpleNamespace(
        source_urban_memory=(
            source_urban_memory
        ),
        source_hazard_query=(
            source_hazard_query
        ),
        final_memory=final_memory,
        lineage_fingerprint=(
            lambda: lineage
        ),
    )
    return _allocate(
        HazardQueriedMemoryRun,
        public_output=public_output,
    )


def _component(
    values: torch.Tensor,
) -> NodeStateComponent:
    return _allocate(
        NodeStateComponent,
        values=values,
    )


def _fusion_inputs(
    *,
    source_inputs: CompleteModelInputs,
    urban_memory_run: UrbanMemoryAssemblyRun,
    hazard_memory_run: HazardQueriedMemoryRun,
    alignment: Any | None = None,
    static_state: NodeStateComponent | None | object = ...,
    memory_state: NodeStateComponent | None | object = ...,
    hazard_memory_state: (
        NodeStateComponent
        | None
        | object
    ) = ...,
    hazard_context: HazardQueryEncoding | object = ...,
) -> NodeStateFusionInputs:
    graph = source_inputs.source_graph

    if alignment is None:
        alignment = SimpleNamespace(
            item_count=graph.num_nodes,
            item_ids=graph.external_node_ids,
            node_batch_index=graph.node_batch_index,
            graph_count=graph.batch_size,
        )

    current_values = (
        graph.node_state
        if graph.node_state is not None
        else graph.node_features
    )

    if static_state is ...:
        static_state = (
            _component(
                current_values
            )
            if current_values is not None
            else None
        )

    generic_memory = (
        urban_memory_run
        .public_output
        .generic_pooled_memory
    )
    if memory_state is ...:
        memory_state = (
            _component(
                generic_memory
            )
            if generic_memory is not None
            else None
        )

    if hazard_memory_state is ...:
        hazard_memory_state = _component(
            hazard_memory_run.final_memory
        )

    if hazard_context is ...:
        hazard_context = (
            source_inputs
            .source_hazard_query
        )

    return _allocate(
        NodeStateFusionInputs,
        alignment=alignment,
        static_state=static_state,
        memory_state=memory_state,
        hazard_memory_state=(
            hazard_memory_state
        ),
        hazard_context=hazard_context,
    )


def _fusion_output(
    *,
    source_inputs: NodeStateFusionInputs,
    fused_state: torch.Tensor,
    lineage: str = "fusion-output-lineage",
) -> NodeStateFusionOutput:
    return _allocate(
        NodeStateFusionOutput,
        source_inputs=source_inputs,
        fused_state=fused_state,
        lineage_fingerprint=lineage,
    )


def _node_state_fixture(
    *,
    source_inputs: CompleteModelInputs | None = None,
    generic_memory: torch.Tensor | None | object = ...,
    hazard_memory: torch.Tensor | None = None,
    fused_state: torch.Tensor | None = None,
    fusion_alignment: Any | None = None,
    fusion_static_state: (
        NodeStateComponent
        | None
        | object
    ) = ...,
    fusion_memory_state: (
        NodeStateComponent
        | None
        | object
    ) = ...,
    fusion_hazard_memory_state: (
        NodeStateComponent
        | None
        | object
    ) = ...,
    fusion_hazard_context: (
        HazardQueryEncoding
        | object
    ) = ...,
) -> SimpleNamespace:
    complete_inputs = (
        _complete_inputs()
        if source_inputs is None
        else source_inputs
    )
    graph = complete_inputs.source_graph

    if generic_memory is ...:
        generic_memory = torch.arange(
            graph.num_nodes * GENERIC_MEMORY_DIM,
            dtype=torch.float32,
        ).reshape(
            graph.num_nodes,
            GENERIC_MEMORY_DIM,
        )

    if hazard_memory is None:
        hazard_memory = torch.arange(
            graph.num_nodes * HAZARD_MEMORY_DIM,
            dtype=torch.float32,
        ).reshape(
            graph.num_nodes,
            HAZARD_MEMORY_DIM,
        )

    if fused_state is None:
        fused_state = torch.arange(
            graph.num_nodes * FUSED_DIM,
            dtype=torch.float32,
        ).reshape(
            graph.num_nodes,
            FUSED_DIM,
        )

    urban_run = _urban_memory_run(
        generic_memory
    )
    hazard_run = _hazard_memory_run(
        source_urban_memory=(
            urban_run.public_output
        ),
        source_hazard_query=(
            complete_inputs
            .source_hazard_query
        ),
        final_memory=hazard_memory,
    )
    fusion_inputs = _fusion_inputs(
        source_inputs=complete_inputs,
        urban_memory_run=urban_run,
        hazard_memory_run=hazard_run,
        alignment=fusion_alignment,
        static_state=fusion_static_state,
        memory_state=fusion_memory_state,
        hazard_memory_state=(
            fusion_hazard_memory_state
        ),
        hazard_context=(
            fusion_hazard_context
        ),
    )
    fusion_output = _fusion_output(
        source_inputs=fusion_inputs,
        fused_state=fused_state,
    )

    return SimpleNamespace(
        source_inputs=complete_inputs,
        urban_memory_run=urban_run,
        hazard_memory_run=hazard_run,
        fusion_inputs=fusion_inputs,
        fusion_output=fusion_output,
        generic_memory=generic_memory,
        hazard_memory=hazard_memory,
        fused_state=fused_state,
    )


def _node_state_run(
    **fixture_overrides: Any,
) -> NodeStatePipelineRun:
    fixture = _node_state_fixture(
        **fixture_overrides
    )
    return NodeStatePipelineRun(
        source_inputs=fixture.source_inputs,
        urban_memory_run=(
            fixture.urban_memory_run
        ),
        hazard_queried_memory_run=(
            fixture.hazard_memory_run
        ),
        fusion_inputs=fixture.fusion_inputs,
        fusion_output=fixture.fusion_output,
    )


def _functional_inputs(
    node_state_run: NodeStatePipelineRun,
    *,
    source_graph: UrbanGraphBatch | None = None,
    node_state: NodeStateFusionOutput | None = None,
) -> FunctionalMessagePassingInputs:
    return _allocate(
        FunctionalMessagePassingInputs,
        source_graph=(
            node_state_run
            .source_inputs
            .source_graph
            if source_graph is None
            else source_graph
        ),
        node_state=(
            node_state_run.fusion_output
            if node_state is None
            else node_state
        ),
    )


def _stack_run(
    functional_inputs: FunctionalMessagePassingInputs,
    final_node_state: torch.Tensor,
    *,
    source_inputs: FunctionalMessagePassingInputs | None = None,
    lineage: str = "stack-lineage",
) -> FunctionalMessagePassingStackRun:
    return _allocate(
        FunctionalMessagePassingStackRun,
        stack_inputs=SimpleNamespace(
            source_inputs=(
                functional_inputs
                if source_inputs is None
                else source_inputs
            )
        ),
        public_output=SimpleNamespace(
            final_node_state=final_node_state,
            lineage_fingerprint=lineage,
        ),
    )


def _disabled_message_run(
    node_state_run: NodeStatePipelineRun | None = None,
) -> MessagePassingPipelineRun:
    source_run = (
        _node_state_run()
        if node_state_run is None
        else node_state_run
    )
    return MessagePassingPipelineRun(
        source_node_state_run=source_run,
        execution_path=(
            MessagePassingExecutionPath
            .DISABLED_PASSTHROUGH
        ),
        final_node_state=(
            source_run.final_node_state
        ),
    )


def _enabled_message_fixture(
    *,
    node_state_run: NodeStatePipelineRun | None = None,
    final_node_state: torch.Tensor | None = None,
) -> SimpleNamespace:
    source_run = (
        _node_state_run()
        if node_state_run is None
        else node_state_run
    )
    final_state = (
        source_run.final_node_state + 1.0
        if final_node_state is None
        else final_node_state
    )
    inputs = _functional_inputs(
        source_run
    )
    stack_run = _stack_run(
        inputs,
        final_state,
    )
    return SimpleNamespace(
        node_state_run=source_run,
        functional_inputs=inputs,
        stack_run=stack_run,
        final_node_state=final_state,
    )


def _enabled_message_run(
    **fixture_overrides: Any,
) -> MessagePassingPipelineRun:
    fixture = _enabled_message_fixture(
        **fixture_overrides
    )
    return MessagePassingPipelineRun(
        source_node_state_run=(
            fixture.node_state_run
        ),
        execution_path=(
            MessagePassingExecutionPath
            .FUNCTIONAL_STACK
        ),
        final_node_state=(
            fixture.final_node_state
        ),
        functional_inputs=(
            fixture.functional_inputs
        ),
        stack_run=fixture.stack_run,
    )


def _prediction_output(
    *,
    source_graph: UrbanGraphBatch,
    prediction_mean: torch.Tensor,
    external_node_ids: tuple[str, ...] | None = None,
    node_batch_index: torch.Tensor | None = None,
    hazard_scope: str | None = None,
    hazard_ids: torch.Tensor | None = None,
    target_names: tuple[str, ...] | None = None,
    target_horizons: tuple[str, ...] | None = None,
) -> PredictionOutput:
    alignment = SimpleNamespace(
        external_node_ids=(
            source_graph.external_node_ids
            if external_node_ids is None
            else external_node_ids
        ),
        node_batch_index=(
            source_graph.node_batch_index
            if node_batch_index is None
            else node_batch_index
        ),
        hazard_scope=(
            source_graph.hazard_scope
            if hazard_scope is None
            else hazard_scope
        ),
        hazard_ids=(
            source_graph.hazard_ids
            if hazard_ids is None
            else hazard_ids
        ),
        target_names=(
            source_graph.target_names
            if target_names is None
            else target_names
        ),
        target_horizons=(
            source_graph.target_horizons
            if target_horizons is None
            else target_horizons
        ),
    )
    return _allocate(
        PredictionOutput,
        prediction_mean=prediction_mean,
        alignment=alignment,
    )


def _readout_run(
    *,
    message_run: MessagePassingPipelineRun | None = None,
    prediction_mean: torch.Tensor | None = None,
    public_output: PredictionOutput | None = None,
    source_node_state: torch.Tensor | None = None,
    readout_parameter_fingerprint: str | None = (
        "readout-parameters"
    ),
) -> ReadoutRun:
    source_run = (
        _disabled_message_run()
        if message_run is None
        else message_run
    )
    state = (
        source_run.final_node_state
        if source_node_state is None
        else source_node_state
    )
    predictions = (
        torch.arange(
            source_run.node_count * TARGET_COUNT,
            dtype=state.dtype,
            device=state.device,
        ).reshape(
            source_run.node_count,
            TARGET_COUNT,
        )
        if prediction_mean is None
        else prediction_mean
    )
    output = (
        _prediction_output(
            source_graph=(
                source_run
                .source_node_state_run
                .source_inputs
                .source_graph
            ),
            prediction_mean=predictions,
        )
        if public_output is None
        else public_output
    )
    return ReadoutRun(
        source_message_passing_run=source_run,
        source_node_state=state,
        public_output=output,
        readout_architecture_fingerprint=(
            "readout-architecture"
        ),
        readout_parameter_fingerprint=(
            readout_parameter_fingerprint
        ),
        readout_lineage_fingerprint=(
            "readout-lineage"
        ),
    )


def _complete_run(
    *,
    message_passing_enabled: bool = False,
) -> CompleteModelRun:
    node_run = _node_state_run()
    message_run = (
        _enabled_message_run(
            node_state_run=node_run
        )
        if message_passing_enabled
        else _disabled_message_run(
            node_state_run=node_run
        )
    )
    readout_run = _readout_run(
        message_run=message_run
    )
    return CompleteModelRun(
        source_inputs=node_run.source_inputs,
        node_state_run=node_run,
        message_passing_run=message_run,
        readout_run=readout_run,
        public_output=readout_run.public_output,
        model_architecture_fingerprint=(
            "model-architecture"
        ),
        model_parameter_fingerprint=(
            "model-parameters"
        ),
        model_lineage_fingerprint=(
            "model-lineage"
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
                key
            )
            or _contains_tensor(
                nested
            )
            for key, nested in value.items()
        )

    if isinstance(
        value,
        (
            tuple,
            list,
            set,
            frozenset,
        ),
    ):
        return any(
            _contains_tensor(
                nested
            )
            for nested in value
        )

    return False


# =============================================================================
# Public identity and dataclass policy
# =============================================================================


def test_schema_versions_and_stage_order_are_frozen() -> None:
    assert MODEL_SCHEMAS_VERSION == "0.1"
    assert COMPLETE_MODEL_INPUTS_SCHEMA_VERSION == "0.1"
    assert NODE_STATE_PIPELINE_RUN_SCHEMA_VERSION == "0.1"
    assert MESSAGE_PASSING_PIPELINE_RUN_SCHEMA_VERSION == "0.1"
    assert READOUT_RUN_SCHEMA_VERSION == "0.1"
    assert COMPLETE_MODEL_RUN_SCHEMA_VERSION == "0.1"

    assert COMPLETE_MODEL_STAGE_ORDER == (
        "input_validation",
        "urban_memory",
        "hazard_queried_memory",
        "node_state_fusion",
        "optional_functional_message_passing",
        "readout",
    )


def test_message_passing_execution_vocabulary_is_complete() -> None:
    assert CANONICAL_MESSAGE_PASSING_EXECUTION_PATHS == (
        "disabled_passthrough",
        "functional_stack",
    )
    assert tuple(
        member.value
        for member in MessagePassingExecutionPath
    ) == CANONICAL_MESSAGE_PASSING_EXECUTION_PATHS


def test_compact_aliases_preserve_exact_class_identity() -> None:
    assert ModelInputs is CompleteModelInputs
    assert ModelRun is CompleteModelRun


def test_public_exports_are_unique_and_resolved() -> None:
    assert len(
        schemas_module.__all__
    ) == len(
        set(
            schemas_module.__all__
        )
    )

    for name in schemas_module.__all__:
        assert isinstance(
            name,
            str,
        )
        assert name
        assert not name.startswith(
            "_"
        )
        assert hasattr(
            schemas_module,
            name,
        )


@pytest.mark.parametrize(
    "schema_type",
    (
        CompleteModelInputs,
        NodeStatePipelineRun,
        MessagePassingPipelineRun,
        ReadoutRun,
        CompleteModelRun,
    ),
)
def test_phase12_schemas_are_frozen_slotted_dataclasses(
    schema_type: type[Any],
) -> None:
    assert schema_type.__dataclass_params__.frozen
    assert hasattr(
        schema_type,
        "__slots__",
    )


def test_scientific_interpretation_remains_noncausal() -> None:
    assert (
        "not_causal"
        in COMPLETE_MODEL_ASSEMBLY_SCIENTIFIC_INTERPRETATION
    )
    assert (
        "calibrated_uncertainty"
        in COMPLETE_MODEL_ASSEMBLY_SCIENTIFIC_INTERPRETATION
    )


# =============================================================================
# CompleteModelInputs
# =============================================================================


def test_complete_inputs_preserve_exact_sources_and_properties() -> None:
    graph = _graph()
    history = _history()
    hazard_query = _hazard_query()
    registry = _compiled_registry()
    families = _relation_families()
    priors = _compiled_priors()

    inputs = CompleteModelInputs(
        source_graph=graph,
        source_history=history,
        source_hazard_query=hazard_query,
        compiled_relation_registry=registry,
        relation_family_alignment=families,
        compiled_relation_priors=priors,
    )

    assert inputs.source_graph is graph
    assert inputs.source_history is history
    assert inputs.source_hazard_query is hazard_query
    assert inputs.compiled_relation_registry is registry
    assert inputs.relation_family_alignment is families
    assert inputs.compiled_relation_priors is priors

    assert inputs.node_count == NODE_COUNT
    assert inputs.graph_count == GRAPH_COUNT
    assert inputs.edge_count == EDGE_COUNT
    assert inputs.device == torch.device(
        "cpu"
    )


def test_complete_inputs_optional_relation_metadata_defaults_none() -> None:
    inputs = _complete_inputs()

    assert inputs.relation_family_alignment is None
    assert inputs.compiled_relation_priors is None


def test_complete_inputs_semantic_fingerprint_is_deterministic_and_tensor_free() -> None:
    inputs = _complete_inputs(
        relation_family_alignment=(
            _relation_families()
        ),
        compiled_relation_priors=(
            _compiled_priors()
        ),
    )

    semantic = inputs.semantic_dict()

    assert semantic[
        "history_alignment_fingerprint"
    ] == "history-alignment-fingerprint"
    assert semantic[
        "hazard_query_lineage_fingerprint"
    ] == "hazard-query-lineage-fingerprint"
    assert semantic[
        "compiled_relation_registry_fingerprint"
    ] == "compiled-relation-registry-fingerprint"
    assert semantic[
        "relation_family_alignment_fingerprint"
    ] == "relation-family-alignment-fingerprint"
    assert semantic[
        "compiled_relation_priors_present"
    ] is True
    assert not _contains_tensor(
        semantic
    )

    first = inputs.fingerprint()
    second = inputs.fingerprint()

    assert first == second
    assert len(first) == 64


def test_complete_inputs_replace_revalidates_and_preserves_unchanged_sources() -> None:
    inputs = _complete_inputs()
    replacement_query = _hazard_query(
        lineage_fingerprint=(
            "replacement-query-lineage"
        )
    )

    replaced = inputs.replace(
        source_hazard_query=(
            replacement_query
        ),
        input_name="replacement-inputs",
    )

    assert replaced is not inputs
    assert replaced.source_graph is inputs.source_graph
    assert replaced.source_history is inputs.source_history
    assert (
        replaced.compiled_relation_registry
        is inputs.compiled_relation_registry
    )
    assert (
        replaced.source_hazard_query
        is replacement_query
    )
    assert replaced.input_name == "replacement-inputs"


@pytest.mark.parametrize(
    (
        "field_name",
        "bad_value",
        "message",
    ),
    (
        (
            "source_graph",
            object(),
            "UrbanGraphBatch",
        ),
        (
            "source_history",
            object(),
            "HistoricalSequenceInputs",
        ),
        (
            "source_hazard_query",
            object(),
            "HazardQueryEncoding",
        ),
        (
            "compiled_relation_registry",
            object(),
            "CompiledRelationRegistry",
        ),
        (
            "relation_family_alignment",
            object(),
            "RelationFamilyAlignment",
        ),
        (
            "compiled_relation_priors",
            object(),
            "CompiledHazardRelationPriors",
        ),
    ),
)
def test_complete_inputs_reject_wrong_runtime_types(
    field_name: str,
    bad_value: object,
    message: str,
) -> None:
    kwargs = _complete_input_kwargs()
    kwargs[field_name] = bad_value

    with pytest.raises(
        TypeError,
        match=message,
    ):
        CompleteModelInputs(
            **kwargs
        )


@pytest.mark.parametrize(
    (
        "field_name",
        "bad_value",
        "exception_type",
        "message",
    ),
    (
        (
            "input_name",
            3,
            TypeError,
            "input_name must be a string",
        ),
        (
            "input_name",
            " ",
            ValueError,
            "input_name must be a non-empty string",
        ),
        (
            "schema_version",
            3,
            TypeError,
            "schema_version must be a string",
        ),
        (
            "schema_version",
            "",
            ValueError,
            "schema_version must be a non-empty string",
        ),
    ),
)
def test_complete_inputs_reject_invalid_identity_strings(
    field_name: str,
    bad_value: object,
    exception_type: type[Exception],
    message: str,
) -> None:
    kwargs = _complete_input_kwargs()
    kwargs[field_name] = bad_value

    with pytest.raises(
        exception_type,
        match=message,
    ):
        CompleteModelInputs(
            **kwargs
        )


def test_complete_inputs_are_frozen() -> None:
    inputs = _complete_inputs()

    with pytest.raises(
        FrozenInstanceError
    ):
        inputs.input_name = "mutated"  # type: ignore[misc]


# =============================================================================
# NodeStatePipelineRun
# =============================================================================


def test_node_state_run_preserves_complete_chain_with_generic_memory() -> None:
    fixture = _node_state_fixture()

    run = NodeStatePipelineRun(
        source_inputs=fixture.source_inputs,
        urban_memory_run=fixture.urban_memory_run,
        hazard_queried_memory_run=(
            fixture.hazard_memory_run
        ),
        fusion_inputs=fixture.fusion_inputs,
        fusion_output=fixture.fusion_output,
    )

    assert run.source_inputs is fixture.source_inputs
    assert run.urban_memory_run is fixture.urban_memory_run
    assert (
        run.hazard_queried_memory_run
        is fixture.hazard_memory_run
    )
    assert run.fusion_inputs is fixture.fusion_inputs
    assert run.fusion_output is fixture.fusion_output
    assert run.final_node_state is fixture.fused_state
    assert run.node_count == NODE_COUNT
    assert run.output_dim == FUSED_DIM
    assert run.device == torch.device(
        "cpu"
    )
    assert run.dtype == torch.float32


def test_node_state_run_supports_sequence_only_urban_memory() -> None:
    fixture = _node_state_fixture(
        generic_memory=None,
        fusion_memory_state=None,
    )

    run = NodeStatePipelineRun(
        source_inputs=fixture.source_inputs,
        urban_memory_run=fixture.urban_memory_run,
        hazard_queried_memory_run=(
            fixture.hazard_memory_run
        ),
        fusion_inputs=fixture.fusion_inputs,
        fusion_output=fixture.fusion_output,
    )

    assert run.fusion_inputs.memory_state is None
    assert run.final_node_state is fixture.fused_state


def test_node_state_run_defers_typed_feature_block_projection() -> None:
    graph = _graph(
        current_source="typed_blocks"
    )
    inputs = _complete_inputs(
        source_graph=graph
    )
    fixture = _node_state_fixture(
        source_inputs=inputs,
        fusion_static_state=None,
    )

    run = NodeStatePipelineRun(
        source_inputs=fixture.source_inputs,
        urban_memory_run=fixture.urban_memory_run,
        hazard_queried_memory_run=(
            fixture.hazard_memory_run
        ),
        fusion_inputs=fixture.fusion_inputs,
        fusion_output=fixture.fusion_output,
    )

    assert run.fusion_inputs.static_state is None


def test_node_state_run_accepts_node_features_as_current_state() -> None:
    current_values = _current_state()
    graph = _graph(
        current_source="node_features",
        current_values=current_values,
    )
    inputs = _complete_inputs(
        source_graph=graph
    )
    fixture = _node_state_fixture(
        source_inputs=inputs
    )

    run = NodeStatePipelineRun(
        source_inputs=fixture.source_inputs,
        urban_memory_run=fixture.urban_memory_run,
        hazard_queried_memory_run=(
            fixture.hazard_memory_run
        ),
        fusion_inputs=fixture.fusion_inputs,
        fusion_output=fixture.fusion_output,
    )

    assert (
        run
        .fusion_inputs
        .static_state
        .values
        is current_values
    )


def test_node_state_run_semantic_lineage_is_deterministic_and_tensor_free() -> None:
    run = _node_state_run()

    semantic = run.semantic_dict()

    assert semantic[
        "urban_memory_lineage_fingerprint"
    ] == "urban-memory-lineage"
    assert semantic[
        "hazard_memory_lineage_fingerprint"
    ] == "hazard-memory-lineage"
    assert semantic[
        "fusion_inputs_lineage_fingerprint"
    ] == "fusion-inputs-lineage-fingerprint"
    assert semantic[
        "fusion_output_lineage_fingerprint"
    ] == "fusion-output-lineage"
    assert semantic[
        "final_node_state_contract"
    ] == {
        "shape": [
            NODE_COUNT,
            FUSED_DIM,
        ],
        "dtype": "torch.float32",
    }
    assert not _contains_tensor(
        semantic
    )

    first = run.lineage_fingerprint()
    second = run.lineage_fingerprint()

    assert first == second
    assert len(first) == 64


def test_node_state_run_replace_revalidates() -> None:
    run = _node_state_run()

    replaced = run.replace(
        run_name="replacement-node-state-run"
    )

    assert replaced is not run
    assert replaced.source_inputs is run.source_inputs
    assert replaced.fusion_output is run.fusion_output
    assert (
        replaced.run_name
        == "replacement-node-state-run"
    )


@pytest.mark.parametrize(
    (
        "field_name",
        "message",
    ),
    (
        (
            "source_inputs",
            "CompleteModelInputs",
        ),
        (
            "urban_memory_run",
            "UrbanMemoryAssemblyRun",
        ),
        (
            "hazard_queried_memory_run",
            "HazardQueriedMemoryRun",
        ),
        (
            "fusion_inputs",
            "NodeStateFusionInputs",
        ),
        (
            "fusion_output",
            "NodeStateFusionOutput",
        ),
    ),
)
def test_node_state_run_rejects_wrong_runtime_types(
    field_name: str,
    message: str,
) -> None:
    fixture = _node_state_fixture()
    kwargs = {
        "source_inputs": fixture.source_inputs,
        "urban_memory_run": (
            fixture.urban_memory_run
        ),
        "hazard_queried_memory_run": (
            fixture.hazard_memory_run
        ),
        "fusion_inputs": fixture.fusion_inputs,
        "fusion_output": fixture.fusion_output,
    }
    kwargs[field_name] = object()

    with pytest.raises(
        TypeError,
        match=message,
    ):
        NodeStatePipelineRun(
            **kwargs
        )


def test_node_state_run_rejects_different_urban_memory_identity() -> None:
    fixture = _node_state_fixture()
    other_urban_run = _urban_memory_run(
        fixture.generic_memory
    )

    with pytest.raises(
        ValueError,
        match="exact UrbanMemory",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=other_urban_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_rejects_different_hazard_query_identity() -> None:
    fixture = _node_state_fixture()
    replacement_inputs = fixture.source_inputs.replace(
        source_hazard_query=_hazard_query(
            lineage_fingerprint=(
                "replacement-query"
            )
        )
    )

    with pytest.raises(
        ValueError,
        match="exact source_hazard_query",
    ):
        NodeStatePipelineRun(
            source_inputs=replacement_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_rejects_fusion_output_from_other_inputs() -> None:
    fixture = _node_state_fixture()
    other_fusion_inputs = _fusion_inputs(
        source_inputs=fixture.source_inputs,
        urban_memory_run=(
            fixture.urban_memory_run
        ),
        hazard_memory_run=(
            fixture.hazard_memory_run
        ),
    )
    wrong_output = _fusion_output(
        source_inputs=other_fusion_inputs,
        fused_state=fixture.fused_state,
    )

    with pytest.raises(
        ValueError,
        match="exact fusion_inputs",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=wrong_output,
        )


@pytest.mark.parametrize(
    (
        "alignment",
        "message",
    ),
    (
        (
            SimpleNamespace(
                item_count=NODE_COUNT + 1,
                item_ids=NODE_IDS,
                node_batch_index=NODE_BATCH_INDEX,
                graph_count=GRAPH_COUNT,
            ),
            "row count",
        ),
        (
            SimpleNamespace(
                item_count=NODE_COUNT,
                item_ids=tuple(
                    reversed(
                        NODE_IDS
                    )
                ),
                node_batch_index=NODE_BATCH_INDEX,
                graph_count=GRAPH_COUNT,
            ),
            "item_ids",
        ),
        (
            SimpleNamespace(
                item_count=NODE_COUNT,
                item_ids=NODE_IDS,
                node_batch_index=None,
                graph_count=GRAPH_COUNT,
            ),
            "preserve node_batch_index",
        ),
        (
            SimpleNamespace(
                item_count=NODE_COUNT,
                item_ids=NODE_IDS,
                node_batch_index=torch.tensor(
                    [0, 1, 0, 1],
                    dtype=torch.long,
                ),
                graph_count=GRAPH_COUNT,
            ),
            "node_batch_index differs",
        ),
        (
            SimpleNamespace(
                item_count=NODE_COUNT,
                item_ids=NODE_IDS,
                node_batch_index=NODE_BATCH_INDEX,
                graph_count=GRAPH_COUNT + 1,
            ),
            "graph_count differs",
        ),
    ),
)
def test_node_state_run_rejects_alignment_mismatch(
    alignment: Any,
    message: str,
) -> None:
    fixture = _node_state_fixture(
        fusion_alignment=alignment
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_requires_current_state_component() -> None:
    fixture = _node_state_fixture(
        fusion_static_state=None
    )

    with pytest.raises(
        ValueError,
        match="static_state",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_requires_exact_current_state_tensor() -> None:
    fixture = _node_state_fixture()
    wrong_component = _component(
        fixture
        .source_inputs
        .source_graph
        .node_state
        .clone()
    )
    fixture = _node_state_fixture(
        source_inputs=fixture.source_inputs,
        fusion_static_state=wrong_component,
    )

    with pytest.raises(
        ValueError,
        match="exact current node-representation tensor",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_rejects_memory_when_generic_pooling_absent() -> None:
    supplied = _component(
        torch.zeros(
            NODE_COUNT,
            GENERIC_MEMORY_DIM,
        )
    )
    fixture = _node_state_fixture(
        generic_memory=None,
        fusion_memory_state=supplied,
    )

    with pytest.raises(
        ValueError,
        match="must be None",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_requires_generic_memory_component_type() -> None:
    fixture = _node_state_fixture(
        fusion_memory_state=object()
    )

    with pytest.raises(
        TypeError,
        match="NodeStateComponent",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_requires_exact_generic_memory_tensor() -> None:
    generic_memory = torch.zeros(
        NODE_COUNT,
        GENERIC_MEMORY_DIM,
    )
    supplied = _component(
        generic_memory.clone()
    )
    fixture = _node_state_fixture(
        generic_memory=generic_memory,
        fusion_memory_state=supplied,
    )

    with pytest.raises(
        ValueError,
        match="exact UrbanMemory generic_pooled_memory",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_requires_hazard_memory_component() -> None:
    fixture = _node_state_fixture(
        fusion_hazard_memory_state=None
    )

    with pytest.raises(
        ValueError,
        match="hazard_memory_state",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_requires_exact_hazard_memory_tensor() -> None:
    hazard_memory = torch.zeros(
        NODE_COUNT,
        HAZARD_MEMORY_DIM,
    )
    supplied = _component(
        hazard_memory.clone()
    )
    fixture = _node_state_fixture(
        hazard_memory=hazard_memory,
        fusion_hazard_memory_state=supplied,
    )

    with pytest.raises(
        ValueError,
        match="exact Phase 11 final-memory tensor",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_requires_exact_hazard_context() -> None:
    fixture = _node_state_fixture(
        fusion_hazard_context=_hazard_query(
            lineage_fingerprint=(
                "other-hazard-query"
            )
        )
    )

    with pytest.raises(
        ValueError,
        match="exact source hazard query",
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


@pytest.mark.parametrize(
    (
        "fused_state",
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
            torch.empty(
                NODE_COUNT,
                0,
            ),
            ValueError,
            "at least one feature",
        ),
        (
            torch.zeros(
                NODE_COUNT + 1,
                FUSED_DIM,
            ),
            ValueError,
            "rows",
        ),
        (
            torch.zeros(
                NODE_COUNT,
                FUSED_DIM,
                dtype=torch.long,
            ),
            ValueError,
            "floating-point",
        ),
        (
            torch.full(
                (
                    NODE_COUNT,
                    FUSED_DIM,
                ),
                float("nan"),
            ),
            ValueError,
            "finite",
        ),
    ),
)
def test_node_state_run_rejects_invalid_fused_state(
    fused_state: torch.Tensor,
    exception_type: type[Exception],
    message: str,
) -> None:
    fixture = _node_state_fixture(
        fused_state=fused_state
    )

    with pytest.raises(
        exception_type,
        match=message,
    ):
        NodeStatePipelineRun(
            source_inputs=fixture.source_inputs,
            urban_memory_run=fixture.urban_memory_run,
            hazard_queried_memory_run=(
                fixture.hazard_memory_run
            ),
            fusion_inputs=fixture.fusion_inputs,
            fusion_output=fixture.fusion_output,
        )


def test_node_state_run_does_not_compute_lineage_during_construction() -> None:
    def fail() -> str:
        raise AssertionError(
            "lineage computation was invoked"
        )

    fixture = _node_state_fixture()
    fixture.urban_memory_run.public_output.lineage_fingerprint = fail
    fixture.hazard_memory_run.public_output.lineage_fingerprint = fail

    run = NodeStatePipelineRun(
        source_inputs=fixture.source_inputs,
        urban_memory_run=fixture.urban_memory_run,
        hazard_queried_memory_run=(
            fixture.hazard_memory_run
        ),
        fusion_inputs=fixture.fusion_inputs,
        fusion_output=fixture.fusion_output,
    )

    assert run.final_node_state is fixture.fused_state


def test_node_state_run_is_frozen() -> None:
    run = _node_state_run()

    with pytest.raises(
        FrozenInstanceError
    ):
        run.run_name = "mutated"  # type: ignore[misc]


# =============================================================================
# MessagePassingPipelineRun
# =============================================================================


def test_disabled_message_passing_preserves_exact_fused_state() -> None:
    node_run = _node_state_run()

    run = MessagePassingPipelineRun(
        source_node_state_run=node_run,
        execution_path="disabled_passthrough",
        final_node_state=node_run.final_node_state,
    )

    assert run.execution_path is (
        MessagePassingExecutionPath
        .DISABLED_PASSTHROUGH
    )
    assert run.message_passing_enabled is False
    assert run.functional_inputs is None
    assert run.stack_run is None
    assert run.final_node_state is node_run.final_node_state
    assert run.node_count == NODE_COUNT
    assert run.output_dim == FUSED_DIM
    assert run.device == torch.device(
        "cpu"
    )
    assert run.dtype == torch.float32


def test_enabled_message_passing_preserves_exact_fmp_chain() -> None:
    fixture = _enabled_message_fixture()

    run = MessagePassingPipelineRun(
        source_node_state_run=(
            fixture.node_state_run
        ),
        execution_path="functional_stack",
        final_node_state=(
            fixture.final_node_state
        ),
        functional_inputs=(
            fixture.functional_inputs
        ),
        stack_run=fixture.stack_run,
    )

    assert run.execution_path is (
        MessagePassingExecutionPath
        .FUNCTIONAL_STACK
    )
    assert run.message_passing_enabled is True
    assert (
        run.functional_inputs
        is fixture.functional_inputs
    )
    assert run.stack_run is fixture.stack_run
    assert (
        run.final_node_state
        is fixture.stack_run.final_node_state
    )


@pytest.mark.parametrize(
    (
        "enabled",
        "expected_path",
        "expected_stack_lineage",
    ),
    (
        (
            False,
            "disabled_passthrough",
            None,
        ),
        (
            True,
            "functional_stack",
            "stack-lineage",
        ),
    ),
)
def test_message_passing_semantic_lineage_is_deterministic_and_tensor_free(
    enabled: bool,
    expected_path: str,
    expected_stack_lineage: str | None,
) -> None:
    run = (
        _enabled_message_run()
        if enabled
        else _disabled_message_run()
    )

    semantic = run.semantic_dict()

    assert semantic[
        "execution_path"
    ] == expected_path
    assert semantic[
        "stack_lineage_fingerprint"
    ] == expected_stack_lineage
    assert not _contains_tensor(
        semantic
    )
    assert len(
        run.lineage_fingerprint()
    ) == 64
    assert (
        run.lineage_fingerprint()
        == run.lineage_fingerprint()
    )


def test_message_passing_replace_revalidates() -> None:
    run = _disabled_message_run()

    replaced = run.replace(
        run_name="replacement-message-run"
    )

    assert replaced is not run
    assert (
        replaced.source_node_state_run
        is run.source_node_state_run
    )
    assert (
        replaced.final_node_state
        is run.final_node_state
    )


def test_message_passing_rejects_wrong_source_run_type() -> None:
    with pytest.raises(
        TypeError,
        match="NodeStatePipelineRun",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=object(),  # type: ignore[arg-type]
            execution_path="disabled_passthrough",
            final_node_state=torch.zeros(
                NODE_COUNT,
                FUSED_DIM,
            ),
        )


def test_message_passing_rejects_unknown_execution_path() -> None:
    node_run = _node_state_run()

    with pytest.raises(
        ValueError,
        match="Unknown message-passing execution path",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=node_run,
            execution_path="unknown",
            final_node_state=(
                node_run.final_node_state
            ),
        )


def test_disabled_path_rejects_functional_inputs() -> None:
    node_run = _node_state_run()

    with pytest.raises(
        ValueError,
        match="functional_inputs=None",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=node_run,
            execution_path="disabled_passthrough",
            final_node_state=(
                node_run.final_node_state
            ),
            functional_inputs=(
                _functional_inputs(
                    node_run
                )
            ),
        )


def test_disabled_path_rejects_stack_run() -> None:
    fixture = _enabled_message_fixture()

    with pytest.raises(
        ValueError,
        match="stack_run=None",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=(
                fixture.node_state_run
            ),
            execution_path="disabled_passthrough",
            final_node_state=(
                fixture.node_state_run
                .final_node_state
            ),
            stack_run=fixture.stack_run,
        )


def test_disabled_path_rejects_equal_but_copied_state() -> None:
    node_run = _node_state_run()

    with pytest.raises(
        ValueError,
        match="exact fused node-state tensor",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=node_run,
            execution_path="disabled_passthrough",
            final_node_state=(
                node_run
                .final_node_state
                .clone()
            ),
        )


def test_enabled_path_requires_functional_inputs_type() -> None:
    fixture = _enabled_message_fixture()

    with pytest.raises(
        TypeError,
        match="FunctionalMessagePassingInputs",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=(
                fixture.node_state_run
            ),
            execution_path="functional_stack",
            final_node_state=(
                fixture.final_node_state
            ),
            functional_inputs=object(),  # type: ignore[arg-type]
            stack_run=fixture.stack_run,
        )


def test_enabled_path_requires_stack_run_type() -> None:
    fixture = _enabled_message_fixture()

    with pytest.raises(
        TypeError,
        match="FunctionalMessagePassingStackRun",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=(
                fixture.node_state_run
            ),
            execution_path="functional_stack",
            final_node_state=(
                fixture.final_node_state
            ),
            functional_inputs=(
                fixture.functional_inputs
            ),
            stack_run=object(),  # type: ignore[arg-type]
        )


def test_enabled_path_requires_exact_source_graph() -> None:
    fixture = _enabled_message_fixture()
    wrong_inputs = _functional_inputs(
        fixture.node_state_run,
        source_graph=_graph(),
    )

    with pytest.raises(
        ValueError,
        match="exact source graph",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=(
                fixture.node_state_run
            ),
            execution_path="functional_stack",
            final_node_state=(
                fixture.final_node_state
            ),
            functional_inputs=wrong_inputs,
            stack_run=_stack_run(
                wrong_inputs,
                fixture.final_node_state,
            ),
        )


def test_enabled_path_requires_exact_fusion_output() -> None:
    fixture = _enabled_message_fixture()
    wrong_fusion_output = _fusion_output(
        source_inputs=(
            fixture
            .node_state_run
            .fusion_inputs
        ),
        fused_state=(
            fixture
            .node_state_run
            .final_node_state
            .clone()
        ),
    )
    wrong_inputs = _functional_inputs(
        fixture.node_state_run,
        node_state=wrong_fusion_output,
    )

    with pytest.raises(
        ValueError,
        match="exact fusion output",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=(
                fixture.node_state_run
            ),
            execution_path="functional_stack",
            final_node_state=(
                fixture.final_node_state
            ),
            functional_inputs=wrong_inputs,
            stack_run=_stack_run(
                wrong_inputs,
                fixture.final_node_state,
            ),
        )


def test_enabled_path_requires_stack_to_preserve_functional_inputs() -> None:
    fixture = _enabled_message_fixture()
    other_inputs = _functional_inputs(
        fixture.node_state_run
    )
    wrong_stack = _stack_run(
        fixture.functional_inputs,
        fixture.final_node_state,
        source_inputs=other_inputs,
    )

    with pytest.raises(
        ValueError,
        match="exact functional_inputs",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=(
                fixture.node_state_run
            ),
            execution_path="functional_stack",
            final_node_state=(
                fixture.final_node_state
            ),
            functional_inputs=(
                fixture.functional_inputs
            ),
            stack_run=wrong_stack,
        )


def test_enabled_path_requires_exact_stack_final_tensor() -> None:
    fixture = _enabled_message_fixture()

    with pytest.raises(
        ValueError,
        match="exact stack-run final tensor",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=(
                fixture.node_state_run
            ),
            execution_path="functional_stack",
            final_node_state=(
                fixture.final_node_state
                .clone()
            ),
            functional_inputs=(
                fixture.functional_inputs
            ),
            stack_run=fixture.stack_run,
        )


@pytest.mark.parametrize(
    (
        "final_state",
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
            torch.empty(
                NODE_COUNT,
                0,
            ),
            ValueError,
            "at least one feature",
        ),
        (
            torch.zeros(
                NODE_COUNT + 1,
                FUSED_DIM,
            ),
            ValueError,
            "rows",
        ),
        (
            torch.zeros(
                NODE_COUNT,
                FUSED_DIM,
                dtype=torch.long,
            ),
            ValueError,
            "floating-point",
        ),
        (
            torch.full(
                (
                    NODE_COUNT,
                    FUSED_DIM,
                ),
                float("inf"),
            ),
            ValueError,
            "finite",
        ),
    ),
)
def test_message_passing_rejects_invalid_final_state(
    final_state: torch.Tensor,
    exception_type: type[Exception],
    message: str,
) -> None:
    node_run = _node_state_run()

    with pytest.raises(
        exception_type,
        match=message,
    ):
        MessagePassingPipelineRun(
            source_node_state_run=node_run,
            execution_path="disabled_passthrough",
            final_node_state=final_state,
        )


def test_message_passing_rejects_dtype_change() -> None:
    node_run = _node_state_run()
    final_state = (
        node_run
        .final_node_state
        .to(
            dtype=torch.float64
        )
    )
    inputs = _functional_inputs(
        node_run
    )
    stack_run = _stack_run(
        inputs,
        final_state,
    )

    with pytest.raises(
        ValueError,
        match="share one dtype",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=node_run,
            execution_path="functional_stack",
            final_node_state=final_state,
            functional_inputs=inputs,
            stack_run=stack_run,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for a real device-mismatch contract test.",
)
def test_message_passing_rejects_device_change() -> None:
    node_run = _node_state_run()
    final_state = (
        node_run
        .final_node_state
        .to(
            "cuda"
        )
    )
    inputs = _functional_inputs(
        node_run
    )
    stack_run = _stack_run(
        inputs,
        final_state,
    )

    with pytest.raises(
        ValueError,
        match="share one device",
    ):
        MessagePassingPipelineRun(
            source_node_state_run=node_run,
            execution_path="functional_stack",
            final_node_state=final_state,
            functional_inputs=inputs,
            stack_run=stack_run,
        )


def test_message_passing_run_is_frozen() -> None:
    run = _disabled_message_run()

    with pytest.raises(
        FrozenInstanceError
    ):
        run.run_name = "mutated"  # type: ignore[misc]


# =============================================================================
# ReadoutRun
# =============================================================================


def test_readout_run_preserves_exact_source_and_prediction() -> None:
    message_run = _disabled_message_run()
    run = _readout_run(
        message_run=message_run
    )

    assert (
        run.source_message_passing_run
        is message_run
    )
    assert (
        run.source_node_state
        is message_run.final_node_state
    )
    assert (
        run.prediction_mean
        is run.public_output.prediction_mean
    )
    assert run.node_count == NODE_COUNT
    assert run.target_count == TARGET_COUNT
    assert run.device == torch.device(
        "cpu"
    )
    assert run.dtype == torch.float32


def test_readout_run_allows_parameter_free_readout_identity() -> None:
    run = _readout_run(
        readout_parameter_fingerprint=None
    )

    assert run.readout_parameter_fingerprint is None


def test_readout_semantic_fingerprint_is_deterministic_and_tensor_free() -> None:
    run = _readout_run()

    semantic = run.semantic_dict()

    assert semantic[
        "readout_architecture_fingerprint"
    ] == "readout-architecture"
    assert semantic[
        "readout_parameter_fingerprint"
    ] == "readout-parameters"
    assert semantic[
        "readout_lineage_fingerprint"
    ] == "readout-lineage"
    assert semantic[
        "prediction_contract"
    ] == {
        "shape": [
            NODE_COUNT,
            TARGET_COUNT,
        ],
        "dtype": "torch.float32",
    }
    assert semantic[
        "target_names"
    ] == list(
        TARGET_NAMES
    )
    assert not _contains_tensor(
        semantic
    )
    assert len(
        run.fingerprint()
    ) == 64
    assert run.fingerprint() == run.fingerprint()


def test_readout_replace_revalidates() -> None:
    run = _readout_run()

    replaced = run.replace(
        run_name="replacement-readout-run"
    )

    assert replaced is not run
    assert (
        replaced.source_message_passing_run
        is run.source_message_passing_run
    )
    assert replaced.public_output is run.public_output


def test_readout_rejects_wrong_message_run_type() -> None:
    with pytest.raises(
        TypeError,
        match="MessagePassingPipelineRun",
    ):
        ReadoutRun(
            source_message_passing_run=object(),  # type: ignore[arg-type]
            source_node_state=torch.zeros(
                NODE_COUNT,
                FUSED_DIM,
            ),
            public_output=_allocate(
                PredictionOutput,
                prediction_mean=torch.zeros(
                    NODE_COUNT,
                    TARGET_COUNT,
                ),
                alignment=SimpleNamespace(),
            ),
            readout_architecture_fingerprint="architecture",
            readout_parameter_fingerprint=None,
            readout_lineage_fingerprint="lineage",
        )


def test_readout_requires_exact_source_node_state() -> None:
    message_run = _disabled_message_run()

    with pytest.raises(
        ValueError,
        match="exact final node state",
    ):
        _readout_run(
            message_run=message_run,
            source_node_state=(
                message_run
                .final_node_state
                .clone()
            ),
        )


def test_readout_rejects_wrong_prediction_output_type() -> None:
    message_run = _disabled_message_run()

    with pytest.raises(
        TypeError,
        match="PredictionOutput",
    ):
        ReadoutRun(
            source_message_passing_run=message_run,
            source_node_state=(
                message_run.final_node_state
            ),
            public_output=object(),  # type: ignore[arg-type]
            readout_architecture_fingerprint="architecture",
            readout_parameter_fingerprint=None,
            readout_lineage_fingerprint="lineage",
        )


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
            torch.empty(
                NODE_COUNT,
                0,
            ),
            ValueError,
            "at least one feature",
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
def test_readout_rejects_invalid_prediction_matrix(
    prediction_mean: torch.Tensor,
    exception_type: type[Exception],
    message: str,
) -> None:
    message_run = _disabled_message_run()
    output = _prediction_output(
        source_graph=(
            message_run
            .source_node_state_run
            .source_inputs
            .source_graph
        ),
        prediction_mean=prediction_mean,
    )

    with pytest.raises(
        exception_type,
        match=message,
    ):
        _readout_run(
            message_run=message_run,
            prediction_mean=prediction_mean,
            public_output=output,
        )


def test_readout_rejects_prediction_dtype_change() -> None:
    message_run = _disabled_message_run()
    prediction_mean = torch.zeros(
        NODE_COUNT,
        TARGET_COUNT,
        dtype=torch.float64,
    )
    output = _prediction_output(
        source_graph=(
            message_run
            .source_node_state_run
            .source_inputs
            .source_graph
        ),
        prediction_mean=prediction_mean,
    )

    with pytest.raises(
        ValueError,
        match="share one dtype",
    ):
        _readout_run(
            message_run=message_run,
            prediction_mean=prediction_mean,
            public_output=output,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for a real device-mismatch contract test.",
)
def test_readout_rejects_prediction_device_change() -> None:
    message_run = _disabled_message_run()
    prediction_mean = torch.zeros(
        NODE_COUNT,
        TARGET_COUNT,
        device="cuda",
    )
    output = _prediction_output(
        source_graph=(
            message_run
            .source_node_state_run
            .source_inputs
            .source_graph
        ),
        prediction_mean=prediction_mean,
    )

    with pytest.raises(
        ValueError,
        match="share one device",
    ):
        _readout_run(
            message_run=message_run,
            prediction_mean=prediction_mean,
            public_output=output,
        )


@pytest.mark.parametrize(
    (
        "alignment_overrides",
        "message",
    ),
    (
        (
            {
                "external_node_ids": tuple(
                    reversed(
                        NODE_IDS
                    )
                )
            },
            "external_node_ids",
        ),
        (
            {
                "node_batch_index": torch.tensor(
                    [0, 1, 0, 1],
                    dtype=torch.long,
                )
            },
            "node_batch_index",
        ),
        (
            {
                "hazard_scope": "node"
            },
            "hazard_scope",
        ),
        (
            {
                "hazard_ids": HAZARD_IDS.clone()
                + 1
            },
            "hazard_ids",
        ),
        (
            {
                "target_names": (
                    "different_target",
                    "other_target",
                )
            },
            "target_names",
        ),
        (
            {
                "target_horizons": (
                    "different_horizon",
                    "other_horizon",
                )
            },
            "target_horizons",
        ),
    ),
)
def test_readout_rejects_prediction_alignment_mismatch(
    alignment_overrides: dict[str, Any],
    message: str,
) -> None:
    message_run = _disabled_message_run()
    source_graph = (
        message_run
        .source_node_state_run
        .source_inputs
        .source_graph
    )
    prediction_mean = torch.zeros(
        NODE_COUNT,
        TARGET_COUNT,
    )
    output = _prediction_output(
        source_graph=source_graph,
        prediction_mean=prediction_mean,
        **alignment_overrides,
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        _readout_run(
            message_run=message_run,
            prediction_mean=prediction_mean,
            public_output=output,
        )


def test_readout_does_not_impose_target_names_when_graph_declares_none() -> None:
    graph = _graph(
        target_names=(),
        target_horizons=(),
    )
    inputs = _complete_inputs(
        source_graph=graph
    )
    node_run = _node_state_run(
        source_inputs=inputs
    )
    message_run = _disabled_message_run(
        node_state_run=node_run
    )
    prediction_mean = torch.zeros(
        NODE_COUNT,
        TARGET_COUNT,
    )
    output = _prediction_output(
        source_graph=graph,
        prediction_mean=prediction_mean,
        target_names=(
            "readout_target_a",
            "readout_target_b",
        ),
        target_horizons=(
            "horizon_a",
            "horizon_b",
        ),
    )

    run = _readout_run(
        message_run=message_run,
        prediction_mean=prediction_mean,
        public_output=output,
    )

    assert (
        run.public_output.alignment.target_names
        == (
            "readout_target_a",
            "readout_target_b",
        )
    )


@pytest.mark.parametrize(
    (
        "field_name",
        "bad_value",
        "exception_type",
        "message",
    ),
    (
        (
            "readout_architecture_fingerprint",
            "",
            ValueError,
            "readout_architecture_fingerprint",
        ),
        (
            "readout_parameter_fingerprint",
            " ",
            ValueError,
            "readout_parameter_fingerprint",
        ),
        (
            "readout_lineage_fingerprint",
            "",
            ValueError,
            "readout_lineage_fingerprint",
        ),
        (
            "run_name",
            "",
            ValueError,
            "run_name",
        ),
        (
            "schema_version",
            "",
            ValueError,
            "schema_version",
        ),
    ),
)
def test_readout_rejects_empty_identity_strings(
    field_name: str,
    bad_value: object,
    exception_type: type[Exception],
    message: str,
) -> None:
    run = _readout_run()

    with pytest.raises(
        exception_type,
        match=message,
    ):
        run.replace(
            **{
                field_name: bad_value
            }
        )


def test_readout_run_is_frozen() -> None:
    run = _readout_run()

    with pytest.raises(
        FrozenInstanceError
    ):
        run.run_name = "mutated"  # type: ignore[misc]


# =============================================================================
# CompleteModelRun
# =============================================================================


@pytest.mark.parametrize(
    "message_passing_enabled",
    (
        False,
        True,
    ),
)
def test_complete_run_preserves_exact_stage_chain(
    message_passing_enabled: bool,
) -> None:
    run = _complete_run(
        message_passing_enabled=(
            message_passing_enabled
        )
    )

    assert (
        run.node_state_run.source_inputs
        is run.source_inputs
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
    assert (
        run.public_output
        is run.readout_run.public_output
    )
    assert (
        run.prediction_mean
        is run.public_output.prediction_mean
    )
    assert (
        run.final_node_state
        is run.message_passing_run.final_node_state
    )
    assert (
        run.message_passing_enabled
        is message_passing_enabled
    )
    assert run.node_count == NODE_COUNT
    assert run.target_count == TARGET_COUNT
    assert run.device == torch.device(
        "cpu"
    )
    assert run.dtype == torch.float32


@pytest.mark.parametrize(
    "message_passing_enabled",
    (
        False,
        True,
    ),
)
def test_complete_run_semantic_fingerprint_is_deterministic_and_tensor_free(
    message_passing_enabled: bool,
) -> None:
    run = _complete_run(
        message_passing_enabled=(
            message_passing_enabled
        )
    )

    semantic = run.semantic_dict()

    assert semantic[
        "stage_order"
    ] == list(
        COMPLETE_MODEL_STAGE_ORDER
    )
    assert semantic[
        "model_architecture_fingerprint"
    ] == "model-architecture"
    assert semantic[
        "model_parameter_fingerprint"
    ] == "model-parameters"
    assert semantic[
        "model_lineage_fingerprint"
    ] == "model-lineage"
    assert semantic[
        "message_passing_enabled"
    ] is message_passing_enabled
    assert semantic[
        "scientific_interpretation"
    ] == COMPLETE_MODEL_ASSEMBLY_SCIENTIFIC_INTERPRETATION
    assert not _contains_tensor(
        semantic
    )
    assert len(
        run.fingerprint()
    ) == 64
    assert run.fingerprint() == run.fingerprint()


def test_complete_run_replace_revalidates() -> None:
    run = _complete_run()

    replaced = run.replace(
        run_name="replacement-model-run"
    )

    assert replaced is not run
    assert replaced.source_inputs is run.source_inputs
    assert replaced.node_state_run is run.node_state_run
    assert (
        replaced.message_passing_run
        is run.message_passing_run
    )
    assert replaced.readout_run is run.readout_run
    assert replaced.public_output is run.public_output


@pytest.mark.parametrize(
    (
        "field_name",
        "message",
    ),
    (
        (
            "source_inputs",
            "CompleteModelInputs",
        ),
        (
            "node_state_run",
            "NodeStatePipelineRun",
        ),
        (
            "message_passing_run",
            "MessagePassingPipelineRun",
        ),
        (
            "readout_run",
            "ReadoutRun",
        ),
        (
            "public_output",
            "PredictionOutput",
        ),
    ),
)
def test_complete_run_rejects_wrong_runtime_types(
    field_name: str,
    message: str,
) -> None:
    run = _complete_run()
    kwargs = {
        "source_inputs": run.source_inputs,
        "node_state_run": run.node_state_run,
        "message_passing_run": (
            run.message_passing_run
        ),
        "readout_run": run.readout_run,
        "public_output": run.public_output,
        "model_architecture_fingerprint": (
            run.model_architecture_fingerprint
        ),
        "model_parameter_fingerprint": (
            run.model_parameter_fingerprint
        ),
        "model_lineage_fingerprint": (
            run.model_lineage_fingerprint
        ),
    }
    kwargs[field_name] = object()

    with pytest.raises(
        TypeError,
        match=message,
    ):
        CompleteModelRun(
            **kwargs
        )


def test_complete_run_requires_node_state_source_identity() -> None:
    run = _complete_run()
    replacement_inputs = _complete_inputs()

    with pytest.raises(
        ValueError,
        match="exact CompleteModelInputs",
    ):
        CompleteModelRun(
            source_inputs=replacement_inputs,
            node_state_run=run.node_state_run,
            message_passing_run=(
                run.message_passing_run
            ),
            readout_run=run.readout_run,
            public_output=run.public_output,
            model_architecture_fingerprint="architecture",
            model_parameter_fingerprint="parameters",
            model_lineage_fingerprint="lineage",
        )


def test_complete_run_requires_message_run_source_identity() -> None:
    run = _complete_run()
    replacement_node_run = _node_state_run(
        source_inputs=run.source_inputs
    )

    with pytest.raises(
        ValueError,
        match="exact node_state_run",
    ):
        CompleteModelRun(
            source_inputs=run.source_inputs,
            node_state_run=replacement_node_run,
            message_passing_run=(
                run.message_passing_run
            ),
            readout_run=run.readout_run,
            public_output=run.public_output,
            model_architecture_fingerprint="architecture",
            model_parameter_fingerprint="parameters",
            model_lineage_fingerprint="lineage",
        )


def test_complete_run_requires_readout_message_source_identity() -> None:
    run = _complete_run()
    replacement_message_run = (
        _disabled_message_run(
            node_state_run=run.node_state_run
        )
    )

    with pytest.raises(
        ValueError,
        match="exact message_passing_run",
    ):
        CompleteModelRun(
            source_inputs=run.source_inputs,
            node_state_run=run.node_state_run,
            message_passing_run=replacement_message_run,
            readout_run=run.readout_run,
            public_output=run.public_output,
            model_architecture_fingerprint="architecture",
            model_parameter_fingerprint="parameters",
            model_lineage_fingerprint="lineage",
        )


def test_complete_run_requires_exact_public_prediction() -> None:
    run = _complete_run()
    source_graph = run.source_inputs.source_graph
    replacement_output = _prediction_output(
        source_graph=source_graph,
        prediction_mean=(
            run.prediction_mean.clone()
        ),
    )

    with pytest.raises(
        ValueError,
        match="exact PredictionOutput",
    ):
        CompleteModelRun(
            source_inputs=run.source_inputs,
            node_state_run=run.node_state_run,
            message_passing_run=(
                run.message_passing_run
            ),
            readout_run=run.readout_run,
            public_output=replacement_output,
            model_architecture_fingerprint="architecture",
            model_parameter_fingerprint="parameters",
            model_lineage_fingerprint="lineage",
        )


@pytest.mark.parametrize(
    (
        "field_name",
        "message",
    ),
    (
        (
            "model_architecture_fingerprint",
            "model_architecture_fingerprint",
        ),
        (
            "model_parameter_fingerprint",
            "model_parameter_fingerprint",
        ),
        (
            "model_lineage_fingerprint",
            "model_lineage_fingerprint",
        ),
        (
            "run_name",
            "run_name",
        ),
        (
            "schema_version",
            "schema_version",
        ),
    ),
)
def test_complete_run_rejects_empty_identity_strings(
    field_name: str,
    message: str,
) -> None:
    run = _complete_run()

    with pytest.raises(
        ValueError,
        match=message,
    ):
        run.replace(
            **{
                field_name: ""
            }
        )


def test_complete_run_does_not_execute_numerical_stages() -> None:
    run = _complete_run()

    assert run.public_output is run.readout_run.public_output
    assert run.final_node_state is (
        run.message_passing_run.final_node_state
    )


def test_complete_run_is_frozen() -> None:
    run = _complete_run()

    with pytest.raises(
        FrozenInstanceError
    ):
        run.run_name = "mutated"  # type: ignore[misc]
