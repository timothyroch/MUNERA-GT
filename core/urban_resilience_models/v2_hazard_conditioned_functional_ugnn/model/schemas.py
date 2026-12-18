
"""
Immutable orchestration schemas for Phase 12 complete model assembly.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                schemas.py

Purpose
-------
This module defines the typed contracts used to compose the already validated
V2 subsystems:

    UrbanGraphBatch
        + HistoricalSequenceInputs
        + HazardQueryEncoding
        + compiled relation metadata
        -> node-state pipeline
        -> optional functional message passing
        -> readout
        -> PredictionOutput

The schemas preserve complete upstream objects and exact execution identities.
They do not execute encoders, fusion, message passing, readout, diagnostics, or
loss computation.

Validation boundary
-------------------
This module validates:

- exact runtime types;
- completed-run object identity;
- stage-chain continuity;
- node-row, device, and floating-dtype continuity for completed runs;
- enabled versus disabled message-passing representation;
- prediction alignment with the originating packed graph;
- non-empty schema, architecture, parameter, and lineage identities.

Detailed raw-input compatibility belongs to ``model.input_validation``.
Numerical behavior belongs to the owning implementation modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from enum import StrEnum
from hashlib import sha256
import json
from typing import Any, Final, Mapping, Self

import torch

from ..functional_message_passing.schemas import (
    FunctionalMessagePassingInputs,
    RelationFamilyAlignment,
)
from ..functional_message_passing.stack.schemas import (
    FunctionalMessagePassingStackRun,
)
from ..fusion.schemas import (
    NodeStateComponent,
    NodeStateFusionInputs,
    NodeStateFusionOutput,
)
from ..hazard.hazard_query_encoder import (
    HazardQueryEncoding,
)
from ..memory.hazard_queried_memory.schemas import (
    HazardQueriedMemoryRun,
)
from ..memory.schemas.history_inputs import (
    HistoricalSequenceInputs,
)
from ..memory.urban_memory_encoder.output_assembly import (
    UrbanMemoryAssemblyRun,
)
from ..relations.hazard_relation_priors import (
    CompiledHazardRelationPriors,
)
from ..relations.relation_registry import (
    CompiledRelationRegistry,
)
from ..schemas import (
    PredictionOutput,
    UrbanGraphBatch,
)


# =============================================================================
# Schema identity and frozen interpretation
# =============================================================================


MODEL_SCHEMAS_VERSION: Final[str] = "0.1"

COMPLETE_MODEL_INPUTS_SCHEMA_VERSION: Final[str] = "0.1"
NODE_STATE_PIPELINE_RUN_SCHEMA_VERSION: Final[str] = "0.1"
MESSAGE_PASSING_PIPELINE_RUN_SCHEMA_VERSION: Final[str] = "0.1"
READOUT_RUN_SCHEMA_VERSION: Final[str] = "0.1"
COMPLETE_MODEL_RUN_SCHEMA_VERSION: Final[str] = "0.1"

COMPLETE_MODEL_ASSEMBLY_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "composed_predictive_model_representation_not_causal_effect_or_calibrated_"
    "uncertainty"
)

COMPLETE_MODEL_STAGE_ORDER: Final[tuple[str, ...]] = (
    "input_validation",
    "urban_memory",
    "hazard_queried_memory",
    "node_state_fusion",
    "optional_functional_message_passing",
    "readout",
)


# =============================================================================
# Controlled execution vocabulary
# =============================================================================


class MessagePassingExecutionPath(StrEnum):
    """Route used between node-state fusion and readout."""

    DISABLED_PASSTHROUGH = "disabled_passthrough"
    FUNCTIONAL_STACK = "functional_stack"


CANONICAL_MESSAGE_PASSING_EXECUTION_PATHS: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in MessagePassingExecutionPath
)


# =============================================================================
# Generic helpers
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
            f"{name} must be a non-empty string."
        )


def _require_optional_nonempty_string(
    name: str,
    value: str | None,
) -> None:
    if value is None:
        return

    _require_nonempty_string(
        name,
        value,
    )


def _require_float_matrix(
    name: str,
    value: torch.Tensor,
    *,
    expected_rows: int | None = None,
) -> None:
    if not isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{name} must be a tensor."
        )

    if value.ndim != 2:
        raise ValueError(
            f"{name} must have shape [items, feature_dim]."
        )

    if int(value.shape[1]) <= 0:
        raise ValueError(
            f"{name} must contain at least one feature."
        )

    if (
        expected_rows is not None
        and int(value.shape[0]) != expected_rows
    ):
        raise ValueError(
            f"{name} must contain {expected_rows} rows; "
            f"observed {int(value.shape[0])}."
        )

    if not value.dtype.is_floating_point:
        raise ValueError(
            f"{name} must use a floating-point dtype."
        )

    if not bool(
        torch.isfinite(
            value
        ).all().item()
    ):
        raise ValueError(
            f"{name} must contain only finite values."
        )


def _require_same_device_and_dtype(
    *,
    first_name: str,
    first: torch.Tensor,
    second_name: str,
    second: torch.Tensor,
) -> None:
    if first.device != second.device:
        raise ValueError(
            f"{first_name} and {second_name} must share one device."
        )

    if first.dtype != second.dtype:
        raise ValueError(
            f"{first_name} and {second_name} must share one dtype."
        )


def _normalize_message_passing_execution_path(
    value: MessagePassingExecutionPath | str,
) -> MessagePassingExecutionPath:
    if isinstance(
        value,
        MessagePassingExecutionPath,
    ):
        return value

    try:
        return MessagePassingExecutionPath(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Unknown message-passing execution path "
            f"{value!r}; expected one of "
            f"{CANONICAL_MESSAGE_PASSING_EXECUTION_PATHS}."
        ) from error


def _canonical_json(
    payload: Mapping[str, Any],
) -> str:
    return json.dumps(
        payload,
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


def _tensor_contract_dict(
    value: torch.Tensor,
) -> dict[str, Any]:
    return {
        "shape": list(
            value.shape
        ),
        "dtype": str(
            value.dtype
        ),
    }


def _current_node_representation(
    source_graph: UrbanGraphBatch,
) -> torch.Tensor | None:
    if source_graph.node_state is not None:
        return source_graph.node_state

    if source_graph.node_features is not None:
        return source_graph.node_features

    return None


# =============================================================================
# Complete model inputs
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class CompleteModelInputs:
    """
    Typed Phase 12 input bundle.

    Cross-subsystem row ordering, graph membership, dtype, device, and relation
    compatibility are validated by ``model.input_validation``. This schema
    preserves the exact source objects without performing model computation.
    """

    source_graph: UrbanGraphBatch
    source_history: HistoricalSequenceInputs
    source_hazard_query: HazardQueryEncoding
    compiled_relation_registry: CompiledRelationRegistry

    relation_family_alignment: (
        RelationFamilyAlignment
        | None
    ) = None

    compiled_relation_priors: (
        CompiledHazardRelationPriors
        | None
    ) = None

    input_name: str = "complete_model_inputs"

    schema_version: str = (
        COMPLETE_MODEL_INPUTS_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.source_graph,
            UrbanGraphBatch,
        ):
            raise TypeError(
                "source_graph must be an UrbanGraphBatch."
            )

        if not isinstance(
            self.source_history,
            HistoricalSequenceInputs,
        ):
            raise TypeError(
                "source_history must be a HistoricalSequenceInputs."
            )

        if not isinstance(
            self.source_hazard_query,
            HazardQueryEncoding,
        ):
            raise TypeError(
                "source_hazard_query must be a HazardQueryEncoding."
            )

        if not isinstance(
            self.compiled_relation_registry,
            CompiledRelationRegistry,
        ):
            raise TypeError(
                "compiled_relation_registry must be a "
                "CompiledRelationRegistry."
            )

        if (
            self.relation_family_alignment is not None
            and not isinstance(
                self.relation_family_alignment,
                RelationFamilyAlignment,
            )
        ):
            raise TypeError(
                "relation_family_alignment must be a "
                "RelationFamilyAlignment or None."
            )

        if (
            self.compiled_relation_priors is not None
            and not isinstance(
                self.compiled_relation_priors,
                CompiledHazardRelationPriors,
            )
        ):
            raise TypeError(
                "compiled_relation_priors must be a "
                "CompiledHazardRelationPriors or None."
            )

        _require_nonempty_string(
            "input_name",
            self.input_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    @property
    def node_count(
        self,
    ) -> int:
        return self.source_graph.num_nodes

    @property
    def graph_count(
        self,
    ) -> int:
        return self.source_graph.batch_size

    @property
    def edge_count(
        self,
    ) -> int:
        return self.source_graph.num_edges

    @property
    def device(
        self,
    ) -> torch.device:
        return self.source_graph.node_batch_index.device

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "input_name": self.input_name,
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "edge_count": self.edge_count,
            "history_alignment_fingerprint": (
                self
                .source_history
                .alignment_fingerprint()
            ),
            "hazard_query_lineage_fingerprint": (
                self
                .source_hazard_query
                .lineage_fingerprint
            ),
            "compiled_relation_registry_fingerprint": (
                self
                .compiled_relation_registry
                .fingerprint()
            ),
            "relation_family_alignment_fingerprint": (
                self
                .relation_family_alignment
                .fingerprint()
                if self.relation_family_alignment
                is not None
                else None
            ),
            "compiled_relation_priors_present": (
                self.compiled_relation_priors
                is not None
            ),
            "compiled_relation_prior_source_registry_fingerprint": (
                self
                .compiled_relation_priors
                .source_compiled_relation_fingerprint
                if self.compiled_relation_priors
                is not None
                else None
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
# Node-state pipeline run
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class NodeStatePipelineRun:
    """
    Completed current-state, memory, hazard-memory, and fusion execution.

    The run preserves the exact completed Phase 9 and Phase 11 objects and the
    exact fusion inputs/output. It does not rerun any stage.
    """

    source_inputs: CompleteModelInputs

    urban_memory_run: UrbanMemoryAssemblyRun
    hazard_queried_memory_run: HazardQueriedMemoryRun

    fusion_inputs: NodeStateFusionInputs
    fusion_output: NodeStateFusionOutput

    run_name: str = "node_state_pipeline_run"

    schema_version: str = (
        NODE_STATE_PIPELINE_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.source_inputs,
            CompleteModelInputs,
        ):
            raise TypeError(
                "source_inputs must be CompleteModelInputs."
            )

        if not isinstance(
            self.urban_memory_run,
            UrbanMemoryAssemblyRun,
        ):
            raise TypeError(
                "urban_memory_run must be an "
                "UrbanMemoryAssemblyRun."
            )

        if not isinstance(
            self.hazard_queried_memory_run,
            HazardQueriedMemoryRun,
        ):
            raise TypeError(
                "hazard_queried_memory_run must be a "
                "HazardQueriedMemoryRun."
            )

        if not isinstance(
            self.fusion_inputs,
            NodeStateFusionInputs,
        ):
            raise TypeError(
                "fusion_inputs must be NodeStateFusionInputs."
            )

        if not isinstance(
            self.fusion_output,
            NodeStateFusionOutput,
        ):
            raise TypeError(
                "fusion_output must be NodeStateFusionOutput."
            )

        if (
            self
            .hazard_queried_memory_run
            .source_urban_memory
            is not self
            .urban_memory_run
            .public_output
        ):
            raise ValueError(
                "hazard_queried_memory_run must consume the exact "
                "UrbanMemory produced by urban_memory_run."
            )

        if (
            self
            .hazard_queried_memory_run
            .source_hazard_query
            is not self
            .source_inputs
            .source_hazard_query
        ):
            raise ValueError(
                "hazard_queried_memory_run must preserve the exact "
                "source_hazard_query from source_inputs."
            )

        if (
            self.fusion_output.source_inputs
            is not self.fusion_inputs
        ):
            raise ValueError(
                "fusion_output must preserve the exact fusion_inputs."
            )

        source_graph = (
            self.source_inputs.source_graph
        )
        alignment = self.fusion_inputs.alignment

        if alignment.item_count != source_graph.num_nodes:
            raise ValueError(
                "fusion alignment row count differs from source_graph."
            )

        if alignment.item_ids != (
            source_graph.external_node_ids
        ):
            raise ValueError(
                "fusion alignment item_ids differ from "
                "source_graph.external_node_ids."
            )

        if alignment.node_batch_index is None:
            raise ValueError(
                "Phase 12 fusion alignment must preserve "
                "node_batch_index."
            )

        if not torch.equal(
            alignment.node_batch_index,
            source_graph.node_batch_index,
        ):
            raise ValueError(
                "fusion alignment node_batch_index differs from "
                "source_graph.node_batch_index."
            )

        if alignment.graph_count != (
            source_graph.batch_size
        ):
            raise ValueError(
                "fusion alignment graph_count differs from "
                "source_graph batch size."
            )

        current_state = _current_node_representation(
            source_graph
        )

        if current_state is not None:
            if self.fusion_inputs.static_state is None:
                raise ValueError(
                    "fusion_inputs must preserve the current node "
                    "representation as static_state."
                )

            if (
                self
                .fusion_inputs
                .static_state
                .values
                is not current_state
            ):
                raise ValueError(
                    "fusion_inputs.static_state.values must be the exact "
                    "current node-representation tensor."
                )

        generic_memory = (
            self
            .urban_memory_run
            .public_output
            .generic_pooled_memory
        )
        supplied_memory = (
            self.fusion_inputs.memory_state
        )

        if generic_memory is None:
            if supplied_memory is not None:
                raise ValueError(
                    "fusion_inputs.memory_state must be None when "
                    "UrbanMemory has no generic pooled memory."
                )
        else:
            if not isinstance(
                supplied_memory,
                NodeStateComponent,
            ):
                raise TypeError(
                    "Phase 12 generic memory must enter fusion as a "
                    "NodeStateComponent."
                )

            if supplied_memory.values is not generic_memory:
                raise ValueError(
                    "fusion_inputs.memory_state.values must preserve the "
                    "exact UrbanMemory generic_pooled_memory tensor."
                )

        hazard_memory = (
            self
            .hazard_queried_memory_run
            .final_memory
        )
        supplied_hazard_memory = (
            self
            .fusion_inputs
            .hazard_memory_state
        )

        if supplied_hazard_memory is None:
            raise ValueError(
                "fusion_inputs must preserve Phase 11 final memory as "
                "hazard_memory_state."
            )

        if (
            supplied_hazard_memory.values
            is not hazard_memory
        ):
            raise ValueError(
                "fusion_inputs.hazard_memory_state.values must preserve "
                "the exact Phase 11 final-memory tensor."
            )

        if (
            self.fusion_inputs.hazard_context
            is not self.source_inputs.source_hazard_query
        ):
            raise ValueError(
                "fusion_inputs.hazard_context must preserve the exact "
                "source hazard query."
            )

        _require_float_matrix(
            "fusion_output.fused_state",
            self.fusion_output.fused_state,
            expected_rows=source_graph.num_nodes,
        )

        _require_nonempty_string(
            "run_name",
            self.run_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    @property
    def final_node_state(
        self,
    ) -> torch.Tensor:
        return self.fusion_output.fused_state

    @property
    def node_count(
        self,
    ) -> int:
        return self.fusion_output.item_count

    @property
    def output_dim(
        self,
    ) -> int:
        return self.fusion_output.output_dim

    @property
    def device(
        self,
    ) -> torch.device:
        return self.final_node_state.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.final_node_state.dtype

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "source_inputs_fingerprint": (
                self.source_inputs.fingerprint()
            ),
            "urban_memory_lineage_fingerprint": (
                self
                .urban_memory_run
                .public_output
                .lineage_fingerprint()
            ),
            "hazard_memory_lineage_fingerprint": (
                self
                .hazard_queried_memory_run
                .public_output
                .lineage_fingerprint()
            ),
            "fusion_inputs_lineage_fingerprint": (
                self
                .fusion_inputs
                .lineage_fingerprint()
            ),
            "fusion_output_lineage_fingerprint": (
                self
                .fusion_output
                .lineage_fingerprint
            ),
            "final_node_state_contract": (
                _tensor_contract_dict(
                    self.final_node_state
                )
            ),
        }

    def lineage_fingerprint(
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
# Message-passing pipeline run
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class MessagePassingPipelineRun:
    """
    Completed optional message-passing execution.

    Disabled execution retains the exact fused node-state tensor. Enabled
    execution retains the exact ``FunctionalMessagePassingInputs`` and complete
    ``FunctionalMessagePassingStackRun``.
    """

    source_node_state_run: NodeStatePipelineRun
    execution_path: (
        MessagePassingExecutionPath
        | str
    )

    final_node_state: torch.Tensor

    functional_inputs: (
        FunctionalMessagePassingInputs
        | None
    ) = None

    stack_run: (
        FunctionalMessagePassingStackRun
        | None
    ) = None

    run_name: str = (
        "message_passing_pipeline_run"
    )

    schema_version: str = (
        MESSAGE_PASSING_PIPELINE_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.source_node_state_run,
            NodeStatePipelineRun,
        ):
            raise TypeError(
                "source_node_state_run must be a "
                "NodeStatePipelineRun."
            )

        execution_path = (
            _normalize_message_passing_execution_path(
                self.execution_path
            )
        )

        _require_float_matrix(
            "final_node_state",
            self.final_node_state,
            expected_rows=(
                self
                .source_node_state_run
                .node_count
            ),
        )

        if (
            execution_path
            == MessagePassingExecutionPath
            .DISABLED_PASSTHROUGH
        ):
            if self.functional_inputs is not None:
                raise ValueError(
                    "disabled_passthrough requires "
                    "functional_inputs=None."
                )

            if self.stack_run is not None:
                raise ValueError(
                    "disabled_passthrough requires stack_run=None."
                )

            if (
                self.final_node_state
                is not self
                .source_node_state_run
                .final_node_state
            ):
                raise ValueError(
                    "disabled_passthrough must preserve the exact fused "
                    "node-state tensor."
                )

        else:
            if not isinstance(
                self.functional_inputs,
                FunctionalMessagePassingInputs,
            ):
                raise TypeError(
                    "functional_stack requires "
                    "FunctionalMessagePassingInputs."
                )

            if not isinstance(
                self.stack_run,
                FunctionalMessagePassingStackRun,
            ):
                raise TypeError(
                    "functional_stack requires a "
                    "FunctionalMessagePassingStackRun."
                )

            if (
                self.functional_inputs.source_graph
                is not self
                .source_node_state_run
                .source_inputs
                .source_graph
            ):
                raise ValueError(
                    "functional_inputs must preserve the exact source graph."
                )

            if (
                self.functional_inputs.node_state
                is not self
                .source_node_state_run
                .fusion_output
            ):
                raise ValueError(
                    "functional_inputs.node_state must preserve the exact "
                    "fusion output."
                )

            if (
                self.stack_run.source_inputs
                is not self.functional_inputs
            ):
                raise ValueError(
                    "stack_run must preserve the exact "
                    "functional_inputs."
                )

            if (
                self.final_node_state
                is not self.stack_run.final_node_state
            ):
                raise ValueError(
                    "final_node_state must preserve the exact stack-run "
                    "final tensor."
                )

        _require_same_device_and_dtype(
            first_name=(
                "source_node_state_run.final_node_state"
            ),
            first=(
                self
                .source_node_state_run
                .final_node_state
            ),
            second_name="final_node_state",
            second=self.final_node_state,
        )

        _require_nonempty_string(
            "run_name",
            self.run_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        object.__setattr__(
            self,
            "execution_path",
            execution_path,
        )

    @property
    def message_passing_enabled(
        self,
    ) -> bool:
        return (
            self.execution_path
            == MessagePassingExecutionPath
            .FUNCTIONAL_STACK
        )

    @property
    def node_count(
        self,
    ) -> int:
        return int(
            self.final_node_state.shape[0]
        )

    @property
    def output_dim(
        self,
    ) -> int:
        return int(
            self.final_node_state.shape[1]
        )

    @property
    def device(
        self,
    ) -> torch.device:
        return self.final_node_state.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.final_node_state.dtype

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "execution_path": (
                self.execution_path.value
            ),
            "source_node_state_lineage_fingerprint": (
                self
                .source_node_state_run
                .lineage_fingerprint()
            ),
            "functional_inputs_lineage_fingerprint": (
                self
                .functional_inputs
                .lineage_fingerprint()
                if self.functional_inputs
                is not None
                else None
            ),
            "stack_lineage_fingerprint": (
                self
                .stack_run
                .public_output
                .lineage_fingerprint
                if self.stack_run
                is not None
                else None
            ),
            "final_node_state_contract": (
                _tensor_contract_dict(
                    self.final_node_state
                )
            ),
        }

    def lineage_fingerprint(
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
# Readout run
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class ReadoutRun:
    """
    Completed node-level readout execution.

    ``source_node_state`` is retained explicitly so the readout input cannot be
    detached from the completed message-passing route.
    """

    source_message_passing_run: (
        MessagePassingPipelineRun
    )

    source_node_state: torch.Tensor
    public_output: PredictionOutput

    readout_architecture_fingerprint: str
    readout_parameter_fingerprint: str | None
    readout_lineage_fingerprint: str

    run_name: str = "readout_run"

    schema_version: str = (
        READOUT_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.source_message_passing_run,
            MessagePassingPipelineRun,
        ):
            raise TypeError(
                "source_message_passing_run must be a "
                "MessagePassingPipelineRun."
            )

        _require_float_matrix(
            "source_node_state",
            self.source_node_state,
            expected_rows=(
                self
                .source_message_passing_run
                .node_count
            ),
        )

        if (
            self.source_node_state
            is not self
            .source_message_passing_run
            .final_node_state
        ):
            raise ValueError(
                "source_node_state must preserve the exact final node "
                "state from source_message_passing_run."
            )

        if not isinstance(
            self.public_output,
            PredictionOutput,
        ):
            raise TypeError(
                "public_output must be a PredictionOutput."
            )

        predictions = (
            self.public_output.prediction_mean
        )

        _require_float_matrix(
            "public_output.prediction_mean",
            predictions,
            expected_rows=(
                self
                .source_message_passing_run
                .node_count
            ),
        )

        _require_same_device_and_dtype(
            first_name="source_node_state",
            first=self.source_node_state,
            second_name=(
                "public_output.prediction_mean"
            ),
            second=predictions,
        )

        source_graph = (
            self
            .source_message_passing_run
            .source_node_state_run
            .source_inputs
            .source_graph
        )
        alignment = self.public_output.alignment

        if alignment.external_node_ids != (
            source_graph.external_node_ids
        ):
            raise ValueError(
                "Prediction alignment external_node_ids differ from "
                "the source graph."
            )

        if not torch.equal(
            alignment.node_batch_index,
            source_graph.node_batch_index,
        ):
            raise ValueError(
                "Prediction alignment node_batch_index differs from "
                "the source graph."
            )

        if alignment.hazard_scope != (
            source_graph.hazard_scope
        ):
            raise ValueError(
                "Prediction alignment hazard_scope differs from "
                "the source graph."
            )

        if not torch.equal(
            alignment.hazard_ids,
            source_graph.hazard_ids,
        ):
            raise ValueError(
                "Prediction alignment hazard_ids differ from "
                "the source graph."
            )

        if source_graph.target_names:
            if alignment.target_names != (
                source_graph.target_names
            ):
                raise ValueError(
                    "Prediction alignment target_names differ from "
                    "the source graph."
                )

            if alignment.target_horizons != (
                source_graph.target_horizons
            ):
                raise ValueError(
                    "Prediction alignment target_horizons differ from "
                    "the source graph."
                )

        _require_nonempty_string(
            "readout_architecture_fingerprint",
            self.readout_architecture_fingerprint,
        )
        _require_optional_nonempty_string(
            "readout_parameter_fingerprint",
            self.readout_parameter_fingerprint,
        )
        _require_nonempty_string(
            "readout_lineage_fingerprint",
            self.readout_lineage_fingerprint,
        )
        _require_nonempty_string(
            "run_name",
            self.run_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    @property
    def prediction_mean(
        self,
    ) -> torch.Tensor:
        return self.public_output.prediction_mean

    @property
    def node_count(
        self,
    ) -> int:
        return int(
            self.prediction_mean.shape[0]
        )

    @property
    def target_count(
        self,
    ) -> int:
        return int(
            self.prediction_mean.shape[1]
        )

    @property
    def device(
        self,
    ) -> torch.device:
        return self.prediction_mean.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.prediction_mean.dtype

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "source_message_passing_lineage_fingerprint": (
                self
                .source_message_passing_run
                .lineage_fingerprint()
            ),
            "readout_architecture_fingerprint": (
                self.readout_architecture_fingerprint
            ),
            "readout_parameter_fingerprint": (
                self.readout_parameter_fingerprint
            ),
            "readout_lineage_fingerprint": (
                self.readout_lineage_fingerprint
            ),
            "prediction_contract": (
                _tensor_contract_dict(
                    self.prediction_mean
                )
            ),
            "target_names": list(
                self
                .public_output
                .alignment
                .target_names
            ),
            "target_horizons": list(
                self
                .public_output
                .alignment
                .target_horizons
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
# Complete model run
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class CompleteModelRun:
    """
    Complete Phase 12 execution chain.

    The public prediction object and every completed upstream run are retained by
    exact identity. Construction performs no numerical work.
    """

    source_inputs: CompleteModelInputs

    node_state_run: NodeStatePipelineRun
    message_passing_run: MessagePassingPipelineRun
    readout_run: ReadoutRun

    public_output: PredictionOutput

    model_architecture_fingerprint: str
    model_parameter_fingerprint: str
    model_lineage_fingerprint: str

    run_name: str = "complete_model_run"

    schema_version: str = (
        COMPLETE_MODEL_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.source_inputs,
            CompleteModelInputs,
        ):
            raise TypeError(
                "source_inputs must be CompleteModelInputs."
            )

        if not isinstance(
            self.node_state_run,
            NodeStatePipelineRun,
        ):
            raise TypeError(
                "node_state_run must be a NodeStatePipelineRun."
            )

        if not isinstance(
            self.message_passing_run,
            MessagePassingPipelineRun,
        ):
            raise TypeError(
                "message_passing_run must be a "
                "MessagePassingPipelineRun."
            )

        if not isinstance(
            self.readout_run,
            ReadoutRun,
        ):
            raise TypeError(
                "readout_run must be a ReadoutRun."
            )

        if not isinstance(
            self.public_output,
            PredictionOutput,
        ):
            raise TypeError(
                "public_output must be a PredictionOutput."
            )

        if (
            self.node_state_run.source_inputs
            is not self.source_inputs
        ):
            raise ValueError(
                "node_state_run must preserve the exact "
                "CompleteModelInputs."
            )

        if (
            self
            .message_passing_run
            .source_node_state_run
            is not self.node_state_run
        ):
            raise ValueError(
                "message_passing_run must preserve the exact "
                "node_state_run."
            )

        if (
            self
            .readout_run
            .source_message_passing_run
            is not self.message_passing_run
        ):
            raise ValueError(
                "readout_run must preserve the exact "
                "message_passing_run."
            )

        if (
            self.readout_run.public_output
            is not self.public_output
        ):
            raise ValueError(
                "public_output must be the exact PredictionOutput "
                "retained by readout_run."
            )

        _require_nonempty_string(
            "model_architecture_fingerprint",
            self.model_architecture_fingerprint,
        )
        _require_nonempty_string(
            "model_parameter_fingerprint",
            self.model_parameter_fingerprint,
        )
        _require_nonempty_string(
            "model_lineage_fingerprint",
            self.model_lineage_fingerprint,
        )
        _require_nonempty_string(
            "run_name",
            self.run_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    @property
    def prediction_mean(
        self,
    ) -> torch.Tensor:
        return self.public_output.prediction_mean

    @property
    def final_node_state(
        self,
    ) -> torch.Tensor:
        return (
            self
            .message_passing_run
            .final_node_state
        )

    @property
    def node_count(
        self,
    ) -> int:
        return int(
            self.prediction_mean.shape[0]
        )

    @property
    def target_count(
        self,
    ) -> int:
        return int(
            self.prediction_mean.shape[1]
        )

    @property
    def device(
        self,
    ) -> torch.device:
        return self.prediction_mean.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.prediction_mean.dtype

    @property
    def message_passing_enabled(
        self,
    ) -> bool:
        return (
            self
            .message_passing_run
            .message_passing_enabled
        )

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "stage_order": list(
                COMPLETE_MODEL_STAGE_ORDER
            ),
            "source_inputs_fingerprint": (
                self.source_inputs.fingerprint()
            ),
            "node_state_lineage_fingerprint": (
                self
                .node_state_run
                .lineage_fingerprint()
            ),
            "message_passing_lineage_fingerprint": (
                self
                .message_passing_run
                .lineage_fingerprint()
            ),
            "readout_run_fingerprint": (
                self.readout_run.fingerprint()
            ),
            "model_architecture_fingerprint": (
                self.model_architecture_fingerprint
            ),
            "model_parameter_fingerprint": (
                self.model_parameter_fingerprint
            ),
            "model_lineage_fingerprint": (
                self.model_lineage_fingerprint
            ),
            "message_passing_enabled": (
                self.message_passing_enabled
            ),
            "prediction_contract": (
                _tensor_contract_dict(
                    self.prediction_mean
                )
            ),
            "scientific_interpretation": (
                COMPLETE_MODEL_ASSEMBLY_SCIENTIFIC_INTERPRETATION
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
# Compact aliases and public API
# =============================================================================


ModelInputs = CompleteModelInputs
ModelRun = CompleteModelRun


__all__ = (
    # Identity and policies.
    "MODEL_SCHEMAS_VERSION",
    "COMPLETE_MODEL_INPUTS_SCHEMA_VERSION",
    "NODE_STATE_PIPELINE_RUN_SCHEMA_VERSION",
    "MESSAGE_PASSING_PIPELINE_RUN_SCHEMA_VERSION",
    "READOUT_RUN_SCHEMA_VERSION",
    "COMPLETE_MODEL_RUN_SCHEMA_VERSION",
    "COMPLETE_MODEL_ASSEMBLY_SCIENTIFIC_INTERPRETATION",
    "COMPLETE_MODEL_STAGE_ORDER",
    "MessagePassingExecutionPath",
    "CANONICAL_MESSAGE_PASSING_EXECUTION_PATHS",
    # Schemas.
    "CompleteModelInputs",
    "ModelInputs",
    "NodeStatePipelineRun",
    "MessagePassingPipelineRun",
    "ReadoutRun",
    "CompleteModelRun",
    "ModelRun",
)
