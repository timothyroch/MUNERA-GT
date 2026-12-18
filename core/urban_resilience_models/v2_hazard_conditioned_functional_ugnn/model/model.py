"""
Complete Phase 12 hazard-conditioned functional urban GNN.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                model.py

Execution
---------
The module composes the validated Phase 12 boundaries in one exact order:

    CompleteModelInputs
        -> NodeStatePipeline
        -> MessagePassingPipeline
        -> NodeRegressionReadout
        -> PredictionOutput

Rich execution returns:

    CompleteModelRun(
        source_inputs,
        node_state_run,
        message_passing_run,
        readout_run,
        public_output,
        model fingerprints,
    )

Diagnostics are optional and post hoc:

    CompleteModelRun
        -> CompleteModelRunWithDiagnostics

Ownership
---------
``HazardConditionedFunctionalUGNN`` registers exactly three direct children:

- ``node_state_pipeline``;
- ``message_passing_pipeline``;
- ``readout``.

The top-level module owns no direct parameters and introduces no new temporal,
retrieval, fusion, message-passing, or prediction mathematics. It owns only:

- cross-stage architectural compatibility;
- exact execution order;
- one execution per configured numerical stage;
- top-level architecture, parameter, and lineage fingerprints;
- model-level prediction metadata;
- complete-run assembly;
- optional post-run diagnostic attachment.

Public boundary
---------------
Ordinary ``forward`` returns the existing ``PredictionOutput``. It does not
introduce a competing output schema.

Boundary
-------------------
The model produces learned predictive representations and node-level
regression outputs. Its output is not by itself evidence of causal influence,
explanation faithfulness, calibrated uncertainty, counterfactual validity, or
out-of-distribution robustness.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from hashlib import sha256
import json
import math
from typing import Any, Final, Mapping

import torch
from torch import nn

from ..functional_message_passing.layer.schemas import (
    LayerTracePolicy,
)
from ..functional_message_passing.stack.trace_policy import (
    StackRetentionPolicy,
    StackTracePolicy,
)
from ..memory.hazard_queried_memory.hazard_queried_memory import (
    HazardQueriedMemoryOrchestrationMetadata,
    HazardQueriedMemoryOrchestrationSnapshots,
)
from ..memory.schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..memory.transformer_encoder.schemas import (
    TransformerTracePolicy,
)
from ..schemas import (
    PredictionOutput,
    RunMetadata,
)
from .diagnostics import (
    CompleteModelRunWithDiagnostics,
    ModelDiagnosticThresholds,
    attach_complete_model_diagnostics,
)
from .message_passing_pipeline import (
    MessagePassingPipeline,
)
from .node_state_pipeline import (
    NodeStatePipeline,
)
from .readout import (
    NodeRegressionReadout,
)
from .schemas import (
    CompleteModelInputs,
    CompleteModelRun,
    MessagePassingExecutionPath,
)


# =============================================================================
# Module identity and frozen policies
# =============================================================================


COMPLETE_MODEL_IMPLEMENTATION_VERSION: Final[str] = "0.1"

COMPLETE_MODEL_COMPONENT_NAME: Final[str] = (
    "hazard_conditioned_functional_urban_gnn"
)

COMPLETE_MODEL_COMPONENT_KIND: Final[str] = (
    "complete_node_memory_graph_and_regression_model"
)

COMPLETE_MODEL_STAGE_ORDER: Final[
    tuple[str, ...]
] = (
    "node_state_pipeline",
    "message_passing_pipeline",
    "readout",
    "complete_run_assembly",
)

COMPLETE_MODEL_REGISTERED_CHILDREN: Final[
    tuple[str, ...]
] = (
    "node_state_pipeline",
    "message_passing_pipeline",
    "readout",
)

COMPLETE_MODEL_EXECUTION_COUNT_POLICY: Final[str] = (
    "each_configured_numerical_stage_executes_exactly_once_per_rich_forward"
)

COMPLETE_MODEL_PUBLIC_OUTPUT_POLICY: Final[str] = (
    "ordinary_forward_returns_existing_prediction_output"
)

COMPLETE_MODEL_DIAGNOSTICS_POLICY: Final[str] = (
    "diagnostics_consume_only_the_completed_model_run"
)

COMPLETE_MODEL_PARAMETER_OWNERSHIP_POLICY: Final[str] = (
    "model_owns_no_direct_parameters_registered_children_own_all_parameters"
)

COMPLETE_MODEL_TRAINING_STATE_POLICY: Final[str] = (
    "model_and_all_registered_children_share_one_train_eval_state"
)

COMPLETE_MODEL_PROVENANCE_POLICY: Final[str] = (
    "explicit_run_metadata_and_deterministic_architecture_parameter_lineage_"
    "fingerprints"
)

COMPLETE_MODEL_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_predictive_urban_graph_model_not_causal_explanation_or_"
    "calibrated_uncertainty"
)

COMPLETE_MODEL_RESERVED_OUTPUT_METADATA_KEYS: Final[
    tuple[str, ...]
] = (
    "model_component_name",
    "model_implementation_version",
    "model_architecture_fingerprint",
    "model_parameter_fingerprint",
    "model_lineage_fingerprint",
    "source_inputs_fingerprint",
    "message_passing_enabled",
    "message_passing_execution_path",
    "model_scientific_interpretation",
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


def _validate_json_value(
    name: str,
    value: Any,
) -> None:
    if value is None or isinstance(
        value,
        (
            bool,
            int,
            str,
        ),
    ):
        return

    if isinstance(
        value,
        float,
    ):
        if not math.isfinite(
            value
        ):
            raise ValueError(
                f"{name} must not contain NaN or infinity."
            )
        return

    if isinstance(
        value,
        Mapping,
    ):
        for key, child in value.items():
            _require_nonempty_string(
                f"{name} key",
                key,
            )
            _validate_json_value(
                f"{name}[{key!r}]",
                child,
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
            _validate_json_value(
                f"{name}[{index}]",
                child,
            )
        return

    raise TypeError(
        f"{name} contains unsupported value type "
        f"{type(value).__name__!r}."
    )


def _validate_metadata_mapping(
    name: str,
    value: Mapping[str, Any] | None,
) -> None:
    if value is None:
        return

    if not isinstance(
        value,
        Mapping,
    ):
        raise TypeError(
            f"{name} must be a mapping or None."
        )

    _validate_json_value(
        name,
        value,
    )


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


def _tensor_fingerprint(
    tensors: Mapping[str, torch.Tensor],
) -> str:
    digest = sha256()

    for name in sorted(
        tensors
    ):
        tensor = (
            tensors[name]
            .detach()
            .cpu()
            .contiguous()
        )

        digest.update(
            name.encode(
                "utf-8"
            )
        )
        digest.update(
            str(
                tensor.dtype
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            json.dumps(
                list(
                    tensor.shape
                ),
                separators=(",", ":"),
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            tensor.view(
                torch.uint8
            )
            .numpy()
            .tobytes()
        )

    return digest.hexdigest()


def _run_metadata_dict(
    run_metadata: RunMetadata,
) -> dict[str, Any]:
    if not isinstance(
        run_metadata,
        RunMetadata,
    ):
        raise TypeError(
            "run_metadata must be RunMetadata."
        )

    return {
        field.name: getattr(
            run_metadata,
            field.name,
        )
        for field in dataclass_fields(
            run_metadata
        )
    }


def _merge_readout_metadata(
    *,
    extra_output_metadata: Mapping[str, Any] | None,
    model_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    _validate_metadata_mapping(
        "extra_output_metadata",
        extra_output_metadata,
    )
    _validate_metadata_mapping(
        "model_metadata",
        model_metadata,
    )

    supplied = (
        {}
        if extra_output_metadata is None
        else dict(
            extra_output_metadata
        )
    )

    conflicts = sorted(
        set(
            supplied
        )
        & set(
            COMPLETE_MODEL_RESERVED_OUTPUT_METADATA_KEYS
        )
    )

    if conflicts:
        raise ValueError(
            "extra_output_metadata cannot replace reserved model keys: "
            f"{conflicts}."
        )

    return {
        **dict(
            model_metadata
        ),
        **supplied,
    }


# =============================================================================
# Complete model
# =============================================================================


class HazardConditionedFunctionalUGNN(
    nn.Module
):
    """
    Complete Phase 12 model assembly.

    All configured children execute once in canonical order. Completed rich
    runs are preserved by exact Python identity.
    """

    node_state_pipeline: NodeStatePipeline
    message_passing_pipeline: MessagePassingPipeline
    readout: NodeRegressionReadout

    def __init__(
        self,
        *,
        node_state_pipeline: NodeStatePipeline,
        message_passing_pipeline: MessagePassingPipeline,
        readout: NodeRegressionReadout,
    ) -> None:
        super().__init__()

        if not isinstance(
            node_state_pipeline,
            NodeStatePipeline,
        ):
            raise TypeError(
                "node_state_pipeline must be a NodeStatePipeline."
            )

        if not isinstance(
            message_passing_pipeline,
            MessagePassingPipeline,
        ):
            raise TypeError(
                "message_passing_pipeline must be a "
                "MessagePassingPipeline."
            )

        if not isinstance(
            readout,
            NodeRegressionReadout,
        ):
            raise TypeError(
                "readout must be a NodeRegressionReadout."
            )

        training_states = {
            node_state_pipeline.training,
            message_passing_pipeline.training,
            readout.training,
        }

        if len(
            training_states
        ) != 1:
            raise ValueError(
                "All complete-model children must share one train/eval "
                "state before registration."
            )

        self.node_state_pipeline = (
            node_state_pipeline
        )
        self.message_passing_pipeline = (
            message_passing_pipeline
        )
        self.readout = readout

        self.train(
            next(
                iter(
                    training_states
                )
            )
        )

        self.validate_configuration()

    # -------------------------------------------------------------------------
    # Stable architecture inspection
    # -------------------------------------------------------------------------

    @property
    def message_passing_enabled(
        self,
    ) -> bool:
        return (
            self
            .message_passing_pipeline
            .message_passing_enabled
        )

    @property
    def execution_path(
        self,
    ) -> MessagePassingExecutionPath:
        return (
            self
            .message_passing_pipeline
            .execution_path
        )

    @property
    def history_input_dim(
        self,
    ) -> int:
        return (
            self
            .node_state_pipeline
            .input_dim
        )

    @property
    def node_state_dim(
        self,
    ) -> int:
        return (
            self
            .node_state_pipeline
            .output_dim
        )

    @property
    def final_state_dim(
        self,
    ) -> int:
        hidden_dim = (
            self
            .message_passing_pipeline
            .hidden_dim
        )

        if hidden_dim is None:
            return self.node_state_dim

        return hidden_dim

    @property
    def num_message_passing_layers(
        self,
    ) -> int:
        return (
            self
            .message_passing_pipeline
            .num_layers
        )

    @property
    def num_targets(
        self,
    ) -> int:
        return self.readout.num_targets

    @property
    def target_names(
        self,
    ) -> tuple[str, ...]:
        return self.readout.target_names

    @property
    def target_horizons(
        self,
    ) -> tuple[str, ...]:
        return self.readout.target_horizons

    @property
    def device(
        self,
    ) -> torch.device:
        return self.readout.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.readout.dtype

    @property
    def parameter_count(
        self,
    ) -> int:
        return sum(
            int(
                parameter.numel()
            )
            for parameter in self.parameters()
        )

    @property
    def trainable_parameter_count(
        self,
    ) -> int:
        return sum(
            int(
                parameter.numel()
            )
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    @property
    def expected_parameter_count(
        self,
    ) -> int:
        return (
            self
            .node_state_pipeline
            .parameter_count
            + self
            .message_passing_pipeline
            .parameter_count
            + self
            .readout
            .parameter_count
        )

    # -------------------------------------------------------------------------
    # Configuration validation
    # -------------------------------------------------------------------------

    def validate_configuration(
        self,
    ) -> None:
        self.node_state_pipeline.validate_configuration()
        self.message_passing_pipeline.validate_configuration()
        self.readout.validate_configuration()

        if tuple(
            self._modules
        ) != COMPLETE_MODEL_REGISTERED_CHILDREN:
            raise ValueError(
                "HazardConditionedFunctionalUGNN must register exactly the "
                "three canonical children in execution order."
            )

        direct_parameter_names = tuple(
            self._parameters
        )

        if direct_parameter_names:
            raise ValueError(
                "HazardConditionedFunctionalUGNN must own no direct "
                f"parameters; observed {direct_parameter_names}."
            )

        if self.parameter_count != (
            self.expected_parameter_count
        ):
            raise ValueError(
                "Complete-model parameter count must equal the exact sum of "
                "its registered children."
            )

        for name, child in (
            (
                "node_state_pipeline",
                self.node_state_pipeline,
            ),
            (
                "message_passing_pipeline",
                self.message_passing_pipeline,
            ),
            (
                "readout",
                self.readout,
            ),
        ):
            if child.training != self.training:
                raise ValueError(
                    f"{name} and the complete model must share one "
                    "train/eval state."
                )

        if (
            self.message_passing_enabled
            and self
            .message_passing_pipeline
            .hidden_dim
            != self.node_state_dim
        ):
            raise ValueError(
                "Enabled message-passing hidden width must equal the "
                "node-state pipeline output width."
            )

        if self.readout.input_dim != (
            self.final_state_dim
        ):
            raise ValueError(
                "Readout input_dim must equal the complete model final-state "
                f"width; expected {self.final_state_dim}, observed "
                f"{self.readout.input_dim}."
            )

        if (
            self.node_state_pipeline.device
            != self.readout.device
        ):
            raise ValueError(
                "Node-state pipeline and readout must share one device."
            )

        if (
            self.node_state_pipeline.dtype
            != self.readout.dtype
        ):
            raise ValueError(
                "Node-state pipeline and readout must share one dtype."
            )

        message_device = (
            self
            .message_passing_pipeline
            .device
        )
        message_dtype = (
            self
            .message_passing_pipeline
            .dtype
        )

        if (
            message_device is not None
            and message_device
            != self.readout.device
        ):
            raise ValueError(
                "Message-passing pipeline and readout must share one device."
            )

        if (
            message_dtype is not None
            and message_dtype
            != self.readout.dtype
        ):
            raise ValueError(
                "Message-passing pipeline and readout must share one dtype."
            )

    def validate_execution_metadata(
        self,
        source_inputs: CompleteModelInputs,
        *,
        run_metadata: RunMetadata,
        require_current_contract_versions: bool = False,
    ) -> None:
        """
        Validate non-numerical run and target metadata before stage execution.
        """

        if not isinstance(
            source_inputs,
            CompleteModelInputs,
        ):
            raise TypeError(
                "source_inputs must be CompleteModelInputs."
            )

        if not isinstance(
            run_metadata,
            RunMetadata,
        ):
            raise TypeError(
                "run_metadata must be RunMetadata."
            )

        _require_boolean(
            "require_current_contract_versions",
            require_current_contract_versions,
        )

        self.validate_configuration()
        run_metadata.validate()

        graph = source_inputs.source_graph
        graph.contract_versions.validate(
            require_current=(
                require_current_contract_versions
            )
        )
        batch_metadata = graph.metadata

        if (
            run_metadata.dataset_version
            != batch_metadata.dataset_version
        ):
            raise ValueError(
                "run_metadata.dataset_version must match "
                "source_graph.metadata.dataset_version."
            )

        if (
            run_metadata.graph_version
            != batch_metadata.graph_version
        ):
            raise ValueError(
                "run_metadata.graph_version must match "
                "source_graph.metadata.graph_version."
            )

        if (
            batch_metadata.experiment_name
            is not None
            and run_metadata.experiment_name
            != batch_metadata.experiment_name
        ):
            raise ValueError(
                "run_metadata.experiment_name must match the graph batch "
                "experiment name when one is declared."
            )

        if graph.target_names:
            if graph.target_names != (
                self.target_names
            ):
                raise ValueError(
                    "source_graph.target_names must exactly match the "
                    "readout target names."
                )

            if graph.target_horizons != (
                self.target_horizons
            ):
                raise ValueError(
                    "source_graph.target_horizons must exactly match the "
                    "readout target horizons."
                )

        if (
            graph.targets is not None
            and int(
                graph.targets.shape[1]
            )
            != self.num_targets
        ):
            raise ValueError(
                "source_graph.targets width must equal the readout target "
                "count."
            )

    # -------------------------------------------------------------------------
    # Complete rich execution
    # -------------------------------------------------------------------------

    def forward_with_run(
        self,
        source_inputs: CompleteModelInputs,
        *,
        run_metadata: RunMetadata,
        require_current_contract_versions: bool = False,
        sequence_parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
        pooling_parameter_snapshot: (
            MemoryParameterSnapshotProvenance
            | None
        ) = None,
        transformer_trace_policy: (
            TransformerTracePolicy
            | str
        ) = TransformerTracePolicy.NONE,
        temporal_attention_extra_architecture_metadata: (
            Mapping[str, object]
            | None
        ) = None,
        temporal_attention_extra_lineage_metadata: (
            Mapping[str, object]
            | None
        ) = None,
        urban_memory_extra_architecture_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        urban_memory_extra_lineage_metadata: (
            Mapping[str, Any]
            | None
        ) = None,
        urban_memory_name: str = "urban_memory",
        hazard_memory_snapshots: (
            HazardQueriedMemoryOrchestrationSnapshots
            | None
        ) = None,
        hazard_memory_metadata: (
            HazardQueriedMemoryOrchestrationMetadata
            | None
        ) = None,
        functional_input_source_fingerprint: str | None = None,
        message_passing_trace_policy: (
            StackTracePolicy
            | None
        ) = None,
        message_passing_retention_policy: (
            StackRetentionPolicy
            | str
            | None
        ) = None,
        message_passing_layer_trace_policy: (
            LayerTracePolicy
            | str
            | None
        ) = None,
        message_passing_audit_mode: bool | None = None,
        extra_output_metadata: Mapping[str, Any] | None = None,
        node_state_run_name: str = "node_state_pipeline_run",
        message_passing_run_name: str = (
            "message_passing_pipeline_run"
        ),
        readout_run_name: str = "readout_run",
        run_name: str = "complete_model_run",
    ) -> CompleteModelRun:
        """
        Execute every configured numerical stage exactly once.
        """

        self.validate_execution_metadata(
            source_inputs,
            run_metadata=run_metadata,
            require_current_contract_versions=(
                require_current_contract_versions
            ),
        )

        _require_optional_nonempty_string(
            "functional_input_source_fingerprint",
            functional_input_source_fingerprint,
        )

        if (
            message_passing_audit_mode
            is not None
        ):
            _require_boolean(
                "message_passing_audit_mode",
                message_passing_audit_mode,
            )

        for name, value in (
            (
                "urban_memory_name",
                urban_memory_name,
            ),
            (
                "node_state_run_name",
                node_state_run_name,
            ),
            (
                "message_passing_run_name",
                message_passing_run_name,
            ),
            (
                "readout_run_name",
                readout_run_name,
            ),
            (
                "run_name",
                run_name,
            ),
        ):
            _require_nonempty_string(
                name,
                value,
            )

        for name, value in (
            (
                "temporal_attention_extra_architecture_metadata",
                temporal_attention_extra_architecture_metadata,
            ),
            (
                "temporal_attention_extra_lineage_metadata",
                temporal_attention_extra_lineage_metadata,
            ),
            (
                "urban_memory_extra_architecture_metadata",
                urban_memory_extra_architecture_metadata,
            ),
            (
                "urban_memory_extra_lineage_metadata",
                urban_memory_extra_lineage_metadata,
            ),
            (
                "extra_output_metadata",
                extra_output_metadata,
            ),
        ):
            _validate_metadata_mapping(
                name,
                value,
            )

        architecture_fingerprint = (
            self.architecture_fingerprint()
        )
        parameter_fingerprint = (
            self.parameter_fingerprint()
        )
        lineage_fingerprint = (
            self.lineage_fingerprint(
                source_inputs,
                run_metadata=run_metadata,
            )
        )

        node_state_run = (
            self
            .node_state_pipeline
            .forward_with_run(
                source_inputs,
                require_current_contract_versions=(
                    require_current_contract_versions
                ),
                sequence_parameter_snapshot=(
                    sequence_parameter_snapshot
                ),
                pooling_parameter_snapshot=(
                    pooling_parameter_snapshot
                ),
                transformer_trace_policy=(
                    transformer_trace_policy
                ),
                temporal_attention_extra_architecture_metadata=(
                    temporal_attention_extra_architecture_metadata
                ),
                temporal_attention_extra_lineage_metadata=(
                    temporal_attention_extra_lineage_metadata
                ),
                urban_memory_extra_architecture_metadata=(
                    urban_memory_extra_architecture_metadata
                ),
                urban_memory_extra_lineage_metadata=(
                    urban_memory_extra_lineage_metadata
                ),
                urban_memory_name=(
                    urban_memory_name
                ),
                hazard_memory_snapshots=(
                    hazard_memory_snapshots
                ),
                hazard_memory_metadata=(
                    hazard_memory_metadata
                ),
                run_name=node_state_run_name,
            )
        )

        message_passing_run = (
            self
            .message_passing_pipeline
            .forward_with_run(
                node_state_run,
                functional_input_source_fingerprint=(
                    functional_input_source_fingerprint
                ),
                trace_policy=(
                    message_passing_trace_policy
                ),
                retention_policy=(
                    message_passing_retention_policy
                ),
                layer_trace_policy=(
                    message_passing_layer_trace_policy
                ),
                audit_mode=(
                    message_passing_audit_mode
                ),
                source_model_fingerprint=(
                    lineage_fingerprint
                ),
                run_name=(
                    message_passing_run_name
                ),
            )
        )

        model_output_metadata = {
            "model_component_name": (
                COMPLETE_MODEL_COMPONENT_NAME
            ),
            "model_implementation_version": (
                COMPLETE_MODEL_IMPLEMENTATION_VERSION
            ),
            "model_architecture_fingerprint": (
                architecture_fingerprint
            ),
            "model_parameter_fingerprint": (
                parameter_fingerprint
            ),
            "model_lineage_fingerprint": (
                lineage_fingerprint
            ),
            "source_inputs_fingerprint": (
                source_inputs.fingerprint()
            ),
            "message_passing_enabled": (
                self.message_passing_enabled
            ),
            "message_passing_execution_path": (
                self.execution_path.value
            ),
            "model_scientific_interpretation": (
                COMPLETE_MODEL_SCIENTIFIC_INTERPRETATION
            ),
        }

        readout_metadata = (
            _merge_readout_metadata(
                extra_output_metadata=(
                    extra_output_metadata
                ),
                model_metadata=(
                    model_output_metadata
                ),
            )
        )

        readout_run = (
            self
            .readout
            .forward_with_run(
                message_passing_run,
                run_metadata=run_metadata,
                extra_output_metadata=(
                    readout_metadata
                ),
                run_name=(
                    readout_run_name
                ),
            )
        )

        complete_run = CompleteModelRun(
            source_inputs=source_inputs,
            node_state_run=node_state_run,
            message_passing_run=(
                message_passing_run
            ),
            readout_run=readout_run,
            public_output=(
                readout_run.public_output
            ),
            model_architecture_fingerprint=(
                architecture_fingerprint
            ),
            model_parameter_fingerprint=(
                parameter_fingerprint
            ),
            model_lineage_fingerprint=(
                lineage_fingerprint
            ),
            run_name=run_name,
        )

        if (
            complete_run.source_inputs
            is not source_inputs
        ):
            raise RuntimeError(
                "CompleteModelRun did not preserve exact source inputs."
            )

        if (
            complete_run.node_state_run
            is not node_state_run
        ):
            raise RuntimeError(
                "CompleteModelRun did not preserve exact node-state run."
            )

        if (
            complete_run
            .message_passing_run
            is not message_passing_run
        ):
            raise RuntimeError(
                "CompleteModelRun did not preserve exact message-passing run."
            )

        if (
            complete_run.readout_run
            is not readout_run
        ):
            raise RuntimeError(
                "CompleteModelRun did not preserve exact readout run."
            )

        if (
            complete_run.public_output
            is not readout_run.public_output
        ):
            raise RuntimeError(
                "CompleteModelRun did not preserve exact PredictionOutput."
            )

        return complete_run

    def forward(
        self,
        source_inputs: CompleteModelInputs,
        *,
        run_metadata: RunMetadata,
        **kwargs: Any,
    ) -> PredictionOutput:
        """
        Execute once and return the existing public prediction contract.
        """

        return self.forward_with_run(
            source_inputs,
            run_metadata=run_metadata,
            **kwargs,
        ).public_output

    # Explicit semantic aliases.
    def predict_with_run(
        self,
        source_inputs: CompleteModelInputs,
        *,
        run_metadata: RunMetadata,
        **kwargs: Any,
    ) -> CompleteModelRun:
        return self.forward_with_run(
            source_inputs,
            run_metadata=run_metadata,
            **kwargs,
        )

    def predict(
        self,
        source_inputs: CompleteModelInputs,
        *,
        run_metadata: RunMetadata,
        **kwargs: Any,
    ) -> PredictionOutput:
        return self(
            source_inputs,
            run_metadata=run_metadata,
            **kwargs,
        )

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    def forward_with_diagnostics(
        self,
        source_inputs: CompleteModelInputs,
        *,
        run_metadata: RunMetadata,
        diagnostic_thresholds: (
            ModelDiagnosticThresholds
            | None
        ) = None,
        diagnostic_report_name: str = (
            "complete_model_diagnostic_report"
        ),
        **execution_kwargs: Any,
    ) -> CompleteModelRunWithDiagnostics:
        """
        Execute once, then attach detached diagnostics to the completed run.
        """

        _require_nonempty_string(
            "diagnostic_report_name",
            diagnostic_report_name,
        )

        if (
            diagnostic_thresholds is not None
            and not isinstance(
                diagnostic_thresholds,
                ModelDiagnosticThresholds,
            )
        ):
            raise TypeError(
                "diagnostic_thresholds must be "
                "ModelDiagnosticThresholds or None."
            )

        run = self.forward_with_run(
            source_inputs,
            run_metadata=run_metadata,
            **execution_kwargs,
        )

        return attach_complete_model_diagnostics(
            run,
            thresholds=(
                diagnostic_thresholds
            ),
            report_name=(
                diagnostic_report_name
            ),
        )

    def attach_diagnostics(
        self,
        run: CompleteModelRun,
        *,
        thresholds: (
            ModelDiagnosticThresholds
            | None
        ) = None,
        report_name: str = (
            "complete_model_diagnostic_report"
        ),
    ) -> CompleteModelRunWithDiagnostics:
        """
        Attach diagnostics to an already completed run without execution.
        """

        if not isinstance(
            run,
            CompleteModelRun,
        ):
            raise TypeError(
                "run must be a CompleteModelRun."
            )

        return attach_complete_model_diagnostics(
            run,
            thresholds=thresholds,
            report_name=report_name,
        )

    # -------------------------------------------------------------------------
    # Architecture and lineage identities
    # -------------------------------------------------------------------------

    def architecture_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "implementation_version": (
                COMPLETE_MODEL_IMPLEMENTATION_VERSION
            ),
            "component_name": (
                COMPLETE_MODEL_COMPONENT_NAME
            ),
            "component_kind": (
                COMPLETE_MODEL_COMPONENT_KIND
            ),
            "stage_order": list(
                COMPLETE_MODEL_STAGE_ORDER
            ),
            "registered_children": list(
                COMPLETE_MODEL_REGISTERED_CHILDREN
            ),
            "execution_count_policy": (
                COMPLETE_MODEL_EXECUTION_COUNT_POLICY
            ),
            "public_output_policy": (
                COMPLETE_MODEL_PUBLIC_OUTPUT_POLICY
            ),
            "diagnostics_policy": (
                COMPLETE_MODEL_DIAGNOSTICS_POLICY
            ),
            "parameter_ownership_policy": (
                COMPLETE_MODEL_PARAMETER_OWNERSHIP_POLICY
            ),
            "training_state_policy": (
                COMPLETE_MODEL_TRAINING_STATE_POLICY
            ),
            "provenance_policy": (
                COMPLETE_MODEL_PROVENANCE_POLICY
            ),
            "message_passing_enabled": (
                self.message_passing_enabled
            ),
            "execution_path": (
                self.execution_path.value
            ),
            "history_input_dim": (
                self.history_input_dim
            ),
            "node_state_dim": (
                self.node_state_dim
            ),
            "final_state_dim": (
                self.final_state_dim
            ),
            "num_message_passing_layers": (
                self.num_message_passing_layers
            ),
            "num_targets": (
                self.num_targets
            ),
            "target_names": list(
                self.target_names
            ),
            "target_horizons": list(
                self.target_horizons
            ),
            "node_state_pipeline": (
                self
                .node_state_pipeline
                .architecture_dict()
            ),
            "message_passing_pipeline": (
                self
                .message_passing_pipeline
                .architecture_dict()
            ),
            "readout": (
                self.readout.architecture_dict()
            ),
            "parameter_count": (
                self.parameter_count
            ),
            "trainable_parameter_count": (
                self.trainable_parameter_count
            ),
            "scientific_interpretation": (
                COMPLETE_MODEL_SCIENTIFIC_INTERPRETATION
            ),
        }

    def architecture_fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.architecture_dict()
        )

    def parameter_fingerprint(
        self,
    ) -> str:
        return _tensor_fingerprint(
            {
                name: tensor
                for name, tensor
                in self.state_dict().items()
            }
        )

    def lineage_fingerprint(
        self,
        source_inputs: CompleteModelInputs,
        *,
        run_metadata: RunMetadata,
    ) -> str:
        if not isinstance(
            source_inputs,
            CompleteModelInputs,
        ):
            raise TypeError(
                "source_inputs must be CompleteModelInputs."
            )

        if not isinstance(
            run_metadata,
            RunMetadata,
        ):
            raise TypeError(
                "run_metadata must be RunMetadata."
            )

        run_metadata.validate()

        return _fingerprint(
            {
                "architecture_fingerprint": (
                    self.architecture_fingerprint()
                ),
                "parameter_fingerprint": (
                    self.parameter_fingerprint()
                ),
                "source_inputs_fingerprint": (
                    source_inputs.fingerprint()
                ),
                "run_metadata": (
                    _run_metadata_dict(
                        run_metadata
                    )
                ),
                "training": self.training,
            }
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"history_input_dim={self.history_input_dim}, "
            f"node_state_dim={self.node_state_dim}, "
            f"message_passing_enabled={self.message_passing_enabled}, "
            f"num_message_passing_layers="
            f"{self.num_message_passing_layers}, "
            f"final_state_dim={self.final_state_dim}, "
            f"num_targets={self.num_targets}"
        )


# Compact aliases.
CompleteModel = HazardConditionedFunctionalUGNN
UrbanResilienceModel = HazardConditionedFunctionalUGNN
Model = HazardConditionedFunctionalUGNN


# =============================================================================
# Builders and thin execution helpers
# =============================================================================


def build_complete_model(
    *,
    node_state_pipeline: NodeStatePipeline,
    message_passing_pipeline: MessagePassingPipeline,
    readout: NodeRegressionReadout,
) -> HazardConditionedFunctionalUGNN:
    """Build one complete Phase 12 model."""

    return HazardConditionedFunctionalUGNN(
        node_state_pipeline=(
            node_state_pipeline
        ),
        message_passing_pipeline=(
            message_passing_pipeline
        ),
        readout=readout,
    )


def run_complete_model_with_run(
    model: HazardConditionedFunctionalUGNN,
    source_inputs: CompleteModelInputs,
    *,
    run_metadata: RunMetadata,
    **kwargs: Any,
) -> CompleteModelRun:
    """Execute one complete model and retain the complete rich run."""

    if not isinstance(
        model,
        HazardConditionedFunctionalUGNN,
    ):
        raise TypeError(
            "model must be a HazardConditionedFunctionalUGNN."
        )

    return model.forward_with_run(
        source_inputs,
        run_metadata=run_metadata,
        **kwargs,
    )


def run_complete_model(
    model: HazardConditionedFunctionalUGNN,
    source_inputs: CompleteModelInputs,
    *,
    run_metadata: RunMetadata,
    **kwargs: Any,
) -> PredictionOutput:
    """Execute one complete model through ordinary ``nn.Module.__call__``."""

    if not isinstance(
        model,
        HazardConditionedFunctionalUGNN,
    ):
        raise TypeError(
            "model must be a HazardConditionedFunctionalUGNN."
        )

    return model(
        source_inputs,
        run_metadata=run_metadata,
        **kwargs,
    )


def run_complete_model_with_diagnostics(
    model: HazardConditionedFunctionalUGNN,
    source_inputs: CompleteModelInputs,
    *,
    run_metadata: RunMetadata,
    diagnostic_thresholds: (
        ModelDiagnosticThresholds
        | None
    ) = None,
    diagnostic_report_name: str = (
        "complete_model_diagnostic_report"
    ),
    **kwargs: Any,
) -> CompleteModelRunWithDiagnostics:
    """Execute one complete model once and attach detached diagnostics."""

    if not isinstance(
        model,
        HazardConditionedFunctionalUGNN,
    ):
        raise TypeError(
            "model must be a HazardConditionedFunctionalUGNN."
        )

    return model.forward_with_diagnostics(
        source_inputs,
        run_metadata=run_metadata,
        diagnostic_thresholds=(
            diagnostic_thresholds
        ),
        diagnostic_report_name=(
            diagnostic_report_name
        ),
        **kwargs,
    )


__all__ = (
    # Identity and frozen policies.
    "COMPLETE_MODEL_IMPLEMENTATION_VERSION",
    "COMPLETE_MODEL_COMPONENT_NAME",
    "COMPLETE_MODEL_COMPONENT_KIND",
    "COMPLETE_MODEL_STAGE_ORDER",
    "COMPLETE_MODEL_REGISTERED_CHILDREN",
    "COMPLETE_MODEL_EXECUTION_COUNT_POLICY",
    "COMPLETE_MODEL_PUBLIC_OUTPUT_POLICY",
    "COMPLETE_MODEL_DIAGNOSTICS_POLICY",
    "COMPLETE_MODEL_PARAMETER_OWNERSHIP_POLICY",
    "COMPLETE_MODEL_TRAINING_STATE_POLICY",
    "COMPLETE_MODEL_PROVENANCE_POLICY",
    "COMPLETE_MODEL_SCIENTIFIC_INTERPRETATION",
    "COMPLETE_MODEL_RESERVED_OUTPUT_METADATA_KEYS",
    # Complete model.
    "HazardConditionedFunctionalUGNN",
    "CompleteModel",
    "UrbanResilienceModel",
    "Model",
    # Builders and execution helpers.
    "build_complete_model",
    "run_complete_model_with_run",
    "run_complete_model",
    "run_complete_model_with_diagnostics",
)
