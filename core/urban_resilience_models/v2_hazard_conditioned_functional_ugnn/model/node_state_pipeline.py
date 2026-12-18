"""
Complete Phase 12 current-node-state assembly pipeline.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                node_state_pipeline.py

Pipeline
--------
The module composes the already validated Phase 9, Phase 11, and fusion
boundaries:

    CompleteModelInputs
        -> cross-subsystem input validation
        -> UrbanMemoryEncoder
        -> HazardQueriedMemoryOrchestrator
        -> NodeStateFusion
        -> NodeStateFusionOutput
        -> NodeStatePipelineRun

Ownership
---------
``NodeStatePipeline`` registers exactly three direct child modules:

- ``urban_memory_encoder``;
- ``hazard_memory_orchestrator``;
- ``node_state_fusion``.

It owns no direct trainable parameters and implements no new temporal,
retrieval, or fusion mathematics.

Bounded Phase 12 semantics
--------------------------
Generic and hazard-queried memory remain distinct fusion components:

- current node representation -> ``static_state``;
- optional generic pooled memory -> ``memory_state``;
- Phase 11 final memory -> ``hazard_memory_state``;
- node-aligned hazard query -> ``hazard_context``.

The Phase 11 memory-fusion policy must be ``queried_only``. Generic memory is
already supplied separately to ``NodeStateFusion``; consuming it again inside
Phase 11 would count the same representation twice.

Execution-count policy
----------------------
Every configured numerical stage executes exactly once per rich pipeline call.
Completed upstream objects are retained by exact Python identity. The module
does not recreate, detach, cast, move, or clone source tensors.
"""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any, Final, Mapping

import torch
from torch import nn

from ..fusion.concat_projection import (
    FUSION_COMPONENT_HAZARD_MEMORY_STATE,
    FUSION_COMPONENT_MEMORY_STATE,
    FUSION_COMPONENT_STATIC_STATE,
)
from ..fusion.node_state_fusion import (
    NodeStateFusion,
)
from ..fusion.schemas import (
    NodeAlignment,
    NodeStateComponent,
    NodeStateFusionInputs,
    NodeStateFusionOutput,
)
from ..memory.hazard_queried_memory.hazard_queried_memory import (
    HazardQueriedMemoryOrchestrationMetadata,
    HazardQueriedMemoryOrchestrationSnapshots,
    HazardQueriedMemoryOrchestrator,
)
from ..memory.hazard_queried_memory.schemas import (
    HazardQueriedMemoryFusionPolicy,
    HazardQueriedMemoryRun,
)
from ..memory.schemas.provenance import (
    MemoryParameterSnapshotProvenance,
)
from ..memory.transformer_encoder.schemas import (
    TransformerTracePolicy,
)
from ..memory.urban_memory_encoder.output_assembly import (
    UrbanMemoryAssemblyRun,
)
from ..memory.urban_memory_encoder.urban_memory_encoder import (
    UrbanMemoryEncoder,
)
from .input_validation import (
    CompleteModelInputValidationReport,
    validate_complete_model_inputs,
)
from .schemas import (
    CompleteModelInputs,
    NodeStatePipelineRun,
)


# =============================================================================
# Module identity and frozen policies
# =============================================================================


NODE_STATE_PIPELINE_IMPLEMENTATION_VERSION: Final[str] = "0.1"

NODE_STATE_PIPELINE_COMPONENT_NAME: Final[str] = (
    "complete_model_node_state_pipeline"
)

NODE_STATE_PIPELINE_COMPONENT_KIND: Final[str] = (
    "current_state_generic_memory_hazard_memory_and_context_fusion"
)

NODE_STATE_PIPELINE_STAGE_ORDER: Final[
    tuple[str, ...]
] = (
    "complete_input_validation",
    "urban_memory_encoding",
    "hazard_queried_memory_orchestration",
    "fusion_alignment_assembly",
    "node_state_fusion",
    "completed_run_assembly",
)

NODE_STATE_PIPELINE_REGISTERED_CHILDREN: Final[
    tuple[str, ...]
] = (
    "urban_memory_encoder",
    "hazard_memory_orchestrator",
    "node_state_fusion",
)

NODE_STATE_PIPELINE_MEMORY_DECOMPOSITION_POLICY: Final[str] = (
    "generic_memory_and_queried_only_hazard_memory_are_distinct_fusion_"
    "components"
)

NODE_STATE_PIPELINE_HAZARD_MEMORY_POLICY: Final[str] = (
    HazardQueriedMemoryFusionPolicy.QUERIED_ONLY.value
)

NODE_STATE_PIPELINE_EXECUTION_COUNT_POLICY: Final[str] = (
    "urban_memory_hazard_memory_and_node_state_fusion_each_execute_exactly_once"
)

NODE_STATE_PIPELINE_PARAMETER_OWNERSHIP_POLICY: Final[str] = (
    "pipeline_owns_no_direct_parameters_registered_children_own_all_parameters"
)

NODE_STATE_PIPELINE_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_composed_node_representation_not_causal_effect_explanation_or_"
    "calibrated_uncertainty"
)

NODE_STATE_PIPELINE_CURRENT_COMPONENT_NAME: Final[str] = (
    FUSION_COMPONENT_STATIC_STATE
)

NODE_STATE_PIPELINE_GENERIC_MEMORY_COMPONENT_NAME: Final[str] = (
    FUSION_COMPONENT_MEMORY_STATE
)

NODE_STATE_PIPELINE_HAZARD_MEMORY_COMPONENT_NAME: Final[str] = (
    FUSION_COMPONENT_HAZARD_MEMORY_STATE
)

NODE_STATE_PIPELINE_ALIGNMENT_NAME: Final[str] = (
    "phase12_complete_model_node_alignment"
)


# =============================================================================
# Generic helpers
# =============================================================================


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

    for key in value:
        _require_nonempty_string(
            f"{name} key",
            key,
        )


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


def _module_floating_runtime(
    module: nn.Module,
) -> tuple[
    torch.device | None,
    torch.dtype | None,
]:
    """
    Resolve one module's floating parameter/buffer runtime.

    Parameter-free modules return ``(None, None)`` and are validated against
    concrete tensors by their owning execution boundary.
    """

    if not isinstance(
        module,
        nn.Module,
    ):
        raise TypeError(
            "module must be an nn.Module."
        )

    floating_tensors = tuple(
        tensor
        for tensor in (
            *tuple(
                module.parameters()
            ),
            *tuple(
                module.buffers()
            ),
        )
        if tensor.dtype.is_floating_point
    )

    if not floating_tensors:
        return None, None

    devices = {
        tensor.device
        for tensor in floating_tensors
    }
    dtypes = {
        tensor.dtype
        for tensor in floating_tensors
    }

    if len(
        devices
    ) != 1:
        raise ValueError(
            f"{type(module).__name__} floating parameters and buffers "
            "must share one device."
        )

    if len(
        dtypes
    ) != 1:
        raise ValueError(
            f"{type(module).__name__} floating parameters and buffers "
            "must share one dtype."
        )

    return (
        next(
            iter(
                devices
            )
        ),
        next(
            iter(
                dtypes
            )
        ),
    )


def _validate_module_runtime(
    *,
    name: str,
    module: nn.Module,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
) -> None:
    device, dtype = _module_floating_runtime(
        module
    )

    if (
        device is not None
        and device != expected_device
    ):
        raise ValueError(
            f"{name} floating parameters/buffers must use device "
            f"{expected_device}; observed {device}."
        )

    if (
        dtype is not None
        and dtype != expected_dtype
    ):
        raise ValueError(
            f"{name} floating parameters/buffers must use dtype "
            f"{expected_dtype}; observed {dtype}."
        )


# =============================================================================
# Component assembly helpers
# =============================================================================


def build_node_alignment(
    source_inputs: CompleteModelInputs,
) -> NodeAlignment:
    """Build the canonical fusion alignment without copying graph metadata."""

    if not isinstance(
        source_inputs,
        CompleteModelInputs,
    ):
        raise TypeError(
            "source_inputs must be CompleteModelInputs."
        )

    graph = source_inputs.source_graph

    return NodeAlignment(
        item_count=graph.num_nodes,
        item_ids=graph.external_node_ids,
        node_batch_index=graph.node_batch_index,
        graph_count=graph.batch_size,
        source_fingerprint=(
            source_inputs.fingerprint()
        ),
        alignment_name=(
            NODE_STATE_PIPELINE_ALIGNMENT_NAME
        ),
    )


def build_node_state_fusion_inputs(
    *,
    source_inputs: CompleteModelInputs,
    validation_report: CompleteModelInputValidationReport,
    urban_memory_run: UrbanMemoryAssemblyRun,
    hazard_queried_memory_run: HazardQueriedMemoryRun,
    node_state_fusion: NodeStateFusion,
) -> NodeStateFusionInputs:
    """
    Assemble one exact metadata-preserving fusion input.

    No numerical stage executes in this helper.
    """

    if not isinstance(
        source_inputs,
        CompleteModelInputs,
    ):
        raise TypeError(
            "source_inputs must be CompleteModelInputs."
        )

    if not isinstance(
        validation_report,
        CompleteModelInputValidationReport,
    ):
        raise TypeError(
            "validation_report must be a "
            "CompleteModelInputValidationReport."
        )

    if (
        validation_report.source_inputs
        is not source_inputs
    ):
        raise ValueError(
            "validation_report must preserve the exact source_inputs."
        )

    if not isinstance(
        urban_memory_run,
        UrbanMemoryAssemblyRun,
    ):
        raise TypeError(
            "urban_memory_run must be an UrbanMemoryAssemblyRun."
        )

    if not isinstance(
        hazard_queried_memory_run,
        HazardQueriedMemoryRun,
    ):
        raise TypeError(
            "hazard_queried_memory_run must be a HazardQueriedMemoryRun."
        )

    if not isinstance(
        node_state_fusion,
        NodeStateFusion,
    ):
        raise TypeError(
            "node_state_fusion must be a NodeStateFusion."
        )

    urban_memory = (
        urban_memory_run.public_output
    )

    if (
        urban_memory.source_history
        is not source_inputs.source_history
    ):
        raise ValueError(
            "urban_memory_run must preserve the exact source history."
        )

    if (
        hazard_queried_memory_run.source_urban_memory
        is not urban_memory
    ):
        raise ValueError(
            "hazard_queried_memory_run must consume the exact UrbanMemory "
            "produced by urban_memory_run."
        )

    if (
        hazard_queried_memory_run.source_hazard_query
        is not source_inputs.source_hazard_query
    ):
        raise ValueError(
            "hazard_queried_memory_run must preserve the exact source hazard "
            "query."
        )

    alignment = build_node_alignment(
        source_inputs
    )
    alignment_fingerprint = (
        alignment.fingerprint()
    )
    input_fingerprint = (
        source_inputs.fingerprint()
    )

    static_state = NodeStateComponent(
        values=(
            validation_report
            .current_node_representation
        ),
        component_name=(
            NODE_STATE_PIPELINE_CURRENT_COMPONENT_NAME
        ),
        source_fingerprint=input_fingerprint,
        alignment_fingerprint=(
            alignment_fingerprint
        ),
    )

    generic_memory_values = (
        urban_memory.generic_pooled_memory
    )
    memory_state: NodeStateComponent | None

    if generic_memory_values is None:
        memory_state = None
    else:
        memory_state = NodeStateComponent(
            values=generic_memory_values,
            component_name=(
                NODE_STATE_PIPELINE_GENERIC_MEMORY_COMPONENT_NAME
            ),
            source_fingerprint=(
                urban_memory.lineage_fingerprint()
            ),
            alignment_fingerprint=(
                alignment_fingerprint
            ),
        )

    hazard_memory_values = (
        hazard_queried_memory_run.final_memory
    )
    hazard_memory_state = NodeStateComponent(
        values=hazard_memory_values,
        component_name=(
            NODE_STATE_PIPELINE_HAZARD_MEMORY_COMPONENT_NAME
        ),
        source_fingerprint=(
            hazard_queried_memory_run
            .public_output
            .lineage_fingerprint()
        ),
        alignment_fingerprint=(
            alignment_fingerprint
        ),
    )

    graph = source_inputs.source_graph
    node_type_ids = (
        graph.node_type
        if (
            node_state_fusion
            .include_node_type_embedding
        )
        else None
    )

    if (
        node_state_fusion.include_node_type_embedding
        and node_type_ids is None
    ):
        raise ValueError(
            "NodeStateFusion enables node-type embedding, but "
            "source_graph.node_type is unavailable."
        )

    return NodeStateFusionInputs(
        alignment=alignment,
        static_state=static_state,
        memory_state=memory_state,
        hazard_memory_state=(
            hazard_memory_state
        ),
        hazard_context=(
            source_inputs
            .source_hazard_query
        ),
        node_type_ids=node_type_ids,
        source_fingerprint=input_fingerprint,
    )


# =============================================================================
# Complete registered pipeline
# =============================================================================


class NodeStatePipeline(
    nn.Module
):
    """
    Assemble the complete pre-message-passing node state.

    The pipeline owns orchestration and exact-object retention only. Numerical
    semantics remain owned by its three registered children.
    """

    urban_memory_encoder: UrbanMemoryEncoder
    hazard_memory_orchestrator: (
        HazardQueriedMemoryOrchestrator
    )
    node_state_fusion: NodeStateFusion

    def __init__(
        self,
        urban_memory_encoder: UrbanMemoryEncoder,
        hazard_memory_orchestrator: (
            HazardQueriedMemoryOrchestrator
        ),
        node_state_fusion: NodeStateFusion,
    ) -> None:
        super().__init__()

        if not isinstance(
            urban_memory_encoder,
            UrbanMemoryEncoder,
        ):
            raise TypeError(
                "urban_memory_encoder must be an UrbanMemoryEncoder."
            )

        if not isinstance(
            hazard_memory_orchestrator,
            HazardQueriedMemoryOrchestrator,
        ):
            raise TypeError(
                "hazard_memory_orchestrator must be a "
                "HazardQueriedMemoryOrchestrator."
            )

        if not isinstance(
            node_state_fusion,
            NodeStateFusion,
        ):
            raise TypeError(
                "node_state_fusion must be a NodeStateFusion."
            )

        training_states = {
            urban_memory_encoder.training,
            hazard_memory_orchestrator.training,
            node_state_fusion.training,
        }

        if len(
            training_states
        ) != 1:
            raise ValueError(
                "All NodeStatePipeline children must share one train/eval "
                "state before registration."
            )

        self.urban_memory_encoder = (
            urban_memory_encoder
        )
        self.hazard_memory_orchestrator = (
            hazard_memory_orchestrator
        )
        self.node_state_fusion = (
            node_state_fusion
        )

        training = next(
            iter(
                training_states
            )
        )
        self.train(
            training
        )

        self.validate_configuration()

    # -------------------------------------------------------------------------
    # Stable architecture inspection
    # -------------------------------------------------------------------------

    @property
    def input_dim(
        self,
    ) -> int:
        return (
            self
            .urban_memory_encoder
            .input_dim
        )

    @property
    def sequence_dim(
        self,
    ) -> int:
        return (
            self
            .urban_memory_encoder
            .sequence_dim
        )

    @property
    def generic_memory_dim(
        self,
    ) -> int | None:
        return (
            self
            .urban_memory_encoder
            .generic_memory_dim
        )

    @property
    def hazard_memory_dim(
        self,
    ) -> int:
        return (
            self
            .hazard_memory_orchestrator
            .output_dim
        )

    @property
    def hazard_query_dim(
        self,
    ) -> int:
        return (
            self
            .hazard_memory_orchestrator
            .query_dim
        )

    @property
    def output_dim(
        self,
    ) -> int:
        return (
            self
            .node_state_fusion
            .output_dim
        )

    @property
    def device(
        self,
    ) -> torch.device:
        return (
            self
            .node_state_fusion
            .device
        )

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return (
            self
            .node_state_fusion
            .dtype
        )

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
        return sum(
            int(
                parameter.numel()
            )
            for child in (
                self.urban_memory_encoder,
                self.hazard_memory_orchestrator,
                self.node_state_fusion,
            )
            for parameter in child.parameters()
        )

    # -------------------------------------------------------------------------
    # Configuration validation
    # -------------------------------------------------------------------------

    def validate_configuration(
        self,
    ) -> None:
        self.urban_memory_encoder.validate_configuration()
        self.hazard_memory_orchestrator.validate_configuration()

        if tuple(
            self._modules
        ) != NODE_STATE_PIPELINE_REGISTERED_CHILDREN:
            raise ValueError(
                "NodeStatePipeline must register exactly the three canonical "
                "children in execution order."
            )

        direct_parameter_names = tuple(
            self._parameters
        )

        if direct_parameter_names:
            raise ValueError(
                "NodeStatePipeline must own no direct parameters; observed "
                f"{direct_parameter_names}."
            )

        if self.parameter_count != (
            self.expected_parameter_count
        ):
            raise ValueError(
                "NodeStatePipeline parameter count must equal the exact sum "
                "of its registered children."
            )

        for name, child in (
            (
                "urban_memory_encoder",
                self.urban_memory_encoder,
            ),
            (
                "hazard_memory_orchestrator",
                self.hazard_memory_orchestrator,
            ),
            (
                "node_state_fusion",
                self.node_state_fusion,
            ),
        ):
            if child.training != self.training:
                raise ValueError(
                    f"{name} and NodeStatePipeline must share one train/eval "
                    "state."
                )

        if (
            self
            .urban_memory_encoder
            .sequence_dim
            != self
            .hazard_memory_orchestrator
            .sequence_dim
        ):
            raise ValueError(
                "UrbanMemoryEncoder.sequence_dim must equal "
                "HazardQueriedMemoryOrchestrator.sequence_dim."
            )

        if (
            self
            .urban_memory_encoder
            .generic_memory_dim
            != self
            .hazard_memory_orchestrator
            .base_dim
        ):
            raise ValueError(
                "UrbanMemoryEncoder generic-memory availability/width must "
                "equal HazardQueriedMemoryOrchestrator.base_dim."
            )

        if (
            self
            .hazard_memory_orchestrator
            .memory_fusion
            .policy
            != HazardQueriedMemoryFusionPolicy.QUERIED_ONLY
        ):
            raise ValueError(
                "Phase 12 requires hazard_memory_orchestrator.memory_fusion "
                "policy 'queried_only' so generic memory is not counted twice."
            )

        fusion = self.node_state_fusion

        if not fusion.include_static_state:
            raise ValueError(
                "Phase 12 NodeStateFusion must include static_state."
            )

        if (
            fusion.include_memory_state
            != self
            .urban_memory_encoder
            .has_generic_pooling
        ):
            raise ValueError(
                "NodeStateFusion.include_memory_state must exactly match "
                "UrbanMemoryEncoder generic-pooling availability."
            )

        if (
            fusion.memory_input_dim
            != self.generic_memory_dim
        ):
            raise ValueError(
                "NodeStateFusion.memory_input_dim must equal the Phase 9 "
                "generic-memory width."
            )

        if not fusion.include_hazard_memory_state:
            raise ValueError(
                "Phase 12 NodeStateFusion must include hazard_memory_state."
            )

        if (
            fusion.hazard_memory_input_dim
            != self.hazard_memory_dim
        ):
            raise ValueError(
                "NodeStateFusion.hazard_memory_input_dim must equal the "
                "Phase 11 output width."
            )

        if not fusion.include_hazard_context:
            raise ValueError(
                "Phase 12 NodeStateFusion must include hazard_context."
            )

        if (
            fusion.hazard_context_input_dim
            != self.hazard_query_dim
        ):
            raise ValueError(
                "NodeStateFusion.hazard_context_input_dim must equal the "
                "hazard-query width."
            )

        hazard_device = (
            self
            .hazard_memory_orchestrator
            .device
        )
        hazard_dtype = (
            self
            .hazard_memory_orchestrator
            .dtype
        )

        if fusion.device != hazard_device:
            raise ValueError(
                "NodeStateFusion and HazardQueriedMemoryOrchestrator must "
                "share one device."
            )

        if fusion.dtype != hazard_dtype:
            raise ValueError(
                "NodeStateFusion and HazardQueriedMemoryOrchestrator must "
                "share one dtype."
            )

        _validate_module_runtime(
            name="urban_memory_encoder",
            module=self.urban_memory_encoder,
            expected_device=hazard_device,
            expected_dtype=hazard_dtype,
        )

    def validate_source_inputs(
        self,
        source_inputs: CompleteModelInputs,
        *,
        require_current_contract_versions: bool = False,
    ) -> CompleteModelInputValidationReport:
        """Validate input and module runtime compatibility before execution."""

        _require_boolean(
            "require_current_contract_versions",
            require_current_contract_versions,
        )

        self.validate_configuration()

        report = validate_complete_model_inputs(
            source_inputs,
            require_current_contract_versions=(
                require_current_contract_versions
            ),
        )

        if report.current_feature_dim != (
            self
            .node_state_fusion
            .static_input_dim
        ):
            raise ValueError(
                "Current node-representation width does not match "
                "NodeStateFusion.static_input_dim; expected "
                f"{self.node_state_fusion.static_input_dim}, observed "
                f"{report.current_feature_dim}."
            )

        if (
            report.history_feature_dim
            != self.urban_memory_encoder.input_dim
        ):
            raise ValueError(
                "Historical feature width does not match "
                "UrbanMemoryEncoder.input_dim; expected "
                f"{self.urban_memory_encoder.input_dim}, observed "
                f"{report.history_feature_dim}."
            )

        if (
            report.hazard_query_dim
            != self.hazard_query_dim
        ):
            raise ValueError(
                "Hazard-query width does not match the configured Phase 11 "
                f"query width; expected {self.hazard_query_dim}, observed "
                f"{report.hazard_query_dim}."
            )

        if report.device != self.device:
            raise ValueError(
                "Complete-model inputs and NodeStatePipeline modules must "
                f"share one device; observed inputs={report.device}, "
                f"modules={self.device}."
            )

        if report.dtype != self.dtype:
            raise ValueError(
                "Complete-model inputs and NodeStatePipeline modules must "
                f"share one dtype; observed inputs={report.dtype}, "
                f"modules={self.dtype}."
            )

        graph = source_inputs.source_graph

        if (
            self
            .node_state_fusion
            .include_node_type_embedding
        ):
            if graph.node_type is None:
                raise ValueError(
                    "NodeStateFusion enables node-type embedding, but "
                    "source_graph.node_type is unavailable."
                )

            if graph.node_type.device != report.device:
                raise ValueError(
                    "source_graph.node_type and current node representation "
                    "must share one device."
                )

        return report

    # -------------------------------------------------------------------------
    # Complete execution
    # -------------------------------------------------------------------------

    def forward_with_run(
        self,
        source_inputs: CompleteModelInputs,
        *,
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
        run_name: str = "node_state_pipeline_run",
    ) -> NodeStatePipelineRun:
        """Execute every configured node-state stage exactly once."""

        _require_nonempty_string(
            "urban_memory_name",
            urban_memory_name,
        )
        _require_nonempty_string(
            "run_name",
            run_name,
        )

        for metadata_name, metadata_value in (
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
        ):
            _validate_metadata_mapping(
                metadata_name,
                metadata_value,
            )

        validation_report = (
            self.validate_source_inputs(
                source_inputs,
                require_current_contract_versions=(
                    require_current_contract_versions
                ),
            )
        )

        urban_memory_run = (
            self
            .urban_memory_encoder
            .forward_with_run(
                source_inputs.source_history,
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
                assembly_extra_architecture_metadata=(
                    urban_memory_extra_architecture_metadata
                ),
                assembly_extra_lineage_metadata=(
                    urban_memory_extra_lineage_metadata
                ),
                memory_name=urban_memory_name,
            )
        )

        if not isinstance(
            urban_memory_run,
            UrbanMemoryAssemblyRun,
        ):
            raise TypeError(
                "UrbanMemoryEncoder.forward_with_run must return an "
                "UrbanMemoryAssemblyRun."
            )

        if (
            urban_memory_run
            .public_output
            .source_history
            is not source_inputs.source_history
        ):
            raise RuntimeError(
                "UrbanMemoryEncoder did not preserve the exact source "
                "HistoricalSequenceInputs."
            )

        hazard_queried_memory_run = (
            self
            .hazard_memory_orchestrator
            .orchestrate_with_run(
                urban_memory_run.public_output,
                source_inputs.source_hazard_query,
                snapshots=(
                    hazard_memory_snapshots
                ),
                metadata=(
                    hazard_memory_metadata
                ),
            )
        )

        if not isinstance(
            hazard_queried_memory_run,
            HazardQueriedMemoryRun,
        ):
            raise TypeError(
                "HazardQueriedMemoryOrchestrator.orchestrate_with_run must "
                "return a HazardQueriedMemoryRun."
            )

        fusion_inputs = (
            build_node_state_fusion_inputs(
                source_inputs=source_inputs,
                validation_report=(
                    validation_report
                ),
                urban_memory_run=(
                    urban_memory_run
                ),
                hazard_queried_memory_run=(
                    hazard_queried_memory_run
                ),
                node_state_fusion=(
                    self.node_state_fusion
                ),
            )
        )

        fusion_output = self.node_state_fusion(
            fusion_inputs
        )

        if not isinstance(
            fusion_output,
            NodeStateFusionOutput,
        ):
            raise TypeError(
                "NodeStateFusion must return a NodeStateFusionOutput."
            )

        if (
            fusion_output.source_inputs
            is not fusion_inputs
        ):
            raise RuntimeError(
                "NodeStateFusion did not preserve the exact fusion inputs."
            )

        return NodeStatePipelineRun(
            source_inputs=source_inputs,
            urban_memory_run=urban_memory_run,
            hazard_queried_memory_run=(
                hazard_queried_memory_run
            ),
            fusion_inputs=fusion_inputs,
            fusion_output=fusion_output,
            run_name=run_name,
        )

    def forward(
        self,
        source_inputs: CompleteModelInputs,
        **kwargs: Any,
    ) -> NodeStateFusionOutput:
        """Execute once and return the existing public fusion output."""

        return self.forward_with_run(
            source_inputs,
            **kwargs,
        ).fusion_output

    # Explicit semantic aliases.
    def assemble_with_run(
        self,
        source_inputs: CompleteModelInputs,
        **kwargs: Any,
    ) -> NodeStatePipelineRun:
        return self.forward_with_run(
            source_inputs,
            **kwargs,
        )

    def assemble(
        self,
        source_inputs: CompleteModelInputs,
        **kwargs: Any,
    ) -> NodeStateFusionOutput:
        return self(
            source_inputs,
            **kwargs,
        )

    # -------------------------------------------------------------------------
    # Architecture and lineage identities
    # -------------------------------------------------------------------------

    def architecture_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "implementation_version": (
                NODE_STATE_PIPELINE_IMPLEMENTATION_VERSION
            ),
            "component_name": (
                NODE_STATE_PIPELINE_COMPONENT_NAME
            ),
            "component_kind": (
                NODE_STATE_PIPELINE_COMPONENT_KIND
            ),
            "stage_order": list(
                NODE_STATE_PIPELINE_STAGE_ORDER
            ),
            "registered_children": list(
                NODE_STATE_PIPELINE_REGISTERED_CHILDREN
            ),
            "memory_decomposition_policy": (
                NODE_STATE_PIPELINE_MEMORY_DECOMPOSITION_POLICY
            ),
            "hazard_memory_policy": (
                NODE_STATE_PIPELINE_HAZARD_MEMORY_POLICY
            ),
            "execution_count_policy": (
                NODE_STATE_PIPELINE_EXECUTION_COUNT_POLICY
            ),
            "parameter_ownership_policy": (
                NODE_STATE_PIPELINE_PARAMETER_OWNERSHIP_POLICY
            ),
            "input_dim": self.input_dim,
            "sequence_dim": self.sequence_dim,
            "generic_memory_dim": (
                self.generic_memory_dim
            ),
            "hazard_memory_dim": (
                self.hazard_memory_dim
            ),
            "hazard_query_dim": (
                self.hazard_query_dim
            ),
            "output_dim": self.output_dim,
            "urban_memory_encoder_type": (
                type(
                    self.urban_memory_encoder
                ).__name__
            ),
            "hazard_memory_orchestrator_architecture_fingerprint": (
                self
                .hazard_memory_orchestrator
                .architecture_fingerprint
            ),
            "node_state_fusion_architecture_fingerprint": (
                self
                .node_state_fusion
                .architecture_fingerprint()
            ),
            "scientific_interpretation": (
                NODE_STATE_PIPELINE_SCIENTIFIC_INTERPRETATION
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
    ) -> str:
        if not isinstance(
            source_inputs,
            CompleteModelInputs,
        ):
            raise TypeError(
                "source_inputs must be CompleteModelInputs."
            )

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
                "training": self.training,
            }
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"input_dim={self.input_dim}, "
            f"sequence_dim={self.sequence_dim}, "
            f"generic_memory_dim={self.generic_memory_dim}, "
            f"hazard_memory_dim={self.hazard_memory_dim}, "
            f"hazard_query_dim={self.hazard_query_dim}, "
            f"output_dim={self.output_dim}"
        )


# Compact alias.
CompleteNodeStatePipeline = NodeStatePipeline


# =============================================================================
# Builders and thin execution helpers
# =============================================================================


def build_node_state_pipeline(
    *,
    urban_memory_encoder: UrbanMemoryEncoder,
    hazard_memory_orchestrator: (
        HazardQueriedMemoryOrchestrator
    ),
    node_state_fusion: NodeStateFusion,
) -> NodeStatePipeline:
    """Build one complete Phase 12 node-state pipeline."""

    return NodeStatePipeline(
        urban_memory_encoder=(
            urban_memory_encoder
        ),
        hazard_memory_orchestrator=(
            hazard_memory_orchestrator
        ),
        node_state_fusion=(
            node_state_fusion
        ),
    )


def run_node_state_pipeline_with_run(
    pipeline: NodeStatePipeline,
    source_inputs: CompleteModelInputs,
    **kwargs: Any,
) -> NodeStatePipelineRun:
    """Execute a validated pipeline and retain the complete rich run."""

    if not isinstance(
        pipeline,
        NodeStatePipeline,
    ):
        raise TypeError(
            "pipeline must be a NodeStatePipeline."
        )

    return pipeline.forward_with_run(
        source_inputs,
        **kwargs,
    )


def run_node_state_pipeline(
    pipeline: NodeStatePipeline,
    source_inputs: CompleteModelInputs,
    **kwargs: Any,
) -> NodeStateFusionOutput:
    """Execute a validated pipeline through ordinary ``nn.Module.__call__``."""

    if not isinstance(
        pipeline,
        NodeStatePipeline,
    ):
        raise TypeError(
            "pipeline must be a NodeStatePipeline."
        )

    return pipeline(
        source_inputs,
        **kwargs,
    )


__all__ = (
    # Identity and frozen policies.
    "NODE_STATE_PIPELINE_IMPLEMENTATION_VERSION",
    "NODE_STATE_PIPELINE_COMPONENT_NAME",
    "NODE_STATE_PIPELINE_COMPONENT_KIND",
    "NODE_STATE_PIPELINE_STAGE_ORDER",
    "NODE_STATE_PIPELINE_REGISTERED_CHILDREN",
    "NODE_STATE_PIPELINE_MEMORY_DECOMPOSITION_POLICY",
    "NODE_STATE_PIPELINE_HAZARD_MEMORY_POLICY",
    "NODE_STATE_PIPELINE_EXECUTION_COUNT_POLICY",
    "NODE_STATE_PIPELINE_PARAMETER_OWNERSHIP_POLICY",
    "NODE_STATE_PIPELINE_SCIENTIFIC_INTERPRETATION",
    "NODE_STATE_PIPELINE_CURRENT_COMPONENT_NAME",
    "NODE_STATE_PIPELINE_GENERIC_MEMORY_COMPONENT_NAME",
    "NODE_STATE_PIPELINE_HAZARD_MEMORY_COMPONENT_NAME",
    "NODE_STATE_PIPELINE_ALIGNMENT_NAME",
    # Component assembly.
    "build_node_alignment",
    "build_node_state_fusion_inputs",
    # Complete module.
    "NodeStatePipeline",
    "CompleteNodeStatePipeline",
    # Builders and execution helpers.
    "build_node_state_pipeline",
    "run_node_state_pipeline_with_run",
    "run_node_state_pipeline",
)
