"""
Optional Phase 12 functional message-passing pipeline.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                message_passing_pipeline.py

Pipeline
--------
The module consumes one completed ``NodeStatePipelineRun`` and follows exactly
one of two explicit routes:

    disabled_passthrough
        -> preserve the exact fused node-state tensor
        -> do not construct fake FMP inputs or a fake stack run

    functional_stack
        -> construct one exact FunctionalMessagePassingInputs
        -> execute one existing FunctionalMessagePassingStack
        -> preserve the exact completed stack run and final node-state tensor

Ownership
---------
This module owns only optional-stage orchestration and exact-object retention.
It does not reimplement graph validation, relation transforms, gating,
attention, aggregation, residual updates, stack state rebinding, readout, loss,
diagnostics, or explanation.

The enabled route delegates structural graph, relation, hazard-query, prior,
device, and dtype validation to ``FunctionalMessagePassingInputs`` and the
existing stack contract.
"""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any, Final, Mapping

import torch
from torch import nn

from ..functional_message_passing.layer.schemas import (
    LayerTracePolicy,
)
from ..functional_message_passing.schemas import (
    FunctionalMessagePassingInputs,
)
from ..functional_message_passing.stack.schemas import (
    FunctionalMessagePassingStackRun,
)
from ..functional_message_passing.stack.stack import (
    FunctionalMessagePassingStack,
)
from ..functional_message_passing.stack.trace_policy import (
    StackRetentionPolicy,
    StackTracePolicy,
)
from .schemas import (
    MessagePassingExecutionPath,
    MessagePassingPipelineRun,
    NodeStatePipelineRun,
)


# =============================================================================
# Module identity and frozen policies
# =============================================================================


MESSAGE_PASSING_PIPELINE_IMPLEMENTATION_VERSION: Final[str] = "0.1"

MESSAGE_PASSING_PIPELINE_COMPONENT_NAME: Final[str] = (
    "complete_model_message_passing_pipeline"
)

MESSAGE_PASSING_PIPELINE_COMPONENT_KIND: Final[str] = (
    "optional_functional_message_passing_adapter"
)

MESSAGE_PASSING_PIPELINE_STAGE_ORDER: Final[
    tuple[str, ...]
] = (
    "source_node_state_validation",
    "disabled_passthrough_or_functional_input_assembly",
    "optional_functional_stack_execution",
    "completed_run_assembly",
)

MESSAGE_PASSING_PIPELINE_REGISTERED_CHILDREN: Final[
    tuple[str, ...]
] = (
    "stack",
)

MESSAGE_PASSING_PIPELINE_DISABLED_POLICY: Final[str] = (
    "preserve_exact_fused_state_without_fake_functional_inputs_or_stack_run"
)

MESSAGE_PASSING_PIPELINE_ENABLED_POLICY: Final[str] = (
    "construct_one_functional_input_execute_stack_once_and_preserve_exact_run"
)

MESSAGE_PASSING_PIPELINE_INPUT_RETENTION_POLICY: Final[str] = (
    "preserve_exact_graph_fusion_output_registry_relation_metadata_query_and_"
    "priors"
)

MESSAGE_PASSING_PIPELINE_PARAMETER_OWNERSHIP_POLICY: Final[str] = (
    "pipeline_owns_no_direct_parameters_optional_stack_owns_all_parameters"
)

MESSAGE_PASSING_PIPELINE_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_graph_state_transition_not_causal_effect_explanation_or_"
    "calibrated_uncertainty"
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
    """Resolve one module's shared floating parameter/buffer runtime."""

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


# =============================================================================
# Functional-input assembly
# =============================================================================


def build_functional_message_passing_inputs(
    source_node_state_run: NodeStatePipelineRun,
    *,
    source_fingerprint: str | None = None,
) -> FunctionalMessagePassingInputs:
    """
    Construct the exact FMP input boundary from one completed node-state run.

    The graph, fusion output, compiled registry, relation-family alignment,
    hazard query, and compiled priors are retained by identity.
    """

    if not isinstance(
        source_node_state_run,
        NodeStatePipelineRun,
    ):
        raise TypeError(
            "source_node_state_run must be a NodeStatePipelineRun."
        )

    _require_optional_nonempty_string(
        "source_fingerprint",
        source_fingerprint,
    )

    complete_inputs = (
        source_node_state_run
        .source_inputs
    )

    resolved_source_fingerprint = (
        source_node_state_run
        .lineage_fingerprint()
        if source_fingerprint is None
        else source_fingerprint
    )

    functional_inputs = (
        FunctionalMessagePassingInputs(
            source_graph=(
                complete_inputs
                .source_graph
            ),
            node_state=(
                source_node_state_run
                .fusion_output
            ),
            compiled_relation_registry=(
                complete_inputs
                .compiled_relation_registry
            ),
            relation_families=(
                complete_inputs
                .relation_family_alignment
            ),
            hazard_query=(
                complete_inputs
                .source_hazard_query
            ),
            compiled_relation_priors=(
                complete_inputs
                .compiled_relation_priors
            ),
            source_fingerprint=(
                resolved_source_fingerprint
            ),
        )
    )

    if (
        functional_inputs.source_graph
        is not complete_inputs.source_graph
    ):
        raise RuntimeError(
            "FunctionalMessagePassingInputs did not preserve the exact "
            "source graph."
        )

    if (
        functional_inputs.node_state
        is not source_node_state_run.fusion_output
    ):
        raise RuntimeError(
            "FunctionalMessagePassingInputs did not preserve the exact "
            "fusion output."
        )

    if (
        functional_inputs
        .compiled_relation_registry
        is not complete_inputs
        .compiled_relation_registry
    ):
        raise RuntimeError(
            "FunctionalMessagePassingInputs did not preserve the exact "
            "compiled relation registry."
        )

    if (
        functional_inputs.relation_families
        is not complete_inputs
        .relation_family_alignment
    ):
        raise RuntimeError(
            "FunctionalMessagePassingInputs did not preserve the exact "
            "relation-family alignment."
        )

    if (
        functional_inputs.hazard_query
        is not complete_inputs
        .source_hazard_query
    ):
        raise RuntimeError(
            "FunctionalMessagePassingInputs did not preserve the exact "
            "hazard query."
        )

    if (
        functional_inputs
        .compiled_relation_priors
        is not complete_inputs
        .compiled_relation_priors
    ):
        raise RuntimeError(
            "FunctionalMessagePassingInputs did not preserve the exact "
            "compiled hazard-relation priors."
        )

    return functional_inputs


# =============================================================================
# Complete optional pipeline
# =============================================================================


class MessagePassingPipeline(
    nn.Module
):
    """
    Execute or explicitly bypass the existing functional message-passing stack.

    ``stack=None`` is the only disabled representation. A zero-layer stack is
    not fabricated because the existing FMP stack contract requires positive
    depth.
    """

    stack: FunctionalMessagePassingStack | None

    def __init__(
        self,
        stack: FunctionalMessagePassingStack | None,
    ) -> None:
        super().__init__()

        if (
            stack is not None
            and not isinstance(
                stack,
                FunctionalMessagePassingStack,
            )
        ):
            raise TypeError(
                "stack must be a FunctionalMessagePassingStack or None."
            )

        self.add_module(
            "stack",
            stack,
        )

        if stack is not None:
            self.train(
                stack.training
            )

        self.validate_configuration()

    # -------------------------------------------------------------------------
    # Stable architecture inspection
    # -------------------------------------------------------------------------

    @property
    def message_passing_enabled(
        self,
    ) -> bool:
        return self.stack is not None

    @property
    def execution_path(
        self,
    ) -> MessagePassingExecutionPath:
        if self.stack is None:
            return (
                MessagePassingExecutionPath
                .DISABLED_PASSTHROUGH
            )

        return (
            MessagePassingExecutionPath
            .FUNCTIONAL_STACK
        )

    @property
    def num_layers(
        self,
    ) -> int:
        if self.stack is None:
            return 0

        return self.stack.num_layers

    @property
    def hidden_dim(
        self,
    ) -> int | None:
        if self.stack is None:
            return None

        return self.stack.hidden_dim

    @property
    def sharing_policy(
        self,
    ) -> str | None:
        if self.stack is None:
            return None

        return self.stack.sharing_policy

    @property
    def relation_names(
        self,
    ) -> tuple[str, ...]:
        if self.stack is None:
            return ()

        return self.stack.relation_names

    @property
    def stable_relation_ids(
        self,
    ) -> tuple[int, ...]:
        if self.stack is None:
            return ()

        return self.stack.stable_relation_ids

    @property
    def compiled_relation_registry_fingerprint(
        self,
    ) -> str | None:
        if self.stack is None:
            return None

        return (
            self
            .stack
            .compiled_relation_registry_fingerprint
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
        if self.stack is None:
            return 0

        return self.stack.parameter_count

    @property
    def device(
        self,
    ) -> torch.device | None:
        if self.stack is None:
            return None

        device, _ = _module_floating_runtime(
            self.stack
        )
        return device

    @property
    def dtype(
        self,
    ) -> torch.dtype | None:
        if self.stack is None:
            return None

        _, dtype = _module_floating_runtime(
            self.stack
        )
        return dtype

    # -------------------------------------------------------------------------
    # Configuration and source validation
    # -------------------------------------------------------------------------

    def validate_configuration(
        self,
    ) -> None:
        if tuple(
            self._modules
        ) != (
            MESSAGE_PASSING_PIPELINE_REGISTERED_CHILDREN
        ):
            raise ValueError(
                "MessagePassingPipeline must register exactly one canonical "
                "optional child slot named 'stack'."
            )

        direct_parameter_names = tuple(
            self._parameters
        )

        if direct_parameter_names:
            raise ValueError(
                "MessagePassingPipeline must own no direct parameters; "
                f"observed {direct_parameter_names}."
            )

        if self.parameter_count != (
            self.expected_parameter_count
        ):
            raise ValueError(
                "MessagePassingPipeline parameter count must equal the exact "
                "optional stack parameter count."
            )

        if self.stack is None:
            if self.parameter_count != 0:
                raise ValueError(
                    "Disabled MessagePassingPipeline must own zero parameters."
                )
            return

        if self.stack.num_layers <= 0:
            raise ValueError(
                "Enabled FunctionalMessagePassingStack must have positive "
                "depth."
            )

        if self.stack.training != self.training:
            raise ValueError(
                "FunctionalMessagePassingStack and MessagePassingPipeline "
                "must share one train/eval state."
            )

        self.stack.assert_finite_parameters()

    def validate_source_node_state_run(
        self,
        source_node_state_run: NodeStatePipelineRun,
    ) -> None:
        """Validate one completed node-state run before optional execution."""

        if not isinstance(
            source_node_state_run,
            NodeStatePipelineRun,
        ):
            raise TypeError(
                "source_node_state_run must be a NodeStatePipelineRun."
            )

        self.validate_configuration()

        if self.stack is None:
            return

        stack = self.stack
        complete_inputs = (
            source_node_state_run
            .source_inputs
        )
        registry = (
            complete_inputs
            .compiled_relation_registry
        )

        if (
            source_node_state_run.output_dim
            != stack.hidden_dim
        ):
            raise ValueError(
                "Node-state fusion width must equal the functional stack "
                f"hidden width; observed node_state="
                f"{source_node_state_run.output_dim}, stack="
                f"{stack.hidden_dim}."
            )

        if registry.relation_names != (
            stack.relation_names
        ):
            raise ValueError(
                "Compiled relation ordering differs from the functional "
                "message-passing stack."
            )

        if registry.stable_relation_ids != (
            stack.stable_relation_ids
        ):
            raise ValueError(
                "Compiled stable relation IDs differ from the functional "
                "message-passing stack."
            )

        registry_fingerprint = (
            registry.fingerprint()
        )

        if registry_fingerprint != (
            stack
            .compiled_relation_registry_fingerprint
        ):
            raise ValueError(
                "Compiled relation registry fingerprint differs from the "
                "functional message-passing stack."
            )

        stack_device, stack_dtype = (
            _module_floating_runtime(
                stack
            )
        )

        if (
            stack_device is not None
            and stack_device
            != source_node_state_run.device
        ):
            raise ValueError(
                "Node-state output and functional stack parameters/buffers "
                "must share one device."
            )

        if (
            stack_dtype is not None
            and stack_dtype
            != source_node_state_run.dtype
        ):
            raise ValueError(
                "Node-state output and functional stack parameters/buffers "
                "must share one dtype."
            )

    # -------------------------------------------------------------------------
    # Complete execution
    # -------------------------------------------------------------------------

    def forward_with_run(
        self,
        source_node_state_run: NodeStatePipelineRun,
        *,
        functional_input_source_fingerprint: str | None = None,
        trace_policy: StackTracePolicy | None = None,
        retention_policy: (
            StackRetentionPolicy
            | str
            | None
        ) = None,
        layer_trace_policy: (
            LayerTracePolicy
            | str
            | None
        ) = None,
        audit_mode: bool | None = None,
        source_model_fingerprint: str | None = None,
        run_name: str = "message_passing_pipeline_run",
    ) -> MessagePassingPipelineRun:
        """
        Execute the configured route exactly once and retain its complete run.
        """

        _require_optional_nonempty_string(
            "functional_input_source_fingerprint",
            functional_input_source_fingerprint,
        )
        _require_optional_nonempty_string(
            "source_model_fingerprint",
            source_model_fingerprint,
        )
        _require_nonempty_string(
            "run_name",
            run_name,
        )

        self.validate_source_node_state_run(
            source_node_state_run
        )

        if self.stack is None:
            return MessagePassingPipelineRun(
                source_node_state_run=(
                    source_node_state_run
                ),
                execution_path=(
                    MessagePassingExecutionPath
                    .DISABLED_PASSTHROUGH
                ),
                final_node_state=(
                    source_node_state_run
                    .final_node_state
                ),
                functional_inputs=None,
                stack_run=None,
                run_name=run_name,
            )

        functional_inputs = (
            build_functional_message_passing_inputs(
                source_node_state_run,
                source_fingerprint=(
                    functional_input_source_fingerprint
                ),
            )
        )

        stack_run = self.stack.run_complete(
            functional_inputs,
            trace_policy=trace_policy,
            retention_policy=(
                retention_policy
            ),
            layer_trace_policy=(
                layer_trace_policy
            ),
            audit_mode=audit_mode,
            source_model_fingerprint=(
                source_model_fingerprint
            ),
        )

        if not isinstance(
            stack_run,
            FunctionalMessagePassingStackRun,
        ):
            raise TypeError(
                "FunctionalMessagePassingStack.run_complete must return a "
                "FunctionalMessagePassingStackRun."
            )

        if (
            stack_run.source_inputs
            is not functional_inputs
        ):
            raise RuntimeError(
                "FunctionalMessagePassingStack did not preserve the exact "
                "functional inputs."
            )

        if (
            stack_run.public_output.source_inputs
            is not functional_inputs
        ):
            raise RuntimeError(
                "Functional stack public output did not preserve the exact "
                "functional inputs."
            )

        if (
            stack_run.final_node_state
            is not stack_run
            .public_output
            .final_node_state
        ):
            raise RuntimeError(
                "Functional stack run and public output disagree on exact "
                "final-node-state tensor identity."
            )

        return MessagePassingPipelineRun(
            source_node_state_run=(
                source_node_state_run
            ),
            execution_path=(
                MessagePassingExecutionPath
                .FUNCTIONAL_STACK
            ),
            final_node_state=(
                stack_run.final_node_state
            ),
            functional_inputs=(
                functional_inputs
            ),
            stack_run=stack_run,
            run_name=run_name,
        )

    def forward(
        self,
        source_node_state_run: NodeStatePipelineRun,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute once and return the exact final node-state tensor."""

        return self.forward_with_run(
            source_node_state_run,
            **kwargs,
        ).final_node_state

    # Explicit semantic aliases.
    def propagate_with_run(
        self,
        source_node_state_run: NodeStatePipelineRun,
        **kwargs: Any,
    ) -> MessagePassingPipelineRun:
        return self.forward_with_run(
            source_node_state_run,
            **kwargs,
        )

    def propagate(
        self,
        source_node_state_run: NodeStatePipelineRun,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self(
            source_node_state_run,
            **kwargs,
        )

    # -------------------------------------------------------------------------
    # Architecture and lineage identities
    # -------------------------------------------------------------------------

    def architecture_dict(
        self,
    ) -> dict[str, Any]:
        stack = self.stack

        return {
            "implementation_version": (
                MESSAGE_PASSING_PIPELINE_IMPLEMENTATION_VERSION
            ),
            "component_name": (
                MESSAGE_PASSING_PIPELINE_COMPONENT_NAME
            ),
            "component_kind": (
                MESSAGE_PASSING_PIPELINE_COMPONENT_KIND
            ),
            "stage_order": list(
                MESSAGE_PASSING_PIPELINE_STAGE_ORDER
            ),
            "registered_children": list(
                MESSAGE_PASSING_PIPELINE_REGISTERED_CHILDREN
            ),
            "message_passing_enabled": (
                self.message_passing_enabled
            ),
            "execution_path": (
                self.execution_path.value
            ),
            "disabled_policy": (
                MESSAGE_PASSING_PIPELINE_DISABLED_POLICY
            ),
            "enabled_policy": (
                MESSAGE_PASSING_PIPELINE_ENABLED_POLICY
            ),
            "input_retention_policy": (
                MESSAGE_PASSING_PIPELINE_INPUT_RETENTION_POLICY
            ),
            "parameter_ownership_policy": (
                MESSAGE_PASSING_PIPELINE_PARAMETER_OWNERSHIP_POLICY
            ),
            "num_layers": self.num_layers,
            "hidden_dim": self.hidden_dim,
            "sharing_policy": (
                self.sharing_policy
            ),
            "relation_names": list(
                self.relation_names
            ),
            "stable_relation_ids": list(
                self.stable_relation_ids
            ),
            "compiled_relation_registry_fingerprint": (
                self
                .compiled_relation_registry_fingerprint
            ),
            "stack_type": (
                None
                if stack is None
                else type(
                    stack
                ).__name__
            ),
            "stack_architecture_fingerprint": (
                None
                if stack is None
                else stack
                .architecture_fingerprint()
            ),
            "scientific_interpretation": (
                MESSAGE_PASSING_PIPELINE_SCIENTIFIC_INTERPRETATION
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
        source_node_state_run: NodeStatePipelineRun,
    ) -> str:
        if not isinstance(
            source_node_state_run,
            NodeStatePipelineRun,
        ):
            raise TypeError(
                "source_node_state_run must be a NodeStatePipelineRun."
            )

        return _fingerprint(
            {
                "architecture_fingerprint": (
                    self.architecture_fingerprint()
                ),
                "parameter_fingerprint": (
                    self.parameter_fingerprint()
                ),
                "source_node_state_lineage_fingerprint": (
                    source_node_state_run
                    .lineage_fingerprint()
                ),
                "training": self.training,
            }
        )

    def extra_repr(
        self,
    ) -> str:
        return (
            f"enabled={self.message_passing_enabled}, "
            f"execution_path={self.execution_path.value!r}, "
            f"num_layers={self.num_layers}, "
            f"hidden_dim={self.hidden_dim}, "
            f"sharing_policy={self.sharing_policy!r}"
        )


# Compact alias.
OptionalMessagePassingPipeline = (
    MessagePassingPipeline
)


# =============================================================================
# Builders and thin execution helpers
# =============================================================================


def build_message_passing_pipeline(
    stack: FunctionalMessagePassingStack | None,
) -> MessagePassingPipeline:
    """Build one enabled or disabled Phase 12 message-passing pipeline."""

    return MessagePassingPipeline(
        stack=stack
    )


def run_message_passing_pipeline_with_run(
    pipeline: MessagePassingPipeline,
    source_node_state_run: NodeStatePipelineRun,
    **kwargs: Any,
) -> MessagePassingPipelineRun:
    """Execute one validated pipeline and retain the complete rich run."""

    if not isinstance(
        pipeline,
        MessagePassingPipeline,
    ):
        raise TypeError(
            "pipeline must be a MessagePassingPipeline."
        )

    return pipeline.forward_with_run(
        source_node_state_run,
        **kwargs,
    )


def run_message_passing_pipeline(
    pipeline: MessagePassingPipeline,
    source_node_state_run: NodeStatePipelineRun,
    **kwargs: Any,
) -> torch.Tensor:
    """Execute one pipeline through ordinary ``nn.Module.__call__``."""

    if not isinstance(
        pipeline,
        MessagePassingPipeline,
    ):
        raise TypeError(
            "pipeline must be a MessagePassingPipeline."
        )

    return pipeline(
        source_node_state_run,
        **kwargs,
    )


__all__ = (
    # Identity and frozen policies.
    "MESSAGE_PASSING_PIPELINE_IMPLEMENTATION_VERSION",
    "MESSAGE_PASSING_PIPELINE_COMPONENT_NAME",
    "MESSAGE_PASSING_PIPELINE_COMPONENT_KIND",
    "MESSAGE_PASSING_PIPELINE_STAGE_ORDER",
    "MESSAGE_PASSING_PIPELINE_REGISTERED_CHILDREN",
    "MESSAGE_PASSING_PIPELINE_DISABLED_POLICY",
    "MESSAGE_PASSING_PIPELINE_ENABLED_POLICY",
    "MESSAGE_PASSING_PIPELINE_INPUT_RETENTION_POLICY",
    "MESSAGE_PASSING_PIPELINE_PARAMETER_OWNERSHIP_POLICY",
    "MESSAGE_PASSING_PIPELINE_SCIENTIFIC_INTERPRETATION",
    # Functional-input assembly.
    "build_functional_message_passing_inputs",
    # Complete module.
    "MessagePassingPipeline",
    "OptionalMessagePassingPipeline",
    # Builders and execution helpers.
    "build_message_passing_pipeline",
    "run_message_passing_pipeline_with_run",
    "run_message_passing_pipeline",
)
