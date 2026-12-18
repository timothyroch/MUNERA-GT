"""
Bounded Phase 12 node-level regression readout.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                readout.py

Pipeline
--------
The readout consumes one completed ``MessagePassingPipelineRun``:

    final node state [N, H]
        -> optional hidden MLP layers
        -> regression projection [N, K]
        -> PredictionAlignment
        -> PredictionOutput
        -> ReadoutRun

Ownership
---------
This module owns:

- one bounded node-level regression head;
- exact prediction-axis construction;
- explicit run metadata attachment;
- architecture, parameter, and lineage fingerprints;
- complete ``ReadoutRun`` assembly.

It does not own:

- target or loss calculation;
- count likelihoods;
- ranking objectives;
- quantile or other uncertainty heads;
- calibration;
- reporting-bias correction;
- graph pooling;
- diagnostics;
- causal or explanation claims.

Run metadata
------------
``PredictionAlignment`` requires checkpoint, run, experiment, dataset, graph,
seed, and configuration identity. ``UrbanGraphBatch`` contains dataset and
graph metadata but not checkpoint/run identity. Therefore ``RunMetadata`` is an
explicit readout-call input and is never fabricated internally.

Bounded head policy
-------------------
Only ``PREDICTION_HEAD_REGRESSION`` is implemented here. Canonical future head
names remain configuration vocabulary, but they are rejected until their own
dedicated modules and tests exist.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Any, Final, Mapping

import torch
from torch import nn
from torch.nn import functional as functional

from ..config import (
    PredictionHeadConfig,
)
from ..constants import (
    PREDICTION_HEAD_NONNEGATIVE_REGRESSION,
    PREDICTION_HEAD_POISSON_RATE,
    PREDICTION_HEAD_REGRESSION,
)
from ..schemas import (
    PredictionAlignment,
    PredictionOutput,
    RunMetadata,
)
from .schemas import (
    MessagePassingPipelineRun,
    ReadoutRun,
)


# =============================================================================
# Module identity and frozen policies
# =============================================================================


READOUT_IMPLEMENTATION_VERSION: Final[str] = "0.1"

READOUT_COMPONENT_NAME: Final[str] = (
    "node_regression_readout"
)

READOUT_COMPONENT_KIND: Final[str] = (
    "node_level_multi_target_regression_projection"
)

READOUT_STAGE_ORDER: Final[
    tuple[str, ...]
] = (
    "source_message_passing_validation",
    "hidden_projection",
    "regression_projection",
    "prediction_alignment_assembly",
    "prediction_output_assembly",
    "completed_run_assembly",
)

READOUT_SUPPORTED_HEAD_TYPES: Final[
    tuple[str, ...]
] = (
    PREDICTION_HEAD_REGRESSION,
    PREDICTION_HEAD_NONNEGATIVE_REGRESSION,
    PREDICTION_HEAD_POISSON_RATE,
)

READOUT_ACTIVATION_NAME: Final[str] = "gelu"

READOUT_OUTPUT_TRANSFORMATION: Final[str] = (
    "identity"
)

READOUT_COUNT_RATE_POLICY: Final[str] = (
    "not_produced_by_bounded_regression_readout"
)

READOUT_RANKING_SCORE_POLICY: Final[str] = (
    "not_produced_by_bounded_regression_readout"
)

READOUT_RUN_METADATA_POLICY: Final[str] = (
    "explicit_run_metadata_required_and_checked_against_batch_metadata"
)

READOUT_ALIGNMENT_POLICY: Final[str] = (
    "preserve_exact_graph_node_hazard_temporal_target_and_contract_identity"
)

READOUT_PARAMETER_OWNERSHIP_POLICY: Final[str] = (
    "readout_owns_hidden_linear_layers_and_final_regression_projection"
)

READOUT_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_node_level_regression_output_not_causal_effect_explanation_or_"
    "calibrated_uncertainty"
)


# stage03c:count_readout_helpers
READOUT_NONNEGATIVE_OUTPUT_TRANSFORMATION: Final[str] = "softplus"
READOUT_POISSON_OUTPUT_TRANSFORMATION: Final[str] = "softplus_positive_rate"


def _output_transformation_for_head(head_type: str) -> str:
    if head_type == PREDICTION_HEAD_REGRESSION:
        return READOUT_OUTPUT_TRANSFORMATION
    if head_type == PREDICTION_HEAD_NONNEGATIVE_REGRESSION:
        return READOUT_NONNEGATIVE_OUTPUT_TRANSFORMATION
    if head_type == PREDICTION_HEAD_POISSON_RATE:
        return READOUT_POISSON_OUTPUT_TRANSFORMATION
    raise NotImplementedError(f"Unsupported readout head type {head_type!r}.")


def _count_rate_policy_for_head(head_type: str) -> str:
    if head_type == PREDICTION_HEAD_POISSON_RATE:
        return "prediction_mean_is_positive_poisson_rate"
    return READOUT_COUNT_RATE_POLICY


def _transform_readout_output(
    latent_output: torch.Tensor,
    *,
    head_type: str,
) -> torch.Tensor:
    if head_type == PREDICTION_HEAD_REGRESSION:
        return latent_output
    if head_type == PREDICTION_HEAD_NONNEGATIVE_REGRESSION:
        return functional.softplus(latent_output)
    if head_type == PREDICTION_HEAD_POISSON_RATE:
        epsilon = torch.finfo(latent_output.dtype).eps
        return functional.softplus(latent_output) + epsilon
    raise NotImplementedError(f"Unsupported readout head type {head_type!r}.")

READOUT_RESERVED_OUTPUT_METADATA_KEYS: Final[
    tuple[str, ...]
] = (
    "readout_component_name",
    "readout_implementation_version",
    "readout_architecture_fingerprint",
    "readout_parameter_fingerprint",
    "readout_lineage_fingerprint",
    "source_message_passing_lineage_fingerprint",
    "head_type",
    "input_dim",
    "num_targets",
    "target_names",
    "target_horizons",
    "output_transformation",
    "higher_is_riskier",
    "scientific_interpretation",
)


# =============================================================================
# Generic helpers
# =============================================================================


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            int,
        )
    ):
        raise TypeError(
            f"{name} must be an integer."
        )

    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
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


def _immutable_metadata(
    name: str,
    value: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType(
            {}
        )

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

    return MappingProxyType(
        dict(
            value
        )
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


def _prediction_config_dict(
    config: PredictionHeadConfig,
) -> dict[str, Any]:
    if not isinstance(
        config,
        PredictionHeadConfig,
    ):
        raise TypeError(
            "config must be a PredictionHeadConfig."
        )

    payload: dict[str, Any] = {}

    for field in dataclass_fields(
        config
    ):
        value = getattr(
            config,
            field.name,
        )

        if isinstance(
            value,
            tuple,
        ):
            payload[field.name] = list(
                value
            )
        else:
            payload[field.name] = value

    return payload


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


def _require_float_matrix(
    name: str,
    value: torch.Tensor,
    *,
    expected_rows: int | None = None,
    expected_columns: int | None = None,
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
            f"{name} must have shape [items, features]."
        )

    if (
        expected_rows is not None
        and int(
            value.shape[0]
        )
        != expected_rows
    ):
        raise ValueError(
            f"{name} must contain {expected_rows} rows; "
            f"observed {int(value.shape[0])}."
        )

    if (
        expected_columns is not None
        and int(
            value.shape[1]
        )
        != expected_columns
    ):
        raise ValueError(
            f"{name} must contain {expected_columns} columns; "
            f"observed {int(value.shape[1])}."
        )

    if int(
        value.shape[1]
    ) <= 0:
        raise ValueError(
            f"{name} must contain at least one feature."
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


# =============================================================================
# Prediction alignment and output assembly
# =============================================================================


def validate_readout_run_metadata(
    source_message_passing_run: MessagePassingPipelineRun,
    run_metadata: RunMetadata,
) -> None:
    """
    Validate explicit prediction provenance against source batch metadata.
    """

    if not isinstance(
        source_message_passing_run,
        MessagePassingPipelineRun,
    ):
        raise TypeError(
            "source_message_passing_run must be a "
            "MessagePassingPipelineRun."
        )

    if not isinstance(
        run_metadata,
        RunMetadata,
    ):
        raise TypeError(
            "run_metadata must be RunMetadata."
        )

    run_metadata.validate()

    graph = (
        source_message_passing_run
        .source_node_state_run
        .source_inputs
        .source_graph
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
            "run_metadata.experiment_name must match the source graph batch "
            "experiment name when one is declared."
        )


def validate_readout_target_contract(
    source_message_passing_run: MessagePassingPipelineRun,
    config: PredictionHeadConfig,
) -> None:
    """Validate the configured output axis against graph declarations."""

    if not isinstance(
        source_message_passing_run,
        MessagePassingPipelineRun,
    ):
        raise TypeError(
            "source_message_passing_run must be a "
            "MessagePassingPipelineRun."
        )

    if not isinstance(
        config,
        PredictionHeadConfig,
    ):
        raise TypeError(
            "config must be a PredictionHeadConfig."
        )

    graph = (
        source_message_passing_run
        .source_node_state_run
        .source_inputs
        .source_graph
    )

    if graph.target_names:
        if graph.target_names != (
            config.target_names
        ):
            raise ValueError(
                "source_graph.target_names must exactly match "
                "PredictionHeadConfig.target_names."
            )

        if graph.target_horizons != (
            config.target_horizons
        ):
            raise ValueError(
                "source_graph.target_horizons must exactly match "
                "PredictionHeadConfig.target_horizons."
            )

    if (
        graph.targets is not None
        and int(
            graph.targets.shape[1]
        )
        != config.num_targets
    ):
        raise ValueError(
            "source_graph.targets width must equal "
            "PredictionHeadConfig.num_targets."
        )


def build_prediction_alignment(
    source_message_passing_run: MessagePassingPipelineRun,
    *,
    config: PredictionHeadConfig,
    run_metadata: RunMetadata,
) -> PredictionAlignment:
    """
    Build exact prediction interpretation metadata from the source graph.
    """

    validate_readout_run_metadata(
        source_message_passing_run,
        run_metadata,
    )
    validate_readout_target_contract(
        source_message_passing_run,
        config,
    )

    graph = (
        source_message_passing_run
        .source_node_state_run
        .source_inputs
        .source_graph
    )
    temporal = graph.temporal

    alignment = PredictionAlignment(
        external_node_ids=(
            graph.external_node_ids
        ),
        node_batch_index=(
            graph.node_batch_index
        ),
        hazard_ids=graph.hazard_ids,
        hazard_scope=graph.hazard_scope,
        origin_time=temporal.origin_time,
        target_names=config.target_names,
        target_horizons=(
            config.target_horizons
        ),
        run_metadata=run_metadata,
        contract_versions=(
            graph.contract_versions
        ),
        target_start_time_by_graph_target=(
            temporal
            .target_start_time_by_graph_target
        ),
        target_end_time_by_graph_target=(
            temporal
            .target_end_time_by_graph_target
        ),
    )

    alignment.validate(
        num_nodes=(
            source_message_passing_run
            .node_count
        ),
        num_targets=config.num_targets,
    )

    if (
        alignment.node_batch_index
        is not graph.node_batch_index
    ):
        raise RuntimeError(
            "PredictionAlignment did not preserve exact graph "
            "node_batch_index tensor identity."
        )

    if (
        alignment.hazard_ids
        is not graph.hazard_ids
    ):
        raise RuntimeError(
            "PredictionAlignment did not preserve exact graph hazard_ids "
            "tensor identity."
        )

    if (
        alignment.contract_versions
        is not graph.contract_versions
    ):
        raise RuntimeError(
            "PredictionAlignment did not preserve exact graph contract "
            "versions."
        )

    return alignment


# stage03c:prediction_output_assembly
def assemble_regression_prediction_output(
    *,
    source_message_passing_run: MessagePassingPipelineRun,
    prediction_mean: torch.Tensor,
    config: PredictionHeadConfig,
    run_metadata: RunMetadata,
    metadata: Mapping[str, Any] | None = None,
) -> PredictionOutput:
    "Assemble regression, nonnegative-regression, or Poisson-rate output."

    _require_float_matrix(
        "prediction_mean",
        prediction_mean,
        expected_rows=source_message_passing_run.node_count,
        expected_columns=config.num_targets,
    )
    if prediction_mean.device != source_message_passing_run.device:
        raise ValueError(
            "prediction_mean and source message-passing state must share one "
            "device."
        )
    if prediction_mean.dtype != source_message_passing_run.dtype:
        raise ValueError(
            "prediction_mean and source message-passing state must share one "
            "dtype."
        )
    if config.head_type in (
        PREDICTION_HEAD_NONNEGATIVE_REGRESSION,
        PREDICTION_HEAD_POISSON_RATE,
    ) and bool((prediction_mean < 0).any().item()):
        raise ValueError(
            "Count-compatible readout prediction_mean must be nonnegative."
        )

    alignment = build_prediction_alignment(
        source_message_passing_run,
        config=config,
        run_metadata=run_metadata,
    )
    immutable_metadata = _immutable_metadata("metadata", metadata)
    count_rate = (
        prediction_mean
        if config.head_type == PREDICTION_HEAD_POISSON_RATE
        else None
    )
    return PredictionOutput(
        prediction_mean=prediction_mean,
        alignment=alignment,
        count_rate=count_rate,
        ranking_score=None,
        output_transformation=_output_transformation_for_head(config.head_type),
        higher_is_riskier=config.higher_is_riskier,
        metadata=immutable_metadata,
    )

# =============================================================================
# Bounded node-level regression readout
# =============================================================================


class NodeRegressionReadout(
    nn.Module
):
    """
    Configurable node-level MLP regression head.

    Hidden layers use GELU followed by the configured dropout. An empty
    ``hidden_dims`` tuple produces a direct linear projection.
    """

    config: PredictionHeadConfig
    input_dim: int

    hidden_layers: nn.ModuleList
    hidden_dropouts: nn.ModuleList
    output_layer: nn.Linear

    def __init__(
        self,
        *,
        input_dim: int,
        config: PredictionHeadConfig,
    ) -> None:
        super().__init__()

        _require_positive_int(
            "input_dim",
            input_dim,
        )

        if not isinstance(
            config,
            PredictionHeadConfig,
        ):
            raise TypeError(
                "config must be a PredictionHeadConfig."
            )

        config.validate()

        if config.head_type not in (
            READOUT_SUPPORTED_HEAD_TYPES
        ):
            raise NotImplementedError(
                "Prediction head type "
                f"{config.head_type!r} is not implemented by "
                "NodeRegressionReadout. Supported types: "
                f"{READOUT_SUPPORTED_HEAD_TYPES!r}."
            )

        self.input_dim = input_dim
        self.config = config

        hidden_layers: list[
            nn.Linear
        ] = []
        hidden_dropouts: list[
            nn.Dropout
        ] = []

        current_dim = input_dim

        for hidden_dim in (
            config.hidden_dims
        ):
            hidden_layers.append(
                nn.Linear(
                    current_dim,
                    hidden_dim,
                    bias=True,
                )
            )
            hidden_dropouts.append(
                nn.Dropout(
                    p=config.dropout
                )
            )
            current_dim = hidden_dim

        self.hidden_layers = (
            nn.ModuleList(
                hidden_layers
            )
        )
        self.hidden_dropouts = (
            nn.ModuleList(
                hidden_dropouts
            )
        )
        self.output_layer = nn.Linear(
            current_dim,
            config.num_targets,
            bias=config.output_bias,
        )

        self.validate_configuration()

    # -------------------------------------------------------------------------
    # Stable architecture inspection
    # -------------------------------------------------------------------------

    @property
    def head_type(
        self,
    ) -> str:
        return self.config.head_type

    @property
    def num_targets(
        self,
    ) -> int:
        return self.config.num_targets

    @property
    def output_dim(
        self,
    ) -> int:
        return self.num_targets

    @property
    def target_names(
        self,
    ) -> tuple[str, ...]:
        return self.config.target_names

    @property
    def target_horizons(
        self,
    ) -> tuple[str, ...]:
        return self.config.target_horizons

    @property
    def hidden_dims(
        self,
    ) -> tuple[int, ...]:
        return self.config.hidden_dims

    @property
    def dropout(
        self,
    ) -> float:
        return self.config.dropout

    @property
    def output_bias(
        self,
    ) -> bool:
        return self.config.output_bias

    @property
    def higher_is_riskier(
        self,
    ) -> bool:
        return self.config.higher_is_riskier

    @property
    def device(
        self,
    ) -> torch.device:
        return self.output_layer.weight.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.output_layer.weight.dtype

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

    # -------------------------------------------------------------------------
    # Configuration and source validation
    # -------------------------------------------------------------------------

    def validate_configuration(
        self,
    ) -> None:
        self.config.validate()

        if self.head_type not in (
            READOUT_SUPPORTED_HEAD_TYPES
        ):
            raise NotImplementedError(
                f"Unsupported readout head type {self.head_type!r}."
            )

        if len(
            self.hidden_layers
        ) != len(
            self.hidden_dims
        ):
            raise ValueError(
                "hidden_layers count differs from config.hidden_dims."
            )

        if len(
            self.hidden_dropouts
        ) != len(
            self.hidden_dims
        ):
            raise ValueError(
                "hidden_dropouts count differs from config.hidden_dims."
            )

        expected_input_dim = (
            self.input_dim
        )

        for index, (
            layer,
            dropout,
            hidden_dim,
        ) in enumerate(
            zip(
                self.hidden_layers,
                self.hidden_dropouts,
                self.hidden_dims,
                strict=True,
            )
        ):
            if not isinstance(
                layer,
                nn.Linear,
            ):
                raise TypeError(
                    f"hidden_layers[{index}] must be nn.Linear."
                )

            if layer.in_features != (
                expected_input_dim
            ):
                raise ValueError(
                    f"hidden_layers[{index}].in_features differs from the "
                    "readout architecture."
                )

            if layer.out_features != (
                hidden_dim
            ):
                raise ValueError(
                    f"hidden_layers[{index}].out_features differs from "
                    "config.hidden_dims."
                )

            if not isinstance(
                dropout,
                nn.Dropout,
            ):
                raise TypeError(
                    f"hidden_dropouts[{index}] must be nn.Dropout."
                )

            if dropout.p != self.dropout:
                raise ValueError(
                    f"hidden_dropouts[{index}].p differs from config.dropout."
                )

            expected_input_dim = (
                hidden_dim
            )

        if (
            self.output_layer.in_features
            != expected_input_dim
        ):
            raise ValueError(
                "output_layer.in_features differs from the final hidden "
                "width."
            )

        if (
            self.output_layer.out_features
            != self.num_targets
        ):
            raise ValueError(
                "output_layer.out_features must equal config.num_targets."
            )

        observed_bias = (
            self.output_layer.bias
            is not None
        )

        if observed_bias != (
            self.output_bias
        ):
            raise ValueError(
                "output_layer bias presence differs from config.output_bias."
            )

        parameter_devices = {
            parameter.device
            for parameter in self.parameters()
        }
        parameter_dtypes = {
            parameter.dtype
            for parameter in self.parameters()
            if parameter.dtype.is_floating_point
        }

        if len(
            parameter_devices
        ) != 1:
            raise ValueError(
                "Readout parameters must share one device."
            )

        if len(
            parameter_dtypes
        ) != 1:
            raise ValueError(
                "Readout floating parameters must share one dtype."
            )

        self.assert_finite_parameters()

    def validate_source_message_passing_run(
        self,
        source_message_passing_run: MessagePassingPipelineRun,
        *,
        run_metadata: RunMetadata,
    ) -> None:
        if not isinstance(
            source_message_passing_run,
            MessagePassingPipelineRun,
        ):
            raise TypeError(
                "source_message_passing_run must be a "
                "MessagePassingPipelineRun."
            )

        self.validate_configuration()

        source_state = (
            source_message_passing_run
            .final_node_state
        )

        _require_float_matrix(
            "source_message_passing_run.final_node_state",
            source_state,
            expected_rows=(
                source_message_passing_run
                .node_count
            ),
            expected_columns=self.input_dim,
        )

        if source_state.device != self.device:
            raise ValueError(
                "Source node state and NodeRegressionReadout must share "
                "one device."
            )

        if source_state.dtype != self.dtype:
            raise ValueError(
                "Source node state and NodeRegressionReadout must share "
                "one dtype."
            )

        validate_readout_run_metadata(
            source_message_passing_run,
            run_metadata,
        )
        validate_readout_target_contract(
            source_message_passing_run,
            self.config,
        )

    def assert_finite_parameters(
        self,
    ) -> None:
        for name, parameter in (
            self.named_parameters()
        ):
            if not bool(
                torch.isfinite(
                    parameter
                ).all().item()
            ):
                raise FloatingPointError(
                    f"Readout parameter {name!r} contains non-finite values."
                )

    # -------------------------------------------------------------------------
    # Numerical execution
    # -------------------------------------------------------------------------

    # stage03c:count_aware_predict_tensor
    def predict_tensor(
        self,
        source_node_state: torch.Tensor,
    ) -> torch.Tensor:
        "Apply the configured node-level output head."

        _require_float_matrix(
            "source_node_state",
            source_node_state,
            expected_columns=self.input_dim,
        )
        if source_node_state.device != self.device:
            raise ValueError(
                "source_node_state and readout parameters must share one device."
            )
        if source_node_state.dtype != self.dtype:
            raise ValueError(
                "source_node_state and readout parameters must share one dtype."
            )

        hidden = source_node_state
        for layer, dropout in zip(
            self.hidden_layers,
            self.hidden_dropouts,
            strict=True,
        ):
            hidden = functional.gelu(layer(hidden))
            hidden = dropout(hidden)

        latent_output = self.output_layer(hidden)
        prediction_mean = _transform_readout_output(
            latent_output,
            head_type=self.head_type,
        )
        _require_float_matrix(
            "prediction_mean",
            prediction_mean,
            expected_rows=int(source_node_state.shape[0]),
            expected_columns=self.num_targets,
        )
        return prediction_mean

    def forward_with_run(
        self,
        source_message_passing_run: MessagePassingPipelineRun,
        *,
        run_metadata: RunMetadata,
        extra_output_metadata: Mapping[str, Any] | None = None,
        run_name: str = "readout_run",
    ) -> ReadoutRun:
        """Execute the readout exactly once and retain its complete run."""

        _require_nonempty_string(
            "run_name",
            run_name,
        )

        self.validate_source_message_passing_run(
            source_message_passing_run,
            run_metadata=run_metadata,
        )

        extra_metadata = _immutable_metadata(
            "extra_output_metadata",
            extra_output_metadata,
        )

        conflicts = sorted(
            set(
                extra_metadata
            )
            & set(
                READOUT_RESERVED_OUTPUT_METADATA_KEYS
            )
        )

        if conflicts:
            raise ValueError(
                "extra_output_metadata cannot replace reserved readout keys: "
                f"{conflicts}."
            )

        source_node_state = (
            source_message_passing_run
            .final_node_state
        )

        prediction_mean = self.predict_tensor(
            source_node_state
        )

        architecture_fingerprint = (
            self.architecture_fingerprint()
        )
        parameter_fingerprint = (
            self.parameter_fingerprint()
        )
        lineage_fingerprint = (
            self.lineage_fingerprint(
                source_message_passing_run,
                run_metadata=run_metadata,
            )
        )

        metadata = {
            "readout_component_name": (
                READOUT_COMPONENT_NAME
            ),
            "readout_implementation_version": (
                READOUT_IMPLEMENTATION_VERSION
            ),
            "readout_architecture_fingerprint": (
                architecture_fingerprint
            ),
            "readout_parameter_fingerprint": (
                parameter_fingerprint
            ),
            "readout_lineage_fingerprint": (
                lineage_fingerprint
            ),
            "source_message_passing_lineage_fingerprint": (
                source_message_passing_run
                .lineage_fingerprint()
            ),
            "head_type": self.head_type,
            "input_dim": self.input_dim,
            "num_targets": self.num_targets,
            "target_names": list(
                self.target_names
            ),
            "target_horizons": list(
                self.target_horizons
            ),
            "output_transformation": (
                _output_transformation_for_head(self.head_type)
            ),
            "higher_is_riskier": (
                self.higher_is_riskier
            ),
            "scientific_interpretation": (
                READOUT_SCIENTIFIC_INTERPRETATION
            ),
            **dict(
                extra_metadata
            ),
        }

        public_output = (
            assemble_regression_prediction_output(
                source_message_passing_run=(
                    source_message_passing_run
                ),
                prediction_mean=(
                    prediction_mean
                ),
                config=self.config,
                run_metadata=run_metadata,
                metadata=metadata,
            )
        )

        if (
            public_output.prediction_mean
            is not prediction_mean
        ):
            raise RuntimeError(
                "PredictionOutput did not preserve exact prediction tensor "
                "identity."
            )

        return ReadoutRun(
            source_message_passing_run=(
                source_message_passing_run
            ),
            source_node_state=(
                source_node_state
            ),
            public_output=public_output,
            readout_architecture_fingerprint=(
                architecture_fingerprint
            ),
            readout_parameter_fingerprint=(
                parameter_fingerprint
            ),
            readout_lineage_fingerprint=(
                lineage_fingerprint
            ),
            run_name=run_name,
        )

    def forward(
        self,
        source_message_passing_run: MessagePassingPipelineRun,
        *,
        run_metadata: RunMetadata,
        extra_output_metadata: Mapping[str, Any] | None = None,
        run_name: str = "readout_run",
    ) -> PredictionOutput:
        """Execute once and return the existing public prediction contract."""

        return self.forward_with_run(
            source_message_passing_run,
            run_metadata=run_metadata,
            extra_output_metadata=(
                extra_output_metadata
            ),
            run_name=run_name,
        ).public_output

    # Explicit semantic aliases.
    def read_with_run(
        self,
        source_message_passing_run: MessagePassingPipelineRun,
        *,
        run_metadata: RunMetadata,
        extra_output_metadata: Mapping[str, Any] | None = None,
        run_name: str = "readout_run",
    ) -> ReadoutRun:
        return self.forward_with_run(
            source_message_passing_run,
            run_metadata=run_metadata,
            extra_output_metadata=(
                extra_output_metadata
            ),
            run_name=run_name,
        )

    def read(
        self,
        source_message_passing_run: MessagePassingPipelineRun,
        *,
        run_metadata: RunMetadata,
        extra_output_metadata: Mapping[str, Any] | None = None,
        run_name: str = "readout_run",
    ) -> PredictionOutput:
        return self(
            source_message_passing_run,
            run_metadata=run_metadata,
            extra_output_metadata=(
                extra_output_metadata
            ),
            run_name=run_name,
        )

    # -------------------------------------------------------------------------
    # Architecture and lineage identities
    # -------------------------------------------------------------------------

    def architecture_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "implementation_version": (
                READOUT_IMPLEMENTATION_VERSION
            ),
            "component_name": (
                READOUT_COMPONENT_NAME
            ),
            "component_kind": (
                READOUT_COMPONENT_KIND
            ),
            "stage_order": list(
                READOUT_STAGE_ORDER
            ),
            "supported_head_types": list(
                READOUT_SUPPORTED_HEAD_TYPES
            ),
            "head_type": self.head_type,
            "input_dim": self.input_dim,
            "hidden_dims": list(
                self.hidden_dims
            ),
            "activation": (
                READOUT_ACTIVATION_NAME
            ),
            "dropout": self.dropout,
            "num_targets": self.num_targets,
            "target_names": list(
                self.target_names
            ),
            "target_horizons": list(
                self.target_horizons
            ),
            "output_bias": (
                self.output_bias
            ),
            "higher_is_riskier": (
                self.higher_is_riskier
            ),
            "output_transformation": (
                _output_transformation_for_head(self.head_type)
            ),
            "count_rate_policy": (
                _count_rate_policy_for_head(self.head_type)
            ),
            "ranking_score_policy": (
                READOUT_RANKING_SCORE_POLICY
            ),
            "run_metadata_policy": (
                READOUT_RUN_METADATA_POLICY
            ),
            "alignment_policy": (
                READOUT_ALIGNMENT_POLICY
            ),
            "parameter_ownership_policy": (
                READOUT_PARAMETER_OWNERSHIP_POLICY
            ),
            "prediction_config": (
                _prediction_config_dict(
                    self.config
                )
            ),
            "parameter_count": (
                self.parameter_count
            ),
            "trainable_parameter_count": (
                self
                .trainable_parameter_count
            ),
            "scientific_interpretation": (
                READOUT_SCIENTIFIC_INTERPRETATION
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
        source_message_passing_run: MessagePassingPipelineRun,
        *,
        run_metadata: RunMetadata,
    ) -> str:
        if not isinstance(
            source_message_passing_run,
            MessagePassingPipelineRun,
        ):
            raise TypeError(
                "source_message_passing_run must be a "
                "MessagePassingPipelineRun."
            )

        validate_readout_run_metadata(
            source_message_passing_run,
            run_metadata,
        )

        return _fingerprint(
            {
                "architecture_fingerprint": (
                    self.architecture_fingerprint()
                ),
                "parameter_fingerprint": (
                    self.parameter_fingerprint()
                ),
                "source_message_passing_lineage_fingerprint": (
                    source_message_passing_run
                    .lineage_fingerprint()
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
            f"input_dim={self.input_dim}, "
            f"hidden_dims={self.hidden_dims}, "
            f"num_targets={self.num_targets}, "
            f"dropout={self.dropout}, "
            f"output_bias={self.output_bias}, "
            f"higher_is_riskier={self.higher_is_riskier}"
        )


# Compact aliases.
RegressionReadout = NodeRegressionReadout
ModelReadout = NodeRegressionReadout


# =============================================================================
# Builders and thin execution helpers
# =============================================================================


def build_node_regression_readout(
    *,
    input_dim: int,
    config: PredictionHeadConfig,
) -> NodeRegressionReadout:
    """Build one bounded node-level regression readout."""

    return NodeRegressionReadout(
        input_dim=input_dim,
        config=config,
    )


def run_readout_with_run(
    readout: NodeRegressionReadout,
    source_message_passing_run: MessagePassingPipelineRun,
    *,
    run_metadata: RunMetadata,
    extra_output_metadata: Mapping[str, Any] | None = None,
    run_name: str = "readout_run",
) -> ReadoutRun:
    """Execute one readout and retain its complete rich run."""

    if not isinstance(
        readout,
        NodeRegressionReadout,
    ):
        raise TypeError(
            "readout must be a NodeRegressionReadout."
        )

    return readout.forward_with_run(
        source_message_passing_run,
        run_metadata=run_metadata,
        extra_output_metadata=(
            extra_output_metadata
        ),
        run_name=run_name,
    )


def run_readout(
    readout: NodeRegressionReadout,
    source_message_passing_run: MessagePassingPipelineRun,
    *,
    run_metadata: RunMetadata,
    extra_output_metadata: Mapping[str, Any] | None = None,
    run_name: str = "readout_run",
) -> PredictionOutput:
    """Execute one readout through ordinary ``nn.Module.__call__``."""

    if not isinstance(
        readout,
        NodeRegressionReadout,
    ):
        raise TypeError(
            "readout must be a NodeRegressionReadout."
        )

    return readout(
        source_message_passing_run,
        run_metadata=run_metadata,
        extra_output_metadata=(
            extra_output_metadata
        ),
        run_name=run_name,
    )


__all__ = (
    # Identity and frozen policies.
    "READOUT_IMPLEMENTATION_VERSION",
    "READOUT_COMPONENT_NAME",
    "READOUT_COMPONENT_KIND",
    "READOUT_STAGE_ORDER",
    "READOUT_SUPPORTED_HEAD_TYPES",
    "READOUT_ACTIVATION_NAME",
    "READOUT_OUTPUT_TRANSFORMATION",
    "READOUT_COUNT_RATE_POLICY",
    "READOUT_RANKING_SCORE_POLICY",
    "READOUT_RUN_METADATA_POLICY",
    "READOUT_ALIGNMENT_POLICY",
    "READOUT_PARAMETER_OWNERSHIP_POLICY",
    "READOUT_SCIENTIFIC_INTERPRETATION",
    "READOUT_RESERVED_OUTPUT_METADATA_KEYS",
    # Validation and assembly.
    "validate_readout_run_metadata",
    "validate_readout_target_contract",
    "build_prediction_alignment",
    "assemble_regression_prediction_output",
    # Complete module.
    "NodeRegressionReadout",
    "RegressionReadout",
    "ModelReadout",
    # Builders and execution helpers.
    "build_node_regression_readout",
    "run_readout_with_run",
    "run_readout",
)
