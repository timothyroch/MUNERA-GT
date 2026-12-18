"""
Cross-subsystem input validation for Phase 12 complete model assembly.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            model/
                input_validation.py

Purpose
-------
The owning schemas already validate their local tensor and metadata contracts.
This module validates only the agreements that become visible when the complete
model composes those contracts:

- current node representation versus historical node rows;
- exact node ordering and packed-graph membership;
- shared runtime device and floating dtype;
- node-aligned hazard-query identity versus graph hazards;
- graph relation indices versus the compiled relation registry;
- optional relation-family and hazard-prior compatibility;
- optional readout target declarations.

The validator performs no encoding, pooling, retrieval, fusion, message passing,
readout, loss calculation, or diagnostics.

Bounded Phase 12 policies
-------------------------
The first complete-model assembly accepts current node representations from:

- ``UrbanGraphBatch.node_state``; or
- ``UrbanGraphBatch.node_features``.

Heterogeneous ``node_feature_blocks`` remain a recognized upstream graph
contract, but Phase 12 does not silently concatenate or project them. A
dedicated type-aware current-state pipeline is required before that path can be
enabled.

The first complete-model assembly also requires a node-aligned hazard query
whose source graph-level stable hazard IDs exactly match the graph batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from enum import StrEnum
from hashlib import sha256
import json
from typing import Any, Final, Mapping, Self

import torch

from ..constants import (
    SCOPE_GRAPH,
)
from ..hazard.hazard_embeddings import (
    NodeAlignedHazardEmbeddingLookup,
)
from .schemas import (
    CompleteModelInputs,
)


# =============================================================================
# Module identity and bounded policies
# =============================================================================


MODEL_INPUT_VALIDATION_VERSION: Final[str] = "0.1"

COMPLETE_MODEL_INPUT_VALIDATION_REPORT_SCHEMA_VERSION: Final[str] = "0.1"

MODEL_INPUT_VALIDATION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "cross_subsystem_software_contract_validation_not_data_quality_causal_"
    "validity_or_leakage_proof"
)

TYPED_NODE_FEATURE_BLOCKS_NOT_SUPPORTED_MESSAGE: Final[str] = (
    "Phase 12 complete-model assembly does not yet support "
    "UrbanGraphBatch.node_feature_blocks. A dedicated type-aware current-state "
    "projection pipeline is required."
)


class CurrentNodeRepresentationSource(StrEnum):
    """Supported source of the current dense node representation."""

    NODE_STATE = "node_state"
    NODE_FEATURES = "node_features"


CANONICAL_CURRENT_NODE_REPRESENTATION_SOURCES: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in CurrentNodeRepresentationSource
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


def _require_unique_strings(
    name: str,
    values: tuple[str, ...],
    *,
    allow_empty: bool,
) -> None:
    if not isinstance(
        values,
        tuple,
    ):
        raise TypeError(
            f"{name} must be a tuple."
        )

    if not values and not allow_empty:
        raise ValueError(
            f"{name} must not be empty."
        )

    for index, value in enumerate(
        values
    ):
        _require_nonempty_string(
            f"{name}[{index}]",
            value,
        )

    if len(values) != len(
        set(
            values
        )
    ):
        raise ValueError(
            f"{name} must contain unique values."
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

    if int(
        value.shape[1]
    ) <= 0:
        raise ValueError(
            f"{name} must contain at least one feature."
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


def _require_same_device(
    tensors: Mapping[
        str,
        torch.Tensor | None,
    ],
) -> torch.device:
    observed = {
        name: tensor.device
        for name, tensor in tensors.items()
        if tensor is not None
    }

    if not observed:
        raise ValueError(
            "At least one tensor is required for device validation."
        )

    devices = set(
        observed.values()
    )

    if len(devices) != 1:
        details = ", ".join(
            f"{name}={device}"
            for name, device in observed.items()
        )
        raise ValueError(
            "Complete-model tensors must share one device. "
            f"Observed: {details}."
        )

    return next(
        iter(
            devices
        )
    )


def _require_same_float_dtype(
    tensors: Mapping[
        str,
        torch.Tensor | None,
    ],
) -> torch.dtype:
    observed = {
        name: tensor.dtype
        for name, tensor in tensors.items()
        if (
            tensor is not None
            and tensor.dtype.is_floating_point
        )
    }

    if not observed:
        raise ValueError(
            "At least one floating tensor is required for dtype validation."
        )

    dtypes = set(
        observed.values()
    )

    if len(dtypes) != 1:
        details = ", ".join(
            f"{name}={dtype}"
            for name, dtype in observed.items()
        )
        raise ValueError(
            "Complete-model floating tensors must share one dtype. "
            f"Observed: {details}."
        )

    return next(
        iter(
            dtypes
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


# =============================================================================
# Current node-representation resolution
# =============================================================================


def resolve_current_node_representation(
    source_inputs: CompleteModelInputs,
) -> tuple[
    torch.Tensor,
    CurrentNodeRepresentationSource,
]:
    """
    Resolve the exact dense current-state tensor used by Phase 12.

    The returned tensor is never copied, detached, cast, or moved.
    """

    if not isinstance(
        source_inputs,
        CompleteModelInputs,
    ):
        raise TypeError(
            "source_inputs must be CompleteModelInputs."
        )

    graph = source_inputs.source_graph

    if graph.node_feature_blocks:
        raise NotImplementedError(
            TYPED_NODE_FEATURE_BLOCKS_NOT_SUPPORTED_MESSAGE
        )

    if graph.node_state is not None:
        values = graph.node_state
        source = (
            CurrentNodeRepresentationSource
            .NODE_STATE
        )
    elif graph.node_features is not None:
        values = graph.node_features
        source = (
            CurrentNodeRepresentationSource
            .NODE_FEATURES
        )
    else:
        raise ValueError(
            "Complete-model assembly requires graph.node_state or "
            "graph.node_features."
        )

    _require_float_matrix(
        f"source_graph.{source.value}",
        values,
        expected_rows=graph.num_nodes,
    )

    return values, source


# =============================================================================
# Cross-subsystem validation helpers
# =============================================================================


def _validate_graph_history_alignment(
    source_inputs: CompleteModelInputs,
    *,
    current_node_representation: torch.Tensor,
) -> bool:
    graph = source_inputs.source_graph
    history = source_inputs.source_history

    if graph.num_nodes != history.node_count:
        raise ValueError(
            "source_graph and source_history must contain the same number "
            "of node rows. "
            f"Observed graph={graph.num_nodes}, history={history.node_count}."
        )

    if graph.external_node_ids != history.node_ids:
        raise ValueError(
            "source_graph.external_node_ids must exactly match "
            "source_history.node_ids in the same order."
        )

    if graph.batch_size != history.graph_count:
        raise ValueError(
            "source_graph and source_history must contain the same packed "
            "graph count. "
            f"Observed graph={graph.batch_size}, history={history.graph_count}."
        )

    if (
        graph.node_batch_index.device
        != history.node_batch_index.device
    ):
        raise ValueError(
            "source_graph.node_batch_index and "
            "source_history.node_batch_index must share one device."
        )

    if not torch.equal(
        graph.node_batch_index,
        history.node_batch_index,
    ):
        raise ValueError(
            "source_graph.node_batch_index must exactly match "
            "source_history.node_batch_index."
        )

    mirrored_history_present = (
        graph.history_sequences is not None
    )

    if mirrored_history_present:
        if (
            graph.history_sequences
            is not history.history
        ):
            raise ValueError(
                "When source_graph.history_sequences is populated, it must "
                "preserve the exact source_history.history tensor identity."
            )

        if (
            graph.history_mask is not None
            and graph.history_mask
            is not history.timestep_mask
        ):
            raise ValueError(
                "When source_graph.history_mask is populated, it must "
                "preserve the exact source_history.timestep_mask tensor "
                "identity."
            )

        if (
            graph.history_feature_names
            and graph.history_feature_names
            != history.feature_names
        ):
            raise ValueError(
                "source_graph.history_feature_names must match "
                "source_history.feature_names."
            )

    runtime_float_tensors = {
        "current_node_representation": (
            current_node_representation
        ),
        "source_history.history": history.history,
    }

    _require_same_device(
        {
            **runtime_float_tensors,
            "source_graph.node_batch_index": (
                graph.node_batch_index
            ),
            "source_history.timestep_mask": (
                history.timestep_mask
            ),
        }
    )
    _require_same_float_dtype(
        runtime_float_tensors
    )

    return mirrored_history_present


def _validate_node_aligned_hazard_query(
    source_inputs: CompleteModelInputs,
    *,
    current_node_representation: torch.Tensor,
) -> None:
    graph = source_inputs.source_graph
    history = source_inputs.source_history
    hazard_query = source_inputs.source_hazard_query
    source_embedding = hazard_query.source_embedding

    if graph.hazard_scope != SCOPE_GRAPH:
        raise ValueError(
            "The bounded Phase 12 model requires "
            "source_graph.hazard_scope='graph'."
        )

    if not isinstance(
        source_embedding,
        NodeAlignedHazardEmbeddingLookup,
    ):
        raise TypeError(
            "source_hazard_query.source_embedding must be a "
            "NodeAlignedHazardEmbeddingLookup for Phase 12 complete-model "
            "assembly."
        )

    if hazard_query.item_count != graph.num_nodes:
        raise ValueError(
            "The node-aligned hazard query must contain exactly one row per "
            "graph node. "
            f"Observed query={hazard_query.item_count}, "
            f"nodes={graph.num_nodes}."
        )

    if (
        source_embedding.node_batch_index.device
        != graph.node_batch_index.device
    ):
        raise ValueError(
            "Hazard-query and graph node_batch_index tensors must share one "
            "device."
        )

    if not torch.equal(
        source_embedding.node_batch_index,
        graph.node_batch_index,
    ):
        raise ValueError(
            "The node-aligned hazard query must preserve the exact packed "
            "graph membership from source_graph.node_batch_index."
        )

    graph_lookup = source_embedding.graph_lookup
    stable_hazard_ids = (
        graph_lookup
        .indices
        .stable_hazard_ids
    )

    if len(
        graph_lookup.indices
    ) != graph.batch_size:
        raise ValueError(
            "The hazard query must preserve exactly one graph-level hazard "
            "identity per packed graph. "
            f"Observed query graphs={len(graph_lookup.indices)}, "
            f"graph batch={graph.batch_size}."
        )

    if stable_hazard_ids.device != graph.hazard_ids.device:
        raise ValueError(
            "Hazard-query stable IDs and source_graph.hazard_ids must share "
            "one device."
        )

    if not torch.equal(
        stable_hazard_ids,
        graph.hazard_ids,
    ):
        raise ValueError(
            "The hazard query graph-level stable hazard IDs must exactly "
            "match source_graph.hazard_ids in packed-graph order."
        )

    _require_float_matrix(
        "source_hazard_query.query",
        hazard_query.query,
        expected_rows=graph.num_nodes,
    )

    _require_same_device(
        {
            "current_node_representation": (
                current_node_representation
            ),
            "source_history.history": history.history,
            "source_hazard_query.query": (
                hazard_query.query
            ),
            "source_graph.node_batch_index": (
                graph.node_batch_index
            ),
            "source_graph.hazard_ids": (
                graph.hazard_ids
            ),
            "hazard_query.node_batch_index": (
                source_embedding.node_batch_index
            ),
            "hazard_query.stable_hazard_ids": (
                stable_hazard_ids
            ),
        }
    )

    _require_same_float_dtype(
        {
            "current_node_representation": (
                current_node_representation
            ),
            "source_history.history": history.history,
            "source_hazard_query.query": (
                hazard_query.query
            ),
        }
    )


def _validate_relation_contracts(
    source_inputs: CompleteModelInputs,
) -> None:
    graph = source_inputs.source_graph
    registry = source_inputs.compiled_relation_registry
    relation_families = (
        source_inputs
        .relation_family_alignment
    )
    priors = (
        source_inputs
        .compiled_relation_priors
    )

    registry.validate()

    relation_count = len(
        registry
    )

    if relation_count <= 0:
        raise ValueError(
            "compiled_relation_registry must contain at least one relation."
        )

    relation_index = graph.edge_relation_type

    if relation_index.numel() > 0:
        minimum = int(
            relation_index.min().item()
        )
        maximum = int(
            relation_index.max().item()
        )

        if (
            minimum < 0
            or maximum >= relation_count
        ):
            raise ValueError(
                "source_graph.edge_relation_type contains indices outside "
                "the compiled relation axis. "
                f"Observed range [{minimum}, {maximum}], valid range "
                f"[0, {relation_count - 1}]."
            )

    registry_fingerprint = (
        registry.fingerprint()
    )

    if relation_families is not None:
        if (
            relation_families.relation_names
            != registry.relation_names
        ):
            raise ValueError(
                "relation_family_alignment relation ordering must match "
                "compiled_relation_registry."
            )

        if (
            relation_families.stable_relation_ids
            != registry.stable_relation_ids
        ):
            raise ValueError(
                "relation_family_alignment stable relation IDs must match "
                "compiled_relation_registry."
            )

        if (
            relation_families
            .compiled_relation_registry_fingerprint
            != registry_fingerprint
        ):
            raise ValueError(
                "relation_family_alignment references a different compiled "
                "relation registry."
            )

        if (
            relation_families.device
            != graph.edge_relation_type.device
        ):
            raise ValueError(
                "relation_family_alignment and graph relation tensors must "
                "share one device."
            )

    if priors is not None:
        if (
            priors.relation_names
            != registry.relation_names
        ):
            raise ValueError(
                "compiled_relation_priors relation ordering must match "
                "compiled_relation_registry."
            )

        if (
            priors.stable_relation_ids
            != registry.stable_relation_ids
        ):
            raise ValueError(
                "compiled_relation_priors stable relation IDs must match "
                "compiled_relation_registry."
            )

        if (
            priors
            .source_compiled_relation_fingerprint
            != registry_fingerprint
        ):
            raise ValueError(
                "compiled_relation_priors references a different compiled "
                "relation registry."
            )

        active_hazard_ids = {
            int(
                value
            )
            for value in (
                graph.hazard_ids
                .detach()
                .cpu()
                .tolist()
            )
        }
        available_hazard_ids = set(
            priors.stable_hazard_ids
        )
        missing_hazard_ids = sorted(
            active_hazard_ids
            - available_hazard_ids
        )

        if missing_hazard_ids:
            raise ValueError(
                "compiled_relation_priors does not contain every active "
                "source_graph hazard ID. Missing stable IDs: "
                f"{missing_hazard_ids}."
            )


def _validate_optional_graph_float_inputs(
    source_inputs: CompleteModelInputs,
    *,
    current_node_representation: torch.Tensor,
) -> None:
    graph = source_inputs.source_graph

    optional_float_tensors = {
        "source_graph.edge_attributes": (
            graph.edge_attributes
        ),
        "source_graph.semantic_edge_weight": (
            graph.semantic_edge_weight
        ),
    }

    present = {
        name: tensor
        for name, tensor in optional_float_tensors.items()
        if tensor is not None
    }

    for name, tensor in present.items():
        if not tensor.dtype.is_floating_point:
            raise ValueError(
                f"{name} must use a floating-point dtype."
            )

        if tensor.dtype != current_node_representation.dtype:
            raise ValueError(
                f"{name} must use the same dtype as the current node "
                "representation."
            )

        if tensor.device != current_node_representation.device:
            raise ValueError(
                f"{name} must be on the same device as the current node "
                "representation."
            )

        if not bool(
            torch.isfinite(
                tensor
            ).all().item()
        ):
            raise ValueError(
                f"{name} must contain only finite values."
            )


def _resolve_target_contract(
    source_inputs: CompleteModelInputs,
    *,
    expected_target_names: (
        tuple[str, ...]
        | None
    ),
    expected_target_horizons: (
        tuple[str, ...]
        | None
    ),
    require_graph_target_declarations: bool,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
]:
    graph = source_inputs.source_graph

    supplied_names = (
        expected_target_names
        is not None
    )
    supplied_horizons = (
        expected_target_horizons
        is not None
    )

    if supplied_names != supplied_horizons:
        raise ValueError(
            "expected_target_names and expected_target_horizons must either "
            "both be supplied or both be None."
        )

    if expected_target_names is not None:
        assert expected_target_horizons is not None

        _require_unique_strings(
            "expected_target_names",
            expected_target_names,
            allow_empty=False,
        )
        _require_unique_strings(
            "expected_target_horizons",
            expected_target_horizons,
            allow_empty=False,
        )

        if len(
            expected_target_names
        ) != len(
            expected_target_horizons
        ):
            raise ValueError(
                "expected_target_names and expected_target_horizons must "
                "have the same length."
            )

        if (
            graph.target_names
            and graph.target_names
            != expected_target_names
        ):
            raise ValueError(
                "source_graph.target_names differs from the expected readout "
                "target ordering."
            )

        if (
            graph.target_horizons
            and graph.target_horizons
            != expected_target_horizons
        ):
            raise ValueError(
                "source_graph.target_horizons differs from the expected "
                "readout horizon ordering."
            )

        resolved_names = expected_target_names
        resolved_horizons = expected_target_horizons
    else:
        resolved_names = graph.target_names
        resolved_horizons = graph.target_horizons

    if (
        require_graph_target_declarations
        and not graph.target_names
    ):
        raise ValueError(
            "source_graph must declare target_names and target_horizons for "
            "this validation policy."
        )

    return (
        resolved_names,
        resolved_horizons,
    )


# =============================================================================
# Validated report
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class CompleteModelInputValidationReport:
    """
    Immutable result of one successful complete-model input validation.

    ``current_node_representation`` is the exact tensor owned by
    ``source_inputs.source_graph``. The report never copies or transforms it.
    """

    source_inputs: CompleteModelInputs

    current_node_representation: torch.Tensor
    current_node_representation_source: (
        CurrentNodeRepresentationSource
        | str
    )

    target_names: tuple[str, ...]
    target_horizons: tuple[str, ...]

    graph_history_mirror_present: bool
    require_current_contract_versions: bool
    require_graph_target_declarations: bool

    report_name: str = (
        "complete_model_input_validation_report"
    )

    schema_version: str = (
        COMPLETE_MODEL_INPUT_VALIDATION_REPORT_SCHEMA_VERSION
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

        source = (
            self.current_node_representation_source
            if isinstance(
                self.current_node_representation_source,
                CurrentNodeRepresentationSource,
            )
            else CurrentNodeRepresentationSource(
                self.current_node_representation_source
            )
        )

        object.__setattr__(
            self,
            "current_node_representation_source",
            source,
        )

        expected, expected_source = (
            resolve_current_node_representation(
                self.source_inputs
            )
        )

        if (
            self.current_node_representation
            is not expected
        ):
            raise ValueError(
                "current_node_representation must preserve the exact tensor "
                "owned by source_inputs.source_graph."
            )

        if source != expected_source:
            raise ValueError(
                "current_node_representation_source does not match the "
                "resolved source graph representation."
            )

        _require_unique_strings(
            "target_names",
            self.target_names,
            allow_empty=True,
        )
        _require_unique_strings(
            "target_horizons",
            self.target_horizons,
            allow_empty=True,
        )

        if len(
            self.target_names
        ) != len(
            self.target_horizons
        ):
            raise ValueError(
                "target_names and target_horizons must have the same length."
            )

        _require_boolean(
            "graph_history_mirror_present",
            self.graph_history_mirror_present,
        )
        _require_boolean(
            "require_current_contract_versions",
            self.require_current_contract_versions,
        )
        _require_boolean(
            "require_graph_target_declarations",
            self.require_graph_target_declarations,
        )
        _require_nonempty_string(
            "report_name",
            self.report_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    @property
    def node_count(
        self,
    ) -> int:
        return self.source_inputs.node_count

    @property
    def graph_count(
        self,
    ) -> int:
        return self.source_inputs.graph_count

    @property
    def edge_count(
        self,
    ) -> int:
        return self.source_inputs.edge_count

    @property
    def current_feature_dim(
        self,
    ) -> int:
        return int(
            self
            .current_node_representation
            .shape[1]
        )

    @property
    def history_sequence_length(
        self,
    ) -> int:
        return (
            self
            .source_inputs
            .source_history
            .sequence_length
        )

    @property
    def history_feature_dim(
        self,
    ) -> int:
        return (
            self
            .source_inputs
            .source_history
            .feature_dim
        )

    @property
    def zero_history_node_count(
        self,
    ) -> int:
        return int(
            (
                self
                .source_inputs
                .source_history
                .valid_lengths
                == 0
            )
            .sum()
            .item()
        )

    @property
    def hazard_query_dim(
        self,
    ) -> int:
        return (
            self
            .source_inputs
            .source_hazard_query
            .query_dim
        )

    @property
    def relation_count(
        self,
    ) -> int:
        return len(
            self
            .source_inputs
            .compiled_relation_registry
        )

    @property
    def target_count(
        self,
    ) -> int:
        return len(
            self.target_names
        )

    @property
    def device(
        self,
    ) -> torch.device:
        return (
            self
            .current_node_representation
            .device
        )

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return (
            self
            .current_node_representation
            .dtype
        )

    @property
    def relation_family_alignment_present(
        self,
    ) -> bool:
        return (
            self
            .source_inputs
            .relation_family_alignment
            is not None
        )

    @property
    def compiled_relation_priors_present(
        self,
    ) -> bool:
        return (
            self
            .source_inputs
            .compiled_relation_priors
            is not None
        )

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "report_name": self.report_name,
            "source_inputs_fingerprint": (
                self.source_inputs.fingerprint()
            ),
            "current_node_representation_source": (
                self
                .current_node_representation_source
                .value
            ),
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "edge_count": self.edge_count,
            "current_feature_dim": (
                self.current_feature_dim
            ),
            "history_sequence_length": (
                self.history_sequence_length
            ),
            "history_feature_dim": (
                self.history_feature_dim
            ),
            "zero_history_node_count": (
                self.zero_history_node_count
            ),
            "hazard_query_dim": (
                self.hazard_query_dim
            ),
            "relation_count": (
                self.relation_count
            ),
            "target_names": list(
                self.target_names
            ),
            "target_horizons": list(
                self.target_horizons
            ),
            "target_count": self.target_count,
            "device": str(
                self.device
            ),
            "dtype": str(
                self.dtype
            ),
            "graph_history_mirror_present": (
                self.graph_history_mirror_present
            ),
            "relation_family_alignment_present": (
                self
                .relation_family_alignment_present
            ),
            "compiled_relation_priors_present": (
                self
                .compiled_relation_priors_present
            ),
            "require_current_contract_versions": (
                self
                .require_current_contract_versions
            ),
            "require_graph_target_declarations": (
                self
                .require_graph_target_declarations
            ),
            "scientific_interpretation": (
                MODEL_INPUT_VALIDATION_SCIENTIFIC_INTERPRETATION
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
# Complete validation entry point
# =============================================================================


def validate_complete_model_inputs(
    source_inputs: CompleteModelInputs,
    *,
    require_current_contract_versions: bool = False,
    expected_target_names: (
        tuple[str, ...]
        | None
    ) = None,
    expected_target_horizons: (
        tuple[str, ...]
        | None
    ) = None,
    require_graph_target_declarations: bool = False,
) -> CompleteModelInputValidationReport:
    """
    Validate the complete Phase 12 input boundary.

    Parameters
    ----------
    source_inputs:
        Exact immutable ``CompleteModelInputs`` bundle.

    require_current_contract_versions:
        Forwarded to ``UrbanGraphBatch.validate``. Historical memory, hazard,
        relation, and model contracts retain their own version checks.

    expected_target_names / expected_target_horizons:
        Optional readout-owned target axis. When the graph already declares a
        target axis, it must match exactly. When the graph leaves targets empty
        for inference, these values define the resolved report target axis.

    require_graph_target_declarations:
        Require the graph itself to carry non-empty target declarations.

    Returns
    -------
    CompleteModelInputValidationReport
        Tensor-preserving, immutable validation result.
    """

    if not isinstance(
        source_inputs,
        CompleteModelInputs,
    ):
        raise TypeError(
            "source_inputs must be CompleteModelInputs."
        )

    _require_boolean(
        "require_current_contract_versions",
        require_current_contract_versions,
    )
    _require_boolean(
        "require_graph_target_declarations",
        require_graph_target_declarations,
    )

    graph = source_inputs.source_graph
    registry = (
        source_inputs
        .compiled_relation_registry
    )

    graph.validate(
        require_current_versions=(
            require_current_contract_versions
        )
    )
    registry.validate()

    current_node_representation, current_source = (
        resolve_current_node_representation(
            source_inputs
        )
    )

    graph_history_mirror_present = (
        _validate_graph_history_alignment(
            source_inputs,
            current_node_representation=(
                current_node_representation
            ),
        )
    )

    _validate_node_aligned_hazard_query(
        source_inputs,
        current_node_representation=(
            current_node_representation
        ),
    )

    _validate_relation_contracts(
        source_inputs
    )

    _validate_optional_graph_float_inputs(
        source_inputs,
        current_node_representation=(
            current_node_representation
        ),
    )

    target_names, target_horizons = (
        _resolve_target_contract(
            source_inputs,
            expected_target_names=(
                expected_target_names
            ),
            expected_target_horizons=(
                expected_target_horizons
            ),
            require_graph_target_declarations=(
                require_graph_target_declarations
            ),
        )
    )

    return CompleteModelInputValidationReport(
        source_inputs=source_inputs,
        current_node_representation=(
            current_node_representation
        ),
        current_node_representation_source=(
            current_source
        ),
        target_names=target_names,
        target_horizons=target_horizons,
        graph_history_mirror_present=(
            graph_history_mirror_present
        ),
        require_current_contract_versions=(
            require_current_contract_versions
        ),
        require_graph_target_declarations=(
            require_graph_target_declarations
        ),
    )


# Compact aliases.
ModelInputValidationReport = (
    CompleteModelInputValidationReport
)
validate_model_inputs = (
    validate_complete_model_inputs
)


__all__ = (
    # Identity and policies.
    "MODEL_INPUT_VALIDATION_VERSION",
    "COMPLETE_MODEL_INPUT_VALIDATION_REPORT_SCHEMA_VERSION",
    "MODEL_INPUT_VALIDATION_SCIENTIFIC_INTERPRETATION",
    "TYPED_NODE_FEATURE_BLOCKS_NOT_SUPPORTED_MESSAGE",
    "CurrentNodeRepresentationSource",
    "CANONICAL_CURRENT_NODE_REPRESENTATION_SOURCES",
    # Validation report.
    "CompleteModelInputValidationReport",
    "ModelInputValidationReport",
    # Public helpers.
    "resolve_current_node_representation",
    "validate_complete_model_inputs",
    "validate_model_inputs",
)
