"""
Immutable runtime schemas for Phase 10 hazard-to-memory cross-attention.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                cross_attention/
                    schemas.py

The Phase 10 public pathway is:

    HazardQueryEncoding
        -> explicit graph-to-node or node-preserving alignment
        -> node_hazard_query [N, Q]

    UrbanMemory.sequence_encoding [N, T, H]
        -> separate query/key/value projections
        -> scaled multihead temporal cross-attention
        -> TemporalQueryRetrievalOutput

    TemporalQueryRetrievalOutput
        -> separate hazard-query residual fusion
        -> HazardQueriedMemory

This module defines only rich execution contracts around the already frozen
shared outputs. It does not introduce competing retrieval or fused-memory
schemas.

Frozen Phase 10 implementation boundary
---------------------------------------
The initial implementation supports exactly:

- one aligned hazard query per node;
- ``multihead_cross_attention`` retrieval;
- separate learned Q/K/V projections;
- fixed scaled-dot-product scores;
- head-major concatenation followed by a learned output projection;
- no dropout;
- ``error`` or exact-``zero`` zero-history behavior;
- separate ``retrieved_only`` or ``projected_sum`` fusion.

The broader configuration and shared-schema vocabularies may recognize future
architectures. Recognition does not imply implementation support. Unsupported
choices must be rejected rather than silently mapped to a fallback.

Interpretation
--------------
Cross-attention weights are model-internal hazard-conditioned temporal
retrieval coefficients over encoded historical states. They are not causal
attributions, calibrated uncertainty, or direct importance scores for raw
historical variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from enum import StrEnum
from hashlib import sha256
import json
from typing import Any, Final, Self, TypeAlias

import torch

from ..hazard_embeddings import (
    HazardEmbeddingLookup,
    HazardIndexBatch,
    NodeAlignedHazardEmbeddingLookup,
)
from ..hazard_query_encoder import (
    HazardQueryEncoding,
)
from ...memory.config import (
    HazardMemoryFusionConfig,
    TemporalAttentionScoreKind,
    TemporalCrossAttentionConfig,
)
from ...memory.schemas.hazard_queried_memory import (
    HazardMemoryFusionPolicy,
    HazardQueriedMemory,
    HazardQueryAlignmentScope,
    TemporalQueryRetrievalHeadReduction,
    TemporalQueryRetrievalKind,
    TemporalQueryRetrievalOutput,
    TemporalQueryRetrievalZeroHistoryPolicy,
    hazard_query_alignment_fingerprint,
)
from ...memory.schemas.temporal_coordinates import (
    TemporalPaddingDirection,
)
from ...memory.schemas.urban_memory import (
    UrbanMemory,
)


# =============================================================================
# Schema identity and frozen policies
# =============================================================================


HAZARD_CROSS_ATTENTION_SCHEMAS_VERSION: Final[str] = "0.1"
HAZARD_CROSS_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION: Final[str] = "0.1"
HAZARD_CROSS_ATTENTION_RUN_SCHEMA_VERSION: Final[str] = "0.1"
HAZARD_MEMORY_FUSION_EXECUTION_METADATA_SCHEMA_VERSION: Final[str] = "0.1"
HAZARD_MEMORY_FUSION_RUN_SCHEMA_VERSION: Final[str] = "0.1"

HAZARD_CROSS_ATTENTION_WEIGHT_AXIS_ORDER: Final[str] = "node_head_time"
HAZARD_CROSS_ATTENTION_QUERY_CARDINALITY_POLICY: Final[str] = (
    "one_explicitly_aligned_query_per_node"
)
HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY: Final[str] = (
    "urban_memory_preserved_temporal_sequence"
)
HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY: Final[str] = (
    "urban_memory_preserved_temporal_sequence"
)
HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY: Final[str] = (
    "generic_temporal_pooling_not_consumed"
)
HAZARD_CROSS_ATTENTION_PROJECTION_POLICY: Final[str] = (
    "separate_learned_query_key_value_and_output_projections"
)
HAZARD_CROSS_ATTENTION_SCORE_FAMILY: Final[str] = "scaled_dot_product"
HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY: Final[str] = (
    "inverse_square_root_key_head_dimension"
)
HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY: Final[str] = (
    "head_major_concat_then_output_projection"
)
HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER: Final[str] = "head_major"
HAZARD_CROSS_ATTENTION_PADDING_POLICY: Final[str] = (
    "projected_padding_and_attention_mass_exact_zero"
)
HAZARD_CROSS_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY: Final[str] = (
    "exact_zero_temporal_weights"
)
HAZARD_CROSS_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY: Final[str] = (
    "exact_zero_retrieved_context_after_output_projection"
)
HAZARD_CROSS_ATTENTION_ALL_ZERO_BATCH_POLICY: Final[str] = (
    "validate_then_skip_complete_attention_core"
)
HAZARD_CROSS_ATTENTION_DROPOUT_POLICY: Final[str] = "disabled"
HAZARD_CROSS_ATTENTION_PUBLIC_OUTPUT_POLICY: Final[str] = (
    "reuse_temporal_query_retrieval_output"
)
HAZARD_CROSS_ATTENTION_SOURCE_IDENTITY_POLICY: Final[str] = (
    "retain_exact_urban_memory_hazard_query_and_aligned_node_query"
)
HAZARD_CROSS_ATTENTION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_conditioned_retrieval_over_encoded_states_not_causal_attribution"
)

HAZARD_MEMORY_FUSION_STAGE_POLICY: Final[str] = (
    "separate_from_cross_attention_core"
)
HAZARD_MEMORY_FUSION_INITIAL_IMPLEMENTATION_POLICY: Final[str] = (
    "retrieved_only_or_always_projected_hazard_query_residual_sum"
)
HAZARD_MEMORY_FUSION_PUBLIC_OUTPUT_POLICY: Final[str] = (
    "reuse_hazard_queried_memory"
)
HAZARD_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "post_retrieval_model_representation_not_causal_effect"
)


# =============================================================================
# Controlled execution vocabularies
# =============================================================================


class HazardCrossAttentionExecutionPath(StrEnum):
    """Numerical route used by one Phase 10 retrieval call."""

    STANDARD = "standard"
    ALL_ZERO_SHORT_CIRCUIT = "all_zero_short_circuit"


CANONICAL_HAZARD_CROSS_ATTENTION_EXECUTION_PATHS: Final[tuple[str, ...]] = tuple(
    member.value
    for member in HazardCrossAttentionExecutionPath
)


class HazardMemoryFusionExecutionPath(StrEnum):
    """Numerical route used by the separate fusion stage."""

    RETRIEVED_ONLY = "retrieved_only"
    PROJECTED_SUM = "projected_sum"


CANONICAL_HAZARD_MEMORY_FUSION_EXECUTION_PATHS: Final[tuple[str, ...]] = tuple(
    member.value
    for member in HazardMemoryFusionExecutionPath
)


# =============================================================================
# Generic validation and fingerprint helpers
# =============================================================================


def _require_nonempty_string(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def _require_boolean(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a Boolean.")


def _require_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive.")


def _require_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(value: Any) -> str:
    return sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _tensor_fingerprint(tensors: dict[str, torch.Tensor]) -> str:
    digest = sha256()
    for name in sorted(tensors):
        tensor = tensors[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor.")
        if tensor.is_meta:
            raise ValueError(f"{name} cannot reside on the meta device.")
        if tensor.layout != torch.strided:
            raise ValueError(f"{name} must use strided tensor layout.")
        canonical = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(canonical.dtype).encode("utf-8"))
        digest.update(_canonical_json(list(canonical.shape)).encode("utf-8"))
        digest.update(canonical.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _clone_index_tensor(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor.")
    if value.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional; observed shape {tuple(value.shape)}."
        )
    if value.dtype != torch.long:
        raise ValueError(f"{name} must use torch.int64.")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must use strided tensor layout.")
    if value.is_meta:
        raise ValueError(f"{name} cannot reside on the meta device.")
    if value.requires_grad:
        raise ValueError(f"{name} must not require gradients.")
    return value.detach().clone()


def _require_shared_device(tensors: dict[str, torch.Tensor]) -> torch.device:
    if not tensors:
        raise ValueError("At least one tensor is required.")
    iterator = iter(tensors.items())
    first_name, first_tensor = next(iterator)
    device = first_tensor.device
    for name, tensor in iterator:
        if tensor.device != device:
            raise ValueError(
                f"{name} device {tensor.device} does not match "
                f"{first_name} device {device}."
            )
    return device


def _require_float_matrix(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor.")
    if value.ndim != 2:
        raise ValueError(
            f"{name} must have shape [N, D]; observed {tuple(value.shape)}."
        )
    if any(int(dimension) <= 0 for dimension in value.shape):
        raise ValueError(f"{name} dimensions must be strictly positive.")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must use strided tensor layout.")
    if value.is_meta:
        raise ValueError(f"{name} cannot reside on the meta device.")
    if not value.dtype.is_floating_point:
        raise ValueError(f"{name} must use a floating-point dtype.")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


def _normalize_cross_attention_execution_path(
    value: HazardCrossAttentionExecutionPath | str,
) -> HazardCrossAttentionExecutionPath:
    if isinstance(value, HazardCrossAttentionExecutionPath):
        return value
    try:
        return HazardCrossAttentionExecutionPath(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Unknown hazard cross-attention execution path "
            f"{value!r}. Expected one of "
            f"{CANONICAL_HAZARD_CROSS_ATTENTION_EXECUTION_PATHS}."
        ) from error


def _normalize_fusion_execution_path(
    value: HazardMemoryFusionExecutionPath | str,
) -> HazardMemoryFusionExecutionPath:
    if isinstance(value, HazardMemoryFusionExecutionPath):
        return value
    try:
        return HazardMemoryFusionExecutionPath(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Unknown hazard-memory fusion execution path "
            f"{value!r}. Expected one of "
            f"{CANONICAL_HAZARD_MEMORY_FUSION_EXECUTION_PATHS}."
        ) from error


def _normalize_padding_direction(
    value: TemporalPaddingDirection | str,
) -> TemporalPaddingDirection:
    if isinstance(value, TemporalPaddingDirection):
        return value
    try:
        return TemporalPaddingDirection(value)
    except (TypeError, ValueError) as error:
        allowed = tuple(member.value for member in TemporalPaddingDirection)
        raise ValueError(
            f"Unknown temporal padding direction {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_alignment_scope(
    value: HazardQueryAlignmentScope | str,
) -> HazardQueryAlignmentScope:
    if isinstance(value, HazardQueryAlignmentScope):
        return value
    try:
        return HazardQueryAlignmentScope(value)
    except (TypeError, ValueError) as error:
        allowed = tuple(member.value for member in HazardQueryAlignmentScope)
        raise ValueError(
            f"Unknown hazard-query alignment scope {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_retrieval_kind(
    value: TemporalQueryRetrievalKind | str,
) -> TemporalQueryRetrievalKind:
    if isinstance(value, TemporalQueryRetrievalKind):
        return value
    try:
        return TemporalQueryRetrievalKind(value)
    except (TypeError, ValueError) as error:
        allowed = tuple(member.value for member in TemporalQueryRetrievalKind)
        raise ValueError(
            f"Unknown temporal retrieval kind {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_score_kind(
    value: TemporalAttentionScoreKind | str,
) -> TemporalAttentionScoreKind:
    if isinstance(value, TemporalAttentionScoreKind):
        return value
    try:
        return TemporalAttentionScoreKind(value)
    except (TypeError, ValueError) as error:
        allowed = tuple(member.value for member in TemporalAttentionScoreKind)
        raise ValueError(
            f"Unknown temporal attention score kind {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_head_reduction(
    value: TemporalQueryRetrievalHeadReduction | str,
) -> TemporalQueryRetrievalHeadReduction:
    if isinstance(value, TemporalQueryRetrievalHeadReduction):
        return value
    try:
        return TemporalQueryRetrievalHeadReduction(value)
    except (TypeError, ValueError) as error:
        allowed = tuple(
            member.value
            for member in TemporalQueryRetrievalHeadReduction
        )
        raise ValueError(
            f"Unknown temporal retrieval head reduction {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_zero_history_policy(
    value: TemporalQueryRetrievalZeroHistoryPolicy | str,
) -> TemporalQueryRetrievalZeroHistoryPolicy:
    if isinstance(value, TemporalQueryRetrievalZeroHistoryPolicy):
        return value
    try:
        return TemporalQueryRetrievalZeroHistoryPolicy(value)
    except (TypeError, ValueError) as error:
        allowed = tuple(
            member.value
            for member in TemporalQueryRetrievalZeroHistoryPolicy
        )
        raise ValueError(
            f"Unknown temporal retrieval zero-history policy {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_fusion_policy(
    value: HazardMemoryFusionPolicy | str,
) -> HazardMemoryFusionPolicy:
    if isinstance(value, HazardMemoryFusionPolicy):
        return value
    try:
        return HazardMemoryFusionPolicy(value)
    except (TypeError, ValueError) as error:
        allowed = tuple(member.value for member in HazardMemoryFusionPolicy)
        raise ValueError(
            f"Unknown hazard-memory fusion policy {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _alignment_scope_from_query(
    source_hazard_query: HazardQueryEncoding,
) -> HazardQueryAlignmentScope:
    source = source_hazard_query.source_embedding
    if isinstance(source, NodeAlignedHazardEmbeddingLookup):
        return HazardQueryAlignmentScope.NODE
    if isinstance(source, HazardEmbeddingLookup):
        return HazardQueryAlignmentScope.GRAPH_BROADCAST
    raise TypeError(
        "HazardQueryEncoding.source_embedding must be a "
        "HazardEmbeddingLookup or NodeAlignedHazardEmbeddingLookup."
    )


def _move_hazard_index_batch(
    source: HazardIndexBatch,
    device: torch.device | str,
    *,
    non_blocking: bool,
) -> HazardIndexBatch:
    """Reconstruct hazard-index metadata on one device."""

    target = torch.device(device)

    return HazardIndexBatch(
        dense_indices=source.dense_indices.to(
            device=target,
            non_blocking=non_blocking,
        ),
        stable_hazard_ids=source.stable_hazard_ids.to(
            device=target,
            non_blocking=non_blocking,
        ),
        hazard_names=source.hazard_names,
        unknown_mask=source.unknown_mask.to(
            device=target,
            non_blocking=non_blocking,
        ),
        vocabulary_fingerprint=source.vocabulary_fingerprint,
    )


def _move_hazard_embedding_result(
    source: (
        HazardEmbeddingLookup
        | NodeAlignedHazardEmbeddingLookup
    ),
    device: torch.device | str,
    *,
    non_blocking: bool,
) -> (
    HazardEmbeddingLookup
    | NodeAlignedHazardEmbeddingLookup
):
    """Reconstruct one metadata-preserving hazard lookup on a device."""

    target = torch.device(device)

    if isinstance(source, HazardEmbeddingLookup):
        return HazardEmbeddingLookup(
            embeddings=source.embeddings.to(
                device=target,
                non_blocking=non_blocking,
            ),
            indices=_move_hazard_index_batch(
                source.indices,
                target,
                non_blocking=non_blocking,
            ),
            embedding_mode=source.embedding_mode,
            architecture_fingerprint=(
                source.architecture_fingerprint
            ),
        )

    if isinstance(source, NodeAlignedHazardEmbeddingLookup):
        moved_graph_lookup = _move_hazard_embedding_result(
            source.graph_lookup,
            target,
            non_blocking=non_blocking,
        )

        if not isinstance(
            moved_graph_lookup,
            HazardEmbeddingLookup,
        ):
            raise RuntimeError(
                "Moving a graph-level hazard lookup produced an "
                "unexpected lookup type."
            )

        return NodeAlignedHazardEmbeddingLookup(
            node_embeddings=source.node_embeddings.to(
                device=target,
                non_blocking=non_blocking,
            ),
            graph_lookup=moved_graph_lookup,
            node_batch_index=source.node_batch_index.to(
                device=target,
                non_blocking=non_blocking,
            ),
        )

    raise TypeError(
        "source must be a HazardEmbeddingLookup or "
        "NodeAlignedHazardEmbeddingLookup."
    )


def _move_hazard_query_encoding(
    source: HazardQueryEncoding,
    device: torch.device | str,
    *,
    non_blocking: bool,
) -> HazardQueryEncoding:
    """Reconstruct the complete hazard-query result on one device."""

    if not isinstance(source, HazardQueryEncoding):
        raise TypeError(
            "source must be a HazardQueryEncoding."
        )

    target = torch.device(device)

    def move_optional(
        value: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if value is None:
            return None

        return value.to(
            device=target,
            non_blocking=non_blocking,
        )

    return HazardQueryEncoding(
        query=source.query.to(
            device=target,
            non_blocking=non_blocking,
        ),
        source_embedding=_move_hazard_embedding_result(
            source.source_embedding,
            target,
            non_blocking=non_blocking,
        ),
        projected_hazard_embedding=(
            source.projected_hazard_embedding.to(
                device=target,
                non_blocking=non_blocking,
            )
        ),
        hazard_feature_state=move_optional(
            source.hazard_feature_state
        ),
        scenario_state=move_optional(
            source.scenario_state
        ),
        month_state=move_optional(
            source.month_state
        ),
        forecast_horizon_state=move_optional(
            source.forecast_horizon_state
        ),
        weather_state=move_optional(
            source.weather_state
        ),
        event_state=move_optional(
            source.event_state
        ),
        query_encoder_architecture_fingerprint=(
            source.query_encoder_architecture_fingerprint
        ),
        lineage_fingerprint=source.lineage_fingerprint,
        schema_version=source.schema_version,
    )


def _validate_partition(
    *,
    history_lengths: torch.Tensor,
    nonempty_node_indices: torch.Tensor,
    zero_history_node_indices: torch.Tensor,
    storage_sequence_length: int,
) -> None:
    if history_lengths.numel() <= 0:
        raise ValueError(
            "history_lengths must describe at least one source node."
        )
    if bool(torch.any(history_lengths < 0).item()):
        raise ValueError("history_lengths must be nonnegative.")
    if bool(torch.any(history_lengths > storage_sequence_length).item()):
        raise ValueError(
            "history_lengths cannot exceed storage_sequence_length."
        )
    expected_nonempty = torch.nonzero(
        history_lengths > 0,
        as_tuple=False,
    ).flatten()
    expected_zero = torch.nonzero(
        history_lengths == 0,
        as_tuple=False,
    ).flatten()
    if not torch.equal(nonempty_node_indices, expected_nonempty):
        raise ValueError(
            "nonempty_node_indices must be the exact ordered indices "
            "where history_lengths are positive."
        )
    if not torch.equal(zero_history_node_indices, expected_zero):
        raise ValueError(
            "zero_history_node_indices must be the exact ordered indices "
            "where history_lengths are zero."
        )


# =============================================================================
# Cross-attention execution metadata
# =============================================================================


@dataclass(slots=True, frozen=True)
class HazardCrossAttentionExecutionMetadata:
    """Immutable execution metadata for one Phase 10 retrieval call."""

    history_lengths: torch.Tensor
    nonempty_node_indices: torch.Tensor
    zero_history_node_indices: torch.Tensor

    query_alignment_scope: HazardQueryAlignmentScope | str
    source_padding_direction: TemporalPaddingDirection | str

    retrieval_kind: TemporalQueryRetrievalKind | str
    score_kind: TemporalAttentionScoreKind | str
    head_reduction: TemporalQueryRetrievalHeadReduction | str
    zero_history_policy: TemporalQueryRetrievalZeroHistoryPolicy | str

    execution_path: HazardCrossAttentionExecutionPath | str

    training: bool

    query_projection_executed: bool
    key_projection_executed: bool
    value_projection_executed: bool
    scoring_executed: bool
    normalization_executed: bool
    aggregation_executed: bool
    output_projection_executed: bool

    storage_sequence_length: int
    query_dim: int
    sequence_dim: int
    key_dim: int
    value_dim: int
    num_heads: int
    output_dim: int

    schema_version: str = (
        HAZARD_CROSS_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION
    )

    def __post_init__(self) -> None:
        history_lengths = _clone_index_tensor(
            "history_lengths",
            self.history_lengths,
        )
        nonempty_node_indices = _clone_index_tensor(
            "nonempty_node_indices",
            self.nonempty_node_indices,
        )
        zero_history_node_indices = _clone_index_tensor(
            "zero_history_node_indices",
            self.zero_history_node_indices,
        )
        _require_shared_device(
            {
                "history_lengths": history_lengths,
                "nonempty_node_indices": nonempty_node_indices,
                "zero_history_node_indices": zero_history_node_indices,
            }
        )

        for name, value in (
            ("storage_sequence_length", self.storage_sequence_length),
            ("query_dim", self.query_dim),
            ("sequence_dim", self.sequence_dim),
            ("key_dim", self.key_dim),
            ("value_dim", self.value_dim),
            ("num_heads", self.num_heads),
            ("output_dim", self.output_dim),
        ):
            _require_positive_int(name, value)

        _validate_partition(
            history_lengths=history_lengths,
            nonempty_node_indices=nonempty_node_indices,
            zero_history_node_indices=zero_history_node_indices,
            storage_sequence_length=self.storage_sequence_length,
        )

        alignment_scope = _normalize_alignment_scope(
            self.query_alignment_scope
        )
        padding_direction = _normalize_padding_direction(
            self.source_padding_direction
        )
        retrieval_kind = _normalize_retrieval_kind(self.retrieval_kind)
        score_kind = _normalize_score_kind(self.score_kind)
        head_reduction = _normalize_head_reduction(self.head_reduction)
        zero_history_policy = _normalize_zero_history_policy(
            self.zero_history_policy
        )
        execution_path = _normalize_cross_attention_execution_path(
            self.execution_path
        )

        for name, value in (
            ("training", self.training),
            ("query_projection_executed", self.query_projection_executed),
            ("key_projection_executed", self.key_projection_executed),
            ("value_projection_executed", self.value_projection_executed),
            ("scoring_executed", self.scoring_executed),
            ("normalization_executed", self.normalization_executed),
            ("aggregation_executed", self.aggregation_executed),
            ("output_projection_executed", self.output_projection_executed),
        ):
            _require_boolean(name, value)

        _require_nonempty_string("schema_version", self.schema_version)

        if retrieval_kind != TemporalQueryRetrievalKind.MULTIHEAD_CROSS_ATTENTION:
            raise ValueError(
                "Phase 10 supports only "
                "retrieval_kind='multihead_cross_attention'."
            )
        if score_kind != TemporalAttentionScoreKind.SCALED_DOT_PRODUCT:
            raise ValueError(
                "Phase 10 supports only score_kind='scaled_dot_product'."
            )
        if head_reduction != TemporalQueryRetrievalHeadReduction.CONCAT_PROJECTION:
            raise ValueError(
                "Phase 10 supports only head_reduction='concat_projection'."
            )
        if (
            zero_history_policy
            == TemporalQueryRetrievalZeroHistoryPolicy.LEARNED_FALLBACK
        ):
            raise ValueError(
                "Phase 10 does not implement learned zero-history fallback."
            )
        if self.key_dim % self.num_heads != 0:
            raise ValueError("key_dim must be divisible by num_heads.")
        if self.value_dim % self.num_heads != 0:
            raise ValueError("value_dim must be divisible by num_heads.")

        has_zero_history = zero_history_node_indices.numel() > 0
        has_nonempty_history = nonempty_node_indices.numel() > 0
        if (
            has_zero_history
            and zero_history_policy
            == TemporalQueryRetrievalZeroHistoryPolicy.ERROR
        ):
            raise ValueError(
                "zero_history_policy='error' is incompatible with "
                "zero-history rows."
            )

        stage_flags = (
            self.query_projection_executed,
            self.key_projection_executed,
            self.value_projection_executed,
            self.scoring_executed,
            self.normalization_executed,
            self.aggregation_executed,
            self.output_projection_executed,
        )

        if execution_path == HazardCrossAttentionExecutionPath.STANDARD:
            if not has_nonempty_history:
                raise ValueError(
                    "The standard execution path requires at least one "
                    "nonempty history."
                )
            if not all(stage_flags):
                raise ValueError(
                    "The standard execution path requires every attention "
                    "stage to execute."
                )
        else:
            if has_nonempty_history:
                raise ValueError(
                    "The all-zero short circuit requires every history row "
                    "to be empty."
                )
            if any(stage_flags):
                raise ValueError(
                    "The all-zero short circuit requires every attention "
                    "stage to be skipped."
                )
            if zero_history_policy != TemporalQueryRetrievalZeroHistoryPolicy.ZERO:
                raise ValueError(
                    "The all-zero short circuit requires "
                    "zero_history_policy='zero'."
                )

        object.__setattr__(self, "history_lengths", history_lengths)
        object.__setattr__(
            self,
            "nonempty_node_indices",
            nonempty_node_indices,
        )
        object.__setattr__(
            self,
            "zero_history_node_indices",
            zero_history_node_indices,
        )
        object.__setattr__(self, "query_alignment_scope", alignment_scope)
        object.__setattr__(self, "source_padding_direction", padding_direction)
        object.__setattr__(self, "retrieval_kind", retrieval_kind)
        object.__setattr__(self, "score_kind", score_kind)
        object.__setattr__(self, "head_reduction", head_reduction)
        object.__setattr__(self, "zero_history_policy", zero_history_policy)
        object.__setattr__(self, "execution_path", execution_path)

    @property
    def node_count(self) -> int:
        return int(self.history_lengths.numel())

    @property
    def nonempty_node_count(self) -> int:
        return int(self.nonempty_node_indices.numel())

    @property
    def zero_history_node_count(self) -> int:
        return int(self.zero_history_node_indices.numel())

    @property
    def key_head_dim(self) -> int:
        return self.key_dim // self.num_heads

    @property
    def value_head_dim(self) -> int:
        return self.value_dim // self.num_heads

    @property
    def device(self) -> torch.device:
        return self.history_lengths.device

    @property
    def all_zero_short_circuit(self) -> bool:
        return (
            self.execution_path
            == HazardCrossAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
        )

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "query_alignment_scope": self.query_alignment_scope.value,
            "source_padding_direction": self.source_padding_direction.value,
            "retrieval_kind": self.retrieval_kind.value,
            "score_kind": self.score_kind.value,
            "head_reduction": self.head_reduction.value,
            "zero_history_policy": self.zero_history_policy.value,
            "execution_path": self.execution_path.value,
            "training": self.training,
            "query_projection_executed": self.query_projection_executed,
            "key_projection_executed": self.key_projection_executed,
            "value_projection_executed": self.value_projection_executed,
            "scoring_executed": self.scoring_executed,
            "normalization_executed": self.normalization_executed,
            "aggregation_executed": self.aggregation_executed,
            "output_projection_executed": self.output_projection_executed,
            "node_count": self.node_count,
            "nonempty_node_count": self.nonempty_node_count,
            "zero_history_node_count": self.zero_history_node_count,
            "storage_sequence_length": self.storage_sequence_length,
            "query_dim": self.query_dim,
            "sequence_dim": self.sequence_dim,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "num_heads": self.num_heads,
            "key_head_dim": self.key_head_dim,
            "value_head_dim": self.value_head_dim,
            "output_dim": self.output_dim,
            "weight_axis_order": HAZARD_CROSS_ATTENTION_WEIGHT_AXIS_ORDER,
            "query_cardinality_policy": (
                HAZARD_CROSS_ATTENTION_QUERY_CARDINALITY_POLICY
            ),
            "key_source_policy": HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY,
            "value_source_policy": HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY,
            "generic_pooling_policy": (
                HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY
            ),
            "projection_policy": HAZARD_CROSS_ATTENTION_PROJECTION_POLICY,
            "score_family": HAZARD_CROSS_ATTENTION_SCORE_FAMILY,
            "score_scale_policy": HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY,
            "head_combination_policy": (
                HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY
            ),
            "head_concat_order": HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER,
            "padding_policy": HAZARD_CROSS_ATTENTION_PADDING_POLICY,
            "zero_history_weight_policy": (
                HAZARD_CROSS_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY
            ),
            "zero_history_output_policy": (
                HAZARD_CROSS_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY
            ),
            "all_zero_batch_policy": HAZARD_CROSS_ATTENTION_ALL_ZERO_BATCH_POLICY,
            "dropout_policy": HAZARD_CROSS_ATTENTION_DROPOUT_POLICY,
            "scientific_interpretation": (
                HAZARD_CROSS_ATTENTION_SCIENTIFIC_INTERPRETATION
            ),
        }

    def value_fingerprint(self) -> str:
        return _tensor_fingerprint(
            {
                "history_lengths": self.history_lengths,
                "nonempty_node_indices": self.nonempty_node_indices,
                "zero_history_node_indices": self.zero_history_node_indices,
            }
        )

    def fingerprint(self) -> str:
        return _fingerprint(
            {
                "semantic": self.semantic_dict(),
                "value_fingerprint": self.value_fingerprint(),
            }
        )

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> Self:
        return type(self)(
            history_lengths=self.history_lengths.to(
                device=device,
                non_blocking=non_blocking,
            ),
            nonempty_node_indices=self.nonempty_node_indices.to(
                device=device,
                non_blocking=non_blocking,
            ),
            zero_history_node_indices=self.zero_history_node_indices.to(
                device=device,
                non_blocking=non_blocking,
            ),
            query_alignment_scope=self.query_alignment_scope,
            source_padding_direction=self.source_padding_direction,
            retrieval_kind=self.retrieval_kind,
            score_kind=self.score_kind,
            head_reduction=self.head_reduction,
            zero_history_policy=self.zero_history_policy,
            execution_path=self.execution_path,
            training=self.training,
            query_projection_executed=self.query_projection_executed,
            key_projection_executed=self.key_projection_executed,
            value_projection_executed=self.value_projection_executed,
            scoring_executed=self.scoring_executed,
            normalization_executed=self.normalization_executed,
            aggregation_executed=self.aggregation_executed,
            output_projection_executed=self.output_projection_executed,
            storage_sequence_length=self.storage_sequence_length,
            query_dim=self.query_dim,
            sequence_dim=self.sequence_dim,
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            num_heads=self.num_heads,
            output_dim=self.output_dim,
            schema_version=self.schema_version,
        )

    def replace(self, **changes: Any) -> Self:
        return dataclass_replace(self, **changes)


# =============================================================================
# Complete cross-attention run
# =============================================================================


@dataclass(slots=True, frozen=True)
class HazardCrossAttentionRun:
    """Rich Phase 10 retrieval result without duplicate public output tensors."""

    public_output: TemporalQueryRetrievalOutput
    source_urban_memory: UrbanMemory
    source_hazard_query: HazardQueryEncoding
    node_hazard_query: torch.Tensor
    execution_metadata: HazardCrossAttentionExecutionMetadata

    run_name: str = "hazard_cross_attention_run"
    schema_version: str = HAZARD_CROSS_ATTENTION_RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.public_output, TemporalQueryRetrievalOutput):
            raise TypeError(
                "public_output must be a TemporalQueryRetrievalOutput."
            )
        if not isinstance(self.source_urban_memory, UrbanMemory):
            raise TypeError("source_urban_memory must be an UrbanMemory.")
        if not isinstance(self.source_hazard_query, HazardQueryEncoding):
            raise TypeError(
                "source_hazard_query must be a HazardQueryEncoding."
            )
        _require_float_matrix("node_hazard_query", self.node_hazard_query)
        if not isinstance(
            self.execution_metadata,
            HazardCrossAttentionExecutionMetadata,
        ):
            raise TypeError(
                "execution_metadata must be "
                "HazardCrossAttentionExecutionMetadata."
            )
        _require_nonempty_string("run_name", self.run_name)
        _require_nonempty_string("schema_version", self.schema_version)

        output = self.public_output
        urban_memory = self.source_urban_memory
        hazard_query = self.source_hazard_query
        node_query = self.node_hazard_query
        metadata = self.execution_metadata

        if output.source_sequence is not urban_memory.sequence_encoding:
            raise ValueError(
                "public_output.source_sequence must be the exact "
                "TemporalSequenceEncoding preserved by source_urban_memory."
            )
        if int(node_query.shape[0]) != urban_memory.node_count:
            raise ValueError(
                "node_hazard_query must contain one row per urban-memory node."
            )
        if int(node_query.shape[1]) != hazard_query.query_dim:
            raise ValueError(
                "node_hazard_query width must match "
                "source_hazard_query.query_dim."
            )
        if node_query.device != urban_memory.device:
            raise ValueError(
                "node_hazard_query and source_urban_memory must share one device."
            )
        if node_query.dtype != urban_memory.dtype:
            raise ValueError(
                "node_hazard_query and source_urban_memory must use one "
                "floating dtype."
            )

        expected_alignment_fingerprint = hazard_query_alignment_fingerprint(
            source_urban_memory=urban_memory,
            source_hazard_query=hazard_query,
            node_hazard_query=node_query,
        )
        if output.query_alignment_fingerprint != expected_alignment_fingerprint:
            raise ValueError(
                "public_output.query_alignment_fingerprint does not "
                "identify the retained aligned node hazard query."
            )
        if output.query_lineage_fingerprint != hazard_query.lineage_fingerprint:
            raise ValueError(
                "public_output.query_lineage_fingerprint must match the "
                "exact source hazard query."
            )

        expected_scope = _alignment_scope_from_query(hazard_query)
        if metadata.query_alignment_scope != expected_scope:
            raise ValueError(
                "Execution metadata query alignment scope does not match "
                "source_hazard_query."
            )
        if metadata.node_count != urban_memory.node_count:
            raise ValueError(
                "Execution metadata node count must match urban memory."
            )
        if metadata.device != urban_memory.device:
            raise ValueError(
                "Execution metadata device must match urban memory."
            )
        if not torch.equal(
            metadata.history_lengths,
            urban_memory.sequence_encoding.valid_lengths,
        ):
            raise ValueError(
                "Execution metadata history_lengths must exactly equal "
                "the source sequence valid lengths."
            )
        if (
            metadata.source_padding_direction
            != urban_memory.sequence_encoding.source_history.padding_direction
        ):
            raise ValueError(
                "Execution metadata padding direction must match the "
                "source history."
            )
        if metadata.storage_sequence_length != urban_memory.sequence_length:
            raise ValueError(
                "Execution metadata storage sequence length must match "
                "urban memory."
            )
        if metadata.query_dim != hazard_query.query_dim:
            raise ValueError(
                "Execution metadata query_dim must match the hazard query."
            )
        if metadata.sequence_dim != urban_memory.sequence_hidden_dim:
            raise ValueError(
                "Execution metadata sequence_dim must match the preserved "
                "sequence width."
            )
        if metadata.num_heads != int(output.attention_weights.shape[1]):
            raise ValueError(
                "Execution metadata num_heads must match public attention weights."
            )
        if metadata.output_dim != int(output.retrieved_context.shape[1]):
            raise ValueError(
                "Execution metadata output_dim must match retrieved context."
            )
        if metadata.retrieval_kind != output.retrieval_kind:
            raise ValueError(
                "Execution metadata retrieval_kind must match public output."
            )
        if metadata.head_reduction != output.head_reduction:
            raise ValueError(
                "Execution metadata head_reduction must match public output."
            )
        if metadata.zero_history_policy != output.zero_history_policy:
            raise ValueError(
                "Execution metadata zero_history_policy must match public output."
            )

    @property
    def retrieved_context(self) -> torch.Tensor:
        return self.public_output.retrieved_context

    @property
    def attention_weights(self) -> torch.Tensor:
        return self.public_output.attention_weights

    @property
    def source_sequence(self):
        return self.public_output.source_sequence

    @property
    def node_count(self) -> int:
        return self.source_urban_memory.node_count

    @property
    def graph_count(self) -> int:
        return self.source_urban_memory.graph_count

    @property
    def storage_sequence_length(self) -> int:
        return self.source_urban_memory.sequence_length

    @property
    def query_dim(self) -> int:
        return int(self.node_hazard_query.shape[1])

    @property
    def sequence_dim(self) -> int:
        return self.source_urban_memory.sequence_hidden_dim

    @property
    def num_heads(self) -> int:
        return int(self.attention_weights.shape[1])

    @property
    def output_dim(self) -> int:
        return int(self.retrieved_context.shape[1])

    @property
    def device(self) -> torch.device:
        return self.source_urban_memory.device

    @property
    def dtype(self) -> torch.dtype:
        return self.source_urban_memory.dtype

    @property
    def query_alignment_scope(self) -> HazardQueryAlignmentScope:
        return self.execution_metadata.query_alignment_scope

    @property
    def architecture_fingerprint(self) -> str:
        return self.public_output.computation_provenance.architecture_fingerprint

    @property
    def parameter_snapshot_fingerprint(self) -> str | None:
        return (
            self.public_output
            .computation_provenance
            .parameter_snapshot_fingerprint
        )

    @property
    def computation_lineage_fingerprint(self) -> str:
        return self.public_output.computation_provenance.lineage_fingerprint

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "storage_sequence_length": self.storage_sequence_length,
            "query_dim": self.query_dim,
            "sequence_dim": self.sequence_dim,
            "num_heads": self.num_heads,
            "output_dim": self.output_dim,
            "query_alignment_scope": self.query_alignment_scope.value,
            "execution_metadata_fingerprint": (
                self.execution_metadata.fingerprint()
            ),
            "source_urban_memory_lineage_fingerprint": (
                self.source_urban_memory.lineage_fingerprint()
            ),
            "source_hazard_query_lineage_fingerprint": (
                self.source_hazard_query.lineage_fingerprint
            ),
            "public_output_lineage_fingerprint": (
                self.public_output.lineage_fingerprint()
            ),
            "scientific_interpretation": (
                HAZARD_CROSS_ATTENTION_SCIENTIFIC_INTERPRETATION
            ),
        }

    def semantic_fingerprint(self) -> str:
        return _fingerprint(self.semantic_dict())

    def value_fingerprint(self) -> str:
        return _tensor_fingerprint(
            {
                "node_hazard_query": self.node_hazard_query,
                "retrieved_context": self.retrieved_context,
                "attention_weights": self.attention_weights,
            }
        )

    def lineage_dict(self) -> dict[str, Any]:
        return {
            "semantic": self.semantic_dict(),
            "architecture_fingerprint": self.architecture_fingerprint,
            "parameter_snapshot_fingerprint": self.parameter_snapshot_fingerprint,
            "computation_lineage_fingerprint": (
                self.computation_lineage_fingerprint
            ),
            "value_fingerprint": self.value_fingerprint(),
        }

    def lineage_fingerprint(self) -> str:
        return _fingerprint(self.lineage_dict())

    def fingerprint(self) -> str:
        return self.lineage_fingerprint()

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> Self:
        target = torch.device(
            device
        )

        moved_urban_memory = self.source_urban_memory.to(
            target,
            non_blocking=non_blocking,
        )

        moved_hazard_query = _move_hazard_query_encoding(
            self.source_hazard_query,
            target,
            non_blocking=non_blocking,
        )

        moved_node_query = self.node_hazard_query.to(
            device=target,
            non_blocking=non_blocking,
        )

        moved_output = self.public_output.replace(
            retrieved_context=self.retrieved_context.to(
                device=target,
                non_blocking=non_blocking,
            ),
            attention_weights=self.attention_weights.to(
                device=target,
                non_blocking=non_blocking,
            ),
            source_sequence=moved_urban_memory.sequence_encoding,
            query_alignment_fingerprint=hazard_query_alignment_fingerprint(
                source_urban_memory=moved_urban_memory,
                source_hazard_query=moved_hazard_query,
                node_hazard_query=moved_node_query,
            ),
        )

        return type(self)(
            public_output=moved_output,
            source_urban_memory=moved_urban_memory,
            source_hazard_query=moved_hazard_query,
            node_hazard_query=moved_node_query,
            execution_metadata=self.execution_metadata.to(
                target,
                non_blocking=non_blocking,
            ),
            run_name=self.run_name,
            schema_version=self.schema_version,
        )

    def replace(self, **changes: Any) -> Self:
        return dataclass_replace(self, **changes)


# =============================================================================
# Fusion execution metadata
# =============================================================================


@dataclass(slots=True, frozen=True)
class HazardMemoryFusionExecutionMetadata:
    """Immutable audit metadata for the separate Phase 10 fusion stage."""

    execution_path: HazardMemoryFusionExecutionPath | str
    fusion_policy: HazardMemoryFusionPolicy | str

    training: bool

    fusion_executed: bool
    query_projection_executed: bool
    residual_addition_executed: bool

    node_count: int
    zero_history_node_count: int
    query_dim: int
    retrieval_dim: int
    output_dim: int

    preserve_components_for_diagnostics: bool

    schema_version: str = (
        HAZARD_MEMORY_FUSION_EXECUTION_METADATA_SCHEMA_VERSION
    )

    def __post_init__(self) -> None:
        execution_path = _normalize_fusion_execution_path(self.execution_path)
        fusion_policy = _normalize_fusion_policy(self.fusion_policy)

        for name, value in (
            ("training", self.training),
            ("fusion_executed", self.fusion_executed),
            ("query_projection_executed", self.query_projection_executed),
            ("residual_addition_executed", self.residual_addition_executed),
            (
                "preserve_components_for_diagnostics",
                self.preserve_components_for_diagnostics,
            ),
        ):
            _require_boolean(name, value)

        _require_positive_int("node_count", self.node_count)
        _require_nonnegative_int(
            "zero_history_node_count",
            self.zero_history_node_count,
        )
        _require_positive_int("query_dim", self.query_dim)
        _require_positive_int("retrieval_dim", self.retrieval_dim)
        _require_positive_int("output_dim", self.output_dim)
        _require_nonempty_string("schema_version", self.schema_version)

        if self.zero_history_node_count > self.node_count:
            raise ValueError(
                "zero_history_node_count cannot exceed node_count."
            )

        if execution_path == HazardMemoryFusionExecutionPath.RETRIEVED_ONLY:
            if fusion_policy != HazardMemoryFusionPolicy.RETRIEVED_ONLY:
                raise ValueError(
                    "retrieved_only execution requires "
                    "fusion_policy='retrieved_only'."
                )
            if self.output_dim != self.retrieval_dim:
                raise ValueError(
                    "retrieved_only fusion output_dim must equal retrieval_dim."
                )
            if self.query_projection_executed:
                raise ValueError(
                    "retrieved_only fusion cannot execute a query projection."
                )
            if self.residual_addition_executed:
                raise ValueError(
                    "retrieved_only fusion cannot execute residual addition."
                )
            if self.fusion_executed:
                raise ValueError(
                    "retrieved_only is a zero-arithmetic identity path and "
                    "must report fusion_executed=False."
                )
        else:
            if fusion_policy != HazardMemoryFusionPolicy.PROJECTED_SUM:
                raise ValueError(
                    "projected_sum execution requires "
                    "fusion_policy='projected_sum'."
                )
            if self.output_dim != self.retrieval_dim:
                raise ValueError(
                    "projected_sum fusion requires output_dim equal to "
                    "retrieval_dim."
                )
            if not self.fusion_executed:
                raise ValueError(
                    "projected_sum fusion must report fusion execution."
                )
            if not self.query_projection_executed:
                raise ValueError(
                    "projected_sum fusion must always execute the explicit "
                    "hazard-query projection."
                )
            if not self.residual_addition_executed:
                raise ValueError(
                    "projected_sum fusion must execute residual addition."
                )

        object.__setattr__(self, "execution_path", execution_path)
        object.__setattr__(self, "fusion_policy", fusion_policy)

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "execution_path": self.execution_path.value,
            "fusion_policy": self.fusion_policy.value,
            "training": self.training,
            "fusion_executed": self.fusion_executed,
            "query_projection_executed": self.query_projection_executed,
            "residual_addition_executed": self.residual_addition_executed,
            "node_count": self.node_count,
            "zero_history_node_count": self.zero_history_node_count,
            "query_dim": self.query_dim,
            "retrieval_dim": self.retrieval_dim,
            "output_dim": self.output_dim,
            "preserve_components_for_diagnostics": (
                self.preserve_components_for_diagnostics
            ),
            "stage_policy": HAZARD_MEMORY_FUSION_STAGE_POLICY,
            "initial_implementation_policy": (
                HAZARD_MEMORY_FUSION_INITIAL_IMPLEMENTATION_POLICY
            ),
            "scientific_interpretation": (
                HAZARD_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(self) -> str:
        return _fingerprint(self.semantic_dict())

    def replace(self, **changes: Any) -> Self:
        return dataclass_replace(self, **changes)


# =============================================================================
# Complete fusion run
# =============================================================================


@dataclass(slots=True, frozen=True)
class HazardMemoryFusionRun:
    """Rich result of the separate Phase 10 hazard-memory fusion stage."""

    public_output: HazardQueriedMemory
    source_cross_attention_run: HazardCrossAttentionRun
    execution_metadata: HazardMemoryFusionExecutionMetadata

    run_name: str = "hazard_memory_fusion_run"
    schema_version: str = HAZARD_MEMORY_FUSION_RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.public_output, HazardQueriedMemory):
            raise TypeError(
                "public_output must be a HazardQueriedMemory."
            )
        if not isinstance(
            self.source_cross_attention_run,
            HazardCrossAttentionRun,
        ):
            raise TypeError(
                "source_cross_attention_run must be a "
                "HazardCrossAttentionRun."
            )
        if not isinstance(
            self.execution_metadata,
            HazardMemoryFusionExecutionMetadata,
        ):
            raise TypeError(
                "execution_metadata must be "
                "HazardMemoryFusionExecutionMetadata."
            )
        _require_nonempty_string("run_name", self.run_name)
        _require_nonempty_string("schema_version", self.schema_version)

        output = self.public_output
        retrieval_run = self.source_cross_attention_run
        metadata = self.execution_metadata

        if output.source_urban_memory is not retrieval_run.source_urban_memory:
            raise ValueError(
                "HazardQueriedMemory must preserve the exact UrbanMemory "
                "from the cross-attention run."
            )
        if output.source_hazard_query is not retrieval_run.source_hazard_query:
            raise ValueError(
                "HazardQueriedMemory must preserve the exact "
                "HazardQueryEncoding from the cross-attention run."
            )
        if output.node_hazard_query is not retrieval_run.node_hazard_query:
            raise ValueError(
                "HazardQueriedMemory must preserve the exact aligned "
                "node_hazard_query tensor from the cross-attention run."
            )
        if output.retrieval is not retrieval_run.public_output:
            raise ValueError(
                "HazardQueriedMemory.retrieval must be the exact public "
                "output from the cross-attention run."
            )

        if metadata.node_count != output.node_count:
            raise ValueError(
                "Fusion metadata node_count must match public output."
            )
        if (
            metadata.zero_history_node_count
            != retrieval_run.execution_metadata.zero_history_node_count
        ):
            raise ValueError(
                "Fusion metadata zero-history count must match retrieval."
            )
        if metadata.query_dim != output.query_dim:
            raise ValueError(
                "Fusion metadata query_dim must match public output."
            )
        if metadata.retrieval_dim != output.retrieval_dim:
            raise ValueError(
                "Fusion metadata retrieval_dim must match public output."
            )
        if metadata.output_dim != output.fused_dim:
            raise ValueError(
                "Fusion metadata output_dim must match fused memory."
            )
        if metadata.fusion_policy != output.fusion_policy:
            raise ValueError(
                "Fusion metadata policy must match public output."
            )
        if (
            metadata.execution_path
            == HazardMemoryFusionExecutionPath.RETRIEVED_ONLY
            and output.fused_memory is not output.retrieved_context
        ):
            raise ValueError(
                "retrieved_only fusion must preserve the exact retrieved "
                "context tensor as fused_memory."
            )

    @property
    def fused_memory(self) -> torch.Tensor:
        return self.public_output.fused_memory

    @property
    def retrieved_context(self) -> torch.Tensor:
        return self.public_output.retrieved_context

    @property
    def node_hazard_query(self) -> torch.Tensor:
        return self.public_output.node_hazard_query

    @property
    def source_urban_memory(self) -> UrbanMemory:
        return self.public_output.source_urban_memory

    @property
    def source_hazard_query(self) -> HazardQueryEncoding:
        return self.public_output.source_hazard_query

    @property
    def retrieval(self) -> TemporalQueryRetrievalOutput:
        return self.public_output.retrieval

    @property
    def node_count(self) -> int:
        return self.public_output.node_count

    @property
    def query_dim(self) -> int:
        return self.public_output.query_dim

    @property
    def retrieval_dim(self) -> int:
        return self.public_output.retrieval_dim

    @property
    def output_dim(self) -> int:
        return self.public_output.fused_dim

    @property
    def device(self) -> torch.device:
        return self.public_output.device

    @property
    def dtype(self) -> torch.dtype:
        return self.public_output.dtype

    @property
    def architecture_fingerprint(self) -> str:
        return self.public_output.architecture_fingerprint

    @property
    def parameter_snapshot_fingerprint(self) -> str | None:
        return self.public_output.parameter_snapshot_fingerprint

    @property
    def computation_lineage_fingerprint(self) -> str:
        return self.public_output.computation_lineage_fingerprint

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "node_count": self.node_count,
            "query_dim": self.query_dim,
            "retrieval_dim": self.retrieval_dim,
            "output_dim": self.output_dim,
            "fusion_policy": self.public_output.fusion_policy.value,
            "execution_metadata_fingerprint": (
                self.execution_metadata.fingerprint()
            ),
            "source_cross_attention_run_lineage_fingerprint": (
                self.source_cross_attention_run.lineage_fingerprint()
            ),
            "public_output_lineage_fingerprint": (
                self.public_output.lineage_fingerprint()
            ),
            "scientific_interpretation": (
                HAZARD_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION
            ),
        }

    def semantic_fingerprint(self) -> str:
        return _fingerprint(self.semantic_dict())

    def value_fingerprint(self) -> str:
        return _tensor_fingerprint({"fused_memory": self.fused_memory})

    def lineage_dict(self) -> dict[str, Any]:
        return {
            "semantic": self.semantic_dict(),
            "architecture_fingerprint": self.architecture_fingerprint,
            "parameter_snapshot_fingerprint": self.parameter_snapshot_fingerprint,
            "computation_lineage_fingerprint": (
                self.computation_lineage_fingerprint
            ),
            "value_fingerprint": self.value_fingerprint(),
        }

    def lineage_fingerprint(self) -> str:
        return _fingerprint(self.lineage_dict())

    def fingerprint(self) -> str:
        return self.lineage_fingerprint()

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> Self:
        """
        Move the complete Phase 10 fusion run to another device.

        The ``retrieved_only`` policy is an exact tensor-identity route:

            fused_memory is retrieved_context

        Therefore, after moving the source cross-attention run, the moved fused
        memory must reuse the exact moved retrieved-context tensor rather than
        moving the original fused tensor independently.

        ``projected_sum`` has its own numerically produced fused tensor and moves
        that tensor normally.
        """

        target = torch.device(
            device
        )

        moved_retrieval_run = (
            self.source_cross_attention_run.to(
                target,
                non_blocking=non_blocking,
            )
        )

        if (
            self.execution_metadata.execution_path
            == HazardMemoryFusionExecutionPath.RETRIEVED_ONLY
        ):
            moved_fused_memory = (
                moved_retrieval_run.retrieved_context
            )
        else:
            moved_fused_memory = self.fused_memory.to(
                device=target,
                non_blocking=non_blocking,
            )

        moved_fusion_components = {
            name: tensor.to(
                device=target,
                non_blocking=non_blocking,
            )
            for name, tensor in (
                self.public_output
                .fusion_components
                .items()
            )
        }

        moved_public_output = self.public_output.replace(
            source_urban_memory=(
                moved_retrieval_run.source_urban_memory
            ),
            source_hazard_query=(
                moved_retrieval_run.source_hazard_query
            ),
            node_hazard_query=(
                moved_retrieval_run.node_hazard_query
            ),
            retrieval=(
                moved_retrieval_run.public_output
            ),
            fused_memory=moved_fused_memory,
            fusion_components=moved_fusion_components,
        )

        return type(self)(
            public_output=moved_public_output,
            source_cross_attention_run=(
                moved_retrieval_run
            ),
            execution_metadata=(
                self.execution_metadata
            ),
            run_name=self.run_name,
            schema_version=self.schema_version,
        )

    def replace(self, **changes: Any) -> Self:
        return dataclass_replace(self, **changes)


# =============================================================================
# Public type aliases and compact names
# =============================================================================


HazardCrossAttentionConfig: TypeAlias = TemporalCrossAttentionConfig
HazardCrossAttentionOutput: TypeAlias = TemporalQueryRetrievalOutput
HazardMemoryFusionOutput: TypeAlias = HazardQueriedMemory

HazardCrossAttentionMetadata = HazardCrossAttentionExecutionMetadata
HazardCrossAttentionResult = HazardCrossAttentionRun
TemporalCrossAttentionRun = HazardCrossAttentionRun

HazardFusionMetadata = HazardMemoryFusionExecutionMetadata
HazardFusionResult = HazardMemoryFusionRun


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    "HAZARD_CROSS_ATTENTION_SCHEMAS_VERSION",
    "HAZARD_CROSS_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION",
    "HAZARD_CROSS_ATTENTION_RUN_SCHEMA_VERSION",
    "HAZARD_MEMORY_FUSION_EXECUTION_METADATA_SCHEMA_VERSION",
    "HAZARD_MEMORY_FUSION_RUN_SCHEMA_VERSION",
    "HAZARD_CROSS_ATTENTION_WEIGHT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_QUERY_CARDINALITY_POLICY",
    "HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY",
    "HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY",
    "HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_POLICY",
    "HAZARD_CROSS_ATTENTION_SCORE_FAMILY",
    "HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY",
    "HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY",
    "HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER",
    "HAZARD_CROSS_ATTENTION_PADDING_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_ALL_ZERO_BATCH_POLICY",
    "HAZARD_CROSS_ATTENTION_DROPOUT_POLICY",
    "HAZARD_CROSS_ATTENTION_PUBLIC_OUTPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_SOURCE_IDENTITY_POLICY",
    "HAZARD_CROSS_ATTENTION_SCIENTIFIC_INTERPRETATION",
    "HAZARD_MEMORY_FUSION_STAGE_POLICY",
    "HAZARD_MEMORY_FUSION_INITIAL_IMPLEMENTATION_POLICY",
    "HAZARD_MEMORY_FUSION_PUBLIC_OUTPUT_POLICY",
    "HAZARD_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION",
    "HazardCrossAttentionConfig",
    "HazardCrossAttentionOutput",
    "HazardMemoryFusionConfig",
    "HazardMemoryFusionOutput",
    "HazardCrossAttentionExecutionPath",
    "CANONICAL_HAZARD_CROSS_ATTENTION_EXECUTION_PATHS",
    "HazardMemoryFusionExecutionPath",
    "CANONICAL_HAZARD_MEMORY_FUSION_EXECUTION_PATHS",
    "HazardCrossAttentionExecutionMetadata",
    "HazardCrossAttentionRun",
    "HazardMemoryFusionExecutionMetadata",
    "HazardMemoryFusionRun",
    "HazardCrossAttentionMetadata",
    "HazardCrossAttentionResult",
    "TemporalCrossAttentionRun",
    "HazardFusionMetadata",
    "HazardFusionResult",
)
