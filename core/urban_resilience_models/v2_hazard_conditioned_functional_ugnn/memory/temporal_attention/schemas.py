"""
Immutable runtime schemas for Phase 8 generic temporal attention pooling.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    schemas.py

The public Phase 8 contract is intentionally small:

``TemporalAttentionExecutionMetadata``
    Auditable source partition, score mode, head reduction, execution path,
    and stage-execution metadata.

``TemporalAttentionRun``
    The existing shared ``TemporalPoolingOutput`` together with Phase 8
    execution metadata.

The architecture-neutral public output remains:

    TemporalPoolingOutput.pooled_memory:   [N, P]
    TemporalPoolingOutput.pooling_weights: [N, A, T]

where:

- ``N`` is the preserved node axis;
- ``P`` is the reduced pooled-memory dimension;
- ``A`` is the number of temporal-attention heads;
- ``T`` is the preserved temporal axis.

Boundary
-------------------
Phase 8 performs hazard-independent sequence-to-vector pooling. It consumes an
already encoded ``TemporalSequenceEncoding`` and does not:

- encode new temporal interactions;
- consume hazard context;
- consume external node context;
- infer calendar-time semantics;
- perform graph message passing;
- establish causal historical importance.

Pooling weights are the actual normalized coefficients used to construct the
public pooled representation. They are not optional Transformer-style traces.

Zero-history boundary
---------------------
Mixed batches may contain zero-history nodes only when the source and pooling
policies permit them. Such rows retain exact-zero temporal weights and
exact-zero pooled output under ``zero_history_policy='zero'``.

An all-zero-history batch uses the explicit
``all_zero_short_circuit`` execution path. All computational stages are
reported as skipped after validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from enum import StrEnum
from hashlib import sha256
import json
from typing import Any, Final, Self

import torch

from ..config import (
    TemporalAttentionScoreMode,
)
from ..schemas.temporal_coordinates import (
    TemporalPaddingDirection,
)
from ..schemas.temporal_pooling import (
    TemporalPoolingHeadReduction,
    TemporalPoolingKind,
    TemporalPoolingOutput,
    TemporalPoolingZeroHistoryPolicy,
)


# =============================================================================
# Schema identity and frozen interpretation
# =============================================================================


TEMPORAL_ATTENTION_SCHEMAS_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_RUN_SCHEMA_VERSION: Final[str] = "0.1"

TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER: Final[str] = "node_head_time"

TEMPORAL_ATTENTION_SCORE_FAMILY: Final[str] = "scaled_dot_product"

TEMPORAL_ATTENTION_KEY_POLICY: Final[str] = (
    "encoded_sequence_without_key_projection"
)

TEMPORAL_ATTENTION_VALUE_POLICY: Final[str] = (
    "encoded_sequence_without_value_projection"
)

TEMPORAL_ATTENTION_QUERY_POLICY: Final[str] = (
    "uniform_or_learned_global_or_masked_mean_conditioned"
)

TEMPORAL_ATTENTION_HEAD_CONCAT_ORDER: Final[str] = "head_major"

TEMPORAL_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY: Final[str] = (
    "exact_zero_temporal_weights"
)

TEMPORAL_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY: Final[str] = (
    "exact_zero_pooled_output"
)

TEMPORAL_ATTENTION_EXECUTION_METADATA_SCIENTIFIC_INTERPRETATION: Final[
    str
] = (
    "execution_partition_and_stage_lineage_not_causal_explanation"
)

TEMPORAL_ATTENTION_RUN_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_independent_temporal_pooling_not_causal_historical_importance"
)


# =============================================================================
# Controlled runtime vocabulary
# =============================================================================


class TemporalAttentionExecutionPath(StrEnum):
    """Numerical route used by one generic temporal-attention execution."""

    STANDARD = "standard"
    ALL_ZERO_SHORT_CIRCUIT = "all_zero_short_circuit"


CANONICAL_TEMPORAL_ATTENTION_EXECUTION_PATHS: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in TemporalAttentionExecutionPath
)


# =============================================================================
# Generic validation and fingerprint helpers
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
            f"{name} must be a Boolean."
        )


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


def _canonical_json(
    value: Any,
) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(
            ",",
            ":",
        ),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(
    value: Any,
) -> str:
    return sha256(
        _canonical_json(
            value
        ).encode(
            "utf-8"
        )
    ).hexdigest()


def _tensor_fingerprint(
    tensors: dict[str, torch.Tensor],
) -> str:
    digest = sha256()

    for name in sorted(
        tensors
    ):
        tensor = tensors[
            name
        ]

        if not isinstance(
            tensor,
            torch.Tensor,
        ):
            raise TypeError(
                f"{name} must be a tensor."
            )

        if tensor.is_meta:
            raise ValueError(
                "Cannot fingerprint tensors on the meta device."
            )

        if tensor.layout != torch.strided:
            raise ValueError(
                "Only strided tensors are supported for fingerprinting."
            )

        canonical = (
            tensor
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
                canonical.dtype
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            _canonical_json(
                list(
                    canonical.shape
                )
            ).encode(
                "utf-8"
            )
        )
        digest.update(
            canonical
            .view(
                torch.uint8
            )
            .numpy()
            .tobytes()
        )

    return digest.hexdigest()


def _clone_index_tensor(
    name: str,
    value: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(
        value,
        torch.Tensor,
    ):
        raise TypeError(
            f"{name} must be a tensor."
        )

    if value.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional; observed "
            f"shape {tuple(value.shape)}."
        )

    if value.dtype != torch.long:
        raise ValueError(
            f"{name} must use torch.int64."
        )

    if value.layout != torch.strided:
        raise ValueError(
            f"{name} must use strided tensor layout."
        )

    if value.is_meta:
        raise ValueError(
            f"{name} cannot reside on the meta device."
        )

    if value.requires_grad:
        raise ValueError(
            f"{name} must not require gradients."
        )

    return (
        value
        .detach()
        .clone()
    )


def _require_shared_device(
    tensors: dict[str, torch.Tensor],
) -> torch.device:
    if not tensors:
        raise ValueError(
            "At least one tensor is required."
        )

    iterator = iter(
        tensors.items()
    )
    first_name, first_tensor = next(
        iterator
    )
    device = first_tensor.device

    for name, tensor in iterator:
        if tensor.device != device:
            raise ValueError(
                f"{name} device {tensor.device} does not match "
                f"{first_name} device {device}."
            )

    return device


def _normalize_execution_path(
    value: TemporalAttentionExecutionPath | str,
) -> TemporalAttentionExecutionPath:
    if isinstance(
        value,
        TemporalAttentionExecutionPath,
    ):
        return value

    try:
        return TemporalAttentionExecutionPath(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            f"Unknown temporal-attention execution path {value!r}. "
            f"Expected one of "
            f"{CANONICAL_TEMPORAL_ATTENTION_EXECUTION_PATHS}."
        ) from error


def _normalize_score_mode(
    value: TemporalAttentionScoreMode | str,
) -> TemporalAttentionScoreMode:
    if isinstance(
        value,
        TemporalAttentionScoreMode,
    ):
        return value

    try:
        return TemporalAttentionScoreMode(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TemporalAttentionScoreMode
        )
        raise ValueError(
            f"Unknown temporal-attention score mode {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_pooling_kind(
    value: TemporalPoolingKind | str,
) -> TemporalPoolingKind:
    if isinstance(
        value,
        TemporalPoolingKind,
    ):
        return value

    try:
        return TemporalPoolingKind(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TemporalPoolingKind
        )
        raise ValueError(
            f"Unknown temporal pooling kind {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_head_reduction(
    value: TemporalPoolingHeadReduction | str,
) -> TemporalPoolingHeadReduction:
    if isinstance(
        value,
        TemporalPoolingHeadReduction,
    ):
        return value

    try:
        return TemporalPoolingHeadReduction(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TemporalPoolingHeadReduction
        )
        raise ValueError(
            f"Unknown temporal pooling head reduction {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_zero_history_policy(
    value: TemporalPoolingZeroHistoryPolicy | str,
) -> TemporalPoolingZeroHistoryPolicy:
    if isinstance(
        value,
        TemporalPoolingZeroHistoryPolicy,
    ):
        return value

    try:
        return TemporalPoolingZeroHistoryPolicy(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TemporalPoolingZeroHistoryPolicy
        )
        raise ValueError(
            f"Unknown temporal pooling zero-history policy {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _normalize_padding_direction(
    value: TemporalPaddingDirection | str,
) -> TemporalPaddingDirection:
    if isinstance(
        value,
        TemporalPaddingDirection,
    ):
        return value

    try:
        return TemporalPaddingDirection(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TemporalPaddingDirection
        )
        raise ValueError(
            f"Unknown temporal padding direction {value!r}. "
            f"Expected one of {allowed}."
        ) from error


def _expected_pooling_kind(
    *,
    score_mode: TemporalAttentionScoreMode,
    num_heads: int,
) -> TemporalPoolingKind:
    if score_mode == TemporalAttentionScoreMode.UNIFORM:
        return TemporalPoolingKind.MASKED_MEAN

    if num_heads == 1:
        return TemporalPoolingKind.LEARNED_ATTENTION

    return TemporalPoolingKind.MULTIHEAD_ATTENTION


def _expected_output_dim(
    *,
    sequence_dim: int,
    num_heads: int,
    head_reduction: TemporalPoolingHeadReduction,
) -> int:
    if head_reduction == TemporalPoolingHeadReduction.CONCAT:
        return (
            sequence_dim
            * num_heads
        )

    return sequence_dim


# =============================================================================
# Execution metadata
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TemporalAttentionExecutionMetadata:
    """
    Immutable execution metadata for one Phase 8 temporal-attention run.

    ``history_lengths`` is source aligned with shape ``[N]``.
    ``nonempty_node_indices`` and ``zero_history_node_indices`` are exact,
    strictly ordered partitions derived from those lengths.
    """

    history_lengths: torch.Tensor
    nonempty_node_indices: torch.Tensor
    zero_history_node_indices: torch.Tensor

    source_padding_direction: (
        TemporalPaddingDirection
        | str
    )

    score_mode: (
        TemporalAttentionScoreMode
        | str
    )

    pooling_kind: (
        TemporalPoolingKind
        | str
    )

    head_reduction: (
        TemporalPoolingHeadReduction
        | str
    )

    zero_history_policy: (
        TemporalPoolingZeroHistoryPolicy
        | str
    )

    execution_path: (
        TemporalAttentionExecutionPath
        | str
    )

    training: bool

    scoring_executed: bool
    normalization_executed: bool
    pooling_executed: bool
    head_reduction_executed: bool

    storage_sequence_length: int
    sequence_dim: int
    num_heads: int
    output_dim: int

    schema_version: str = (
        TEMPORAL_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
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

        if history_lengths.numel() <= 0:
            raise ValueError(
                "history_lengths must describe at least one source node."
            )

        if bool(
            torch.any(
                history_lengths < 0
            ).item()
        ):
            raise ValueError(
                "history_lengths must be nonnegative."
            )

        padding_direction = _normalize_padding_direction(
            self.source_padding_direction
        )
        score_mode = _normalize_score_mode(
            self.score_mode
        )
        pooling_kind = _normalize_pooling_kind(
            self.pooling_kind
        )
        head_reduction = _normalize_head_reduction(
            self.head_reduction
        )
        zero_history_policy = _normalize_zero_history_policy(
            self.zero_history_policy
        )
        execution_path = _normalize_execution_path(
            self.execution_path
        )

        for name, value in (
            (
                "training",
                self.training,
            ),
            (
                "scoring_executed",
                self.scoring_executed,
            ),
            (
                "normalization_executed",
                self.normalization_executed,
            ),
            (
                "pooling_executed",
                self.pooling_executed,
            ),
            (
                "head_reduction_executed",
                self.head_reduction_executed,
            ),
        ):
            _require_boolean(
                name,
                value,
            )

        _require_positive_int(
            "storage_sequence_length",
            self.storage_sequence_length,
        )
        _require_positive_int(
            "sequence_dim",
            self.sequence_dim,
        )
        _require_positive_int(
            "num_heads",
            self.num_heads,
        )
        _require_positive_int(
            "output_dim",
            self.output_dim,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        if bool(
            torch.any(
                history_lengths
                > self.storage_sequence_length
            ).item()
        ):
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

        if not torch.equal(
            nonempty_node_indices,
            expected_nonempty,
        ):
            raise ValueError(
                "nonempty_node_indices must exactly identify positive "
                "history lengths in source order."
            )

        if not torch.equal(
            zero_history_node_indices,
            expected_zero,
        ):
            raise ValueError(
                "zero_history_node_indices must exactly identify zero "
                "history lengths in source order."
            )

        if (
            padding_direction
            == TemporalPaddingDirection.NONE
            and expected_zero.numel() > 0
        ):
            raise ValueError(
                "padding_direction='none' is incompatible with "
                "zero-history rows."
            )

        if (
            zero_history_policy
            == TemporalPoolingZeroHistoryPolicy.ERROR
            and expected_zero.numel() > 0
        ):
            raise ValueError(
                "zero_history_policy='error' is incompatible with "
                "zero-history rows."
            )

        if (
            zero_history_policy
            == TemporalPoolingZeroHistoryPolicy.LEARNED_FALLBACK
        ):
            raise ValueError(
                "Phase 8 execution metadata does not support "
                "zero_history_policy='learned_fallback'."
            )

        expected_pooling_kind = _expected_pooling_kind(
            score_mode=score_mode,
            num_heads=self.num_heads,
        )

        if pooling_kind != expected_pooling_kind:
            raise ValueError(
                "pooling_kind does not match score_mode and num_heads; "
                f"expected {expected_pooling_kind.value!r}."
            )

        if score_mode == TemporalAttentionScoreMode.UNIFORM:
            if self.num_heads != 1:
                raise ValueError(
                    "Uniform temporal attention requires num_heads=1."
                )

            if (
                head_reduction
                != TemporalPoolingHeadReduction.SINGLE_HEAD
            ):
                raise ValueError(
                    "Uniform temporal attention requires "
                    "head_reduction='single_head'."
                )

        elif self.num_heads == 1:
            if (
                head_reduction
                != TemporalPoolingHeadReduction.SINGLE_HEAD
            ):
                raise ValueError(
                    "One-head learned temporal attention requires "
                    "head_reduction='single_head'."
                )

        else:
            if head_reduction not in {
                TemporalPoolingHeadReduction.MEAN,
                TemporalPoolingHeadReduction.CONCAT,
            }:
                raise ValueError(
                    "Multihead Phase 8 temporal attention requires "
                    "head_reduction='mean' or 'concat'."
                )

        expected_output_dim = _expected_output_dim(
            sequence_dim=self.sequence_dim,
            num_heads=self.num_heads,
            head_reduction=head_reduction,
        )

        if self.output_dim != expected_output_dim:
            raise ValueError(
                "output_dim does not match the declared head reduction; "
                f"expected {expected_output_dim}, observed "
                f"{self.output_dim}."
            )

        all_zero = expected_nonempty.numel() == 0

        stage_flags = (
            self.scoring_executed,
            self.normalization_executed,
            self.pooling_executed,
            self.head_reduction_executed,
        )

        if execution_path == TemporalAttentionExecutionPath.STANDARD:
            if all_zero:
                raise ValueError(
                    "standard execution requires at least one nonempty node."
                )

            if not all(
                stage_flags
            ):
                raise ValueError(
                    "standard execution must report every Phase 8 stage "
                    "as executed."
                )

        else:
            if not all_zero:
                raise ValueError(
                    "all_zero_short_circuit requires an all-zero-history "
                    "batch."
                )

            if zero_history_policy != TemporalPoolingZeroHistoryPolicy.ZERO:
                raise ValueError(
                    "all_zero_short_circuit requires "
                    "zero_history_policy='zero'."
                )

            if any(
                stage_flags
            ):
                raise ValueError(
                    "all_zero_short_circuit must report every computational "
                    "stage as skipped."
                )

        object.__setattr__(
            self,
            "history_lengths",
            history_lengths,
        )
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
        object.__setattr__(
            self,
            "source_padding_direction",
            padding_direction,
        )
        object.__setattr__(
            self,
            "score_mode",
            score_mode,
        )
        object.__setattr__(
            self,
            "pooling_kind",
            pooling_kind,
        )
        object.__setattr__(
            self,
            "head_reduction",
            head_reduction,
        )
        object.__setattr__(
            self,
            "zero_history_policy",
            zero_history_policy,
        )
        object.__setattr__(
            self,
            "execution_path",
            execution_path,
        )

    # -------------------------------------------------------------------------
    # Structural properties
    # -------------------------------------------------------------------------

    @property
    def node_count(
        self,
    ) -> int:
        return int(
            self.history_lengths.numel()
        )

    @property
    def nonempty_node_count(
        self,
    ) -> int:
        return int(
            self.nonempty_node_indices.numel()
        )

    @property
    def zero_history_node_count(
        self,
    ) -> int:
        return int(
            self.zero_history_node_indices.numel()
        )

    @property
    def has_zero_history(
        self,
    ) -> bool:
        return self.zero_history_node_count > 0

    @property
    def all_zero_history(
        self,
    ) -> bool:
        return self.nonempty_node_count == 0

    @property
    def all_zero_history_short_circuit(
        self,
    ) -> bool:
        return (
            self.execution_path
            == TemporalAttentionExecutionPath.ALL_ZERO_SHORT_CIRCUIT
        )

    @property
    def max_valid_length(
        self,
    ) -> int:
        return int(
            self.history_lengths.max().item()
        )

    @property
    def total_valid_timestep_count(
        self,
    ) -> int:
        return int(
            self.history_lengths.sum().item()
        )

    @property
    def valid_node_head_row_count(
        self,
    ) -> int:
        return (
            self.nonempty_node_count
            * self.num_heads
        )

    @property
    def device(
        self,
    ) -> torch.device:
        return self.history_lengths.device

    @property
    def expected_score_shape(
        self,
    ) -> tuple[int, int, int]:
        return (
            self.node_count,
            self.num_heads,
            self.storage_sequence_length,
        )

    @property
    def expected_weight_shape(
        self,
    ) -> tuple[int, int, int]:
        return self.expected_score_shape

    @property
    def expected_per_head_pool_shape(
        self,
    ) -> tuple[int, int, int]:
        return (
            self.node_count,
            self.num_heads,
            self.sequence_dim,
        )

    @property
    def expected_output_shape(
        self,
    ) -> tuple[int, int]:
        return (
            self.node_count,
            self.output_dim,
        )

    # -------------------------------------------------------------------------
    # Deterministic identities
    # -------------------------------------------------------------------------

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_padding_direction": (
                self.source_padding_direction.value
            ),
            "score_mode": self.score_mode.value,
            "score_family": TEMPORAL_ATTENTION_SCORE_FAMILY,
            "pooling_kind": self.pooling_kind.value,
            "head_reduction": self.head_reduction.value,
            "zero_history_policy": self.zero_history_policy.value,
            "execution_path": self.execution_path.value,
            "training": self.training,
            "scoring_executed": self.scoring_executed,
            "normalization_executed": self.normalization_executed,
            "pooling_executed": self.pooling_executed,
            "head_reduction_executed": (
                self.head_reduction_executed
            ),
            "storage_sequence_length": self.storage_sequence_length,
            "sequence_dim": self.sequence_dim,
            "num_heads": self.num_heads,
            "output_dim": self.output_dim,
            "node_count": self.node_count,
            "nonempty_node_count": self.nonempty_node_count,
            "zero_history_node_count": self.zero_history_node_count,
            "max_valid_length": self.max_valid_length,
            "total_valid_timestep_count": (
                self.total_valid_timestep_count
            ),
            "valid_node_head_row_count": (
                self.valid_node_head_row_count
            ),
            "weight_axis_order": TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER,
            "key_policy": TEMPORAL_ATTENTION_KEY_POLICY,
            "value_policy": TEMPORAL_ATTENTION_VALUE_POLICY,
            "query_policy": TEMPORAL_ATTENTION_QUERY_POLICY,
            "head_concat_order": TEMPORAL_ATTENTION_HEAD_CONCAT_ORDER,
            "scientific_interpretation": (
                TEMPORAL_ATTENTION_EXECUTION_METADATA_SCIENTIFIC_INTERPRETATION
            ),
        }

    def value_fingerprint(
        self,
    ) -> str:
        return _tensor_fingerprint(
            {
                "history_lengths": self.history_lengths,
                "nonempty_node_indices": self.nonempty_node_indices,
                "zero_history_node_indices": (
                    self.zero_history_node_indices
                ),
            }
        )

    def fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            {
                "semantic": self.semantic_dict(),
                "value_fingerprint": self.value_fingerprint(),
            }
        )

    # -------------------------------------------------------------------------
    # Validated reconstruction
    # -------------------------------------------------------------------------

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
            source_padding_direction=self.source_padding_direction,
            score_mode=self.score_mode,
            pooling_kind=self.pooling_kind,
            head_reduction=self.head_reduction,
            zero_history_policy=self.zero_history_policy,
            execution_path=self.execution_path,
            training=self.training,
            scoring_executed=self.scoring_executed,
            normalization_executed=self.normalization_executed,
            pooling_executed=self.pooling_executed,
            head_reduction_executed=self.head_reduction_executed,
            storage_sequence_length=self.storage_sequence_length,
            sequence_dim=self.sequence_dim,
            num_heads=self.num_heads,
            output_dim=self.output_dim,
            schema_version=self.schema_version,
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
# Complete temporal-attention run
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TemporalAttentionRun:
    """
    Phase 8 result preserving the existing public temporal-pooling output.

    The run introduces no competing pooled-output contract and retains no
    duplicate per-head pooled-state tensor.
    """

    public_output: TemporalPoolingOutput
    execution_metadata: TemporalAttentionExecutionMetadata

    run_name: str = "temporal_attention_run"

    schema_version: str = (
        TEMPORAL_ATTENTION_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.public_output,
            TemporalPoolingOutput,
        ):
            raise TypeError(
                "public_output must be a TemporalPoolingOutput."
            )

        if not isinstance(
            self.execution_metadata,
            TemporalAttentionExecutionMetadata,
        ):
            raise TypeError(
                "execution_metadata must be "
                "TemporalAttentionExecutionMetadata."
            )

        _require_nonempty_string(
            "run_name",
            self.run_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        output = self.public_output
        metadata = self.execution_metadata
        source = output.source_encoding

        if metadata.node_count != output.node_count:
            raise ValueError(
                "Execution metadata node count must match public output."
            )

        if metadata.device != output.device:
            raise ValueError(
                "Execution metadata device must match public output."
            )

        if metadata.storage_sequence_length != output.sequence_length:
            raise ValueError(
                "Execution metadata storage sequence length must match "
                "public output."
            )

        if metadata.sequence_dim != source.hidden_dim:
            raise ValueError(
                "Execution metadata sequence_dim must match source encoding."
            )

        if metadata.num_heads != output.num_heads:
            raise ValueError(
                "Execution metadata num_heads must match pooling weights."
            )

        if metadata.output_dim != output.output_dim:
            raise ValueError(
                "Execution metadata output_dim must match pooled memory."
            )

        if not torch.equal(
            metadata.history_lengths,
            output.valid_lengths,
        ):
            raise ValueError(
                "Execution metadata history_lengths must exactly equal the "
                "source valid lengths."
            )

        if (
            metadata.source_padding_direction
            != output.source_history.padding_direction
        ):
            raise ValueError(
                "Execution metadata source padding direction must match "
                "source history."
            )

        if metadata.pooling_kind != output.pooling_kind:
            raise ValueError(
                "Execution metadata pooling_kind must match public output."
            )

        if metadata.head_reduction != output.head_reduction:
            raise ValueError(
                "Execution metadata head_reduction must match public output."
            )

        if metadata.zero_history_policy != output.zero_history_policy:
            raise ValueError(
                "Execution metadata zero_history_policy must match "
                "public output."
            )

        if metadata.all_zero_history_short_circuit:
            if not torch.equal(
                output.pooling_weights,
                torch.zeros_like(
                    output.pooling_weights
                ),
            ):
                raise ValueError(
                    "All-zero short-circuit weights must be exactly zero."
                )

            if not torch.equal(
                output.pooled_memory,
                torch.zeros_like(
                    output.pooled_memory
                ),
            ):
                raise ValueError(
                    "All-zero short-circuit pooled output must be exactly "
                    "zero."
                )

    # -------------------------------------------------------------------------
    # Public-output convenience
    # -------------------------------------------------------------------------

    @property
    def pooled_memory(
        self,
    ) -> torch.Tensor:
        return self.public_output.pooled_memory

    @property
    def pooling_weights(
        self,
    ) -> torch.Tensor:
        return self.public_output.pooling_weights

    @property
    def source_encoding(
        self,
    ):
        return self.public_output.source_encoding

    @property
    def source_history(
        self,
    ):
        return self.public_output.source_history

    @property
    def score_mode(
        self,
    ) -> TemporalAttentionScoreMode:
        return self.execution_metadata.score_mode

    @property
    def execution_path(
        self,
    ) -> TemporalAttentionExecutionPath:
        return self.execution_metadata.execution_path

    @property
    def pooling_kind(
        self,
    ) -> TemporalPoolingKind:
        return self.public_output.pooling_kind

    @property
    def head_reduction(
        self,
    ) -> TemporalPoolingHeadReduction:
        return self.public_output.head_reduction

    @property
    def zero_history_policy(
        self,
    ) -> TemporalPoolingZeroHistoryPolicy:
        return self.public_output.zero_history_policy

    @property
    def node_count(
        self,
    ) -> int:
        return self.public_output.node_count

    @property
    def sequence_length(
        self,
    ) -> int:
        return self.public_output.sequence_length

    @property
    def sequence_dim(
        self,
    ) -> int:
        return self.source_encoding.hidden_dim

    @property
    def num_heads(
        self,
    ) -> int:
        return self.public_output.num_heads

    @property
    def output_dim(
        self,
    ) -> int:
        return self.public_output.output_dim

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.public_output.dtype

    @property
    def device(
        self,
    ) -> torch.device:
        return self.public_output.device

    @property
    def all_zero_history_short_circuit(
        self,
    ) -> bool:
        return (
            self.execution_metadata
            .all_zero_history_short_circuit
        )

    # -------------------------------------------------------------------------
    # Provenance convenience
    # -------------------------------------------------------------------------

    @property
    def architecture_fingerprint(
        self,
    ) -> str:
        return self.public_output.architecture_fingerprint

    @property
    def parameter_snapshot_fingerprint(
        self,
    ) -> str | None:
        return (
            self.public_output
            .parameter_snapshot_fingerprint
        )

    @property
    def computation_lineage_fingerprint(
        self,
    ) -> str:
        return (
            self.public_output
            .computation_lineage_fingerprint
        )

    # -------------------------------------------------------------------------
    # Deterministic identities
    # -------------------------------------------------------------------------

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "score_mode": self.score_mode.value,
            "pooling_kind": self.pooling_kind.value,
            "head_reduction": self.head_reduction.value,
            "zero_history_policy": self.zero_history_policy.value,
            "execution_path": self.execution_path.value,
            "node_count": self.node_count,
            "sequence_length": self.sequence_length,
            "sequence_dim": self.sequence_dim,
            "num_heads": self.num_heads,
            "output_dim": self.output_dim,
            "execution_metadata_fingerprint": (
                self.execution_metadata.fingerprint()
            ),
            "public_output_lineage_fingerprint": (
                self.public_output.lineage_fingerprint()
            ),
            "scientific_interpretation": (
                TEMPORAL_ATTENTION_RUN_SCIENTIFIC_INTERPRETATION
            ),
        }

    def semantic_fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.semantic_dict()
        )

    def value_fingerprint(
        self,
    ) -> str:
        return self.public_output.value_fingerprint()

    def lineage_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "semantic": self.semantic_dict(),
            "architecture_fingerprint": self.architecture_fingerprint,
            "parameter_snapshot_fingerprint": (
                self.parameter_snapshot_fingerprint
            ),
            "computation_lineage_fingerprint": (
                self.computation_lineage_fingerprint
            ),
            "public_output_value_fingerprint": (
                self.public_output.value_fingerprint()
            ),
        }

    def lineage_fingerprint(
        self,
    ) -> str:
        return _fingerprint(
            self.lineage_dict()
        )

    def fingerprint(
        self,
    ) -> str:
        return self.lineage_fingerprint()

    # -------------------------------------------------------------------------
    # Validated reconstruction
    # -------------------------------------------------------------------------

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> Self:
        return type(self)(
            public_output=self.public_output.to(
                device,
                non_blocking=non_blocking,
            ),
            execution_metadata=self.execution_metadata.to(
                device,
                non_blocking=non_blocking,
            ),
            run_name=self.run_name,
            schema_version=self.schema_version,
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
# Compact aliases
# =============================================================================


TemporalAttentionMetadata = TemporalAttentionExecutionMetadata
TemporalAttentionResult = TemporalAttentionRun
GenericTemporalAttentionRun = TemporalAttentionRun


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Identity and frozen interpretation.
    "TEMPORAL_ATTENTION_SCHEMAS_VERSION",
    "TEMPORAL_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION",
    "TEMPORAL_ATTENTION_RUN_SCHEMA_VERSION",
    "TEMPORAL_ATTENTION_WEIGHT_AXIS_ORDER",
    "TEMPORAL_ATTENTION_SCORE_FAMILY",
    "TEMPORAL_ATTENTION_KEY_POLICY",
    "TEMPORAL_ATTENTION_VALUE_POLICY",
    "TEMPORAL_ATTENTION_QUERY_POLICY",
    "TEMPORAL_ATTENTION_HEAD_CONCAT_ORDER",
    "TEMPORAL_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY",
    "TEMPORAL_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY",
    "TEMPORAL_ATTENTION_EXECUTION_METADATA_SCIENTIFIC_INTERPRETATION",
    "TEMPORAL_ATTENTION_RUN_SCIENTIFIC_INTERPRETATION",

    # Runtime vocabulary.
    "TemporalAttentionExecutionPath",
    "CANONICAL_TEMPORAL_ATTENTION_EXECUTION_PATHS",

    # Runtime contracts.
    "TemporalAttentionExecutionMetadata",
    "TemporalAttentionRun",

    # Compact aliases.
    "TemporalAttentionMetadata",
    "TemporalAttentionResult",
    "GenericTemporalAttentionRun",
)
