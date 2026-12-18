"""
Immutable runtime schemas for Phase 7 temporal Transformer encoders.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                transformer_encoder/
                    schemas.py

The public Transformer contract is split into five objects:

``TransformerExecutionMetadata``
    Auditable node partitioning, attention direction, trace policy, and
    execution-path metadata.

``TransformerAttentionSummary``
    Detached scalar summaries of model-assigned temporal attention weights.

``TransformerAttentionTrace``
    Optional detached pre-dropout normalized attention probabilities for one
    Transformer layer, or their scalar summary.

``TransformerLayerTrace``
    The layer index together with that layer's attention trace.

``TransformerEncoderRun``
    The shared ``TemporalSequenceEncoding`` plus optional per-layer traces and
    execution metadata.

The architecture-neutral public output remains:

    TemporalSequenceEncoding.encoded_sequence: [N, T, H]

Full attention traces use source-aligned axes:

    [N, heads, query_time, key_time]

Position and time boundary
--------------------------
Implemented Phase 7 positional policies operate on logical sequence position.
They do not silently reinterpret calendar dates, elapsed durations, or the
source storage slot as the same concept.

Mask boundary
-------------
Project-level Boolean attention masks use ``True = allowed``. Padded keys never
contribute. Padded query outputs and trace rows are restored to exact zero.
Zero-history nodes bypass the attention kernel and are scattered as exact-zero
outputs and traces without fake observations.

Trace semantics
---------------
A computed attention trace represents pre-dropout normalized attention
probabilities. It is descriptive of the model's internal weighting and is not a
causal effect, feature-importance guarantee, or mechanistic explanation.

Mutation boundary
-----------------
Execution-index tensors and retained probability tensors are detached and
cloned during schema construction. The shared public sequence output and
private canonical value tensors are not cloned because they may participate in
autograd.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from enum import StrEnum
from hashlib import sha256
import json
import math
from typing import Any, Final, Self

import torch

from ..config import (
    TransformerPositionalEncodingKind,
)
from ..schemas.history_inputs import (
    HistoricalSequenceInputs,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoderKind,
    TemporalSequenceEncoding,
)
from ..schemas.temporal_coordinates import (
    TemporalPaddingDirection,
)


# =============================================================================
# Schema identity and frozen semantic policies
# =============================================================================


TRANSFORMER_SCHEMAS_VERSION: Final[str] = "0.1"

TRANSFORMER_EXECUTION_METADATA_SCHEMA_VERSION: Final[str] = "0.1"

TRANSFORMER_ATTENTION_SUMMARY_SCHEMA_VERSION: Final[str] = "0.1"

TRANSFORMER_ATTENTION_TRACE_SCHEMA_VERSION: Final[str] = "0.1"

TRANSFORMER_LAYER_TRACE_SCHEMA_VERSION: Final[str] = "0.1"

TRANSFORMER_SEQUENCE_ENCODER_RUN_SCHEMA_VERSION: Final[str] = "0.1"

TRANSFORMER_CANONICAL_BATCH_SCHEMA_VERSION: Final[str] = "0.1"

TRANSFORMER_CANONICAL_PADDING_DIRECTION: Final[
    TemporalPaddingDirection
] = TemporalPaddingDirection.RIGHT

TRANSFORMER_ATTENTION_TRACE_AXIS_ORDER: Final[str] = (
    "node_head_query_key"
)

TRANSFORMER_ATTENTION_MASK_POLARITY: Final[str] = (
    "true_means_allowed"
)

TRANSFORMER_ATTENTION_PROBABILITY_ROW_POLICY: Final[str] = (
    "valid_query_rows_sum_to_one_invalid_query_rows_exact_zero"
)

TRANSFORMER_ZERO_HISTORY_TRACE_POLICY: Final[str] = (
    "exact_zero_placeholder_marked_not_computed"
)

TRANSFORMER_EXECUTION_METADATA_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "execution_partition_and_trace_lineage_not_model_explanation"
)

TRANSFORMER_ATTENTION_SUMMARY_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "descriptive_model_attention_statistics_not_feature_importance_or_causality"
)

TRANSFORMER_ATTENTION_TRACE_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "model_assigned_temporal_attention_weights_not_causal_effects"
)

TRANSFORMER_SEQUENCE_ENCODER_RUN_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "contextual_temporal_representation_and_optional_attention_trace_not_causal_explanation"
)

TRANSFORMER_CANONICAL_BATCH_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "logical_sequence_layout_transformation_not_time_encoding"
)

TRANSFORMER_ATTENTION_VALIDATION_ATOL: Final[float] = 1e-5

TRANSFORMER_NEAR_ONE_HOT_THRESHOLD: Final[float] = 0.99


# =============================================================================
# Controlled runtime vocabularies
# =============================================================================


class TransformerTracePolicy(StrEnum):
    """Attention artifacts retained for one Transformer execution."""

    NONE = "none"
    SUMMARY = "summary"
    FULL = "full"


class TransformerAttentionExecutionPath(StrEnum):
    """Numerical attention route used by one encoder execution."""

    SDPA_FAST = "sdpa_fast"
    MANUAL_PROBABILITY = "manual_probability"
    ALL_ZERO_SHORT_CIRCUIT = "all_zero_short_circuit"


class TransformerAttentionProbabilitySemantics(StrEnum):
    """Mathematical meaning of a retained attention-probability tensor."""

    PRE_DROPOUT_NORMALIZED = (
        "pre_dropout_normalized_attention_probabilities"
    )


class TransformerCanonicalPaddingPolicy(StrEnum):
    """Canonical temporal layout used internally by Phase 7."""

    RIGHT_PADDED_VALID_PREFIX = "right_padded_valid_prefix"


class TransformerAttentionDirection(StrEnum):
    """Visibility relation between logical query and key positions."""

    BIDIRECTIONAL = "bidirectional"
    CAUSAL = "causal"


CANONICAL_TRANSFORMER_TRACE_POLICIES: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in TransformerTracePolicy
)

CANONICAL_TRANSFORMER_ATTENTION_EXECUTION_PATHS: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in TransformerAttentionExecutionPath
)

CANONICAL_TRANSFORMER_ATTENTION_PROBABILITY_SEMANTICS: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in TransformerAttentionProbabilitySemantics
)

CANONICAL_TRANSFORMER_PADDING_POLICIES: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in TransformerCanonicalPaddingPolicy
)

CANONICAL_TRANSFORMER_ATTENTION_DIRECTIONS: Final[
    tuple[str, ...]
] = tuple(
    member.value
    for member in TransformerAttentionDirection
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


def _require_nonnegative_int(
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

    if value < 0:
        raise ValueError(
            f"{name} must be nonnegative."
        )


def _require_finite_number(
    name: str,
    value: int | float,
) -> float:
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            (
                int,
                float,
            ),
        )
    ):
        raise TypeError(
            f"{name} must be numeric."
        )

    converted = float(
        value
    )

    if not math.isfinite(
        converted
    ):
        raise ValueError(
            f"{name} must be finite."
        )

    return converted


def _require_optional_finite_number(
    name: str,
    value: int | float | None,
) -> float | None:
    if value is None:
        return None

    return _require_finite_number(
        name,
        value,
    )


def _require_unit_interval(
    name: str,
    value: int | float,
    *,
    tolerance: float = TRANSFORMER_ATTENTION_VALIDATION_ATOL,
) -> float:
    converted = _require_finite_number(
        name,
        value,
    )

    if converted < -tolerance or converted > 1.0 + tolerance:
        raise ValueError(
            f"{name} must lie in [0, 1] within tolerance."
        )

    return converted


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


def _clone_index_matrix(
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

    if value.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional; observed "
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


def _clone_probability_tensor(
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

    if value.ndim != 4:
        raise ValueError(
            f"{name} must have shape [N, heads, T, T]; observed "
            f"{tuple(value.shape)}."
        )

    if not value.dtype.is_floating_point:
        raise ValueError(
            f"{name} must use a floating-point dtype."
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
            f"{name} must be detached and must not require gradients."
        )

    if not bool(
        torch.isfinite(
            value
        ).all().item()
    ):
        raise ValueError(
            f"{name} must contain only finite values."
        )

    if int(
        value.shape[0]
    ) <= 0:
        raise ValueError(
            f"{name} must describe at least one source node."
        )

    if int(
        value.shape[1]
    ) <= 0:
        raise ValueError(
            f"{name} must describe at least one attention head."
        )

    if (
        int(
            value.shape[2]
        )
        <= 0
        or int(
            value.shape[3]
        )
        <= 0
    ):
        raise ValueError(
            f"{name} query and key dimensions must be positive."
        )

    if value.shape[2] != value.shape[3]:
        raise ValueError(
            f"{name} must use equal query and key sequence lengths."
        )

    tolerance = TRANSFORMER_ATTENTION_VALIDATION_ATOL

    if bool(
        torch.any(
            value < -tolerance
        ).item()
    ):
        raise ValueError(
            f"{name} cannot contain negative probabilities."
        )

    if bool(
        torch.any(
            value > 1.0 + tolerance
        ).item()
    ):
        raise ValueError(
            f"{name} cannot contain probabilities greater than one."
        )

    return (
        value
        .detach()
        .clone()
        .contiguous()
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


def _validate_strictly_increasing(
    name: str,
    values: torch.Tensor,
) -> None:
    if values.numel() <= 1:
        return

    if not bool(
        torch.all(
            values[1:]
            > values[:-1]
        ).item()
    ):
        raise ValueError(
            f"{name} must be strictly increasing."
        )


def _require_exact_zero(
    name: str,
    value: torch.Tensor,
) -> None:
    if value.numel() == 0:
        return

    if bool(
        torch.any(
            value != 0
        ).item()
    ):
        raise ValueError(
            f"{name} must be exactly zero."
        )


def _normalize_trace_policy(
    value: TransformerTracePolicy | str,
) -> TransformerTracePolicy:
    if isinstance(
        value,
        TransformerTracePolicy,
    ):
        return value

    try:
        return TransformerTracePolicy(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            f"Unknown Transformer trace policy {value!r}. Expected one "
            f"of {CANONICAL_TRANSFORMER_TRACE_POLICIES}."
        ) from error


def _normalize_execution_path(
    value: TransformerAttentionExecutionPath | str,
) -> TransformerAttentionExecutionPath:
    if isinstance(
        value,
        TransformerAttentionExecutionPath,
    ):
        return value

    try:
        return TransformerAttentionExecutionPath(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Unknown Transformer attention execution path "
            f"{value!r}. Expected one of "
            f"{CANONICAL_TRANSFORMER_ATTENTION_EXECUTION_PATHS}."
        ) from error


def _normalize_probability_semantics(
    value: TransformerAttentionProbabilitySemantics | str,
) -> TransformerAttentionProbabilitySemantics:
    if isinstance(
        value,
        TransformerAttentionProbabilitySemantics,
    ):
        return value

    try:
        return TransformerAttentionProbabilitySemantics(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Unknown Transformer attention-probability semantics "
            f"{value!r}."
        ) from error


def _normalize_padding_policy(
    value: TransformerCanonicalPaddingPolicy | str,
) -> TransformerCanonicalPaddingPolicy:
    if isinstance(
        value,
        TransformerCanonicalPaddingPolicy,
    ):
        return value

    try:
        return TransformerCanonicalPaddingPolicy(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            f"Unknown Transformer canonical padding policy {value!r}."
        ) from error


def _normalize_attention_direction(
    value: TransformerAttentionDirection | str,
) -> TransformerAttentionDirection:
    if isinstance(
        value,
        TransformerAttentionDirection,
    ):
        return value

    try:
        return TransformerAttentionDirection(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            f"Unknown Transformer attention direction {value!r}. Expected "
            f"one of {CANONICAL_TRANSFORMER_ATTENTION_DIRECTIONS}."
        ) from error


def _normalize_position_policy(
    value: TransformerPositionalEncodingKind | str,
) -> TransformerPositionalEncodingKind:
    if isinstance(
        value,
        TransformerPositionalEncodingKind,
    ):
        return value

    try:
        return TransformerPositionalEncodingKind(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        allowed = tuple(
            member.value
            for member in TransformerPositionalEncodingKind
        )
        raise ValueError(
            f"Unknown Transformer positional encoding {value!r}. "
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
            f"Unknown temporal padding direction {value!r}. Expected "
            f"one of {allowed}."
        ) from error


# =============================================================================
# Transformer execution metadata
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerExecutionMetadata:
    """
    Immutable source partition and execution/trace lineage metadata.

    ``history_lengths`` is source-aligned ``[N]``. Nonempty and zero-history
    node indices are strictly increasing original node indices and jointly form
    an exact partition of ``range(N)``.
    """

    history_lengths: torch.Tensor
    nonempty_node_indices: torch.Tensor
    zero_history_node_indices: torch.Tensor

    original_padding_direction: (
        TemporalPaddingDirection
        | str
    )

    canonical_padding_policy: (
        TransformerCanonicalPaddingPolicy
        | str
    )

    attention_direction: (
        TransformerAttentionDirection
        | str
    )

    position_policy: (
        TransformerPositionalEncodingKind
        | str
    )

    trace_policy: (
        TransformerTracePolicy
        | str
    )

    attention_execution_path: (
        TransformerAttentionExecutionPath
        | str
    )

    training: bool

    attention_dropout_active: bool
    feed_forward_dropout_active: bool
    residual_dropout_active: bool

    all_zero_history_short_circuit: bool
    attention_kernel_executed: bool
    trace_contains_computed_probabilities: bool

    canonicalization_version: str

    storage_sequence_length: int
    max_valid_length: int
    num_layers: int
    num_heads: int

    schema_version: str = (
        TRANSFORMER_EXECUTION_METADATA_SCHEMA_VERSION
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
            self.original_padding_direction
        )
        padding_policy = _normalize_padding_policy(
            self.canonical_padding_policy
        )
        attention_direction = _normalize_attention_direction(
            self.attention_direction
        )
        position_policy = _normalize_position_policy(
            self.position_policy
        )
        trace_policy = _normalize_trace_policy(
            self.trace_policy
        )
        execution_path = _normalize_execution_path(
            self.attention_execution_path
        )

        for name, value in (
            (
                "training",
                self.training,
            ),
            (
                "attention_dropout_active",
                self.attention_dropout_active,
            ),
            (
                "feed_forward_dropout_active",
                self.feed_forward_dropout_active,
            ),
            (
                "residual_dropout_active",
                self.residual_dropout_active,
            ),
            (
                "all_zero_history_short_circuit",
                self.all_zero_history_short_circuit,
            ),
            (
                "attention_kernel_executed",
                self.attention_kernel_executed,
            ),
            (
                "trace_contains_computed_probabilities",
                self.trace_contains_computed_probabilities,
            ),
        ):
            _require_boolean(
                name,
                value,
            )

        _require_nonempty_string(
            "canonicalization_version",
            self.canonicalization_version,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        _require_positive_int(
            "storage_sequence_length",
            self.storage_sequence_length,
        )
        _require_nonnegative_int(
            "max_valid_length",
            self.max_valid_length,
        )
        _require_positive_int(
            "num_layers",
            self.num_layers,
        )
        _require_positive_int(
            "num_heads",
            self.num_heads,
        )

        if self.max_valid_length > self.storage_sequence_length:
            raise ValueError(
                "max_valid_length cannot exceed storage_sequence_length."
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

        expected_max = int(
            history_lengths.max().item()
        )

        if self.max_valid_length != expected_max:
            raise ValueError(
                "max_valid_length must exactly equal max(history_lengths)."
            )

        node_count = int(
            history_lengths.numel()
        )
        nonempty_count = int(
            nonempty_node_indices.numel()
        )
        zero_count = int(
            zero_history_node_indices.numel()
        )

        if nonempty_count + zero_count != node_count:
            raise ValueError(
                "Nonempty and zero-history node indices must partition "
                "the complete source node axis."
            )

        _validate_strictly_increasing(
            "nonempty_node_indices",
            nonempty_node_indices,
        )
        _validate_strictly_increasing(
            "zero_history_node_indices",
            zero_history_node_indices,
        )

        complete_partition = torch.cat(
            (
                nonempty_node_indices,
                zero_history_node_indices,
            ),
            dim=0,
        )
        expected_nodes = torch.arange(
            node_count,
            dtype=torch.long,
            device=history_lengths.device,
        )

        if not torch.equal(
            torch.sort(
                complete_partition
            ).values,
            expected_nodes,
        ):
            raise ValueError(
                "Nonempty and zero-history node indices must be unique, "
                "disjoint, and jointly equal range(N)."
            )

        if nonempty_count > 0:
            nonempty_lengths = history_lengths.index_select(
                0,
                nonempty_node_indices,
            )

            if bool(
                torch.any(
                    nonempty_lengths <= 0
                ).item()
            ):
                raise ValueError(
                    "Every nonempty node must have positive history length."
                )

        if zero_count > 0:
            zero_lengths = history_lengths.index_select(
                0,
                zero_history_node_indices,
            )

            if bool(
                torch.any(
                    zero_lengths != 0
                ).item()
            ):
                raise ValueError(
                    "Every zero-history node must have history length zero."
                )

        expected_all_zero = nonempty_count == 0

        if self.all_zero_history_short_circuit != expected_all_zero:
            raise ValueError(
                "all_zero_history_short_circuit must exactly match whether "
                "the batch contains no nonempty node."
            )

        if self.attention_dropout_active and not self.training:
            raise ValueError(
                "attention_dropout_active requires training=True."
            )

        if self.feed_forward_dropout_active and not self.training:
            raise ValueError(
                "feed_forward_dropout_active requires training=True."
            )

        if self.residual_dropout_active and not self.training:
            raise ValueError(
                "residual_dropout_active requires training=True."
            )

        if execution_path == TransformerAttentionExecutionPath.SDPA_FAST:
            if trace_policy != TransformerTracePolicy.NONE:
                raise ValueError(
                    "sdpa_fast execution requires trace_policy='none'."
                )

            if expected_all_zero:
                raise ValueError(
                    "sdpa_fast execution requires at least one nonempty node."
                )

            if not self.attention_kernel_executed:
                raise ValueError(
                    "sdpa_fast execution must report attention execution."
                )

            if self.trace_contains_computed_probabilities:
                raise ValueError(
                    "sdpa_fast execution does not retain probabilities."
                )

        elif (
            execution_path
            == TransformerAttentionExecutionPath.MANUAL_PROBABILITY
        ):
            if trace_policy not in (
                TransformerTracePolicy.SUMMARY,
                TransformerTracePolicy.FULL,
            ):
                raise ValueError(
                    "manual_probability execution requires summary or full "
                    "tracing."
                )

            if expected_all_zero:
                raise ValueError(
                    "manual_probability execution requires at least one "
                    "nonempty node."
                )

            if not self.attention_kernel_executed:
                raise ValueError(
                    "manual_probability execution must report attention "
                    "execution."
                )

            if not self.trace_contains_computed_probabilities:
                raise ValueError(
                    "manual_probability execution must report computed "
                    "probabilities."
                )

        else:
            if not expected_all_zero:
                raise ValueError(
                    "all_zero_short_circuit requires an all-zero-history "
                    "batch."
                )

            if self.attention_kernel_executed:
                raise ValueError(
                    "all_zero_short_circuit must not execute attention."
                )

            if self.trace_contains_computed_probabilities:
                raise ValueError(
                    "all_zero_short_circuit cannot report computed "
                    "probabilities."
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
            "original_padding_direction",
            padding_direction,
        )
        object.__setattr__(
            self,
            "canonical_padding_policy",
            padding_policy,
        )
        object.__setattr__(
            self,
            "attention_direction",
            attention_direction,
        )
        object.__setattr__(
            self,
            "position_policy",
            position_policy,
        )
        object.__setattr__(
            self,
            "trace_policy",
            trace_policy,
        )
        object.__setattr__(
            self,
            "attention_execution_path",
            execution_path,
        )

    @property
    def source_node_count(
        self,
    ) -> int:
        return int(
            self.history_lengths.numel()
        )

    @property
    def node_count(
        self,
    ) -> int:
        return self.source_node_count

    @property
    def nonempty_node_count(
        self,
    ) -> int:
        return int(
            self.nonempty_node_indices.numel()
        )

    @property
    def zero_history_count(
        self,
    ) -> int:
        return int(
            self.zero_history_node_indices.numel()
        )

    @property
    def has_zero_history(
        self,
    ) -> bool:
        return self.zero_history_count > 0

    @property
    def all_zero_history(
        self,
    ) -> bool:
        return self.nonempty_node_count == 0

    @property
    def device(
        self,
    ) -> torch.device:
        return self.history_lengths.device

    @property
    def canonical_padding_direction(
        self,
    ) -> TemporalPaddingDirection:
        return TRANSFORMER_CANONICAL_PADDING_DIRECTION

    @property
    def total_valid_timestep_count(
        self,
    ) -> int:
        return int(
            self.history_lengths.sum().item()
        )

    @property
    def expected_attention_row_count(
        self,
    ) -> int:
        if not self.trace_contains_computed_probabilities:
            return 0

        return (
            self.total_valid_timestep_count
            * self.num_heads
        )

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "original_padding_direction": (
                self.original_padding_direction.value
            ),
            "canonical_padding_policy": (
                self.canonical_padding_policy.value
            ),
            "canonical_padding_direction": (
                self.canonical_padding_direction.value
            ),
            "attention_direction": self.attention_direction.value,
            "position_policy": self.position_policy.value,
            "trace_policy": self.trace_policy.value,
            "attention_execution_path": (
                self.attention_execution_path.value
            ),
            "training": self.training,
            "attention_dropout_active": self.attention_dropout_active,
            "feed_forward_dropout_active": (
                self.feed_forward_dropout_active
            ),
            "residual_dropout_active": self.residual_dropout_active,
            "all_zero_history_short_circuit": (
                self.all_zero_history_short_circuit
            ),
            "attention_kernel_executed": self.attention_kernel_executed,
            "trace_contains_computed_probabilities": (
                self.trace_contains_computed_probabilities
            ),
            "canonicalization_version": self.canonicalization_version,
            "storage_sequence_length": self.storage_sequence_length,
            "max_valid_length": self.max_valid_length,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "source_node_count": self.source_node_count,
            "nonempty_node_count": self.nonempty_node_count,
            "zero_history_count": self.zero_history_count,
            "scientific_interpretation": (
                TRANSFORMER_EXECUTION_METADATA_SCIENTIFIC_INTERPRETATION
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
            original_padding_direction=self.original_padding_direction,
            canonical_padding_policy=self.canonical_padding_policy,
            attention_direction=self.attention_direction,
            position_policy=self.position_policy,
            trace_policy=self.trace_policy,
            attention_execution_path=self.attention_execution_path,
            training=self.training,
            attention_dropout_active=self.attention_dropout_active,
            feed_forward_dropout_active=self.feed_forward_dropout_active,
            residual_dropout_active=self.residual_dropout_active,
            all_zero_history_short_circuit=(
                self.all_zero_history_short_circuit
            ),
            attention_kernel_executed=self.attention_kernel_executed,
            trace_contains_computed_probabilities=(
                self.trace_contains_computed_probabilities
            ),
            canonicalization_version=self.canonicalization_version,
            storage_sequence_length=self.storage_sequence_length,
            max_valid_length=self.max_valid_length,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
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
# Detached attention summaries
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerAttentionSummary:
    """
    Detached scalar summary over node/head/query attention rows.

    ``valid_query_count`` counts valid node/head/query rows. Therefore a
    computed layer with ``H`` heads has:

        valid_query_count = H * timestep_mask.sum()
    """

    valid_query_count: int

    mean_entropy: float | None
    mean_normalized_entropy: float | None
    mean_max_probability: float | None

    maximum_row_normalization_error: float | None
    maximum_invalid_key_mass: float | None
    maximum_padded_query_mass: float | None
    maximum_future_mass: float | None

    near_one_hot_fraction: float | None
    near_one_hot_threshold: float = (
        TRANSFORMER_NEAR_ONE_HOT_THRESHOLD
    )

    schema_version: str = (
        TRANSFORMER_ATTENTION_SUMMARY_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_nonnegative_int(
            "valid_query_count",
            self.valid_query_count,
        )
        threshold = _require_unit_interval(
            "near_one_hot_threshold",
            self.near_one_hot_threshold,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        metric_names = (
            "mean_entropy",
            "mean_normalized_entropy",
            "mean_max_probability",
            "maximum_row_normalization_error",
            "maximum_invalid_key_mass",
            "maximum_padded_query_mass",
            "maximum_future_mass",
            "near_one_hot_fraction",
        )
        normalized: dict[str, float | None] = {}

        for name in metric_names:
            normalized[name] = _require_optional_finite_number(
                name,
                getattr(
                    self,
                    name,
                ),
            )

        if self.valid_query_count == 0:
            for name, value in normalized.items():
                if value is not None:
                    raise ValueError(
                        f"{name} must be None when valid_query_count is zero."
                    )
        else:
            required = (
                "mean_entropy",
                "mean_normalized_entropy",
                "mean_max_probability",
                "maximum_row_normalization_error",
                "maximum_invalid_key_mass",
                "maximum_padded_query_mass",
                "near_one_hot_fraction",
            )

            for name in required:
                if normalized[name] is None:
                    raise ValueError(
                        f"{name} is required when valid_query_count is "
                        "positive."
                    )

            assert normalized["mean_entropy"] is not None
            if normalized["mean_entropy"] < 0.0:
                raise ValueError(
                    "mean_entropy must be nonnegative."
                )

            assert normalized["mean_normalized_entropy"] is not None
            _require_unit_interval(
                "mean_normalized_entropy",
                normalized["mean_normalized_entropy"],
            )

            assert normalized["mean_max_probability"] is not None
            _require_unit_interval(
                "mean_max_probability",
                normalized["mean_max_probability"],
            )

            assert normalized["near_one_hot_fraction"] is not None
            _require_unit_interval(
                "near_one_hot_fraction",
                normalized["near_one_hot_fraction"],
            )

            for name in (
                "maximum_row_normalization_error",
                "maximum_invalid_key_mass",
                "maximum_padded_query_mass",
                "maximum_future_mass",
            ):
                value = normalized[name]

                if value is not None and value < 0.0:
                    raise ValueError(
                        f"{name} must be nonnegative."
                    )

        object.__setattr__(
            self,
            "near_one_hot_threshold",
            threshold,
        )

        for name, value in normalized.items():
            object.__setattr__(
                self,
                name,
                value,
            )

    @property
    def has_probability_metrics(
        self,
    ) -> bool:
        return self.valid_query_count > 0

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "valid_query_count": self.valid_query_count,
            "mean_entropy": self.mean_entropy,
            "mean_normalized_entropy": self.mean_normalized_entropy,
            "mean_max_probability": self.mean_max_probability,
            "maximum_row_normalization_error": (
                self.maximum_row_normalization_error
            ),
            "maximum_invalid_key_mass": self.maximum_invalid_key_mass,
            "maximum_padded_query_mass": self.maximum_padded_query_mass,
            "maximum_future_mass": self.maximum_future_mass,
            "near_one_hot_fraction": self.near_one_hot_fraction,
            "near_one_hot_threshold": self.near_one_hot_threshold,
            "scientific_interpretation": (
                TRANSFORMER_ATTENTION_SUMMARY_SCIENTIFIC_INTERPRETATION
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
# Per-layer attention trace schemas
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerAttentionTrace:
    """
    Detached attention artifact for one Transformer layer.

    ``SUMMARY`` retains only ``summary``. ``FULL`` additionally retains
    source-aligned ``probabilities [N, heads, T, T]``. ``NONE`` is represented
    by the absence of this object from ``TransformerEncoderRun.layer_traces``.
    """

    trace_policy: (
        TransformerTracePolicy
        | str
    )

    probabilities: torch.Tensor | None
    summary: TransformerAttentionSummary

    probability_semantics: (
        TransformerAttentionProbabilitySemantics
        | str
        | None
    )

    contains_computed_probabilities: bool

    source_aligned: bool = True
    detached: bool = True
    head_averaged: bool = False
    all_zero_placeholder_used: bool = False

    axis_order: str = TRANSFORMER_ATTENTION_TRACE_AXIS_ORDER

    schema_version: str = (
        TRANSFORMER_ATTENTION_TRACE_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        trace_policy = _normalize_trace_policy(
            self.trace_policy
        )

        if trace_policy == TransformerTracePolicy.NONE:
            raise ValueError(
                "trace_policy='none' is represented by no trace object."
            )

        if not isinstance(
            self.summary,
            TransformerAttentionSummary,
        ):
            raise TypeError(
                "summary must be a TransformerAttentionSummary."
            )

        for name, value in (
            (
                "contains_computed_probabilities",
                self.contains_computed_probabilities,
            ),
            (
                "source_aligned",
                self.source_aligned,
            ),
            (
                "detached",
                self.detached,
            ),
            (
                "head_averaged",
                self.head_averaged,
            ),
            (
                "all_zero_placeholder_used",
                self.all_zero_placeholder_used,
            ),
        ):
            _require_boolean(
                name,
                value,
            )

        if not self.source_aligned:
            raise ValueError(
                "Phase 7 public traces must be source-aligned."
            )

        if not self.detached:
            raise ValueError(
                "Phase 7 public traces must be detached."
            )

        if self.head_averaged:
            raise ValueError(
                "Phase 7 retains per-head traces, not head-averaged copies."
            )

        _require_nonempty_string(
            "axis_order",
            self.axis_order,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        if self.axis_order != TRANSFORMER_ATTENTION_TRACE_AXIS_ORDER:
            raise ValueError(
                "Unexpected Transformer attention trace axis order."
            )

        probabilities: torch.Tensor | None = None

        if trace_policy == TransformerTracePolicy.SUMMARY:
            if self.probabilities is not None:
                raise ValueError(
                    "summary tracing must not retain a probability tensor."
                )

            if self.all_zero_placeholder_used:
                raise ValueError(
                    "Summary tracing has no full-tensor placeholder."
                )

        else:
            if self.probabilities is None:
                raise ValueError(
                    "full tracing requires probabilities."
                )

            probabilities = _clone_probability_tensor(
                "probabilities",
                self.probabilities,
            )

        semantics: (
            TransformerAttentionProbabilitySemantics
            | None
        )

        if self.contains_computed_probabilities:
            if self.probability_semantics is None:
                raise ValueError(
                    "Computed probabilities require probability_semantics."
                )

            semantics = _normalize_probability_semantics(
                self.probability_semantics
            )

            if (
                semantics
                != TransformerAttentionProbabilitySemantics
                .PRE_DROPOUT_NORMALIZED
            ):
                raise ValueError(
                    "Phase 7 traces retain only pre-dropout normalized "
                    "probabilities."
                )

            if self.summary.valid_query_count <= 0:
                raise ValueError(
                    "Computed probabilities require positive valid_query_count."
                )

            if self.all_zero_placeholder_used:
                raise ValueError(
                    "Computed probabilities cannot be marked as placeholders."
                )

        else:
            if self.probability_semantics is not None:
                raise ValueError(
                    "Noncomputed traces require probability_semantics=None."
                )

            semantics = None

            if self.summary.valid_query_count != 0:
                raise ValueError(
                    "Noncomputed traces require valid_query_count=0."
                )

            if trace_policy == TransformerTracePolicy.FULL:
                if not self.all_zero_placeholder_used:
                    raise ValueError(
                        "A noncomputed full trace must be marked as an "
                        "all-zero placeholder."
                    )

                assert probabilities is not None
                _require_exact_zero(
                    "full trace placeholder",
                    probabilities,
                )

        object.__setattr__(
            self,
            "trace_policy",
            trace_policy,
        )
        object.__setattr__(
            self,
            "probabilities",
            probabilities,
        )
        object.__setattr__(
            self,
            "probability_semantics",
            semantics,
        )

    @property
    def node_count(
        self,
    ) -> int | None:
        if self.probabilities is None:
            return None

        return int(
            self.probabilities.shape[0]
        )

    @property
    def num_heads(
        self,
    ) -> int | None:
        if self.probabilities is None:
            return None

        return int(
            self.probabilities.shape[1]
        )

    @property
    def sequence_length(
        self,
    ) -> int | None:
        if self.probabilities is None:
            return None

        return int(
            self.probabilities.shape[2]
        )

    @property
    def device(
        self,
    ) -> torch.device | None:
        if self.probabilities is None:
            return None

        return self.probabilities.device

    @property
    def dtype(
        self,
    ) -> torch.dtype | None:
        if self.probabilities is None:
            return None

        return self.probabilities.dtype

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trace_policy": self.trace_policy.value,
            "probability_semantics": (
                None
                if self.probability_semantics is None
                else self.probability_semantics.value
            ),
            "contains_computed_probabilities": (
                self.contains_computed_probabilities
            ),
            "source_aligned": self.source_aligned,
            "detached": self.detached,
            "head_averaged": self.head_averaged,
            "all_zero_placeholder_used": self.all_zero_placeholder_used,
            "axis_order": self.axis_order,
            "node_count": self.node_count,
            "num_heads": self.num_heads,
            "sequence_length": self.sequence_length,
            "summary_fingerprint": self.summary.fingerprint(),
            "scientific_interpretation": (
                TRANSFORMER_ATTENTION_TRACE_SCIENTIFIC_INTERPRETATION
            ),
        }

    def value_fingerprint(
        self,
    ) -> str | None:
        if self.probabilities is None:
            return None

        return _tensor_fingerprint(
            {
                "probabilities": self.probabilities,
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

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> Self:
        probabilities = (
            None
            if self.probabilities is None
            else self.probabilities.to(
                device=device,
                non_blocking=non_blocking,
            )
        )

        return type(self)(
            trace_policy=self.trace_policy,
            probabilities=probabilities,
            summary=self.summary,
            probability_semantics=self.probability_semantics,
            contains_computed_probabilities=(
                self.contains_computed_probabilities
            ),
            source_aligned=self.source_aligned,
            detached=self.detached,
            head_averaged=self.head_averaged,
            all_zero_placeholder_used=self.all_zero_placeholder_used,
            axis_order=self.axis_order,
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


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerLayerTrace:
    """Attention trace retained for one zero-based Transformer layer."""

    layer_index: int
    attention: TransformerAttentionTrace

    schema_version: str = (
        TRANSFORMER_LAYER_TRACE_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        _require_nonnegative_int(
            "layer_index",
            self.layer_index,
        )

        if not isinstance(
            self.attention,
            TransformerAttentionTrace,
        ):
            raise TypeError(
                "attention must be a TransformerAttentionTrace."
            )

        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

    @property
    def trace_policy(
        self,
    ) -> TransformerTracePolicy:
        return self.attention.trace_policy

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "layer_index": self.layer_index,
            "attention_fingerprint": self.attention.fingerprint(),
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
# Transformer-specific execution result
# =============================================================================


def _validate_full_trace_against_source(
    probabilities: torch.Tensor,
    *,
    source_history: HistoricalSequenceInputs,
    attention_direction: TransformerAttentionDirection,
    expected_num_heads: int,
) -> None:
    expected_shape = (
        source_history.node_count,
        expected_num_heads,
        source_history.sequence_length,
        source_history.sequence_length,
    )

    if tuple(
        probabilities.shape
    ) != expected_shape:
        raise ValueError(
            "Full attention probabilities must have source-aligned shape "
            f"{expected_shape}; observed {tuple(probabilities.shape)}."
        )

    if probabilities.device != source_history.device:
        raise ValueError(
            "Full attention probabilities must share the source device."
        )

    if probabilities.dtype != source_history.dtype:
        raise ValueError(
            "Full attention probabilities must share the source dtype."
        )

    query_valid = (
        source_history
        .timestep_mask
        .unsqueeze(1)
        .unsqueeze(-1)
    )
    key_valid = (
        source_history
        .timestep_mask
        .unsqueeze(1)
        .unsqueeze(2)
    )

    invalid_query_values = probabilities.masked_select(
        (~query_valid).expand_as(
            probabilities
        )
    )
    _require_exact_zero(
        "padded query trace rows",
        invalid_query_values,
    )

    invalid_key_values = probabilities.masked_select(
        (~key_valid).expand_as(
            probabilities
        )
    )
    _require_exact_zero(
        "padded key trace columns",
        invalid_key_values,
    )

    if attention_direction == TransformerAttentionDirection.CAUSAL:
        sequence_length = source_history.sequence_length
        future = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=source_history.device,
            ),
            diagonal=1,
        )
        future_values = probabilities.masked_select(
            future
            .unsqueeze(0)
            .unsqueeze(0)
            .expand_as(
                probabilities
            )
        )
        _require_exact_zero(
            "future causal trace entries",
            future_values,
        )

    row_sums = probabilities.sum(
        dim=-1
    )
    valid_rows = (
        source_history
        .timestep_mask
        .unsqueeze(1)
        .expand(
            -1,
            expected_num_heads,
            -1,
        )
    )

    if bool(
        valid_rows.any().item()
    ):
        valid_sums = row_sums.masked_select(
            valid_rows
        )
        ones = torch.ones_like(
            valid_sums
        )

        if not torch.allclose(
            valid_sums,
            ones,
            rtol=0.0,
            atol=TRANSFORMER_ATTENTION_VALIDATION_ATOL,
        ):
            raise ValueError(
                "Every computed valid attention row must sum to one."
            )

    invalid_sums = row_sums.masked_select(
        ~valid_rows
    )
    _require_exact_zero(
        "invalid attention row sums",
        invalid_sums,
    )


@dataclass(
    slots=True,
    frozen=True,
)
class TransformerEncoderRun:
    """
    Transformer-specific result preserving the shared public sequence output.

    No pooled state or recurrent-style terminal state is introduced. Generic
    downstream components continue to consume ``public_output`` directly.
    """

    public_output: TemporalSequenceEncoding
    execution_metadata: TransformerExecutionMetadata
    layer_traces: tuple[TransformerLayerTrace, ...]

    run_name: str = "transformer_sequence_encoder_run"

    schema_version: str = (
        TRANSFORMER_SEQUENCE_ENCODER_RUN_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.public_output,
            TemporalSequenceEncoding,
        ):
            raise TypeError(
                "public_output must be a TemporalSequenceEncoding."
            )

        if (
            self.public_output.encoder_kind
            != TemporalSequenceEncoderKind.TRANSFORMER
        ):
            raise ValueError(
                "TransformerEncoderRun requires encoder_kind='transformer'."
            )

        if not isinstance(
            self.execution_metadata,
            TransformerExecutionMetadata,
        ):
            raise TypeError(
                "execution_metadata must be TransformerExecutionMetadata."
            )

        if not isinstance(
            self.layer_traces,
            tuple,
        ):
            raise TypeError(
                "layer_traces must be a tuple."
            )

        for trace in self.layer_traces:
            if not isinstance(
                trace,
                TransformerLayerTrace,
            ):
                raise TypeError(
                    "Every layer trace must be a TransformerLayerTrace."
                )

        _require_nonempty_string(
            "run_name",
            self.run_name,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        source_history = self.public_output.source_history
        metadata = self.execution_metadata

        if metadata.source_node_count != self.public_output.node_count:
            raise ValueError(
                "Execution metadata node count must match public output."
            )

        if metadata.device != self.public_output.device:
            raise ValueError(
                "Execution metadata device must match public output."
            )

        if metadata.storage_sequence_length != self.public_output.sequence_length:
            raise ValueError(
                "Execution metadata storage sequence length must match the "
                "public output."
            )

        if not torch.equal(
            metadata.history_lengths,
            source_history.valid_lengths,
        ):
            raise ValueError(
                "Execution metadata history_lengths must exactly equal the "
                "source history valid lengths."
            )

        if (
            metadata.original_padding_direction
            != source_history.padding_direction
        ):
            raise ValueError(
                "Execution metadata original padding direction must match "
                "the source history."
            )

        trace_policy = metadata.trace_policy

        if trace_policy == TransformerTracePolicy.NONE:
            if self.layer_traces:
                raise ValueError(
                    "trace_policy='none' requires an empty layer_traces tuple."
                )
        else:
            if len(
                self.layer_traces
            ) != metadata.num_layers:
                raise ValueError(
                    "Summary/full tracing requires exactly one trace per "
                    "Transformer layer."
                )

            expected_indices = tuple(
                range(
                    metadata.num_layers
                )
            )
            observed_indices = tuple(
                trace.layer_index
                for trace in self.layer_traces
            )

            if observed_indices != expected_indices:
                raise ValueError(
                    "Layer trace indices must be unique, ordered, and equal "
                    "0..num_layers-1."
                )

            for layer_trace in self.layer_traces:
                attention = layer_trace.attention

                if attention.trace_policy != trace_policy:
                    raise ValueError(
                        "Every layer trace must match the run trace policy."
                    )

                if (
                    attention.contains_computed_probabilities
                    != metadata.trace_contains_computed_probabilities
                ):
                    raise ValueError(
                        "Layer trace probability status must match execution "
                        "metadata."
                    )

                if (
                    attention.summary.valid_query_count
                    != metadata.expected_attention_row_count
                ):
                    raise ValueError(
                        "Layer summary valid_query_count must match source "
                        "valid timesteps times num_heads."
                    )

                if metadata.trace_contains_computed_probabilities:
                    if (
                        metadata.attention_direction
                        == TransformerAttentionDirection.CAUSAL
                        and attention.summary.maximum_future_mass is None
                    ):
                        raise ValueError(
                            "Computed causal summaries require "
                            "maximum_future_mass."
                        )

                    if (
                        metadata.attention_direction
                        == TransformerAttentionDirection.BIDIRECTIONAL
                        and attention.summary.maximum_future_mass is not None
                    ):
                        raise ValueError(
                            "Bidirectional summaries must use "
                            "maximum_future_mass=None."
                        )

                if trace_policy == TransformerTracePolicy.FULL:
                    assert attention.probabilities is not None

                    if attention.device != self.public_output.device:
                        raise ValueError(
                            "Full traces must share the public-output device."
                        )

                    if attention.dtype != self.public_output.dtype:
                        raise ValueError(
                            "Full traces must share the public-output dtype."
                        )

                    if metadata.trace_contains_computed_probabilities:
                        _validate_full_trace_against_source(
                            attention.probabilities,
                            source_history=source_history,
                            attention_direction=metadata.attention_direction,
                            expected_num_heads=metadata.num_heads,
                        )
                    else:
                        expected_shape = (
                            self.public_output.node_count,
                            metadata.num_heads,
                            self.public_output.sequence_length,
                            self.public_output.sequence_length,
                        )

                        if tuple(
                            attention.probabilities.shape
                        ) != expected_shape:
                            raise ValueError(
                                "Full all-zero placeholders must use the "
                                "source-aligned trace shape."
                            )

                        _require_exact_zero(
                            "all-zero full attention placeholder",
                            attention.probabilities,
                        )

    @property
    def source_history(
        self,
    ) -> HistoricalSequenceInputs:
        return self.public_output.source_history

    @property
    def encoder_kind(
        self,
    ) -> TemporalSequenceEncoderKind:
        return self.public_output.encoder_kind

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
    def hidden_dim(
        self,
    ) -> int:
        return self.public_output.hidden_dim

    @property
    def output_dim(
        self,
    ) -> int:
        return self.public_output.hidden_dim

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
    def trace_policy(
        self,
    ) -> TransformerTracePolicy:
        return self.execution_metadata.trace_policy

    @property
    def has_attention_traces(
        self,
    ) -> bool:
        return bool(
            self.layer_traces
        )

    @property
    def architecture_fingerprint(
        self,
    ) -> str:
        return self.public_output.architecture_fingerprint

    @property
    def computation_lineage_fingerprint(
        self,
    ) -> str:
        return self.public_output.computation_lineage_fingerprint

    def semantic_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "encoder_kind": self.encoder_kind.value,
            "node_count": self.node_count,
            "sequence_length": self.sequence_length,
            "hidden_dim": self.hidden_dim,
            "trace_policy": self.trace_policy.value,
            "execution_metadata_fingerprint": (
                self.execution_metadata.fingerprint()
            ),
            "layer_trace_fingerprints": [
                trace.fingerprint()
                for trace in self.layer_traces
            ],
            "public_output_lineage_fingerprint": (
                self.public_output.lineage_fingerprint()
            ),
            "scientific_interpretation": (
                TRANSFORMER_SEQUENCE_ENCODER_RUN_SCIENTIFIC_INTERPRETATION
            ),
        }

    def lineage_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "semantic": self.semantic_dict(),
            "architecture_fingerprint": self.architecture_fingerprint,
            "computation_lineage_fingerprint": (
                self.computation_lineage_fingerprint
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

    def replace(
        self,
        **changes: Any,
    ) -> Self:
        return dataclass_replace(
            self,
            **changes,
        )


# =============================================================================
# Package-private canonical Transformer batch
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class _CanonicalTransformerBatch:
    """
    Package-private right-padded batch containing only nonempty source nodes.

    ``values`` may hold raw model-facing features, input-adapted features, or
    position-enriched features. It preserves autograd and is therefore not
    cloned. Integer layout metadata is detached and cloned.
    """

    values: torch.Tensor
    timestep_mask: torch.Tensor
    lengths: torch.Tensor
    nonempty_node_indices: torch.Tensor
    canonical_to_source_positions: torch.Tensor

    source_node_count: int

    original_padding_direction: (
        TemporalPaddingDirection
        | str
    )

    value_stage: str = "canonical_raw_history"

    schema_version: str = (
        TRANSFORMER_CANONICAL_BATCH_SCHEMA_VERSION
    )

    def __post_init__(
        self,
    ) -> None:
        if not isinstance(
            self.values,
            torch.Tensor,
        ):
            raise TypeError(
                "values must be a tensor."
            )

        if self.values.ndim != 3:
            raise ValueError(
                "values must have shape [M, T, F]."
            )

        if not self.values.dtype.is_floating_point:
            raise ValueError(
                "values must use a floating-point dtype."
            )

        if self.values.is_meta:
            raise ValueError(
                "values cannot reside on the meta device."
            )

        if self.values.layout != torch.strided:
            raise ValueError(
                "values must use strided tensor layout."
            )

        if not bool(
            torch.isfinite(
                self.values
            ).all().item()
        ):
            raise ValueError(
                "values must contain only finite values."
            )

        nonempty_count = int(
            self.values.shape[0]
        )
        sequence_length = int(
            self.values.shape[1]
        )
        feature_dim = int(
            self.values.shape[2]
        )

        if sequence_length <= 0 or feature_dim <= 0:
            raise ValueError(
                "Canonical sequence length and feature width must be "
                "strictly positive."
            )

        if not isinstance(
            self.timestep_mask,
            torch.Tensor,
        ):
            raise TypeError(
                "timestep_mask must be a tensor."
            )

        if self.timestep_mask.dtype != torch.bool:
            raise ValueError(
                "timestep_mask must use torch.bool."
            )

        if tuple(
            self.timestep_mask.shape
        ) != (
            nonempty_count,
            sequence_length,
        ):
            raise ValueError(
                "timestep_mask must have shape [M, T]."
            )

        if self.timestep_mask.device != self.values.device:
            raise ValueError(
                "values and timestep_mask must share one device."
            )

        lengths = _clone_index_tensor(
            "lengths",
            self.lengths,
        )
        nonempty_node_indices = _clone_index_tensor(
            "nonempty_node_indices",
            self.nonempty_node_indices,
        )
        canonical_to_source_positions = _clone_index_matrix(
            "canonical_to_source_positions",
            self.canonical_to_source_positions,
        )

        _require_shared_device(
            {
                "values": self.values,
                "timestep_mask": self.timestep_mask,
                "lengths": lengths,
                "nonempty_node_indices": nonempty_node_indices,
                "canonical_to_source_positions": (
                    canonical_to_source_positions
                ),
            }
        )

        if lengths.numel() != nonempty_count:
            raise ValueError(
                "lengths must contain one entry per canonical row."
            )

        if nonempty_node_indices.numel() != nonempty_count:
            raise ValueError(
                "nonempty_node_indices must contain one entry per canonical "
                "row."
            )

        if tuple(
            canonical_to_source_positions.shape
        ) != (
            nonempty_count,
            sequence_length,
        ):
            raise ValueError(
                "canonical_to_source_positions must have shape [M, T]."
            )

        _require_positive_int(
            "source_node_count",
            self.source_node_count,
        )

        if nonempty_count > self.source_node_count:
            raise ValueError(
                "Canonical nonempty-node count cannot exceed source count."
            )

        _validate_strictly_increasing(
            "nonempty_node_indices",
            nonempty_node_indices,
        )

        if nonempty_node_indices.numel() > 0:
            if int(
                nonempty_node_indices.min().item()
            ) < 0:
                raise ValueError(
                    "nonempty_node_indices must be nonnegative."
                )

            if int(
                nonempty_node_indices.max().item()
            ) >= self.source_node_count:
                raise ValueError(
                    "nonempty_node_indices must lie within the source node "
                    "axis."
                )

        if nonempty_count > 0:
            if bool(
                torch.any(
                    lengths <= 0
                ).item()
            ):
                raise ValueError(
                    "Every represented canonical row must be nonempty."
                )

        if bool(
            torch.any(
                lengths > sequence_length
            ).item()
        ):
            raise ValueError(
                "Canonical lengths cannot exceed sequence_length."
            )

        expected_mask = (
            torch.arange(
                sequence_length,
                dtype=torch.long,
                device=self.values.device,
            ).unsqueeze(0)
            < lengths.unsqueeze(1)
        )

        if not torch.equal(
            self.timestep_mask,
            expected_mask,
        ):
            raise ValueError(
                "Canonical timestep_mask must be a right-padded valid-prefix "
                "mask derived from lengths."
            )

        padded_values = self.values.masked_select(
            (~self.timestep_mask)
            .unsqueeze(-1)
            .expand_as(
                self.values
            )
        )
        _require_exact_zero(
            "canonical padded values",
            padded_values,
        )

        padded_positions = canonical_to_source_positions.masked_select(
            ~self.timestep_mask
        )
        _require_exact_zero(
            "canonical padded source-position mappings",
            padded_positions,
        )

        if nonempty_count > 0:
            valid_positions = canonical_to_source_positions.masked_select(
                self.timestep_mask
            )

            if bool(
                torch.any(
                    valid_positions < 0
                ).item()
            ):
                raise ValueError(
                    "Valid source-position mappings must be nonnegative."
                )

            if bool(
                torch.any(
                    valid_positions >= sequence_length
                ).item()
            ):
                raise ValueError(
                    "Valid source-position mappings must be within [0, T)."
                )

            for row_index in range(
                nonempty_count
            ):
                length = int(
                    lengths[
                        row_index
                    ].item()
                )
                row_positions = canonical_to_source_positions[
                    row_index,
                    :length,
                ]

                if row_positions.numel() > 1:
                    if not bool(
                        torch.all(
                            row_positions[1:]
                            > row_positions[:-1]
                        ).item()
                    ):
                        raise ValueError(
                            "Valid source-position mappings must be strictly "
                            "increasing in chronological order."
                        )

        padding_direction = _normalize_padding_direction(
            self.original_padding_direction
        )
        _require_nonempty_string(
            "value_stage",
            self.value_stage,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        object.__setattr__(
            self,
            "lengths",
            lengths,
        )
        object.__setattr__(
            self,
            "nonempty_node_indices",
            nonempty_node_indices,
        )
        object.__setattr__(
            self,
            "canonical_to_source_positions",
            canonical_to_source_positions,
        )
        object.__setattr__(
            self,
            "original_padding_direction",
            padding_direction,
        )

    @property
    def nonempty_node_count(
        self,
    ) -> int:
        return int(
            self.values.shape[0]
        )

    @property
    def sequence_length(
        self,
    ) -> int:
        return int(
            self.values.shape[1]
        )

    @property
    def feature_dim(
        self,
    ) -> int:
        return int(
            self.values.shape[2]
        )

    @property
    def device(
        self,
    ) -> torch.device:
        return self.values.device

    @property
    def dtype(
        self,
    ) -> torch.dtype:
        return self.values.dtype

    @property
    def canonical_padding_direction(
        self,
    ) -> TemporalPaddingDirection:
        return TRANSFORMER_CANONICAL_PADDING_DIRECTION

    @property
    def canonical_padding_policy(
        self,
    ) -> TransformerCanonicalPaddingPolicy:
        return (
            TransformerCanonicalPaddingPolicy
            .RIGHT_PADDED_VALID_PREFIX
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


TransformerSequenceEncoderRun = TransformerEncoderRun
TransformerRun = TransformerEncoderRun
TransformerTrace = TransformerAttentionTrace
TransformerLayerAttentionTrace = TransformerLayerTrace


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Schema identity and fixed interpretation.
    "TRANSFORMER_SCHEMAS_VERSION",
    "TRANSFORMER_EXECUTION_METADATA_SCHEMA_VERSION",
    "TRANSFORMER_ATTENTION_SUMMARY_SCHEMA_VERSION",
    "TRANSFORMER_ATTENTION_TRACE_SCHEMA_VERSION",
    "TRANSFORMER_LAYER_TRACE_SCHEMA_VERSION",
    "TRANSFORMER_SEQUENCE_ENCODER_RUN_SCHEMA_VERSION",
    "TRANSFORMER_CANONICAL_PADDING_DIRECTION",
    "TRANSFORMER_ATTENTION_TRACE_AXIS_ORDER",
    "TRANSFORMER_ATTENTION_MASK_POLARITY",
    "TRANSFORMER_ATTENTION_PROBABILITY_ROW_POLICY",
    "TRANSFORMER_ZERO_HISTORY_TRACE_POLICY",
    "TRANSFORMER_EXECUTION_METADATA_SCIENTIFIC_INTERPRETATION",
    "TRANSFORMER_ATTENTION_SUMMARY_SCIENTIFIC_INTERPRETATION",
    "TRANSFORMER_ATTENTION_TRACE_SCIENTIFIC_INTERPRETATION",
    "TRANSFORMER_SEQUENCE_ENCODER_RUN_SCIENTIFIC_INTERPRETATION",
    "TRANSFORMER_ATTENTION_VALIDATION_ATOL",
    "TRANSFORMER_NEAR_ONE_HOT_THRESHOLD",

    # Runtime vocabularies.
    "TransformerTracePolicy",
    "TransformerAttentionExecutionPath",
    "TransformerAttentionProbabilitySemantics",
    "TransformerCanonicalPaddingPolicy",
    "TransformerAttentionDirection",
    "CANONICAL_TRANSFORMER_TRACE_POLICIES",
    "CANONICAL_TRANSFORMER_ATTENTION_EXECUTION_PATHS",
    "CANONICAL_TRANSFORMER_ATTENTION_PROBABILITY_SEMANTICS",
    "CANONICAL_TRANSFORMER_PADDING_POLICIES",
    "CANONICAL_TRANSFORMER_ATTENTION_DIRECTIONS",

    # Public Transformer schemas.
    "TransformerExecutionMetadata",
    "TransformerAttentionSummary",
    "TransformerAttentionTrace",
    "TransformerLayerTrace",
    "TransformerEncoderRun",

    # Compact aliases.
    "TransformerSequenceEncoderRun",
    "TransformerRun",
    "TransformerTrace",
    "TransformerLayerAttentionTrace",
)
