"""
Temporal score functions for Phase 8 generic temporal attention pooling.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                temporal_attention/
                    score_functions.py

This module computes unnormalized temporal scores with shape:

    [N, A, T]

where:

- ``N`` is the preserved node axis;
- ``A`` is the number of temporal-attention heads;
- ``T`` is the preserved temporal axis.

The module does not normalize scores, pool values, reduce heads, construct
``TemporalPoolingOutput``, or interpret temporal weights causally.

Implemented score modes
-----------------------

``uniform``
    Parameter-free zero logits with shape ``[N, 1, T]``. Masked softmax over
    these logits later produces uniform mass over valid timesteps.

``learned_global_query``
    One learned query ``[A, H]`` per head, shared across nodes. Scores are
    scaled dot products against encoded timesteps.

``masked_mean_conditioned_query``
    A deterministic masked mean ``[N, H]`` is computed from each node's own
    encoded history. A learned ``Linear(H, A * H, bias=True)`` projection
    produces node-specific queries ``[N, A, H]``. Scores are scaled dot
    products against that same node's encoded timesteps.

Frozen boundary
---------------------------

- encoded timesteps are used directly as keys;
- there is no key projection;
- there is no value projection;
- there is no dropout;
- there is no hazard input;
- there is no external node-context input;
- temporal coordinates are not consumed;
- feature-observation masks are not consumed;
- no cross-node mixing occurs;
- no additional temporal interactions are encoded.

Padding and zero-history behavior
---------------------------------

The source ``TemporalSequenceEncoding`` already requires exact-zero padded
timesteps. Consequently, learned score functions produce finite zero logits at
padded key positions.

Zero-history rows are accepted by isolated score functions and produce finite
zero logits. The top-level ``TemporalAttentionPooler`` later owns the
all-zero-batch short circuit and masked normalization owns exact-zero
all-masked weights.
"""

from __future__ import annotations

import math
from typing import Final, TypeAlias

import torch
from torch import nn

from ..config import (
    TemporalAttentionConfig,
    TemporalAttentionScoreMode,
)
from ..schemas.sequence_encoding import (
    TemporalSequenceEncoding,
)


# =============================================================================
# Module identity and frozen score semantics
# =============================================================================


TEMPORAL_SCORE_FUNCTIONS_IMPLEMENTATION_VERSION: Final[str] = "0.1"

TEMPORAL_SCORE_FUNCTIONS_OUTPUT_AXIS_ORDER: Final[str] = "node_head_time"

TEMPORAL_SCORE_FUNCTIONS_SCORE_FAMILY: Final[str] = "scaled_dot_product"

TEMPORAL_SCORE_FUNCTIONS_SCALE_POLICY: Final[str] = (
    "inverse_square_root_sequence_dimension"
)

TEMPORAL_SCORE_FUNCTIONS_KEY_POLICY: Final[str] = (
    "encoded_sequence_without_projection"
)

TEMPORAL_SCORE_FUNCTIONS_UNIFORM_POLICY: Final[str] = (
    "single_head_parameter_free_zero_logits"
)

TEMPORAL_SCORE_FUNCTIONS_GLOBAL_QUERY_POLICY: Final[str] = (
    "one_learned_query_per_head_shared_across_nodes"
)

TEMPORAL_SCORE_FUNCTIONS_CONDITIONED_QUERY_POLICY: Final[str] = (
    "linear_projection_of_deterministic_masked_mean_same_node_history"
)

TEMPORAL_SCORE_FUNCTIONS_ZERO_HISTORY_POLICY: Final[str] = (
    "finite_zero_logits_without_fallback_state"
)

TEMPORAL_SCORE_FUNCTIONS_PADDING_POLICY: Final[str] = (
    "finite_zero_logits_at_exact_zero_padded_keys"
)

TEMPORAL_SCORE_FUNCTIONS_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "hazard_independent_temporal_compatibility_scores_not_causal_importance"
)

TEMPORAL_SCORE_FUNCTIONS_SUPPORTED_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.float32,
    torch.float64,
)


# =============================================================================
# Shared validation
# =============================================================================


def _validate_source_encoding(
    source_encoding: TemporalSequenceEncoding,
    *,
    expected_sequence_dim: int,
) -> None:
    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )

    if (
        isinstance(
            expected_sequence_dim,
            bool,
        )
        or not isinstance(
            expected_sequence_dim,
            int,
        )
    ):
        raise TypeError(
            "expected_sequence_dim must be an integer."
        )

    if expected_sequence_dim <= 0:
        raise ValueError(
            "expected_sequence_dim must be strictly positive."
        )

    if source_encoding.hidden_dim != expected_sequence_dim:
        raise ValueError(
            "source encoding hidden dimension does not match the temporal "
            f"score function; expected {expected_sequence_dim}, observed "
            f"{source_encoding.hidden_dim}."
        )

    if source_encoding.dtype not in TEMPORAL_SCORE_FUNCTIONS_SUPPORTED_DTYPES:
        raise ValueError(
            "Temporal score functions support only torch.float32 and "
            f"torch.float64; observed {source_encoding.dtype}."
        )

    encoded_sequence = source_encoding.encoded_sequence
    timestep_mask = source_encoding.timestep_mask

    if encoded_sequence.ndim != 3:
        raise ValueError(
            "source encoded sequence must have shape [N, T, H]."
        )

    if timestep_mask.ndim != 2:
        raise ValueError(
            "source timestep mask must have shape [N, T]."
        )

    if timestep_mask.dtype != torch.bool:
        raise ValueError(
            "source timestep mask must use torch.bool."
        )

    if tuple(
        encoded_sequence.shape[
            :2
        ]
    ) != tuple(
        timestep_mask.shape
    ):
        raise ValueError(
            "source encoded sequence and timestep mask must align on N and T."
        )

    if encoded_sequence.device != timestep_mask.device:
        raise ValueError(
            "source encoded sequence and timestep mask must share one device."
        )

    if not bool(
        torch.isfinite(
            encoded_sequence
        ).all().item()
    ):
        raise ValueError(
            "source encoded sequence must contain only finite values."
        )

    padded_values = encoded_sequence[
        ~timestep_mask
    ]

    if padded_values.numel() > 0 and not torch.equal(
        padded_values,
        torch.zeros_like(
            padded_values
        ),
    ):
        raise ValueError(
            "source encoded sequence must be exactly zero at padded "
            "timesteps."
        )


def _validate_scores(
    scores: torch.Tensor,
    *,
    source_encoding: TemporalSequenceEncoding,
    expected_num_heads: int,
) -> None:
    if not isinstance(
        scores,
        torch.Tensor,
    ):
        raise TypeError(
            "temporal score function output must be a tensor."
        )

    if scores.ndim != 3:
        raise RuntimeError(
            "temporal scores must have shape [N, A, T]; observed "
            f"{tuple(scores.shape)}."
        )

    expected_shape = (
        source_encoding.node_count,
        expected_num_heads,
        source_encoding.sequence_length,
    )

    if tuple(
        scores.shape
    ) != expected_shape:
        raise RuntimeError(
            "temporal score shape does not match the configured source "
            f"contract; expected {expected_shape}, observed "
            f"{tuple(scores.shape)}."
        )

    if scores.device != source_encoding.device:
        raise RuntimeError(
            "temporal scores and source encoding must share one device."
        )

    if scores.dtype != source_encoding.dtype:
        raise RuntimeError(
            "temporal scores and source encoding must use one dtype."
        )

    if not bool(
        torch.isfinite(
            scores
        ).all().item()
    ):
        raise RuntimeError(
            "temporal scores must contain only finite values."
        )

    padded_score_mask = (
        ~source_encoding
        .timestep_mask
        .unsqueeze(
            1
        )
        .expand_as(
            scores
        )
    )
    padded_scores = scores[
        padded_score_mask
    ]

    if padded_scores.numel() > 0 and not torch.equal(
        padded_scores,
        torch.zeros_like(
            padded_scores
        ),
    ):
        raise RuntimeError(
            "temporal scores at padded timesteps must be exactly zero."
        )


def _validate_config(
    config: TemporalAttentionConfig,
) -> None:
    if not isinstance(
        config,
        TemporalAttentionConfig,
    ):
        raise TypeError(
            "config must be a TemporalAttentionConfig."
        )


# =============================================================================
# Deterministic masked-mean query context
# =============================================================================


def masked_mean_temporal_context(
    source_encoding: TemporalSequenceEncoding,
) -> torch.Tensor:
    """
    Return a deterministic source-aligned masked mean ``[N, H]``.

    Zero-history rows are exact zero. The function has no parameters and does
    not mix nodes.
    """

    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )

    _validate_source_encoding(
        source_encoding,
        expected_sequence_dim=source_encoding.hidden_dim,
    )

    sequence = source_encoding.encoded_sequence
    mask = source_encoding.timestep_mask

    lengths = (
        mask
        .sum(
            dim=-1
        )
        .clamp_min(
            1
        )
        .to(
            dtype=sequence.dtype
        )
        .unsqueeze(
            -1
        )
    )

    masked_sequence = sequence * mask.unsqueeze(
        -1
    ).to(
        dtype=sequence.dtype
    )

    context = masked_sequence.sum(
        dim=1
    ) / lengths

    zero_history = ~mask.any(
        dim=-1
    )

    if bool(
        zero_history.any().item()
    ):
        context = context.masked_fill(
            zero_history.unsqueeze(
                -1
            ),
            0.0,
        )

    if not bool(
        torch.isfinite(
            context
        ).all().item()
    ):
        raise RuntimeError(
            "masked mean temporal context must contain only finite values."
        )

    return context


# =============================================================================
# Uniform score function
# =============================================================================


class UniformTemporalScorer(
    nn.Module
):
    """
    Parameter-free single-head zero-logit scorer.

    Masked normalization later transforms the zero logits into uniform mass
    over valid timesteps.
    """

    def __init__(
        self,
        config: TemporalAttentionConfig,
    ) -> None:
        super().__init__()

        _validate_config(
            config
        )

        if config.score_mode != TemporalAttentionScoreMode.UNIFORM:
            raise ValueError(
                "UniformTemporalScorer requires score_mode='uniform'."
            )

        if config.num_heads != 1:
            raise ValueError(
                "UniformTemporalScorer requires exactly one head."
            )

        self.config = config
        self.sequence_dim = config.sequence_dim
        self.num_heads = 1
        self.score_scale = 1.0

    def forward(
        self,
        source_encoding: TemporalSequenceEncoding,
    ) -> torch.Tensor:
        _validate_source_encoding(
            source_encoding,
            expected_sequence_dim=self.sequence_dim,
        )

        scores = torch.zeros(
            (
                source_encoding.node_count,
                1,
                source_encoding.sequence_length,
            ),
            dtype=source_encoding.dtype,
            device=source_encoding.device,
        )

        _validate_scores(
            scores,
            source_encoding=source_encoding,
            expected_num_heads=self.num_heads,
        )

        return scores

    def extra_repr(
        self,
    ) -> str:
        return (
            f"sequence_dim={self.sequence_dim}, "
            "num_heads=1, parameter_free=True"
        )


# =============================================================================
# Learned global-query score function
# =============================================================================


class LearnedGlobalQueryTemporalScorer(
    nn.Module
):
    """
    One learned query per head, shared across every source node.

    Scores:

        scores[n, a, t]
            = <global_query[a], encoded_sequence[n, t]>
              / sqrt(sequence_dim)
    """

    def __init__(
        self,
        config: TemporalAttentionConfig,
    ) -> None:
        super().__init__()

        _validate_config(
            config
        )

        if (
            config.score_mode
            != TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
        ):
            raise ValueError(
                "LearnedGlobalQueryTemporalScorer requires "
                "score_mode='learned_global_query'."
            )

        self.config = config
        self.sequence_dim = config.sequence_dim
        self.num_heads = config.num_heads
        self.score_scale = 1.0 / math.sqrt(
            float(
                self.sequence_dim
            )
        )

        self.global_queries = nn.Parameter(
            torch.empty(
                self.num_heads,
                self.sequence_dim,
            )
        )
        self.reset_parameters()

    def reset_parameters(
        self,
    ) -> None:
        nn.init.xavier_uniform_(
            self.global_queries
        )

    def forward(
        self,
        source_encoding: TemporalSequenceEncoding,
    ) -> torch.Tensor:
        _validate_source_encoding(
            source_encoding,
            expected_sequence_dim=self.sequence_dim,
        )

        if self.global_queries.device != source_encoding.device:
            raise ValueError(
                "global queries and source encoding must share one device."
            )

        if self.global_queries.dtype != source_encoding.dtype:
            raise ValueError(
                "global queries and source encoding must use one dtype."
            )

        scores = torch.einsum(
            "ah,nth->nat",
            self.global_queries,
            source_encoding.encoded_sequence,
        )
        scores = scores * self.score_scale
        scores = scores.masked_fill(
            ~source_encoding.timestep_mask.unsqueeze(
                1
            ),
            0.0,
        )

        _validate_scores(
            scores,
            source_encoding=source_encoding,
            expected_num_heads=self.num_heads,
        )

        return scores

    def extra_repr(
        self,
    ) -> str:
        return (
            f"sequence_dim={self.sequence_dim}, "
            f"num_heads={self.num_heads}, "
            f"score_scale={self.score_scale:.8g}"
        )


# =============================================================================
# Masked-mean-conditioned query score function
# =============================================================================


class MaskedMeanConditionedTemporalScorer(
    nn.Module
):
    """
    Node-specific query scorer conditioned on deterministic masked means.

    Query construction:

        context[n]
            = masked_mean(encoded_sequence[n])

        queries[n]
            = Linear(sequence_dim, num_heads * sequence_dim)(context[n])

        queries
            -> reshape [N, A, H]

    Scores:

        scores[n, a, t]
            = <queries[n, a], encoded_sequence[n, t]>
              / sqrt(sequence_dim)
    """

    def __init__(
        self,
        config: TemporalAttentionConfig,
    ) -> None:
        super().__init__()

        _validate_config(
            config
        )

        if (
            config.score_mode
            != TemporalAttentionScoreMode.MASKED_MEAN_CONDITIONED_QUERY
        ):
            raise ValueError(
                "MaskedMeanConditionedTemporalScorer requires "
                "score_mode='masked_mean_conditioned_query'."
            )

        self.config = config
        self.sequence_dim = config.sequence_dim
        self.num_heads = config.num_heads
        self.score_scale = 1.0 / math.sqrt(
            float(
                self.sequence_dim
            )
        )

        self.query_projection = nn.Linear(
            self.sequence_dim,
            self.num_heads
            * self.sequence_dim,
            bias=True,
        )
        self.reset_parameters()

    def reset_parameters(
        self,
    ) -> None:
        nn.init.xavier_uniform_(
            self.query_projection.weight
        )
        nn.init.zeros_(
            self.query_projection.bias
        )

    def build_queries(
        self,
        source_encoding: TemporalSequenceEncoding,
    ) -> torch.Tensor:
        """
        Return source-aligned node-specific queries ``[N, A, H]``.

        Zero-history contexts are exact zero. With the frozen zero bias
        initialization, initial zero-history queries are also zero; after
        training the projection bias may be nonzero, but score logits remain
        zero because every zero-history key is exactly zero.
        """

        _validate_source_encoding(
            source_encoding,
            expected_sequence_dim=self.sequence_dim,
        )

        reference_parameter = self.query_projection.weight

        if reference_parameter.device != source_encoding.device:
            raise ValueError(
                "conditioned query projection and source encoding must "
                "share one device."
            )

        if reference_parameter.dtype != source_encoding.dtype:
            raise ValueError(
                "conditioned query projection and source encoding must "
                "use one dtype."
            )

        context = masked_mean_temporal_context(
            source_encoding
        )
        projected = self.query_projection(
            context
        )

        queries = projected.reshape(
            source_encoding.node_count,
            self.num_heads,
            self.sequence_dim,
        )

        if not bool(
            torch.isfinite(
                queries
            ).all().item()
        ):
            raise RuntimeError(
                "conditioned temporal queries must contain only finite "
                "values."
            )

        return queries

    def forward(
        self,
        source_encoding: TemporalSequenceEncoding,
    ) -> torch.Tensor:
        queries = self.build_queries(
            source_encoding
        )

        scores = torch.einsum(
            "nah,nth->nat",
            queries,
            source_encoding.encoded_sequence,
        )
        scores = scores * self.score_scale
        scores = scores.masked_fill(
            ~source_encoding.timestep_mask.unsqueeze(
                1
            ),
            0.0,
        )

        _validate_scores(
            scores,
            source_encoding=source_encoding,
            expected_num_heads=self.num_heads,
        )

        return scores

    def extra_repr(
        self,
    ) -> str:
        return (
            f"sequence_dim={self.sequence_dim}, "
            f"num_heads={self.num_heads}, "
            "query_projection_bias=True, "
            f"score_scale={self.score_scale:.8g}"
        )


# =============================================================================
# Public module union and predicates
# =============================================================================


TemporalScoreFunctionModule: TypeAlias = (
    UniformTemporalScorer
    | LearnedGlobalQueryTemporalScorer
    | MaskedMeanConditionedTemporalScorer
)

TEMPORAL_SCORE_FUNCTION_TYPES: Final[
    tuple[type[nn.Module], ...]
] = (
    UniformTemporalScorer,
    LearnedGlobalQueryTemporalScorer,
    MaskedMeanConditionedTemporalScorer,
)


def is_temporal_score_function(
    module: object,
) -> bool:
    """Return whether ``module`` is one implemented Phase 8 scorer."""

    return isinstance(
        module,
        TEMPORAL_SCORE_FUNCTION_TYPES,
    )


# =============================================================================
# Builder and thin execution helper
# =============================================================================


def build_temporal_score_function(
    config: TemporalAttentionConfig,
) -> TemporalScoreFunctionModule:
    """Construct the scorer selected by ``config.score_mode``."""

    _validate_config(
        config
    )

    if config.score_mode == TemporalAttentionScoreMode.UNIFORM:
        return UniformTemporalScorer(
            config
        )

    if (
        config.score_mode
        == TemporalAttentionScoreMode.LEARNED_GLOBAL_QUERY
    ):
        return LearnedGlobalQueryTemporalScorer(
            config
        )

    if (
        config.score_mode
        == TemporalAttentionScoreMode.MASKED_MEAN_CONDITIONED_QUERY
    ):
        return MaskedMeanConditionedTemporalScorer(
            config
        )

    raise NotImplementedError(
        "Recognized temporal-attention score mode "
        f"{config.score_mode.value!r} is not implemented."
    )


def score_temporal_sequence(
    scorer: TemporalScoreFunctionModule,
    source_encoding: TemporalSequenceEncoding,
) -> torch.Tensor:
    """
    Execute one supported score function through ``nn.Module.__call__``.

    The helper preserves hooks and standard PyTorch behavior. It does not
    normalize, detach, clone, pool, or reduce heads.
    """

    if not is_temporal_score_function(
        scorer
    ):
        raise TypeError(
            "scorer must be an implemented Phase 8 temporal score function."
        )

    if not isinstance(
        source_encoding,
        TemporalSequenceEncoding,
    ):
        raise TypeError(
            "source_encoding must be a TemporalSequenceEncoding."
        )

    scores = scorer(
        source_encoding
    )

    _validate_scores(
        scores,
        source_encoding=source_encoding,
        expected_num_heads=scorer.num_heads,
    )

    return scores


# =============================================================================
# Compact aliases
# =============================================================================


UniformTemporalScoreFunction = UniformTemporalScorer
GlobalQueryTemporalScorer = LearnedGlobalQueryTemporalScorer
ConditionedTemporalScorer = MaskedMeanConditionedTemporalScorer

build_temporal_scorer = build_temporal_score_function
compute_temporal_scores = score_temporal_sequence


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Identity and frozen semantics.
    "TEMPORAL_SCORE_FUNCTIONS_IMPLEMENTATION_VERSION",
    "TEMPORAL_SCORE_FUNCTIONS_OUTPUT_AXIS_ORDER",
    "TEMPORAL_SCORE_FUNCTIONS_SCORE_FAMILY",
    "TEMPORAL_SCORE_FUNCTIONS_SCALE_POLICY",
    "TEMPORAL_SCORE_FUNCTIONS_KEY_POLICY",
    "TEMPORAL_SCORE_FUNCTIONS_UNIFORM_POLICY",
    "TEMPORAL_SCORE_FUNCTIONS_GLOBAL_QUERY_POLICY",
    "TEMPORAL_SCORE_FUNCTIONS_CONDITIONED_QUERY_POLICY",
    "TEMPORAL_SCORE_FUNCTIONS_ZERO_HISTORY_POLICY",
    "TEMPORAL_SCORE_FUNCTIONS_PADDING_POLICY",
    "TEMPORAL_SCORE_FUNCTIONS_SCIENTIFIC_INTERPRETATION",
    "TEMPORAL_SCORE_FUNCTIONS_SUPPORTED_DTYPES",

    # Deterministic query context.
    "masked_mean_temporal_context",

    # Score-function modules.
    "UniformTemporalScorer",
    "LearnedGlobalQueryTemporalScorer",
    "MaskedMeanConditionedTemporalScorer",
    "TemporalScoreFunctionModule",
    "TEMPORAL_SCORE_FUNCTION_TYPES",
    "is_temporal_score_function",

    # Construction and execution.
    "build_temporal_score_function",
    "score_temporal_sequence",

    # Compact aliases.
    "UniformTemporalScoreFunction",
    "GlobalQueryTemporalScorer",
    "ConditionedTemporalScorer",
    "build_temporal_scorer",
    "compute_temporal_scores",
)
