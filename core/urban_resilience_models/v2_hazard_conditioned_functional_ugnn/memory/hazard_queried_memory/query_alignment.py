"""
Phase 11 hazard-query alignment orchestration.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                hazard_queried_memory/
                    query_alignment.py

Purpose
-------
Phase 10 already owns the authoritative graph-to-node hazard-query alignment:

- graph-scoped queries are explicitly gathered with
  ``UrbanMemory.node_batch_index``;
- node-scoped queries preserve exact tensor identity and require exact graph
  membership equality;
- the shared memory schema owns the authoritative alignment fingerprint.

Phase 11 must not introduce a second broadcast, a second membership rule, or a
second query-alignment fingerprint. This module therefore acts as a thin
orchestration adapter around a *completed* Phase 10 query-fusion run.

The main record, ``HazardQueriedMemoryQueryAlignment``, retains the exact
``HazardMemoryFusionRun`` and verifies that:

1. its Phase 10 retrieval run preserved the exact ``UrbanMemory``;
2. it preserved the exact ``HazardQueryEncoding``;
3. it preserved the exact node-aligned hazard-query tensor;
4. its retrieval output and public Phase 10 memory agree on the authoritative
   alignment fingerprint;
5. its execution metadata reports the same graph/node query scope;
6. any expected source objects supplied by Phase 11 are identical, not merely
   value-equal.

Execution boundary
------------------
This module does not execute:

- hazard embedding lookup;
- hazard-query encoding;
- graph-to-node gathering for a second time;
- cross-attention;
- Phase 10 query fusion;
- Phase 11 memory fusion;
- diagnostics.

The only numerical-looking operation permitted here is validation of the
already completed node-aligned tensor through the Phase 10 alignment authority.

Canonical usage
---------------
After Phase 10 has produced a completed ``HazardMemoryFusionRun``:

    alignment = validate_completed_phase10_query_alignment(
        source_query_fusion_run,
        expected_urban_memory=urban_memory,
        expected_hazard_query=hazard_query,
    )

The returned record preserves exact source identities and can be passed into
the Phase 11 memory-fusion/orchestration boundary.

Interpretation
-------------------------
Successful alignment proves software-level correspondence between query rows,
packed graph membership, and urban-memory nodes. It does not establish causal
hazard relevance, adequate historical evidence, or faithful explanation.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from hashlib import sha256
import json
from typing import Any, Final, Self, TypeAlias

import torch

from ...hazard.cross_attention.masking import (
    hazard_query_node_alignment_fingerprint,
    validate_aligned_node_hazard_query,
)
from ...hazard.cross_attention.schemas import (
    HazardCrossAttentionRun,
    HazardMemoryFusionRun,
)
from ...hazard.hazard_query_encoder import (
    HazardQueryEncoding,
)
from ..schemas.hazard_queried_memory import (
    HazardQueriedMemory as Phase10HazardQueriedMemory,
    HazardQueryAlignmentScope,
)
from ..schemas.urban_memory import (
    UrbanMemory,
)
from .schemas import (
    HazardQueriedMemoryOutput,
    HazardQueriedMemoryRun,
)


# =============================================================================
# Module identity and frozen orchestration semantics
# =============================================================================


HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IMPLEMENTATION_VERSION: Final[str] = (
    "0.1"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCHEMA_VERSION: Final[str] = "0.1"

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_DELEGATION_POLICY: Final[str] = (
    "delegate_validation_and_fingerprint_to_phase10_alignment_authority"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_EXECUTION_POLICY: Final[str] = (
    "validate_completed_phase10_run_without_second_graph_to_node_gather"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SOURCE_POLICY: Final[str] = (
    "retain_exact_completed_phase10_query_fusion_run"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IDENTITY_POLICY: Final[str] = (
    "expected_sources_must_be_identical_not_merely_value_equal"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_FINGERPRINT_POLICY: Final[str] = (
    "reuse_authoritative_shared_hazard_query_alignment_fingerprint"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NODE_POLICY: Final[str] = (
    "node_scope_preserves_exact_query_tensor_and_exact_graph_membership"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_GRAPH_POLICY: Final[str] = (
    "graph_scope_must_already_be_explicitly_index_gathered_by_phase10"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NO_RERUN_POLICY: Final[str] = (
    "no_hazard_encoder_cross_attention_or_fusion_reexecution"
)

HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "software_alignment_not_causal_relevance_or_explanation"
)


# =============================================================================
# Public type aliases
# =============================================================================


AlignedHazardQuery: TypeAlias = torch.Tensor
AuthoritativeHazardQueryAlignmentFingerprint: TypeAlias = str
CompletedPhase10QueryFusionRun: TypeAlias = HazardMemoryFusionRun


# =============================================================================
# Generic helpers
# =============================================================================


def _require_nonempty_string(
    name: str,
    value: str,
) -> None:
    if not isinstance(value, str):
        raise TypeError(
            f"{name} must be a string."
        )

    if not value.strip():
        raise ValueError(
            f"{name} must be a non-empty string."
        )


def _require_positive_int(
    name: str,
    value: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer."
        )

    if value <= 0:
        raise ValueError(
            f"{name} must be strictly positive."
        )


def _require_boolean(
    name: str,
    value: bool,
) -> None:
    if not isinstance(value, bool):
        raise TypeError(
            f"{name} must be a Boolean."
        )


def _canonical_json(
    payload: Any,
) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fingerprint(
    payload: Any,
) -> str:
    return sha256(
        _canonical_json(
            payload
        ).encode(
            "utf-8"
        )
    ).hexdigest()


def _require_expected_identity(
    *,
    name: str,
    observed: object,
    expected: object | None,
) -> None:
    if expected is None:
        return

    if observed is not expected:
        raise ValueError(
            f"{name} must preserve the exact expected source object."
        )


def _normalize_alignment_scope(
    value: HazardQueryAlignmentScope | str,
) -> HazardQueryAlignmentScope:
    if isinstance(
        value,
        HazardQueryAlignmentScope,
    ):
        return value

    try:
        return HazardQueryAlignmentScope(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unknown hazard-query alignment scope {value!r}."
        ) from error


# =============================================================================
# Completed Phase 10 source extraction
# =============================================================================


def extract_cross_attention_run(
    source_query_fusion_run: HazardMemoryFusionRun,
) -> HazardCrossAttentionRun:
    """Return the exact completed Phase 10 retrieval run."""

    if not isinstance(
        source_query_fusion_run,
        HazardMemoryFusionRun,
    ):
        raise TypeError(
            "source_query_fusion_run must be a completed "
            "HazardMemoryFusionRun."
        )

    source_cross_attention_run = (
        source_query_fusion_run
        .source_cross_attention_run
    )

    if not isinstance(
        source_cross_attention_run,
        HazardCrossAttentionRun,
    ):
        raise TypeError(
            "source_query_fusion_run.source_cross_attention_run must be a "
            "HazardCrossAttentionRun."
        )

    return source_cross_attention_run


def extract_phase10_queried_memory(
    source_query_fusion_run: HazardMemoryFusionRun,
) -> Phase10HazardQueriedMemory:
    """Return the exact public Phase 10 hazard-queried memory."""

    if not isinstance(
        source_query_fusion_run,
        HazardMemoryFusionRun,
    ):
        raise TypeError(
            "source_query_fusion_run must be a completed "
            "HazardMemoryFusionRun."
        )

    source_queried_memory = (
        source_query_fusion_run
        .public_output
    )

    if not isinstance(
        source_queried_memory,
        Phase10HazardQueriedMemory,
    ):
        raise TypeError(
            "source_query_fusion_run.public_output must be the shared "
            "Phase 10 HazardQueriedMemory."
        )

    return source_queried_memory


def extract_alignment_sources(
    source_query_fusion_run: HazardMemoryFusionRun,
) -> tuple[
    UrbanMemory,
    HazardQueryEncoding,
    AlignedHazardQuery,
]:
    """
    Return the exact urban memory, hazard query, and aligned node query.

    No copy, gather, or device transfer is performed.
    """

    source_cross_attention_run = extract_cross_attention_run(
        source_query_fusion_run
    )
    source_queried_memory = extract_phase10_queried_memory(
        source_query_fusion_run
    )

    source_urban_memory = (
        source_cross_attention_run
        .source_urban_memory
    )
    source_hazard_query = (
        source_cross_attention_run
        .source_hazard_query
    )
    node_hazard_query = (
        source_cross_attention_run
        .node_hazard_query
    )

    if not isinstance(
        source_urban_memory,
        UrbanMemory,
    ):
        raise TypeError(
            "The completed Phase 10 retrieval run must preserve an "
            "UrbanMemory."
        )

    if not isinstance(
        source_hazard_query,
        HazardQueryEncoding,
    ):
        raise TypeError(
            "The completed Phase 10 retrieval run must preserve a "
            "HazardQueryEncoding."
        )

    if not isinstance(
        node_hazard_query,
        torch.Tensor,
    ):
        raise TypeError(
            "The completed Phase 10 retrieval run must preserve a tensor "
            "node_hazard_query."
        )

    if (
        source_queried_memory.source_urban_memory
        is not source_urban_memory
    ):
        raise ValueError(
            "The Phase 10 query-fusion output must preserve the exact "
            "UrbanMemory from its cross-attention run."
        )

    if (
        source_queried_memory.source_hazard_query
        is not source_hazard_query
    ):
        raise ValueError(
            "The Phase 10 query-fusion output must preserve the exact "
            "HazardQueryEncoding from its cross-attention run."
        )

    if (
        source_queried_memory.node_hazard_query
        is not node_hazard_query
    ):
        raise ValueError(
            "The Phase 10 query-fusion output must preserve the exact "
            "node_hazard_query tensor from its cross-attention run."
        )

    return (
        source_urban_memory,
        source_hazard_query,
        node_hazard_query,
    )


# =============================================================================
# Authoritative validation adapters
# =============================================================================


def validate_existing_node_hazard_query(
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    node_hazard_query: AlignedHazardQuery,
    *,
    expected_query_dim: int | None = None,
) -> HazardQueryAlignmentScope:
    """
    Validate an already aligned node query through the Phase 10 authority.

    This function deliberately delegates to
    ``validate_aligned_node_hazard_query``. It does not call the Phase 10
    graph-to-node alignment function and therefore performs no second gather.
    """

    return validate_aligned_node_hazard_query(
        source_urban_memory,
        source_hazard_query,
        node_hazard_query,
        expected_query_dim=expected_query_dim,
    )


def authoritative_query_alignment_fingerprint(
    source_urban_memory: UrbanMemory,
    source_hazard_query: HazardQueryEncoding,
    node_hazard_query: AlignedHazardQuery,
    *,
    expected_query_dim: int | None = None,
) -> AuthoritativeHazardQueryAlignmentFingerprint:
    """
    Return the shared authoritative fingerprint for an existing aligned query.

    Passing ``node_hazard_query`` explicitly prevents the Phase 10 helper from
    invoking graph-to-node alignment again.
    """

    return hazard_query_node_alignment_fingerprint(
        source_urban_memory,
        source_hazard_query,
        node_hazard_query,
        expected_query_dim=expected_query_dim,
    )


def validate_completed_phase10_source_chain(
    source_query_fusion_run: HazardMemoryFusionRun,
    *,
    expected_urban_memory: UrbanMemory | None = None,
    expected_hazard_query: HazardQueryEncoding | None = None,
    expected_query_dim: int | None = None,
) -> tuple[
    HazardQueryAlignmentScope,
    AuthoritativeHazardQueryAlignmentFingerprint,
]:
    """
    Validate the exact completed Phase 10 query-alignment source chain.

    Returns
    -------
    tuple
        ``(alignment_scope, authoritative_alignment_fingerprint)``.
    """

    if expected_urban_memory is not None and not isinstance(
        expected_urban_memory,
        UrbanMemory,
    ):
        raise TypeError(
            "expected_urban_memory must be an UrbanMemory or None."
        )

    if expected_hazard_query is not None and not isinstance(
        expected_hazard_query,
        HazardQueryEncoding,
    ):
        raise TypeError(
            "expected_hazard_query must be a HazardQueryEncoding or None."
        )

    if expected_query_dim is not None:
        _require_positive_int(
            "expected_query_dim",
            expected_query_dim,
        )

    source_cross_attention_run = extract_cross_attention_run(
        source_query_fusion_run
    )
    source_queried_memory = extract_phase10_queried_memory(
        source_query_fusion_run
    )
    (
        source_urban_memory,
        source_hazard_query,
        node_hazard_query,
    ) = extract_alignment_sources(
        source_query_fusion_run
    )

    _require_expected_identity(
        name="source_urban_memory",
        observed=source_urban_memory,
        expected=expected_urban_memory,
    )
    _require_expected_identity(
        name="source_hazard_query",
        observed=source_hazard_query,
        expected=expected_hazard_query,
    )

    if (
        source_cross_attention_run
        .public_output
        is not source_queried_memory.retrieval
    ):
        raise ValueError(
            "The Phase 10 query-fusion output must preserve the exact "
            "retrieval output from its cross-attention run."
        )

    scope = validate_existing_node_hazard_query(
        source_urban_memory,
        source_hazard_query,
        node_hazard_query,
        expected_query_dim=expected_query_dim,
    )

    authoritative_fingerprint = (
        authoritative_query_alignment_fingerprint(
            source_urban_memory,
            source_hazard_query,
            node_hazard_query,
            expected_query_dim=expected_query_dim,
        )
    )

    metadata = (
        source_cross_attention_run
        .execution_metadata
    )

    if (
        metadata.query_alignment_scope
        != scope
    ):
        raise ValueError(
            "The completed Phase 10 retrieval metadata reports a query "
            "alignment scope that differs from the authoritative scope."
        )

    if (
        metadata.node_count
        != source_urban_memory.node_count
    ):
        raise ValueError(
            "The completed Phase 10 retrieval metadata node count must match "
            "the source UrbanMemory."
        )

    if (
        metadata.query_dim
        != source_hazard_query.query_dim
    ):
        raise ValueError(
            "The completed Phase 10 retrieval metadata query width must match "
            "the source HazardQueryEncoding."
        )

    if (
        source_cross_attention_run
        .public_output
        .query_alignment_fingerprint
        != authoritative_fingerprint
    ):
        raise ValueError(
            "The completed Phase 10 retrieval output does not preserve the "
            "authoritative query-alignment fingerprint."
        )

    if (
        source_queried_memory
        .query_alignment_fingerprint()
        != authoritative_fingerprint
    ):
        raise ValueError(
            "The Phase 10 HazardQueriedMemory does not preserve the "
            "authoritative query-alignment fingerprint."
        )

    if (
        source_cross_attention_run
        .public_output
        .query_lineage_fingerprint
        != source_hazard_query.lineage_fingerprint
    ):
        raise ValueError(
            "The completed Phase 10 retrieval query lineage must match the "
            "exact HazardQueryEncoding lineage."
        )

    if (
        source_query_fusion_run
        .node_hazard_query
        is not node_hazard_query
    ):
        raise ValueError(
            "The completed Phase 10 query-fusion run must expose the exact "
            "aligned node-query tensor retained by its retrieval run."
        )

    return (
        scope,
        authoritative_fingerprint,
    )


# =============================================================================
# Immutable completed-alignment record
# =============================================================================


@dataclass(
    slots=True,
    frozen=True,
)
class HazardQueriedMemoryQueryAlignment:
    """
    Exact Phase 11 view of one completed Phase 10 query alignment.

    ``source_query_fusion_run`` is retained by identity. Every other public
    property is derived from that completed run. The stored alignment
    fingerprint must equal the authoritative shared fingerprint.
    """

    source_query_fusion_run: HazardMemoryFusionRun

    alignment_scope: HazardQueryAlignmentScope | str
    alignment_fingerprint: (
        AuthoritativeHazardQueryAlignmentFingerprint
    )

    validation_only: bool = True

    schema_version: str = (
        HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCHEMA_VERSION
    )

    def __post_init__(self) -> None:
        if not isinstance(
            self.source_query_fusion_run,
            HazardMemoryFusionRun,
        ):
            raise TypeError(
                "source_query_fusion_run must be a completed "
                "HazardMemoryFusionRun."
            )

        scope = _normalize_alignment_scope(
            self.alignment_scope
        )
        _require_nonempty_string(
            "alignment_fingerprint",
            self.alignment_fingerprint,
        )
        _require_boolean(
            "validation_only",
            self.validation_only,
        )
        _require_nonempty_string(
            "schema_version",
            self.schema_version,
        )

        if not self.validation_only:
            raise ValueError(
                "Phase 11 query alignment is validation-only and cannot "
                "claim to execute a second alignment."
            )

        (
            authoritative_scope,
            authoritative_fingerprint,
        ) = validate_completed_phase10_source_chain(
            self.source_query_fusion_run
        )

        if scope != authoritative_scope:
            raise ValueError(
                "alignment_scope must match the completed Phase 10 "
                "authoritative alignment scope."
            )

        if (
            self.alignment_fingerprint
            != authoritative_fingerprint
        ):
            raise ValueError(
                "alignment_fingerprint must equal the shared authoritative "
                "Phase 10 query-alignment fingerprint."
            )

        object.__setattr__(
            self,
            "alignment_scope",
            scope,
        )

    # ------------------------------------------------------------------
    # Exact completed source chain
    # ------------------------------------------------------------------

    @property
    def source_cross_attention_run(
        self,
    ) -> HazardCrossAttentionRun:
        return extract_cross_attention_run(
            self.source_query_fusion_run
        )

    @property
    def source_queried_memory(
        self,
    ) -> Phase10HazardQueriedMemory:
        return extract_phase10_queried_memory(
            self.source_query_fusion_run
        )

    @property
    def source_urban_memory(
        self,
    ) -> UrbanMemory:
        return (
            self.source_cross_attention_run
            .source_urban_memory
        )

    @property
    def source_hazard_query(
        self,
    ) -> HazardQueryEncoding:
        return (
            self.source_cross_attention_run
            .source_hazard_query
        )

    @property
    def node_hazard_query(
        self,
    ) -> AlignedHazardQuery:
        return (
            self.source_cross_attention_run
            .node_hazard_query
        )

    @property
    def retrieval(self):
        return (
            self.source_cross_attention_run
            .public_output
        )

    # ------------------------------------------------------------------
    # Dimensions and runtime
    # ------------------------------------------------------------------

    @property
    def node_count(self) -> int:
        return (
            self.source_urban_memory
            .node_count
        )

    @property
    def graph_count(self) -> int:
        return (
            self.source_urban_memory
            .graph_count
        )

    @property
    def query_dim(self) -> int:
        return (
            self.source_hazard_query
            .query_dim
        )

    @property
    def device(self) -> torch.device:
        return (
            self.source_urban_memory
            .device
        )

    @property
    def dtype(self) -> torch.dtype:
        return (
            self.source_urban_memory
            .dtype
        )

    @property
    def node_query_identity_preserved(
        self,
    ) -> bool:
        return (
            self.node_hazard_query
            is self.source_queried_memory
            .node_hazard_query
        )

    @property
    def graph_scoped(self) -> bool:
        return (
            self.alignment_scope
            == HazardQueryAlignmentScope.GRAPH_BROADCAST
        )

    @property
    def node_scoped(self) -> bool:
        return (
            self.alignment_scope
            == HazardQueryAlignmentScope.NODE
        )

    # ------------------------------------------------------------------
    # Deterministic record identity
    # ------------------------------------------------------------------

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "alignment_scope": (
                self.alignment_scope.value
            ),
            "alignment_fingerprint": (
                self.alignment_fingerprint
            ),
            "validation_only": self.validation_only,
            "node_count": self.node_count,
            "graph_count": self.graph_count,
            "query_dim": self.query_dim,
            "source_query_lineage_fingerprint": (
                self.source_hazard_query
                .lineage_fingerprint
            ),
            "source_urban_memory_alignment_fingerprint": (
                self.source_urban_memory
                .alignment_fingerprint()
            ),
            "source_query_fusion_run_lineage_fingerprint": (
                self.source_query_fusion_run
                .lineage_fingerprint()
            ),
            "delegation_policy": (
                HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_DELEGATION_POLICY
            ),
            "execution_policy": (
                HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_EXECUTION_POLICY
            ),
            "scientific_interpretation": (
                HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCIENTIFIC_INTERPRETATION
            ),
        }

    def fingerprint(self) -> str:
        """
        Fingerprint this orchestration record.

        This is not a new query-alignment fingerprint. The authoritative query
        alignment remains ``alignment_fingerprint``.
        """

        return _fingerprint(
            self.semantic_dict()
        )

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> Self:
        moved_run = (
            self.source_query_fusion_run
            .to(
                device,
                non_blocking=non_blocking,
            )
        )

        return build_hazard_queried_memory_query_alignment(
            moved_run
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
# Public builders and validators
# =============================================================================


def build_hazard_queried_memory_query_alignment(
    source_query_fusion_run: HazardMemoryFusionRun,
    *,
    expected_urban_memory: UrbanMemory | None = None,
    expected_hazard_query: HazardQueryEncoding | None = None,
    expected_query_dim: int | None = None,
) -> HazardQueriedMemoryQueryAlignment:
    """
    Build a validated Phase 11 alignment record from one completed Phase 10 run.

    This function never calls Phase 10 graph-to-node alignment. It validates
    the exact already aligned query retained by the completed run.
    """

    (
        scope,
        alignment_fingerprint,
    ) = validate_completed_phase10_source_chain(
        source_query_fusion_run,
        expected_urban_memory=expected_urban_memory,
        expected_hazard_query=expected_hazard_query,
        expected_query_dim=expected_query_dim,
    )

    return HazardQueriedMemoryQueryAlignment(
        source_query_fusion_run=source_query_fusion_run,
        alignment_scope=scope,
        alignment_fingerprint=(
            alignment_fingerprint
        ),
    )


def validate_completed_phase10_query_alignment(
    source_query_fusion_run: HazardMemoryFusionRun,
    *,
    expected_urban_memory: UrbanMemory | None = None,
    expected_hazard_query: HazardQueryEncoding | None = None,
    expected_query_dim: int | None = None,
) -> HazardQueriedMemoryQueryAlignment:
    """Validated-builder alias with an explicit orchestration name."""

    return build_hazard_queried_memory_query_alignment(
        source_query_fusion_run,
        expected_urban_memory=expected_urban_memory,
        expected_hazard_query=expected_hazard_query,
        expected_query_dim=expected_query_dim,
    )


def validate_phase11_output_query_alignment(
    public_output: HazardQueriedMemoryOutput,
    source_query_fusion_run: HazardMemoryFusionRun,
    *,
    expected_urban_memory: UrbanMemory | None = None,
    expected_hazard_query: HazardQueryEncoding | None = None,
    expected_query_dim: int | None = None,
) -> HazardQueriedMemoryQueryAlignment:
    """
    Validate that a Phase 11 public output preserves one exact Phase 10 chain.
    """

    if not isinstance(
        public_output,
        HazardQueriedMemoryOutput,
    ):
        raise TypeError(
            "public_output must be a HazardQueriedMemoryOutput."
        )

    alignment = (
        build_hazard_queried_memory_query_alignment(
            source_query_fusion_run,
            expected_urban_memory=expected_urban_memory,
            expected_hazard_query=expected_hazard_query,
            expected_query_dim=expected_query_dim,
        )
    )

    if (
        public_output.source_queried_memory
        is not alignment.source_queried_memory
    ):
        raise ValueError(
            "Phase 11 public output must preserve the exact Phase 10 "
            "HazardQueriedMemory from the supplied completed fusion run."
        )

    if (
        public_output.source_urban_memory
        is not alignment.source_urban_memory
    ):
        raise ValueError(
            "Phase 11 public output must preserve the exact UrbanMemory "
            "from the completed Phase 10 source chain."
        )

    if (
        public_output.source_hazard_query
        is not alignment.source_hazard_query
    ):
        raise ValueError(
            "Phase 11 public output must preserve the exact "
            "HazardQueryEncoding from the completed Phase 10 source chain."
        )

    if (
        public_output.node_hazard_query
        is not alignment.node_hazard_query
    ):
        raise ValueError(
            "Phase 11 public output must preserve the exact aligned "
            "node_hazard_query tensor."
        )

    if (
        public_output.query_alignment_fingerprint()
        != alignment.alignment_fingerprint
    ):
        raise ValueError(
            "Phase 11 public output must preserve the authoritative "
            "query-alignment fingerprint."
        )

    return alignment


def validate_phase11_run_query_alignment(
    run: HazardQueriedMemoryRun,
    *,
    expected_urban_memory: UrbanMemory | None = None,
    expected_hazard_query: HazardQueryEncoding | None = None,
    expected_query_dim: int | None = None,
) -> HazardQueriedMemoryQueryAlignment:
    """
    Validate query alignment across the complete Phase 11 rich run.
    """

    if not isinstance(
        run,
        HazardQueriedMemoryRun,
    ):
        raise TypeError(
            "run must be a HazardQueriedMemoryRun."
        )

    alignment = validate_phase11_output_query_alignment(
        run.public_output,
        run.source_query_fusion_run,
        expected_urban_memory=expected_urban_memory,
        expected_hazard_query=expected_hazard_query,
        expected_query_dim=expected_query_dim,
    )

    if (
        run.source_cross_attention_run
        is not alignment.source_cross_attention_run
    ):
        raise ValueError(
            "Phase 11 run must retain the exact completed Phase 10 "
            "cross-attention run."
        )

    if (
        run.execution_metadata
        .query_alignment_scope
        != alignment.alignment_scope
    ):
        raise ValueError(
            "Phase 11 execution metadata query scope must match the "
            "authoritative completed alignment."
        )

    if not (
        run.execution_metadata
        .query_alignment_executed
    ):
        raise ValueError(
            "A completed Phase 11 run must report query alignment validation."
        )

    return alignment


def query_alignment_fingerprint_from_completed_run(
    source_query_fusion_run: HazardMemoryFusionRun,
    *,
    expected_urban_memory: UrbanMemory | None = None,
    expected_hazard_query: HazardQueryEncoding | None = None,
    expected_query_dim: int | None = None,
) -> AuthoritativeHazardQueryAlignmentFingerprint:
    """Return the authoritative fingerprint after complete run validation."""

    return (
        build_hazard_queried_memory_query_alignment(
            source_query_fusion_run,
            expected_urban_memory=expected_urban_memory,
            expected_hazard_query=expected_hazard_query,
            expected_query_dim=expected_query_dim,
        )
        .alignment_fingerprint
    )


# =============================================================================
# Compact aliases
# =============================================================================


HazardQueriedMemoryAlignment = (
    HazardQueriedMemoryQueryAlignment
)

Phase11QueryAlignment = (
    HazardQueriedMemoryQueryAlignment
)

build_query_alignment = (
    build_hazard_queried_memory_query_alignment
)

validate_query_alignment = (
    validate_completed_phase10_query_alignment
)

validate_output_query_alignment = (
    validate_phase11_output_query_alignment
)

validate_run_query_alignment = (
    validate_phase11_run_query_alignment
)

completed_query_alignment_fingerprint = (
    query_alignment_fingerprint_from_completed_run
)


# =============================================================================
# Public API
# =============================================================================


__all__ = (
    # Module identity and frozen policy.
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IMPLEMENTATION_VERSION",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_DELEGATION_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_EXECUTION_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IDENTITY_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_FINGERPRINT_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NODE_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_GRAPH_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NO_RERUN_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCIENTIFIC_INTERPRETATION",

    # Type aliases.
    "AlignedHazardQuery",
    "AuthoritativeHazardQueryAlignmentFingerprint",
    "CompletedPhase10QueryFusionRun",

    # Source extraction.
    "extract_cross_attention_run",
    "extract_phase10_queried_memory",
    "extract_alignment_sources",

    # Authoritative adapters.
    "validate_existing_node_hazard_query",
    "authoritative_query_alignment_fingerprint",
    "validate_completed_phase10_source_chain",

    # Immutable record.
    "HazardQueriedMemoryQueryAlignment",

    # Public builders and validators.
    "build_hazard_queried_memory_query_alignment",
    "validate_completed_phase10_query_alignment",
    "validate_phase11_output_query_alignment",
    "validate_phase11_run_query_alignment",
    "query_alignment_fingerprint_from_completed_run",

    # Compact aliases.
    "HazardQueriedMemoryAlignment",
    "Phase11QueryAlignment",
    "build_query_alignment",
    "validate_query_alignment",
    "validate_output_query_alignment",
    "validate_run_query_alignment",
    "completed_query_alignment_fingerprint",
)
