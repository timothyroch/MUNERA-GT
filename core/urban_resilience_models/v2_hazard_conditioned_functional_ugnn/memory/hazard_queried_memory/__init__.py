"""
Public package surface for Phase 11 hazard-queried memory.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                hazard_queried_memory/
                    __init__.py

The package exposes the complete validated Phase 11 pathway:

    UrbanMemory
        + HazardQueryEncoding
        -> completed Phase 10 temporal cross-attention
        -> completed Phase 10 query fusion
        -> optional generic pooled-memory versus queried-memory fusion
        -> HazardQueriedMemoryOutput / HazardQueriedMemoryRun
        -> detached completed-run diagnostics

Public layers
-------------
``schemas``
    Immutable Phase 11 policy vocabularies, execution metadata, public output,
    and rich-run contracts.

``query_alignment``
    Validation-only reuse of the authoritative completed Phase 10 node-query
    alignment. It never performs a second graph-to-node gather.

``memory_fusion``
    The separate Phase 11 fusion layer implementing ``queried_only``,
    ``residual_add``, and ``concatenate_project``.

``hazard_queried_memory``
    The end-to-end orchestrator that executes Phase 10 retrieval once,
    Phase 10 query fusion once, and Phase 11 memory fusion once.

``diagnostics``
    Tensor-free summaries computed exclusively from completed runs, with no
    numerical-stage re-execution.

Canonical ownership
-------------------
The package keeps abstraction ownership explicit:

- schema enums, metadata, public outputs, and rich runs come from ``schemas``;
- authoritative alignment records and validators come from
  ``query_alignment``;
- Phase 11 numerical fusion configuration and execution come from
  ``memory_fusion``;
- complete pipeline construction and orchestration come from
  ``hazard_queried_memory``;
- completed-run reporting comes from ``diagnostics``.

The current submodule public surfaces are collision-free. Import-time
integrity checks deliberately fail if a future submodule introduces an
ambiguous public name rather than allowing import order to choose silently.

Private boundary
----------------
Only names declared by each public submodule's ``__all__`` are re-exported.
Implementation-local helpers, imported dependency names, and underscore-
prefixed names remain private.

Interpretation
--------------
The resulting hazard-queried memory and its diagnostics describe internal
learned representations. They are not causal hazard effects, calibrated
uncertainty, or direct raw-feature importance scores.
"""

from __future__ import annotations

# =============================================================================
# Public submodule namespaces
# =============================================================================
from . import schemas as schemas
from . import query_alignment as query_alignment
from . import memory_fusion as memory_fusion
from . import hazard_queried_memory as hazard_queried_memory
from . import diagnostics as diagnostics

# =============================================================================
# Immutable Phase 11 schemas and rich-run contracts
# =============================================================================
from .schemas import (
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCHEMAS_VERSION,
    HAZARD_QUERIED_MEMORY_EXECUTION_METADATA_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_OUTPUT_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_RUN_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_QUERIED_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_BASE_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_BASE_AVAILABILITY_POLICY,
    HAZARD_QUERIED_MEMORY_INITIAL_FUSION_POLICY,
    HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER,
    HAZARD_QUERIED_MEMORY_RESIDUAL_POLICY,
    HAZARD_QUERIED_MEMORY_BLEND_POLICY,
    HAZARD_QUERIED_MEMORY_PARAMETER_POLICY,
    HAZARD_QUERIED_MEMORY_EXECUTION_COUNT_POLICY,
    HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY,
    HAZARD_QUERIED_MEMORY_COMPONENT_RETENTION_POLICY,
    HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION,
    HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES,
    HazardQueriedMemoryFusionPolicy,
    CANONICAL_HAZARD_QUERIED_MEMORY_FUSION_POLICIES,
    IMPLEMENTED_HAZARD_QUERIED_MEMORY_FUSION_POLICIES,
    HazardQueriedMemoryExecutionPath,
    CANONICAL_HAZARD_QUERIED_MEMORY_EXECUTION_PATHS,
    HazardQueriedMemoryBaseSource,
    CANONICAL_HAZARD_QUERIED_MEMORY_BASE_SOURCES,
    HazardQueriedMemoryExecutionMetadata,
    HazardQueriedMemoryOutput,
    HazardQueriedMemoryRun,
    HazardConditionedMemoryOutput,
    FinalHazardQueriedMemory,
    HazardQueriedMemoryMetadata,
    HazardQueriedMemoryResult,
    HazardConditionedMemoryRun,
    Phase11HazardMemoryFusionPolicy,
)

# =============================================================================
# Authoritative completed-query alignment validation
# =============================================================================
from .query_alignment import (
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IMPLEMENTATION_VERSION,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_DELEGATION_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_EXECUTION_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_IDENTITY_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_FINGERPRINT_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NODE_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_GRAPH_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_NO_RERUN_POLICY,
    HAZARD_QUERIED_MEMORY_QUERY_ALIGNMENT_SCIENTIFIC_INTERPRETATION,
    AlignedHazardQuery,
    AuthoritativeHazardQueryAlignmentFingerprint,
    CompletedPhase10QueryFusionRun,
    extract_cross_attention_run,
    extract_phase10_queried_memory,
    extract_alignment_sources,
    validate_existing_node_hazard_query,
    authoritative_query_alignment_fingerprint,
    validate_completed_phase10_source_chain,
    HazardQueriedMemoryQueryAlignment,
    build_hazard_queried_memory_query_alignment,
    validate_completed_phase10_query_alignment,
    validate_phase11_output_query_alignment,
    validate_phase11_run_query_alignment,
    query_alignment_fingerprint_from_completed_run,
    HazardQueriedMemoryAlignment,
    Phase11QueryAlignment,
    build_query_alignment,
    validate_query_alignment,
    validate_output_query_alignment,
    validate_run_query_alignment,
    completed_query_alignment_fingerprint,
)

# =============================================================================
# Phase 11 generic-memory versus queried-memory fusion
# =============================================================================
from .memory_fusion import (
    HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION,
    HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME,
    HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_KIND,
    HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_PIPELINE,
    HAZARD_QUERIED_MEMORY_FUSION_INITIAL_POLICY_SET,
    HAZARD_QUERIED_MEMORY_FUSION_QUERIED_ONLY_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_RESIDUAL_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_CONCATENATE_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_BLEND_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_PARAMETER_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_ALIGNMENT_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_BASE_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_RETENTION_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_SNAPSHOT_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_COUNT_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_TRAINING_STATE_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_DROPOUT_POLICY,
    HAZARD_QUERIED_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION,
    HazardQueriedMemoryFusionParameterSnapshot,
    HazardQueriedMemoryFusionOutput,
    HazardQueriedMemoryFusionConfig,
    validate_hazard_queried_memory_fusion_dimensions,
    expected_hazard_queried_memory_fusion_parameter_count,
    hazard_queried_memory_fusion_architecture_metadata,
    hazard_queried_memory_fusion_architecture_fingerprint,
    validate_residual_add_inputs,
    residual_add_hazard_queried_memory,
    validate_concatenate_inputs,
    concatenate_hazard_queried_memory_inputs,
    validate_projected_memory,
    build_hazard_queried_memory_fusion_execution_metadata,
    build_hazard_queried_memory_fusion_computation_provenance,
    HazardQueriedMemoryFusion,
    build_hazard_queried_memory_fusion,
    build_hazard_queried_memory_fusion_for_run,
    is_hazard_queried_memory_fusion,
    fuse_hazard_queried_memory,
    fuse_hazard_queried_memory_with_run,
    Phase11HazardQueriedMemoryFusion,
    GenericAndQueriedMemoryFusion,
    FinalHazardMemoryFusion,
    Phase11HazardQueriedMemoryFusionConfig,
    build_phase11_hazard_queried_memory_fusion,
    build_final_hazard_memory_fusion,
    run_hazard_queried_memory_fusion,
    run_hazard_queried_memory_fusion_with_run,
)

# =============================================================================
# Complete Phase 10-to-11 orchestration
# =============================================================================
from .hazard_queried_memory import (
    HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION,
    HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_NAME,
    HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_KIND,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_PIPELINE,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_SOURCE_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_RUN_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_COUNT_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_ALIGNMENT_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOT_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_TRAINING_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_DEVICE_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_PARAMETER_OWNERSHIP_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_DIAGNOSTICS_POLICY,
    HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCIENTIFIC_INTERPRETATION,
    CompletedHazardQueriedMemoryRun,
    PublicHazardQueriedMemoryOutput,
    HazardQueriedMemoryOrchestrationSnapshots,
    HazardQueriedMemoryOrchestrationMetadata,
    EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOTS,
    EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA,
    hazard_queried_memory_orchestrator_architecture_metadata,
    hazard_queried_memory_orchestrator_architecture_fingerprint,
    expected_hazard_queried_memory_orchestrator_parameter_count,
    validate_hazard_queried_memory_module_interfaces,
    HazardQueriedMemoryOrchestrator,
    build_hazard_queried_memory_orchestrator,
    build_hazard_queried_memory_orchestrator_from_configs,
    build_hazard_queried_memory_orchestrator_for_sources,
    is_hazard_queried_memory_orchestrator,
    orchestrate_hazard_queried_memory,
    orchestrate_hazard_queried_memory_with_run,
    HazardQueriedMemoryPipeline,
    HazardQueriedMemoryAssembler,
    HazardConditionedMemoryOrchestrator,
    HazardQueriedMemorySnapshots,
    HazardQueriedMemoryMetadataOverrides,
    build_hazard_queried_memory_pipeline,
    build_hazard_conditioned_memory_orchestrator,
    run_hazard_queried_memory_pipeline,
    run_hazard_queried_memory_pipeline_with_run,
)

# =============================================================================
# Detached completed-run diagnostics
# =============================================================================
from .diagnostics import (
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION,
    HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION,
    HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPLETED_RUN_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_TENSOR_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ALIGNMENT_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPONENT_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_QUERIED_ONLY_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_RESIDUAL_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_CONCATENATION_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PROJECTION_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_DELTA_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ZERO_HISTORY_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PARAMETER_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SOURCE_CHAIN_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SNAPSHOT_POLICY,
    HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
    HazardQueriedMemoryFusionDiagnostics,
    HazardQueriedMemoryFusionDiagnosticReport,
    HazardQueriedMemoryDiagnostics,
    HazardQueriedMemoryDiagnosticReport,
    Phase11HazardMemoryDiagnostics,
    validate_hazard_queried_memory_fusion_diagnostics_compatibility,
    validate_hazard_queried_memory_diagnostics_compatibility,
    validate_phase11_fusion_diagnostics_compatibility,
    validate_phase11_diagnostics_compatibility,
    compute_hazard_queried_memory_fusion_diagnostics,
    compute_hazard_queried_memory_diagnostics,
    collect_hazard_queried_memory_fusion_diagnostics,
    diagnose_hazard_queried_memory_fusion,
    diagnose_hazard_queried_memory_fusion_run,
    collect_hazard_queried_memory_diagnostics,
    diagnose_hazard_queried_memory,
    diagnose_hazard_queried_memory_run,
)

# =============================================================================
# Public package API
# =============================================================================

__all__ = (
    # Public submodule namespaces.
    "schemas",
    "query_alignment",
    "memory_fusion",
    "hazard_queried_memory",
    "diagnostics",
    # Immutable schemas and rich-run contracts.
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCHEMAS_VERSION",
    "HAZARD_QUERIED_MEMORY_EXECUTION_METADATA_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_OUTPUT_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_RUN_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_QUERIED_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_BASE_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_BASE_AVAILABILITY_POLICY",
    "HAZARD_QUERIED_MEMORY_INITIAL_FUSION_POLICY",
    "HAZARD_QUERIED_MEMORY_CONCATENATION_ORDER",
    "HAZARD_QUERIED_MEMORY_RESIDUAL_POLICY",
    "HAZARD_QUERIED_MEMORY_BLEND_POLICY",
    "HAZARD_QUERIED_MEMORY_PARAMETER_POLICY",
    "HAZARD_QUERIED_MEMORY_EXECUTION_COUNT_POLICY",
    "HAZARD_QUERIED_MEMORY_ENCODER_NEUTRALITY_POLICY",
    "HAZARD_QUERIED_MEMORY_COMPONENT_RETENTION_POLICY",
    "HAZARD_QUERIED_MEMORY_SCIENTIFIC_INTERPRETATION",
    "HAZARD_QUERIED_MEMORY_SUPPORTED_DTYPES",
    "HazardQueriedMemoryFusionPolicy",
    "CANONICAL_HAZARD_QUERIED_MEMORY_FUSION_POLICIES",
    "IMPLEMENTED_HAZARD_QUERIED_MEMORY_FUSION_POLICIES",
    "HazardQueriedMemoryExecutionPath",
    "CANONICAL_HAZARD_QUERIED_MEMORY_EXECUTION_PATHS",
    "HazardQueriedMemoryBaseSource",
    "CANONICAL_HAZARD_QUERIED_MEMORY_BASE_SOURCES",
    "HazardQueriedMemoryExecutionMetadata",
    "HazardQueriedMemoryOutput",
    "HazardQueriedMemoryRun",
    "HazardConditionedMemoryOutput",
    "FinalHazardQueriedMemory",
    "HazardQueriedMemoryMetadata",
    "HazardQueriedMemoryResult",
    "HazardConditionedMemoryRun",
    "Phase11HazardMemoryFusionPolicy",
    # Authoritative completed-query alignment.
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
    "AlignedHazardQuery",
    "AuthoritativeHazardQueryAlignmentFingerprint",
    "CompletedPhase10QueryFusionRun",
    "extract_cross_attention_run",
    "extract_phase10_queried_memory",
    "extract_alignment_sources",
    "validate_existing_node_hazard_query",
    "authoritative_query_alignment_fingerprint",
    "validate_completed_phase10_source_chain",
    "HazardQueriedMemoryQueryAlignment",
    "build_hazard_queried_memory_query_alignment",
    "validate_completed_phase10_query_alignment",
    "validate_phase11_output_query_alignment",
    "validate_phase11_run_query_alignment",
    "query_alignment_fingerprint_from_completed_run",
    "HazardQueriedMemoryAlignment",
    "Phase11QueryAlignment",
    "build_query_alignment",
    "validate_query_alignment",
    "validate_output_query_alignment",
    "validate_run_query_alignment",
    "completed_query_alignment_fingerprint",
    # Phase 11 numerical memory fusion.
    "HAZARD_QUERIED_MEMORY_FUSION_IMPLEMENTATION_VERSION",
    "HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_NAME",
    "HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_KIND",
    "HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_PIPELINE",
    "HAZARD_QUERIED_MEMORY_FUSION_INITIAL_POLICY_SET",
    "HAZARD_QUERIED_MEMORY_FUSION_QUERIED_ONLY_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_RESIDUAL_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_CONCATENATE_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_BLEND_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_PARAMETER_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_ALIGNMENT_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_BASE_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_COMPONENT_RETENTION_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_SNAPSHOT_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_EXECUTION_COUNT_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_TRAINING_STATE_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_DROPOUT_POLICY",
    "HAZARD_QUERIED_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION",
    "HazardQueriedMemoryFusionParameterSnapshot",
    "HazardQueriedMemoryFusionOutput",
    "HazardQueriedMemoryFusionConfig",
    "validate_hazard_queried_memory_fusion_dimensions",
    "expected_hazard_queried_memory_fusion_parameter_count",
    "hazard_queried_memory_fusion_architecture_metadata",
    "hazard_queried_memory_fusion_architecture_fingerprint",
    "validate_residual_add_inputs",
    "residual_add_hazard_queried_memory",
    "validate_concatenate_inputs",
    "concatenate_hazard_queried_memory_inputs",
    "validate_projected_memory",
    "build_hazard_queried_memory_fusion_execution_metadata",
    "build_hazard_queried_memory_fusion_computation_provenance",
    "HazardQueriedMemoryFusion",
    "build_hazard_queried_memory_fusion",
    "build_hazard_queried_memory_fusion_for_run",
    "is_hazard_queried_memory_fusion",
    "fuse_hazard_queried_memory",
    "fuse_hazard_queried_memory_with_run",
    "Phase11HazardQueriedMemoryFusion",
    "GenericAndQueriedMemoryFusion",
    "FinalHazardMemoryFusion",
    "Phase11HazardQueriedMemoryFusionConfig",
    "build_phase11_hazard_queried_memory_fusion",
    "build_final_hazard_memory_fusion",
    "run_hazard_queried_memory_fusion",
    "run_hazard_queried_memory_fusion_with_run",
    # Complete Phase 10-to-11 orchestration.
    "HAZARD_QUERIED_MEMORY_ORCHESTRATOR_IMPLEMENTATION_VERSION",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_NAME",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATOR_COMPONENT_KIND",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_STAGE_ORDER",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_PIPELINE",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_SOURCE_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_RUN_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_EXECUTION_COUNT_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_ALIGNMENT_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOT_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_TRAINING_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_DEVICE_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_PARAMETER_OWNERSHIP_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_DIAGNOSTICS_POLICY",
    "HAZARD_QUERIED_MEMORY_ORCHESTRATION_SCIENTIFIC_INTERPRETATION",
    "CompletedHazardQueriedMemoryRun",
    "PublicHazardQueriedMemoryOutput",
    "HazardQueriedMemoryOrchestrationSnapshots",
    "HazardQueriedMemoryOrchestrationMetadata",
    "EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_SNAPSHOTS",
    "EMPTY_HAZARD_QUERIED_MEMORY_ORCHESTRATION_METADATA",
    "hazard_queried_memory_orchestrator_architecture_metadata",
    "hazard_queried_memory_orchestrator_architecture_fingerprint",
    "expected_hazard_queried_memory_orchestrator_parameter_count",
    "validate_hazard_queried_memory_module_interfaces",
    "HazardQueriedMemoryOrchestrator",
    "build_hazard_queried_memory_orchestrator",
    "build_hazard_queried_memory_orchestrator_from_configs",
    "build_hazard_queried_memory_orchestrator_for_sources",
    "is_hazard_queried_memory_orchestrator",
    "orchestrate_hazard_queried_memory",
    "orchestrate_hazard_queried_memory_with_run",
    "HazardQueriedMemoryPipeline",
    "HazardQueriedMemoryAssembler",
    "HazardConditionedMemoryOrchestrator",
    "HazardQueriedMemorySnapshots",
    "HazardQueriedMemoryMetadataOverrides",
    "build_hazard_queried_memory_pipeline",
    "build_hazard_conditioned_memory_orchestrator",
    "run_hazard_queried_memory_pipeline",
    "run_hazard_queried_memory_pipeline_with_run",
    # Detached completed-run diagnostics.
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_IMPLEMENTATION_VERSION",
    "HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_QUERIED_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_TENSOR_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ALIGNMENT_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_COMPONENT_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_QUERIED_ONLY_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_RESIDUAL_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_CONCATENATION_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PROJECTION_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_DELTA_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_ZERO_HISTORY_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_PARAMETER_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SOURCE_CHAIN_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SNAPSHOT_POLICY",
    "HAZARD_QUERIED_MEMORY_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",
    "HazardQueriedMemoryFusionDiagnostics",
    "HazardQueriedMemoryFusionDiagnosticReport",
    "HazardQueriedMemoryDiagnostics",
    "HazardQueriedMemoryDiagnosticReport",
    "Phase11HazardMemoryDiagnostics",
    "validate_hazard_queried_memory_fusion_diagnostics_compatibility",
    "validate_hazard_queried_memory_diagnostics_compatibility",
    "validate_phase11_fusion_diagnostics_compatibility",
    "validate_phase11_diagnostics_compatibility",
    "compute_hazard_queried_memory_fusion_diagnostics",
    "compute_hazard_queried_memory_diagnostics",
    "collect_hazard_queried_memory_fusion_diagnostics",
    "diagnose_hazard_queried_memory_fusion",
    "diagnose_hazard_queried_memory_fusion_run",
    "collect_hazard_queried_memory_diagnostics",
    "diagnose_hazard_queried_memory",
    "diagnose_hazard_queried_memory_run",
)


# =============================================================================
# Import-surface integrity
# =============================================================================

_PUBLIC_SUBMODULE_EXPORTS = {
    "schemas": schemas.__all__,
    "query_alignment": query_alignment.__all__,
    "memory_fusion": memory_fusion.__all__,
    "hazard_queried_memory": hazard_queried_memory.__all__,
    "diagnostics": diagnostics.__all__,
}

_public_name_owners: dict[str, list[str]] = {}
for _module_name, _module_exports in (
    _PUBLIC_SUBMODULE_EXPORTS.items()
):
    for _public_name in _module_exports:
        _public_name_owners.setdefault(
            _public_name,
            [],
        ).append(
            _module_name
        )

_duplicate_submodule_public_names = {
    name: tuple(module_names)
    for name, module_names in (
        _public_name_owners.items()
    )
    if len(module_names) > 1
}
if _duplicate_submodule_public_names:
    raise RuntimeError(
        "memory.hazard_queried_memory has ambiguous submodule public "
        "names: "
        f"{_duplicate_submodule_public_names!r}."
    )

if len(__all__) != len(set(__all__)):
    raise RuntimeError(
        "memory.hazard_queried_memory.__all__ contains duplicate names."
    )

_missing_public_names = tuple(
    name
    for name in __all__
    if name not in globals()
)
if _missing_public_names:
    raise RuntimeError(
        "memory.hazard_queried_memory declares missing public names: "
        f"{_missing_public_names!r}."
    )

_private_public_names = tuple(
    name
    for name in __all__
    if name.startswith("_")
)
if _private_public_names:
    raise RuntimeError(
        "memory.hazard_queried_memory exposes private names through "
        "__all__: "
        f"{_private_public_names!r}."
    )

del _module_name
del _module_exports
del _public_name
del _public_name_owners
del _duplicate_submodule_public_names
del _missing_public_names
del _private_public_names
del _PUBLIC_SUBMODULE_EXPORTS
