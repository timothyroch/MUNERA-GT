"""
Public hazard API for hazard representation and Phase 10 temporal retrieval.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            hazard/
                __init__.py

The package exposes three stable public layers.

``hazard_embeddings``
    Canonical hazard vocabulary, stable hazard identities, embedding lookup
    contracts, and graph-to-node embedding broadcast utilities.

``hazard_query_encoder``
    Metadata-preserving hazard-query context and encoding contracts.

``cross_attention``
    The complete Phase 10 hazard-to-temporal-memory package:

        UrbanMemory.sequence_encoding
            + HazardQueryEncoding
            -> explicit node alignment
            -> multihead temporal retrieval
            -> optional separate output fusion
            -> completed-run diagnostics

Dependency order
----------------
The import order is intentional:

    hazard_embeddings
        -> hazard_query_encoder
        -> cross_attention

``hazard_query_encoder`` depends on the stable hazard-embedding contracts, and
the cross-attention package consumes both earlier layers.

Namespace collision policy
--------------------------
The child cross-attention package publicly exposes a namespace named
``cross_attention`` for its facade submodule. At this parent package level,
``hazard.cross_attention`` must instead denote the complete cross-attention
package. Therefore the parent does not flatten that one child namespace.

The facade submodule remains available without ambiguity as:

    hazard.cross_attention.cross_attention

All other declared child exports are flattened unchanged.

Private boundary
----------------
Only names declared by the three public modules' ``__all__`` contracts are
re-exported, subject to the single namespace rule above. The empty
``scenario_encoder`` placeholder is not public. Private helpers and the
cross-attention ``_provenance`` module remain private.

Interpretation
--------------
Hazard embeddings, hazard queries, temporal attention weights, retrieved
context, and fused memory are model-internal representations. They are not
causal attribution, calibrated uncertainty, or direct importance scores for
raw urban variables.
"""


# =============================================================================
# Public submodule namespaces
# =============================================================================
from __future__ import annotations

from importlib import import_module

from . import hazard_embeddings as hazard_embeddings
from . import hazard_query_encoder as hazard_query_encoder

# =============================================================================
# Hazard embedding and vocabulary contracts
# =============================================================================
from .hazard_embeddings import (
    CANONICAL_HAZARD_DISPLAY_NAMES,
    CANONICAL_HAZARD_STABLE_IDS,
    DEFAULT_HAZARD_EMBEDDING_VOCABULARY_NAME,
    DEFAULT_RUNTIME_HAZARD_EMBEDDING_VOCABULARY,
    FIXED_HAZARD_EMBEDDING_ARTIFACT_SCHEMA_VERSION,
    FixedHazardEmbeddingArtifact,
    HAZARD_EMBEDDING_ARCHITECTURE_SCHEMA_VERSION,
    HAZARD_EMBEDDING_VOCABULARY_SCHEMA_VERSION,
    HAZARD_ID_ALL_HAZARD,
    HAZARD_ID_CIVIL_SECURITY_EVENT,
    HAZARD_ID_FLOOD,
    HAZARD_ID_FREEZING_RAIN,
    HAZARD_ID_HEAT,
    HAZARD_ID_OUTAGE,
    HAZARD_ID_PLUVIAL_FLOOD,
    HAZARD_ID_RIVERINE_FLOOD,
    HAZARD_ID_ROAD_DISRUPTION,
    HAZARD_ID_SNOWSTORM,
    HAZARD_ID_UNKNOWN,
    HAZARD_ID_WINTER_STORM,
    HazardEmbeddingInitialization,
    HazardEmbeddingLayer,
    HazardEmbeddingLookup,
    HazardEmbeddingMode,
    HazardEmbeddingVocabulary,
    HazardIndexBatch,
    HazardVocabularyEntry,
    NodeAlignedHazardEmbeddingLookup,
    UNKNOWN_HAZARD_NAME,
    UnknownHazardPolicy,
    broadcast_graph_embeddings_to_nodes,
    build_hazard_embedding_vocabulary,
)

# =============================================================================
# Hazard query encoding contracts
# =============================================================================
from .hazard_query_encoder import (
    CyclicalMonthEncoder,
    ForecastHorizonEncoder,
    HAZARD_QUERY_ENCODER_SCHEMA_VERSION,
    HAZARD_QUERY_ENCODING_SCHEMA_VERSION,
    HazardEmbeddingResult,
    HazardQueryContext,
    HazardQueryEncoder,
    HazardQueryEncoding,
    HazardQueryTensorScope,
    ScopedHazardQueryTensor,
)

# =============================================================================
# Phase 10 cross-attention public contracts
# =============================================================================
# from .cross_attention import (
#     schemas,
#     projections,
#     masking,
#     normalization,
#     multihead,
#     output_fusion,
#     diagnostics,
#     HAZARD_CROSS_ATTENTION_SCHEMAS_VERSION,
#     HAZARD_CROSS_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION,
#     HAZARD_CROSS_ATTENTION_RUN_SCHEMA_VERSION,
#     HAZARD_MEMORY_FUSION_EXECUTION_METADATA_SCHEMA_VERSION,
#     HAZARD_MEMORY_FUSION_RUN_SCHEMA_VERSION,
#     HAZARD_CROSS_ATTENTION_WEIGHT_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_QUERY_CARDINALITY_POLICY,
#     HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY,
#     HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY,
#     HAZARD_CROSS_ATTENTION_PROJECTION_POLICY,
#     HAZARD_CROSS_ATTENTION_SCORE_FAMILY,
#     HAZARD_CROSS_ATTENTION_PADDING_POLICY,
#     HAZARD_CROSS_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY,
#     HAZARD_CROSS_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY,
#     HAZARD_CROSS_ATTENTION_ALL_ZERO_BATCH_POLICY,
#     HAZARD_CROSS_ATTENTION_PUBLIC_OUTPUT_POLICY,
#     HAZARD_CROSS_ATTENTION_SOURCE_IDENTITY_POLICY,
#     HAZARD_MEMORY_FUSION_STAGE_POLICY,
#     HAZARD_MEMORY_FUSION_INITIAL_IMPLEMENTATION_POLICY,
#     HAZARD_MEMORY_FUSION_PUBLIC_OUTPUT_POLICY,
#     HazardMemoryFusionConfig,
#     HazardCrossAttentionExecutionPath,
#     CANONICAL_HAZARD_CROSS_ATTENTION_EXECUTION_PATHS,
#     HazardMemoryFusionExecutionPath,
#     CANONICAL_HAZARD_MEMORY_FUSION_EXECUTION_PATHS,
#     HazardCrossAttentionExecutionMetadata,
#     HazardCrossAttentionRun,
#     HazardMemoryFusionExecutionMetadata,
#     HazardMemoryFusionRun,
#     HazardCrossAttentionMetadata,
#     HazardCrossAttentionResult,
#     TemporalCrossAttentionRun,
#     HazardFusionMetadata,
#     HazardFusionResult,
#     HAZARD_CROSS_ATTENTION_PROJECTIONS_IMPLEMENTATION_VERSION,
#     HAZARD_CROSS_ATTENTION_QUERY_INPUT_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_SEQUENCE_INPUT_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_PROJECTED_QUERY_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_PROJECTED_KEY_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_PROJECTED_VALUE_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_PER_HEAD_CONTEXT_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_CONCATENATED_CONTEXT_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_OUTPUT_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_QUERY_PROJECTION_EQUATION,
#     HAZARD_CROSS_ATTENTION_KEY_PROJECTION_EQUATION,
#     HAZARD_CROSS_ATTENTION_VALUE_PROJECTION_EQUATION,
#     HAZARD_CROSS_ATTENTION_OUTPUT_PROJECTION_EQUATION,
#     HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER,
#     HAZARD_CROSS_ATTENTION_PROJECTION_INITIALIZATION_POLICY,
#     HAZARD_CROSS_ATTENTION_PROJECTION_BIAS_POLICY,
#     HAZARD_CROSS_ATTENTION_PROJECTION_NODE_MIXING_POLICY,
#     HAZARD_CROSS_ATTENTION_PROJECTION_TEMPORAL_MIXING_POLICY,
#     HAZARD_CROSS_ATTENTION_PROJECTION_SUPPORTED_DTYPES,
#     HAZARD_CROSS_ATTENTION_PROJECTIONS_SCIENTIFIC_INTERPRETATION,
#     ProjectedHazardQuery,
#     ProjectedTemporalKeys,
#     ProjectedTemporalValues,
#     PerHeadRetrievedContext,
#     ConcatenatedRetrievedContext,
#     HazardCrossAttentionProjectedInputs,
#     validate_hazard_query_projection_input,
#     validate_temporal_projection_input,
#     validate_projection_source_alignment,
#     reshape_projected_query_heads,
#     reshape_projected_temporal_heads,
#     concatenate_projected_value_heads,
#     validate_projected_query_heads,
#     validate_projected_temporal_heads,
#     validate_concatenated_value_heads,
#     validate_projected_retrieval_output,
#     HazardCrossAttentionProjections,
#     CrossAttentionProjections,
#     HazardMemoryCrossAttentionProjections,
#     build_hazard_cross_attention_projections,
#     build_cross_attention_projections,
#     is_hazard_cross_attention_projections,
#     project_hazard_cross_attention_inputs,
#     project_cross_attention_inputs,
#     project_hazard_cross_attention_output,
#     project_cross_attention_output,
#     reshape_query_heads,
#     reshape_temporal_heads,
#     concatenate_value_heads,
#     HAZARD_CROSS_ATTENTION_MASKING_IMPLEMENTATION_VERSION,
#     HAZARD_CROSS_ATTENTION_NODE_QUERY_IDENTITY_POLICY,
#     HAZARD_CROSS_ATTENTION_TEMPORAL_MASK_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_TEMPORAL_MASK_POLARITY,
#     HAZARD_CROSS_ATTENTION_HISTORY_LENGTH_POLICY,
#     HAZARD_CROSS_ATTENTION_PROJECTED_MASK_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY,
#     HAZARD_CROSS_ATTENTION_ZERO_HISTORY_ROW_POLICY,
#     HAZARD_CROSS_ATTENTION_MASKING_GRADIENT_POLICY,
#     HAZARD_CROSS_ATTENTION_MASKING_MUTATION_POLICY,
#     HAZARD_CROSS_ATTENTION_MASKING_SUPPORTED_DTYPES,
#     HAZARD_CROSS_ATTENTION_MASKING_SCIENTIFIC_INTERPRETATION,
#     AlignedHazardQuery,
#     TemporalValidityMask,
#     TemporalHistoryLengths,
#     TemporalNodeIndices,
#     TemporalHistoryPartition,
#     MaskedProjectedTemporalStates,
#     HazardCrossAttentionMaskingInputs,
#     resolve_hazard_query_alignment_scope,
#     validate_aligned_node_hazard_query,
#     align_hazard_query_to_nodes,
#     hazard_query_node_alignment_fingerprint,
#     validate_temporal_validity_mask,
#     extract_temporal_validity_mask,
#     temporal_history_lengths,
#     temporal_history_partition,
#     temporal_zero_history_mask,
#     batch_has_temporal_history,
#     batch_is_all_zero_history,
#     expand_temporal_validity_mask,
#     validate_projected_temporal_state,
#     mask_projected_temporal_state,
#     mask_projected_keys_and_values,
#     maximum_projected_padding_magnitude,
#     validate_projected_padding_is_zero,
#     validate_node_aligned_floating_output,
#     zero_zero_history_rows,
#     maximum_zero_history_row_magnitude,
#     validate_zero_history_rows_are_zero,
#     prepare_hazard_cross_attention_masking_inputs,
#     resolve_query_alignment_scope,
#     align_query_to_nodes,
#     validate_node_hazard_query,
#     query_alignment_fingerprint,
#     extract_history_mask,
#     history_lengths_from_mask,
#     partition_temporal_history,
#     zero_history_mask,
#     expand_history_mask,
#     mask_projected_padding,
#     mask_projected_key_values,
#     zero_empty_history_rows,
#     prepare_cross_attention_masking_inputs,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_IMPLEMENTATION_VERSION,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_AXIS_ORDER,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_MASK_POLARITY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_REUSE_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_FINITE_INPUT_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_NONEMPTY_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_PADDING_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_ZERO_HISTORY_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_GRADIENT_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_PARAMETER_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_HEAD_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_SHAPE_POLICY,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_SCIENTIFIC_INTERPRETATION,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_SUPPORTED_DTYPES,
#     DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE,
#     DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE,
#     HazardCrossAttentionTemporalMask,
#     validate_hazard_cross_attention_normalization_inputs,
#     validate_hazard_cross_attention_zero_history_policy,
#     validate_hazard_cross_attention_weights,
#     hazard_cross_attention_masked_softmax,
#     hazard_cross_attention_weight_row_mass,
#     maximum_hazard_cross_attention_padding_mass,
#     maximum_hazard_cross_attention_row_normalization_error,
#     HazardCrossAttentionNormalizer,
#     CrossAttentionNormalizer,
#     HazardTemporalRetrievalNormalizer,
#     build_hazard_cross_attention_normalizer,
#     build_cross_attention_normalizer,
#     is_hazard_cross_attention_normalizer,
#     normalize_hazard_cross_attention_scores,
#     normalize_cross_attention_scores,
#     masked_hazard_cross_attention_softmax,
#     validate_retrieval_weights,
#     retrieval_weight_row_mass,
#     maximum_invalid_retrieval_mass,
#     maximum_retrieval_row_normalization_error,
#     HAZARD_CROSS_ATTENTION_MULTIHEAD_IMPLEMENTATION_VERSION,
#     HAZARD_CROSS_ATTENTION_KERNEL_INPUT_POLICY,
#     HAZARD_CROSS_ATTENTION_KERNEL_OUTPUT_POLICY,
#     HAZARD_CROSS_ATTENTION_KERNEL_PIPELINE,
#     HAZARD_CROSS_ATTENTION_SCORE_EQUATION,
#     HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY,
#     HAZARD_CROSS_ATTENTION_VALUE_AGGREGATION_EQUATION,
#     HAZARD_CROSS_ATTENTION_NORMALIZATION_POLICY,
#     HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY,
#     HAZARD_CROSS_ATTENTION_ALL_ZERO_DIRECT_KERNEL_POLICY,
#     HAZARD_CROSS_ATTENTION_ALL_ZERO_FACADE_POLICY,
#     HAZARD_CROSS_ATTENTION_DROPOUT_POLICY,
#     HAZARD_CROSS_ATTENTION_NODE_MIXING_POLICY,
#     HAZARD_CROSS_ATTENTION_TEMPORAL_MIXING_POLICY,
#     HAZARD_CROSS_ATTENTION_MULTIHEAD_SUPPORTED_DTYPES,
#     HAZARD_CROSS_ATTENTION_MULTIHEAD_SCIENTIFIC_INTERPRETATION,
#     HazardCrossAttentionScores,
#     HazardCrossAttentionWeights,
#     PerHeadHazardRetrievedContext,
#     HazardRetrievedContext,
#     HazardCrossAttentionKernelOutput,
#     HazardCrossAttentionProjectedState,
#     validate_projected_query_key_alignment,
#     hazard_cross_attention_score_scale,
#     scaled_hazard_query_key_scores,
#     scaled_dot_product_hazard_scores,
#     validate_attention_weight_value_alignment,
#     aggregate_hazard_cross_attention_values,
#     aggregate_projected_hazard_values,
#     validate_hazard_cross_attention_kernel_inputs,
#     validate_hazard_cross_attention_kernel_output,
#     HazardCrossAttentionMultiheadKernel,
#     MultiheadHazardCrossAttention,
#     HazardCrossAttentionKernel,
#     TemporalHazardCrossAttentionKernel,
#     build_hazard_cross_attention_multihead_kernel,
#     build_multihead_hazard_cross_attention,
#     build_hazard_cross_attention_kernel,
#     is_hazard_cross_attention_multihead_kernel,
#     run_hazard_cross_attention_multihead_kernel,
#     run_multihead_hazard_cross_attention,
#     run_hazard_cross_attention_kernel,
#     HAZARD_CROSS_ATTENTION_IMPLEMENTATION_VERSION,
#     HAZARD_CROSS_ATTENTION_COMPONENT_NAME,
#     HAZARD_CROSS_ATTENTION_COMPONENT_KIND,
#     HAZARD_CROSS_ATTENTION_EXECUTION_PIPELINE,
#     HAZARD_CROSS_ATTENTION_PUBLIC_FORWARD_POLICY,
#     HAZARD_CROSS_ATTENTION_RICH_RUN_POLICY,
#     HAZARD_CROSS_ATTENTION_EXECUTION_COUNT_POLICY,
#     HAZARD_CROSS_ATTENTION_SOURCE_SEQUENCE_POLICY,
#     HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY,
#     HAZARD_CROSS_ATTENTION_QUERY_ALIGNMENT_POLICY,
#     HAZARD_CROSS_ATTENTION_SNAPSHOT_POLICY,
#     HAZARD_CROSS_ATTENTION_STANDARD_PATH_POLICY,
#     HAZARD_CROSS_ATTENTION_ALL_ZERO_PATH_POLICY,
#     HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY,
#     HAZARD_CROSS_ATTENTION_TRAINING_STATE_POLICY,
#     HAZARD_CROSS_ATTENTION_PARAMETER_POLICY,
#     HAZARD_CROSS_ATTENTION_FUSION_POLICY,
#     HAZARD_CROSS_ATTENTION_SCIENTIFIC_INTERPRETATION,
#     HazardCrossAttentionConfig,
#     HazardCrossAttentionParameterSnapshot,
#     HazardCrossAttentionOutput,
#     build_hazard_cross_attention_execution_metadata,
#     HazardCrossAttention,
#     HazardTemporalCrossAttention,
#     HazardMemoryCrossAttention,
#     TemporalHazardMemoryRetriever,
#     build_hazard_cross_attention,
#     build_hazard_temporal_cross_attention,
#     build_hazard_memory_cross_attention,
#     is_hazard_cross_attention,
#     retrieve_hazard_conditioned_temporal_memory,
#     retrieve_hazard_conditioned_temporal_memory_with_run,
#     run_hazard_cross_attention,
#     run_hazard_cross_attention_with_run,
#     HAZARD_MEMORY_FUSION_IMPLEMENTATION_VERSION,
#     HAZARD_MEMORY_FUSION_COMPONENT_NAME,
#     HAZARD_MEMORY_FUSION_COMPONENT_KIND,
#     HAZARD_MEMORY_FUSION_EXECUTION_PIPELINE,
#     HAZARD_MEMORY_FUSION_PUBLIC_FORWARD_POLICY,
#     HAZARD_MEMORY_FUSION_RICH_RUN_POLICY,
#     HAZARD_MEMORY_FUSION_INITIAL_POLICY_SET,
#     HAZARD_MEMORY_FUSION_RETRIEVED_ONLY_POLICY,
#     HAZARD_MEMORY_FUSION_PROJECTED_SUM_POLICY,
#     HAZARD_MEMORY_FUSION_QUERY_PROJECTION_POLICY,
#     HAZARD_MEMORY_FUSION_PARAMETER_POLICY,
#     HAZARD_MEMORY_FUSION_SOURCE_POLICY,
#     HAZARD_MEMORY_FUSION_GENERIC_POOLING_POLICY,
#     HAZARD_MEMORY_FUSION_CURRENT_NODE_POLICY,
#     HAZARD_MEMORY_FUSION_DROPOUT_POLICY,
#     HAZARD_MEMORY_FUSION_COMPONENT_RETENTION_POLICY,
#     HAZARD_MEMORY_FUSION_ZERO_HISTORY_POLICY,
#     HAZARD_MEMORY_FUSION_SNAPSHOT_POLICY,
#     HAZARD_MEMORY_FUSION_EXECUTION_COUNT_POLICY,
#     HAZARD_MEMORY_FUSION_TRAINING_STATE_POLICY,
#     HAZARD_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION,
#     HAZARD_MEMORY_FUSION_SUPPORTED_DTYPES,
#     HazardMemoryFusionParameterSnapshot,
#     HazardMemoryFusionOutput,
#     validate_projected_hazard_query,
#     validate_projected_sum_inputs,
#     projected_sum_hazard_memory,
#     build_hazard_memory_fusion_execution_metadata,
#     HazardMemoryFusion,
#     HazardQueriedMemoryFusion,
#     PostRetrievalHazardFusion,
#     HazardRetrievalOutputFusion,
#     build_hazard_memory_fusion,
#     build_hazard_queried_memory_fusion,
#     build_post_retrieval_hazard_fusion,
#     is_hazard_memory_fusion,
#     fuse_hazard_queried_memory,
#     fuse_hazard_queried_memory_with_run,
#     run_hazard_memory_fusion,
#     run_hazard_memory_fusion_with_run,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION,
#     HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION,
#     HAZARD_CONDITIONED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
#     HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_TENSOR_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCORE_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_GENERIC_POOLING_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ZERO_HISTORY_POLICY,
#     HAZARD_MEMORY_FUSION_DIAGNOSTICS_DELTA_POLICY,
#     HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPONENT_POLICY,
#     HAZARD_MEMORY_FUSION_DIAGNOSTICS_RETRIEVED_ONLY_POLICY,
#     HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
#     HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION,
#     HazardCrossAttentionDiagnostics,
#     HazardCrossAttentionDiagnosticReport,
#     HazardMemoryFusionDiagnostics,
#     HazardMemoryFusionDiagnosticReport,
#     HazardConditionedMemoryDiagnostics,
#     HazardConditionedMemoryDiagnosticReport,
#     validate_hazard_cross_attention_diagnostics_compatibility,
#     validate_hazard_memory_fusion_diagnostics_compatibility,
#     validate_hazard_conditioned_memory_diagnostics_compatibility,
#     validate_retrieval_diagnostics_compatibility,
#     validate_fusion_diagnostics_compatibility,
#     validate_diagnostics_compatibility,
#     compute_hazard_cross_attention_diagnostics,
#     compute_hazard_memory_fusion_diagnostics,
#     compute_hazard_conditioned_memory_diagnostics,
#     collect_hazard_cross_attention_diagnostics,
#     diagnose_hazard_cross_attention,
#     diagnose_hazard_cross_attention_run,
#     collect_hazard_memory_fusion_diagnostics,
#     diagnose_hazard_memory_fusion,
#     diagnose_hazard_memory_fusion_run,
#     collect_hazard_conditioned_memory_diagnostics,
#     diagnose_hazard_conditioned_memory,
# )
# =============================================================================
# Public API
# =============================================================================

__all__ = (
    "hazard_embeddings",
    "hazard_query_encoder",
    "cross_attention",

    # Hazard embedding and vocabulary contracts
    "CANONICAL_HAZARD_DISPLAY_NAMES",
    "CANONICAL_HAZARD_STABLE_IDS",
    "DEFAULT_HAZARD_EMBEDDING_VOCABULARY_NAME",
    "DEFAULT_RUNTIME_HAZARD_EMBEDDING_VOCABULARY",
    "FIXED_HAZARD_EMBEDDING_ARTIFACT_SCHEMA_VERSION",
    "FixedHazardEmbeddingArtifact",
    "HAZARD_EMBEDDING_ARCHITECTURE_SCHEMA_VERSION",
    "HAZARD_EMBEDDING_VOCABULARY_SCHEMA_VERSION",
    "HAZARD_ID_ALL_HAZARD",
    "HAZARD_ID_CIVIL_SECURITY_EVENT",
    "HAZARD_ID_FLOOD",
    "HAZARD_ID_FREEZING_RAIN",
    "HAZARD_ID_HEAT",
    "HAZARD_ID_OUTAGE",
    "HAZARD_ID_PLUVIAL_FLOOD",
    "HAZARD_ID_RIVERINE_FLOOD",
    "HAZARD_ID_ROAD_DISRUPTION",
    "HAZARD_ID_SNOWSTORM",
    "HAZARD_ID_UNKNOWN",
    "HAZARD_ID_WINTER_STORM",
    "HazardEmbeddingInitialization",
    "HazardEmbeddingLayer",
    "HazardEmbeddingLookup",
    "HazardEmbeddingMode",
    "HazardEmbeddingVocabulary",
    "HazardIndexBatch",
    "HazardVocabularyEntry",
    "NodeAlignedHazardEmbeddingLookup",
    "UNKNOWN_HAZARD_NAME",
    "UnknownHazardPolicy",
    "broadcast_graph_embeddings_to_nodes",
    "build_hazard_embedding_vocabulary",

    # Hazard query encoding contracts
    "CyclicalMonthEncoder",
    "ForecastHorizonEncoder",
    "HAZARD_QUERY_ENCODER_SCHEMA_VERSION",
    "HAZARD_QUERY_ENCODING_SCHEMA_VERSION",
    "HazardEmbeddingResult",
    "HazardQueryContext",
    "HazardQueryEncoder",
    "HazardQueryEncoding",
    "HazardQueryTensorScope",
    "ScopedHazardQueryTensor",

    # Phase 10 cross-attention public contracts
    "schemas",
    "projections",
    "masking",
    "normalization",
    "multihead",
    "output_fusion",
    "diagnostics",
    "HAZARD_CROSS_ATTENTION_SCHEMAS_VERSION",
    "HAZARD_CROSS_ATTENTION_EXECUTION_METADATA_SCHEMA_VERSION",
    "HAZARD_CROSS_ATTENTION_RUN_SCHEMA_VERSION",
    "HAZARD_MEMORY_FUSION_EXECUTION_METADATA_SCHEMA_VERSION",
    "HAZARD_MEMORY_FUSION_RUN_SCHEMA_VERSION",
    "HAZARD_CROSS_ATTENTION_WEIGHT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_QUERY_CARDINALITY_POLICY",
    "HAZARD_CROSS_ATTENTION_KEY_SOURCE_POLICY",
    "HAZARD_CROSS_ATTENTION_VALUE_SOURCE_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_POLICY",
    "HAZARD_CROSS_ATTENTION_SCORE_FAMILY",
    "HAZARD_CROSS_ATTENTION_PADDING_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_WEIGHT_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_OUTPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_ALL_ZERO_BATCH_POLICY",
    "HAZARD_CROSS_ATTENTION_PUBLIC_OUTPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_SOURCE_IDENTITY_POLICY",
    "HAZARD_MEMORY_FUSION_STAGE_POLICY",
    "HAZARD_MEMORY_FUSION_INITIAL_IMPLEMENTATION_POLICY",
    "HAZARD_MEMORY_FUSION_PUBLIC_OUTPUT_POLICY",
    "HazardMemoryFusionConfig",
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
    "HAZARD_CROSS_ATTENTION_PROJECTIONS_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_QUERY_INPUT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_SEQUENCE_INPUT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTED_QUERY_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTED_KEY_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTED_VALUE_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PER_HEAD_CONTEXT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_CONCATENATED_CONTEXT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_OUTPUT_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_QUERY_PROJECTION_EQUATION",
    "HAZARD_CROSS_ATTENTION_KEY_PROJECTION_EQUATION",
    "HAZARD_CROSS_ATTENTION_VALUE_PROJECTION_EQUATION",
    "HAZARD_CROSS_ATTENTION_OUTPUT_PROJECTION_EQUATION",
    "HAZARD_CROSS_ATTENTION_HEAD_CONCAT_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTION_INITIALIZATION_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_BIAS_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_NODE_MIXING_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_TEMPORAL_MIXING_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTION_SUPPORTED_DTYPES",
    "HAZARD_CROSS_ATTENTION_PROJECTIONS_SCIENTIFIC_INTERPRETATION",
    "ProjectedHazardQuery",
    "ProjectedTemporalKeys",
    "ProjectedTemporalValues",
    "PerHeadRetrievedContext",
    "ConcatenatedRetrievedContext",
    "HazardCrossAttentionProjectedInputs",
    "validate_hazard_query_projection_input",
    "validate_temporal_projection_input",
    "validate_projection_source_alignment",
    "reshape_projected_query_heads",
    "reshape_projected_temporal_heads",
    "concatenate_projected_value_heads",
    "validate_projected_query_heads",
    "validate_projected_temporal_heads",
    "validate_concatenated_value_heads",
    "validate_projected_retrieval_output",
    "HazardCrossAttentionProjections",
    "CrossAttentionProjections",
    "HazardMemoryCrossAttentionProjections",
    "build_hazard_cross_attention_projections",
    "build_cross_attention_projections",
    "is_hazard_cross_attention_projections",
    "project_hazard_cross_attention_inputs",
    "project_cross_attention_inputs",
    "project_hazard_cross_attention_output",
    "project_cross_attention_output",
    "reshape_query_heads",
    "reshape_temporal_heads",
    "concatenate_value_heads",
    "HAZARD_CROSS_ATTENTION_MASKING_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_NODE_QUERY_IDENTITY_POLICY",
    "HAZARD_CROSS_ATTENTION_TEMPORAL_MASK_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_TEMPORAL_MASK_POLARITY",
    "HAZARD_CROSS_ATTENTION_HISTORY_LENGTH_POLICY",
    "HAZARD_CROSS_ATTENTION_PROJECTED_MASK_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_PROJECTED_PADDING_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_ROW_POLICY",
    "HAZARD_CROSS_ATTENTION_MASKING_GRADIENT_POLICY",
    "HAZARD_CROSS_ATTENTION_MASKING_MUTATION_POLICY",
    "HAZARD_CROSS_ATTENTION_MASKING_SUPPORTED_DTYPES",
    "HAZARD_CROSS_ATTENTION_MASKING_SCIENTIFIC_INTERPRETATION",
    "AlignedHazardQuery",
    "TemporalValidityMask",
    "TemporalHistoryLengths",
    "TemporalNodeIndices",
    "TemporalHistoryPartition",
    "MaskedProjectedTemporalStates",
    "HazardCrossAttentionMaskingInputs",
    "resolve_hazard_query_alignment_scope",
    "validate_aligned_node_hazard_query",
    "align_hazard_query_to_nodes",
    "hazard_query_node_alignment_fingerprint",
    "validate_temporal_validity_mask",
    "extract_temporal_validity_mask",
    "temporal_history_lengths",
    "temporal_history_partition",
    "temporal_zero_history_mask",
    "batch_has_temporal_history",
    "batch_is_all_zero_history",
    "expand_temporal_validity_mask",
    "validate_projected_temporal_state",
    "mask_projected_temporal_state",
    "mask_projected_keys_and_values",
    "maximum_projected_padding_magnitude",
    "validate_projected_padding_is_zero",
    "validate_node_aligned_floating_output",
    "zero_zero_history_rows",
    "maximum_zero_history_row_magnitude",
    "validate_zero_history_rows_are_zero",
    "prepare_hazard_cross_attention_masking_inputs",
    "resolve_query_alignment_scope",
    "align_query_to_nodes",
    "validate_node_hazard_query",
    "query_alignment_fingerprint",
    "extract_history_mask",
    "history_lengths_from_mask",
    "partition_temporal_history",
    "zero_history_mask",
    "expand_history_mask",
    "mask_projected_padding",
    "mask_projected_key_values",
    "zero_empty_history_rows",
    "prepare_cross_attention_masking_inputs",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_AXIS_ORDER",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_MASK_POLARITY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_REUSE_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_FINITE_INPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_NONEMPTY_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_PADDING_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_ZERO_HISTORY_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_GRADIENT_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_PARAMETER_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_HEAD_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_SHAPE_POLICY",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_SCIENTIFIC_INTERPRETATION",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_SUPPORTED_DTYPES",
    "DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_ABSOLUTE_TOLERANCE",
    "DEFAULT_HAZARD_CROSS_ATTENTION_WEIGHT_RELATIVE_TOLERANCE",
    "HazardCrossAttentionTemporalMask",
    "validate_hazard_cross_attention_normalization_inputs",
    "validate_hazard_cross_attention_zero_history_policy",
    "validate_hazard_cross_attention_weights",
    "hazard_cross_attention_masked_softmax",
    "hazard_cross_attention_weight_row_mass",
    "maximum_hazard_cross_attention_padding_mass",
    "maximum_hazard_cross_attention_row_normalization_error",
    "HazardCrossAttentionNormalizer",
    "CrossAttentionNormalizer",
    "HazardTemporalRetrievalNormalizer",
    "build_hazard_cross_attention_normalizer",
    "build_cross_attention_normalizer",
    "is_hazard_cross_attention_normalizer",
    "normalize_hazard_cross_attention_scores",
    "normalize_cross_attention_scores",
    "masked_hazard_cross_attention_softmax",
    "validate_retrieval_weights",
    "retrieval_weight_row_mass",
    "maximum_invalid_retrieval_mass",
    "maximum_retrieval_row_normalization_error",
    "HAZARD_CROSS_ATTENTION_MULTIHEAD_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_KERNEL_INPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_KERNEL_OUTPUT_POLICY",
    "HAZARD_CROSS_ATTENTION_KERNEL_PIPELINE",
    "HAZARD_CROSS_ATTENTION_SCORE_EQUATION",
    "HAZARD_CROSS_ATTENTION_SCORE_SCALE_POLICY",
    "HAZARD_CROSS_ATTENTION_VALUE_AGGREGATION_EQUATION",
    "HAZARD_CROSS_ATTENTION_NORMALIZATION_POLICY",
    "HAZARD_CROSS_ATTENTION_HEAD_COMBINATION_POLICY",
    "HAZARD_CROSS_ATTENTION_ALL_ZERO_DIRECT_KERNEL_POLICY",
    "HAZARD_CROSS_ATTENTION_ALL_ZERO_FACADE_POLICY",
    "HAZARD_CROSS_ATTENTION_DROPOUT_POLICY",
    "HAZARD_CROSS_ATTENTION_NODE_MIXING_POLICY",
    "HAZARD_CROSS_ATTENTION_TEMPORAL_MIXING_POLICY",
    "HAZARD_CROSS_ATTENTION_MULTIHEAD_SUPPORTED_DTYPES",
    "HAZARD_CROSS_ATTENTION_MULTIHEAD_SCIENTIFIC_INTERPRETATION",
    "HazardCrossAttentionScores",
    "HazardCrossAttentionWeights",
    "PerHeadHazardRetrievedContext",
    "HazardRetrievedContext",
    "HazardCrossAttentionKernelOutput",
    "HazardCrossAttentionProjectedState",
    "validate_projected_query_key_alignment",
    "hazard_cross_attention_score_scale",
    "scaled_hazard_query_key_scores",
    "scaled_dot_product_hazard_scores",
    "validate_attention_weight_value_alignment",
    "aggregate_hazard_cross_attention_values",
    "aggregate_projected_hazard_values",
    "validate_hazard_cross_attention_kernel_inputs",
    "validate_hazard_cross_attention_kernel_output",
    "HazardCrossAttentionMultiheadKernel",
    "MultiheadHazardCrossAttention",
    "HazardCrossAttentionKernel",
    "TemporalHazardCrossAttentionKernel",
    "build_hazard_cross_attention_multihead_kernel",
    "build_multihead_hazard_cross_attention",
    "build_hazard_cross_attention_kernel",
    "is_hazard_cross_attention_multihead_kernel",
    "run_hazard_cross_attention_multihead_kernel",
    "run_multihead_hazard_cross_attention",
    "run_hazard_cross_attention_kernel",
    "HAZARD_CROSS_ATTENTION_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_COMPONENT_NAME",
    "HAZARD_CROSS_ATTENTION_COMPONENT_KIND",
    "HAZARD_CROSS_ATTENTION_EXECUTION_PIPELINE",
    "HAZARD_CROSS_ATTENTION_PUBLIC_FORWARD_POLICY",
    "HAZARD_CROSS_ATTENTION_RICH_RUN_POLICY",
    "HAZARD_CROSS_ATTENTION_EXECUTION_COUNT_POLICY",
    "HAZARD_CROSS_ATTENTION_SOURCE_SEQUENCE_POLICY",
    "HAZARD_CROSS_ATTENTION_GENERIC_POOLING_POLICY",
    "HAZARD_CROSS_ATTENTION_QUERY_ALIGNMENT_POLICY",
    "HAZARD_CROSS_ATTENTION_SNAPSHOT_POLICY",
    "HAZARD_CROSS_ATTENTION_STANDARD_PATH_POLICY",
    "HAZARD_CROSS_ATTENTION_ALL_ZERO_PATH_POLICY",
    "HAZARD_CROSS_ATTENTION_ZERO_HISTORY_POLICY",
    "HAZARD_CROSS_ATTENTION_TRAINING_STATE_POLICY",
    "HAZARD_CROSS_ATTENTION_PARAMETER_POLICY",
    "HAZARD_CROSS_ATTENTION_FUSION_POLICY",
    "HAZARD_CROSS_ATTENTION_SCIENTIFIC_INTERPRETATION",
    "HazardCrossAttentionConfig",
    "HazardCrossAttentionParameterSnapshot",
    "HazardCrossAttentionOutput",
    "build_hazard_cross_attention_execution_metadata",
    "HazardCrossAttention",
    "HazardTemporalCrossAttention",
    "HazardMemoryCrossAttention",
    "TemporalHazardMemoryRetriever",
    "build_hazard_cross_attention",
    "build_hazard_temporal_cross_attention",
    "build_hazard_memory_cross_attention",
    "is_hazard_cross_attention",
    "retrieve_hazard_conditioned_temporal_memory",
    "retrieve_hazard_conditioned_temporal_memory_with_run",
    "run_hazard_cross_attention",
    "run_hazard_cross_attention_with_run",
    "HAZARD_MEMORY_FUSION_IMPLEMENTATION_VERSION",
    "HAZARD_MEMORY_FUSION_COMPONENT_NAME",
    "HAZARD_MEMORY_FUSION_COMPONENT_KIND",
    "HAZARD_MEMORY_FUSION_EXECUTION_PIPELINE",
    "HAZARD_MEMORY_FUSION_PUBLIC_FORWARD_POLICY",
    "HAZARD_MEMORY_FUSION_RICH_RUN_POLICY",
    "HAZARD_MEMORY_FUSION_INITIAL_POLICY_SET",
    "HAZARD_MEMORY_FUSION_RETRIEVED_ONLY_POLICY",
    "HAZARD_MEMORY_FUSION_PROJECTED_SUM_POLICY",
    "HAZARD_MEMORY_FUSION_QUERY_PROJECTION_POLICY",
    "HAZARD_MEMORY_FUSION_PARAMETER_POLICY",
    "HAZARD_MEMORY_FUSION_SOURCE_POLICY",
    "HAZARD_MEMORY_FUSION_GENERIC_POOLING_POLICY",
    "HAZARD_MEMORY_FUSION_CURRENT_NODE_POLICY",
    "HAZARD_MEMORY_FUSION_DROPOUT_POLICY",
    "HAZARD_MEMORY_FUSION_COMPONENT_RETENTION_POLICY",
    "HAZARD_MEMORY_FUSION_ZERO_HISTORY_POLICY",
    "HAZARD_MEMORY_FUSION_SNAPSHOT_POLICY",
    "HAZARD_MEMORY_FUSION_EXECUTION_COUNT_POLICY",
    "HAZARD_MEMORY_FUSION_TRAINING_STATE_POLICY",
    "HAZARD_MEMORY_FUSION_SCIENTIFIC_INTERPRETATION",
    "HAZARD_MEMORY_FUSION_SUPPORTED_DTYPES",
    "HazardMemoryFusionParameterSnapshot",
    "HazardMemoryFusionOutput",
    "validate_projected_hazard_query",
    "validate_projected_sum_inputs",
    "projected_sum_hazard_memory",
    "build_hazard_memory_fusion_execution_metadata",
    "HazardMemoryFusion",
    "HazardQueriedMemoryFusion",
    "PostRetrievalHazardFusion",
    "HazardRetrievalOutputFusion",
    "build_hazard_memory_fusion",
    "build_hazard_queried_memory_fusion",
    "build_post_retrieval_hazard_fusion",
    "is_hazard_memory_fusion",
    "fuse_hazard_queried_memory",
    "fuse_hazard_queried_memory_with_run",
    "run_hazard_memory_fusion",
    "run_hazard_memory_fusion_with_run",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_IMPLEMENTATION_VERSION",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_CONDITIONED_MEMORY_DIAGNOSTICS_SCHEMA_VERSION",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPLETED_RUN_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_TENSOR_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_WEIGHT_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ENTROPY_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NORMALIZED_ENTROPY_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NEAR_ONE_HOT_THRESHOLD",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_NO_VALID_ROW_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCORE_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_PARAMETER_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_GENERIC_POOLING_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_ZERO_HISTORY_POLICY",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_DELTA_POLICY",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_COMPONENT_POLICY",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_RETRIEVED_ONLY_POLICY",
    "HAZARD_CROSS_ATTENTION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",
    "HAZARD_MEMORY_FUSION_DIAGNOSTICS_SCIENTIFIC_INTERPRETATION",
    "HazardCrossAttentionDiagnostics",
    "HazardCrossAttentionDiagnosticReport",
    "HazardMemoryFusionDiagnostics",
    "HazardMemoryFusionDiagnosticReport",
    "HazardConditionedMemoryDiagnostics",
    "HazardConditionedMemoryDiagnosticReport",
    "validate_hazard_cross_attention_diagnostics_compatibility",
    "validate_hazard_memory_fusion_diagnostics_compatibility",
    "validate_hazard_conditioned_memory_diagnostics_compatibility",
    "validate_retrieval_diagnostics_compatibility",
    "validate_fusion_diagnostics_compatibility",
    "validate_diagnostics_compatibility",
    "compute_hazard_cross_attention_diagnostics",
    "compute_hazard_memory_fusion_diagnostics",
    "compute_hazard_conditioned_memory_diagnostics",
    "collect_hazard_cross_attention_diagnostics",
    "diagnose_hazard_cross_attention",
    "diagnose_hazard_cross_attention_run",
    "collect_hazard_memory_fusion_diagnostics",
    "diagnose_hazard_memory_fusion",
    "diagnose_hazard_memory_fusion_run",
    "collect_hazard_conditioned_memory_diagnostics",
    "diagnose_hazard_conditioned_memory",
)

# =============================================================================
# Import-surface integrity checks
# =============================================================================

# _EXPECTED_HAZARD_EXPORTS = (
#     "hazard_embeddings",
#     "hazard_query_encoder",
#     "cross_attention",
#     *hazard_embeddings.__all__,
#     *hazard_query_encoder.__all__,
#     *(
#         name
#         for name in cross_attention.__all__
#         if name != "cross_attention"
#     ),
# )

# if __all__ != _EXPECTED_HAZARD_EXPORTS:
#     raise RuntimeError(
#         "hazard.__all__ does not match the resolved public submodule "
#         "surfaces."
#     )

# if len(__all__) != len(set(__all__)):
#     raise RuntimeError(
#         "The public hazard package surface contains duplicate names."
#     )

# for _public_name in __all__:
#     if not isinstance(_public_name, str) or not _public_name:
#         raise RuntimeError(
#             "Every public hazard export must be a non-empty string."
#         )

#     if _public_name.startswith("_"):
#         raise RuntimeError(
#             "The public hazard package surface cannot expose private names."
#         )

#     if _public_name not in globals():
#         raise RuntimeError(
#             "The public hazard package surface declares a missing symbol: "
#             f"{_public_name!r}."
#         )

# if cross_attention.cross_attention is cross_attention:
#     raise RuntimeError(
#         "The cross-attention facade submodule and complete package namespace "
#         "must remain distinguishable."
#     )

# del _public_name


# =============================================================================
# Lazy Phase 10 loading and import-surface integrity
# =============================================================================


_EAGER_HAZARD_EXPORTS = (
    "hazard_embeddings",
    "hazard_query_encoder",
    *hazard_embeddings.__all__,
    *hazard_query_encoder.__all__,
)

_CROSS_ATTENTION_EXPORT_START = (
    3
    + len(hazard_embeddings.__all__)
    + len(hazard_query_encoder.__all__)
)

_LAZY_CROSS_ATTENTION_EXPORTS = (
    __all__[_CROSS_ATTENTION_EXPORT_START:]
)

_EXPECTED_HAZARD_EXPORTS = __all__


def _load_cross_attention_package():
    """
    Load Phase 10 only when its namespace or one of its exports is requested.
    """

    package = globals().get(
        "cross_attention"
    )

    if (
        package is None
        or getattr(
            package,
            "__name__",
            None,
        )
        != f"{__name__}.cross_attention"
    ):
        package = import_module(
            f"{__name__}.cross_attention"
        )

    resolved_exports = tuple(
        name
        for name in package.__all__
        if name != "cross_attention"
    )

    if resolved_exports != (
        _LAZY_CROSS_ATTENTION_EXPORTS
    ):
        raise RuntimeError(
            "hazard.__all__ no longer matches the public "
            "cross-attention package surface."
        )

    globals()[
        "cross_attention"
    ] = package

    for public_name in resolved_exports:
        globals()[
            public_name
        ] = getattr(
            package,
            public_name,
        )

    if package.cross_attention is package:
        raise RuntimeError(
            "The cross-attention facade submodule and complete package "
            "namespace must remain distinguishable."
        )

    return package


def __getattr__(
    name: str,
):
    if (
        name == "cross_attention"
        or name in _LAZY_CROSS_ATTENTION_EXPORTS
    ):
        package = (
            _load_cross_attention_package()
        )

        if name == "cross_attention":
            return package

        return globals()[
            name
        ]

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | set(__all__)
    )


if __all__[:3] != (
    "hazard_embeddings",
    "hazard_query_encoder",
    "cross_attention",
):
    raise RuntimeError(
        "hazard.__all__ must begin with the three public namespaces."
    )

if __all__[3:_CROSS_ATTENTION_EXPORT_START] != (
    hazard_embeddings.__all__
    + hazard_query_encoder.__all__
):
    raise RuntimeError(
        "hazard.__all__ does not preserve the embedding and query "
        "export ordering."
    )

if len(__all__) != len(set(__all__)):
    raise RuntimeError(
        "The public hazard package surface contains duplicate names."
    )

for _public_name in __all__:
    if (
        not isinstance(
            _public_name,
            str,
        )
        or not _public_name
    ):
        raise RuntimeError(
            "Every public hazard export must be a non-empty string."
        )

    if _public_name.startswith("_"):
        raise RuntimeError(
            "The public hazard package surface cannot expose private names."
        )

for _public_name in _EAGER_HAZARD_EXPORTS:
    if _public_name not in globals():
        raise RuntimeError(
            "The eager hazard package surface declares a missing symbol: "
            f"{_public_name!r}."
        )

del _public_name