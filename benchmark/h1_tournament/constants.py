"""Frozen Paper-1 H1 experimental constants; v1 of this package."""
from pathlib import Path

SCHEMA = "h1-tournament-contract-v1"
CODE_VERSION = "4.0.0-dev"
STAGE04_RELATIVE = Path("data/ville_ai_unified_484_v0_ugnnv2/model_inputs/v2_pluvial_drainage_graph_v22_information_enriched_v1_1")
HAZARD = "pluvial_flood"
TARGET = "water_drainage_count"
HORIZON = "next_1_month"
N_GRAPHS = 53
N_TRACTS = 484
NDCG_K = 100
# Mature O3 lineage; graph 0 is context only.
TEMPORAL = {
    "train": tuple(range(1, 40)),
    "validation": tuple(range(40, 53)),
    "test": tuple(),
}
# Separate geographic-holdout experiment on pre-sealed-test calendar.
# Every region sees the same permissible graph months; geographical partitions differ.
SPATIAL_GRAPHS = tuple(range(1, 44))
SPATIAL_TEST_N = 121
SPATIAL_VALIDATION_N = 73
SPATIAL_SPLIT_SEED = 20261023
EXPECTED_LAST_UNSEALED = "2026-05"
FEATURE_REGIMES = {
    "conventional": "Original A3 311-safe features, rebuilt with partition-aware fitting",
    "enriched": "Causal current/history source features, with partition-aware fitting and masks",
    "enriched_relational": "Enriched features plus training-safe adjacency/flow summaries",
}
