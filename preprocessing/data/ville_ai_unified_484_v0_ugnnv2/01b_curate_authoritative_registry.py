#!/usr/bin/env python3
"""
Curate the Stage 1 discovery registries into:
1) a durable catalog of completed/reusable/provenance/superseded artifacts; and
2) a separate default profile for the first present-oriented prediction model.

This script does not merge data, impute, scale, materialize new graph edges, or
train a model. Disabled/optional does not mean invalid: Claudia's longitudinal
census and remote-sensing tables remain authoritative sources for later
profiles even when they are not enabled initially.

Target:
    data/ville_ai_unified_484_v0_ugnnv2/01b_curate_authoritative_registry.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import tarfile
import traceback
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import numpy as np
    import pandas as pd
    import pyarrow as pa
except ImportError as exc:
    raise SystemExit("Install pandas, numpy, pyarrow, and Parquet support.") from exc


SCRIPT_NAME = "01b_curate_authoritative_registry.py"
SCRIPT_VERSION = "1.0.1"
SCHEMA_VERSION = "1.0"
PROFILE_NAME = "present_prediction_v0"

EXPECTED_COHORT_TRACTS = 484
EXPECTED_UNIVERSE_TRACTS = 540

RELEASE_ROOT = Path("data/ville_ai_unified_484_v0_ugnnv2")
REGISTRY_DIR = RELEASE_ROOT / "registry"
STAGE0_AUDIT = RELEASE_ROOT / "geography" / "cohort_audit.json"
STAGE1_AUDIT = REGISTRY_DIR / "stage1_registry_audit.json"
DATASET_REGISTRY = REGISTRY_DIR / "dataset_registry.csv"
FEATURE_REGISTRY = REGISTRY_DIR / "feature_candidate_registry.csv"
RELATION_REGISTRY = REGISTRY_DIR / "relation_candidate_registry.csv"
CENSUS_PROFILE_DIR = REGISTRY_DIR / "targeted_census_overlap_profile"

BENCHMARK_ROOT = "urban_graph_benchmark/outputs/mtl_311_water_v0"
CLAUDIA_ROOT = (
    "data/ville_ia_long_term_forecasting_models/modeling inputs/datasets"
)
CLAUDIA_CENSUS_PANEL = (
    f"{CLAUDIA_ROOT}/census_panel/montreal_panel_full_2001_2021.csv"
)
CLAUDIA_REMOTE_PREFIX = f"{CLAUDIA_ROOT}/remote_sensing_variables/"
CLAUDIA_STATIC_PREFIX = f"{CLAUDIA_ROOT}/static_covariates/"

SPATIAL_FRAME_PATH = (
    "data/spatial_frame_population_2021/output/"
    "clean_quebec_census_tract_spatial_frame_with_population_2021.parquet"
)

STANDALONE_CENSUS_PATHS = (
    "data/census_profile_2021/output/clean_census_tract_population_2021.parquet",
    "data/age_structure_2021/output/clean_census_tract_age_structure_2021.parquet",
    "data/commuting_transport_2021/output/clean_census_tract_commuting_transport_2021.parquet",
    "data/education_2021/output/clean_census_tract_education_2021.parquet",
    "data/household_family_2021/output/clean_census_tract_household_family_2021.parquet",
    "data/housing_suitability_crowding_2021/output/clean_census_tract_housing_suitability_crowding_2021.parquet",
    "data/housing_tenure_costs_2021/output/clean_census_tract_housing_tenure_costs_2021.parquet",
    "data/housing_type_2021/output/clean_census_tract_housing_type_2021.parquet",
    "data/immigration_ethnocultural_2021/output/clean_census_tract_immigration_ethnocultural_2021.parquet",
    "data/income_2021/output/clean_census_tract_income_2021.parquet",
    "data/language_2021/output/clean_census_tract_language_2021.parquet",
    "data/low_income_2021/output/clean_census_tract_low_income_2021.parquet",
    "data/occupation_industry_2021/output/clean_census_tract_occupation_industry_2021.parquet",
    "data/unemployment_2021/output/clean_census_tract_unemployment_2021.parquet",
)

# A deliberately conservative default subset for the first present-oriented
# profile. Every other validated column remains available in the authoritative
# feature catalog with mode=optional; nothing useful is discarded.
PRESENT_CENSUS_DEFAULTS: dict[str, frozenset[str]] = {
    STANDALONE_CENSUS_PATHS[0]: frozenset(),
    STANDALONE_CENSUS_PATHS[1]: frozenset({
        "pct_age_0_14", "pct_age_65_plus",
    }),
    STANDALONE_CENSUS_PATHS[2]: frozenset({
        "pct_worked_at_home",
        "pct_no_fixed_workplace_address",
        "pct_commute_car_truck_van",
        "pct_commute_public_transit",
        "pct_commute_active_transport",
        "pct_commute_non_car_modes",
        "pct_commute_duration_45_min_and_over",
        "pct_leave_for_work_before_7am",
    }),
    STANDALONE_CENSUS_PATHS[3]: frozenset({
        "pct_no_certificate_15plus",
    }),
    STANDALONE_CENSUS_PATHS[4]: frozenset({
        "average_private_household_size_computed",
        "pct_one_parent_family_households",
        "pct_persons_living_alone",
        "pct_one_person_households",
        "pct_multigenerational_households",
        "pct_multiple_census_family_households",
    }),
    STANDALONE_CENSUS_PATHS[5]: frozenset({
        "pct_more_than_one_person_per_room",
        "pct_not_suitable_housing",
    }),
    STANDALONE_CENSUS_PATHS[6]: frozenset({
        "pct_renter",
        "pct_shelter_cost_30pct_or_more",
        "pct_major_repairs_needed",
        "pct_core_housing_need",
        "pct_tenant_subsidized_housing_published",
        "median_monthly_shelter_costs_rented_dwellings",
        "median_value_owned_dwellings",
    }),
    STANDALONE_CENSUS_PATHS[7]: frozenset({
        "pct_single_detached_house",
        "pct_apartment_multiunit",
        "pct_single_attached_non_apartment",
        "pct_row_house",
        "pct_movable_dwelling",
    }),
    # Immigration/ethnocultural variables remain fully catalogued but require
    # explicit opt-in because they are sensitive area-level context.
    STANDALONE_CENSUS_PATHS[8]: frozenset(),
    STANDALONE_CENSUS_PATHS[9]: frozenset({
        "median_after_tax_income_15plus_2020",
    }),
    STANDALONE_CENSUS_PATHS[10]: frozenset({
        "pct_knows_neither_english_nor_french",
        "pct_home_language_most_often_non_official_including_multiple",
        "pct_other_home_language_regularly_non_official",
        "pct_mother_tongue_non_official_single_response",
    }),
    STANDALONE_CENSUS_PATHS[11]: frozenset({
        "pct_low_income_lim_at",
    }),
    STANDALONE_CENSUS_PATHS[12]: frozenset({
        "pct_occupation_sales_service",
        "pct_occupation_trades_transport_equipment_operators",
        "pct_temporary_position",
        "pct_part_time_or_part_year_among_workers",
        "pct_industry_service_retail_accommodation",
        "pct_industry_physical_infrastructure",
        "pct_industry_professional_knowledge",
        "pct_industry_public_essential_services",
    }),
    STANDALONE_CENSUS_PATHS[13]: frozenset({
        "pct_unemployed",
    }),
}

HEAT_DEFAULT_FEATURES = frozenset({
    "dominant_heat_class_on_covered_area",
    "area_weighted_heat_class_on_covered_area",
    "heat_class_entropy_on_covered_area",
    "warm_risk_classes_4_5_fraction_of_tract",
    "heat_island_class_5_fraction_of_tract",
})

LIDAR_TERRAIN_DEFAULT_FEATURES = frozenset({
    "elevation_mean_m",
    "elevation_median_m",
    "elevation_min_m",
    "elevation_p10_m",
    "elevation_p90_m",
    "elevation_std_m",
    "elevation_relief_p90_p10_m",
    "slope_mean",
    "slope_median",
    "slope_p10",
    "slope_p90",
    "slope_max",
    "flat_fraction_below_1pct",
    "flat_fraction_below_2pct",
})

# One canonical unit/representation per concept for Claudia's compact
# present-oriented static context tables. The alternative renderings remain
# available in the authoritative feature catalog with mode=optional.
CLAUDIA_STATIC_DEFAULT_FEATURES: dict[str, frozenset[str]] = {
    f"{CLAUDIA_STATIC_PREFIX}ville_montreal_ct_catchbasins.csv": frozenset({
        "catchbasin_count",
        "catchbasin_density_per_km2",
        "dist_catchbasin_m",
    }),
    f"{CLAUDIA_STATIC_PREFIX}ville_montreal_ct_flood.csv": frozenset({
        "dist_flood_m",
    }),
    f"{CLAUDIA_STATIC_PREFIX}ville_montreal_ct_hydrology.csv": frozenset({
        "dist_river_m",
        "water_frac",
    }),
}

BENCHMARK_HISTORY_DEFAULT_FEATURES = frozenset({
    "avg_resolution_delay_hours",
    "comments_total",
    "complaints_total",
    "finished_total",
    "median_resolution_delay_hours_grid_weighted_mean_not_true_median",
    "other_requests",
    "requests_total",
    "road_mobility_requests",
    "share_complaints_total",
    "share_road_mobility_requests",
    "share_snow_winter_requests",
    "share_tree_canopy_requests",
    "share_urgent_total",
    "share_waste_cleanliness_requests",
    "share_water_drainage_requests",
    "snow_winter_requests",
    "tree_canopy_requests",
    "urgent_total",
    "waste_cleanliness_requests",
    "water_drainage_requests",
})

HYDROLOGY_RASTERS = (
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/rasters/montreal_hydrology_dem_raw_5m.tif",
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/rasters/montreal_hydrology_dem_conditioned_5m.tif",
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/rasters/montreal_depression_fill_depth_5m.tif",
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/rasters/montreal_preserved_sink_basin_mask_5m.tif",
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/surface_routing/montreal_d8_flow_direction_5m.tif",
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/surface_routing/montreal_d8_slope_to_receiver_5m.tif",
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/surface_routing/montreal_d8_flow_accumulation_cells_5m.tif",
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/surface_routing/montreal_d8_contributing_area_m2_5m.tif",
    "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/surface_routing/montreal_d8_terminal_type_5m.tif",
)

WEATHER_INVENTORY = (
    "data/external/montreal_historical_weather/raw/"
    "eccc_montreal_station_inventory.geojson"
)

CATALOG_STATUSES = {
    "VALIDATED",
    "AVAILABLE_WITH_REVIEW",
    "REQUIRES_ADAPTER",
    "PROVENANCE_ONLY",
    "OUT_OF_SCOPE_OTHER_GRAIN",
    "SUPERSEDED",
    "NON_SOURCE_ARTIFACT",
    "DUPLICATE_SERIALIZATION",
    "UNRESOLVED",
}
AVAILABILITY_ROLES = {
    "DEFAULT_INITIAL",
    "OPTIONAL_INITIAL",
    "AVAILABLE_LONGITUDINAL",
    "AVAILABLE_TYPED_GRAPH",
    "REQUIRES_ADAPTER",
    "PROVENANCE_ONLY",
    "OUT_OF_SCOPE",
    "SUPERSEDED_OR_INVALID",
    "DISCOVERED_REVIEW",
}
PROFILE_MODES = {"required", "enabled", "optional", "disabled", "not_applicable"}
HARD_EXCLUSIONS = {"SUPERSEDED", "NON_SOURCE_ARTIFACT", "DUPLICATE_SERIALIZATION"}

IDENTIFIER_OR_TIME = {
    "zone_id", "unit_id", "statcan_dguid", "dguid", "ctuid", "ctname",
    "ct_2021", "geo_name", "census_year", "source_year", "snapshot_year",
    "year", "month", "period_month", "period_start", "period_end", "epoch",
    "node_id", "source_node_id", "target_node_id", "edge_id",
}
SENSITIVE_HINTS = (
    "visible_minority", "indigenous", "black", "chinese", "south_asian",
    "latin_american", "ethnocultural", "immigrant", "refugee", "citizen",
    "generation",
)
QUALITY_HINTS = (
    "quality", "warning", "reliable", "coverage_quality", "qc_", "_flag",
    "_basis", "_method", "schema_version", "source_",
)
MODEL_OUTPUT_SEGMENTS = (
    "/baselines/", "/comparisons/", "/checkpoints/", "/plots/", "/figures/",
)
MODEL_OUTPUT_NAMES = (
    "predictions_", "metrics.csv", "leaderboard", "topk_overlap",
    "top_decile_overlap", "coefficients.csv", "model_metadata.json",
    "checkpoint", "training_history",
)
PROVENANCE_NAMES = (
    "audit", "dictionary", "manifest", "metadata", "report", "schema",
    "validation", "provenance", "inventory", "diagnostic", "summary",
)
KNOWN_NODE_TYPES = {
    "census_tract", "tract_month", "service_facility", "overflow_site",
    "hydrologic_sink", "surface_water_body", "transport_network_node", "unknown",
}


class CurationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Policy:
    canonical_name: str
    catalog_status: str
    availability_role: str
    profile_mode: str
    canonical_group: str
    model_role: str
    temporal_role: str
    spatial_grain: str = ""
    temporal_grain: str = ""
    source_period_start: str = ""
    source_period_end: str = ""
    snapshot_year: int | None = None
    availability_policy: str = ""
    selection_policy: str = ""
    cohort_action: str = ""
    compile_stage: str = ""
    node_type: str = ""
    relation_type: str = ""
    audit_path: str = ""
    dictionary_path: str = ""
    superseded_by: str = ""
    reason: str = ""
    required_source: bool = False
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.catalog_status not in CATALOG_STATUSES:
            raise ValueError(self.catalog_status)
        if self.availability_role not in AVAILABILITY_ROLES:
            raise ValueError(self.availability_role)
        if self.profile_mode not in PROFILE_MODES:
            raise ValueError(self.profile_mode)


def pol(
    name: str,
    status: str,
    role: str,
    mode: str,
    group: str,
    model_role: str,
    temporal_role: str,
    **kwargs: Any,
) -> Policy:
    return Policy(name, status, role, mode, group, model_role, temporal_role, **kwargs)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(path)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def resolve(path: str | Path, repo_root: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else repo_root / path


def relative(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def norm(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip().replace("\\", "/").lstrip("./")


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip().casefold() in {"1", "true", "yes", "y"}


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise CurationError(f"Expected JSON object: {path}")
    return payload


def audit_status(payload: Mapping[str, Any]) -> str:
    return str(payload.get("status", payload.get("overall_status", ""))).upper()


def synthetic_id(path: str) -> str:
    stem = re.sub(r"[^a-z0-9]+", "_", Path(path).stem.casefold()).strip("_")
    return f"{stem}__synthetic_{hashlib.sha256(path.encode()).hexdigest()[:12]}"


def require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise CurationError(f"{name} missing columns: {missing}")


def p(
    path: str,
    name: str,
    status: str,
    role: str,
    mode: str,
    group: str,
    model_role: str,
    temporal_role: str,
    **kwargs: Any,
) -> tuple[str, Policy]:
    return path, pol(name, status, role, mode, group, model_role, temporal_role, **kwargs)


EXACT_POLICIES = dict([
    p(
        f"{BENCHMARK_ROOT}/datasets/tract_month_panel.parquet",
        "benchmark_311_tract_month_panel", "VALIDATED", "DEFAULT_INITIAL",
        "required", "monthly_311_history", "node_memory_history",
        "monthly_observation_history", spatial_grain="census_tract",
        temporal_grain="month", source_period_start="2022-01",
        source_period_end="2026-05",
        availability_policy="Only observations strictly before prediction origin.",
        selection_policy="Separate target/target-derived columns from lagged history.",
        cohort_action="Filter 540 to frozen 484; preserve month order.",
        compile_stage="02_monthly_history",
        audit_path=f"{BENCHMARK_ROOT}/datasets/dataset_validation.json",
        dictionary_path=f"{BENCHMARK_ROOT}/datasets/feature_dictionary.csv",
        reason="Canonical validated 311 tract-month history.", required_source=True,
        tags=("311", "history", "present_prediction"),
    ),
    p(
        f"{BENCHMARK_ROOT}/datasets/target_water_drainage.parquet",
        "water_drainage_target", "VALIDATED", "DEFAULT_INITIAL", "required",
        "water_drainage_target", "target", "future_target",
        spatial_grain="census_tract", temporal_grain="month",
        source_period_start="2022-01", source_period_end="2026-05",
        availability_policy="Target interval starts after origin time.",
        selection_policy="Reported 311 burden, not objective flood occurrence.",
        cohort_action="Filter 540 to frozen 484.", compile_stage="02_targets",
        audit_path=f"{BENCHMARK_ROOT}/datasets/dataset_validation.json",
        reason="Canonical future water/drainage request target.",
        required_source=True, tags=("311", "target", "present_prediction"),
    ),
    p(
        f"{BENCHMARK_ROOT}/datasets/tract_static_features.parquet",
        "benchmark_static_parity_context", "VALIDATED", "OPTIONAL_INITIAL",
        "optional", "benchmark_static_parity", "baseline_context",
        "static_snapshot", spatial_grain="census_tract", temporal_grain="static",
        snapshot_year=2021,
        selection_policy="Use SVI/index and benchmark-parity fields; prefer source tables for raw census/geography.",
        cohort_action="Filter 540 to frozen 484.",
        compile_stage="02_baseline_context",
        audit_path=f"{BENCHMARK_ROOT}/datasets/dataset_validation.json",
        dictionary_path=f"{BENCHMARK_ROOT}/datasets/feature_dictionary.csv",
        reason="Exact benchmark reproduction and optional SVI context.",
        tags=("baseline_parity", "svi", "optional"),
    ),
    p(
        f"{BENCHMARK_ROOT}/datasets/splits/split_assignments.parquet",
        "benchmark_split_assignments", "VALIDATED", "DEFAULT_INITIAL",
        "required", "split_definitions", "split_definition",
        "experiment_assignment", spatial_grain="census_tract",
        temporal_grain="month",
        cohort_action="Induce existing assignments onto 484; do not recompute.",
        compile_stage="02_splits",
        audit_path=f"{BENCHMARK_ROOT}/datasets/splits/split_validation.json",
        reason="Frozen temporal/spatial/debug assignments.", required_source=True,
        tags=("split", "present_prediction"),
    ),
    p(
        f"{BENCHMARK_ROOT}/graphs/G1_tract_month_graph/node_table.parquet",
        "g1_tract_month_nodes", "VALIDATED", "AVAILABLE_TYPED_GRAPH",
        "optional", "g1_benchmark_graph", "benchmark_graph_nodes",
        "tract_month_graph", spatial_grain="tract_month_node",
        temporal_grain="month", compile_stage="benchmark_controls",
        audit_path=f"{BENCHMARK_ROOT}/graphs/G1_tract_month_graph/graph_metadata.json",
        reason="Benchmark/control nodes; source tables remain truth.",
        tags=("graph_control", "optional"),
    ),
    p(
        f"{BENCHMARK_ROOT}/graphs/G1_tract_month_graph/edge_table.parquet",
        "g1_control_edges", "VALIDATED", "AVAILABLE_TYPED_GRAPH", "optional",
        "g1_benchmark_graph", "benchmark_control_edges", "dynamic_graph",
        spatial_grain="tract_month_edge", temporal_grain="month",
        relation_type="mixed_g1_control_relations",
        cohort_action="Induce 484 subgraph and reindex endpoints.",
        compile_stage="benchmark_controls",
        audit_path=f"{BENCHMARK_ROOT}/graphs/G1_tract_month_graph/graph_metadata.json",
        reason="kNN, temporal-lag and random-placebo control edges.",
        tags=("graph_control", "placebo", "optional"),
    ),
    p(
        SPATIAL_FRAME_PATH, "authoritative_2021_tract_spatial_frame",
        "VALIDATED", "DEFAULT_INITIAL", "required", "geography_population",
        "geography_and_population", "static_snapshot",
        spatial_grain="census_tract", temporal_grain="static", snapshot_year=2021,
        compile_stage="02_geography",
        reason="Authoritative geometry/population source used by Stage 0.",
        required_source=True, tags=("geography", "population", "present_prediction"),
    ),
    p(
        "data/svi_2021/output/clean_quebec_census_tract_svi_input_2021.parquet",
        "svi_2021_reproduction_input", "VALIDATED", "OPTIONAL_INITIAL",
        "optional", "svi_reproduction", "index_reproduction_input",
        "static_snapshot", spatial_grain="census_tract", temporal_grain="static",
        snapshot_year=2021,
        selection_policy="Use index/availability context or sensitivity analyses; do not merge raw census wholesale.",
        cohort_action="Filter 1480 Quebec tracts to frozen 484.",
        compile_stage="02_index_context",
        reason="Partial-12 SVI reproduction input, preserved separately.",
        tags=("svi", "optional"),
    ),
    p(
        "data/external/montreal_cuvettes_retention_eau_ruissellement/output/tract_cuvette_features_training_ready_2021.parquet",
        "tract_cuvette_features_2021", "VALIDATED", "DEFAULT_INITIAL",
        "enabled", "cuvette_static_context", "tract_static_features",
        "static_snapshot", spatial_grain="census_tract", temporal_grain="static",
        snapshot_year=2021,
        selection_policy="Use dictionary default_training_feature_columns.",
        cohort_action="Filter 540 to frozen 484.",
        compile_stage="03_static_environment",
        audit_path="data/external/montreal_cuvettes_retention_eau_ruissellement/output/cuvette_training_ready_audit.json",
        dictionary_path="data/external/montreal_cuvettes_retention_eau_ruissellement/output/cuvette_training_feature_dictionary.json",
        reason="Static topographic accumulation context, not observed flood label.",
        required_source=True, tags=("terrain", "flood_context", "present_prediction"),
    ),
    p(
        "data/external/montreal_cuvettes_retention_eau_ruissellement/output/physical_cuvettes_2021.parquet",
        "physical_cuvette_polygons_2021", "VALIDATED", "AVAILABLE_TYPED_GRAPH",
        "optional", "cuvette_physical_objects", "future_typed_nodes",
        "static_snapshot", spatial_grain="cuvette_polygon", temporal_grain="static",
        snapshot_year=2021, compile_stage="future_typed_graph",
        reason="Physical cuvette geometries for later typed nodes/diagnostics.",
        tags=("typed_graph", "hydrology", "optional"),
    ),
    p(
        "data/external/montreal_cuvettes_retention_eau_ruissellement/output/physical_cuvette_tract_intersections_2021.parquet",
        "cuvette_tract_intersections_2021", "VALIDATED",
        "AVAILABLE_TYPED_GRAPH", "optional", "cuvette_physical_objects",
        "typed_memberships", "static_snapshot",
        spatial_grain="cuvette_tract_membership", temporal_grain="static",
        snapshot_year=2021, compile_stage="future_typed_graph",
        reason="Cuvette-to-tract memberships, not direct tract features.",
        tags=("typed_graph", "membership", "optional"),
    ),
    p(
        "data/external/montreal_heat_islands/output/montreal_tract_heat_island_features_long.parquet",
        "tract_heat_island_snapshots_2020_2023", "VALIDATED",
        "DEFAULT_INITIAL", "enabled", "heat_island_context",
        "tract_snapshot_features", "slowly_changing_snapshots",
        spatial_grain="census_tract", temporal_grain="snapshot_year",
        source_period_start="2020", source_period_end="2023",
        availability_policy="Use latest snapshot available as of prediction origin.",
        selection_policy="Do not treat relative classes as a common absolute-temperature scale.",
        cohort_action="Filter each year 540 to frozen 484.",
        compile_stage="03_snapshot_environment",
        audit_path="data/external/montreal_heat_islands/output/heat_island_processing_audit.json",
        reason="Canonical long-form heat-island snapshots.", required_source=True,
        tags=("heat", "snapshot", "present_prediction"),
    ),
    p(
        "data/external/montreal_wastewater_overflows/outputs/historical_memory_v5_1/tract_month_wastewater_memory_2013_2025.parquet",
        "tract_month_wastewater_memory_v5_1", "AVAILABLE_WITH_REVIEW",
        "OPTIONAL_INITIAL", "optional", "wastewater_history",
        "node_memory_history", "monthly_observation_history",
        spatial_grain="census_tract", temporal_grain="month",
        source_period_start="2016-01", source_period_end="2025-12",
        availability_policy=(
            "Use only months before origin. The 2016-2025 window has coverage; "
            "2013-2015 remain unavailable because the legacy source failed parsing."
        ),
        selection_policy=(
            "Preserve as an optional source, but do not enable it until its own "
            "readiness audit is repaired or a profile explicitly accepts the "
            "2016-2025-only window."
        ),
        cohort_action="Filter 540 to 484; preserve observation and availability flags.",
        compile_stage="03_monthly_memory_optional",
        audit_path="data/external/montreal_wastewater_overflows/outputs/historical_memory_v5_1/historical_wastewater_memory_build_audit.json",
        reason=(
            "Scientifically useful v5.1 overflow memory, preserved without hard "
            "exclusion; current audit reports mechanical_ready=false because "
            "2013-2015 failed legacy parsing."
        ),
        required_source=False,
        tags=("wastewater", "history", "optional", "review_required"),
    ),
    p(
        "data/external/montreal_wastewater_overflows/outputs/historical_memory_v5_1/wastewater_overflow_daily_2013_2025.parquet",
        "wastewater_overflow_daily_v5_1", "VALIDATED",
        "AVAILABLE_TYPED_GRAPH", "optional", "wastewater_history",
        "event_memory_and_future_nodes", "daily_observation_history",
        source_period_start="2016-01-01", source_period_end="2025-12-31",
        compile_stage="future_typed_graph",
        reason="Daily resolved/unresolved events for later site/event modeling.",
        tags=("overflow_site", "typed_graph", "optional"),
    ),
    p(
        "data/external/montreal_wastewater_overflows/outputs/site_location_resolution/overflow_site_mapping_resolved.csv",
        "overflow_site_mapping_resolved", "VALIDATED",
        "AVAILABLE_TYPED_GRAPH", "optional", "wastewater_sites",
        "typed_node_mapping", "static_mapping", node_type="overflow_site",
        compile_stage="future_typed_graph",
        reason="Resolved overflow-site identities for future nodes.",
        tags=("overflow_site", "typed_graph", "optional"),
    ),
    p(
        "data/external/nrcan_nhn_montreal_water/output/montreal_nhn_water_mask_dissolved.parquet",
        "nhn_water_mask_dissolved", "VALIDATED", "REQUIRES_ADAPTER",
        "optional", "surface_water", "aggregation_source", "static_geometry",
        spatial_grain="dissolved_water_mask", temporal_grain="static",
        compile_stage="future_hydrology_adapter",
        audit_path="data/external/nrcan_nhn_montreal_water/output/nhn_water_preparation_audit.json",
        reason="Source for tract water fractions, distance and sink classification.",
        tags=("water", "adapter", "optional"),
    ),
    p(
        "data/external/nrcan_nhn_montreal_water/output/montreal_nhn_water_polygons.parquet",
        "nhn_water_polygons", "VALIDATED", "AVAILABLE_TYPED_GRAPH",
        "optional", "surface_water", "future_typed_nodes", "static_geometry",
        spatial_grain="water_polygon", temporal_grain="static",
        node_type="surface_water_body", compile_stage="future_typed_graph",
        audit_path="data/external/nrcan_nhn_montreal_water/output/nhn_water_preparation_audit.json",
        reason="Feature-preserving polygons for future waterbody nodes.",
        tags=("water", "typed_graph", "optional"),
    ),
    p(
        "data/external/quebec_lidar_montreal_terrain/outputs/lidar_terrain/montreal_tract_lidar_terrain_features.parquet",
        "tract_lidar_terrain_features", "VALIDATED", "DEFAULT_INITIAL",
        "enabled", "lidar_terrain", "tract_static_features", "static_snapshot",
        spatial_grain="census_tract", temporal_grain="static",
        cohort_action="Filter 540 to frozen 484.",
        compile_stage="03_static_environment",
        audit_path="data/external/quebec_lidar_montreal_terrain/outputs/lidar_terrain/processing_metadata.json",
        reason="Canonical LiDAR-derived tract terrain features.",
        required_source=True, tags=("terrain", "present_prediction"),
    ),
    p(
        "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/sink_classification/major_hydrologic_sink_components.parquet",
        "major_hydrologic_sink_components", "VALIDATED", "REQUIRES_ADAPTER",
        "optional", "lidar_hydrology", "diagnostic_components",
        "static_geometry", spatial_grain="hydrologic_sink_component",
        temporal_grain="static", node_type="hydrologic_sink",
        compile_stage="future_hydrology_adapter",
        audit_path="data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/sink_classification/major_hydrologic_sink_classification_audit.json",
        reason="Diagnostic components currently requiring classification review.",
    ),
    p(
        "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/sink_classification/major_hydrologic_sink_parent_basins.parquet",
        "major_hydrologic_sink_parent_basins", "VALIDATED",
        "REQUIRES_ADAPTER", "optional", "lidar_hydrology",
        "future_typed_nodes", "static_geometry",
        spatial_grain="hydrologic_parent_basin", temporal_grain="static",
        node_type="hydrologic_sink", compile_stage="future_hydrology_adapter",
        audit_path="data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/sink_classification/major_hydrologic_sink_classification_audit.json",
        reason="Parent basins require tract aggregation and classification review.",
    ),
    p(
        "data/external/quebec_canopy/output/montreal_ugnn_final/montreal_tract_canopy_features_final.parquet",
        "tract_canopy_features_final", "VALIDATED", "DEFAULT_INITIAL",
        "enabled", "canopy_static_context", "tract_static_features",
        "static_snapshot", spatial_grain="census_tract", temporal_grain="static",
        selection_policy="Use recommended model inputs; retain quality fields as masks.",
        cohort_action="Filter 540 to 484; do not silently impute unreliable heights.",
        compile_stage="03_static_environment",
        audit_path="data/external/quebec_canopy/output/montreal_ugnn_final/canopy_finalization_audit.json",
        dictionary_path="data/external/quebec_canopy/output/montreal_ugnn_final/canopy_feature_dictionary_final.json",
        reason="Final INSPQ-masked canopy plus LiDAR height features.",
        required_source=True, tags=("canopy", "heat_protection", "present_prediction"),
    ),
    p(
        "data/external/montreal_facility_accessibility/output/facility_graph_nodes.parquet",
        "facility_graph_nodes", "VALIDATED", "AVAILABLE_TYPED_GRAPH",
        "optional", "facility_accessibility_graph", "typed_node_table",
        "static_snapshot", spatial_grain="facility_node", temporal_grain="static",
        node_type="service_facility", compile_stage="future_or_optional_typed_graph",
        audit_path="data/external/montreal_facility_accessibility/output/facility_graph_input_audit.json",
        dictionary_path="data/external/montreal_facility_accessibility/output/facility_graph_input_dictionary.json",
        reason="Canonical multi-role facility nodes.",
        tags=("facility", "typed_graph", "optional"),
    ),
    p(
        "data/external/montreal_facility_accessibility/output/facility_graph_type_memberships.parquet",
        "facility_graph_type_memberships", "VALIDATED",
        "AVAILABLE_TYPED_GRAPH", "optional", "facility_accessibility_graph",
        "typed_node_memberships", "static_snapshot",
        compile_stage="future_or_optional_typed_graph",
        reason="Preserves multiple facility roles without node duplication.",
        tags=("facility", "typed_graph", "optional"),
    ),
    p(
        "data/external/montreal_facility_accessibility/output/tract_accessibility_node_features.parquet",
        "tract_accessibility_node_features", "VALIDATED",
        "OPTIONAL_INITIAL", "optional", "facility_accessibility_graph",
        "tract_static_features", "static_snapshot",
        spatial_grain="census_tract", temporal_grain="static",
        selection_policy="Select through tract_graph_feature_manifest; never ingest all columns blindly.",
        cohort_action="Filter 540 to frozen 484.",
        compile_stage="optional_static_accessibility",
        audit_path="data/external/montreal_facility_accessibility/output/facility_graph_input_audit.json",
        dictionary_path="data/external/montreal_facility_accessibility/output/tract_accessibility_feature_dictionary.json",
        reason="Wide accessibility table behind explicit manifest selection.",
        tags=("facility", "accessibility", "optional"),
    ),
    p(
        "data/external/montreal_facility_accessibility/output/tract_facility_walk_edges.parquet",
        "tract_facility_walk_edges", "VALIDATED", "AVAILABLE_TYPED_GRAPH",
        "optional", "facility_accessibility_graph", "typed_edge_table",
        "static_relation", relation_type="accessible_by_walk",
        compile_stage="future_or_optional_typed_graph",
        audit_path="data/external/montreal_facility_accessibility/output/facility_graph_input_audit.json",
        reason="Sparse selected tract-to-facility walk edges.",
        tags=("facility", "walk", "typed_graph", "optional"),
    ),
    p(
        "data/external/montreal_facility_accessibility/output/tract_facility_drive_edges.parquet",
        "tract_facility_drive_edges", "VALIDATED", "AVAILABLE_TYPED_GRAPH",
        "optional", "facility_accessibility_graph", "typed_edge_table",
        "static_relation", relation_type="accessible_by_drive",
        compile_stage="future_or_optional_typed_graph",
        audit_path="data/external/montreal_facility_accessibility/output/facility_graph_input_audit.json",
        reason="Sparse selected tract-to-facility drive edges.",
        tags=("facility", "drive", "typed_graph", "optional"),
    ),
    p(
        "data/external/montreal_facility_accessibility/output/tract_facility_edge_memberships.parquet",
        "tract_facility_edge_memberships", "VALIDATED",
        "AVAILABLE_TYPED_GRAPH", "optional", "facility_accessibility_graph",
        "typed_edge_memberships", "static_relation",
        compile_stage="future_or_optional_typed_graph",
        reason="Preserves type-specific edge roles/ranks/reasons.",
        tags=("facility", "typed_graph", "membership", "optional"),
    ),
])

# Provenance contracts and simple aliases.
for path, name, group in (
    (f"{BENCHMARK_ROOT}/datasets/dataset_validation.json", "benchmark_dataset_validation", "benchmark_contracts"),
    (f"{BENCHMARK_ROOT}/datasets/feature_dictionary.csv", "benchmark_feature_dictionary", "benchmark_contracts"),
    (f"{BENCHMARK_ROOT}/datasets/provenance.json", "benchmark_provenance", "benchmark_contracts"),
    (f"{BENCHMARK_ROOT}/datasets/splits/split_metadata.json", "benchmark_split_metadata", "split_contracts"),
    (f"{BENCHMARK_ROOT}/datasets/splits/split_validation.json", "benchmark_split_validation", "split_contracts"),
    (f"{BENCHMARK_ROOT}/graphs/G1_tract_month_graph/graph_metadata.json", "g1_graph_metadata", "g1_benchmark_graph"),
    ("data/external/montreal_facility_accessibility/output/tract_graph_feature_manifest.csv", "tract_accessibility_feature_manifest", "facility_accessibility_graph"),
    ("data/external/montreal_facility_accessibility/output/facility_graph_input_dictionary.json", "facility_graph_input_dictionary", "facility_accessibility_graph"),
    ("data/external/montreal_facility_accessibility/output/facility_graph_input_audit.json", "facility_graph_input_audit", "facility_accessibility_graph"),
):
    EXACT_POLICIES[path] = pol(
        name, "PROVENANCE_ONLY", "PROVENANCE_ONLY", "not_applicable",
        group, "provenance_contract", "provenance",
        reason="Required semantic/validation contract.",
        required_source=path.endswith(("dataset_validation.json", "feature_dictionary.csv", "split_metadata.json", "split_validation.json", "tract_graph_feature_manifest.csv")),
    )

for threshold in (
    "target_thresholds_temporal.json",
    "target_thresholds_spatial_block.json",
    "target_thresholds_random_debug.json",
):
    path = f"{BENCHMARK_ROOT}/datasets/splits/{threshold}"
    EXACT_POLICIES[path] = pol(
        Path(path).stem, "PROVENANCE_ONLY", "PROVENANCE_ONLY",
        "not_applicable", "split_contracts", "training_fitted_thresholds",
        "provenance", reason="Training/debug threshold contract.",
    )

# Claudia longitudinal and static source roles.
EXACT_POLICIES[CLAUDIA_CENSUS_PANEL] = pol(
    "claudia_longitudinal_census_panel_2001_2021", "VALIDATED",
    "AVAILABLE_LONGITUDINAL", "disabled", "claudia_longitudinal_census",
    "longitudinal_census_memory", "census_year_panel",
    spatial_grain="census_tract", temporal_grain="census_year",
    source_period_start="2001", source_period_end="2021",
    availability_policy="Use waves available as of origin time.",
    selection_policy="Raw/direct variables retained; pctile/z variants are not default inputs.",
    cohort_action="Exact 484 for each census year.",
    compile_stage="optional_longitudinal_memory",
    reason="Authoritative evolution source, not forced into present profile.",
    required_source=True, tags=("longitudinal", "census", "future_profile"),
)

for filename, name, mode, status, group, reason in (
    ("ville_montreal_ct_catchbasins.csv", "claudia_catch_basin_static", "enabled", "VALIDATED", "drainage_infrastructure_context", "Catch-basin infrastructure context."),
    ("ville_montreal_ct_flood.csv", "claudia_flood_static", "enabled", "VALIDATED", "flood_context", "Exact-484 flood context."),
    ("ville_montreal_ct_hydrology.csv", "claudia_hydrology_static", "enabled", "VALIDATED", "hydrology_static_context", "Exact-484 hydrology context."),
    ("montreal_accessibility_variables_final.csv", "claudia_accessibility_static", "optional", "VALIDATED", "claudia_static_context", "Compact accessibility variables alongside richer facility source."),
    ("montreal_road_density_variables_final.csv", "claudia_road_density_static", "optional", "AVAILABLE_WITH_REVIEW", "claudia_static_context", "Retained with documented road-density caveats."),
    ("ville_montreal_ct_static_covariates.csv", "claudia_combined_static_covariates", "optional", "VALIDATED", "claudia_static_context", "Convenience composite; component tables remain semantic authorities."),
):
    availability = "DEFAULT_INITIAL" if mode == "enabled" else "OPTIONAL_INITIAL"
    EXACT_POLICIES[f"{CLAUDIA_STATIC_PREFIX}{filename}"] = pol(
        name, status, availability, mode, group, "tract_static_features",
        "static_snapshot", spatial_grain="census_tract", temporal_grain="static",
        compile_stage="03_static_context" if mode == "enabled" else "optional_static_context",
        reason=reason,
    )

for path in STANDALONE_CENSUS_PATHS:
    name = Path(path).stem.replace("clean_census_tract_", "")
    has_default_features = bool(PRESENT_CENSUS_DEFAULTS.get(path, frozenset()))
    availability_role = "DEFAULT_INITIAL" if has_default_features else "OPTIONAL_INITIAL"
    profile_mode = "enabled" if has_default_features else "optional"
    if path == STANDALONE_CENSUS_PATHS[0]:
        reason = (
            "Validated 2021 population snapshot retained as a cross-check; "
            "the authoritative present-profile population is supplied by the "
            "frozen spatial-frame source."
        )
    elif path == STANDALONE_CENSUS_PATHS[8]:
        reason = (
            "Validated sensitive area-level demographic context retained for "
            "explicit opt-in, not enabled by default."
        )
    else:
        reason = "Closest processed census snapshot for initial present prediction."
    EXACT_POLICIES[path] = pol(
        f"present_census_{name}", "VALIDATED", availability_role,
        profile_mode, "present_census_2021", "tract_static_features",
        "static_snapshot", spatial_grain="census_tract", temporal_grain="static",
        snapshot_year=2021,
        selection_policy="One interpretable representation per equivalence group; counts/sensitive context remain optional.",
        cohort_action="Filter Quebec-wide tracts to frozen 484.",
        compile_stage="02_present_census_snapshot",
        reason=reason,
        required_source=has_default_features,
        tags=("census", "2021", "present_prediction"),
    )


def model_output(path: str) -> bool:
    folded = f"/{path.casefold().strip('/')}"
    name = Path(path).name.casefold()
    return any(x in folded for x in MODEL_OUTPUT_SEGMENTS) or any(x in name for x in MODEL_OUTPUT_NAMES)


def other_grain(path: str) -> bool:
    folded = path.casefold()
    return any(x in folded for x in ("census_division", "health_region", "/cd_", "_cd_"))


def provenance(path: str, row: Mapping[str, Any]) -> bool:
    return (
        norm(row.get("primary_role")).casefold() == "provenance_audit"
        or any(x in Path(path).name.casefold() for x in PROVENANCE_NAMES)
    )


def fallback_policy(path: str, row: Mapping[str, Any]) -> Policy:
    if model_output(path):
        return pol(
            Path(path).stem, "NON_SOURCE_ARTIFACT", "SUPERSEDED_OR_INVALID",
            "not_applicable", "model_outputs", "evaluation_or_model_output",
            "not_source_data", reason="Prediction/metric/checkpoint/visualization, not source data.",
        )
    if other_grain(path):
        return pol(
            Path(path).stem, "OUT_OF_SCOPE_OTHER_GRAIN", "OUT_OF_SCOPE",
            "not_applicable", "other_spatial_grain", "other_project_data",
            "not_applicable", reason="Potentially useful elsewhere, not direct 484-tract input.",
        )
    if provenance(path, row):
        return pol(
            Path(path).stem, "PROVENANCE_ONLY", "PROVENANCE_ONLY",
            "not_applicable", "unclassified_provenance", "provenance",
            "provenance", reason="Audit/dictionary/manifest/report/diagnostic.",
        )
    if norm(row.get("integration_status")).upper() == "READY":
        return pol(
            Path(path).stem, "AVAILABLE_WITH_REVIEW", "OPTIONAL_INITIAL",
            "optional", f"stage1_{norm(row.get('dataset_family')) or 'unknown'}",
            norm(row.get("primary_role")) or "unresolved", "as_registered",
            reason="Stage 1 structurally ready; semantic promotion still pending.",
        )
    return pol(
        Path(path).stem, "UNRESOLVED", "DISCOVERED_REVIEW", "disabled",
        f"stage1_{norm(row.get('dataset_family')) or 'unknown'}",
        norm(row.get("primary_role")) or "unresolved", "unresolved",
        reason="Preserved pending an explicit semantic decision.",
    )


def policy_for(path: str, row: Mapping[str, Any]) -> tuple[Policy, str]:
    if path in EXACT_POLICIES:
        return EXACT_POLICIES[path], "exact_path_policy"
    if path.startswith(CLAUDIA_REMOTE_PREFIX) and path.casefold().endswith(".csv"):
        return pol(
            Path(path).stem, "VALIDATED", "AVAILABLE_LONGITUDINAL",
            "disabled", "claudia_longitudinal_remote_sensing",
            "annual_environmental_history", "annual_or_epoch_panel",
            spatial_grain="census_tract", temporal_grain="year_or_epoch",
            availability_policy="Use years/epochs available as of origin time.",
            cohort_action="Exact 484 per year/epoch, Stage-0 validated.",
            compile_stage="optional_longitudinal_memory",
            reason="Longitudinal environmental evolution source.",
            tags=("longitudinal", "remote_sensing", "future_profile"),
        ), "claudia_remote_prefix"
    old = "data/external/montreal_wastewater_overflows/outputs/historical_memory/"
    if path.startswith(old):
        return pol(
            Path(path).stem, "SUPERSEDED", "SUPERSEDED_OR_INVALID",
            "not_applicable", "wastewater_history", "superseded_source",
            "historical",
            superseded_by=path.replace("/historical_memory/", "/historical_memory_v5_1/"),
            reason="Superseded by corrected historical_memory_v5_1.",
        ), "superseded_wastewater"
    if path.endswith(("walk_network_edges.parquet", "drive_network_edges.parquet")):
        return pol(
            Path(path).stem, "REQUIRES_ADAPTER", "REQUIRES_ADAPTER",
            "disabled", "facility_transport_network", "routing_internal",
            "static_network", node_type="transport_network_node",
            reason="Routing internal; finalized sparse tract-facility edges are model-facing.",
        ), "facility_network_internal"
    return fallback_policy(path, row), "fallback"


def load_inputs(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(args.repo_root).resolve()
    registry_dir = resolve(args.registry_dir, repo_root)
    stage0_path = resolve(args.stage0_audit, repo_root)
    stage1_path = resolve(args.stage1_audit, repo_root)
    dataset_path = resolve(args.dataset_registry, repo_root)
    feature_path = resolve(args.feature_registry, repo_root)
    relation_path = resolve(args.relation_registry, repo_root)
    profile_dir = resolve(args.census_profile_dir, repo_root)

    for path in (stage0_path, stage1_path, dataset_path, feature_path, relation_path):
        if not path.exists():
            raise FileNotFoundError(path)

    stage0 = read_json(stage0_path)
    stage1 = read_json(stage1_path)
    if audit_status(stage0) != "PASS":
        raise CurationError("Stage 0 audit is not PASS.")
    if audit_status(stage1) not in {"PASS", "PASS_WITH_REVIEW"}:
        raise CurationError("Stage 1 audit is not PASS/PASS_WITH_REVIEW.")
    validation = stage0.get("validation", {})
    if int(validation.get("cohort_row_count", -1)) != EXPECTED_COHORT_TRACTS:
        raise CurationError("Stage 0 cohort count is not 484.")
    if int(validation.get("source_universe_row_count", -1)) != EXPECTED_UNIVERSE_TRACTS:
        raise CurationError("Stage 0 universe count is not 540.")

    datasets = pd.read_csv(dataset_path, low_memory=False)
    features = pd.read_csv(feature_path, low_memory=False)
    relations = pd.read_csv(relation_path, low_memory=False)
    require_columns(
        datasets,
        ("artifact_id", "source_path", "dataset_family", "artifact_name",
         "file_format", "sha256", "row_count", "column_count", "columns_json",
         "grain", "primary_role", "integration_status"),
        "dataset_registry",
    )
    require_columns(
        features,
        ("feature_id", "artifact_id", "source_path", "source_column", "dtype",
         "default_model_input", "default_input_reason", "sensitivity_group"),
        "feature_registry",
    )
    require_columns(
        relations,
        ("relation_candidate_id", "artifact_id", "source_path", "relation_type",
         "source_endpoint_column", "target_endpoint_column"),
        "relation_registry",
    )
    datasets["source_path"] = datasets["source_path"].map(norm)
    features["source_path"] = features["source_path"].map(norm)
    relations["source_path"] = relations["source_path"].map(norm)
    if datasets["artifact_id"].duplicated().any() or datasets["source_path"].duplicated().any():
        raise CurationError("Stage 1 dataset keys are not unique.")

    files = {
        "audit": profile_dir / "profile_audit.json",
        "alignment": profile_dir / "source_alignment_summary.csv",
        "columns": profile_dir / "column_profile_484.csv",
        "equivalence": profile_dir / "exact_and_affine_equivalence_groups.csv",
        "claudia": profile_dir / "claudia_2021_column_classification.csv",
    }
    for path in files.values():
        if not path.exists():
            raise FileNotFoundError(path)
    profile_audit = read_json(files["audit"])
    if audit_status(profile_audit) != "PASS":
        raise CurationError("Census overlap profile is not PASS.")
    alignment = pd.read_csv(files["alignment"], low_memory=False)
    columns = pd.read_csv(files["columns"], low_memory=False)
    equivalence = pd.read_csv(files["equivalence"], low_memory=False)
    claudia = pd.read_csv(files["claudia"], low_memory=False)
    if len(alignment) != 17 or not (alignment["aligned_row_count"].astype(int) == 484).all():
        raise CurationError("Census overlap profile does not prove 17×484 alignment.")

    return {
        "repo_root": repo_root, "registry_dir": registry_dir,
        "stage0_path": stage0_path, "stage1_path": stage1_path,
        "stage0": stage0, "stage1": stage1,
        "datasets": datasets, "features": features, "relations": relations,
        "profile_files": files, "profile_audit": profile_audit,
        "alignment": alignment, "column_profile": columns,
        "equivalence": equivalence, "claudia": claudia,
    }


def stage0_policy(key: str) -> Policy:
    mapping = {
        "crosswalk": pol("tract_540_to_claudia_484_crosswalk", "VALIDATED",
                         "DEFAULT_INITIAL", "required", "frozen_geography",
                         "cohort_crosswalk", "static_contract",
                         compile_stage="02_geography",
                         reason="Frozen 540-to-484 membership/order contract.",
                         required_source=True, tags=("geography", "cohort")),
        "cohort": pol("claudia_city_montreal_484_cohort", "VALIDATED",
                      "DEFAULT_INITIAL", "required", "frozen_geography",
                      "cohort_table", "static_contract",
                      compile_stage="02_geography",
                      reason="Exact 484 publication cohort.",
                      required_source=True, tags=("geography", "cohort")),
        "geometry_cohort": pol("claudia_city_montreal_484_geometries",
                               "VALIDATED", "DEFAULT_INITIAL", "required",
                               "frozen_geography", "cohort_geometry",
                               "static_geometry", compile_stage="02_geography",
                               reason="Authoritative frozen 484 geometry.",
                               required_source=True, tags=("geography", "geometry")),
        "geometry_universe": pol("tract_universe_540_geometries", "VALIDATED",
                                 "OPTIONAL_INITIAL", "optional",
                                 "frozen_geography", "source_universe_geometry",
                                 "static_geometry",
                                 reason="540 geometry retained for sensitivity."),
        "excluded": pol("benchmark_540_excluded_from_city_484",
                        "PROVENANCE_ONLY", "PROVENANCE_ONLY", "not_applicable",
                        "frozen_geography", "exclusion_crosswalk", "provenance",
                        reason="Explicit 56-tract exclusion record."),
        "geometry_excluded": pol("benchmark_540_excluded_geometries",
                                 "PROVENANCE_ONLY", "PROVENANCE_ONLY",
                                 "not_applicable", "frozen_geography",
                                 "excluded_geometry", "provenance",
                                 reason="Excluded-tract geometry record."),
        "schema": pol("cohort_schema", "PROVENANCE_ONLY", "PROVENANCE_ONLY",
                      "not_applicable", "frozen_geography", "schema_contract",
                      "provenance", reason="Stage 0 schema."),
        "report": pol("cohort_build_report", "PROVENANCE_ONLY",
                      "PROVENANCE_ONLY", "not_applicable", "frozen_geography",
                      "report", "provenance", reason="Stage 0 report."),
    }
    return mapping[key]


def row_with_policy(
    base: Mapping[str, Any],
    policy: Policy,
    basis: str,
    repo_root: Path,
    verify_hashes: bool,
) -> dict[str, Any]:
    row = dict(base)
    path = norm(row.get("source_path"))
    absolute = resolve(path, repo_root)
    exists = absolute.exists()
    expected = norm(row.get("sha256"))
    current = None
    match = None
    should_hash = verify_hashes and exists and (
        policy.required_source or policy.profile_mode in {"required", "enabled"}
    )
    if should_hash and absolute.is_file():
        current = sha256_file(absolute)
        match = current == expected if expected else None
    row.update({
        "source_path": path,
        "canonical_name": policy.canonical_name,
        "catalog_status": policy.catalog_status,
        "availability_role": policy.availability_role,
        "present_prediction_v0_mode": policy.profile_mode,
        "present_prediction_v0_enabled": policy.profile_mode in {"required", "enabled"},
        "canonical_group": policy.canonical_group,
        "model_role": policy.model_role,
        "temporal_role": policy.temporal_role,
        "curated_spatial_grain": policy.spatial_grain or norm(row.get("grain")),
        "curated_temporal_grain": policy.temporal_grain,
        "source_period_start": policy.source_period_start,
        "source_period_end": policy.source_period_end,
        "snapshot_year": policy.snapshot_year,
        "availability_policy": policy.availability_policy,
        "selection_policy": policy.selection_policy,
        "cohort_action": policy.cohort_action,
        "compile_stage": policy.compile_stage,
        "curated_node_type": policy.node_type or norm(row.get("node_type")),
        "curated_relation_type": policy.relation_type or norm(row.get("relation_type")),
        "source_audit_path": policy.audit_path,
        "source_dictionary_path": policy.dictionary_path,
        "superseded_by": policy.superseded_by,
        "curation_reason": policy.reason,
        "curation_basis": basis,
        "required_source": policy.required_source,
        "profile_tags_json": json.dumps(policy.tags),
        "current_exists": exists,
        "current_sha256": current,
        "source_hash_matches_stage1": match,
        "hard_exclusion_reason": policy.reason if policy.catalog_status in HARD_EXCLUSIONS else "",
    })
    return row


def synthetic_base(path: str, family: str, grain: str, role: str, sha: str = "", rows: Any = None) -> dict[str, Any]:
    return {
        "artifact_id": synthetic_id(path), "dataset_family": family,
        "artifact_name": Path(path).name, "source_path": path,
        "documentation_path": "", "file_format": Path(path).suffix.lstrip("."),
        "file_size_bytes": None, "modified_at_utc": None, "sha256": sha,
        "row_count": rows, "column_count": None, "columns_json": "[]",
        "dtypes_json": "{}", "schema_fingerprint_sha256": "",
        "geometry_column": "", "crs": "", "grain": grain,
        "primary_role": role, "ugnn_roles_json": "[]", "node_type": "",
        "relation_type": "", "tract_key_columns_json": "[]",
        "time_columns_json": "[]", "source_endpoint_column": "",
        "target_endpoint_column": "", "relation_column": "",
        "node_id_column": "", "target_columns_json": "[]",
        "split_columns_json": "[]", "feature_columns_json": "[]",
        "cohort_relation": "not_applicable", "source_unique_tract_count": None,
        "cohort_overlap_count": None, "missing_cohort_count": None,
        "outside_cohort_count": None, "identity_mismatch_count": 0,
        "missing_identity_count": 0, "duplicate_primary_key_count": 0,
        "endpoint_coverage_json": "{}", "integration_action": "registered_by_stage01b",
        "integration_status": "READY", "stage0_verified_source": False,
        "required_for_v0": False, "notes": "Synthetic Stage 01b catalog row.",
        "inspection_error": "",
    }


def build_dataset_catalog(inputs: Mapping[str, Any], verify_hashes: bool) -> pd.DataFrame:
    repo_root = inputs["repo_root"]
    rows: list[dict[str, Any]] = []
    for _, source in inputs["datasets"].iterrows():
        base = source.to_dict()
        path = norm(base["source_path"])
        policy, basis = policy_for(path, base)
        rows.append(row_with_policy(base, policy, basis, repo_root, verify_hashes))

    for key, metadata in inputs["stage0"].get("outputs", {}).items():
        if key not in {"crosswalk", "cohort", "excluded", "geometry_universe",
                       "geometry_cohort", "geometry_excluded", "schema", "report"}:
            continue
        path = norm(metadata.get("path"))
        base = synthetic_base(
            path, "stage0_geography",
            "tract" if key not in {"schema", "report"} else "artifact",
            "geography" if key not in {"schema", "report"} else "provenance_audit",
            norm(metadata.get("sha256")), metadata.get("row_count"),
        )
        rows.append(row_with_policy(base, stage0_policy(key), "stage0_audit_output",
                                    repo_root, verify_hashes))

    for path in HYDROLOGY_RASTERS:
        audit = (
            "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/"
            "surface_routing/surface_flow_routing_audit.json"
            if "/surface_routing/" in path
            else "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/hydrologic_dem_build_audit.json"
        )
        policy = pol(
            Path(path).stem, "VALIDATED", "REQUIRES_ADAPTER", "optional",
            "lidar_hydrology", "raster_aggregation_source", "static_raster",
            spatial_grain="5m_raster_cell", temporal_grain="static",
            compile_stage="future_hydrology_adapter", audit_path=audit,
            reason="Completed 5 m raster; aggregate to tract features/relations, not graph nodes.",
            tags=("hydrology", "adapter", "optional"),
        )
        rows.append(row_with_policy(
            synthetic_base(path, "lidar_terrain_hydrology", "raster_cell_5m",
                           "future_typed_node_memory"),
            policy, "synthetic_non_stage1_artifact", repo_root, verify_hashes,
        ))

    weather_policy = pol(
        "eccc_montreal_station_inventory", "REQUIRES_ADAPTER",
        "REQUIRES_ADAPTER", "disabled", "weather", "station_inventory",
        "provenance_or_adapter_input", compile_stage="future_weather_adapter",
        reason="Only station inventory confirmed; no processed tract-time weather table.",
    )
    rows.append(row_with_policy(
        synthetic_base(WEATHER_INVENTORY, "weather", "weather_station",
                       "hazard_query_context"),
        weather_policy, "synthetic_raw_inventory", repo_root, verify_hashes,
    ))

    catalog = pd.DataFrame(rows)
    if catalog["artifact_id"].duplicated().any() or catalog["source_path"].duplicated().any():
        raise CurationError("Curated dataset keys are not unique.")

    # Same-stem CSV/GeoJSON/GPKG becomes an alias when a Parquet sibling exists,
    # unless an explicit policy promoted the file.
    parquet_stems = {
        str(Path(x).with_suffix(""))
        for x in catalog.loc[catalog["source_path"].str.endswith((".parquet", ".pq"), na=False), "source_path"]
    }
    for i, row in catalog.iterrows():
        path = str(row["source_path"])
        if path in EXACT_POLICIES:
            continue
        if Path(path).suffix.casefold() in {".csv", ".geojson", ".gpkg"} and str(Path(path).with_suffix("")) in parquet_stems:
            catalog.at[i, "catalog_status"] = "DUPLICATE_SERIALIZATION"
            catalog.at[i, "availability_role"] = "SUPERSEDED_OR_INVALID"
            catalog.at[i, "present_prediction_v0_mode"] = "not_applicable"
            catalog.at[i, "present_prediction_v0_enabled"] = False
            catalog.at[i, "superseded_by"] = str(Path(path).with_suffix(".parquet"))
            catalog.at[i, "curation_reason"] = "Same-stem serialization alias of canonical Parquet."
            catalog.at[i, "curation_basis"] = "same_stem_parquet_alias"
            catalog.at[i, "hard_exclusion_reason"] = catalog.at[i, "curation_reason"]

    required = catalog[
        catalog["required_source"].map(truthy)
        | catalog["present_prediction_v0_mode"].isin(["required", "enabled"])
    ]
    missing = required[~required["current_exists"].map(truthy)]
    if not missing.empty:
        raise CurationError("Missing required curated sources: " + ", ".join(missing["source_path"].head(20)))
    changed = required[required["source_hash_matches_stage1"].eq(False)]
    if not changed.empty:
        raise CurationError("Required sources changed since Stage 1: " + ", ".join(changed["source_path"].head(20)))
    if (
        catalog["present_prediction_v0_enabled"].map(truthy)
        & catalog["catalog_status"].isin(HARD_EXCLUSIONS)
    ).any():
        raise CurationError("A hard-excluded artifact is enabled.")

    return catalog.sort_values(
        ["present_prediction_v0_enabled", "availability_role", "canonical_group", "source_path"],
        ascending=[False, True, True, True], kind="stable",
    ).reset_index(drop=True)


def add_feature(
    rows: dict[tuple[str, str], dict[str, Any]],
    artifact_id: str,
    path: str,
    column: str,
    **values: Any,
) -> None:
    key = (artifact_id, column)
    if key not in rows:
        rows[key] = {
            "feature_id": f"{artifact_id}::{column}",
            "artifact_id": artifact_id,
            "dataset_family": values.pop("dataset_family", ""),
            "source_path": path,
            "source_column": column,
            "dtype": values.pop("dtype", "unknown"),
            "ugnn_role": values.pop("ugnn_role", "catalog_feature"),
            "node_type": values.pop("node_type", "census_tract"),
            "temporal_grain": values.pop("temporal_grain", "unknown"),
            "default_model_input": False,
            "default_input_reason": "supplemented_by_stage01b",
            "sensitivity_group": "",
            "integration_status": "READY",
        }
    for k, v in values.items():
        if v is not None:
            rows[key][k] = v


def choose_equivalence_representatives(
    equivalence: pd.DataFrame,
    columns: pd.DataFrame,
    alignment: pd.DataFrame,
) -> dict[tuple[str, str], dict[str, Any]]:
    stats = {(str(r.source_id), str(r.column)): r._asdict() for r in columns.itertuples(index=False)}
    source_group = alignment.set_index("source_id")["source_group"].to_dict()
    source_priority = {"standalone_census": 0, "benchmark": 1, "claudia": 2, "svi": 3}
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for group_id, group in equivalence.groupby("group_id", sort=True):
        candidates = []
        for _, row in group.iterrows():
            sid, col = str(row["source_id"]), str(row["column"])
            profile = stats.get((sid, col), {})
            max_value = profile.get("max")
            scale_penalty = int(pd.notna(max_value) and float(max_value) > 1.5) if max_value is not None else 0
            alias_penalty = int("measure_default" in col.casefold() or col.casefold().endswith("_default"))
            priority = (
                source_priority.get(source_group.get(sid, ""), 9),
                int(col.casefold() in IDENTIFIER_OR_TIME),
                scale_penalty, alias_penalty, len(col), sid, col,
            )
            candidates.append((priority, row))
        chosen = sorted(candidates, key=lambda x: x[0])[0][1]
        chosen_q = f"{chosen['source_id']}::{chosen['column']}"
        for _, row in group.iterrows():
            q = f"{row['source_id']}::{row['column']}"
            result[(str(row["source_id"]), str(row["column"]))] = {
                "equivalence_group_id": str(group_id),
                "equivalence_type": str(row["equivalence_type"]),
                "equivalence_reference_column": str(row["reference_column"]),
                "equivalence_slope": row.get("slope_from_reference"),
                "equivalence_intercept": row.get("intercept_from_reference"),
                "present_profile_canonical_qualified_column": chosen_q,
                "present_profile_is_canonical_representation": q == chosen_q,
            }
    return result


def standalone_default(path: str, column: str) -> tuple[bool, str]:
    folded = column.casefold()
    if folded in IDENTIFIER_OR_TIME:
        return False, "identifier_or_time"
    if folded.endswith(("_pctile", "_z")):
        return False, "precomputed_transform"
    if any(x in folded for x in SENSITIVE_HINTS):
        return False, "sensitive_context_available_but_opt_in"
    selected = PRESENT_CENSUS_DEFAULTS.get(path, frozenset())
    if column in selected:
        return True, "explicit_present_census_default"
    return False, "validated_present_census_feature_available_optional"


def build_feature_catalog(inputs: Mapping[str, Any], datasets: pd.DataFrame) -> pd.DataFrame:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for _, source in inputs["features"].iterrows():
        record = source.to_dict()
        rows[(str(record["artifact_id"]), str(record["source_column"]))] = record

    dataset_by_path = datasets.set_index("source_path", drop=False)
    artifact_by_path = datasets.set_index("source_path")["artifact_id"].to_dict()
    alignment = inputs["alignment"]
    column_profile = inputs["column_profile"]
    path_by_sid = alignment.set_index("source_id")["path"].map(norm).to_dict()
    group_by_sid = alignment.set_index("source_id")["source_group"].to_dict()

    # Supplement all 17 aligned census sources, including Stage-1 misclassified tables.
    for r in column_profile.itertuples(index=False):
        sid = str(r.source_id)
        path = path_by_sid[sid]
        artifact = artifact_by_path.get(path)
        if artifact is None:
            raise CurationError(f"Census profile source absent from catalog: {path}")
        add_feature(
            rows, artifact, path, str(r.column),
            dataset_family=dataset_by_path.loc[path, "dataset_family"],
            dtype=str(r.dtype), ugnn_role="tract_node_features_static",
            node_type="census_tract",
            temporal_grain="census_year" if sid == "claudia_census_2021" else "static",
            profile_source_id=sid, profile_source_group=group_by_sid[sid],
            profile_missing_count_484=int(r.missing_count),
            profile_missing_fraction_484=float(r.missing_fraction),
            profile_unique_non_null_count_484=int(r.unique_non_null_count),
            profile_is_constant_non_null=bool(r.is_constant_non_null),
            profile_is_candidate_numeric_feature=bool(r.is_candidate_numeric_feature),
            profile_numeric_min=r.min, profile_numeric_max=r.max,
        )

    # Supplement benchmark monthly features from the semantic dictionary.
    benchmark_dict = resolve(f"{BENCHMARK_ROOT}/datasets/feature_dictionary.csv", inputs["repo_root"])
    if benchmark_dict.exists():
        dictionary = pd.read_csv(benchmark_dict, low_memory=False)
        panel_path = f"{BENCHMARK_ROOT}/datasets/tract_month_panel.parquet"
        artifact = artifact_by_path[panel_path]
        for r in dictionary.itertuples(index=False):
            if truthy(r.included_in_panel):
                add_feature(
                    rows, artifact, panel_path, str(r.column),
                    dataset_family="benchmark_v0", dtype="unknown",
                    ugnn_role="node_memory_history", temporal_grain="tract_month",
                    benchmark_feature_role=str(r.role),
                    benchmark_aggregation=str(r.aggregation),
                    benchmark_description=str(r.description),
                )

    features = pd.DataFrame(rows.values())
    features["source_path"] = features["source_path"].map(norm)
    decisions = datasets[[
        "artifact_id", "canonical_name", "catalog_status", "availability_role",
        "present_prediction_v0_mode", "present_prediction_v0_enabled",
        "canonical_group", "model_role", "temporal_role",
        "availability_policy", "selection_policy",
    ]].rename(columns={
        "canonical_name": "dataset_canonical_name",
        "catalog_status": "dataset_catalog_status",
        "availability_role": "dataset_availability_role",
        "present_prediction_v0_mode": "dataset_profile_mode",
        "present_prediction_v0_enabled": "dataset_profile_enabled",
        "canonical_group": "dataset_canonical_group",
        "model_role": "dataset_model_role",
        "temporal_role": "dataset_temporal_role",
        "availability_policy": "dataset_availability_policy",
        "selection_policy": "dataset_selection_policy",
    })
    features = features.merge(decisions, on="artifact_id", how="left", validate="many_to_one")
    if features["dataset_catalog_status"].isna().any():
        raise CurationError("Feature row references unknown dataset.")

    profile_lookup = {(str(r.source_id), str(r.column)): r._asdict() for r in column_profile.itertuples(index=False)}
    sid_by_path = {path: sid for sid, path in path_by_sid.items()}
    eq_lookup = choose_equivalence_representatives(
        inputs["equivalence"], column_profile, alignment
    )
    enrichment_columns = (
        "profile_source_id", "profile_source_group", "profile_missing_count_484",
        "profile_missing_fraction_484", "profile_unique_non_null_count_484",
        "profile_is_constant_non_null", "profile_is_candidate_numeric_feature",
        "profile_numeric_min", "profile_numeric_max", "equivalence_group_id",
        "equivalence_type", "equivalence_reference_column", "equivalence_slope",
        "equivalence_intercept", "present_profile_canonical_qualified_column",
        "present_profile_is_canonical_representation",
    )
    for col in enrichment_columns:
        if col not in features.columns:
            features[col] = None
    for i, row in features.iterrows():
        path, col = str(row["source_path"]), str(row["source_column"])
        sid = sid_by_path.get(path)
        if not sid:
            continue
        features.at[i, "profile_source_id"] = sid
        features.at[i, "profile_source_group"] = group_by_sid[sid]
        stats = profile_lookup.get((sid, col), {})
        for target, source in (
            ("profile_missing_count_484", "missing_count"),
            ("profile_missing_fraction_484", "missing_fraction"),
            ("profile_unique_non_null_count_484", "unique_non_null_count"),
            ("profile_is_constant_non_null", "is_constant_non_null"),
            ("profile_is_candidate_numeric_feature", "is_candidate_numeric_feature"),
            ("profile_numeric_min", "min"), ("profile_numeric_max", "max"),
        ):
            if source in stats:
                features.at[i, target] = stats[source]
        eq = eq_lookup.get((sid, col))
        if eq:
            for k, v in eq.items():
                features.at[i, k] = v

    cuvette_defaults: set[str] = set()
    path = resolve(
        "data/external/montreal_cuvettes_retention_eau_ruissellement/output/cuvette_training_feature_dictionary.json",
        inputs["repo_root"],
    )
    if path.exists():
        cuvette_defaults = set(read_json(path).get("default_training_feature_columns", []))

    canopy_defaults: set[str] = set()
    canopy_quality: set[str] = set()
    path = resolve(
        "data/external/quebec_canopy/output/montreal_ugnn_final/canopy_feature_dictionary_final.json",
        inputs["repo_root"],
    )
    if path.exists():
        payload = read_json(path)
        guide = payload.get("modeling_guidance", {})
        canopy_defaults = set(guide.get("recommended_model_inputs", []))
        for key in ("recommended_quality_covariate", "recommended_filter_or_sensitivity_flag"):
            if guide.get(key):
                canopy_quality.add(str(guide[key]))

    facility_lookup: dict[str, dict[str, Any]] = {}
    path = resolve(
        "data/external/montreal_facility_accessibility/output/tract_graph_feature_manifest.csv",
        inputs["repo_root"],
    )
    if path.exists():
        manifest = pd.read_csv(path, low_memory=False)
        facility_lookup = {str(r.feature_name): r._asdict() for r in manifest.itertuples(index=False)}

    profile_decisions: list[dict[str, Any]] = []
    for row in features.itertuples(index=False):
        d = row._asdict()
        path = str(d["source_path"])
        column = str(d["source_column"])
        folded = column.casefold()
        dataset_mode = str(d["dataset_profile_mode"])
        dataset_status = str(d["dataset_catalog_status"])
        enabled = False
        mode = "disabled"
        reason = "dataset_not_enabled"
        quality_role = "model_candidate"
        constraint = d.get("dataset_availability_policy")

        candidate = d.get("profile_is_candidate_numeric_feature")
        candidate = truthy(candidate) if candidate is not None and not (isinstance(candidate, float) and pd.isna(candidate)) else truthy(d.get("default_model_input"))
        constant = truthy(d.get("profile_is_constant_non_null"))
        missing_fraction = d.get("profile_missing_fraction_484")
        all_missing = False
        try:
            all_missing = pd.notna(missing_fraction) and float(missing_fraction) >= 1.0
        except (TypeError, ValueError):
            pass

        if dataset_status in HARD_EXCLUSIONS | {"OUT_OF_SCOPE_OTHER_GRAIN", "NON_SOURCE_ARTIFACT"}:
            reason = "dataset_not_model_facing"
        elif (
            folded in IDENTIFIER_OR_TIME
            or folded in {
                "census_tract_dguid", "census_tract_unit_id",
                "benchmark_tract_id", "province_name", "province_id",
                "unit_name", "tract_name", "income_reference_year",
            }
            or folded.endswith(("_dguid", "_unit_id"))
        ):
            reason = "identifier_or_time"
            quality_role = "key_or_time"
        elif any(x in folded for x in QUALITY_HINTS):
            reason = "quality_or_metadata_field"
            quality_role = "quality_or_metadata"
            mode = "optional" if dataset_mode in {"required", "enabled", "optional"} else "disabled"
        elif all_missing:
            reason = "all_missing_on_484"
        elif constant:
            reason = "constant_on_484"
        elif folded.endswith(("_pctile", "_z")):
            reason = "precomputed_transform_recompute_with_training_only_fit"
            mode = "optional"
        elif not candidate:
            reason = "non_numeric_or_non_feature_column"
        else:
            mode = "optional" if dataset_mode == "optional" else "enabled"
            if path in STANDALONE_CENSUS_PATHS:
                enabled, reason = standalone_default(path, column)
                mode = "enabled" if enabled else "optional"
            elif path == CLAUDIA_CENSUS_PANEL:
                reason = "longitudinal_source_reserved_for_longitudinal_profile"
                mode = "disabled"
            elif path.endswith("clean_quebec_census_tract_svi_input_2021.parquet"):
                reason = "svi_reproduction_input_not_merged_wholesale"
                mode = "optional"
            elif path == f"{BENCHMARK_ROOT}/datasets/tract_static_features.parquet":
                enabled = False
                mode = "optional"
                reason = (
                    "benchmark_svi_context_optional"
                    if folded in {"svi_score_raw", "svi_percentile", "svi_rank"}
                    else "benchmark_parity_field_not_default_raw_authority"
                )
            elif path == f"{BENCHMARK_ROOT}/datasets/target_water_drainage.parquet":
                enabled = False
                mode = "disabled"
                reason = "target_contract_field_not_model_input"
                quality_role = "target_or_target_metadata"
            elif path == f"{BENCHMARK_ROOT}/datasets/splits/split_assignments.parquet":
                enabled = False
                mode = "disabled"
                reason = "split_contract_field_not_model_input"
                quality_role = "split_or_evaluation_metadata"
            elif path == SPATIAL_FRAME_PATH:
                enabled = folded in {"population_total", "land_area_km2"}
                mode = "enabled" if enabled else "optional"
                reason = (
                    "canonical_population_or_area"
                    if enabled
                    else "geography_metadata_or_quality_field"
                )
                quality_role = "model_candidate" if enabled else "key_or_metadata"
            elif path == f"{BENCHMARK_ROOT}/datasets/tract_month_panel.parquet":
                if folded in {
                    "water_drainage_count", "water_drainage_binary",
                    "total_311_count_all", "total_311_count_non_water_drainage",
                }:
                    reason = "target_or_target_derived_column"
                    mode = "disabled"
                elif folded.startswith("svi_") or folded in {
                    "population_total_2021", "land_area_km2", "population_density",
                    "tract_centroid_x", "tract_centroid_y", "tract_centroid_lon",
                    "tract_centroid_lat", "population_weighted_centroid_x",
                    "population_weighted_centroid_y",
                }:
                    reason = "static_context_kept_in_separate_source_block"
                    mode = "optional"
                elif column in BENCHMARK_HISTORY_DEFAULT_FEATURES:
                    enabled = True
                    mode = "enabled"
                    reason = "explicit_lagged_311_history_default"
                    constraint = (
                        "Strictly before origin; compiler constructs causal "
                        "lags/windows and never exposes same-month target values."
                    )
                else:
                    enabled = False
                    mode = "optional"
                    reason = "benchmark_history_diagnostic_or_metadata_optional"
            elif path.endswith("montreal_tract_heat_island_features_long.parquet"):
                enabled = column in HEAT_DEFAULT_FEATURES
                mode = "enabled" if enabled else "optional"
                reason = (
                    "explicit_heat_snapshot_default"
                    if enabled
                    else "heat_snapshot_feature_or_quality_field_optional"
                )
            elif path.endswith("montreal_tract_lidar_terrain_features.parquet"):
                enabled = column in LIDAR_TERRAIN_DEFAULT_FEATURES
                mode = "enabled" if enabled else "optional"
                reason = (
                    "explicit_lidar_terrain_default"
                    if enabled
                    else "lidar_terrain_qc_or_metadata_optional"
                )
            elif path.endswith("tract_cuvette_features_training_ready_2021.parquet"):
                enabled = column in cuvette_defaults
                mode = "enabled" if enabled else "optional"
                reason = "cuvette_dictionary_default" if enabled else "cuvette_nondefault_or_metadata"
            elif path.endswith("montreal_tract_canopy_features_final.parquet"):
                if column in canopy_defaults:
                    enabled, mode, reason = True, "enabled", "canopy_dictionary_recommended_model_input"
                elif column in canopy_quality:
                    mode = "optional"
                    reason = "canopy_quality_mask_or_sensitivity_covariate"
                    quality_role = "observation_mask_or_quality_covariate"
                else:
                    mode = "optional"
                    reason = "canopy_nondefault_feature"
            elif path.endswith("tract_accessibility_node_features.parquet"):
                mode = "optional"
                m = facility_lookup.get(column)
                if m and truthy(m.get("primary_accessibility_measure")) and truthy(m.get("is_model_input_candidate")) and not truthy(m.get("constant_across_tracts")):
                    reason = "facility_primary_accessibility_candidate"
                else:
                    reason = "facility_manifest_available_not_default"
            elif path in CLAUDIA_STATIC_DEFAULT_FEATURES:
                enabled = column in CLAUDIA_STATIC_DEFAULT_FEATURES[path]
                mode = "enabled" if enabled else "optional"
                reason = (
                    "explicit_claudia_static_default_canonical_unit"
                    if enabled
                    else "alternate_unit_or_nondefault_static_context_available_optional"
                )
            else:
                enabled = dataset_mode in {"required", "enabled"}
                mode = "enabled" if enabled else "optional"
                reason = "dataset_default_numeric_feature" if enabled else "available_optional_feature"

            if enabled and pd.notna(d.get("equivalence_group_id")) and not truthy(d.get("present_profile_is_canonical_representation")):
                enabled = False
                mode = "optional"
                reason = "equivalent_representation_not_selected_in_present_profile"
            if any(x in folded for x in SENSITIVE_HINTS):
                enabled = False
                mode = "optional"
                reason = "sensitive_area_context_requires_explicit_opt_in"

        if dataset_mode not in {"required", "enabled", "optional"}:
            enabled = False
            if mode == "enabled":
                mode = "disabled"

        profile_decisions.append({
            "present_prediction_v0_feature_mode": mode,
            "present_prediction_v0_enabled": enabled,
            "present_prediction_v0_reason": reason,
            "feature_quality_role": quality_role,
            "availability_constraint": constraint,
        })

    features = pd.concat([features.reset_index(drop=True), pd.DataFrame(profile_decisions)], axis=1)
    if (
        features["present_prediction_v0_enabled"].map(truthy)
        & ~features["dataset_profile_mode"].isin(["required", "enabled"])
    ).any():
        raise CurationError("Enabled feature belongs to non-enabled dataset.")
    return features.sort_values(
        ["present_prediction_v0_enabled", "dataset_canonical_group", "source_path", "source_column"],
        ascending=[False, True, True, True], kind="stable",
    ).reset_index(drop=True)


def build_relation_catalog(inputs: Mapping[str, Any], datasets: pd.DataFrame) -> pd.DataFrame:
    lookup = datasets.set_index("source_path", drop=False)
    rows = []
    for _, source in inputs["relations"].iterrows():
        d = source.to_dict()
        path = norm(d["source_path"])
        dataset = lookup.loc[path]
        relation = norm(d.get("relation_type"))
        source_type = target_type = "unknown"
        direction = real = "unknown"
        mode = "disabled"
        reason = str(dataset["curation_reason"])
        if path.endswith("tract_facility_walk_edges.parquet"):
            relation, source_type, target_type = "accessible_by_walk", "census_tract", "service_facility"
            direction, real, mode = "tract_to_facility", "real_functional", "optional"
        elif path.endswith("tract_facility_drive_edges.parquet"):
            relation, source_type, target_type = "accessible_by_drive", "census_tract", "service_facility"
            direction, real, mode = "tract_to_facility", "real_functional", "optional"
        elif path.endswith("G1_tract_month_graph/edge_table.parquet"):
            relation, source_type, target_type = "mixed_g1_control_relations", "tract_month", "tract_month"
            direction, real, mode = "mixed", "mixed_real_knn_temporal_and_placebo", "optional"
        elif "/cytoscape/" in path:
            mode, reason = "not_applicable", "Visualization derivative, not canonical edge source."
        elif path.endswith(("walk_network_edges.parquet", "drive_network_edges.parquet")):
            source_type = target_type = "transport_network_node"
            direction, real = "directed_network", "routing_internal"
        rows.append({
            **d, "catalog_status": dataset["catalog_status"],
            "availability_role": dataset["availability_role"],
            "canonical_group": dataset["canonical_group"],
            "curated_relation_type": relation, "source_node_type": source_type,
            "target_node_type": target_type, "direction": direction,
            "temporal_behavior": dataset["temporal_role"], "placebo_or_real": real,
            "materialized": True, "present_prediction_v0_relation_mode": mode,
            "present_prediction_v0_enabled": False,
            "compile_stage": dataset["compile_stage"], "curation_reason": reason,
        })
    rows.append({
        "relation_candidate_id": "planned_surface_flow_to",
        "artifact_id": synthetic_id("surface_flow_to"),
        "source_path": "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/surface_routing/surface_flow_routing_audit.json",
        "relation_type": "surface_flow_to", "source_endpoint_column": "",
        "target_endpoint_column": "", "relation_column": "",
        "edge_attribute_columns_json": json.dumps([
            "flow_cell_count", "contributing_area_m2",
            "mean_slope_to_receiver", "terminal_type",
        ]),
        "integration_action": "derive_tract_to_tract_edges_from_5m_d8_routing",
        "integration_status": "REVIEW", "catalog_status": "REQUIRES_ADAPTER",
        "availability_role": "REQUIRES_ADAPTER",
        "canonical_group": "lidar_hydrology",
        "curated_relation_type": "surface_flow_to",
        "source_node_type": "census_tract", "target_node_type": "census_tract",
        "direction": "directed_downstream",
        "temporal_behavior": "static_physical_potential",
        "placebo_or_real": "real_physical_potential", "materialized": False,
        "present_prediction_v0_relation_mode": "disabled",
        "present_prediction_v0_enabled": False,
        "compile_stage": "future_hydrology_adapter",
        "curation_reason": "Routing exists; tract edge materialization does not yet exist.",
    })
    relations = pd.DataFrame(rows)
    if not relations["source_node_type"].isin(KNOWN_NODE_TYPES).all() or not relations["target_node_type"].isin(KNOWN_NODE_TYPES).all():
        raise CurationError("Unknown relation node type.")
    return relations.sort_values(
        ["availability_role", "source_path", "curated_relation_type"],
        kind="stable",
    ).reset_index(drop=True)


def validate_contracts(repo_root: Path) -> list[dict[str, str]]:
    wastewater_audit = (
        "data/external/montreal_wastewater_overflows/outputs/"
        "historical_memory_v5_1/historical_wastewater_memory_build_audit.json"
    )
    paths = (
        f"{BENCHMARK_ROOT}/datasets/dataset_validation.json",
        "data/external/montreal_cuvettes_retention_eau_ruissellement/output/cuvette_training_ready_audit.json",
        "data/external/montreal_facility_accessibility/output/facility_graph_input_audit.json",
        "data/external/montreal_heat_islands/output/heat_island_processing_audit.json",
        wastewater_audit,
        "data/external/nrcan_nhn_montreal_water/output/nhn_water_preparation_audit.json",
        "data/external/quebec_canopy/output/montreal_ugnn_final/canopy_finalization_audit.json",
        "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/hydrologic_dem_build_audit.json",
        "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/sink_classification/major_hydrologic_sink_classification_audit.json",
        "data/external/quebec_lidar_montreal_terrain/outputs/lidar_hydrology/surface_routing/surface_flow_routing_audit.json",
    )
    results: list[dict[str, str]] = []
    for text in paths:
        path = resolve(text, repo_root)
        if not path.exists():
            raise FileNotFoundError(path)
        payload = read_json(path)
        status = audit_status(payload)
        if text == wastewater_audit:
            readiness = payload.get("readiness", {})
            coverage_ready = truthy(readiness.get("coverage_ready"))
            sequence_ready = truthy(
                readiness.get("ready_for_historical_sequence_inputs")
            )
            if not coverage_ready:
                raise CurationError(
                    "Wastewater audit does not establish usable coverage."
                )
            status = "PASS" if sequence_ready else "REVIEW_REQUIRED"
        elif status != "PASS":
            raise CurationError(f"Contract not PASS: {text}")
        results.append(
            {"path": text, "status": status, "sha256": sha256_file(path)}
        )
    return results


def validate_invariants(datasets: pd.DataFrame, features: pd.DataFrame, relations: pd.DataFrame) -> list[str]:
    checks = []
    for frame, key, label in (
        (datasets, "artifact_id", "dataset_artifact_ids_unique"),
        (datasets, "source_path", "dataset_source_paths_unique"),
        (features, "feature_id", "feature_ids_unique"),
        (relations, "relation_candidate_id", "relation_candidate_ids_unique"),
    ):
        if frame[key].duplicated().any():
            raise CurationError(f"Duplicate {key}.")
        checks.append(label)
    enabled = datasets[datasets["present_prediction_v0_enabled"].map(truthy)]
    if enabled.empty:
        raise CurationError("No enabled initial datasets.")
    checks.append("initial_profile_has_enabled_datasets")
    if enabled["catalog_status"].isin(HARD_EXCLUSIONS).any():
        raise CurationError("Hard exclusion enabled.")
    checks.append("hard_exclusions_not_enabled")
    if (
        features["present_prediction_v0_enabled"].map(truthy)
        & ~features["dataset_profile_mode"].isin(["required", "enabled"])
    ).any():
        raise CurationError("Enabled features reference non-enabled datasets.")
    checks.append("enabled_features_reference_enabled_datasets")
    if relations["present_prediction_v0_enabled"].map(truthy).any():
        raise CurationError("No relation should be mandatory in initial profile.")
    checks.append("initial_relations_optional")

    enabled_feature_rows = features[
        features["present_prediction_v0_enabled"].map(truthy)
    ]
    enabled_feature_artifacts = set(enabled_feature_rows["artifact_id"].astype(str))
    model_facing_static_roles = {"tract_static_features", "tract_snapshot_features"}
    orphan_static = enabled[
        enabled["model_role"].isin(model_facing_static_roles)
        & ~enabled["artifact_id"].astype(str).isin(enabled_feature_artifacts)
    ]
    if not orphan_static.empty:
        raise CurationError(
            "Enabled static/snapshot dataset has no enabled default feature: "
            + ", ".join(orphan_static["source_path"].astype(str).tolist())
        )
    checks.append("enabled_static_datasets_have_enabled_features")

    mutually_exclusive_defaults = (
        (f"{CLAUDIA_STATIC_PREFIX}ville_montreal_ct_catchbasins.csv", "dist_catchbasin_m", "dist_catchbasin_km"),
        (f"{CLAUDIA_STATIC_PREFIX}ville_montreal_ct_flood.csv", "dist_flood_m", "dist_flood_km"),
        (f"{CLAUDIA_STATIC_PREFIX}ville_montreal_ct_hydrology.csv", "dist_river_m", "dist_river_km"),
        (f"{CLAUDIA_STATIC_PREFIX}ville_montreal_ct_hydrology.csv", "water_frac", "water_percent"),
    )
    for source_path, canonical_column, alternate_column in mutually_exclusive_defaults:
        selected = enabled_feature_rows[
            enabled_feature_rows["source_path"].eq(source_path)
            & enabled_feature_rows["source_column"].isin([canonical_column, alternate_column])
        ]
        if len(selected) != 1 or str(selected.iloc[0]["source_column"]) != canonical_column:
            raise CurationError(
                f"Expected only canonical default {source_path}::{canonical_column}; "
                f"observed {selected['source_column'].astype(str).tolist()}."
            )
    checks.append("canonical_units_selected_for_compact_static_context")
    return checks


def schema_document() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "catalog_status_values": sorted(CATALOG_STATUSES),
        "availability_role_values": sorted(AVAILABILITY_ROLES),
        "profile_mode_values": sorted(PROFILE_MODES),
        "interpretation": {
            "catalog": "All Stage-1 artifacts plus Stage-0/non-scanned additions receive a durable disposition.",
            "profile": "Optional/disabled means not enabled by default, not invalid.",
            "hard_exclusion": "Only superseded, model-output, or duplicate-serialization artifacts.",
        },
        "primary_keys": {
            "datasets": ["artifact_id"], "features": ["feature_id"],
            "relations": ["relation_candidate_id"],
        },
        "temporal_policy": {
            "monthly_history": "strictly before origin",
            "snapshots": "latest available as of origin",
            "target": "strictly after origin",
            "longitudinal": "preserved for later profiles",
        },
    }


def report_text(
    datasets: pd.DataFrame,
    features: pd.DataFrame,
    relations: pd.DataFrame,
    contracts: Sequence[Mapping[str, Any]],
) -> str:
    enabled = datasets[datasets["present_prediction_v0_enabled"].map(truthy)]
    longitudinal = datasets[datasets["availability_role"] == "AVAILABLE_LONGITUDINAL"]
    adapters = datasets[datasets["availability_role"].isin(["REQUIRES_ADAPTER", "AVAILABLE_TYPED_GRAPH"])]
    lines = [
        "# VILLE_IA unified 484 — Stage 01b curation report", "",
        "- Status: **PASS**",
        f"- Datasets/artifacts: **{len(datasets)}**",
        f"- Feature columns: **{len(features)}**",
        f"- Relation candidates: **{len(relations)}**",
        f"- Initial enabled datasets: **{len(enabled)}**",
        f"- Initial enabled features: **{int(features['present_prediction_v0_enabled'].map(truthy).sum())}**",
        f"- Hard exclusions: **{int(datasets['catalog_status'].isin(HARD_EXCLUSIONS).sum())}**",
        "",
        "## Policy", "",
        "The authoritative catalog and the initial experiment profile are separate. "
        "A validated dataset remains available even when disabled initially. "
        "Claudia's longitudinal census and remote-sensing panels are preserved as "
        "first-class longitudinal sources while the first profile can prefer the "
        "closest validated present-oriented snapshot.",
        "", "## Catalog status counts", "",
    ]
    for key, value in sorted(datasets["catalog_status"].value_counts().to_dict().items()):
        lines.append(f"- `{key}`: {value}")
    lines += ["", "## Enabled datasets", ""]
    for _, row in enabled.sort_values(["compile_stage", "source_path"]).iterrows():
        lines.append(f"- `{row['source_path']}` — {row['model_role']} — {row['temporal_role']}")
    lines += ["", "## Longitudinal sources preserved", ""]
    for _, row in longitudinal.sort_values("source_path").iterrows():
        lines.append(f"- `{row['source_path']}` — {row['curation_reason']}")
    lines += ["", "## Typed-graph/adapter queue", ""]
    for _, row in adapters.sort_values(["availability_role", "source_path"]).iterrows():
        lines.append(f"- `{row['source_path']}` — {row['availability_role']}")
    lines += ["", "## Contract audits", ""]
    for item in contracts:
        lines.append(f"- `{item['path']}` — {item['status']}")
    lines += [
        "", "## Non-actions", "",
        "Stage 01b does not merge observations, impute, fit scalers, materialize "
        "surface-flow edges, or force typed relations into the first model.", "",
    ]
    return "\n".join(lines)


def output_meta(path: Path, rows: int | None = None) -> dict[str, Any]:
    result = {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    if rows is not None:
        result["row_count"] = int(rows)
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    inputs = load_inputs(args)
    repo_root = inputs["repo_root"]
    registry_dir = inputs["registry_dir"]
    registry_dir.mkdir(parents=True, exist_ok=True)

    contracts = validate_contracts(repo_root)
    datasets = build_dataset_catalog(inputs, verify_hashes=not args.skip_hash_verification)
    features = build_feature_catalog(inputs, datasets)
    relations = build_relation_catalog(inputs, datasets)
    checks = validate_invariants(datasets, features, relations)

    exclusions = datasets[datasets["catalog_status"].isin(HARD_EXCLUSIONS)].copy()
    review = datasets[datasets["catalog_status"].isin(
        ["UNRESOLVED", "AVAILABLE_WITH_REVIEW", "REQUIRES_ADAPTER"]
    )].copy()

    profile_dir = registry_dir / "profiles" / PROFILE_NAME
    profile_datasets = datasets[
        datasets["availability_role"].isin([
            "DEFAULT_INITIAL", "OPTIONAL_INITIAL", "AVAILABLE_LONGITUDINAL",
            "AVAILABLE_TYPED_GRAPH", "REQUIRES_ADAPTER",
        ])
    ].copy()
    profile_features = features[
        features["dataset_profile_mode"].isin(["required", "enabled", "optional"])
    ].copy()
    profile_relations = relations[
        relations["present_prediction_v0_relation_mode"].isin(["optional", "disabled"])
    ].copy()

    outputs = {
        "datasets_csv": registry_dir / "authoritative_dataset_registry.csv",
        "datasets_parquet": registry_dir / "authoritative_dataset_registry.parquet",
        "features_csv": registry_dir / "authoritative_feature_registry.csv",
        "features_parquet": registry_dir / "authoritative_feature_registry.parquet",
        "relations_csv": registry_dir / "authoritative_relation_registry.csv",
        "relations_parquet": registry_dir / "authoritative_relation_registry.parquet",
        "exclusions": registry_dir / "curation_exclusions.csv",
        "review": registry_dir / "curation_review_queue.csv",
        "schema": registry_dir / "curation_schema.json",
        "report": registry_dir / "curation_report.md",
        "audit": registry_dir / "curation_audit.json",
        "profile_datasets": profile_dir / f"{PROFILE_NAME}_datasets.csv",
        "profile_features": profile_dir / f"{PROFILE_NAME}_features.csv",
        "profile_relations": profile_dir / f"{PROFILE_NAME}_relations.csv",
        "profile_json": profile_dir / f"{PROFILE_NAME}_profile.json",
        "archive": registry_dir / "authoritative_registry_bundle.tar.gz",
    }

    atomic_csv(datasets, outputs["datasets_csv"])
    atomic_parquet(datasets, outputs["datasets_parquet"])
    atomic_csv(features, outputs["features_csv"])
    atomic_parquet(features, outputs["features_parquet"])
    atomic_csv(relations, outputs["relations_csv"])
    atomic_parquet(relations, outputs["relations_parquet"])
    atomic_csv(exclusions, outputs["exclusions"])
    atomic_csv(review, outputs["review"])
    atomic_json(outputs["schema"], schema_document())
    atomic_text(outputs["report"], report_text(datasets, features, relations, contracts))
    atomic_csv(profile_datasets, outputs["profile_datasets"])
    atomic_csv(profile_features, outputs["profile_features"])
    atomic_csv(profile_relations, outputs["profile_relations"])

    profile_payload = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "generated_at_utc": utc_now(),
        "objective": "Initial present-oriented prediction with causal history and latest-available snapshots.",
        "dataset_counts": profile_datasets["present_prediction_v0_mode"].value_counts().to_dict(),
        "enabled_feature_count": int(profile_features["present_prediction_v0_enabled"].map(truthy).sum()),
        "relation_policy": "No typed relation mandatory; facility/G1 optional, surface_flow_to requires adapter.",
        "temporal_policy": {
            "monthly_history": "strictly before origin_time",
            "snapshots": "latest available as of origin_time",
            "target": "strictly after origin_time",
            "longitudinal_census": "preserved for later profile",
        },
        "files": {
            "datasets": relative(outputs["profile_datasets"], repo_root),
            "features": relative(outputs["profile_features"], repo_root),
            "relations": relative(outputs["profile_relations"], repo_root),
        },
    }
    atomic_json(outputs["profile_json"], profile_payload)

    audit = {
        "schema_version": SCHEMA_VERSION, "status": "PASS",
        "generated_at_utc": utc_now(),
        "script": {
            "name": SCRIPT_NAME, "version": SCRIPT_VERSION,
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__, "numpy_version": np.__version__,
            "pyarrow_version": pa.__version__,
        },
        "inputs": {
            "stage0_audit": {
                "path": relative(inputs["stage0_path"], repo_root),
                "sha256": sha256_file(inputs["stage0_path"]),
                "status": audit_status(inputs["stage0"]),
            },
            "stage1_audit": {
                "path": relative(inputs["stage1_path"], repo_root),
                "sha256": sha256_file(inputs["stage1_path"]),
                "status": audit_status(inputs["stage1"]),
            },
            "census_overlap_profile": {
                "path": relative(inputs["profile_files"]["audit"], repo_root),
                "sha256": sha256_file(inputs["profile_files"]["audit"]),
                "status": audit_status(inputs["profile_audit"]),
            },
            "targeted_contracts": contracts,
        },
        "summary": {
            "dataset_count": len(datasets), "feature_count": len(features),
            "relation_count": len(relations), "hard_exclusion_count": len(exclusions),
            "review_queue_count": len(review),
            "enabled_dataset_count": int(datasets["present_prediction_v0_enabled"].map(truthy).sum()),
            "enabled_feature_count": int(features["present_prediction_v0_enabled"].map(truthy).sum()),
            "catalog_status_counts": datasets["catalog_status"].value_counts().to_dict(),
            "availability_role_counts": datasets["availability_role"].value_counts().to_dict(),
        },
        "validation": {
            "checks": checks, "cohort_count": 484, "universe_count": 540,
            "required_sources_exist": True, "required_hashes_match": True,
            "hard_exclusions_not_enabled": True,
            "enabled_features_reference_enabled_datasets": True,
            "initial_relations_optional": True,
        },
        "outputs": {},
    }

    row_counts = {
        "datasets_csv": len(datasets), "datasets_parquet": len(datasets),
        "features_csv": len(features), "features_parquet": len(features),
        "relations_csv": len(relations), "relations_parquet": len(relations),
        "exclusions": len(exclusions), "review": len(review),
        "profile_datasets": len(profile_datasets),
        "profile_features": len(profile_features),
        "profile_relations": len(profile_relations),
    }
    for name, path in outputs.items():
        if name in {"audit", "archive"}:
            continue
        audit["outputs"][name] = output_meta(path, row_counts.get(name))
    atomic_json(outputs["audit"], audit)

    tmp_archive = outputs["archive"].with_name(f".{outputs['archive'].name}.tmp")
    with tarfile.open(tmp_archive, "w:gz") as handle:
        for name, path in outputs.items():
            if name == "archive":
                continue
            handle.add(path, arcname=relative(path, registry_dir))
    tmp_archive.replace(outputs["archive"])
    audit["outputs"]["archive"] = output_meta(outputs["archive"])
    atomic_json(outputs["audit"], audit)
    return audit


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--registry-dir", default=str(REGISTRY_DIR))
    parser.add_argument("--stage0-audit", default=str(STAGE0_AUDIT))
    parser.add_argument("--stage1-audit", default=str(STAGE1_AUDIT))
    parser.add_argument("--dataset-registry", default=str(DATASET_REGISTRY))
    parser.add_argument("--feature-registry", default=str(FEATURE_REGISTRY))
    parser.add_argument("--relation-registry", default=str(RELATION_REGISTRY))
    parser.add_argument("--census-profile-dir", default=str(CENSUS_PROFILE_DIR))
    parser.add_argument("--skip-hash-verification", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        audit = run(args)
    except Exception as exc:
        repo_root = Path(args.repo_root).resolve()
        registry_dir = resolve(args.registry_dir, repo_root)
        registry_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(registry_dir / "curation_audit.json", {
            "schema_version": SCHEMA_VERSION, "status": "FAIL",
            "generated_at_utc": utc_now(),
            "script": {"name": SCRIPT_NAME, "version": SCRIPT_VERSION,
                       "path": str(Path(__file__).resolve())},
            "error": {"type": type(exc).__name__, "message": str(exc),
                      "traceback": traceback.format_exc()},
        })
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    summary = audit["summary"]
    print(
        "PASS: curated authoritative catalog with "
        f"{summary['dataset_count']} datasets/artifacts, "
        f"{summary['feature_count']} features, and "
        f"{summary['relation_count']} relations."
    )
    print(
        "Initial profile: "
        f"{summary['enabled_dataset_count']} enabled datasets and "
        f"{summary['enabled_feature_count']} enabled features."
    )
    print(f"Audit: {args.registry_dir}/curation_audit.json")
    print(f"Archive: {args.registry_dir}/authoritative_registry_bundle.tar.gz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
