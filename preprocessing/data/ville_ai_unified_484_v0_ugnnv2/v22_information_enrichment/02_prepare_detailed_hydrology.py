#!/usr/bin/env python3
"""Prepare detailed tract hydrology and physical relations for G2.2.

Repository target
-----------------
    data/ville_ai_unified_484_v0_ugnnv2/v22_information_enrichment/
        02_prepare_detailed_hydrology.py

This additive stage converts the sealed Montréal LiDAR hydrology products into
model-independent artifacts for the frozen 484-tract cohort. It does not alter
the G2/G2.1 materialization, model inputs, targets, or split assignments.

The stage produces:

* one static hydrological feature row per frozen tract;
* an explicit observed-value mask;
* a directed D8 surface-flow relation between frozen tracts;
* a symmetric directed shared-cuvette relation;
* feature, relation, source, statistics, and validation contracts.

The D8 relation is not ordinary polygon adjacency. An edge ``u -> v`` exists
only when at least one validated D8 source-cell/receiver-cell link crosses from
tract ``u`` into tract ``v``. Links leaving the 484-node cohort are retained as
tract-level external-outflow features but are not materialized as graph edges.

The shared-cuvette relation is derived from reconstructed physical cuvettes.
For every physical cuvette intersecting at least two frozen tracts, all tract
pairs receive symmetric relation support. Tiny positive-area intersections are
preserved exactly as accepted by the sealed cuvette source contract.

Important interpretation limits
-------------------------------
These artifacts represent terrain-based overland routing and mapped surface
storage. They do not represent underground sewers, culverts, pumps, rainfall
forcing, infiltration, hydraulic backwater, or observed inundation.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import pyarrow  # noqa: F401 - required by pandas/geopandas parquet I/O
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from shapely.geometry.base import BaseGeometry
    from shapely.validation import make_valid
except ImportError as exc:  # pragma: no cover - environment failure
    raise SystemExit(
        "Missing dependency. Activate the project environment containing pandas, "
        "numpy, pyarrow, geopandas, shapely, and rasterio."
    ) from exc


SCRIPT_NAME = "02_prepare_detailed_hydrology.py"
SCRIPT_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"
STAGE_NAME = "G2.2 detailed hydrology preparation"

EXPECTED_FROZEN_TRACTS = 484
EXPECTED_TRACT_UNIVERSE = 540
EXPECTED_GRID_WIDTH = 8456
EXPECTED_GRID_HEIGHT = 6534
EXPECTED_GRID_RESOLUTION_M = 5.0
EXPECTED_CELL_AREA_M2 = 25.0
EXPECTED_VALID_DOMAIN_CELLS = 23_739_812
EXPECTED_CUVETTE_INTERSECTION_ROWS = 418_095
EXPECTED_RESIDUAL_COMPONENT_ROWS = 73
EXPECTED_RESIDUAL_PARENT_BASIN_ROWS = 67

RELEASE_ROOT = Path("data/ville_ai_unified_484_v0_ugnnv2")
WORKSPACE_ROOT = RELEASE_ROOT / "v22_information_enrichment"
HYDROLOGY_DIRNAME = "hydrology"
METADATA_DIRNAME = "metadata"

COHORT_PATH = RELEASE_ROOT / "geography/claudia_city_montreal_484_cohort.parquet"
TRACT_UNIVERSE_GEOMETRY_PATH = (
    RELEASE_ROOT / "geography/tract_universe_540_geometries.parquet"
)
BASE_STATIC_FEATURES_PATH = (
    RELEASE_ROOT
    / "materialized/present_prediction_v0/features/tract_static_features.parquet"
)

LIDAR_ROOT = Path("data/external/quebec_lidar_montreal_terrain")
LIDAR_HYDRO_ROOT = LIDAR_ROOT / "outputs/lidar_hydrology"
HYDROLOGIC_DEM_AUDIT_PATH = LIDAR_HYDRO_ROOT / "hydrologic_dem_build_audit.json"
SINK_AUDIT_PATH = (
    LIDAR_HYDRO_ROOT
    / "sink_classification/major_hydrologic_sink_classification_audit.json"
)
ROUTING_AUDIT_PATH = (
    LIDAR_HYDRO_ROOT / "surface_routing/surface_flow_routing_audit.json"
)

FILL_DEPTH_PATH = (
    LIDAR_HYDRO_ROOT / "rasters/montreal_depression_fill_depth_5m.tif"
)
PRESERVED_BASIN_MASK_PATH = (
    LIDAR_HYDRO_ROOT / "rasters/montreal_preserved_sink_basin_mask_5m.tif"
)
FLOW_DIRECTION_PATH = (
    LIDAR_HYDRO_ROOT
    / "surface_routing/montreal_d8_flow_direction_5m.tif"
)
SLOPE_TO_RECEIVER_PATH = (
    LIDAR_HYDRO_ROOT
    / "surface_routing/montreal_d8_slope_to_receiver_5m.tif"
)
ACCUMULATION_PATH = (
    LIDAR_HYDRO_ROOT
    / "surface_routing/montreal_d8_flow_accumulation_cells_5m.tif"
)
CONTRIBUTING_AREA_PATH = (
    LIDAR_HYDRO_ROOT
    / "surface_routing/montreal_d8_contributing_area_m2_5m.tif"
)
TERMINAL_TYPE_PATH = (
    LIDAR_HYDRO_ROOT
    / "surface_routing/montreal_d8_terminal_type_5m.tif"
)
RESIDUAL_COMPONENTS_PATH = (
    LIDAR_HYDRO_ROOT
    / "sink_classification/major_hydrologic_sink_components.parquet"
)
RESIDUAL_PARENT_BASINS_PATH = (
    LIDAR_HYDRO_ROOT
    / "sink_classification/major_hydrologic_sink_parent_basins.parquet"
)

CUVETTE_ROOT = Path("data/external/montreal_cuvettes_retention_eau_ruissellement")
CUVETTE_INTERSECTIONS_PATH = (
    CUVETTE_ROOT / "output/physical_cuvette_tract_intersections_2021.parquet"
)
CUVETTE_AUDIT_PATH = (
    CUVETTE_ROOT / "output/physical_cuvette_reconstruction_audit.json"
)

NHN_ROOT = Path("data/external/nrcan_nhn_montreal_water")
NHN_WATER_MASK_PATH = NHN_ROOT / "output/montreal_nhn_water_mask_dissolved.parquet"
NHN_AUDIT_PATH = NHN_ROOT / "output/nhn_water_preparation_audit.json"

TRACT_FEATURES_FILENAME = "tract_hydrology_features.parquet"
TRACT_MASK_FILENAME = "tract_hydrology_observed_mask.parquet"
D8_RELATION_FILENAME = "d8_surface_flow_relation.parquet"
CUVETTE_RELATION_FILENAME = "shared_cuvette_relation.parquet"
FEATURE_SCHEMA_FILENAME = "hydrology_feature_schema.json"
RELATION_MANIFEST_FILENAME = "hydrology_relation_manifest.json"
PREPARATION_AUDIT_FILENAME = "hydrology_preparation_audit.json"
VARIABLE_STATS_FILENAME = "hydrology_variable_stats.csv"
SOURCE_INVENTORY_FILENAME = "hydrology_source_inventory.csv"

IDENTITY_COLUMNS = (
    "zone_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
)

EXPECTED_SOURCE_HASHES: dict[Path, str] = {
    COHORT_PATH: "7bc1c762349bc3e8fd1087e49f5b2e20d192ae0d355c000ba060f1f2ac621bc9",
    TRACT_UNIVERSE_GEOMETRY_PATH: "d1081f1c85a057078a9adacc8e72257a5882981dd0e807245242c6363bfeaed7",
    BASE_STATIC_FEATURES_PATH: "0f510eb9acfbb891c1fcd28be16dd1e0f879b3c666f08b2985cbfbf2d218c23e",
    HYDROLOGIC_DEM_AUDIT_PATH: "9d6adc0710f72e0066385c54fd313b63914e3ec55eb2079dbed54b7d15efe913",
    SINK_AUDIT_PATH: "8c5329127c4f88b8966219cc21c1b283aa8deed8a5c7a73a4c82a1c77cea839b",
    ROUTING_AUDIT_PATH: "bb08b771aa0bca4e18d8177285da01e3c21b0f126684c34d2b3befe659b84c85",
    FILL_DEPTH_PATH: "e48da71d3b8e086f962454743dc65ca8ed997df53620f6000656d19155e03703",
    PRESERVED_BASIN_MASK_PATH: "1fcb194362db35ea8ce802b863b928d4b076a563cd424c78e1258166a6ab671d",
    FLOW_DIRECTION_PATH: "f22df86a92436ab2af3f319c56542c9e5fa4b470e9277758e77b0457cc82803d",
    SLOPE_TO_RECEIVER_PATH: "25066a6241b5a197105a69fe5e147b4996eaf685cedab37b6b6b7b131246159b",
    ACCUMULATION_PATH: "eab92e18f558de78195c18fe24324d36f281b5a300057ddd1477286ba8b64eb6",
    CONTRIBUTING_AREA_PATH: "371a95c5b0b466e73f6e1f903482f36c7e1b9192dd3388887b10e8d1d8cabe9b",
    TERMINAL_TYPE_PATH: "3f865baffc4a404d3de659990e19b2d36a51c48543b93165d7eb9d42d456f21b",
    RESIDUAL_COMPONENTS_PATH: "e519635598fe5f47c0e2cefd56fea71bf65a8e1274c9dbaf26e710368e23aefe",
    RESIDUAL_PARENT_BASINS_PATH: "937648c726c097e50f81119cf303a720c4bcae075a35c13176da180f7bd89e10",
    CUVETTE_INTERSECTIONS_PATH: "f559262357cc01a561cfced71934198da2ad28e7cac5e6752e4f77052bd1b57b",
    CUVETTE_AUDIT_PATH: "2668cf98ef074920fb931919ca8155ea49e18920319d2bcde1e40d6d59207f3b",
    NHN_WATER_MASK_PATH: "1b784f8244afc829b6580a4d9ad839dd2ed363a7291659be0fbb367090d423dc",
    NHN_AUDIT_PATH: "0cf2ceee0842fcadfdf381b35905a5120e5b945551da7190f1f40b5813dfe2be",
}

D8_OFFSETS: dict[int, tuple[int, int]] = {
    1: (0, 1),
    2: (1, 1),
    4: (1, 0),
    8: (1, -1),
    16: (0, -1),
    32: (-1, -1),
    64: (-1, 0),
    128: (-1, 1),
}
D8_ALLOWED_CODES = {0, *D8_OFFSETS.keys()}
TERMINAL_ALLOWED_CODES = {0, 1, 2, 3, 4, 5}
PRESERVED_MASK_ALLOWED_CODES = {0, 1, 2, 3}

TERMINAL_CODE_NAMES = {
    1: "exterior_outlet",
    2: "unclassified_sink",
    3: "preserved_mapped_cuvette",
    4: "preserved_water_body",
    5: "preserved_major_enclosed_sink",
}

HISTOGRAM_BIN_COUNT = 128


class HydrologyPreparationError(RuntimeError):
    """Raised when a source or output violates the frozen G2.2 contract."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    source_family: str
    role: str
    unit: str | None
    definition: str
    default_model_input: bool = True
    approximation: str | None = None


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON input not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise HydrologyPreparationError(f"Expected JSON object in {path}")
    return payload


def require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise HydrologyPreparationError(f"{label} is missing columns: {missing}")
    duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
    if duplicates:
        raise HydrologyPreparationError(f"{label} has duplicate columns: {duplicates}")


def canonical_zone_id(value: Any) -> str:
    if value is None:
        raise HydrologyPreparationError("Missing tract identifier")
    try:
        if pd.isna(value):
            raise HydrologyPreparationError("Missing tract identifier")
    except (TypeError, ValueError):
        pass
    text = str(value).strip().replace(",", "")
    if text.endswith(".0") and text[:-2].isdigit() and len(text[:-2]) == 9:
        text = text[:-2]
    if len(text) == 9 and text.isdigit():
        text = f"{text[:7]}.{text[7:]}"
    if len(text) == 10 and text[7] == "." and text[:7].isdigit() and text[8:].isdigit():
        return text
    raise HydrologyPreparationError(f"Invalid tract identifier: {value!r}")


def finite_numeric(series: pd.Series, label: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    bad = series.notna() & numeric.isna()
    if bad.any():
        raise HydrologyPreparationError(
            f"{label} contains nonnumeric values: {series[bad].head(10).tolist()}"
        )
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise HydrologyPreparationError(f"{label} contains infinite values")
    return numeric


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.zeros_like(np.asarray(numerator, dtype=np.float64), dtype=np.float64)
    np.divide(
        np.asarray(numerator, dtype=np.float64),
        np.asarray(denominator, dtype=np.float64),
        out=result,
        where=np.asarray(denominator) != 0,
    )
    return result


def relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def normalize_geometry(geometry: BaseGeometry, label: str) -> BaseGeometry:
    if geometry is None or geometry.is_empty:
        raise HydrologyPreparationError(f"{label} contains an empty geometry")
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    if geometry is None or geometry.is_empty or not geometry.is_valid:
        raise HydrologyPreparationError(f"{label} contains an unrecoverable geometry")
    return geometry


def verify_hashes(repo_root: Path, *, skip: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for relative_path, expected_hash in EXPECTED_SOURCE_HASHES.items():
        path = repo_root / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Required sealed source not found: {path}")
        observed_hash = None if skip else sha256_file(path)
        matched = None if skip else observed_hash == expected_hash
        if matched is False:
            raise HydrologyPreparationError(
                f"Sealed source hash mismatch for {relative_path}: "
                f"expected {expected_hash}, observed {observed_hash}"
            )
        rows.append(
            {
                "path": str(relative_path),
                "expected_sha256": expected_hash,
                "observed_sha256": observed_hash,
                "hash_verified": matched,
                "size_bytes": path.stat().st_size,
            }
        )
    return pd.DataFrame(rows)


def require_pass_audit(payload: Mapping[str, Any], label: str) -> None:
    status = str(payload.get("status", "")).strip().upper()
    if status != "PASS":
        raise HydrologyPreparationError(f"{label} status is not PASS: {status!r}")


def verify_upstream_audits(repo_root: Path) -> dict[str, Any]:
    stage4 = read_json(repo_root / HYDROLOGIC_DEM_AUDIT_PATH)
    sink = read_json(repo_root / SINK_AUDIT_PATH)
    routing = read_json(repo_root / ROUTING_AUDIT_PATH)
    cuvette = read_json(repo_root / CUVETTE_AUDIT_PATH)
    water = read_json(repo_root / NHN_AUDIT_PATH)

    require_pass_audit(stage4, "Hydrologic DEM build audit")
    require_pass_audit(sink, "Hydrologic sink classification audit")
    require_pass_audit(routing, "Surface-flow routing audit")
    require_pass_audit(cuvette, "Physical-cuvette reconstruction audit")
    require_pass_audit(water, "NHN water preparation audit")

    readiness = routing.get("readiness", {})
    validation = routing.get("validation", {})
    required_routing_flags = {
        "next_stage_should_proceed": readiness.get("next_stage_should_proceed"),
        "routing_graph_validated": readiness.get("routing_graph_validated"),
        "stage5_execution_complete": readiness.get("stage5_execution_complete"),
        "all_output_grids_match_input": validation.get("all_output_grids_match_input"),
        "all_output_valid_counts_match_input": validation.get(
            "all_output_valid_counts_match_input"
        ),
        "all_valid_cells_processed": validation.get("all_valid_cells_processed"),
        "cell_conservation_passed": validation.get("cell_conservation_passed"),
        "input_hashes_verified": validation.get("input_hashes_verified"),
        "no_uphill_receiver_links": validation.get("no_uphill_receiver_links"),
        "receiver_graph_acyclic": validation.get("receiver_graph_acyclic"),
    }
    failed = sorted(key for key, value in required_routing_flags.items() if value is not True)
    if failed:
        raise HydrologyPreparationError(
            f"Surface-routing audit is not ready for tract aggregation: {failed}"
        )

    grid = routing.get("grid", {})
    if int(grid.get("valid_cell_count", -1)) != EXPECTED_VALID_DOMAIN_CELLS:
        raise HydrologyPreparationError(
            "Unexpected valid-domain cell count in surface-routing audit"
        )

    parameters = routing.get("parameters", {})
    if parameters.get("flow_direction_code_convention") != "ESRI_D8":
        raise HydrologyPreparationError("Unexpected flow-direction code convention")
    if parameters.get("accumulation_includes_self") is not True:
        raise HydrologyPreparationError("Accumulation must include the source cell")

    return {
        "hydrologic_dem": stage4,
        "sink_classification": sink,
        "surface_routing": routing,
        "physical_cuvettes": cuvette,
        "nhn_water": water,
        "required_surface_routing_flags": required_routing_flags,
    }


def verify_base_static_overlap_contract(repo_root: Path, cohort: pd.DataFrame) -> dict[str, Any]:
    """Confirm that Stage 02 does not duplicate frozen G2.1 feature families."""

    base = pd.read_parquet(repo_root / BASE_STATIC_FEATURES_PATH)
    require_columns(base, IDENTITY_COLUMNS, "Frozen G2.1 static features")
    required_existing = {
        "mapped_cuvette_count",
        "mapped_cuvette_area_fraction",
        "mapped_cuvette_deep_area_fraction",
        "mapped_cuvette_cross_tract_count",
        "elevation_mean_m",
        "elevation_relief_p90_p10_m",
        "slope_mean",
        "slope_p90",
    }
    missing = sorted(required_existing - set(base.columns))
    if missing:
        raise HydrologyPreparationError(
            f"Frozen G2.1 static overlap contract is missing expected columns: {missing}"
        )
    base_ids = base.sort_values("benchmark_tract_index", kind="stable")[
        "zone_id"
    ].map(canonical_zone_id).astype(str).tolist()
    cohort_ids = cohort["zone_id"].astype(str).tolist()
    if base_ids != cohort_ids:
        raise HydrologyPreparationError(
            "Frozen G2.1 static feature order does not equal the 484-tract cohort order"
        )
    return {
        "row_count": int(len(base)),
        "required_existing_feature_count": len(required_existing),
        "required_existing_features": sorted(required_existing),
        "cohort_order_matches": True,
        "policy": (
            "Existing mapped-cuvette tract summaries and local LiDAR terrain "
            "features remain in the frozen base current-state tensor and are not "
            "duplicated in the G2.2 hydrology overlay."
        ),
    }


# ---------------------------------------------------------------------------
# Cohort and raster-grid preparation
# ---------------------------------------------------------------------------


def load_cohort_and_geometries(
    repo_root: Path,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    cohort = pd.read_parquet(repo_root / COHORT_PATH)
    require_columns(cohort, IDENTITY_COLUMNS, "Frozen 484 cohort")
    cohort = cohort[list(IDENTITY_COLUMNS)].copy()
    cohort["zone_id"] = cohort["zone_id"].map(canonical_zone_id).astype("string")
    cohort["benchmark_tract_index"] = pd.to_numeric(
        cohort["benchmark_tract_index"], errors="raise"
    ).astype("int64")
    cohort = cohort.sort_values("benchmark_tract_index", kind="stable").reset_index(drop=True)

    if len(cohort) != EXPECTED_FROZEN_TRACTS:
        raise HydrologyPreparationError(
            f"Frozen cohort has {len(cohort)} rows, expected {EXPECTED_FROZEN_TRACTS}"
        )
    if cohort["zone_id"].duplicated().any():
        raise HydrologyPreparationError("Frozen cohort contains duplicate zone_id values")
    expected_indices = np.arange(EXPECTED_FROZEN_TRACTS, dtype=np.int64)
    if not np.array_equal(cohort["benchmark_tract_index"].to_numpy(), expected_indices):
        raise HydrologyPreparationError(
            "Frozen benchmark_tract_index must be exactly 0..483 in physical order"
        )

    universe = gpd.read_parquet(repo_root / TRACT_UNIVERSE_GEOMETRY_PATH)
    require_columns(
        universe,
        (
            "source_universe_index",
            "zone_id",
            "included_in_claudia_484",
            "benchmark_tract_index",
            "geometry",
        ),
        "540-tract geometry universe",
    )
    if universe.crs is None:
        raise HydrologyPreparationError("540-tract geometry universe has no CRS")
    if len(universe) != EXPECTED_TRACT_UNIVERSE:
        raise HydrologyPreparationError(
            f"Geometry universe has {len(universe)} rows, expected {EXPECTED_TRACT_UNIVERSE}"
        )
    universe = universe.copy()
    universe["zone_id"] = universe["zone_id"].map(canonical_zone_id).astype("string")
    universe["source_universe_index"] = pd.to_numeric(
        universe["source_universe_index"], errors="raise"
    ).astype("int64")
    universe = universe.sort_values("source_universe_index", kind="stable").reset_index(drop=True)
    if not np.array_equal(
        universe["source_universe_index"].to_numpy(),
        np.arange(EXPECTED_TRACT_UNIVERSE, dtype=np.int64),
    ):
        raise HydrologyPreparationError("source_universe_index must be exactly 0..539")
    if universe["zone_id"].duplicated().any():
        raise HydrologyPreparationError("Geometry universe contains duplicate zone IDs")
    universe["geometry"] = [
        normalize_geometry(geometry, f"tract geometry row {index}")
        for index, geometry in enumerate(universe.geometry)
    ]

    frozen_ids = cohort["zone_id"].astype(str).tolist()
    observed_frozen = universe.loc[
        universe["included_in_claudia_484"].astype(bool), "zone_id"
    ].astype(str).tolist()
    if set(frozen_ids) != set(observed_frozen):
        missing = sorted(set(frozen_ids) - set(observed_frozen))[:20]
        extra = sorted(set(observed_frozen) - set(frozen_ids))[:20]
        raise HydrologyPreparationError(
            f"Frozen cohort membership differs from geometry universe. "
            f"Missing={missing}, extra={extra}"
        )

    frozen_geometry = universe[universe["zone_id"].astype(str).isin(set(frozen_ids))].copy()
    frozen_geometry = frozen_geometry.drop(columns=["benchmark_tract_index"], errors="ignore")
    frozen_geometry = frozen_geometry.merge(
        cohort[["zone_id", "benchmark_tract_index"]],
        on="zone_id",
        how="left",
        validate="one_to_one",
    )
    frozen_geometry = frozen_geometry.sort_values(
        "benchmark_tract_index", kind="stable"
    ).reset_index(drop=True)
    if frozen_geometry["benchmark_tract_index"].isna().any():
        raise HydrologyPreparationError("Frozen tract geometry alignment failed")

    return cohort, universe, frozen_geometry


def assert_same_grid(reference: rasterio.io.DatasetReader, other: rasterio.io.DatasetReader) -> None:
    if reference.width != other.width or reference.height != other.height:
        raise HydrologyPreparationError(
            f"Raster grid shape mismatch: {other.name}"
        )
    if reference.transform != other.transform:
        raise HydrologyPreparationError(
            f"Raster affine-transform mismatch: {other.name}"
        )
    if reference.crs != other.crs:
        raise HydrologyPreparationError(f"Raster CRS mismatch: {other.name}")
    if reference.bounds != other.bounds:
        raise HydrologyPreparationError(f"Raster bounds mismatch: {other.name}")


def build_tract_label_raster(
    universe: gpd.GeoDataFrame,
    reference: rasterio.io.DatasetReader,
) -> tuple[np.ndarray, gpd.GeoDataFrame, dict[str, Any]]:
    if reference.width != EXPECTED_GRID_WIDTH or reference.height != EXPECTED_GRID_HEIGHT:
        raise HydrologyPreparationError(
            f"Unexpected routing grid shape {reference.width}x{reference.height}"
        )
    resolution_x = abs(float(reference.transform.a))
    resolution_y = abs(float(reference.transform.e))
    if not math.isclose(resolution_x, EXPECTED_GRID_RESOLUTION_M) or not math.isclose(
        resolution_y, EXPECTED_GRID_RESOLUTION_M
    ):
        raise HydrologyPreparationError("Unexpected routing-grid resolution")

    projected = universe.to_crs(reference.crs).copy()
    projected["geometry"] = [
        normalize_geometry(geometry, f"projected tract {index}")
        for index, geometry in enumerate(projected.geometry)
    ]
    shapes = [
        (geometry, int(source_index) + 1)
        for geometry, source_index in zip(
            projected.geometry, projected["source_universe_index"], strict=True
        )
    ]
    labels = rasterize(
        shapes=shapes,
        out_shape=(reference.height, reference.width),
        transform=reference.transform,
        fill=0,
        all_touched=False,
        dtype="uint16",
    )
    counts = np.bincount(labels.ravel(), minlength=EXPECTED_TRACT_UNIVERSE + 1)
    if np.any(counts[1:] <= 0):
        missing = np.flatnonzero(counts[1:] <= 0)[:20].tolist()
        raise HydrologyPreparationError(
            f"Rasterization produced zero cells for tract universe indices: {missing}"
        )

    rasterized_area_m2 = counts[1:].astype(np.float64) * EXPECTED_CELL_AREA_M2
    vector_area_m2 = projected.geometry.area.to_numpy(dtype=np.float64)
    area_ratio = rasterized_area_m2 / vector_area_m2
    if np.any(~np.isfinite(area_ratio)) or np.any(area_ratio <= 0):
        raise HydrologyPreparationError("Invalid raster/vector tract-area ratios")
    if float(area_ratio.min()) < 0.75 or float(area_ratio.max()) > 1.25:
        raise HydrologyPreparationError(
            "Rasterized tract areas differ materially from projected vector areas: "
            f"min_ratio={area_ratio.min()}, max_ratio={area_ratio.max()}"
        )

    audit = {
        "all_touched": False,
        "background_label": 0,
        "tract_label_definition": "source_universe_index_plus_one",
        "dtype": str(labels.dtype),
        "labelled_cell_count": int((labels > 0).sum()),
        "unlabelled_domain_or_background_cell_count": int((labels == 0).sum()),
        "minimum_tract_cell_count": int(counts[1:].min()),
        "maximum_tract_cell_count": int(counts[1:].max()),
        "raster_to_vector_area_ratio_min": float(area_ratio.min()),
        "raster_to_vector_area_ratio_max": float(area_ratio.max()),
        "raster_to_vector_area_ratio_mean": float(area_ratio.mean()),
    }
    projected["raster_cell_count"] = counts[1:].astype(np.int64)
    projected["rasterized_area_m2"] = rasterized_area_m2
    projected["vector_area_m2"] = vector_area_m2
    projected["raster_to_vector_area_fraction"] = area_ratio
    return labels, projected, audit


# ---------------------------------------------------------------------------
# Streaming raster aggregation and D8 relation construction
# ---------------------------------------------------------------------------


def make_log_edges(maximum: float) -> np.ndarray:
    if maximum <= 0:
        raise ValueError("Histogram maximum must be positive")
    return np.expm1(
        np.linspace(0.0, math.log1p(float(maximum)), HISTOGRAM_BIN_COUNT + 1)
    )


def add_histogram(
    histogram: np.ndarray,
    tract_indices: np.ndarray,
    values: np.ndarray,
    edges: np.ndarray,
) -> None:
    if values.size == 0:
        return
    bins = np.searchsorted(edges, values, side="right") - 1
    bins = np.clip(bins, 0, HISTOGRAM_BIN_COUNT - 1)
    keys = tract_indices.astype(np.int64) * HISTOGRAM_BIN_COUNT + bins.astype(np.int64)
    increments = np.bincount(
        keys,
        minlength=EXPECTED_FROZEN_TRACTS * HISTOGRAM_BIN_COUNT,
    ).reshape(EXPECTED_FROZEN_TRACTS, HISTOGRAM_BIN_COUNT)
    histogram += increments


def histogram_quantile(histogram: np.ndarray, edges: np.ndarray, q: float) -> np.ndarray:
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between zero and one")
    result = np.zeros(histogram.shape[0], dtype=np.float64)
    cumulative = np.cumsum(histogram, axis=1)
    totals = cumulative[:, -1]
    for index in range(histogram.shape[0]):
        total = int(totals[index])
        if total <= 0:
            result[index] = 0.0
            continue
        target = max(1, int(math.ceil(q * total)))
        bin_index = int(np.searchsorted(cumulative[index], target, side="left"))
        lower = float(edges[bin_index])
        upper = float(edges[bin_index + 1])
        result[index] = math.sqrt(max(lower, 0.0) * max(upper, 0.0)) if lower > 0 else upper / 2.0
    return result


def valid_raster_values(
    dataset: rasterio.io.DatasetReader,
    values: np.ndarray,
    inside: np.ndarray,
    label: str,
) -> np.ndarray:
    selected = values[inside]
    if dataset.nodata is not None and np.any(selected == dataset.nodata):
        raise HydrologyPreparationError(f"{label} contains NoData inside a tract")
    if np.issubdtype(selected.dtype, np.floating) and np.any(~np.isfinite(selected)):
        raise HydrologyPreparationError(f"{label} contains nonfinite values inside a tract")
    return selected


def aggregate_rasters_and_d8(
    repo_root: Path,
    cohort: pd.DataFrame,
    universe_projected: gpd.GeoDataFrame,
    labels: np.ndarray,
    routing_audit: Mapping[str, Any],
    *,
    block_size: int,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    n = EXPECTED_FROZEN_TRACTS
    universe_size = EXPECTED_TRACT_UNIVERSE

    label_to_benchmark = np.full(universe_size + 1, -1, dtype=np.int32)
    label_to_zone = np.empty(universe_size + 1, dtype=object)
    label_to_zone[0] = None
    for row in universe_projected.itertuples(index=False):
        label = int(row.source_universe_index) + 1
        label_to_zone[label] = str(row.zone_id)
        benchmark_index = getattr(row, "benchmark_tract_index")
        if pd.notna(benchmark_index):
            label_to_benchmark[label] = int(benchmark_index)

    count = np.zeros(n, dtype=np.int64)
    fill_sum = np.zeros(n, dtype=np.float64)
    fill_positive_sum = np.zeros(n, dtype=np.float64)
    fill_positive_count = np.zeros(n, dtype=np.int64)
    fill_max = np.zeros(n, dtype=np.float64)
    slope_sum = np.zeros(n, dtype=np.float64)
    slope_max = np.zeros(n, dtype=np.float64)
    routed_count = np.zeros(n, dtype=np.int64)
    terminal_count = np.zeros(n, dtype=np.int64)
    accumulation_sum = np.zeros(n, dtype=np.float64)
    accumulation_max = np.zeros(n, dtype=np.float64)
    log_accumulation_sum = np.zeros(n, dtype=np.float64)
    contributing_area_sum = np.zeros(n, dtype=np.float64)
    contributing_area_max = np.zeros(n, dtype=np.float64)
    log_contributing_area_sum = np.zeros(n, dtype=np.float64)
    preserved_code_counts = {code: np.zeros(n, dtype=np.int64) for code in (1, 2, 3)}
    terminal_code_counts = {
        code: np.zeros(n, dtype=np.int64) for code in TERMINAL_CODE_NAMES
    }

    outgoing_cross_total = np.zeros(n, dtype=np.int64)
    outgoing_cross_to_frozen = np.zeros(n, dtype=np.int64)
    outgoing_cross_to_excluded = np.zeros(n, dtype=np.int64)
    outgoing_cross_to_unlabelled = np.zeros(n, dtype=np.int64)
    outgoing_cross_accumulation_sum = np.zeros(n, dtype=np.float64)

    pair_size = n * n
    edge_count = np.zeros(pair_size, dtype=np.int64)
    edge_accumulation_sum = np.zeros(pair_size, dtype=np.float64)
    edge_contributing_area_sum = np.zeros(pair_size, dtype=np.float64)
    edge_slope_sum = np.zeros(pair_size, dtype=np.float64)
    edge_slope_max = np.zeros(pair_size, dtype=np.float64)
    edge_flow_path_length_sum = np.zeros(pair_size, dtype=np.float64)

    maximum_accumulation = float(
        routing_audit.get("routing", {}).get("maximum_accumulation_cells", 2_081_490)
    )
    maximum_fill_depth = float(
        routing_audit.get("inputs", {})
        .get("stage04b", {})
        .get("maximum_fill_depth_m", 18.914400100708008)
    )
    maximum_slope = float(
        routing_audit.get("outputs", {})
        .get("slope_to_receiver", {})
        .get("maximum_valid_value", 7.532399654388428)
    )
    accumulation_edges = make_log_edges(maximum_accumulation)
    fill_edges = make_log_edges(maximum_fill_depth)
    slope_edges = make_log_edges(maximum_slope)
    accumulation_hist = np.zeros((n, HISTOGRAM_BIN_COUNT), dtype=np.int64)
    positive_fill_hist = np.zeros((n, HISTOGRAM_BIN_COUNT), dtype=np.int64)
    slope_hist = np.zeros((n, HISTOGRAM_BIN_COUNT), dtype=np.int64)

    raster_paths = {
        "flow_direction": FLOW_DIRECTION_PATH,
        "fill_depth": FILL_DEPTH_PATH,
        "preserved_basin": PRESERVED_BASIN_MASK_PATH,
        "slope": SLOPE_TO_RECEIVER_PATH,
        "accumulation": ACCUMULATION_PATH,
        "contributing_area": CONTRIBUTING_AREA_PATH,
        "terminal_type": TERMINAL_TYPE_PATH,
    }

    with ExitStack() as stack:
        datasets = {
            name: stack.enter_context(rasterio.open(repo_root / path))
            for name, path in raster_paths.items()
        }
        reference = datasets["flow_direction"]
        for dataset in datasets.values():
            assert_same_grid(reference, dataset)

        if reference.width != labels.shape[1] or reference.height != labels.shape[0]:
            raise HydrologyPreparationError("Tract-label raster does not match routing grid")

        observed_direction_codes: set[int] = set()
        observed_terminal_codes: set[int] = set()
        observed_preserved_codes: set[int] = set()
        area_identity_max_abs_error = 0.0
        processed_window_count = 0

        for row_off in range(0, reference.height, block_size):
            height = min(block_size, reference.height - row_off)
            for col_off in range(0, reference.width, block_size):
                width = min(block_size, reference.width - col_off)
                window = Window(col_off, row_off, width, height)
                row_slice = slice(row_off, row_off + height)
                col_slice = slice(col_off, col_off + width)
                label_window = labels[row_slice, col_slice]
                benchmark_window = label_to_benchmark[label_window]
                inside = benchmark_window >= 0
                if not np.any(inside):
                    continue
                processed_window_count += 1

                direction = datasets["flow_direction"].read(1, window=window)
                fill = datasets["fill_depth"].read(1, window=window)
                preserved = datasets["preserved_basin"].read(1, window=window)
                slope = datasets["slope"].read(1, window=window)
                accumulation = datasets["accumulation"].read(1, window=window)
                contributing_area = datasets["contributing_area"].read(1, window=window)
                terminal_type = datasets["terminal_type"].read(1, window=window)

                b = benchmark_window[inside].astype(np.int64)
                direction_values = valid_raster_values(
                    datasets["flow_direction"], direction, inside, "flow direction"
                ).astype(np.int64)
                fill_values = valid_raster_values(
                    datasets["fill_depth"], fill, inside, "fill depth"
                ).astype(np.float64)
                preserved_values = valid_raster_values(
                    datasets["preserved_basin"], preserved, inside, "preserved basin mask"
                ).astype(np.int64)
                slope_values = valid_raster_values(
                    datasets["slope"], slope, inside, "slope to receiver"
                ).astype(np.float64)
                accumulation_values = valid_raster_values(
                    datasets["accumulation"], accumulation, inside, "flow accumulation"
                ).astype(np.float64)
                contributing_values = valid_raster_values(
                    datasets["contributing_area"],
                    contributing_area,
                    inside,
                    "contributing area",
                ).astype(np.float64)
                terminal_values = valid_raster_values(
                    datasets["terminal_type"], terminal_type, inside, "terminal type"
                ).astype(np.int64)

                observed_direction_codes.update(np.unique(direction_values).tolist())
                observed_terminal_codes.update(np.unique(terminal_values).tolist())
                observed_preserved_codes.update(np.unique(preserved_values).tolist())
                if not set(np.unique(direction_values)).issubset(D8_ALLOWED_CODES):
                    raise HydrologyPreparationError("Unexpected D8 direction code inside cohort")
                if not set(np.unique(terminal_values)).issubset(TERMINAL_ALLOWED_CODES):
                    raise HydrologyPreparationError("Unexpected terminal-type code inside cohort")
                if not set(np.unique(preserved_values)).issubset(
                    PRESERVED_MASK_ALLOWED_CODES
                ):
                    raise HydrologyPreparationError("Unexpected preserved-basin code inside cohort")
                if np.any(fill_values < -1e-7):
                    raise HydrologyPreparationError("Negative fill depth inside cohort")
                if np.any(slope_values < -1e-7):
                    raise HydrologyPreparationError("Negative slope-to-receiver inside cohort")
                if np.any(accumulation_values < 1):
                    raise HydrologyPreparationError("Accumulation is below one inside cohort")
                if np.any((direction_values == 0) != (terminal_values != 0)):
                    raise HydrologyPreparationError(
                        "Flow-direction terminals and terminal-type raster disagree"
                    )

                area_error = np.abs(
                    contributing_values - accumulation_values * EXPECTED_CELL_AREA_M2
                )
                area_identity_max_abs_error = max(
                    area_identity_max_abs_error,
                    float(area_error.max(initial=0.0)),
                )
                if np.any(area_error > 1e-6):
                    raise HydrologyPreparationError(
                        "Contributing area does not equal accumulation × 25 m²"
                    )

                count += np.bincount(b, minlength=n)
                fill_sum += np.bincount(b, weights=fill_values, minlength=n)
                positive = fill_values > 0
                fill_positive_count += np.bincount(b[positive], minlength=n)
                fill_positive_sum += np.bincount(
                    b[positive], weights=fill_values[positive], minlength=n
                )
                np.maximum.at(fill_max, b, fill_values)
                add_histogram(
                    positive_fill_hist,
                    b[positive],
                    fill_values[positive],
                    fill_edges,
                )

                slope_sum += np.bincount(b, weights=slope_values, minlength=n)
                np.maximum.at(slope_max, b, slope_values)
                add_histogram(slope_hist, b, slope_values, slope_edges)

                routed = direction_values != 0
                routed_count += np.bincount(b[routed], minlength=n)
                terminal_count += np.bincount(b[~routed], minlength=n)

                accumulation_sum += np.bincount(
                    b, weights=accumulation_values, minlength=n
                )
                log_accumulation_sum += np.bincount(
                    b, weights=np.log1p(accumulation_values), minlength=n
                )
                np.maximum.at(accumulation_max, b, accumulation_values)
                add_histogram(
                    accumulation_hist, b, accumulation_values, accumulation_edges
                )

                contributing_area_sum += np.bincount(
                    b, weights=contributing_values, minlength=n
                )
                log_contributing_area_sum += np.bincount(
                    b, weights=np.log1p(contributing_values), minlength=n
                )
                np.maximum.at(contributing_area_max, b, contributing_values)

                for code in preserved_code_counts:
                    code_mask = preserved_values == code
                    preserved_code_counts[code] += np.bincount(
                        b[code_mask], minlength=n
                    )
                for code in terminal_code_counts:
                    code_mask = terminal_values == code
                    terminal_code_counts[code] += np.bincount(
                        b[code_mask], minlength=n
                    )

                # Directed links crossing tract labels. Receiver labels are read
                # from the global tract-label raster, so block boundaries are exact.
                for code, (delta_row, delta_col) in D8_OFFSETS.items():
                    code_mask_2d = inside & (direction == code)
                    if not np.any(code_mask_2d):
                        continue
                    local_rows, local_cols = np.nonzero(code_mask_2d)
                    global_rows = local_rows + row_off
                    global_cols = local_cols + col_off
                    receiver_rows = global_rows + delta_row
                    receiver_cols = global_cols + delta_col
                    receiver_inside_grid = (
                        (receiver_rows >= 0)
                        & (receiver_rows < reference.height)
                        & (receiver_cols >= 0)
                        & (receiver_cols < reference.width)
                    )
                    receiver_labels = np.zeros(len(local_rows), dtype=np.uint16)
                    receiver_labels[receiver_inside_grid] = labels[
                        receiver_rows[receiver_inside_grid],
                        receiver_cols[receiver_inside_grid],
                    ]
                    source_labels = label_window[local_rows, local_cols]
                    source_benchmark = benchmark_window[local_rows, local_cols].astype(
                        np.int64
                    )
                    crossing = receiver_labels != source_labels
                    if not np.any(crossing):
                        continue

                    source_benchmark_cross = source_benchmark[crossing]
                    receiver_labels_cross = receiver_labels[crossing]
                    receiver_benchmark_cross = label_to_benchmark[
                        receiver_labels_cross
                    ].astype(np.int64)
                    crossing_accumulation = accumulation[
                        local_rows[crossing], local_cols[crossing]
                    ].astype(np.float64)
                    crossing_area = contributing_area[
                        local_rows[crossing], local_cols[crossing]
                    ].astype(np.float64)
                    crossing_slope = slope[
                        local_rows[crossing], local_cols[crossing]
                    ].astype(np.float64)

                    outgoing_cross_total += np.bincount(
                        source_benchmark_cross, minlength=n
                    )
                    outgoing_cross_accumulation_sum += np.bincount(
                        source_benchmark_cross,
                        weights=crossing_accumulation,
                        minlength=n,
                    )
                    to_frozen = receiver_benchmark_cross >= 0
                    to_excluded = (receiver_labels_cross > 0) & ~to_frozen
                    to_unlabelled = receiver_labels_cross == 0
                    outgoing_cross_to_frozen += np.bincount(
                        source_benchmark_cross[to_frozen], minlength=n
                    )
                    outgoing_cross_to_excluded += np.bincount(
                        source_benchmark_cross[to_excluded], minlength=n
                    )
                    outgoing_cross_to_unlabelled += np.bincount(
                        source_benchmark_cross[to_unlabelled], minlength=n
                    )

                    if np.any(to_frozen):
                        src = source_benchmark_cross[to_frozen]
                        dst = receiver_benchmark_cross[to_frozen]
                        if np.any(src == dst):
                            raise HydrologyPreparationError(
                                "Cross-tract D8 extraction produced a self edge"
                            )
                        pair_keys = src * n + dst
                        edge_count += np.bincount(pair_keys, minlength=pair_size)
                        edge_accumulation_sum += np.bincount(
                            pair_keys,
                            weights=crossing_accumulation[to_frozen],
                            minlength=pair_size,
                        )
                        edge_contributing_area_sum += np.bincount(
                            pair_keys,
                            weights=crossing_area[to_frozen],
                            minlength=pair_size,
                        )
                        edge_slope_sum += np.bincount(
                            pair_keys,
                            weights=crossing_slope[to_frozen],
                            minlength=pair_size,
                        )
                        np.maximum.at(
                            edge_slope_max,
                            pair_keys,
                            crossing_slope[to_frozen],
                        )
                        step_length = EXPECTED_GRID_RESOLUTION_M * (
                            math.sqrt(2.0)
                            if delta_row != 0 and delta_col != 0
                            else 1.0
                        )
                        edge_flow_path_length_sum += np.bincount(
                            pair_keys,
                            weights=np.full(np.count_nonzero(to_frozen), step_length),
                            minlength=pair_size,
                        )

    if np.any(count <= 0):
        raise HydrologyPreparationError("At least one frozen tract has no raster cells")
    if not np.array_equal(routed_count + terminal_count, count):
        raise HydrologyPreparationError("Routed and terminal cell counts do not conserve tract cells")
    terminal_classified = sum(terminal_code_counts.values())
    if not np.array_equal(terminal_classified, terminal_count):
        raise HydrologyPreparationError(
            "Terminal-type counts do not equal direction-code terminal counts"
        )
    if not np.array_equal(
        outgoing_cross_to_frozen
        + outgoing_cross_to_excluded
        + outgoing_cross_to_unlabelled,
        outgoing_cross_total,
    ):
        raise HydrologyPreparationError("Outgoing crossing categories do not conserve links")

    acc_p50 = histogram_quantile(accumulation_hist, accumulation_edges, 0.50)
    acc_p90 = histogram_quantile(accumulation_hist, accumulation_edges, 0.90)
    acc_p99 = histogram_quantile(accumulation_hist, accumulation_edges, 0.99)
    fill_p90_positive = histogram_quantile(positive_fill_hist, fill_edges, 0.90)
    slope_p90 = histogram_quantile(slope_hist, slope_edges, 0.90)

    raster_features: dict[str, np.ndarray] = {
        "hydrology_raster_cell_count": count,
        "hydrology_rasterized_area_m2": count.astype(np.float64) * EXPECTED_CELL_AREA_M2,
        "fill_depth_positive_fraction": safe_divide(fill_positive_count, count),
        "fill_depth_mean_m": safe_divide(fill_sum, count),
        "fill_depth_mean_positive_m": safe_divide(
            fill_positive_sum, fill_positive_count
        ),
        "fill_depth_max_m": fill_max,
        "fill_depth_p90_positive_m_approx": fill_p90_positive,
        "fill_volume_m3": fill_sum * EXPECTED_CELL_AREA_M2,
        "preserved_mapped_cuvette_basin_fraction": safe_divide(
            preserved_code_counts[1], count
        ),
        "preserved_water_body_basin_fraction": safe_divide(
            preserved_code_counts[2], count
        ),
        "preserved_major_enclosed_sink_fraction": safe_divide(
            preserved_code_counts[3], count
        ),
        "preserved_any_basin_fraction": safe_divide(
            preserved_code_counts[1]
            + preserved_code_counts[2]
            + preserved_code_counts[3],
            count,
        ),
        "d8_slope_to_receiver_mean": safe_divide(slope_sum, count),
        "d8_slope_to_receiver_max": slope_max,
        "d8_slope_to_receiver_p90_approx": slope_p90,
        "d8_routed_cell_fraction": safe_divide(routed_count, count),
        "d8_terminal_cell_fraction": safe_divide(terminal_count, count),
        "d8_accumulation_mean_cells": safe_divide(accumulation_sum, count),
        "d8_accumulation_max_cells": accumulation_max,
        "d8_accumulation_p50_cells_approx": acc_p50,
        "d8_accumulation_p90_cells_approx": acc_p90,
        "d8_accumulation_p99_cells_approx": acc_p99,
        "d8_log1p_accumulation_mean": safe_divide(log_accumulation_sum, count),
        "d8_contributing_area_mean_m2": safe_divide(contributing_area_sum, count),
        "d8_contributing_area_max_m2": contributing_area_max,
        "d8_log1p_contributing_area_mean": safe_divide(
            log_contributing_area_sum, count
        ),
        "terminal_exterior_outlet_fraction": safe_divide(
            terminal_code_counts[1], count
        ),
        "terminal_unclassified_sink_fraction": safe_divide(
            terminal_code_counts[2], count
        ),
        "terminal_preserved_mapped_cuvette_fraction": safe_divide(
            terminal_code_counts[3], count
        ),
        "terminal_preserved_water_body_fraction": safe_divide(
            terminal_code_counts[4], count
        ),
        "terminal_preserved_major_enclosed_sink_fraction": safe_divide(
            terminal_code_counts[5], count
        ),
        "terminal_interior_sink_fraction": safe_divide(
            terminal_code_counts[2]
            + terminal_code_counts[3]
            + terminal_code_counts[4]
            + terminal_code_counts[5],
            count,
        ),
        "terminal_preserved_sink_fraction": safe_divide(
            terminal_code_counts[3]
            + terminal_code_counts[4]
            + terminal_code_counts[5],
            count,
        ),
        "d8_outgoing_crossing_cell_count": outgoing_cross_total,
        "d8_outgoing_crossing_fraction_of_routed": safe_divide(
            outgoing_cross_total, routed_count
        ),
        "d8_outgoing_to_frozen_cell_count": outgoing_cross_to_frozen,
        "d8_outgoing_to_frozen_fraction_of_routed": safe_divide(
            outgoing_cross_to_frozen, routed_count
        ),
        "d8_outgoing_to_excluded_tract_cell_count": outgoing_cross_to_excluded,
        "d8_outgoing_to_unlabelled_domain_cell_count": outgoing_cross_to_unlabelled,
        "d8_outgoing_crossing_accumulation_sum_cells": outgoing_cross_accumulation_sum,
    }

    active_keys = np.flatnonzero(edge_count > 0)
    source_indices = (active_keys // n).astype(np.int64)
    target_indices = (active_keys % n).astype(np.int64)
    counts = edge_count[active_keys]
    source_zone_ids = cohort["zone_id"].astype(str).to_numpy()
    relation = pd.DataFrame(
        {
            "edge_id": [
                f"d8_surface_flow__{source:03d}__{target:03d}"
                for source, target in zip(source_indices, target_indices, strict=True)
            ],
            "relation_type": "d8_surface_flow",
            "source_benchmark_tract_index": source_indices,
            "target_benchmark_tract_index": target_indices,
            "source_zone_id": source_zone_ids[source_indices],
            "target_zone_id": source_zone_ids[target_indices],
            "crossing_cell_count": counts,
            "flow_path_length_sum_m": edge_flow_path_length_sum[active_keys],
            "accumulation_sum_cells": edge_accumulation_sum[active_keys],
            "accumulation_mean_cells": edge_accumulation_sum[active_keys] / counts,
            "contributing_area_sum_m2": edge_contributing_area_sum[active_keys],
            "contributing_area_mean_m2": edge_contributing_area_sum[active_keys] / counts,
            "slope_to_receiver_mean": edge_slope_sum[active_keys] / counts,
            "slope_to_receiver_max": edge_slope_max[active_keys],
            "fraction_of_source_routed_cells": safe_divide(
                counts, routed_count[source_indices]
            ),
            "share_of_source_all_outgoing_crossings": safe_divide(
                counts, outgoing_cross_total[source_indices]
            ),
            "share_of_source_frozen_outgoing_crossings": safe_divide(
                counts, outgoing_cross_to_frozen[source_indices]
            ),
        }
    )
    relation = relation.sort_values(
        ["source_benchmark_tract_index", "target_benchmark_tract_index"],
        kind="stable",
    ).reset_index(drop=True)
    if relation.empty:
        raise HydrologyPreparationError("No directed D8 relation edges were created")
    if relation["edge_id"].duplicated().any():
        raise HydrologyPreparationError("D8 relation contains duplicate edge IDs")
    if (relation["source_benchmark_tract_index"] == relation["target_benchmark_tract_index"]).any():
        raise HydrologyPreparationError("D8 relation contains self edges")

    incoming_count = np.bincount(
        relation["target_benchmark_tract_index"].to_numpy(dtype=np.int64),
        weights=relation["crossing_cell_count"].to_numpy(dtype=np.float64),
        minlength=n,
    )
    incoming_accumulation = np.bincount(
        relation["target_benchmark_tract_index"].to_numpy(dtype=np.int64),
        weights=relation["accumulation_sum_cells"].to_numpy(dtype=np.float64),
        minlength=n,
    )
    downstream_degree = np.bincount(
        relation["source_benchmark_tract_index"].to_numpy(dtype=np.int64), minlength=n
    )
    upstream_degree = np.bincount(
        relation["target_benchmark_tract_index"].to_numpy(dtype=np.int64), minlength=n
    )
    raster_features.update(
        {
            "d8_incoming_crossing_cell_count": incoming_count,
            "d8_incoming_crossing_accumulation_sum_cells": incoming_accumulation,
            "d8_downstream_neighbor_count": downstream_degree,
            "d8_upstream_neighbor_count": upstream_degree,
        }
    )

    relation_audit = {
        "edge_count": int(len(relation)),
        "source_node_count": int(relation["source_benchmark_tract_index"].nunique()),
        "target_node_count": int(relation["target_benchmark_tract_index"].nunique()),
        "crossing_cell_count": int(relation["crossing_cell_count"].sum()),
        "all_edges_directed": True,
        "self_edge_count": 0,
        "duplicate_edge_count": 0,
        "external_outflow_crossing_cell_count": int(
            outgoing_cross_to_excluded.sum() + outgoing_cross_to_unlabelled.sum()
        ),
        "excluded_540_tract_outflow_crossing_cell_count": int(
            outgoing_cross_to_excluded.sum()
        ),
        "unlabelled_buffer_outflow_crossing_cell_count": int(
            outgoing_cross_to_unlabelled.sum()
        ),
    }
    raster_audit = {
        "processed_window_count": processed_window_count,
        "cohort_raster_cell_count": int(count.sum()),
        "minimum_tract_raster_cell_count": int(count.min()),
        "maximum_tract_raster_cell_count": int(count.max()),
        "observed_direction_codes": sorted(observed_direction_codes),
        "observed_terminal_codes": sorted(observed_terminal_codes),
        "observed_preserved_basin_codes": sorted(observed_preserved_codes),
        "maximum_abs_contributing_area_identity_error_m2": area_identity_max_abs_error,
        "routed_plus_terminal_conservation": True,
        "outgoing_crossing_category_conservation": True,
        "quantile_method": (
            f"{HISTOGRAM_BIN_COUNT}-bin log1p histogram; geometric bin midpoint"
        ),
        "histogram_maxima": {
            "accumulation_cells": maximum_accumulation,
            "fill_depth_m": maximum_fill_depth,
            "slope_to_receiver": maximum_slope,
        },
    }
    return raster_features, relation, {
        "raster_aggregation": raster_audit,
        "d8_relation": relation_audit,
    }


# ---------------------------------------------------------------------------
# Vector-derived tract features and shared-cuvette relation
# ---------------------------------------------------------------------------


def nhn_water_features(
    repo_root: Path,
    frozen_projected: gpd.GeoDataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    water = gpd.read_parquet(repo_root / NHN_WATER_MASK_PATH)
    require_columns(water, ("mask_id", "mask_area_m2", "geometry"), "NHN water mask")
    if len(water) != 1:
        raise HydrologyPreparationError("NHN dissolved water mask must have exactly one row")
    if water.crs is None:
        raise HydrologyPreparationError("NHN water mask has no CRS")
    water = water.to_crs(frozen_projected.crs)
    water_geometry = normalize_geometry(water.geometry.iloc[0], "NHN water mask")

    overlap_area = np.zeros(EXPECTED_FROZEN_TRACTS, dtype=np.float64)
    distance = np.zeros(EXPECTED_FROZEN_TRACTS, dtype=np.float64)
    vector_area = frozen_projected.geometry.area.to_numpy(dtype=np.float64)
    for row in frozen_projected.itertuples(index=False):
        index = int(row.benchmark_tract_index)
        geometry = row.geometry
        intersection = geometry.intersection(water_geometry)
        overlap_area[index] = 0.0 if intersection.is_empty else float(intersection.area)
        distance[index] = float(geometry.distance(water_geometry))
    if np.any(overlap_area < -1e-8) or np.any(distance < -1e-8):
        raise HydrologyPreparationError("Invalid NHN water overlap or distance")
    if np.any(overlap_area - vector_area > 1e-5):
        raise HydrologyPreparationError("NHN water overlap exceeds tract area")

    features = {
        "nhn_water_overlap_area_m2": overlap_area,
        "nhn_water_overlap_fraction": safe_divide(overlap_area, vector_area),
        "nhn_water_distance_m": distance,
        "nhn_water_intersects": (overlap_area > 0).astype(np.int8),
    }
    audit = {
        "tracts_intersecting_water": int((overlap_area > 0).sum()),
        "tracts_not_intersecting_water": int((overlap_area == 0).sum()),
        "total_tract_water_overlap_area_m2": float(overlap_area.sum()),
        "minimum_distance_m": float(distance.min()),
        "maximum_distance_m": float(distance.max()),
    }
    return features, audit


def aggregate_sink_vector(
    vectors: gpd.GeoDataFrame,
    frozen_projected: gpd.GeoDataFrame,
    *,
    id_column: str,
    source_area_column: str,
    fill_volume_column: str,
    max_depth_column: str,
    prefix: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    require_columns(
        vectors,
        (id_column, source_area_column, fill_volume_column, max_depth_column, "geometry"),
        prefix,
    )
    if vectors.crs is None:
        raise HydrologyPreparationError(f"{prefix} has no CRS")
    vectors = vectors.to_crs(frozen_projected.crs).copy()
    vectors["geometry"] = [
        normalize_geometry(geometry, f"{prefix} geometry {index}")
        for index, geometry in enumerate(vectors.geometry)
    ]
    source_area = finite_numeric(vectors[source_area_column], f"{prefix} area").to_numpy(
        dtype=np.float64
    )
    fill_volume = finite_numeric(
        vectors[fill_volume_column], f"{prefix} fill volume"
    ).to_numpy(dtype=np.float64)
    max_depth = finite_numeric(
        vectors[max_depth_column], f"{prefix} maximum depth"
    ).to_numpy(dtype=np.float64)
    if np.any(source_area <= 0) or np.any(fill_volume < 0) or np.any(max_depth < 0):
        raise HydrologyPreparationError(f"{prefix} contains invalid physical values")

    count = np.zeros(EXPECTED_FROZEN_TRACTS, dtype=np.int64)
    area_sum = np.zeros(EXPECTED_FROZEN_TRACTS, dtype=np.float64)
    allocated_volume = np.zeros(EXPECTED_FROZEN_TRACTS, dtype=np.float64)
    tract_max_depth = np.zeros(EXPECTED_FROZEN_TRACTS, dtype=np.float64)
    vector_area = frozen_projected.geometry.area.to_numpy(dtype=np.float64)

    spatial_index = vectors.sindex
    positive_intersection_rows = 0
    for tract_row in frozen_projected.itertuples(index=False):
        tract_index = int(tract_row.benchmark_tract_index)
        tract_geometry = tract_row.geometry
        candidate_positions = list(spatial_index.query(tract_geometry, predicate="intersects"))
        seen_ids: set[str] = set()
        for position in candidate_positions:
            vector_geometry = vectors.geometry.iloc[int(position)]
            intersection = tract_geometry.intersection(vector_geometry)
            if intersection.is_empty:
                continue
            intersection_area = float(intersection.area)
            if intersection_area <= 0:
                continue
            positive_intersection_rows += 1
            vector_id = str(vectors[id_column].iloc[int(position)])
            seen_ids.add(vector_id)
            area_sum[tract_index] += intersection_area
            allocated_volume[tract_index] += (
                fill_volume[int(position)]
                * min(1.0, intersection_area / source_area[int(position)])
            )
            tract_max_depth[tract_index] = max(
                tract_max_depth[tract_index], max_depth[int(position)]
            )
        count[tract_index] = len(seen_ids)

    features = {
        f"{prefix}_count": count,
        f"{prefix}_intersection_area_m2": area_sum,
        f"{prefix}_intersection_area_fraction": safe_divide(area_sum, vector_area),
        f"{prefix}_allocated_fill_volume_m3": allocated_volume,
        f"{prefix}_maximum_fill_depth_m": tract_max_depth,
    }
    audit = {
        "source_row_count": int(len(vectors)),
        "positive_tract_vector_intersection_count": positive_intersection_rows,
        "tracts_with_positive_intersection": int((count > 0).sum()),
        "total_intersection_area_m2": float(area_sum.sum()),
        "total_allocated_fill_volume_m3": float(allocated_volume.sum()),
    }
    return features, audit


def residual_sink_features(
    repo_root: Path,
    frozen_projected: gpd.GeoDataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    components = gpd.read_parquet(repo_root / RESIDUAL_COMPONENTS_PATH)
    parents = gpd.read_parquet(repo_root / RESIDUAL_PARENT_BASINS_PATH)
    if len(components) != EXPECTED_RESIDUAL_COMPONENT_ROWS:
        raise HydrologyPreparationError(
            f"Residual component row count {len(components)} != {EXPECTED_RESIDUAL_COMPONENT_ROWS}"
        )
    if len(parents) != EXPECTED_RESIDUAL_PARENT_BASIN_ROWS:
        raise HydrologyPreparationError(
            f"Residual parent-basin row count {len(parents)} != {EXPECTED_RESIDUAL_PARENT_BASIN_ROWS}"
        )

    component_features, component_audit = aggregate_sink_vector(
        components,
        frozen_projected,
        id_column="component_id",
        source_area_column="area_m2",
        fill_volume_column="fill_volume_m3",
        max_depth_column="fill_depth_max_m",
        prefix="residual_deep_fill_component",
    )
    parent_features, parent_audit = aggregate_sink_vector(
        parents,
        frozen_projected,
        id_column="parent_basin_id",
        source_area_column="area_m2",
        fill_volume_column="fill_volume_m3",
        max_depth_column="fill_depth_max_m",
        prefix="residual_deep_fill_parent_basin",
    )
    return {**component_features, **parent_features}, {
        "components": component_audit,
        "parent_basins": parent_audit,
        "interpretation": (
            "Current post-conditioning residual >5 m components are classified "
            "as unclassified in the sealed Stage 04c audit. They are retained as "
            "residual deep-fill diagnostics, not relabelled as accepted real sinks."
        ),
    }


def build_shared_cuvette_relation(
    repo_root: Path,
    cohort: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    columns = [
        "zone_id",
        "physical_cuvette_id",
        "max_depth_class_order",
        "has_deep_patch",
        "physical_cuvette_total_area_m2",
        "intersection_area_m2",
        "fraction_of_physical_cuvette_area",
    ]
    bridge = pd.read_parquet(repo_root / CUVETTE_INTERSECTIONS_PATH, columns=columns)
    require_columns(bridge, columns, "Physical-cuvette tract intersections")
    if len(bridge) != EXPECTED_CUVETTE_INTERSECTION_ROWS:
        raise HydrologyPreparationError(
            f"Physical-cuvette bridge has {len(bridge)} rows, expected "
            f"{EXPECTED_CUVETTE_INTERSECTION_ROWS}"
        )
    bridge["zone_id"] = bridge["zone_id"].map(canonical_zone_id).astype("string")
    bridge["physical_cuvette_id"] = bridge["physical_cuvette_id"].astype("string")
    for column in (
        "max_depth_class_order",
        "physical_cuvette_total_area_m2",
        "intersection_area_m2",
        "fraction_of_physical_cuvette_area",
    ):
        bridge[column] = finite_numeric(bridge[column], f"cuvette bridge::{column}")
    if (bridge["intersection_area_m2"] <= 0).any():
        raise HydrologyPreparationError("Cuvette bridge contains nonpositive intersections")
    if (
        (bridge["fraction_of_physical_cuvette_area"] <= 0)
        | (bridge["fraction_of_physical_cuvette_area"] > 1 + 1e-9)
    ).any():
        raise HydrologyPreparationError("Invalid cuvette intersection fraction")

    zone_to_index = dict(
        zip(
            cohort["zone_id"].astype(str),
            cohort["benchmark_tract_index"].astype(int),
            strict=True,
        )
    )
    bridge = bridge[bridge["zone_id"].astype(str).isin(zone_to_index)].copy()
    bridge["benchmark_tract_index"] = bridge["zone_id"].astype(str).map(zone_to_index)
    if bridge.empty:
        raise HydrologyPreparationError("No cuvette intersections remain in frozen cohort")

    # Defensive aggregation in case a physical-cuvette/tract pair is represented
    # by multiple polygon pieces. Positive-area support is summed exactly.
    pair_rows = (
        bridge.groupby(
            ["physical_cuvette_id", "benchmark_tract_index", "zone_id"],
            as_index=False,
            sort=False,
        )
        .agg(
            max_depth_class_order=("max_depth_class_order", "max"),
            has_deep_patch=("has_deep_patch", "max"),
            physical_cuvette_total_area_m2=("physical_cuvette_total_area_m2", "max"),
            intersection_area_m2=("intersection_area_m2", "sum"),
            fraction_of_physical_cuvette_area=(
                "fraction_of_physical_cuvette_area",
                "sum",
            ),
        )
    )
    pair_rows["fraction_of_physical_cuvette_area"] = pair_rows[
        "fraction_of_physical_cuvette_area"
    ].clip(upper=1.0)

    tract_counts = pair_rows.groupby("physical_cuvette_id", sort=False)[
        "benchmark_tract_index"
    ].nunique()
    cross_ids = tract_counts[tract_counts >= 2].index
    cross = pair_rows[pair_rows["physical_cuvette_id"].isin(cross_ids)].copy()
    if cross.empty:
        raise HydrologyPreparationError("No cross-tract physical cuvettes found")

    aggregate: dict[tuple[int, int], dict[str, float]] = {}
    maximum_tracts_per_cuvette = 0
    generated_pair_contributions = 0
    for _, group in cross.groupby("physical_cuvette_id", sort=False):
        records = list(group.itertuples(index=False))
        maximum_tracts_per_cuvette = max(maximum_tracts_per_cuvette, len(records))
        for left, right in itertools.combinations(records, 2):
            source = int(left.benchmark_tract_index)
            target = int(right.benchmark_tract_index)
            key = (min(source, target), max(source, target))
            values = aggregate.setdefault(
                key,
                {
                    "shared_physical_cuvette_count": 0.0,
                    "shared_deep_physical_cuvette_count": 0.0,
                    "shared_support_area_m2": 0.0,
                    "shared_total_cuvette_area_m2": 0.0,
                    "shared_min_fraction_sum": 0.0,
                    "shared_geometric_mean_fraction_sum": 0.0,
                    "depth_class_order_sum": 0.0,
                    "max_depth_class_order": 0.0,
                },
            )
            depth_order = max(
                int(left.max_depth_class_order), int(right.max_depth_class_order)
            )
            is_deep = bool(left.has_deep_patch) or bool(right.has_deep_patch)
            left_fraction = float(left.fraction_of_physical_cuvette_area)
            right_fraction = float(right.fraction_of_physical_cuvette_area)
            values["shared_physical_cuvette_count"] += 1.0
            values["shared_deep_physical_cuvette_count"] += float(is_deep)
            values["shared_support_area_m2"] += min(
                float(left.intersection_area_m2), float(right.intersection_area_m2)
            )
            values["shared_total_cuvette_area_m2"] += max(
                float(left.physical_cuvette_total_area_m2),
                float(right.physical_cuvette_total_area_m2),
            )
            values["shared_min_fraction_sum"] += min(left_fraction, right_fraction)
            values["shared_geometric_mean_fraction_sum"] += math.sqrt(
                left_fraction * right_fraction
            )
            values["depth_class_order_sum"] += depth_order
            values["max_depth_class_order"] = max(
                values["max_depth_class_order"], float(depth_order)
            )
            generated_pair_contributions += 1

    undirected_rows: list[dict[str, Any]] = []
    for (left, right), values in sorted(aggregate.items()):
        count = int(values["shared_physical_cuvette_count"])
        undirected_rows.append(
            {
                "left_benchmark_tract_index": left,
                "right_benchmark_tract_index": right,
                "shared_physical_cuvette_count": count,
                "shared_deep_physical_cuvette_count": int(
                    values["shared_deep_physical_cuvette_count"]
                ),
                "shared_support_area_m2": values["shared_support_area_m2"],
                "shared_total_cuvette_area_m2": values[
                    "shared_total_cuvette_area_m2"
                ],
                "shared_min_fraction_sum": values["shared_min_fraction_sum"],
                "shared_geometric_mean_fraction_sum": values[
                    "shared_geometric_mean_fraction_sum"
                ],
                "mean_depth_class_order": values["depth_class_order_sum"] / count,
                "max_depth_class_order": int(values["max_depth_class_order"]),
            }
        )
    undirected = pd.DataFrame(undirected_rows)
    if undirected.empty:
        raise HydrologyPreparationError("Shared-cuvette pair aggregation is empty")

    zone_ids = cohort["zone_id"].astype(str).to_numpy()
    directed_rows: list[dict[str, Any]] = []
    for row in undirected.itertuples(index=False):
        for source, target in (
            (int(row.left_benchmark_tract_index), int(row.right_benchmark_tract_index)),
            (int(row.right_benchmark_tract_index), int(row.left_benchmark_tract_index)),
        ):
            directed_rows.append(
                {
                    "edge_id": f"shared_cuvette__{source:03d}__{target:03d}",
                    "relation_type": "shared_cuvette",
                    "source_benchmark_tract_index": source,
                    "target_benchmark_tract_index": target,
                    "source_zone_id": zone_ids[source],
                    "target_zone_id": zone_ids[target],
                    "shared_physical_cuvette_count": int(
                        row.shared_physical_cuvette_count
                    ),
                    "shared_deep_physical_cuvette_count": int(
                        row.shared_deep_physical_cuvette_count
                    ),
                    "shared_support_area_m2": float(row.shared_support_area_m2),
                    "shared_total_cuvette_area_m2": float(
                        row.shared_total_cuvette_area_m2
                    ),
                    "shared_min_fraction_sum": float(row.shared_min_fraction_sum),
                    "shared_geometric_mean_fraction_sum": float(
                        row.shared_geometric_mean_fraction_sum
                    ),
                    "mean_depth_class_order": float(row.mean_depth_class_order),
                    "max_depth_class_order": int(row.max_depth_class_order),
                }
            )
    relation = pd.DataFrame(directed_rows).sort_values(
        ["source_benchmark_tract_index", "target_benchmark_tract_index"],
        kind="stable",
    ).reset_index(drop=True)
    if relation["edge_id"].duplicated().any():
        raise HydrologyPreparationError("Shared-cuvette relation has duplicate edges")
    if (relation["source_benchmark_tract_index"] == relation["target_benchmark_tract_index"]).any():
        raise HydrologyPreparationError("Shared-cuvette relation has self edges")
    reverse_keys = set(
        zip(
            relation["target_benchmark_tract_index"],
            relation["source_benchmark_tract_index"],
            strict=True,
        )
    )
    forward_keys = set(
        zip(
            relation["source_benchmark_tract_index"],
            relation["target_benchmark_tract_index"],
            strict=True,
        )
    )
    if forward_keys != reverse_keys:
        raise HydrologyPreparationError("Shared-cuvette relation is not symmetric")

    n = EXPECTED_FROZEN_TRACTS
    source = relation["source_benchmark_tract_index"].to_numpy(dtype=np.int64)
    node_features = {
        "shared_cuvette_neighbor_count": np.bincount(source, minlength=n),
        "shared_cuvette_count_sum": np.bincount(
            source,
            weights=relation["shared_physical_cuvette_count"].to_numpy(dtype=float),
            minlength=n,
        ),
        "shared_deep_cuvette_count_sum": np.bincount(
            source,
            weights=relation["shared_deep_physical_cuvette_count"].to_numpy(dtype=float),
            minlength=n,
        ),
        "shared_cuvette_support_area_sum_m2": np.bincount(
            source,
            weights=relation["shared_support_area_m2"].to_numpy(dtype=float),
            minlength=n,
        ),
    }
    audit = {
        "source_bridge_row_count": int(len(bridge)),
        "frozen_bridge_row_count": int(len(pair_rows)),
        "cross_tract_physical_cuvette_count_with_two_or_more_frozen_tracts": int(
            len(cross_ids)
        ),
        "maximum_frozen_tract_count_per_physical_cuvette": maximum_tracts_per_cuvette,
        "generated_undirected_pair_contributions": generated_pair_contributions,
        "unique_undirected_pair_count": int(len(undirected)),
        "directed_edge_count": int(len(relation)),
        "symmetric_reverse_edge_contract": True,
        "self_edge_count": 0,
        "support_area_definition": (
            "sum over shared physical cuvettes of min(intersection_area_in_source, "
            "intersection_area_in_target)"
        ),
    }
    return relation, node_features, audit


# ---------------------------------------------------------------------------
# Feature contract and output validation
# ---------------------------------------------------------------------------


def feature_specs() -> list[FeatureSpec]:
    specs: list[FeatureSpec] = [
        FeatureSpec(
            "hydrology_raster_cell_count",
            "routing_grid",
            "denominator_context",
            "cells",
            "Number of 5 m cells whose centres are rasterized inside the tract.",
            False,
        ),
        FeatureSpec(
            "hydrology_rasterized_area_m2",
            "routing_grid",
            "denominator_context",
            "m²",
            "Rasterized tract area equal to hydrology_raster_cell_count × 25 m².",
            False,
        ),
        FeatureSpec(
            "hydrology_vector_area_m2",
            "tract_geometry",
            "denominator_context",
            "m²",
            "Projected vector tract area on the routing CRS.",
            False,
        ),
        FeatureSpec(
            "hydrology_raster_to_vector_area_fraction",
            "tract_geometry",
            "quality_context",
            "fraction",
            "Rasterized tract area divided by projected vector tract area.",
            False,
        ),
    ]

    definitions = {
        "fill_depth_positive_fraction": ("depression_fill", "fraction", "Fraction of tract cells with positive selective-conditioning fill depth."),
        "fill_depth_mean_m": ("depression_fill", "m", "Mean selective-conditioning fill depth over all tract cells, including zeros."),
        "fill_depth_mean_positive_m": ("depression_fill", "m", "Mean fill depth among cells with positive fill depth."),
        "fill_depth_max_m": ("depression_fill", "m", "Maximum selective-conditioning fill depth in the tract."),
        "fill_depth_p90_positive_m_approx": ("depression_fill", "m", "Approximate 90th percentile among positive fill-depth cells."),
        "fill_volume_m3": ("depression_fill", "m³", "Sum of fill depth multiplied by the 25 m² cell area."),
        "preserved_mapped_cuvette_basin_fraction": ("preserved_basin_mask", "fraction", "Fraction of tract cells in preserved mapped-cuvette parent basins."),
        "preserved_water_body_basin_fraction": ("preserved_basin_mask", "fraction", "Fraction of tract cells in preserved water-body parent basins."),
        "preserved_major_enclosed_sink_fraction": ("preserved_basin_mask", "fraction", "Fraction of tract cells in preserved geometry-only major enclosed sinks."),
        "preserved_any_basin_fraction": ("preserved_basin_mask", "fraction", "Fraction of tract cells in any preserved parent-basin class."),
        "d8_slope_to_receiver_mean": ("d8_routing", "rise/run", "Mean nonnegative D8 slope to receiver over tract cells."),
        "d8_slope_to_receiver_max": ("d8_routing", "rise/run", "Maximum D8 slope to receiver in the tract."),
        "d8_slope_to_receiver_p90_approx": ("d8_routing", "rise/run", "Approximate 90th percentile D8 slope to receiver."),
        "d8_routed_cell_fraction": ("d8_routing", "fraction", "Fraction of tract cells having a nonterminal D8 receiver."),
        "d8_terminal_cell_fraction": ("d8_routing", "fraction", "Fraction of tract cells classified as D8 terminals."),
        "d8_accumulation_mean_cells": ("d8_routing", "upstream cells", "Mean D8 flow accumulation including the source cell."),
        "d8_accumulation_max_cells": ("d8_routing", "upstream cells", "Maximum D8 flow accumulation including the source cell."),
        "d8_accumulation_p50_cells_approx": ("d8_routing", "upstream cells", "Approximate median D8 accumulation."),
        "d8_accumulation_p90_cells_approx": ("d8_routing", "upstream cells", "Approximate 90th percentile D8 accumulation."),
        "d8_accumulation_p99_cells_approx": ("d8_routing", "upstream cells", "Approximate 99th percentile D8 accumulation."),
        "d8_log1p_accumulation_mean": ("d8_routing", "log1p(upstream cells)", "Mean log1p D8 accumulation."),
        "d8_contributing_area_mean_m2": ("d8_routing", "m²", "Mean D8 contributing area. This is the physical-unit form of accumulation × 25 m²."),
        "d8_contributing_area_max_m2": ("d8_routing", "m²", "Maximum D8 contributing area."),
        "d8_log1p_contributing_area_mean": ("d8_routing", "log1p(m²)", "Mean log1p D8 contributing area."),
        "terminal_exterior_outlet_fraction": ("d8_terminal_type", "fraction", "Fraction of tract cells that are exterior-domain outlets."),
        "terminal_unclassified_sink_fraction": ("d8_terminal_type", "fraction", "Fraction of tract cells that are unclassified interior sinks."),
        "terminal_preserved_mapped_cuvette_fraction": ("d8_terminal_type", "fraction", "Fraction of tract cells terminal in preserved mapped-cuvette basins."),
        "terminal_preserved_water_body_fraction": ("d8_terminal_type", "fraction", "Fraction of tract cells terminal in preserved water-body basins."),
        "terminal_preserved_major_enclosed_sink_fraction": ("d8_terminal_type", "fraction", "Fraction of tract cells terminal in preserved major enclosed sinks."),
        "terminal_interior_sink_fraction": ("d8_terminal_type", "fraction", "Fraction of tract cells in any interior terminal category."),
        "terminal_preserved_sink_fraction": ("d8_terminal_type", "fraction", "Fraction of tract cells in preserved interior terminal categories."),
        "d8_outgoing_crossing_cell_count": ("d8_relation", "cell links", "Number of routed cell links leaving the source tract label."),
        "d8_outgoing_crossing_fraction_of_routed": ("d8_relation", "fraction", "Outgoing cross-tract or external links divided by routed tract cells."),
        "d8_outgoing_to_frozen_cell_count": ("d8_relation", "cell links", "Number of outgoing D8 cell links entering another frozen tract."),
        "d8_outgoing_to_frozen_fraction_of_routed": ("d8_relation", "fraction", "Outgoing links to frozen tracts divided by routed tract cells."),
        "d8_outgoing_to_excluded_tract_cell_count": ("d8_relation", "cell links", "Outgoing D8 links entering one of the 56 noncohort Montréal tracts."),
        "d8_outgoing_to_unlabelled_domain_cell_count": ("d8_relation", "cell links", "Outgoing D8 links entering the buffered domain outside all 540 tract labels."),
        "d8_outgoing_crossing_accumulation_sum_cells": ("d8_relation", "upstream cells", "Sum of source-cell accumulation over all outgoing tract-boundary crossings."),
        "d8_incoming_crossing_cell_count": ("d8_relation", "cell links", "Incoming D8 boundary links from other frozen tracts."),
        "d8_incoming_crossing_accumulation_sum_cells": ("d8_relation", "upstream cells", "Accumulation-weighted incoming D8 boundary support from frozen tracts."),
        "d8_downstream_neighbor_count": ("d8_relation", "tracts", "Number of distinct frozen downstream tract neighbours."),
        "d8_upstream_neighbor_count": ("d8_relation", "tracts", "Number of distinct frozen upstream tract neighbours."),
        "nhn_water_overlap_area_m2": ("nhn_water", "m²", "Area of tract overlap with the sealed dissolved NHN water mask."),
        "nhn_water_overlap_fraction": ("nhn_water", "fraction", "NHN water overlap area divided by projected tract area."),
        "nhn_water_distance_m": ("nhn_water", "m", "Minimum projected distance from the tract geometry to the NHN water mask."),
        "nhn_water_intersects": ("nhn_water", "indicator", "One when the tract has positive-area overlap with the NHN water mask."),
        "shared_cuvette_neighbor_count": ("shared_cuvette_relation", "tracts", "Number of distinct frozen tracts sharing at least one reconstructed physical cuvette."),
        "shared_cuvette_count_sum": ("shared_cuvette_relation", "pair-cuvette incidences", "Sum of shared physical-cuvette counts over relation neighbours."),
        "shared_deep_cuvette_count_sum": ("shared_cuvette_relation", "pair-cuvette incidences", "Sum of shared deep physical-cuvette counts over relation neighbours."),
        "shared_cuvette_support_area_sum_m2": ("shared_cuvette_relation", "m²", "Sum of pairwise shared-cuvette support area over relation neighbours."),
    }
    for name, (source, unit, definition) in definitions.items():
        approximation = None
        if name.endswith("_approx"):
            approximation = (
                f"{HISTOGRAM_BIN_COUNT}-bin log1p histogram with geometric bin midpoint"
            )
        default = not name.startswith("d8_contributing_area_")
        if name == "d8_log1p_contributing_area_mean":
            default = False
        specs.append(
            FeatureSpec(
                name,
                source,
                "hydrological_feature",
                unit,
                definition,
                default,
                approximation,
            )
        )

    for prefix, source_name, label in (
        (
            "residual_deep_fill_component",
            "residual_sink_components",
            "post-conditioning residual deep-fill component",
        ),
        (
            "residual_deep_fill_parent_basin",
            "residual_sink_parent_basins",
            "post-conditioning residual deep-fill parent basin",
        ),
    ):
        specs.extend(
            [
                FeatureSpec(
                    f"{prefix}_count",
                    source_name,
                    "count_feature",
                    "features",
                    f"Number of {label}s with positive-area tract intersection.",
                ),
                FeatureSpec(
                    f"{prefix}_intersection_area_m2",
                    source_name,
                    "exposure_feature",
                    "m²",
                    f"Summed positive tract intersection area of {label}s.",
                ),
                FeatureSpec(
                    f"{prefix}_intersection_area_fraction",
                    source_name,
                    "exposure_feature",
                    "fraction",
                    f"{label.capitalize()} intersection area divided by tract area.",
                ),
                FeatureSpec(
                    f"{prefix}_allocated_fill_volume_m3",
                    source_name,
                    "exposure_feature",
                    "m³",
                    f"Source fill volume allocated by positive intersection-area fraction for {label}s.",
                ),
                FeatureSpec(
                    f"{prefix}_maximum_fill_depth_m",
                    source_name,
                    "severity_feature",
                    "m",
                    f"Maximum source fill depth among intersecting {label}s.",
                ),
            ]
        )
    return specs


def variable_statistics(
    features: pd.DataFrame,
    specs: Sequence[FeatureSpec],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        values = pd.to_numeric(features[spec.name], errors="coerce")
        finite = values.notna() & np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))
        observed = values[finite]
        unique_count = int(observed.nunique(dropna=True))
        rows.append(
            {
                "feature": spec.name,
                "source_family": spec.source_family,
                "role": spec.role,
                "unit": spec.unit,
                "available_count": int(finite.sum()),
                "missing_count": int((~finite).sum()),
                "unique_non_null_count": unique_count,
                "is_constant_non_null": bool(unique_count <= 1),
                "minimum": float(observed.min()) if len(observed) else None,
                "p01": float(observed.quantile(0.01)) if len(observed) else None,
                "p10": float(observed.quantile(0.10)) if len(observed) else None,
                "median": float(observed.quantile(0.50)) if len(observed) else None,
                "p90": float(observed.quantile(0.90)) if len(observed) else None,
                "p99": float(observed.quantile(0.99)) if len(observed) else None,
                "maximum": float(observed.max()) if len(observed) else None,
                "mean": float(observed.mean()) if len(observed) else None,
                "default_requested": spec.default_model_input,
                "default_model_input": bool(
                    spec.default_model_input and len(observed) > 0 and unique_count > 1
                ),
            }
        )
    return pd.DataFrame(rows)


def build_observed_mask(
    features: pd.DataFrame,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    identity = features[list(IDENTITY_COLUMNS)].copy()
    mask_arrays = {
        name: (
            pd.to_numeric(features[name], errors="coerce").notna()
            & np.isfinite(
                pd.to_numeric(features[name], errors="coerce").to_numpy(
                    dtype=float, na_value=np.nan
                )
            )
        )
        for name in feature_names
    }
    mask = pd.concat([identity, pd.DataFrame(mask_arrays)], axis=1)
    if mask[list(feature_names)].isna().any().any():
        raise HydrologyPreparationError("Observed mask contains null cells")
    return mask


def relation_manifest(
    d8: pd.DataFrame,
    cuvette: pd.DataFrame,
    repo_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE_NAME,
        "node_universe": {
            "count": EXPECTED_FROZEN_TRACTS,
            "index_column": "benchmark_tract_index",
            "index_range": [0, EXPECTED_FROZEN_TRACTS - 1],
        },
        "relations": [
            {
                "relation_type": "d8_surface_flow",
                "path": relative_to_repo(
                    output_root / HYDROLOGY_DIRNAME / D8_RELATION_FILENAME,
                    repo_root,
                ),
                "edge_count": int(len(d8)),
                "directed": True,
                "symmetric": False,
                "self_edges": False,
                "default_enabled": True,
                "source_index_column": "source_benchmark_tract_index",
                "target_index_column": "target_benchmark_tract_index",
                "edge_attribute_columns": [
                    column
                    for column in d8.columns
                    if column
                    not in {
                        "edge_id",
                        "relation_type",
                        "source_benchmark_tract_index",
                        "target_benchmark_tract_index",
                        "source_zone_id",
                        "target_zone_id",
                    }
                ],
                "interpretation": (
                    "Directed boundary-crossing links induced by validated D8 "
                    "source-cell/receiver-cell pairs."
                ),
            },
            {
                "relation_type": "shared_cuvette",
                "path": relative_to_repo(
                    output_root / HYDROLOGY_DIRNAME / CUVETTE_RELATION_FILENAME,
                    repo_root,
                ),
                "edge_count": int(len(cuvette)),
                "directed": True,
                "symmetric": True,
                "self_edges": False,
                "default_enabled": True,
                "source_index_column": "source_benchmark_tract_index",
                "target_index_column": "target_benchmark_tract_index",
                "edge_attribute_columns": [
                    column
                    for column in cuvette.columns
                    if column
                    not in {
                        "edge_id",
                        "relation_type",
                        "source_benchmark_tract_index",
                        "target_benchmark_tract_index",
                        "source_zone_id",
                        "target_zone_id",
                    }
                ],
                "interpretation": (
                    "Symmetric directed representation of reconstructed physical "
                    "cuvettes intersecting multiple frozen tracts."
                ),
            },
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root. Default: current directory.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=WORKSPACE_ROOT,
        help=(
            "G2.2 information-enrichment workspace, relative to repo root unless absolute."
        ),
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=512,
        help="Raster processing block size in cells. Default: 512.",
    )
    parser.add_argument(
        "--skip-source-hash-verification",
        action="store_true",
        help="Diagnostic only. Do not use for a sealed release.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    started_at = utc_now_iso()
    repo_root = args.repo_root.resolve()
    output_root = (
        args.output_root.resolve()
        if args.output_root.is_absolute()
        else (repo_root / args.output_root).resolve()
    )
    if args.block_size <= 0:
        raise HydrologyPreparationError("--block-size must be positive")

    hydrology_dir = output_root / HYDROLOGY_DIRNAME
    metadata_dir = output_root / METADATA_DIRNAME
    hydrology_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    print("Verifying sealed hydrology source hashes", flush=True)
    source_inventory = verify_hashes(
        repo_root, skip=args.skip_source_hash_verification
    )
    print("Validating upstream hydrology, cuvette, and NHN audits", flush=True)
    upstream = verify_upstream_audits(repo_root)

    print("Loading frozen 484-tract cohort and 540-tract geometry universe", flush=True)
    cohort, universe, frozen_geometry = load_cohort_and_geometries(repo_root)
    print("Verifying additive overlap with frozen G2.1 static features", flush=True)
    base_overlap_audit = verify_base_static_overlap_contract(repo_root, cohort)

    print("Opening routing grid and rasterizing exact tract labels", flush=True)
    with rasterio.open(repo_root / FLOW_DIRECTION_PATH) as reference:
        labels, universe_projected, label_audit = build_tract_label_raster(
            universe, reference
        )
    frozen_projected = universe_projected[
        universe_projected["benchmark_tract_index"].notna()
    ].copy()
    frozen_projected["benchmark_tract_index"] = frozen_projected[
        "benchmark_tract_index"
    ].astype("int64")
    frozen_projected = frozen_projected.sort_values(
        "benchmark_tract_index", kind="stable"
    ).reset_index(drop=True)

    print("Aggregating 5 m hydrology rasters and extracting D8 tract links", flush=True)
    raster_features, d8_relation, raster_relation_audit = aggregate_rasters_and_d8(
        repo_root,
        cohort,
        universe_projected,
        labels,
        upstream["surface_routing"],
        block_size=args.block_size,
    )
    # Release the largest in-memory artifact before vector relation construction.
    del labels

    print("Computing exact NHN water exposure", flush=True)
    water_features, water_audit = nhn_water_features(repo_root, frozen_projected)

    print("Intersecting residual deep-fill components and parent basins", flush=True)
    sink_features, sink_vector_audit = residual_sink_features(
        repo_root, frozen_projected
    )

    print("Building symmetric shared-cuvette relation", flush=True)
    cuvette_relation, cuvette_node_features, cuvette_relation_audit = (
        build_shared_cuvette_relation(repo_root, cohort)
    )

    print("Assembling tract hydrology feature table and mask", flush=True)
    vector_area = frozen_projected.geometry.area.to_numpy(dtype=np.float64)
    raster_area = frozen_projected["rasterized_area_m2"].to_numpy(dtype=np.float64)
    feature_arrays: dict[str, np.ndarray] = {
        **raster_features,
        "hydrology_vector_area_m2": vector_area,
        "hydrology_raster_to_vector_area_fraction": raster_area / vector_area,
        **water_features,
        **sink_features,
        **cuvette_node_features,
    }
    specs = feature_specs()
    spec_names = [spec.name for spec in specs]
    if len(spec_names) != len(set(spec_names)):
        raise HydrologyPreparationError("Feature contract contains duplicate names")
    missing_arrays = sorted(set(spec_names) - set(feature_arrays))
    extra_arrays = sorted(set(feature_arrays) - set(spec_names))
    if missing_arrays or extra_arrays:
        raise HydrologyPreparationError(
            f"Feature-array contract mismatch. Missing={missing_arrays}, extra={extra_arrays}"
        )

    features = cohort[list(IDENTITY_COLUMNS)].copy()
    feature_frame = pd.DataFrame(
        {
            name: np.asarray(feature_arrays[name])
            for name in spec_names
        }
    )
    features = pd.concat([features, feature_frame], axis=1)
    if len(features) != EXPECTED_FROZEN_TRACTS:
        raise HydrologyPreparationError("Hydrology feature table row count changed")
    for name in spec_names:
        values = pd.to_numeric(features[name], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        if np.any(~np.isfinite(values)):
            raise HydrologyPreparationError(f"Hydrology feature {name} is nonfinite")
    mask = build_observed_mask(features, spec_names)
    stats = variable_statistics(features, specs)
    default_features = stats.loc[stats["default_model_input"], "feature"].tolist()
    if not default_features:
        raise HydrologyPreparationError("No nonconstant default hydrology features")

    tract_feature_path = hydrology_dir / TRACT_FEATURES_FILENAME
    tract_mask_path = hydrology_dir / TRACT_MASK_FILENAME
    d8_relation_path = hydrology_dir / D8_RELATION_FILENAME
    cuvette_relation_path = hydrology_dir / CUVETTE_RELATION_FILENAME
    feature_schema_path = metadata_dir / FEATURE_SCHEMA_FILENAME
    relation_manifest_path = metadata_dir / RELATION_MANIFEST_FILENAME
    audit_path = metadata_dir / PREPARATION_AUDIT_FILENAME
    stats_path = metadata_dir / VARIABLE_STATS_FILENAME
    source_inventory_path = metadata_dir / SOURCE_INVENTORY_FILENAME

    print("Writing hydrology feature, mask, and relation Parquet artifacts", flush=True)
    atomic_write_parquet(features, tract_feature_path)
    atomic_write_parquet(mask, tract_mask_path)
    atomic_write_parquet(d8_relation, d8_relation_path)
    atomic_write_parquet(cuvette_relation, cuvette_relation_path)
    atomic_write_csv(stats, stats_path)
    atomic_write_csv(source_inventory, source_inventory_path)

    schema_payload = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE_NAME,
        "script_name": SCRIPT_NAME,
        "script_version": SCRIPT_VERSION,
        "row_unit": "frozen 2021 census tract",
        "row_count": EXPECTED_FROZEN_TRACTS,
        "identity_columns": list(IDENTITY_COLUMNS),
        "feature_count": len(specs),
        "default_model_feature_count": len(default_features),
        "default_model_features": default_features,
        "features": [
            {
                "name": spec.name,
                "source_family": spec.source_family,
                "role": spec.role,
                "unit": spec.unit,
                "definition": spec.definition,
                "default_requested": spec.default_model_input,
                "default_model_input": spec.name in set(default_features),
                "approximation": spec.approximation,
            }
            for spec in specs
        ],
        "base_profile_overlap_policy": {
            "mapped_cuvette_tract_features": (
                "Already present in the frozen G2.1 static feature table and not "
                "duplicated here. The physical-cuvette bridge is used to create "
                "the new shared_cuvette relation."
            ),
            "lidar_elevation_and_local_slope": (
                "Already present in the frozen G2.1 static feature table and not "
                "duplicated here. This stage adds hydrological conditioning and "
                "routing variables."
            ),
            "contributing_area": (
                "Preserved in physical units, but default-disabled because it is "
                "exactly accumulation_cells × 25 m²."
            ),
        },
        "missing_value_policy": (
            "No imputation. Structural absence is represented by observed zero; "
            "the separate mask marks physically observed values."
        ),
    }
    relation_payload = relation_manifest(
        d8_relation, cuvette_relation, repo_root, output_root
    )
    atomic_write_json(feature_schema_path, schema_payload)
    atomic_write_json(relation_manifest_path, relation_payload)

    output_paths = {
        "tract_features": tract_feature_path,
        "tract_observed_mask": tract_mask_path,
        "d8_surface_flow_relation": d8_relation_path,
        "shared_cuvette_relation": cuvette_relation_path,
        "feature_schema": feature_schema_path,
        "relation_manifest": relation_manifest_path,
        "variable_stats": stats_path,
        "source_inventory": source_inventory_path,
    }
    output_records = {
        name: {
            "path": relative_to_repo(path, repo_root),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in output_paths.items()
    }

    validation = {
        "source_hashes_verified": bool(
            args.skip_source_hash_verification is False
            and source_inventory["hash_verified"].eq(True).all()
        ),
        "upstream_audits_pass": True,
        "cohort_has_exactly_484_rows": len(cohort) == EXPECTED_FROZEN_TRACTS,
        "cohort_index_is_exactly_0_through_483": bool(
            np.array_equal(
                cohort["benchmark_tract_index"].to_numpy(),
                np.arange(EXPECTED_FROZEN_TRACTS),
            )
        ),
        "feature_table_has_exactly_484_rows": len(features) == EXPECTED_FROZEN_TRACTS,
        "feature_table_zone_ids_unique": not features["zone_id"].duplicated().any(),
        "feature_values_all_finite": bool(
            np.isfinite(features[spec_names].to_numpy(dtype=float)).all()
        ),
        "mask_matches_feature_availability": bool(mask[spec_names].all().all()),
        "d8_relation_nonempty": not d8_relation.empty,
        "d8_relation_has_no_self_edges": bool(
            (
                d8_relation["source_benchmark_tract_index"]
                != d8_relation["target_benchmark_tract_index"]
            ).all()
        ),
        "d8_relation_edge_ids_unique": not d8_relation["edge_id"].duplicated().any(),
        "shared_cuvette_relation_nonempty": not cuvette_relation.empty,
        "shared_cuvette_relation_symmetric": cuvette_relation_audit[
            "symmetric_reverse_edge_contract"
        ],
        "shared_cuvette_relation_has_no_self_edges": bool(
            (
                cuvette_relation["source_benchmark_tract_index"]
                != cuvette_relation["target_benchmark_tract_index"]
            ).all()
        ),
        "shared_cuvette_edge_ids_unique": not cuvette_relation[
            "edge_id"
        ].duplicated().any(),
        "contributing_area_equals_accumulation_times_cell_area": (
            raster_relation_audit["raster_aggregation"][
                "maximum_abs_contributing_area_identity_error_m2"
            ]
            <= 1e-6
        ),
        "ready_for_information_enrichment_overlay": True,
        "ready_for_hydrology_ablation": True,
        "ready_for_multi_relation_adapter": True,
    }
    failed_validation = sorted(key for key, value in validation.items() if value is not True)
    if failed_validation:
        raise HydrologyPreparationError(
            f"Final hydrology validation failed: {failed_validation}"
        )

    finished_at = utc_now_iso()
    elapsed = time.perf_counter() - started
    audit_payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "stage": STAGE_NAME,
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "path": relative_to_repo(Path(__file__).resolve(), repo_root),
            "sha256": sha256_file(Path(__file__).resolve()),
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            "elapsed_seconds": elapsed,
            "python": sys.version,
            "platform": platform.platform(),
        },
        "parameters": {
            "block_size": args.block_size,
            "strict_source_hash_verification": not args.skip_source_hash_verification,
            "tract_rasterization_all_touched": False,
            "cell_area_m2": EXPECTED_CELL_AREA_M2,
            "flow_direction_convention": "ESRI_D8",
            "accumulation_includes_self": True,
        },
        "source_inventory": source_inventory.to_dict(orient="records"),
        "upstream_contracts": {
            "surface_routing_required_flags": upstream[
                "required_surface_routing_flags"
            ],
            "hydrologic_dem_status": upstream["hydrologic_dem"].get("status"),
            "sink_classification_status": upstream["sink_classification"].get(
                "status"
            ),
            "surface_routing_status": upstream["surface_routing"].get("status"),
            "physical_cuvette_status": upstream["physical_cuvettes"].get("status"),
            "nhn_water_status": upstream["nhn_water"].get("status"),
        },
        "base_static_overlap_contract": base_overlap_audit,
        "cohort": {
            "row_count": len(cohort),
            "benchmark_index_min": int(cohort["benchmark_tract_index"].min()),
            "benchmark_index_max": int(cohort["benchmark_tract_index"].max()),
            "zone_id_count": int(cohort["zone_id"].nunique()),
        },
        "tract_label_raster": label_audit,
        **raster_relation_audit,
        "nhn_water": water_audit,
        "residual_sink_vectors": sink_vector_audit,
        "shared_cuvette_relation": cuvette_relation_audit,
        "features": {
            "feature_count": len(specs),
            "default_model_feature_count": len(default_features),
            "nondefault_or_constant_feature_count": int(
                len(specs) - len(default_features)
            ),
            "all_features_physically_observed": bool(mask[spec_names].all().all()),
        },
        "interpretation": {
            "represents": [
                "selectively conditioned surface depressions",
                "deterministic D8 overland routing",
                "preserved parent-basin classes",
                "NHN mapped water exposure",
                "post-conditioning residual deep-fill diagnostics",
                "cross-tract reconstructed physical cuvettes",
            ],
            "does_not_represent": [
                "underground sewer topology",
                "culvert connectivity",
                "pumping operations",
                "rainfall forcing",
                "infiltration",
                "hydraulic backwater",
                "observed inundation",
            ],
        },
        "validation": validation,
        "readiness": {
            "ready_for_information_enrichment_overlay": True,
            "ready_for_hydrology_ablation": True,
            "ready_for_multi_relation_adapter": True,
        },
        "outputs": output_records,
    }
    atomic_write_json(audit_path, audit_payload)

    print("Status: PASS")
    print(
        f"Hydrology tract state: {len(features):,} rows × {len(specs):,} features; "
        f"{len(default_features):,} nonconstant default candidates"
    )
    print(
        f"D8 surface-flow relation: {len(d8_relation):,} directed edges; "
        f"{int(d8_relation['crossing_cell_count'].sum()):,} boundary-crossing cells"
    )
    print(
        f"Shared-cuvette relation: {len(cuvette_relation):,} directed symmetric edges "
        f"from {cuvette_relation_audit['unique_undirected_pair_count']:,} tract pairs"
    )
    print(f"Tract features: {tract_feature_path}")
    print(f"Observed mask: {tract_mask_path}")
    print(f"D8 relation: {d8_relation_path}")
    print(f"Shared-cuvette relation: {cuvette_relation_path}")
    print(f"Feature schema: {feature_schema_path}")
    print(f"Relation manifest: {relation_manifest_path}")
    print(f"Preparation audit: {audit_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (HydrologyPreparationError, FileNotFoundError, ValueError) as exc:
        print("Status: FAIL", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
