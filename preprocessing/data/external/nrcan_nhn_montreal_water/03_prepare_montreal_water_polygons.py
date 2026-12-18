#!/usr/bin/env python3
"""Prepare official NHN surface-water polygons for Montréal hydrology.

This stage consumes the validated NHN FGDB acquisition and creates two distinct
products:

1. ``montreal_nhn_water_polygons.parquet``
   Feature-preserving waterbody polygons clipped to the exact Stage 4 Montréal
   hydrology domain. Original NHN attributes are retained, Z coordinates are
   removed, geometries are repaired, and mapped island overlap is subtracted.

2. ``montreal_nhn_water_mask_dissolved.parquet``
   One dissolved polygonal mask representing the union of the corrected
   waterbody features. This is the preferred input for hydrological sink
   classification.

The script also writes clipped island polygons, a GeoPackage containing all
three layers, categorical summaries, a detailed audit, and a Markdown report.

Scientific policy
-----------------
- ``NHN_HD_WATERBODY_2`` is the only primary surface-water polygon source.
- ``NHN_HD_ISLAND_2`` is retained as a diagnostic/reference layer only.
  It is never subtracted from ``NHN_HD_WATERBODY_2`` because large island
  polygons may legitimately contain inland waterbodies.
- Single-line water features are not buffered into artificial polygons.
- No waterbody class, permanency value, or isolation value is filtered out.
- Source attributes remain attached to the feature-preserving output.
- The dissolved mask is a separate product so feature semantics are not lost.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    from pyproj import CRS
    from shapely.geometry import (
        GeometryCollection,
        MultiPolygon,
        Polygon,
    )
    from shapely.ops import unary_union
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install geopandas, numpy, pandas, pyarrow, "
        "pyogrio or fiona, pyproj, and shapely."
    ) from error

try:
    from shapely import force_2d as shapely_force_2d
except ImportError:
    shapely_force_2d = None

try:
    from shapely import make_valid as shapely_make_valid
except ImportError:
    shapely_make_valid = None


SCRIPT_NAME = "03_prepare_montreal_water_polygons.py"
SCRIPT_VERSION = "1.1.0"

DATASET_ROOT = Path("data/external/nrcan_nhn_montreal_water")
DEFAULT_ACQUISITION_AUDIT = (
    DATASET_ROOT
    / "output"
    / "acquisition"
    / "nhn_fgdb_acquisition_audit.json"
)
DEFAULT_LAYER_INVENTORY = (
    DATASET_ROOT
    / "output"
    / "acquisition"
    / "nhn_fgdb_layer_inventory.csv"
)
DEFAULT_STAGE4_AUDIT = Path(
    "data/external/quebec_lidar_montreal_terrain/"
    "outputs/lidar_hydrology/hydrologic_dem_build_audit.json"
)
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "output"

DEFAULT_WATER_LAYER = "NHN_HD_WATERBODY_2"
DEFAULT_ISLAND_LAYER = "NHN_HD_ISLAND_2"
DEFAULT_EXPECTED_ZONE_COUNT = 540
DEFAULT_AREA_TOLERANCE_M2 = 1.0
DEFAULT_MINIMUM_OUTPUT_AREA_M2 = 0.01

WATER_PARQUET = "montreal_nhn_water_polygons.parquet"
MASK_PARQUET = "montreal_nhn_water_mask_dissolved.parquet"
ISLANDS_PARQUET = "montreal_nhn_islands_clipped.parquet"
OUTPUT_GPKG = "montreal_nhn_water_polygons.gpkg"
CLASS_SUMMARY_CSV = "nhn_water_class_summary.csv"
ISLAND_SUMMARY_CSV = "nhn_island_subtraction_summary.csv"
AUDIT_JSON = "nhn_water_preparation_audit.json"
REPORT_MD = "nhn_water_preparation_report.md"

WATER_SUMMARY_FIELDS = (
    "waterDefinition",
    "waterDefinitionText",
    "permanency",
    "isolated",
    "completelyCover",
    "provider",
    "acquisitionTechnique",
)

EXPECTED_WATER_FIELDS = {
    "nid",
    "datasetName",
    "waterDefinition",
    "isolated",
    "permanency",
    "waterDefinitionText",
}

EXPECTED_ISLAND_FIELDS = {
    "nid",
    "datasetName",
    "sandIsland",
    "coastalIsland",
}


class WaterPreparationError(RuntimeError):
    """Raised when the water-polygon preparation contract fails."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare official NHN waterbody polygons and a dissolved Montréal "
            "water mask."
        )
    )
    parser.add_argument(
        "--acquisition-audit",
        type=Path,
        default=DEFAULT_ACQUISITION_AUDIT,
        help=(
            "Validated Stage 2 acquisition audit. "
            f"Default: {DEFAULT_ACQUISITION_AUDIT}"
        ),
    )
    parser.add_argument(
        "--layer-inventory",
        type=Path,
        default=DEFAULT_LAYER_INVENTORY,
        help=(
            "Stage 2 FGDB layer inventory. "
            f"Default: {DEFAULT_LAYER_INVENTORY}"
        ),
    )
    parser.add_argument(
        "--stage4-audit",
        type=Path,
        default=DEFAULT_STAGE4_AUDIT,
        help=(
            "Hydrological DEM build audit used to reconstruct the exact "
            f"study domain. Default: {DEFAULT_STAGE4_AUDIT}"
        ),
    )
    parser.add_argument(
        "--benchmark-path",
        type=Path,
        default=None,
        help=(
            "Optional canonical benchmark-table override. By default, use "
            "the path recorded by Stage 4."
        ),
    )
    parser.add_argument(
        "--geometry-path",
        type=Path,
        default=None,
        help=(
            "Optional canonical tract-geometry override. By default, use "
            "the path recorded by Stage 4."
        ),
    )
    parser.add_argument(
        "--benchmark-id-column",
        default=None,
        help="Optional benchmark identifier-column override.",
    )
    parser.add_argument(
        "--geometry-id-column",
        default=None,
        help="Optional tract-geometry identifier-column override.",
    )
    parser.add_argument(
        "--buffer-m",
        type=float,
        default=None,
        help=(
            "Optional study-domain buffer override. By default, use the "
            "Stage 4 audit value."
        ),
    )
    parser.add_argument(
        "--expected-zone-count",
        type=int,
        default=DEFAULT_EXPECTED_ZONE_COUNT,
        help=(
            "Expected number of canonical benchmark zones. "
            f"Default: {DEFAULT_EXPECTED_ZONE_COUNT}"
        ),
    )
    parser.add_argument(
        "--water-layer",
        default=DEFAULT_WATER_LAYER,
        help=f"Primary NHN waterbody layer. Default: {DEFAULT_WATER_LAYER}",
    )
    parser.add_argument(
        "--island-layer",
        default=DEFAULT_ISLAND_LAYER,
        help=f"NHN island correction layer. Default: {DEFAULT_ISLAND_LAYER}",
    )
    parser.add_argument(
        "--area-tolerance-m2",
        type=float,
        default=DEFAULT_AREA_TOLERANCE_M2,
        help=(
            "Absolute tolerance for area-conservation validations. "
            f"Default: {DEFAULT_AREA_TOLERANCE_M2}"
        ),
    )
    parser.add_argument(
        "--minimum-output-area-m2",
        type=float,
        default=DEFAULT_MINIMUM_OUTPUT_AREA_M2,
        help=(
            "Discard polygon fragments smaller than this threshold after "
            f"clipping and subtraction. Default: {DEFAULT_MINIMUM_OUTPUT_AREA_M2}"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing preparation outputs.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def canonical_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def ensure_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")


def load_json(path: Path, label: str) -> dict[str, Any]:
    ensure_file(path, label)
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise WaterPreparationError(f"{label} must contain a JSON object.")
    return value


def nested(mapping_value: Mapping[str, Any], *keys: str) -> Any:
    current: Any = mapping_value
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            raise WaterPreparationError(
                "Missing required audit key: " + ".".join(keys)
            )
        current = current[key]
    return current


def prepare_outputs(
    output_dir: Path,
    overwrite: bool,
) -> dict[str, Path]:
    outputs = {
        "water_polygons": output_dir / WATER_PARQUET,
        "water_mask": output_dir / MASK_PARQUET,
        "islands": output_dir / ISLANDS_PARQUET,
        "gpkg": output_dir / OUTPUT_GPKG,
        "class_summary": output_dir / CLASS_SUMMARY_CSV,
        "island_summary": output_dir / ISLAND_SUMMARY_CSV,
        "audit": output_dir / AUDIT_JSON,
        "report": output_dir / REPORT_MD,
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Water-polygon outputs already exist. Re-run with --overwrite:\n- "
            + "\n- ".join(str(path) for path in existing)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for path in existing:
            if path.is_file() or path.is_symlink():
                path.unlink()
            else:
                raise WaterPreparationError(
                    f"Refusing to remove non-file output path: {path}"
                )
    return outputs


def read_tabular(path: Path) -> pd.DataFrame:
    suffix = path.suffix.casefold()
    if suffix in {".parquet", ".geoparquet"}:
        return pd.read_parquet(path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise WaterPreparationError(
        f"Unsupported benchmark-table format: {path}"
    )


def read_geospatial(path: Path) -> gpd.GeoDataFrame:
    suffix = path.suffix.casefold()
    if suffix in {".parquet", ".geoparquet"}:
        return gpd.read_parquet(path)
    return gpd.read_file(path)


def make_valid_geometry(geometry: Any) -> Any:
    if geometry is None or geometry.is_empty:
        return geometry
    if geometry.is_valid:
        return geometry
    if shapely_make_valid is not None:
        return shapely_make_valid(geometry)
    return geometry.buffer(0)


def force_2d_geometry(geometry: Any) -> Any:
    if geometry is None or geometry.is_empty:
        return geometry
    if shapely_force_2d is not None:
        return shapely_force_2d(geometry)

    # Fallback for older Shapely versions.
    if isinstance(geometry, Polygon):
        exterior = [(x, y) for x, y, *_ in geometry.exterior.coords]
        interiors = [
            [(x, y) for x, y, *_ in ring.coords]
            for ring in geometry.interiors
        ]
        return Polygon(exterior, interiors)
    if isinstance(geometry, MultiPolygon):
        return MultiPolygon(
            [force_2d_geometry(part) for part in geometry.geoms]
        )
    if isinstance(geometry, GeometryCollection):
        return GeometryCollection(
            [force_2d_geometry(part) for part in geometry.geoms]
        )
    return geometry


def collect_polygon_parts(geometry: Any) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return [
            part for part in geometry.geoms
            if not part.is_empty
        ]
    if isinstance(geometry, GeometryCollection):
        parts: list[Polygon] = []
        for child in geometry.geoms:
            parts.extend(collect_polygon_parts(child))
        return parts
    return []


def polygonal_only(
    geometry: Any,
    *,
    minimum_area_m2: float = 0.0,
) -> Any:
    geometry = force_2d_geometry(make_valid_geometry(geometry))
    parts = [
        make_valid_geometry(part)
        for part in collect_polygon_parts(geometry)
        if part.area >= minimum_area_m2
    ]
    parts = [
        part
        for part in parts
        if part is not None
        and not part.is_empty
        and part.area >= minimum_area_m2
    ]
    if not parts:
        return None
    merged = make_valid_geometry(unary_union(parts))
    final_parts = [
        part
        for part in collect_polygon_parts(merged)
        if part.area >= minimum_area_m2
    ]
    if not final_parts:
        return None
    if len(final_parts) == 1:
        return final_parts[0]
    return MultiPolygon(final_parts)


def geometry_has_z(geometry: Any) -> bool:
    if geometry is None or geometry.is_empty:
        return False
    return bool(getattr(geometry, "has_z", False))


def geometry_type_is_polygonal(geometry: Any) -> bool:
    return isinstance(geometry, (Polygon, MultiPolygon))


def load_domain_contract(
    *,
    stage4_audit: Mapping[str, Any],
    benchmark_override: Path | None,
    geometry_override: Path | None,
    benchmark_id_override: str | None,
    geometry_id_override: str | None,
    buffer_override: float | None,
    expected_zone_count: int,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    benchmark_path = (
        benchmark_override
        if benchmark_override is not None
        else Path(
            str(
                nested(
                    stage4_audit,
                    "inputs",
                    "benchmark_and_geometries",
                    "benchmark_path",
                )
            )
        )
    )
    geometry_path = (
        geometry_override
        if geometry_override is not None
        else Path(
            str(
                nested(
                    stage4_audit,
                    "inputs",
                    "benchmark_and_geometries",
                    "geometry_path",
                )
            )
        )
    )
    benchmark_id_column = (
        benchmark_id_override
        if benchmark_id_override is not None
        else str(
            nested(
                stage4_audit,
                "inputs",
                "benchmark_and_geometries",
                "benchmark_id_column",
            )
        )
    )
    geometry_id_column = (
        geometry_id_override
        if geometry_id_override is not None
        else str(
            nested(
                stage4_audit,
                "inputs",
                "benchmark_and_geometries",
                "geometry_id_column",
            )
        )
    )
    buffer_m = (
        float(buffer_override)
        if buffer_override is not None
        else float(nested(stage4_audit, "parameters", "buffer_m"))
    )
    routing_crs_wkt = str(nested(stage4_audit, "grid", "crs_wkt"))

    ensure_file(benchmark_path, "Canonical benchmark table")
    ensure_file(geometry_path, "Canonical tract geometry layer")

    benchmark = read_tabular(benchmark_path)
    if benchmark_id_column not in benchmark.columns:
        raise WaterPreparationError(
            f"Benchmark ID column {benchmark_id_column!r} is absent."
        )

    benchmark_ids = benchmark[benchmark_id_column].map(canonical_text)
    if (benchmark_ids == "").any():
        raise WaterPreparationError("Benchmark contains empty zone IDs.")
    if benchmark_ids.duplicated().any():
        duplicates = benchmark_ids[
            benchmark_ids.duplicated(keep=False)
        ].unique()[:10]
        raise WaterPreparationError(
            f"Benchmark contains duplicate zone IDs: {list(duplicates)}"
        )
    if len(benchmark_ids) != expected_zone_count:
        raise WaterPreparationError(
            f"Expected {expected_zone_count} benchmark rows, found "
            f"{len(benchmark_ids)}."
        )

    tracts = read_geospatial(geometry_path)
    if tracts.crs is None:
        raise WaterPreparationError(
            f"Tract geometry layer has no CRS: {geometry_path}"
        )
    if geometry_id_column not in tracts.columns:
        raise WaterPreparationError(
            f"Geometry ID column {geometry_id_column!r} is absent."
        )

    tracts = tracts.copy()
    tracts["_canonical_zone_id"] = tracts[
        geometry_id_column
    ].map(canonical_text)
    tracts = tracts.loc[
        tracts["_canonical_zone_id"].isin(set(benchmark_ids))
    ].copy()

    if len(tracts) != expected_zone_count:
        found = set(tracts["_canonical_zone_id"])
        missing = sorted(set(benchmark_ids) - found)
        duplicates = tracts.loc[
            tracts["_canonical_zone_id"].duplicated(keep=False),
            "_canonical_zone_id",
        ].unique()
        raise WaterPreparationError(
            f"Expected {expected_zone_count} matched tract geometries, found "
            f"{len(tracts)}. Missing sample={missing[:10]}, "
            f"duplicate sample={list(duplicates[:10])}."
        )

    tracts.geometry = tracts.geometry.map(
        lambda geometry: polygonal_only(geometry)
    )
    unusable = (
        tracts.geometry.isna()
        | tracts.geometry.is_empty
        | ~tracts.geometry.is_valid
    )
    if unusable.any():
        raise WaterPreparationError(
            f"{int(unusable.sum())} tract geometries remain unusable."
        )

    routing_crs = CRS.from_user_input(routing_crs_wkt)
    tracts_routing = tracts.to_crs(routing_crs)
    tract_union = polygonal_only(
        unary_union(list(tracts_routing.geometry))
    )
    if tract_union is None or tract_union.is_empty:
        raise WaterPreparationError("Tract-union geometry is empty.")

    domain_geometry = polygonal_only(tract_union.buffer(buffer_m))
    if domain_geometry is None or domain_geometry.is_empty:
        raise WaterPreparationError("Buffered domain geometry is empty.")

    domain = gpd.GeoDataFrame(
        [{"domain_name": "montreal_lidar_hydrology_domain"}],
        geometry=[domain_geometry],
        crs=routing_crs,
    )
    contract = {
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": sha256_file(benchmark_path),
        "benchmark_id_column": benchmark_id_column,
        "benchmark_row_count": len(benchmark),
        "benchmark_unique_zone_count": int(benchmark_ids.nunique()),
        "geometry_path": str(geometry_path),
        "geometry_sha256": sha256_file(geometry_path),
        "geometry_id_column": geometry_id_column,
        "matched_geometry_count": len(tracts),
        "geometry_source_crs_wkt": tracts.crs.to_wkt(),
        "routing_crs_wkt": routing_crs.to_wkt(),
        "buffer_m": buffer_m,
        "unbuffered_union_area_m2": float(tract_union.area),
        "buffered_domain_area_m2": float(domain_geometry.area),
        "buffered_domain_bounds": tuple(domain_geometry.bounds),
    }
    return domain, contract


def resolve_gdb_paths(
    acquisition_audit: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if acquisition_audit.get("status") != "PASS":
        raise WaterPreparationError(
            "Acquisition audit status is not PASS."
        )

    packages = acquisition_audit.get("packages")
    if not isinstance(packages, list) or not packages:
        raise WaterPreparationError(
            "Acquisition audit contains no package records."
        )

    resolved: list[dict[str, Any]] = []
    for package in packages:
        if not isinstance(package, Mapping):
            raise WaterPreparationError(
                "Acquisition package record is not an object."
            )
        work_unit_code = canonical_text(package.get("work_unit_code"))
        package_filename = canonical_text(
            package.get("package_filename")
        )
        extraction_path = Path(
            canonical_text(package.get("extraction_path"))
        )
        gdbs = package.get("gdbs")
        if not isinstance(gdbs, list) or not gdbs:
            raise WaterPreparationError(
                f"Package {work_unit_code} contains no audited GDB records."
            )

        for gdb_record in gdbs:
            if not isinstance(gdb_record, Mapping):
                raise WaterPreparationError(
                    f"Invalid GDB record for work unit {work_unit_code}."
                )
            audited_path = Path(
                canonical_text(gdb_record.get("path"))
            )
            relative = Path(
                canonical_text(
                    gdb_record.get("relative_to_extraction")
                )
            )

            candidates: list[Path] = []
            if str(audited_path):
                candidates.append(audited_path)
            if str(extraction_path) and str(relative):
                candidates.append(extraction_path / relative)
            if package_filename and str(relative):
                candidates.append(
                    DATASET_ROOT
                    / "raw"
                    / "downloaded_work_units"
                    / Path(package_filename).stem
                    / relative
                )

            existing = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate.is_dir()
                ),
                None,
            )
            if existing is None:
                raise FileNotFoundError(
                    "Audited FGDB directory could not be found. Candidates:\n- "
                    + "\n- ".join(str(candidate) for candidate in candidates)
                )

            resolved.append(
                {
                    "work_unit_code": work_unit_code,
                    "package_filename": package_filename,
                    "archive_sha256": canonical_text(
                        nested(package, "download", "archive_sha256")
                    ),
                    "gdb_index": int(gdb_record.get("gdb_index", 0)),
                    "gdb_path": existing.resolve(),
                    "audited_layer_count": int(
                        gdb_record.get("layer_count", 0)
                    ),
                }
            )

    if not resolved:
        raise WaterPreparationError(
            "No usable FGDB directories were resolved."
        )
    return resolved


def load_inventory(
    inventory_path: Path,
    *,
    water_layer: str,
    island_layer: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ensure_file(inventory_path, "FGDB layer inventory")
    inventory = pd.read_csv(
        inventory_path,
        dtype={
            "work_unit_code": str,
            "gdb_index": "Int64",
            "layer_name": str,
            "geometry_type": str,
        },
        keep_default_na=False,
    )

    required_columns = {
        "work_unit_code",
        "gdb_index",
        "gdb_path",
        "layer_name",
        "geometry_type",
        "feature_count",
        "field_names",
    }
    missing = sorted(required_columns - set(inventory.columns))
    if missing:
        raise WaterPreparationError(
            f"Layer inventory is missing required columns: {missing}"
        )

    target = inventory.loc[
        inventory["layer_name"].isin([water_layer, island_layer])
    ].copy()
    missing_layers = sorted(
        {water_layer, island_layer} - set(target["layer_name"])
    )
    if missing_layers:
        raise WaterPreparationError(
            f"Required NHN layers are absent from the inventory: {missing_layers}"
        )

    duplicate_keys = target.duplicated(
        ["work_unit_code", "gdb_index", "layer_name"],
        keep=False,
    )
    if duplicate_keys.any():
        raise WaterPreparationError(
            "Layer inventory contains duplicate target-layer records."
        )

    for layer_name in (water_layer, island_layer):
        layer_rows = target.loc[
            target["layer_name"] == layer_name
        ]
        non_polygonal = layer_rows.loc[
            ~layer_rows["geometry_type"]
            .str.casefold()
            .str.contains("polygon")
        ]
        if not non_polygonal.empty:
            raise WaterPreparationError(
                f"Inventory layer {layer_name} is not polygonal."
            )

    return inventory, {
        "path": str(inventory_path),
        "sha256": sha256_file(inventory_path),
        "row_count": len(inventory),
        "target_records": target.to_dict(orient="records"),
    }


def list_available_layers(gdb_path: Path) -> list[str]:
    try:
        import pyogrio

        return [
            str(row[0])
            for row in pyogrio.list_layers(str(gdb_path))
        ]
    except ImportError:
        try:
            import fiona

            return [str(name) for name in fiona.listlayers(str(gdb_path))]
        except ImportError as error:
            raise WaterPreparationError(
                "Neither Pyogrio nor Fiona is available for FGDB inspection."
            ) from error


def read_fgdb_layer(
    gdb_path: Path,
    layer_name: str,
) -> gpd.GeoDataFrame:
    available = list_available_layers(gdb_path)
    if layer_name not in available:
        raise WaterPreparationError(
            f"FGDB layer {layer_name!r} is absent from {gdb_path}. "
            f"Available layers: {available}"
        )

    try:
        frame = gpd.read_file(
            gdb_path,
            layer=layer_name,
            engine="pyogrio",
        )
    except Exception as pyogrio_error:
        try:
            frame = gpd.read_file(
                gdb_path,
                layer=layer_name,
                engine="fiona",
            )
        except Exception as fiona_error:
            raise WaterPreparationError(
                f"Could not read {layer_name!r} from {gdb_path}. "
                f"Pyogrio: {type(pyogrio_error).__name__}: {pyogrio_error}; "
                f"Fiona: {type(fiona_error).__name__}: {fiona_error}"
            ) from fiona_error

    if frame.crs is None:
        raise WaterPreparationError(
            f"Layer {layer_name!r} has no CRS: {gdb_path}"
        )
    return frame


def expected_inventory_record(
    inventory: pd.DataFrame,
    *,
    work_unit_code: str,
    gdb_index: int,
    layer_name: str,
) -> pd.Series:
    code_series = inventory["work_unit_code"].map(canonical_text)
    matches = inventory.loc[
        (code_series == canonical_text(work_unit_code))
        & (
            pd.to_numeric(
                inventory["gdb_index"],
                errors="coerce",
            )
            == gdb_index
        )
        & (inventory["layer_name"] == layer_name)
    ]
    if len(matches) != 1:
        raise WaterPreparationError(
            f"Expected exactly one inventory row for work_unit={work_unit_code}, "
            f"gdb_index={gdb_index}, layer={layer_name}; found {len(matches)}."
        )
    return matches.iloc[0]


def assert_required_fields(
    frame: gpd.GeoDataFrame,
    expected_fields: set[str],
    layer_name: str,
) -> None:
    missing = sorted(expected_fields - set(frame.columns))
    if missing:
        raise WaterPreparationError(
            f"Layer {layer_name!r} is missing expected fields: {missing}"
        )


def prepare_source_layer(
    *,
    frame: gpd.GeoDataFrame,
    work_unit_code: str,
    package_filename: str,
    archive_sha256: str,
    gdb_path: Path,
    gdb_index: int,
    layer_name: str,
    routing_crs: CRS,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    source_count = len(frame)
    source_crs = frame.crs
    source_columns = [
        column
        for column in frame.columns
        if column != frame.geometry.name
    ]

    frame = frame.copy()
    frame.insert(0, "source_feature_index", np.arange(source_count))
    frame.insert(0, "source_layer", layer_name)
    frame.insert(0, "source_gdb_index", gdb_index)
    frame.insert(0, "source_gdb_path", str(gdb_path))
    frame.insert(0, "source_archive_sha256", archive_sha256)
    frame.insert(0, "source_package_filename", package_filename)
    frame.insert(0, "source_work_unit_code", work_unit_code)

    geometry_before = frame.geometry
    input_z_count = int(
        geometry_before.map(geometry_has_z).sum()
    )
    input_invalid_count = int(
        (
            geometry_before.notna()
            & ~geometry_before.is_empty
            & ~geometry_before.is_valid
        ).sum()
    )
    input_empty_or_null_count = int(
        (
            geometry_before.isna()
            | geometry_before.is_empty
        ).sum()
    )

    frame.geometry = frame.geometry.map(force_2d_geometry)
    frame.geometry = frame.geometry.map(
        lambda geometry: polygonal_only(geometry)
    )
    usable = (
        frame.geometry.notna()
        & ~frame.geometry.is_empty
        & frame.geometry.is_valid
        & frame.geometry.map(geometry_type_is_polygonal)
    )
    dropped_count = int((~usable).sum())
    frame = frame.loc[usable].copy()

    if frame.empty:
        raise WaterPreparationError(
            f"Layer {layer_name!r} has no usable polygon geometries."
        )

    frame = frame.to_crs(routing_crs)
    frame = frame.reset_index(drop=True)

    audit = {
        "layer_name": layer_name,
        "source_feature_count": source_count,
        "usable_feature_count_before_clip": len(frame),
        "dropped_unusable_feature_count": dropped_count,
        "source_crs_wkt": source_crs.to_wkt(),
        "routing_crs_wkt": routing_crs.to_wkt(),
        "source_attribute_columns": source_columns,
        "input_z_geometry_count": input_z_count,
        "input_invalid_geometry_count": input_invalid_count,
        "input_empty_or_null_geometry_count": (
            input_empty_or_null_count
        ),
        "output_z_geometry_count_before_clip": int(
            frame.geometry.map(geometry_has_z).sum()
        ),
        "output_invalid_geometry_count_before_clip": int(
            (~frame.geometry.is_valid).sum()
        ),
    }
    return frame, audit


def clip_polygon_layer(
    frame: gpd.GeoDataFrame,
    domain_geometry: Any,
    *,
    minimum_area_m2: float,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    source_count = len(frame)
    source_area = float(frame.geometry.area.sum())

    candidate_positions = list(
        frame.sindex.query(
            domain_geometry,
            predicate="intersects",
        )
    )
    candidates = frame.iloc[candidate_positions].copy()
    if candidates.empty:
        empty = frame.iloc[0:0].copy()
        return empty, {
            "source_feature_count": source_count,
            "spatial_candidate_count": 0,
            "clipped_feature_count": 0,
            "source_total_area_m2": source_area,
            "candidate_total_area_m2": 0.0,
            "clipped_total_area_m2": 0.0,
            "dropped_below_minimum_area_count": 0,
        }

    candidate_area = float(candidates.geometry.area.sum())
    candidates.geometry = candidates.geometry.map(
        lambda geometry: polygonal_only(
            geometry.intersection(domain_geometry),
            minimum_area_m2=minimum_area_m2,
        )
    )
    usable = (
        candidates.geometry.notna()
        & ~candidates.geometry.is_empty
        & candidates.geometry.is_valid
        & candidates.geometry.map(geometry_type_is_polygonal)
    )
    dropped_count = int((~usable).sum())
    clipped = candidates.loc[usable].copy().reset_index(drop=True)

    return clipped, {
        "source_feature_count": source_count,
        "spatial_candidate_count": len(candidates),
        "clipped_feature_count": len(clipped),
        "source_total_area_m2": source_area,
        "candidate_total_area_m2": candidate_area,
        "clipped_total_area_m2": float(
            clipped.geometry.area.sum()
        ),
        "dropped_below_minimum_area_count": dropped_count,
    }


def prepare_water_and_islands(
    *,
    water: gpd.GeoDataFrame,
    islands: gpd.GeoDataFrame,
    domain_geometry: Any,
    minimum_area_m2: float,
    area_tolerance_m2: float,
    water_layer_name: str = DEFAULT_WATER_LAYER,
    island_layer_name: str = DEFAULT_ISLAND_LAYER,
) -> tuple[
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    dict[str, Any],
]:
    """Clip authoritative waterbodies and measure island overlap diagnostically.

    NHN island polygons are not a subtraction mask. Large mapped islands can
    contain valid inland waterbodies, so subtracting their full geometry would
    erase legitimate reservoirs, canals, ponds, and watercourses. This function
    therefore preserves every usable clipped waterbody geometry and records
    island overlap only as diagnostic metadata.
    """
    clipped_water, water_clip_audit = clip_polygon_layer(
        water,
        domain_geometry,
        minimum_area_m2=minimum_area_m2,
    )
    clipped_islands, island_clip_audit = clip_polygon_layer(
        islands,
        domain_geometry,
        minimum_area_m2=minimum_area_m2,
    )

    if clipped_water.empty:
        raise WaterPreparationError(
            "No NHN waterbody polygons intersect the Montréal hydrology domain."
        )

    water_union = polygonal_only(
        unary_union(list(clipped_water.geometry)),
        minimum_area_m2=minimum_area_m2,
    )
    if water_union is None or water_union.is_empty:
        raise WaterPreparationError(
            "Clipped waterbody union is empty."
        )

    if clipped_islands.empty:
        island_union = None
        global_island_overlap = None
    else:
        island_union = polygonal_only(
            unary_union(list(clipped_islands.geometry)),
            minimum_area_m2=minimum_area_m2,
        )
        if island_union is None or island_union.is_empty:
            global_island_overlap = None
        else:
            global_island_overlap = polygonal_only(
                water_union.intersection(island_union),
                minimum_area_m2=minimum_area_m2,
            )

    output_water = clipped_water.copy().reset_index(drop=True)
    output_water["clipped_area_m2"] = (
        output_water.geometry.area.astype(float)
    )

    if island_union is None or island_union.is_empty:
        output_water["island_overlap_area_m2"] = 0.0
    else:
        output_water["island_overlap_area_m2"] = [
            float(geometry.intersection(island_union).area)
            for geometry in output_water.geometry
        ]

    output_water["island_overlap_detected"] = (
        output_water["island_overlap_area_m2"]
        > area_tolerance_m2
    )
    output_water["water_area_m2"] = (
        output_water.geometry.area.astype(float)
    )

    final_feature_union = polygonal_only(
        unary_union(list(output_water.geometry)),
        minimum_area_m2=minimum_area_m2,
    )
    if final_feature_union is None or final_feature_union.is_empty:
        raise WaterPreparationError(
            "Feature-preserving waterbody union is empty."
        )

    mask = gpd.GeoDataFrame(
        [
            {
                "mask_id": "montreal_nhn_surface_water",
                "source_layer": water_layer_name,
                "island_diagnostic_layer": island_layer_name,
                "island_policy": "diagnostic_only_no_subtraction",
                "source_feature_count": len(output_water),
                "mask_area_m2": float(final_feature_union.area),
            }
        ],
        geometry=[final_feature_union],
        crs=output_water.crs,
    )

    water_union_area = float(water_union.area)
    island_union_area = (
        float(island_union.area)
        if island_union is not None and not island_union.is_empty
        else 0.0
    )
    global_overlap_area = (
        float(global_island_overlap.area)
        if global_island_overlap is not None
        and not global_island_overlap.is_empty
        else 0.0
    )
    final_union_area = float(final_feature_union.area)
    feature_union_error = abs(water_union_area - final_union_area)

    output_overlap_area_sum = float(
        output_water["island_overlap_area_m2"].sum()
    )

    audit = {
        "water_clip": water_clip_audit,
        "island_clip": island_clip_audit,
        "clipped_water_feature_count": len(output_water),
        "output_water_feature_count": len(output_water),
        "water_features_removed_by_island_policy": 0,
        "features_with_material_island_overlap": int(
            output_water["island_overlap_detected"].sum()
        ),
        "water_union_area_m2": water_union_area,
        "clipped_island_union_area_m2": island_union_area,
        "water_island_union_overlap_area_m2": global_overlap_area,
        "per_feature_island_overlap_area_sum_m2": (
            output_overlap_area_sum
        ),
        "final_feature_union_area_m2": final_union_area,
        "feature_area_sum_m2": float(
            output_water["water_area_m2"].sum()
        ),
        "water_union_overlap_fraction": (
            global_overlap_area / water_union_area
            if water_union_area > 0
            else 0.0
        ),
        "water_geometry_modified_by_island_policy": False,
        "water_area_removed_by_island_policy_m2": 0.0,
        "water_area_removed_by_island_policy_fraction": 0.0,
        "source_union_to_output_union_error_m2": (
            feature_union_error
        ),
        "area_tolerance_m2": area_tolerance_m2,
    }
    return output_water, clipped_islands, mask, audit

def build_class_summary(
    water: gpd.GeoDataFrame,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    total_mask_feature_area = float(water["water_area_m2"].sum())

    for field in WATER_SUMMARY_FIELDS:
        if field not in water.columns:
            continue
        values = water[field].map(canonical_text)
        values = values.where(values != "", "<missing>")

        working = pd.DataFrame(
            {
                "value": values,
                "water_area_m2": water["water_area_m2"].astype(float),
            }
        )
        grouped = (
            working.groupby("value", dropna=False, sort=True)
            .agg(
                feature_count=("value", "size"),
                water_area_m2=("water_area_m2", "sum"),
            )
            .reset_index()
        )
        grouped["field"] = field
        grouped["feature_fraction"] = (
            grouped["feature_count"] / len(water)
        )
        grouped["feature_area_fraction"] = (
            grouped["water_area_m2"] / total_mask_feature_area
            if total_mask_feature_area > 0
            else 0.0
        )
        records.extend(grouped.to_dict(orient="records"))

    columns = [
        "field",
        "value",
        "feature_count",
        "feature_fraction",
        "water_area_m2",
        "feature_area_fraction",
    ]
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame.from_records(records)[columns].sort_values(
        ["field", "value"],
        kind="stable",
    ).reset_index(drop=True)


def build_island_summary(
    water: gpd.GeoDataFrame,
    islands: gpd.GeoDataFrame,
    processing_audit: Mapping[str, Any],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "island_policy": "diagnostic_only_no_subtraction",
                "clipped_island_feature_count": len(islands),
                "clipped_island_area_sum_m2": float(
                    islands.geometry.area.sum()
                ) if not islands.empty else 0.0,
                "clipped_island_union_area_m2": (
                    processing_audit[
                        "clipped_island_union_area_m2"
                    ]
                ),
                "water_island_union_overlap_area_m2": (
                    processing_audit[
                        "water_island_union_overlap_area_m2"
                    ]
                ),
                "water_union_overlap_fraction": (
                    processing_audit[
                        "water_union_overlap_fraction"
                    ]
                ),
                "water_features_with_material_overlap": (
                    processing_audit[
                        "features_with_material_island_overlap"
                    ]
                ),
                "water_features_removed_by_island_policy": (
                    processing_audit[
                        "water_features_removed_by_island_policy"
                    ]
                ),
                "water_area_removed_by_island_policy_m2": (
                    processing_audit[
                        "water_area_removed_by_island_policy_m2"
                    ]
                ),
                "water_geometry_modified_by_island_policy": (
                    processing_audit[
                        "water_geometry_modified_by_island_policy"
                    ]
                ),
            }
        ]
    )

def validate_prepared_outputs(
    *,
    water: gpd.GeoDataFrame,
    islands: gpd.GeoDataFrame,
    mask: gpd.GeoDataFrame,
    domain_geometry: Any,
    processing_audit: Mapping[str, Any],
    area_tolerance_m2: float,
) -> dict[str, bool]:
    water_union = mask.geometry.iloc[0]

    validations = {
        "water_output_nonempty": not water.empty,
        "mask_has_exactly_one_row": len(mask) == 1,
        "water_geometries_all_polygonal": bool(
            water.geometry.map(geometry_type_is_polygonal).all()
        ),
        "water_geometries_all_valid": bool(
            water.geometry.is_valid.all()
        ),
        "water_geometries_all_nonempty": bool(
            (~water.geometry.is_empty).all()
        ),
        "water_geometries_have_no_z": bool(
            (~water.geometry.map(geometry_has_z)).all()
        ),
        "island_geometries_all_polygonal": bool(
            islands.empty
            or islands.geometry.map(
                geometry_type_is_polygonal
            ).all()
        ),
        "island_geometries_all_valid": bool(
            islands.empty or islands.geometry.is_valid.all()
        ),
        "island_geometries_have_no_z": bool(
            islands.empty
            or (~islands.geometry.map(geometry_has_z)).all()
        ),
        "mask_geometry_polygonal": (
            geometry_type_is_polygonal(water_union)
        ),
        "mask_geometry_valid": bool(water_union.is_valid),
        "mask_geometry_nonempty": bool(not water_union.is_empty),
        "mask_geometry_has_no_z": bool(
            not geometry_has_z(water_union)
        ),
        "water_mask_within_domain": bool(
            water_union.difference(domain_geometry).area
            <= area_tolerance_m2
        ),
        "source_union_matches_output_union": bool(
            processing_audit[
                "source_union_to_output_union_error_m2"
            ]
            <= area_tolerance_m2
        ),
        "island_policy_removed_no_water_features": bool(
            processing_audit[
                "water_features_removed_by_island_policy"
            ]
            == 0
        ),
        "island_policy_removed_no_water_area": bool(
            processing_audit[
                "water_area_removed_by_island_policy_m2"
            ]
            <= area_tolerance_m2
        ),
        "island_policy_did_not_modify_water_geometry": bool(
            not processing_audit[
                "water_geometry_modified_by_island_policy"
            ]
        ),
        "water_area_values_positive": bool(
            (water["water_area_m2"] > 0).all()
        ),
        "source_feature_indices_unique_per_source": bool(
            not water.duplicated(
                [
                    "source_work_unit_code",
                    "source_gdb_index",
                    "source_layer",
                    "source_feature_index",
                ]
            ).any()
        ),
    }

    failed = [
        name for name, passed in validations.items()
        if not passed
    ]
    if failed:
        raise WaterPreparationError(
            "Prepared water validation failed: " + ", ".join(failed)
        )
    return validations


def write_geopackage(
    *,
    path: Path,
    water: gpd.GeoDataFrame,
    mask: gpd.GeoDataFrame,
    islands: gpd.GeoDataFrame,
) -> None:
    try:
        water.to_file(
            path,
            layer="water_polygons",
            driver="GPKG",
            engine="pyogrio",
            index=False,
        )
        mask.to_file(
            path,
            layer="water_mask_dissolved",
            driver="GPKG",
            engine="pyogrio",
            index=False,
            mode="a",
        )
        if not islands.empty:
            islands.to_file(
                path,
                layer="islands_clipped",
                driver="GPKG",
                engine="pyogrio",
                index=False,
                mode="a",
            )
        return
    except Exception as pyogrio_error:
        if path.exists():
            path.unlink()
        try:
            water.to_file(
                path,
                layer="water_polygons",
                driver="GPKG",
                engine="fiona",
                index=False,
            )
            mask.to_file(
                path,
                layer="water_mask_dissolved",
                driver="GPKG",
                engine="fiona",
                index=False,
                mode="a",
            )
            if not islands.empty:
                islands.to_file(
                    path,
                    layer="islands_clipped",
                    driver="GPKG",
                    engine="fiona",
                    index=False,
                    mode="a",
                )
        except Exception as fiona_error:
            raise WaterPreparationError(
                "Could not write the output GeoPackage. "
                f"Pyogrio: {type(pyogrio_error).__name__}: {pyogrio_error}; "
                f"Fiona: {type(fiona_error).__name__}: {fiona_error}"
            ) from fiona_error


def output_metadata(
    path: Path,
    *,
    row_count: int | None = None,
) -> dict[str, Any]:
    record = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else "",
    }
    if row_count is not None:
        record["row_count"] = row_count
    return record


def field_value_counts(
    frame: gpd.GeoDataFrame,
    fields: Sequence[str],
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for field in fields:
        if field not in frame.columns:
            continue
        values = frame[field].map(canonical_text)
        values = values.where(values != "", "<missing>")
        result[field] = {
            str(key): int(value)
            for key, value in values.value_counts(
                dropna=False
            ).sort_index().items()
        }
    return result


def markdown_table(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    max_rows: int | None = None,
) -> str:
    if frame.empty:
        return "_No rows._"

    subset = frame.loc[:, list(columns)]
    if max_rows is not None:
        subset = subset.head(max_rows)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in subset.itertuples(index=False, name=None):
        values: list[str] = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(
                    ""
                    if not math.isfinite(float(value))
                    else f"{float(value):.8g}"
                )
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    *,
    audit: Mapping[str, Any],
    class_summary: pd.DataFrame,
    path: Path,
) -> None:
    summary_preview = markdown_table(
        class_summary,
        [
            "field",
            "value",
            "feature_count",
            "water_area_m2",
            "feature_area_fraction",
        ],
        max_rows=30,
    )

    report = f"""# NHN Montréal water-polygon preparation

## Status

```text
preparation: {audit['status']}
water features: {audit['summary']['water_feature_count']}
clipped islands: {audit['summary']['clipped_island_feature_count']}
dissolved mask rows: {audit['summary']['mask_row_count']}
water mask area: {audit['summary']['water_mask_area_m2']:.6f} m²
```

## Source contract

- Primary layer: `{audit['parameters']['water_layer']}`
- Island diagnostic layer: `{audit['parameters']['island_layer']}`
- Routing CRS: `{audit['domain']['routing_crs_wkt']}`
- Domain buffer: {audit['domain']['buffer_m']} m
- Canonical benchmark zones: {audit['domain']['benchmark_unique_zone_count']}

The domain was reconstructed from the same benchmark, tract geometry source,
routing CRS and buffer recorded by the hydrological DEM build.

## Island diagnostic

```text
authoritative water union: {audit['processing']['water_union_area_m2']:.6f} m²
island union: {audit['processing']['clipped_island_union_area_m2']:.6f} m²
water/island overlap: {audit['processing']['water_island_union_overlap_area_m2']:.6f} m²
water area removed: {audit['processing']['water_area_removed_by_island_policy_m2']:.6f} m²
water features removed: {audit['processing']['water_features_removed_by_island_policy']}
```

Island polygons are retained only as diagnostic evidence. They are not
subtracted from the authoritative waterbody layer because large mapped islands
can contain valid inland water features. No artificial buffer was created
around line-water features.

## Classification preview

{summary_preview}

The complete classification summary is stored in
`{audit['outputs']['class_summary']['path']}`.

## Outputs

- Feature-preserving water polygons:
  `{audit['outputs']['water_polygons']['path']}`
- Dissolved water mask:
  `{audit['outputs']['water_mask']['path']}`
- Clipped islands:
  `{audit['outputs']['islands']['path']}`
- Multi-layer GeoPackage:
  `{audit['outputs']['gpkg']['path']}`
- Preparation audit:
  `{audit['outputs']['audit_json']['path']}`

## Downstream input

Use the dissolved mask for sink classification:

```bash
python data/external/quebec_lidar_montreal_terrain/04c_classify_major_hydrologic_sinks.py \\
  --water-polygons {audit['outputs']['water_mask']['path']} \\
  --overwrite
```

The feature-preserving waterbody output remains available for semantic review
and future hydrographic analysis.
"""
    path.write_text(report, encoding="utf-8")


def main() -> int:
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    args = parse_arguments()

    if args.expected_zone_count <= 0:
        raise WaterPreparationError(
            "--expected-zone-count must be positive."
        )
    if (
        args.buffer_m is not None
        and (
            args.buffer_m < 0
            or not math.isfinite(args.buffer_m)
        )
    ):
        raise WaterPreparationError(
            "--buffer-m must be finite and nonnegative."
        )
    if (
        args.area_tolerance_m2 < 0
        or not math.isfinite(args.area_tolerance_m2)
    ):
        raise WaterPreparationError(
            "--area-tolerance-m2 must be finite and nonnegative."
        )
    if (
        args.minimum_output_area_m2 < 0
        or not math.isfinite(args.minimum_output_area_m2)
    ):
        raise WaterPreparationError(
            "--minimum-output-area-m2 must be finite and nonnegative."
        )

    outputs = prepare_outputs(args.output_dir, args.overwrite)

    acquisition_audit = load_json(
        args.acquisition_audit,
        "NHN acquisition audit",
    )
    stage4_audit = load_json(
        args.stage4_audit,
        "Hydrological DEM build audit",
    )
    if stage4_audit.get("status") != "PASS":
        raise WaterPreparationError(
            "Hydrological DEM build audit status is not PASS."
        )

    print("Reconstructing the exact Montréal hydrology domain...")
    domain, domain_contract = load_domain_contract(
        stage4_audit=stage4_audit,
        benchmark_override=args.benchmark_path,
        geometry_override=args.geometry_path,
        benchmark_id_override=args.benchmark_id_column,
        geometry_id_override=args.geometry_id_column,
        buffer_override=args.buffer_m,
        expected_zone_count=args.expected_zone_count,
    )
    routing_crs = CRS.from_user_input(domain.crs)
    domain_geometry = domain.geometry.iloc[0]

    inventory, inventory_audit = load_inventory(
        args.layer_inventory,
        water_layer=args.water_layer,
        island_layer=args.island_layer,
    )
    gdb_records = resolve_gdb_paths(acquisition_audit)

    water_frames: list[gpd.GeoDataFrame] = []
    island_frames: list[gpd.GeoDataFrame] = []
    source_layer_audits: list[dict[str, Any]] = []

    for gdb_number, gdb_record in enumerate(gdb_records, start=1):
        print(
            f"[{gdb_number}/{len(gdb_records)}] Reading "
            f"{gdb_record['gdb_path']}..."
        )
        for layer_name, expected_fields, target in (
            (
                args.water_layer,
                EXPECTED_WATER_FIELDS,
                water_frames,
            ),
            (
                args.island_layer,
                EXPECTED_ISLAND_FIELDS,
                island_frames,
            ),
        ):
            inventory_record = expected_inventory_record(
                inventory,
                work_unit_code=gdb_record["work_unit_code"],
                gdb_index=gdb_record["gdb_index"],
                layer_name=layer_name,
            )
            frame = read_fgdb_layer(
                gdb_record["gdb_path"],
                layer_name,
            )
            assert_required_fields(
                frame,
                expected_fields,
                layer_name,
            )

            declared_count = int(
                pd.to_numeric(
                    pd.Series(
                        [inventory_record["feature_count"]]
                    ),
                    errors="raise",
                ).iloc[0]
            )
            if len(frame) != declared_count:
                raise WaterPreparationError(
                    f"Layer {layer_name!r} count changed since acquisition: "
                    f"inventory={declared_count}, observed={len(frame)}."
                )

            prepared, layer_audit = prepare_source_layer(
                frame=frame,
                work_unit_code=gdb_record["work_unit_code"],
                package_filename=gdb_record[
                    "package_filename"
                ],
                archive_sha256=gdb_record["archive_sha256"],
                gdb_path=gdb_record["gdb_path"],
                gdb_index=gdb_record["gdb_index"],
                layer_name=layer_name,
                routing_crs=routing_crs,
            )
            layer_audit["inventory_feature_count"] = (
                declared_count
            )
            layer_audit["inventory_geometry_type"] = (
                canonical_text(
                    inventory_record["geometry_type"]
                )
            )
            layer_audit["inventory_field_names"] = (
                canonical_text(
                    inventory_record["field_names"]
                ).split("|")
            )
            source_layer_audits.append(layer_audit)
            target.append(prepared)

    if not water_frames:
        raise WaterPreparationError(
            "No waterbody layers were loaded."
        )
    if not island_frames:
        raise WaterPreparationError(
            "No island layers were loaded."
        )

    water_all = gpd.GeoDataFrame(
        pd.concat(water_frames, ignore_index=True),
        geometry="geometry",
        crs=routing_crs,
    )
    islands_all = gpd.GeoDataFrame(
        pd.concat(island_frames, ignore_index=True),
        geometry="geometry",
        crs=routing_crs,
    )

    print("Clipping waterbodies and applying island correction...")
    water_output, island_output, mask_output, processing_audit = (
        prepare_water_and_islands(
            water=water_all,
            islands=islands_all,
            domain_geometry=domain_geometry,
            minimum_area_m2=args.minimum_output_area_m2,
            area_tolerance_m2=args.area_tolerance_m2,
            water_layer_name=args.water_layer,
            island_layer_name=args.island_layer,
        )
    )

    validations = validate_prepared_outputs(
        water=water_output,
        islands=island_output,
        mask=mask_output,
        domain_geometry=domain_geometry,
        processing_audit=processing_audit,
        area_tolerance_m2=args.area_tolerance_m2,
    )

    class_summary = build_class_summary(water_output)
    island_summary = build_island_summary(
        water_output,
        island_output,
        processing_audit,
    )

    print("Writing prepared water products...")
    water_output.to_parquet(
        outputs["water_polygons"],
        index=False,
    )
    mask_output.to_parquet(
        outputs["water_mask"],
        index=False,
    )
    island_output.to_parquet(
        outputs["islands"],
        index=False,
    )
    class_summary.to_csv(
        outputs["class_summary"],
        index=False,
    )
    island_summary.to_csv(
        outputs["island_summary"],
        index=False,
    )
    write_geopackage(
        path=outputs["gpkg"],
        water=water_output,
        mask=mask_output,
        islands=island_output,
    )

    summary = {
        "source_water_feature_count": len(water_all),
        "source_island_feature_count": len(islands_all),
        "water_feature_count": len(water_output),
        "clipped_island_feature_count": len(island_output),
        "mask_row_count": len(mask_output),
        "water_mask_area_m2": float(
            mask_output.geometry.iloc[0].area
        ),
        "water_feature_area_sum_m2": float(
            water_output["water_area_m2"].sum()
        ),
        "water_feature_geometry_type_counts": {
            str(key): int(value)
            for key, value in water_output.geometry.geom_type.value_counts(
                dropna=False
            ).sort_index().items()
        },
        "island_geometry_type_counts": {
            str(key): int(value)
            for key, value in island_output.geometry.geom_type.value_counts(
                dropna=False
            ).sort_index().items()
        },
        "water_attribute_value_counts": field_value_counts(
            water_output,
            WATER_SUMMARY_FIELDS,
        ),
    }

    finished_at = datetime.now(timezone.utc)
    audit: dict[str, Any] = {
        "status": "PASS",
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "python": sys.version,
            "platform": platform.platform(),
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": finished_at.isoformat(),
            "elapsed_seconds": (
                time.monotonic() - started_monotonic
            ),
        },
        "inputs": {
            "acquisition_audit": {
                "path": str(args.acquisition_audit),
                "sha256": sha256_file(
                    args.acquisition_audit
                ),
                "status": acquisition_audit.get("status"),
                "script_version": nested(
                    acquisition_audit,
                    "script",
                    "version",
                ),
            },
            "layer_inventory": inventory_audit,
            "stage4_audit": {
                "path": str(args.stage4_audit),
                "sha256": sha256_file(args.stage4_audit),
                "status": stage4_audit.get("status"),
                "script_version": nested(
                    stage4_audit,
                    "script",
                    "version",
                ),
            },
            "resolved_gdbs": [
                {
                    **record,
                    "gdb_path": str(record["gdb_path"]),
                }
                for record in gdb_records
            ],
            "source_layers": source_layer_audits,
        },
        "parameters": {
            "water_layer": args.water_layer,
            "island_layer": args.island_layer,
            "expected_zone_count": args.expected_zone_count,
            "area_tolerance_m2": args.area_tolerance_m2,
            "minimum_output_area_m2": (
                args.minimum_output_area_m2
            ),
            "island_policy": (
                "diagnostic_only_no_subtraction"
            ),
            "line_water_policy": (
                "excluded_no_artificial_buffer"
            ),
            "water_class_filter_policy": (
                "retain_all_mapped_waterbody_classes"
            ),
        },
        "domain": domain_contract,
        "processing": processing_audit,
        "summary": summary,
        "validation": validations,
        "next_step": (
            "Run Stage 04c with "
            "output/montreal_nhn_water_mask_dissolved.parquet as "
            "--water-polygons."
        ),
        "outputs": {
            "water_polygons": output_metadata(
                outputs["water_polygons"],
                row_count=len(water_output),
            ),
            "water_mask": output_metadata(
                outputs["water_mask"],
                row_count=len(mask_output),
            ),
            "islands": output_metadata(
                outputs["islands"],
                row_count=len(island_output),
            ),
            "gpkg": output_metadata(outputs["gpkg"]),
            "class_summary": output_metadata(
                outputs["class_summary"],
                row_count=len(class_summary),
            ),
            "island_summary": output_metadata(
                outputs["island_summary"],
                row_count=len(island_summary),
            ),
            "audit_json": {
                "path": str(outputs["audit"]),
            },
            "report_md": {
                "path": str(outputs["report"]),
            },
        },
    }

    with outputs["audit"].open("w", encoding="utf-8") as handle:
        json.dump(
            json_safe(audit),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    write_report(
        audit=audit,
        class_summary=class_summary,
        path=outputs["report"],
    )

    audit["outputs"]["report_md"].update(
        output_metadata(outputs["report"])
    )
    with outputs["audit"].open("w", encoding="utf-8") as handle:
        json.dump(
            json_safe(audit),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    print()
    print("===== NHN WATER-POLYGON PREPARATION =====")
    print("status: PASS")
    print(f"water features: {len(water_output):,}")
    print(f"clipped islands: {len(island_output):,}")
    print(
        "dissolved water-mask area: "
        f"{summary['water_mask_area_m2']:,.3f} m²"
    )
    print(
        "water/island diagnostic overlap: "
        f"{processing_audit['water_island_union_overlap_area_m2']:,.3f} m²"
    )
    print("water area removed by island policy: 0.000 m²")
    print(f"water polygons: {outputs['water_polygons']}")
    print(f"dissolved mask: {outputs['water_mask']}")
    print(f"audit: {outputs['audit']}")
    print(f"report: {outputs['report']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        WaterPreparationError,
        FileNotFoundError,
        FileExistsError,
        OSError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
