#!/usr/bin/env python3
"""Select MRNF MHC tiles intersecting Québec 2021 census tracts.

The script is selection-only. It does not download rasters, inspect raster pixels,
modify raw source files, or derive canopy features.

Default inputs
--------------
data/external/quebec_canopy/raw/lidar/URL_Lidar.geojson

data/spatial_frame_population_2021/output/
    clean_quebec_census_tract_spatial_frame_with_population_2021.parquet

Outputs
-------
data/external/quebec_canopy/selection/
    selected_mhc_tiles.csv
    tract_mhc_tile_crosswalk.parquet
    tract_mhc_coverage.csv
    mhc_tile_selection_audit.json

The selected-tile manifest contains direct MRNF GeoTIFF URLs from the catalogue's
MHC column. The crosswalk contains one row per positive-area tract/tile
intersection. The coverage table contains every tract, including tracts with no
catalogue coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
    from shapely.ops import unary_union
    from shapely.validation import explain_validity
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install geopandas, pandas, numpy, shapely, "
        "pyproj and pyarrow before running this script."
    ) from error

try:
    from shapely import make_valid
except ImportError:

    def make_valid(geometry):
        return geometry if geometry.is_valid else geometry.buffer(0)


SCRIPT_NAME = "02_select_mhc_tiles.py"
SCRIPT_VERSION = "1.0.0"

DATASET_ROOT = Path("data/external/quebec_canopy")
DEFAULT_LIDAR_GEOJSON = DATASET_ROOT / "raw" / "lidar" / "URL_Lidar.geojson"
DEFAULT_TRACTS = (
    Path("data/spatial_frame_population_2021")
    / "output"
    / "clean_quebec_census_tract_spatial_frame_with_population_2021.parquet"
)
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "selection"
DEFAULT_RASTER_DIR = DATASET_ROOT / "raw" / "lidar" / "mhc_tiles"
DEFAULT_ANALYSIS_CRS = "EPSG:3347"

TILE_MANIFEST_FILENAME = "selected_mhc_tiles.csv"
CROSSWALK_FILENAME = "tract_mhc_tile_crosswalk.parquet"
TRACT_COVERAGE_FILENAME = "tract_mhc_coverage.csv"
AUDIT_FILENAME = "mhc_tile_selection_audit.json"

REQUIRED_CATALOG_COLUMNS = {"Feuillet20K", "MHC", "geometry"}
REQUIRED_TRACT_COLUMNS = {"unit_id", "geometry"}
OPTIONAL_CATALOG_COLUMNS = (
    "NUM",
    "Feuillet250K",
    "Region",
    "Repertoire",
)

MHC_FILENAME_PATTERN = re.compile(r"^MHC_(?P<sheet>[^/]+)\.tif$", re.IGNORECASE)
AREA_EPSILON_M2 = 1e-6
FULL_COVERAGE_TOLERANCE = 1e-6


class SelectionError(RuntimeError):
    """Raised when selection cannot proceed without violating the data contract."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select direct MRNF canopy-height raster URLs whose 1:20,000 "
            "catalogue sheets intersect Québec 2021 census tracts."
        )
    )
    parser.add_argument(
        "--lidar-geojson",
        type=Path,
        default=DEFAULT_LIDAR_GEOJSON,
        help=f"MRNF tile catalogue. Default: {DEFAULT_LIDAR_GEOJSON}",
    )
    parser.add_argument(
        "--tracts",
        type=Path,
        default=DEFAULT_TRACTS,
        help=f"Québec tract spatial frame. Default: {DEFAULT_TRACTS}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Selection output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--raster-dir",
        type=Path,
        default=DEFAULT_RASTER_DIR,
        help=(
            "Expected local destination used in the manifest. The directory is "
            f"not created and no files are downloaded. Default: {DEFAULT_RASTER_DIR}"
        ),
    )
    parser.add_argument(
        "--analysis-crs",
        default=DEFAULT_ANALYSIS_CRS,
        help=(
            "Projected CRS used for intersections and metric areas. "
            f"Default: {DEFAULT_ANALYSIS_CRS}."
        ),
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonicalize_unit_id(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    if not math.isfinite(number):
        return ""
    return f"{number:.2f}"


def normalize_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def python_scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def json_safe(value: Any) -> Any:
    converted = python_scalar(value)
    if converted is not value:
        return json_safe(converted)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    return value


def polygonal_only(geometry):
    if geometry is None or geometry.is_empty:
        return GeometryCollection()

    repaired = make_valid(geometry)
    if isinstance(repaired, (Polygon, MultiPolygon)):
        return repaired
    if isinstance(repaired, GeometryCollection):
        polygonal_parts = [
            part
            for part in repaired.geoms
            if isinstance(part, (Polygon, MultiPolygon)) and not part.is_empty
        ]
        return unary_union(polygonal_parts) if polygonal_parts else GeometryCollection()
    return GeometryCollection()


def union_geometries(geometries: Iterable[Any]):
    geometries = [
        geometry
        for geometry in geometries
        if geometry is not None and not geometry.is_empty
    ]
    if not geometries:
        return GeometryCollection()
    return unary_union(geometries)


def validate_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def expected_mhc_filename(sheet: str) -> str:
    return f"MHC_{sheet}.tif"


def validate_mhc_url(sheet: str, url: str) -> tuple[str, str]:
    if not validate_http_url(url):
        raise SelectionError(f"Invalid MHC URL for sheet {sheet!r}: {url!r}")

    filename = Path(urlparse(url).path).name
    match = MHC_FILENAME_PATTERN.fullmatch(filename)
    if match is None:
        raise SelectionError(
            f"Unexpected MHC filename for sheet {sheet!r}: {filename!r}. "
            f"Expected {expected_mhc_filename(sheet)!r}."
        )

    filename_sheet = normalize_text(match.group("sheet"))
    if filename_sheet.casefold() != sheet.casefold():
        raise SelectionError(
            f"MHC filename/sheet mismatch: catalogue sheet {sheet!r}, "
            f"filename {filename!r}."
        )
    return filename, url


def geometry_report(
    gdf: gpd.GeoDataFrame,
    *,
    id_column: str,
) -> dict[str, Any]:
    invalid_mask = ~gdf.geometry.is_valid
    invalid_examples = []
    for row in gdf.loc[invalid_mask, [id_column, "geometry"]].head(20).itertuples(
        index=False
    ):
        invalid_examples.append(
            {
                id_column: str(getattr(row, id_column)),
                "reason": explain_validity(row.geometry),
            }
        )

    return {
        "crs": str(gdf.crs),
        "epsg": gdf.crs.to_epsg() if gdf.crs is not None else None,
        "row_count": len(gdf),
        "bounds": [float(value) for value in gdf.total_bounds],
        "geometry_type_counts": {
            str(key): int(value)
            for key, value in gdf.geometry.geom_type.value_counts(dropna=False).items()
        },
        "null_geometry_count": int(gdf.geometry.isna().sum()),
        "empty_geometry_count": int(gdf.geometry.is_empty.sum()),
        "invalid_geometry_count": int(invalid_mask.sum()),
        "invalid_examples": invalid_examples,
    }


def repair_geometries(
    gdf: gpd.GeoDataFrame,
    *,
    id_column: str,
    label: str,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    before = geometry_report(gdf, id_column=id_column)
    repaired = gdf.copy()
    repaired["geometry"] = repaired.geometry.apply(polygonal_only)

    if repaired.geometry.isna().any() or repaired.geometry.is_empty.any():
        bad_ids = repaired.loc[
            repaired.geometry.isna() | repaired.geometry.is_empty,
            id_column,
        ].astype(str).head(20).tolist()
        raise SelectionError(
            f"{label} contains null or empty polygonal geometries after in-memory "
            f"repair. Examples: {bad_ids}"
        )

    invalid_after = int((~repaired.geometry.is_valid).sum())
    if invalid_after:
        raise SelectionError(
            f"{label} contains {invalid_after} invalid geometries after repair."
        )

    after = geometry_report(repaired, id_column=id_column)
    return repaired, {
        "before_repair": before,
        "after_repair": after,
        "repaired_geometry_count": before["invalid_geometry_count"],
    }


def load_catalogue(
    path: Path,
    analysis_crs: str,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    catalogue = gpd.read_file(path)
    missing = sorted(REQUIRED_CATALOG_COLUMNS.difference(catalogue.columns))
    if missing:
        raise SelectionError(f"LiDAR catalogue is missing columns: {missing}")
    if catalogue.crs is None:
        raise SelectionError("LiDAR catalogue CRS is missing.")

    kept_columns = [
        column
        for column in (*OPTIONAL_CATALOG_COLUMNS, "Feuillet20K", "MHC", "geometry")
        if column in catalogue.columns
    ]
    catalogue = catalogue[kept_columns].copy()
    catalogue["Feuillet20K"] = catalogue["Feuillet20K"].map(normalize_text)
    catalogue["MHC"] = catalogue["MHC"].map(normalize_text)

    if (catalogue["Feuillet20K"] == "").any():
        raise SelectionError("LiDAR catalogue contains empty Feuillet20K values.")
    if catalogue["Feuillet20K"].duplicated().any():
        duplicates = (
            catalogue.loc[
                catalogue["Feuillet20K"].duplicated(keep=False),
                "Feuillet20K",
            ]
            .astype(str)
            .head(20)
            .tolist()
        )
        raise SelectionError(f"Duplicate Feuillet20K values: {duplicates}")
    if (catalogue["MHC"] == "").any():
        missing_sheets = catalogue.loc[catalogue["MHC"] == "", "Feuillet20K"]
        raise SelectionError(
            "LiDAR catalogue contains empty MHC URLs. Examples: "
            f"{missing_sheets.head(20).tolist()}"
        )
    if catalogue["MHC"].duplicated().any():
        duplicate_urls = catalogue.loc[
            catalogue["MHC"].duplicated(keep=False), "MHC"
        ].head(20).tolist()
        raise SelectionError(f"Duplicate MHC URLs found: {duplicate_urls}")

    filenames = []
    for row in catalogue[["Feuillet20K", "MHC"]].itertuples(index=False):
        filename, _ = validate_mhc_url(str(row.Feuillet20K), str(row.MHC))
        filenames.append(filename)
    catalogue["mhc_filename"] = filenames

    catalogue, geometry_audit = repair_geometries(
        catalogue,
        id_column="Feuillet20K",
        label="LiDAR catalogue",
    )

    source_crs = catalogue.crs
    source_bounds = [float(value) for value in catalogue.total_bounds]
    catalogue = catalogue.to_crs(analysis_crs)
    catalogue["geometry"] = catalogue.geometry.apply(polygonal_only)
    if catalogue.geometry.is_empty.any() or (~catalogue.geometry.is_valid).any():
        raise SelectionError(
            "LiDAR catalogue contains empty or invalid geometries after reprojection."
        )

    catalogue["tile_area_m2"] = catalogue.geometry.area.astype(float)
    if (catalogue["tile_area_m2"] <= 0).any():
        raise SelectionError("LiDAR catalogue contains non-positive tile areas.")

    catalogue = catalogue.sort_values("Feuillet20K", kind="stable").reset_index(drop=True)
    catalogue["tile_index"] = np.arange(len(catalogue), dtype="int64")

    return catalogue, {
        "path": str(path),
        "sha256": sha256_file(path),
        "columns": list(kept_columns),
        "row_count": len(catalogue),
        "unique_sheet_count": int(catalogue["Feuillet20K"].nunique()),
        "unique_mhc_url_count": int(catalogue["MHC"].nunique()),
        "source_crs": str(source_crs),
        "source_epsg": source_crs.to_epsg(),
        "source_bounds": source_bounds,
        "analysis_crs": str(catalogue.crs),
        "analysis_epsg": catalogue.crs.to_epsg(),
        "geometry_audit": geometry_audit,
    }


def load_tracts(
    path: Path,
    analysis_crs: str,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    tracts = gpd.read_parquet(path)
    missing = sorted(REQUIRED_TRACT_COLUMNS.difference(tracts.columns))
    if missing:
        raise SelectionError(f"Tract spatial frame is missing columns: {missing}")
    if tracts.crs is None:
        raise SelectionError("Tract spatial frame CRS is missing.")

    metadata_columns = [
        column
        for column in (
            "unit_id",
            "statcan_dguid",
            "unit_name",
            "unit_type",
            "census_year",
            "province_id",
            "province_name",
            "land_area_km2",
            "population_total",
            "geometry",
        )
        if column in tracts.columns
    ]
    tracts = tracts[metadata_columns].copy()
    tracts["unit_id"] = tracts["unit_id"].map(canonicalize_unit_id)

    if (tracts["unit_id"] == "").any():
        raise SelectionError("Tract spatial frame contains empty unit_id values.")
    if tracts["unit_id"].duplicated().any():
        duplicates = tracts.loc[
            tracts["unit_id"].duplicated(keep=False), "unit_id"
        ].head(20).tolist()
        raise SelectionError(f"Duplicate tract unit_id values: {duplicates}")

    if "province_id" in tracts.columns:
        province_ids = {
            normalize_text(value)
            for value in tracts["province_id"].dropna().unique().tolist()
        }
        if province_ids != {"24"}:
            raise SelectionError(
                "Expected a Québec-only tract frame with province_id {'24'}, "
                f"observed {sorted(province_ids)}."
            )
    if "unit_type" in tracts.columns:
        unit_types = {
            normalize_text(value)
            for value in tracts["unit_type"].dropna().unique().tolist()
        }
        if unit_types != {"census_tract"}:
            raise SelectionError(
                "Expected unit_type {'census_tract'}, "
                f"observed {sorted(unit_types)}."
            )
    if "census_year" in tracts.columns:
        years = {
            int(value)
            for value in pd.to_numeric(tracts["census_year"], errors="raise")
            .dropna()
            .unique()
        }
        if years != {2021}:
            raise SelectionError(
                f"Expected census_year {{2021}}, observed {sorted(years)}."
            )

    tracts, geometry_audit = repair_geometries(
        tracts,
        id_column="unit_id",
        label="Tract spatial frame",
    )

    source_crs = tracts.crs
    source_bounds = [float(value) for value in tracts.total_bounds]
    tracts = tracts.to_crs(analysis_crs)
    tracts["geometry"] = tracts.geometry.apply(polygonal_only)
    if tracts.geometry.is_empty.any() or (~tracts.geometry.is_valid).any():
        raise SelectionError(
            "Tract spatial frame contains empty or invalid geometries after reprojection."
        )

    tracts["tract_area_m2"] = tracts.geometry.area.astype(float)
    if (tracts["tract_area_m2"] <= 0).any():
        bad = tracts.loc[tracts["tract_area_m2"] <= 0, "unit_id"].head(20).tolist()
        raise SelectionError(f"Non-positive tract areas detected: {bad}")

    tracts = tracts.sort_values("unit_id", kind="stable").reset_index(drop=True)
    return tracts, {
        "path": str(path),
        "sha256": sha256_file(path),
        "columns": metadata_columns,
        "row_count": len(tracts),
        "unique_unit_id_count": int(tracts["unit_id"].nunique()),
        "source_crs": str(source_crs),
        "source_epsg": source_crs.to_epsg(),
        "source_bounds": source_bounds,
        "analysis_crs": str(tracts.crs),
        "analysis_epsg": tracts.crs.to_epsg(),
        "geometry_audit": geometry_audit,
    }


def coverage_status(fraction: float) -> str:
    if fraction <= FULL_COVERAGE_TOLERANCE:
        return "none"
    if fraction >= 1.0 - FULL_COVERAGE_TOLERANCE:
        return "full"
    return "partial"


def build_selection(
    tracts: gpd.GeoDataFrame,
    catalogue: gpd.GeoDataFrame,
    raster_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if tracts.crs != catalogue.crs:
        raise SelectionError(
            f"CRS mismatch after normalization: tracts={tracts.crs}, "
            f"catalogue={catalogue.crs}."
        )

    tile_lookup = catalogue.set_index("tile_index", drop=False)
    spatial_index = catalogue.sindex

    crosswalk_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    overlap_warning_examples: list[dict[str, Any]] = []

    for tract in tracts.itertuples(index=False):
        unit_id = str(tract.unit_id)
        tract_geometry = tract.geometry
        tract_area = float(tract.tract_area_m2)

        candidate_positions = spatial_index.query(
            tract_geometry,
            predicate="intersects",
        )
        candidates = catalogue.iloc[
            sorted(
                (int(position) for position in candidate_positions),
                key=lambda position: str(catalogue.iloc[position]["Feuillet20K"]),
            )
        ]

        positive_intersections = []
        summed_intersection_area = 0.0
        intersecting_sheets: list[str] = []

        for tile in candidates.itertuples(index=False):
            intersection = tract_geometry.intersection(tile.geometry)
            if intersection.is_empty:
                continue
            intersection_area = float(intersection.area)
            if intersection_area <= AREA_EPSILON_M2:
                continue

            positive_intersections.append(intersection)
            summed_intersection_area += intersection_area
            sheet = str(tile.Feuillet20K)
            intersecting_sheets.append(sheet)

            crosswalk_rows.append(
                {
                    "unit_id": unit_id,
                    "feuillet20k": sheet,
                    "feuillet250k": normalize_text(
                        getattr(tile, "Feuillet250K", "")
                    ),
                    "region": normalize_text(getattr(tile, "Region", "")),
                    "tile_num": python_scalar(getattr(tile, "NUM", None)),
                    "mhc_url": str(tile.MHC),
                    "mhc_filename": str(tile.mhc_filename),
                    "expected_local_path": str(raster_dir / str(tile.mhc_filename)),
                    "intersection_area_m2": intersection_area,
                    "fraction_of_tract_area": intersection_area / tract_area,
                    "fraction_of_tile_area": intersection_area
                    / float(tile.tile_area_m2),
                }
            )

        covered_geometry = union_geometries(positive_intersections)
        covered_area = float(covered_geometry.area) if not covered_geometry.is_empty else 0.0
        overlap_area = max(0.0, summed_intersection_area - covered_area)
        raw_fraction = covered_area / tract_area
        covered_fraction = min(1.0, max(0.0, raw_fraction))
        status = coverage_status(covered_fraction)

        if overlap_area > max(1.0, tract_area * 1e-8) and len(overlap_warning_examples) < 20:
            overlap_warning_examples.append(
                {
                    "unit_id": unit_id,
                    "tile_count": len(intersecting_sheets),
                    "tile_overlap_area_m2": overlap_area,
                    "sheets": intersecting_sheets,
                }
            )

        coverage_row = {
            "unit_id": unit_id,
            "tract_area_m2": tract_area,
            "mhc_catalog_coverage_area_m2": covered_area,
            "mhc_catalog_coverage_fraction": covered_fraction,
            "mhc_catalog_coverage_status": status,
            "intersecting_tile_count": len(intersecting_sheets),
            "summed_tile_intersection_area_m2": summed_intersection_area,
            "tile_overlap_area_m2": overlap_area,
            "intersecting_feuillet20k": "|".join(intersecting_sheets),
        }
        for optional_column in (
            "statcan_dguid",
            "unit_name",
            "unit_type",
            "census_year",
            "province_id",
            "province_name",
            "land_area_km2",
            "population_total",
        ):
            if hasattr(tract, optional_column):
                coverage_row[optional_column] = python_scalar(
                    getattr(tract, optional_column)
                )
        coverage_rows.append(coverage_row)

    crosswalk = pd.DataFrame(crosswalk_rows)
    if crosswalk.empty:
        raise SelectionError("No positive-area tract/tile intersections were found.")

    crosswalk = crosswalk.sort_values(
        ["unit_id", "feuillet20k"],
        kind="stable",
    ).reset_index(drop=True)
    if crosswalk.duplicated(["unit_id", "feuillet20k"]).any():
        raise SelectionError("Duplicate unit_id/feuillet20k crosswalk rows detected.")

    coverage = pd.DataFrame(coverage_rows).sort_values(
        "unit_id",
        kind="stable",
    ).reset_index(drop=True)
    if len(coverage) != len(tracts):
        raise SelectionError(
            f"Coverage row count mismatch: expected {len(tracts)}, found {len(coverage)}."
        )
    if coverage["unit_id"].duplicated().any():
        raise SelectionError("Duplicate unit_id values in coverage output.")

    selected_sheet_ids = sorted(crosswalk["feuillet20k"].unique().tolist())
    selected = catalogue.loc[
        catalogue["Feuillet20K"].isin(selected_sheet_ids)
    ].copy()
    selected = selected.sort_values("Feuillet20K", kind="stable").reset_index(drop=True)

    tract_counts = crosswalk.groupby("feuillet20k")["unit_id"].nunique()
    intersection_sums = crosswalk.groupby("feuillet20k")[
        "intersection_area_m2"
    ].sum()

    manifest_rows = []
    for selection_order, tile in enumerate(selected.itertuples(index=False), start=1):
        sheet = str(tile.Feuillet20K)
        manifest_rows.append(
            {
                "selection_order": selection_order,
                "tile_num": python_scalar(getattr(tile, "NUM", None)),
                "feuillet250k": normalize_text(
                    getattr(tile, "Feuillet250K", "")
                ),
                "feuillet20k": sheet,
                "region": normalize_text(getattr(tile, "Region", "")),
                "repertoire_url": normalize_text(
                    getattr(tile, "Repertoire", "")
                ),
                "mhc_url": str(tile.MHC),
                "mhc_filename": str(tile.mhc_filename),
                "expected_local_path": str(raster_dir / str(tile.mhc_filename)),
                "intersecting_tract_count": int(tract_counts.loc[sheet]),
                "total_intersection_area_m2": float(intersection_sums.loc[sheet]),
                "tile_area_m2": float(tile.tile_area_m2),
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    if manifest["feuillet20k"].duplicated().any():
        raise SelectionError("Duplicate tiles in selected manifest.")
    if manifest["mhc_url"].duplicated().any():
        raise SelectionError("Duplicate MHC URLs in selected manifest.")

    status_counts = Counter(coverage["mhc_catalog_coverage_status"])
    selection_report = {
        "tract_count": len(tracts),
        "catalogue_tile_count": len(catalogue),
        "selected_tile_count": len(manifest),
        "crosswalk_row_count": len(crosswalk),
        "covered_tract_count": int(
            (coverage["mhc_catalog_coverage_status"] != "none").sum()
        ),
        "coverage_status_counts": {
            status: int(status_counts.get(status, 0))
            for status in ("full", "partial", "none")
        },
        "coverage_fraction_summary": {
            str(key): python_scalar(value)
            for key, value in coverage[
                "mhc_catalog_coverage_fraction"
            ].describe().to_dict().items()
        },
        "intersecting_tile_count_summary": {
            str(key): python_scalar(value)
            for key, value in coverage["intersecting_tile_count"]
            .describe()
            .to_dict()
            .items()
        },
        "selected_feuillet250k_count": int(
            manifest["feuillet250k"].replace("", pd.NA).nunique(dropna=True)
        ),
        "selected_region_count": int(
            manifest["region"].replace("", pd.NA).nunique(dropna=True)
        ),
        "max_tile_overlap_area_m2": float(
            coverage["tile_overlap_area_m2"].max()
        ),
        "tracts_with_tile_overlap_above_tolerance": int(
            (
                coverage["tile_overlap_area_m2"]
                > np.maximum(1.0, coverage["tract_area_m2"] * 1e-8)
            ).sum()
        ),
        "tile_overlap_warning_examples": overlap_warning_examples,
    }
    return manifest, crosswalk, coverage, selection_report


def output_record(path: Path, row_count: int | None = None) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
        "row_count": row_count,
    }


def write_outputs(
    output_dir: Path,
    manifest: pd.DataFrame,
    crosswalk: pd.DataFrame,
    coverage: pd.DataFrame,
    audit: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / TILE_MANIFEST_FILENAME
    crosswalk_path = output_dir / CROSSWALK_FILENAME
    coverage_path = output_dir / TRACT_COVERAGE_FILENAME
    audit_path = output_dir / AUDIT_FILENAME

    manifest.to_csv(
        manifest_path,
        index=False,
        encoding="utf-8",
        float_format="%.12g",
    )
    crosswalk.to_parquet(crosswalk_path, index=False)
    coverage.to_csv(
        coverage_path,
        index=False,
        encoding="utf-8",
        float_format="%.12g",
    )

    outputs = {
        "selected_mhc_tiles": output_record(manifest_path, len(manifest)),
        "tract_mhc_tile_crosswalk": output_record(crosswalk_path, len(crosswalk)),
        "tract_mhc_coverage": output_record(coverage_path, len(coverage)),
    }
    audit["outputs"] = outputs

    with audit_path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(audit), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    outputs["audit"] = output_record(audit_path, None)
    return outputs


def main() -> int:
    args = parse_arguments()

    catalogue, catalogue_audit = load_catalogue(
        args.lidar_geojson,
        args.analysis_crs,
    )
    tracts, tract_audit = load_tracts(
        args.tracts,
        args.analysis_crs,
    )

    manifest, crosswalk, coverage, selection_report = build_selection(
        tracts,
        catalogue,
        args.raster_dir,
    )

    audit: dict[str, Any] = {
        "status": "PASS",
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "parameters": {
            "analysis_crs": args.analysis_crs,
            "raster_dir": str(args.raster_dir),
            "area_epsilon_m2": AREA_EPSILON_M2,
            "full_coverage_tolerance": FULL_COVERAGE_TOLERANCE,
        },
        "inputs": {
            "lidar_geojson": catalogue_audit,
            "tract_spatial_frame": tract_audit,
        },
        "selection": selection_report,
        "validation": {
            "selected_tiles_unique_by_feuillet20k": bool(
                not manifest["feuillet20k"].duplicated().any()
            ),
            "selected_mhc_urls_unique": bool(
                not manifest["mhc_url"].duplicated().any()
            ),
            "crosswalk_unique_by_unit_id_and_feuillet20k": bool(
                not crosswalk.duplicated(["unit_id", "feuillet20k"]).any()
            ),
            "coverage_has_one_row_per_tract": bool(
                len(coverage) == len(tracts)
                and not coverage["unit_id"].duplicated().any()
            ),
            "all_selected_tiles_referenced_by_crosswalk": bool(
                set(manifest["feuillet20k"])
                == set(crosswalk["feuillet20k"])
            ),
            "all_crosswalk_tracts_exist": bool(
                set(crosswalk["unit_id"]).issubset(set(tracts["unit_id"]))
            ),
            "coverage_fractions_within_zero_one": bool(
                coverage["mhc_catalog_coverage_fraction"].between(0.0, 1.0).all()
            ),
            "all_mhc_urls_are_direct_tiffs": bool(
                manifest["mhc_filename"]
                .str.match(r"^MHC_.+\.tif$", case=False, na=False)
                .all()
            ),
        },
        "next_step": (
            "Download the direct GeoTIFF URLs listed in selected_mhc_tiles.csv "
            "to their expected_local_path values, with checksum and raster-schema "
            "validation in a separate script."
        ),
    }

    failed_checks = [
        name for name, passed in audit["validation"].items() if not passed
    ]
    if failed_checks:
        raise SelectionError(f"Validation checks failed: {failed_checks}")

    outputs = write_outputs(
        args.output_dir,
        manifest,
        crosswalk,
        coverage,
        audit,
    )

    print("MHC tile selection completed successfully.")
    print(f"Tracts: {len(tracts):,}")
    print(f"Selected MHC tiles: {len(manifest):,}")
    print(f"Crosswalk rows: {len(crosswalk):,}")
    print("Coverage statuses:")
    for status in ("full", "partial", "none"):
        count = selection_report["coverage_status_counts"][status]
        print(f"  {status}: {count:,}")
    print("Outputs:")
    for record in outputs.values():
        print(f"  {record['path']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, SelectionError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
