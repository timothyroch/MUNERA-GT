#!/usr/bin/env python3
"""Acquire the LiDAR-derived MNT rasters required by a benchmark tract set.

This Stage 2 script uses the verified benchmark identifier set as the source of
truth, selects matching tract geometries, intersects them with Québec's MNT tile
index, resolves historical duplicate tile records deterministically, verifies
planned spatial coverage, downloads the selected GeoTIFFs, and writes a complete
audit bundle.

The script does not compute tract-level terrain features. Slope is intentionally
left for Stage 3, where it will be derived from the acquired MNT rasters so that
MNT and slope share identical coverage, resolution, and CRS.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urlparse

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from urllib3.util.retry import Retry

try:
    import rasterio
    from rasterio.enums import Resampling
except ImportError as exc:  # pragma: no cover - dependency error is explicit at runtime
    raise SystemExit(
        "Missing dependency 'rasterio'. Install it in the active environment before "
        "running this acquisition script."
    ) from exc


SCRIPT_VERSION = "2.0.1"
DEFAULT_TILE_LAYER = "Index_Tuiles_MNT"
DEFAULT_BENCHMARK_ID = "zone_id"
DEFAULT_GEOMETRY_ID = "unit_id"
DEFAULT_COVERAGE_THRESHOLD = 0.999
RASTER_SUFFIXES = {".tif", ".tiff"}


@dataclass(frozen=True)
class DownloadResult:
    tile_name: str
    url: str
    destination: str
    status: str
    http_status: int | None
    expected_size_mb: float | None
    content_length_bytes: int | None
    downloaded_size_bytes: int | None
    size_check_status: str
    sha256: str | None
    error: str | None
    raster_crs: str | None
    raster_bounds: str | None
    pixel_size_x: float | None
    pixel_size_y: float | None
    width: int | None
    height: int | None
    band_count: int | None
    dtype: str | None
    nodata: float | None
    sampled_min: float | None
    sampled_max: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select and download the MNT GeoTIFF tiles required by the exact "
            "census tracts present in a local benchmark table."
        )
    )
    parser.add_argument("--benchmark-table", required=True, type=Path)
    parser.add_argument("--tract-geometries", required=True, type=Path)
    parser.add_argument("--mnt-index", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--benchmark-id-column",
        default=DEFAULT_BENCHMARK_ID,
        help=f"Benchmark tract identifier column (default: {DEFAULT_BENCHMARK_ID}).",
    )
    parser.add_argument(
        "--geometry-id-column",
        default=DEFAULT_GEOMETRY_ID,
        help=f"Geometry tract identifier column (default: {DEFAULT_GEOMETRY_ID}).",
    )
    parser.add_argument(
        "--tract-layer",
        default=None,
        help="Optional layer name when --tract-geometries is a multi-layer vector file.",
    )
    parser.add_argument(
        "--tile-layer",
        default=DEFAULT_TILE_LAYER,
        help=f"MNT tile-index layer (default: {DEFAULT_TILE_LAYER}).",
    )
    parser.add_argument(
        "--minimum-coverage-fraction",
        type=float,
        default=DEFAULT_COVERAGE_THRESHOLD,
        help=(
            "Minimum required coverage for every benchmark tract before downloading "
            f"(default: {DEFAULT_COVERAGE_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--download-workers",
        type=int,
        default=3,
        help="Number of concurrent downloads (default: 3).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=180,
        help="Per-request read timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Create the selection and coverage audit without downloading rasters.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload files that already exist.",
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"{label} must be a file: {resolved}")
    if resolved.stat().st_size == 0:
        raise ValueError(f"{label} is empty: {resolved}")
    return resolved


def normalize_identifier(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = Decimal(text)
    except InvalidOperation:
        return text
    normalized = format(numeric.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(
        f"Unsupported benchmark table format '{suffix}' for {path}. "
        "Supported formats: .parquet, .csv"
    )


def read_geometries(path: Path, layer: str | None) -> gpd.GeoDataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        frame = gpd.read_parquet(path)
    elif suffix in {".gpkg", ".geojson", ".json", ".shp"}:
        frame = gpd.read_file(path, layer=layer)
    else:
        raise ValueError(
            f"Unsupported tract geometry format '{suffix}' for {path}. "
            "Supported formats: .parquet, .gpkg, .geojson, .json, .shp"
        )
    if frame.crs is None:
        raise ValueError(f"Tract geometry has no CRS: {path}")
    if frame.geometry.name not in frame.columns:
        raise ValueError(f"No active geometry column was found in {path}")
    return frame


def validate_identifier_column(frame: pd.DataFrame, column: str, label: str) -> pd.Series:
    if column not in frame.columns:
        raise KeyError(
            f"{label} identifier column '{column}' was not found. "
            f"Available columns: {list(frame.columns)}"
        )
    normalized = frame[column].map(normalize_identifier)
    null_count = int(normalized.isna().sum())
    if null_count:
        raise ValueError(
            f"{label} identifier column '{column}' contains {null_count} null or empty values."
        )
    duplicate_mask = normalized.duplicated(keep=False)
    if duplicate_mask.any():
        examples = sorted(normalized.loc[duplicate_mask].unique())[:20]
        raise ValueError(
            f"{label} identifier column '{column}' is not unique. "
            f"Duplicate examples: {examples}"
        )
    return normalized.astype(str)


def polygonal_component(geometry: BaseGeometry) -> BaseGeometry:
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return geometry
    if isinstance(geometry, GeometryCollection):
        polygonal_parts = [
            part for part in geometry.geoms if isinstance(part, (Polygon, MultiPolygon))
        ]
        if polygonal_parts:
            return unary_union(polygonal_parts)
    return geometry


def repair_matched_geometries(
    matched: gpd.GeoDataFrame,
    normalized_id_column: str,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    repaired = matched.copy()
    audit_rows: list[dict[str, Any]] = []

    for index, row in repaired.iterrows():
        geometry = row.geometry
        identifier = row[normalized_id_column]
        before_type = None if geometry is None else geometry.geom_type
        before_valid = bool(geometry is not None and not geometry.is_empty and geometry.is_valid)
        before_area = None if geometry is None or geometry.is_empty else float(geometry.area)

        if geometry is None or geometry.is_empty:
            raise ValueError(f"Benchmark tract {identifier} has missing or empty geometry.")

        action = "none"
        result = geometry
        if not geometry.is_valid:
            action = "shapely.make_valid"
            result = polygonal_component(make_valid(geometry))
            if result is None or result.is_empty:
                raise ValueError(
                    f"Benchmark tract {identifier} could not be repaired into non-empty geometry."
                )
            if not isinstance(result, (Polygon, MultiPolygon)):
                raise ValueError(
                    f"Benchmark tract {identifier} repaired to unsupported geometry type "
                    f"'{result.geom_type}'."
                )
            if not result.is_valid:
                raise ValueError(
                    f"Benchmark tract {identifier} remains invalid after make_valid."
                )
            repaired.at[index, repaired.geometry.name] = result

        after_area = float(result.area)
        area_change_fraction = (
            None
            if before_area is None or before_area == 0
            else abs(after_area - before_area) / before_area
        )
        audit_rows.append(
            {
                "tract_id": identifier,
                "action": action,
                "geometry_type_before": before_type,
                "geometry_type_after": result.geom_type,
                "valid_before": before_valid,
                "valid_after": bool(result.is_valid),
                "area_before_crs_units2": before_area,
                "area_after_crs_units2": after_area,
                "absolute_area_change_crs_units2": (
                    None if before_area is None else after_area - before_area
                ),
                "area_change_fraction": area_change_fraction,
            }
        )

    audit = pd.DataFrame(audit_rows)
    return repaired, audit


def extract_spatial_tile_key(tile_name: str) -> str:
    match = re.search(r"_(\d{4})_(\d{4})_", tile_name)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return tile_name


def extract_latest_year(*values: Any) -> int:
    years: list[int] = []
    for value in values:
        if pd.isna(value):
            continue
        years.extend(
            int(year)
            for year in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", str(value))
        )
    return max(years) if years else -1


def parse_resolution_m(value: Any) -> float:
    if pd.isna(value):
        return math.inf
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*m", str(value), flags=re.IGNORECASE)
    if not match:
        return math.inf
    return float(match.group(1).replace(",", "."))


def parse_size_mb(value: Any) -> float | None:
    if pd.isna(value):
        return None
    match = re.search(r"\d+(?:[.,]\d+)?", str(value))
    if not match:
        return None
    return float(match.group(0).replace(",", "."))


def parse_index_date(value: Any) -> pd.Timestamp:
    if pd.isna(value):
        return pd.Timestamp.min
    parsed = pd.to_datetime(value, errors="coerce")
    return pd.Timestamp.min if pd.isna(parsed) else parsed


def select_preferred_tiles(candidates: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    selected = candidates.copy()
    selected["spatial_tile_key"] = selected["NOM_TUILE"].astype(str).map(
        extract_spatial_tile_key
    )
    selected["acquisition_end_year"] = selected.apply(
        lambda row: extract_latest_year(
            row.get("NOM_TUILE"),
            row.get("DATES_ACQUISITION"),
            row.get("PROJET"),
        ),
        axis=1,
    )
    selected["resolution_m"] = selected.get(
        "RESOLUTION", pd.Series(index=selected.index, dtype=object)
    ).map(parse_resolution_m)
    selected["is_cmm_project"] = selected.get(
        "PROJET", pd.Series(index=selected.index, dtype=object)
    ).fillna("").astype(str).str.contains("CMM", case=False, regex=False)
    selected["parsed_index_date"] = selected.get(
        "DATE_INDEX", pd.Series(index=selected.index, dtype=object)
    ).map(parse_index_date)

    selected = selected.sort_values(
        by=[
            "spatial_tile_key",
            "acquisition_end_year",
            "is_cmm_project",
            "resolution_m",
            "parsed_index_date",
            "NOM_TUILE",
        ],
        ascending=[True, False, False, True, False, True],
        kind="mergesort",
    )
    selected = selected.drop_duplicates("spatial_tile_key", keep="first").copy()
    selected["selection_reason"] = (
        "newest acquisition per spatial tile key; CMM preferred on ties; "
        "finest stated resolution preferred next"
    )
    return selected


def coverage_by_tract(
    tracts: gpd.GeoDataFrame,
    tile_union: BaseGeometry,
    id_column: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in tracts.iterrows():
        geometry = row.geometry
        area = float(geometry.area)
        covered_area = float(geometry.intersection(tile_union).area)
        fraction = covered_area / area if area > 0 else math.nan
        rows.append(
            {
                "tract_id": row[id_column],
                "tract_area_crs_units2": area,
                "covered_area_crs_units2": covered_area,
                "coverage_fraction": fraction,
                "coverage_gap_fraction": None if math.isnan(fraction) else 1.0 - fraction,
            }
        )
    return pd.DataFrame(rows)


def add_fallback_tiles_if_needed(
    selected: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    study_union: BaseGeometry,
    threshold: float,
) -> gpd.GeoDataFrame:
    result = selected.copy()
    selected_indices = set(result.index)
    selected_union = unary_union(list(result.geometry))
    uncovered = study_union.difference(selected_union)

    study_area = float(study_union.area)
    current_fraction = 1.0 if study_area == 0 else 1.0 - float(uncovered.area) / study_area
    if current_fraction >= threshold:
        return result

    remaining = candidates.loc[~candidates.index.isin(selected_indices)].copy()
    while not remaining.empty and current_fraction < threshold:
        gains = remaining.geometry.map(lambda geom: float(geom.intersection(uncovered).area))
        best_index = gains.idxmax()
        best_gain = float(gains.loc[best_index])
        if best_gain <= 0:
            break
        best = remaining.loc[[best_index]].copy()
        best["selection_reason"] = "fallback added to close uncovered study-area gap"
        result = pd.concat([result, best], ignore_index=False)
        selected_union = unary_union(list(result.geometry))
        uncovered = study_union.difference(selected_union)
        current_fraction = 1.0 - float(uncovered.area) / study_area
        remaining = remaining.drop(index=best_index)

    return gpd.GeoDataFrame(result, geometry="geometry", crs=candidates.crs)


def build_requests_session() -> requests.Session:
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session = requests.Session()
    session.headers.update({"User-Agent": "VILLE_IA-LiDAR-Acquisition/2.0.1"})
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_raster(path: Path) -> dict[str, Any]:
    with rasterio.open(path) as dataset:
        sample_height = min(512, dataset.height)
        sample_width = min(512, dataset.width)
        sample = dataset.read(
            1,
            out_shape=(1, sample_height, sample_width),
            masked=True,
            resampling=Resampling.nearest,
        )
        compressed = sample.compressed()
        sampled_min = float(compressed.min()) if compressed.size else None
        sampled_max = float(compressed.max()) if compressed.size else None
        return {
            "raster_crs": None if dataset.crs is None else dataset.crs.to_string(),
            "raster_bounds": json.dumps(list(dataset.bounds)),
            "pixel_size_x": abs(float(dataset.transform.a)),
            "pixel_size_y": abs(float(dataset.transform.e)),
            "width": int(dataset.width),
            "height": int(dataset.height),
            "band_count": int(dataset.count),
            "dtype": str(dataset.dtypes[0]),
            "nodata": None if dataset.nodata is None else float(dataset.nodata),
            "sampled_min": sampled_min,
            "sampled_max": sampled_max,
        }


def size_check(expected_mb: float | None, actual_bytes: int) -> str:
    if expected_mb is None:
        return "not_available"
    expected_bytes = expected_mb * 1_000_000.0
    tolerance = max(2_000_000.0, expected_bytes * 0.15)
    return "pass" if abs(actual_bytes - expected_bytes) <= tolerance else "warning_difference"


def download_one(
    row: pd.Series,
    destination_dir: Path,
    timeout_seconds: int,
    overwrite: bool,
) -> DownloadResult:
    tile_name = str(row["NOM_TUILE"])
    url = str(row["TELECHARGEMENT_TUILE"])
    expected_size_mb = parse_size_mb(row.get("TAILLE_MO"))

    parsed_name = Path(urlparse(url).path).name
    filename = parsed_name if parsed_name else f"{tile_name}.TIF"
    if Path(filename).suffix.lower() not in RASTER_SUFFIXES:
        filename = f"{tile_name}.TIF"
    destination = destination_dir / filename

    if destination.exists() and not overwrite:
        actual_size = destination.stat().st_size
        metadata = inspect_raster(destination)
        return DownloadResult(
            tile_name=tile_name,
            url=url,
            destination=str(destination),
            status="existing_verified",
            http_status=None,
            expected_size_mb=expected_size_mb,
            content_length_bytes=None,
            downloaded_size_bytes=actual_size,
            size_check_status=size_check(expected_size_mb, actual_size),
            sha256=sha256_file(destination),
            error=None,
            **metadata,
        )

    session = build_requests_session()
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with session.get(
            url,
            stream=True,
            timeout=(30, timeout_seconds),
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    f"HTTP {response.status_code} while downloading {url}"
                )
            content_length = response.headers.get("Content-Length")
            content_length_bytes = int(content_length) if content_length else None
            digest = hashlib.sha256()
            bytes_written = 0
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)
                    bytes_written += len(chunk)
            if bytes_written == 0:
                raise RuntimeError(f"Downloaded file is empty: {url}")
            if content_length_bytes is not None and bytes_written != content_length_bytes:
                raise RuntimeError(
                    f"Content-Length mismatch for {url}: expected "
                    f"{content_length_bytes}, wrote {bytes_written}"
                )
            os.replace(temporary, destination)
            metadata = inspect_raster(destination)
            return DownloadResult(
                tile_name=tile_name,
                url=url,
                destination=str(destination),
                status="downloaded",
                http_status=response.status_code,
                expected_size_mb=expected_size_mb,
                content_length_bytes=content_length_bytes,
                downloaded_size_bytes=bytes_written,
                size_check_status=size_check(expected_size_mb, bytes_written),
                sha256=digest.hexdigest(),
                error=None,
                **metadata,
            )
    except Exception as exc:  # noqa: BLE001 - captured into manifest with full context
        if temporary.exists():
            temporary.unlink()
        return DownloadResult(
            tile_name=tile_name,
            url=url,
            destination=str(destination),
            status="failed",
            http_status=None,
            expected_size_mb=expected_size_mb,
            content_length_bytes=None,
            downloaded_size_bytes=None,
            size_check_status="not_checked",
            sha256=None,
            error=f"{type(exc).__name__}: {exc}",
            raster_crs=None,
            raster_bounds=None,
            pixel_size_x=None,
            pixel_size_y=None,
            width=None,
            height=None,
            band_count=None,
            dtype=None,
            nodata=None,
            sampled_min=None,
            sampled_max=None,
        )
    finally:
        session.close()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    if frame.empty:
        return "_None_"
    selected_columns = [column for column in columns if column in frame.columns]
    display = frame.loc[:, selected_columns].copy()

    def clean(value: Any) -> str:
        if pd.isna(value):
            return ""
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(selected_columns) + " |"
    separator = "|" + "|".join("---" for _ in selected_columns) + "|"
    rows = [
        "| " + " | ".join(clean(value) for value in row) + " |"
        for row in display.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def main() -> int:
    args = parse_args()
    if not 0 < args.minimum_coverage_fraction <= 1:
        raise ValueError("--minimum-coverage-fraction must be in (0, 1].")
    if args.download_workers < 1:
        raise ValueError("--download-workers must be at least 1.")

    benchmark_path = require_file(args.benchmark_table, "Benchmark table")
    geometry_path = require_file(args.tract_geometries, "Tract geometry file")
    index_path = require_file(args.mnt_index, "MNT tile index")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raster_dir = output_dir / "mnt_tiles"
    raster_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running LiDAR MNT acquisition planner/downloader v{SCRIPT_VERSION}")

    benchmark = read_table(benchmark_path)
    benchmark_ids = validate_identifier_column(
        benchmark, args.benchmark_id_column, "Benchmark"
    )
    benchmark = benchmark.copy()
    benchmark["_normalized_tract_id"] = benchmark_ids

    geometries = read_geometries(geometry_path, args.tract_layer)
    geometry_ids = validate_identifier_column(
        geometries, args.geometry_id_column, "Geometry"
    )
    geometries = geometries.copy()
    geometries["_normalized_tract_id"] = geometry_ids

    benchmark_id_set = set(benchmark["_normalized_tract_id"])
    geometry_id_set = set(geometries["_normalized_tract_id"])
    missing_geometry_ids = sorted(benchmark_id_set - geometry_id_set)
    if missing_geometry_ids:
        pd.DataFrame({"benchmark_tract_id_without_geometry": missing_geometry_ids}).to_csv(
            output_dir / "missing_benchmark_geometries.csv", index=False
        )
        raise ValueError(
            f"{len(missing_geometry_ids)} benchmark tract identifiers have no geometry. "
            "See missing_benchmark_geometries.csv."
        )

    matched = geometries.loc[
        geometries["_normalized_tract_id"].isin(benchmark_id_set)
    ].copy()
    matched = matched.set_index("_normalized_tract_id", drop=False).loc[
        benchmark["_normalized_tract_id"]
    ].reset_index(drop=True)
    if len(matched) != len(benchmark):
        raise RuntimeError(
            f"Expected {len(benchmark)} matched geometries but obtained {len(matched)}."
        )

    matched_repaired, repair_audit = repair_matched_geometries(
        matched, "_normalized_tract_id"
    )
    repair_audit.to_csv(output_dir / "geometry_repair_audit.csv", index=False)

    tile_index = gpd.read_file(index_path, layer=args.tile_layer)
    if tile_index.empty:
        raise ValueError(f"MNT tile-index layer is empty: {index_path}:{args.tile_layer}")
    if tile_index.crs is None:
        raise ValueError(f"MNT tile-index layer has no CRS: {index_path}:{args.tile_layer}")
    required_tile_columns = {"NOM_TUILE", "TELECHARGEMENT_TUILE"}
    missing_tile_columns = required_tile_columns - set(tile_index.columns)
    if missing_tile_columns:
        raise KeyError(
            f"MNT tile index is missing required columns: {sorted(missing_tile_columns)}"
        )

    tile_index_projected = tile_index.to_crs(matched_repaired.crs)
    study_union = unary_union(list(matched_repaired.geometry))
    candidate_mask = tile_index_projected.geometry.intersects(study_union)
    candidates = tile_index_projected.loc[candidate_mask].copy()
    if candidates.empty:
        raise ValueError(
            "No MNT tile-index records intersect the benchmark tract study area."
        )

    preferred = select_preferred_tiles(candidates)
    selected = add_fallback_tiles_if_needed(
        preferred,
        candidates,
        study_union,
        args.minimum_coverage_fraction,
    )
    selected_union = unary_union(list(selected.geometry))
    coverage = coverage_by_tract(
        matched_repaired, selected_union, "_normalized_tract_id"
    )
    coverage.to_csv(output_dir / "tract_coverage_plan.csv", index=False)

    min_coverage = float(coverage["coverage_fraction"].min())
    incomplete = coverage.loc[
        coverage["coverage_fraction"] < args.minimum_coverage_fraction
    ].copy()
    if not incomplete.empty:
        incomplete.to_csv(output_dir / "tracts_below_coverage_threshold.csv", index=False)
        gap_geometry = study_union.difference(selected_union)
        if not gap_geometry.is_empty:
            gpd.GeoDataFrame(
                {"reason": ["selected_tile_coverage_gap"]},
                geometry=[gap_geometry],
                crs=matched_repaired.crs,
            ).to_file(output_dir / "coverage_gap.gpkg", layer="coverage_gap", driver="GPKG")
        raise ValueError(
            f"Selected MNT tiles do not cover every tract to the required threshold "
            f"{args.minimum_coverage_fraction:.6f}. Minimum tract coverage is "
            f"{min_coverage:.6f}. See tract_coverage_plan.csv."
        )

    output_columns = [
        column
        for column in [
            "NOM_TUILE",
            "spatial_tile_key",
            "TELECHARGEMENT_TUILE",
            "PROJET",
            "DATES_ACQUISITION",
            "RESOLUTION",
            "UNITE_HAUTEUR",
            "TYPE_VALEUR_PIXEL",
            "BITS_PIXEL",
            "SOURCE_DONNEES",
            "DENSITES_LIDAR",
            "NEIGE_SOL",
            "PROJECTION",
            "SYSREF_ALTIMETRIQUE",
            "CODE_EPSG",
            "FORMAT",
            "TAILLE_MO",
            "DATE_INDEX",
            "UUID",
            "acquisition_end_year",
            "resolution_m",
            "is_cmm_project",
            "selection_reason",
            "geometry",
        ]
        if column in selected.columns
    ]
    selected_output = selected.loc[:, output_columns].copy()
    selected_output.to_file(
        output_dir / "selected_mnt_tiles.gpkg",
        layer="selected_mnt_tiles",
        driver="GPKG",
    )
    selected_output.drop(columns="geometry").to_csv(
        output_dir / "selected_mnt_tiles.csv", index=False
    )

    candidate_audit = select_preferred_tiles(candidates)
    candidates_export = candidates.copy()
    candidates_export["spatial_tile_key"] = candidates_export["NOM_TUILE"].astype(str).map(
        extract_spatial_tile_key
    )
    candidates_export["selected"] = candidates_export.index.isin(selected.index)
    candidates_export.drop(columns="geometry").to_csv(
        output_dir / "candidate_mnt_tile_records.csv", index=False
    )

    matched_export_columns = [
        column
        for column in [
            "_normalized_tract_id",
            args.geometry_id_column,
            "statcan_dguid",
            "unit_name",
            "geometry",
        ]
        if column in matched_repaired.columns
    ]
    matched_repaired.loc[:, matched_export_columns].to_file(
        output_dir / "benchmark_tract_geometries.gpkg",
        layer="benchmark_tracts",
        driver="GPKG",
    )

    download_results: list[DownloadResult] = []
    if not args.plan_only:
        rows = [row for _, row in selected.iterrows()]
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.download_workers
        ) as executor:
            future_map = {
                executor.submit(
                    download_one,
                    row,
                    raster_dir,
                    args.timeout_seconds,
                    args.overwrite,
                ): str(row["NOM_TUILE"])
                for row in rows
            }
            for future in concurrent.futures.as_completed(future_map):
                result = future.result()
                download_results.append(result)
                print(f"[{result.status}] {result.tile_name}")
    else:
        for _, row in selected.iterrows():
            tile_name = str(row["NOM_TUILE"])
            url = str(row["TELECHARGEMENT_TUILE"])
            filename = Path(urlparse(url).path).name or f"{tile_name}.TIF"
            download_results.append(
                DownloadResult(
                    tile_name=tile_name,
                    url=url,
                    destination=str(raster_dir / filename),
                    status="planned_not_downloaded",
                    http_status=None,
                    expected_size_mb=parse_size_mb(row.get("TAILLE_MO")),
                    content_length_bytes=None,
                    downloaded_size_bytes=None,
                    size_check_status="not_checked",
                    sha256=None,
                    error=None,
                    raster_crs=None,
                    raster_bounds=None,
                    pixel_size_x=None,
                    pixel_size_y=None,
                    width=None,
                    height=None,
                    band_count=None,
                    dtype=None,
                    nodata=None,
                    sampled_min=None,
                    sampled_max=None,
                )
            )

    manifest = pd.DataFrame([asdict(result) for result in download_results]).sort_values(
        "tile_name"
    )
    manifest.to_csv(output_dir / "download_manifest.csv", index=False)

    failed_count = int((manifest["status"] == "failed").sum()) if not manifest.empty else 0
    downloaded_or_existing = int(
        manifest["status"].isin(["downloaded", "existing_verified"]).sum()
    ) if not manifest.empty else 0

    summary = {
        "script": {
            "name": Path(__file__).name,
            "version": SCRIPT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "command_line": sys.argv,
        },
        "inputs": {
            "benchmark_table": str(benchmark_path),
            "tract_geometries": str(geometry_path),
            "mnt_index": str(index_path),
            "tile_layer": args.tile_layer,
            "benchmark_id_column": args.benchmark_id_column,
            "geometry_id_column": args.geometry_id_column,
        },
        "identifier_alignment": {
            "benchmark_unique_tracts": len(benchmark_id_set),
            "matched_geometry_count": len(matched_repaired),
            "missing_geometry_count": 0,
        },
        "geometry_validation": {
            "invalid_matched_geometries_before_repair": int(
                (repair_audit["valid_before"] == False).sum()  # noqa: E712
            ),
            "invalid_matched_geometries_after_repair": int(
                (repair_audit["valid_after"] == False).sum()  # noqa: E712
            ),
            "repair_method": "shapely.make_valid for invalid matched polygons only",
        },
        "tile_selection": {
            "intersecting_candidate_records": len(candidates),
            "unique_spatial_tile_keys": int(
                candidates["NOM_TUILE"].astype(str).map(extract_spatial_tile_key).nunique()
            ),
            "selected_tile_records": len(selected),
            "minimum_tract_coverage_fraction": min_coverage,
            "required_minimum_coverage_fraction": args.minimum_coverage_fraction,
        },
        "download": {
            "plan_only": bool(args.plan_only),
            "selected_count": len(selected),
            "downloaded_or_existing_count": downloaded_or_existing,
            "failed_count": failed_count,
            "raster_directory": str(raster_dir),
        },
        "slope_strategy": {
            "official_slope_rasters_downloaded": False,
            "reason": (
                "The supplied local index contains MNT download URLs only. "
                "Stage 3 will derive slope from the acquired MNT so both products "
                "share the same pixel grid, CRS, and spatial coverage."
            ),
            "planned_output_units": "percent rise; degrees may be retained as an audit layer",
        },
        "next_step": (
            "Run Stage 3 terrain processing after all selected MNT downloads pass."
            if failed_count == 0 and not args.plan_only
            else "Resolve failed or incomplete downloads before Stage 3."
        ),
    }
    write_json(output_dir / "acquisition_summary.json", summary)

    # One consolidated shareable audit CSV. Detailed local artifacts are still
    # retained, but this single file is sufficient for the next review step.
    consolidated_rows: list[dict[str, Any]] = []

    def add_consolidated(
        section: str,
        record_type: str,
        item: str,
        field: str,
        value: Any,
        status: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        consolidated_rows.append(
            {
                "section": section,
                "record_type": record_type,
                "item": item,
                "field": field,
                "value": value,
                "status": status,
                "details_json": json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
            }
        )

    for section_name in [
        "identifier_alignment",
        "geometry_validation",
        "tile_selection",
        "download",
        "slope_strategy",
    ]:
        for field_name, field_value in summary[section_name].items():
            add_consolidated(
                "summary",
                section_name,
                section_name,
                field_name,
                field_value,
            )

    for _, row in repair_audit.iterrows():
        add_consolidated(
            "geometry",
            "repair_audit",
            str(row["tract_id"]),
            "action",
            row["action"],
            "repaired" if row["action"] != "none" else "unchanged",
            row.to_dict(),
        )

    selected_without_geometry = selected_output.drop(columns="geometry")
    for _, row in selected_without_geometry.iterrows():
        add_consolidated(
            "mnt",
            "selected_tile",
            str(row.get("NOM_TUILE", "")),
            "download_url",
            row.get("TELECHARGEMENT_TUILE", ""),
            "selected",
            row.to_dict(),
        )

    for _, row in coverage.iterrows():
        if float(row["coverage_fraction"]) < 1.0:
            add_consolidated(
                "coverage",
                "tract_coverage",
                str(row["tract_id"]),
                "coverage_fraction",
                row["coverage_fraction"],
                (
                    "pass"
                    if float(row["coverage_fraction"]) >= args.minimum_coverage_fraction
                    else "below_threshold"
                ),
                row.to_dict(),
            )

    for _, row in manifest.iterrows():
        add_consolidated(
            "download",
            "manifest",
            str(row["tile_name"]),
            "status",
            row["status"],
            str(row["status"]),
            row.to_dict(),
        )

    add_consolidated(
        "conclusion",
        "next_step",
        "pipeline",
        "next_step",
        summary["next_step"],
    )
    pd.DataFrame(consolidated_rows).to_csv(
        output_dir / "lidar_acquisition_audit.csv", index=False
    )

    report_lines = [
        "# LiDAR MNT acquisition report",
        "",
        f"Script version: `{SCRIPT_VERSION}`",
        "",
        "## Verified benchmark scope",
        "",
        f"- Benchmark tracts: **{len(benchmark_id_set)}**",
        f"- Matched geometries: **{len(matched_repaired)}**",
        f"- Missing geometries: **0**",
        f"- Identifier pairing: benchmark `{args.benchmark_id_column}` ↔ geometry `{args.geometry_id_column}`",
        "",
        "## Geometry handling",
        "",
        f"- Invalid matched geometries before controlled repair: **{summary['geometry_validation']['invalid_matched_geometries_before_repair']}**",
        f"- Invalid matched geometries after controlled repair: **{summary['geometry_validation']['invalid_matched_geometries_after_repair']}**",
        "- Invalid geometries were never dropped. Any repair used `shapely.make_valid` and is recorded row by row.",
        "",
        "## MNT selection",
        "",
        f"- Intersecting historical tile-index records: **{len(candidates)}**",
        f"- Unique spatial tile keys: **{summary['tile_selection']['unique_spatial_tile_keys']}**",
        f"- Selected MNT tiles: **{len(selected)}**",
        f"- Minimum planned tract coverage: **{min_coverage:.6f}**",
        "",
        markdown_table(
            selected_output.drop(columns="geometry"),
            [
                "NOM_TUILE",
                "PROJET",
                "DATES_ACQUISITION",
                "RESOLUTION",
                "CODE_EPSG",
                "TAILLE_MO",
                "selection_reason",
            ],
        ),
        "",
        "## Download status",
        "",
        f"- Plan-only mode: **{args.plan_only}**",
        f"- Downloaded or already verified: **{downloaded_or_existing}**",
        f"- Failed: **{failed_count}**",
        "",
        markdown_table(
            manifest,
            [
                "tile_name",
                "status",
                "downloaded_size_bytes",
                "size_check_status",
                "raster_crs",
                "pixel_size_x",
                "pixel_size_y",
                "sampled_min",
                "sampled_max",
                "error",
            ],
        ),
        "",
        "## Slope decision",
        "",
        "The local tile index supplies direct MNT GeoTIFF URLs but no slope-raster URLs. "
        "Stage 3 will derive slope from these exact MNT rasters in percent rise, which "
        "keeps the MNT and slope grids spatially consistent and makes the 1% and 2% "
        "flat-terrain thresholds unambiguous.",
        "",
        "## Exact next step",
        "",
        summary["next_step"],
    ]
    (output_dir / "acquisition_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    if failed_count:
        print(
            f"Acquisition finished with {failed_count} failed download(s). "
            f"See {output_dir / 'download_manifest.csv'}"
        )
        return 2

    print(f"Acquisition audit written to: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - top-level user-facing error
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
