#!/usr/bin/env python3
"""Inspect the raw Québec canopy inputs before any download or processing step.

The script is inspection-only. It does not download MHC rasters, modify raw files,
repair or reproject geometries, intersect census tracts, or derive canopy features.

Default inputs
--------------
data/external/quebec_canopy/raw/lidar/URL_Lidar.csv
data/external/quebec_canopy/raw/lidar/URL_Lidar.geojson
data/external/quebec_canopy/raw/lidar/doc/guide-interpretation-lidar.pdf
data/external/quebec_canopy/raw/inspq/Canop_Montreal.gdb/
data/external/quebec_canopy/raw/inspq/metadonnees_production/
    MetadonneesProduction.shp

Outputs
-------
data/external/quebec_canopy/inspection/
    canopy_input_inspection.json
    lidar_catalog_urls.csv
    lidar_mhc_candidate_rows.csv
    inspq_gdb_layer_inventory.csv
    inspq_metadata_field_inventory.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import pyogrio
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install geopandas, pandas, numpy, pyogrio, "
        "pyproj and GDAL/OpenFileGDB support before running this script."
    ) from error

SCRIPT_NAME = "01_inspect_canopy_inputs.py"
SCRIPT_VERSION = "1.0.0"

DATASET_ROOT = Path("data/external/quebec_canopy")
DEFAULT_LIDAR_CSV = DATASET_ROOT / "raw" / "lidar" / "URL_Lidar.csv"
DEFAULT_LIDAR_GEOJSON = DATASET_ROOT / "raw" / "lidar" / "URL_Lidar.geojson"
DEFAULT_LIDAR_GUIDE = (
    DATASET_ROOT / "raw" / "lidar" / "doc" / "guide-interpretation-lidar.pdf"
)
DEFAULT_INSPQ_GDB = DATASET_ROOT / "raw" / "inspq" / "Canop_Montreal.gdb"
DEFAULT_INSPQ_METADATA = (
    DATASET_ROOT
    / "raw"
    / "inspq"
    / "metadonnees_production"
    / "MetadonneesProduction.shp"
)
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "inspection"

URL_PATTERN = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
MHC_PATTERN = re.compile(
    r"(^|[^a-z0-9])mhc([^a-z0-9]|$)|"
    r"modele.*hauteur.*canopee|hauteur.*canopee|canopy.*height",
    re.IGNORECASE,
)
CANOPY_PATTERN = re.compile(r"canop|canopee|canopy", re.IGNORECASE)
YEAR_FIELD_PATTERN = re.compile(
    r"annee|year|acqui|capture|lidar|source|date",
    re.IGNORECASE,
)
LEAF_FIELD_PATTERN = re.compile(
    r"feuill|leaf|foliage|foliaison",
    re.IGNORECASE,
)


class InspectionError(RuntimeError):
    """Raised when a required source cannot be inspected safely."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect the MRNF LiDAR catalogues, the INSPQ Montréal FileGDB, "
            "and the INSPQ production metadata."
        )
    )
    parser.add_argument("--lidar-csv", type=Path, default=DEFAULT_LIDAR_CSV)
    parser.add_argument(
        "--lidar-geojson",
        type=Path,
        default=DEFAULT_LIDAR_GEOJSON,
    )
    parser.add_argument("--lidar-guide", type=Path, default=DEFAULT_LIDAR_GUIDE)
    parser.add_argument("--inspq-gdb", type=Path, default=DEFAULT_INSPQ_GDB)
    parser.add_argument(
        "--inspq-metadata",
        type=Path,
        default=DEFAULT_INSPQ_METADATA,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=5,
        help="Maximum sample rows read from each FileGDB layer. Default: 5.",
    )
    parser.add_argument(
        "--max-sample-values",
        type=int,
        default=20,
        help="Maximum unique sample values retained per field. Default: 20.",
    )
    args = parser.parse_args()
    if args.sample_rows < 1:
        parser.error("--sample-rows must be at least 1.")
    if args.max_sample_values < 1:
        parser.error("--max-sample-values must be at least 1.")
    return args


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def normalize_search_text(value: Any) -> str:
    decomposed = unicodedata.normalize("NFKD", normalize_text(value))
    unaccented = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    return re.sub(r"\s+", " ", unaccented).strip().casefold()


def is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        result = pd.isna(value)
    except TypeError:
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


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


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def directory_record(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        return {
            "path": str(path),
            "exists": False,
            "file_count": 0,
            "size_bytes": None,
            "manifest_sha256": None,
        }

    digest = hashlib.sha256()
    total_size = 0
    file_count = 0
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = file_path.relative_to(path).as_posix()
        checksum = sha256_file(file_path)
        total_size += file_path.stat().st_size
        file_count += 1
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(checksum.encode("ascii"))
        digest.update(b"\0")

    return {
        "path": str(path),
        "exists": True,
        "file_count": file_count,
        "size_bytes": total_size,
        "manifest_sha256": digest.hexdigest(),
    }


def shapefile_bundle_record(shp_path: Path) -> dict[str, Any]:
    files = []
    if shp_path.parent.is_dir():
        files = sorted(
            path
            for path in shp_path.parent.iterdir()
            if path.is_file() and path.stem.casefold() == shp_path.stem.casefold()
        )
    return {
        "path": str(shp_path),
        "exists": shp_path.is_file(),
        "files": [file_record(path) for path in files],
    }


def detect_encoding(path: Path) -> str:
    sample = path.read_bytes()[:262_144]
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def detect_delimiter(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, newline="") as handle:
        sample = handle.read(65_536)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {
            delimiter: sample.count(delimiter)
            for delimiter in (",", ";", "\t", "|")
        }
        return max(counts, key=counts.get)


def sample_unique_values(series: pd.Series, limit: int) -> list[Any]:
    values = []
    seen = set()
    for raw_value in series:
        if is_missing(raw_value):
            continue
        value = python_scalar(raw_value)
        key = repr(value)
        if key in seen:
            continue
        seen.add(key)
        values.append(value)
        if len(values) >= limit:
            break
    return values


def contains_mhc(value: Any) -> bool:
    return bool(MHC_PATTERN.search(normalize_search_text(value)))


def row_contains_mhc(row: pd.Series) -> bool:
    return any(
        contains_mhc(column) or contains_mhc(value)
        for column, value in row.items()
    )


def column_profiles(
    dataframe: pd.DataFrame,
    *,
    geometry_column: str | None,
    max_sample_values: int,
) -> list[dict[str, Any]]:
    profiles = []
    for column in dataframe.columns:
        if column == geometry_column:
            continue
        series = dataframe[column]
        url_count = 0
        mhc_value_count = 0
        for value in series:
            if is_missing(value):
                continue
            text = normalize_text(value)
            url_count += len(URL_PATTERN.findall(text))
            mhc_value_count += int(contains_mhc(text))
        profiles.append(
            {
                "column": str(column),
                "dtype": str(series.dtype),
                "missing_count": int(series.isna().sum()),
                "unique_count": int(series.nunique(dropna=True)),
                "url_count": url_count,
                "mhc_value_count": mhc_value_count,
                "column_name_mentions_mhc": contains_mhc(column),
                "sample_values": sample_unique_values(
                    series,
                    max_sample_values,
                ),
            }
        )
    return profiles


def extract_catalog_urls(
    dataframe: pd.DataFrame,
    *,
    source: str,
    geometry_column: str | None,
) -> list[dict[str, Any]]:
    records = []
    for row_position, (_, row) in enumerate(dataframe.iterrows()):
        attributes = row.drop(labels=[geometry_column], errors="ignore")
        row_is_mhc = row_contains_mhc(attributes)
        for column, value in attributes.items():
            if is_missing(value):
                continue
            for url in URL_PATTERN.findall(normalize_text(value)):
                records.append(
                    {
                        "source": source,
                        "row_position": row_position,
                        "column": str(column),
                        "url": url.rstrip(".,);]"),
                        "mhc_candidate": bool(
                            row_is_mhc
                            or contains_mhc(column)
                            or contains_mhc(value)
                        ),
                    }
                )
    return records


def extract_mhc_candidate_rows(
    dataframe: pd.DataFrame,
    *,
    source: str,
    geometry_column: str | None,
) -> list[dict[str, Any]]:
    records = []
    for row_position, (_, row) in enumerate(dataframe.iterrows()):
        attributes = row.drop(labels=[geometry_column], errors="ignore")
        if not row_contains_mhc(attributes):
            continue
        record = {"source": source, "row_position": row_position}
        record.update(
            {
                str(column): python_scalar(value)
                for column, value in attributes.items()
            }
        )
        records.append(record)
    return records


def geometry_summary(gdf: gpd.GeoDataFrame) -> dict[str, Any]:
    geometry = gdf.geometry
    nonnull = geometry[~geometry.isna()]
    return {
        "crs": str(gdf.crs) if gdf.crs is not None else None,
        "epsg": gdf.crs.to_epsg() if gdf.crs is not None else None,
        "is_projected": (
            bool(gdf.crs.is_projected) if gdf.crs is not None else None
        ),
        "bounds": (
            [float(value) for value in gdf.total_bounds]
            if len(nonnull)
            else None
        ),
        "geometry_type_counts": {
            str(key): int(value)
            for key, value in geometry.geom_type.value_counts(dropna=False).items()
        },
        "null_geometry_count": int(geometry.isna().sum()),
        "empty_geometry_count": int(nonnull.is_empty.sum()) if len(nonnull) else 0,
        "invalid_geometry_count": (
            int((~nonnull.is_valid).sum()) if len(nonnull) else 0
        ),
    }


def inspect_lidar_csv(
    path: Path,
    *,
    max_sample_values: int,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    encoding = detect_encoding(path)
    delimiter = detect_delimiter(path, encoding)
    dataframe = pd.read_csv(
        path,
        sep=delimiter,
        encoding=encoding,
        dtype="string",
        keep_default_na=True,
        low_memory=False,
    )
    dataframe.columns = [normalize_text(column) for column in dataframe.columns]
    profiles = column_profiles(
        dataframe,
        geometry_column=None,
        max_sample_values=max_sample_values,
    )
    urls = extract_catalog_urls(
        dataframe,
        source="lidar_csv",
        geometry_column=None,
    )
    candidates = extract_mhc_candidate_rows(
        dataframe,
        source="lidar_csv",
        geometry_column=None,
    )
    report = {
        "path": str(path),
        "encoding": encoding,
        "delimiter": delimiter,
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "columns": [str(column) for column in dataframe.columns],
        "column_profiles": profiles,
        "url_count": len(urls),
        "mhc_candidate_row_count": len(candidates),
    }
    return report, dataframe, urls, candidates


def inspect_lidar_geojson(
    path: Path,
    *,
    max_sample_values: int,
) -> tuple[dict[str, Any], gpd.GeoDataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    gdf = gpd.read_file(path)
    geometry_column = gdf.geometry.name
    profiles = column_profiles(
        gdf,
        geometry_column=geometry_column,
        max_sample_values=max_sample_values,
    )
    urls = extract_catalog_urls(
        gdf,
        source="lidar_geojson",
        geometry_column=geometry_column,
    )
    candidates = extract_mhc_candidate_rows(
        gdf,
        source="lidar_geojson",
        geometry_column=geometry_column,
    )
    report = {
        "path": str(path),
        "row_count": int(len(gdf)),
        "column_count": int(len(gdf.columns)),
        "columns": [str(column) for column in gdf.columns],
        "column_profiles": profiles,
        "url_count": len(urls),
        "mhc_candidate_row_count": len(candidates),
        "geometry": geometry_summary(gdf),
    }
    return report, gdf, urls, candidates


def inspect_gdb(
    path: Path,
    *,
    sample_rows: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    layer_array = pyogrio.list_layers(path)
    inventory = []
    errors = []

    for layer_name_raw, declared_geometry_type in layer_array:
        layer_name = str(layer_name_raw)
        try:
            info = pyogrio.read_info(path, layer=layer_name)
            sample = pyogrio.read_dataframe(
                path,
                layer=layer_name,
                max_features=sample_rows,
            )
            geometry_column = (
                sample.geometry.name
                if isinstance(sample, gpd.GeoDataFrame)
                else None
            )
            attributes = sample.drop(
                columns=[geometry_column],
                errors="ignore",
            )
            sample_records = [
                {
                    str(key): python_scalar(value)
                    for key, value in record.items()
                }
                for record in attributes.to_dict(orient="records")
            ]
            fields = [str(field) for field in info.get("fields", [])]
            candidate = bool(
                CANOPY_PATTERN.search(normalize_search_text(layer_name))
                or any(
                    CANOPY_PATTERN.search(normalize_search_text(field))
                    or normalize_search_text(field) in {
                        "gridcode",
                        "height",
                        "hauteur",
                    }
                    for field in fields
                )
            )
            inventory.append(
                {
                    "layer_name": layer_name,
                    "declared_geometry_type": python_scalar(
                        declared_geometry_type
                    ),
                    "geometry_type": python_scalar(info.get("geometry_type")),
                    "feature_count": python_scalar(info.get("features")),
                    "crs": python_scalar(info.get("crs")),
                    "bounds_json": json.dumps(
                        json_safe(info.get("total_bounds")),
                        ensure_ascii=False,
                    ),
                    "field_count": len(fields),
                    "fields_json": json.dumps(fields, ensure_ascii=False),
                    "candidate_canopy_layer": candidate,
                    "sample_rows_json": json.dumps(
                        json_safe(sample_records),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    "inspection_error": "",
                }
            )
        except Exception as error:
            errors.append(f"{layer_name}: {type(error).__name__}: {error}")
            inventory.append(
                {
                    "layer_name": layer_name,
                    "declared_geometry_type": python_scalar(
                        declared_geometry_type
                    ),
                    "geometry_type": None,
                    "feature_count": None,
                    "crs": None,
                    "bounds_json": "",
                    "field_count": None,
                    "fields_json": "",
                    "candidate_canopy_layer": bool(
                        CANOPY_PATTERN.search(normalize_search_text(layer_name))
                    ),
                    "sample_rows_json": "",
                    "inspection_error": f"{type(error).__name__}: {error}",
                }
            )

    candidate_layers = [
        row["layer_name"]
        for row in inventory
        if row["candidate_canopy_layer"]
    ]
    report = {
        "path": str(path),
        "layer_count": len(inventory),
        "candidate_canopy_layers": candidate_layers,
        "candidate_canopy_layer_count": len(candidate_layers),
        "layer_inspection_errors": errors,
    }
    return report, inventory


def detect_years(series: pd.Series) -> list[int]:
    years = set()
    for value in series.dropna():
        for match in re.findall(r"\b(?:19|20)\d{2}\b", normalize_text(value)):
            year = int(match)
            if 1900 <= year <= 2100:
                years.add(year)
    return sorted(years)


def inspect_metadata(
    path: Path,
    *,
    max_sample_values: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gdf = gpd.read_file(path)
    geometry_column = gdf.geometry.name
    inventory = []
    year_fields = []
    leaf_fields = []

    for column in gdf.columns:
        if column == geometry_column:
            continue
        series = gdf[column]
        normalized_name = normalize_search_text(column)
        years = detect_years(series)
        if YEAR_FIELD_PATTERN.search(normalized_name) or years:
            year_fields.append(str(column))
        if LEAF_FIELD_PATTERN.search(normalized_name):
            leaf_fields.append(str(column))
        inventory.append(
            {
                "field": str(column),
                "dtype": str(series.dtype),
                "missing_count": int(series.isna().sum()),
                "unique_count": int(series.nunique(dropna=True)),
                "detected_years_json": json.dumps(years),
                "sample_values_json": json.dumps(
                    json_safe(
                        sample_unique_values(series, max_sample_values)
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )

    report = {
        "path": str(path),
        "row_count": int(len(gdf)),
        "column_count": int(len(gdf.columns)),
        "columns": [str(column) for column in gdf.columns],
        "candidate_year_fields": year_fields,
        "candidate_leaf_state_fields": leaf_fields,
        "geometry": geometry_summary(gdf),
    }
    return report, inventory


def crosscheck_catalogues(
    csv_dataframe: pd.DataFrame,
    geojson: gpd.GeoDataFrame,
) -> dict[str, Any]:
    geo_columns = {
        str(column)
        for column in geojson.columns
        if column != geojson.geometry.name
    }
    csv_columns = {str(column) for column in csv_dataframe.columns}
    common_columns = sorted(csv_columns.intersection(geo_columns))
    return {
        "csv_row_count": int(len(csv_dataframe)),
        "geojson_row_count": int(len(geojson)),
        "row_counts_match": len(csv_dataframe) == len(geojson),
        "common_attribute_columns": common_columns,
    }


def add_issue(
    issues: list[dict[str, Any]],
    code: str,
    severity: str,
    message: str,
    **details: Any,
) -> None:
    issues.append(
        {
            "code": code,
            "severity": severity,
            "message": message,
            "details": json_safe(details),
        }
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fields = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fields.append(field)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: "" if value is None else value
                    for key, value in row.items()
                }
            )


def main() -> int:
    args = parse_arguments()
    required = {
        "lidar_csv": args.lidar_csv,
        "lidar_geojson": args.lidar_geojson,
        "inspq_gdb": args.inspq_gdb,
        "inspq_metadata": args.inspq_metadata,
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required canopy inputs:\n" + "\n".join(missing)
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    lidar_csv, csv_dataframe, csv_urls, csv_candidates = inspect_lidar_csv(
        args.lidar_csv,
        max_sample_values=args.max_sample_values,
    )
    lidar_geojson, geojson, geo_urls, geo_candidates = inspect_lidar_geojson(
        args.lidar_geojson,
        max_sample_values=args.max_sample_values,
    )
    gdb_report, gdb_inventory = inspect_gdb(
        args.inspq_gdb,
        sample_rows=args.sample_rows,
    )
    metadata_report, metadata_inventory = inspect_metadata(
        args.inspq_metadata,
        max_sample_values=args.max_sample_values,
    )

    report = {
        "report_schema_version": "1.0",
        "status": None,
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "generated_at": datetime.now().astimezone().isoformat(),
            "python_version": sys.version,
            "geopandas_version": gpd.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "pyogrio_version": pyogrio.__version__,
        },
        "inputs": {
            "lidar_csv": file_record(args.lidar_csv),
            "lidar_geojson": file_record(args.lidar_geojson),
            "lidar_guide": file_record(args.lidar_guide),
            "inspq_gdb": directory_record(args.inspq_gdb),
            "inspq_metadata": shapefile_bundle_record(args.inspq_metadata),
        },
        "lidar_csv": lidar_csv,
        "lidar_geojson": lidar_geojson,
        "lidar_catalog_crosscheck": crosscheck_catalogues(
            csv_dataframe,
            geojson,
        ),
        "inspq_montreal_gdb": gdb_report,
        "inspq_production_metadata": metadata_report,
        "issues": [],
    }

    issues = report["issues"]
    if lidar_csv["row_count"] == 0:
        add_issue(issues, "LIDAR_CSV_EMPTY", "error", "URL_Lidar.csv is empty.")
    if lidar_csv["url_count"] == 0:
        add_issue(
            issues,
            "LIDAR_CSV_NO_URLS",
            "error",
            "No download URL was detected in URL_Lidar.csv.",
        )
    if lidar_csv["mhc_candidate_row_count"] == 0:
        add_issue(
            issues,
            "LIDAR_CSV_NO_MHC_CANDIDATE",
            "warning",
            "No MHC candidate was detected in URL_Lidar.csv.",
        )

    geo_geometry = lidar_geojson["geometry"]
    if lidar_geojson["row_count"] == 0:
        add_issue(
            issues,
            "LIDAR_GEOJSON_EMPTY",
            "error",
            "URL_Lidar.geojson is empty.",
        )
    if geo_geometry["crs"] is None:
        add_issue(
            issues,
            "LIDAR_GEOJSON_MISSING_CRS",
            "error",
            "URL_Lidar.geojson has no declared CRS.",
        )
    if geo_geometry["null_geometry_count"]:
        add_issue(
            issues,
            "LIDAR_GEOJSON_NULL_GEOMETRIES",
            "error",
            "URL_Lidar.geojson contains null geometries.",
            count=geo_geometry["null_geometry_count"],
        )
    if geo_geometry["invalid_geometry_count"]:
        add_issue(
            issues,
            "LIDAR_GEOJSON_INVALID_GEOMETRIES",
            "warning",
            "URL_Lidar.geojson contains invalid geometries.",
            count=geo_geometry["invalid_geometry_count"],
        )

    crosscheck = report["lidar_catalog_crosscheck"]
    if not crosscheck["row_counts_match"]:
        add_issue(
            issues,
            "LIDAR_CATALOG_ROW_COUNT_MISMATCH",
            "warning",
            "The CSV and GeoJSON catalogue row counts differ.",
            csv_rows=crosscheck["csv_row_count"],
            geojson_rows=crosscheck["geojson_row_count"],
        )

    if gdb_report["layer_count"] == 0:
        add_issue(
            issues,
            "INSPQ_GDB_NO_LAYERS",
            "error",
            "Canop_Montreal.gdb contains no readable layers.",
        )
    if gdb_report["candidate_canopy_layer_count"] == 0:
        add_issue(
            issues,
            "INSPQ_GDB_NO_CANOPY_CANDIDATE",
            "warning",
            "No probable canopy layer was identified in the FileGDB.",
        )
    if gdb_report["layer_inspection_errors"]:
        add_issue(
            issues,
            "INSPQ_GDB_LAYER_ERRORS",
            "warning",
            "One or more FileGDB layers could not be inspected.",
            errors=gdb_report["layer_inspection_errors"],
        )

    metadata_geometry = metadata_report["geometry"]
    if metadata_report["row_count"] == 0:
        add_issue(
            issues,
            "INSPQ_METADATA_EMPTY",
            "error",
            "MetadonneesProduction.shp is empty.",
        )
    if metadata_geometry["crs"] is None:
        add_issue(
            issues,
            "INSPQ_METADATA_MISSING_CRS",
            "error",
            "MetadonneesProduction.shp has no declared CRS.",
        )
    if not metadata_report["candidate_year_fields"]:
        add_issue(
            issues,
            "INSPQ_METADATA_NO_YEAR_FIELD",
            "warning",
            "No likely acquisition-year field was detected automatically.",
        )
    if not report["inputs"]["lidar_guide"]["exists"]:
        add_issue(
            issues,
            "LIDAR_GUIDE_NOT_FOUND",
            "info",
            "The optional interpretation guide was not found.",
            path=str(args.lidar_guide),
        )

    severity_counts = Counter(item["severity"] for item in issues)
    if severity_counts["error"]:
        status = "FAIL"
        next_step_allowed = False
    elif severity_counts["warning"]:
        status = "PASS_WITH_WARNINGS"
        next_step_allowed = True
    else:
        status = "PASS"
        next_step_allowed = True

    report["status"] = status
    report["issue_counts"] = dict(severity_counts)
    report["next_step_allowed"] = next_step_allowed
    report["recommended_next_step"] = (
        "Review lidar_catalog_urls.csv, lidar_mhc_candidate_rows.csv, and "
        "inspq_gdb_layer_inventory.csv. Then build Stage 2 to select the MHC "
        "map sheets intersecting the Québec 2021 census-tract spatial frame."
        if next_step_allowed
        else "Resolve error-severity inspection findings before Stage 2."
    )

    write_csv(
        args.output_dir / "lidar_catalog_urls.csv",
        [*csv_urls, *geo_urls],
    )
    write_csv(
        args.output_dir / "lidar_mhc_candidate_rows.csv",
        [*csv_candidates, *geo_candidates],
    )
    write_csv(
        args.output_dir / "inspq_gdb_layer_inventory.csv",
        gdb_inventory,
    )
    write_csv(
        args.output_dir / "inspq_metadata_field_inventory.csv",
        metadata_inventory,
    )

    report_path = args.output_dir / "canopy_input_inspection.json"
    report_path.write_text(
        json.dumps(
            json_safe(report),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Canopy input inspection status: {status}")
    print(f"Authoritative report: {report_path}")
    print(f"LiDAR URL inventory: {args.output_dir / 'lidar_catalog_urls.csv'}")
    print(f"MHC candidates: {args.output_dir / 'lidar_mhc_candidate_rows.csv'}")
    print(f"INSPQ layers: {args.output_dir / 'inspq_gdb_layer_inventory.csv'}")

    return 1 if status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
