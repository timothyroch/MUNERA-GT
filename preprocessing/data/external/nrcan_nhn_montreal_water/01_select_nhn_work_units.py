#!/usr/bin/env python3
"""Select National Hydro Network work units intersecting Montréal's LiDAR domain.

The script reconstructs the exact Stage 4 hydrological study domain from the
canonical 540 census-tract universe and the buffer recorded in
``hydrologic_dem_build_audit.json``. It then intersects that domain with the
official NHN work-unit index and writes a deterministic selection plus an FGDB
download manifest.

The script does not download NHN data packages. It inspects the official
English FGDB directory and resolves exactly one official archive for every
selected work unit. Resolution fails closed: the script never fabricates a
package filename or download URL.

Outputs
-------
selected_nhn_work_units.csv
    One row per selected work unit with overlap diagnostics.

selected_nhn_work_units_wgs84.geojson
    Selected work-unit polygons in EPSG:4326 for visual inspection.

nhn_fgdb_download_manifest.csv
    Exact official FGDB archive URLs. Unresolved or ambiguous units are
    recorded without a fabricated URL and make the default run fail.

nhn_work_unit_selection_audit.json
    Input hashes, schema inference, spatial validation, package resolution, and
    output hashes.

nhn_work_unit_selection_report.md
    Human-readable summary of the selection.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import platform
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    from pyproj import CRS
    from shapely.geometry import mapping
    from shapely.ops import unary_union
except ImportError as error:
    raise SystemExit(
        "Missing dependency. Install geopandas, numpy, pandas, pyarrow, "
        "pyproj, and shapely before running this script."
    ) from error

try:
    from shapely import make_valid as shapely_make_valid
except ImportError:
    shapely_make_valid = None


SCRIPT_NAME = "01_select_nhn_work_units.py"
SCRIPT_VERSION = "1.1.0"

DATASET_ROOT = Path("data/external/nrcan_nhn_montreal_water")
DEFAULT_INDEX_PATH = (
    DATASET_ROOT
    / "raw"
    / "work_unit_index"
    / "NHN_INDEX_WORKUNIT_LIMIT_2"
    / "NHN_INDEX_22_INDEX_WORKUNIT_LIMIT_2.shp"
)
DEFAULT_STAGE4_AUDIT = Path(
    "data/external/quebec_lidar_montreal_terrain/"
    "outputs/lidar_hydrology/hydrologic_dem_build_audit.json"
)
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "output" / "work_unit_selection"

DEFAULT_EXPECTED_ZONE_COUNT = 540
DEFAULT_MINIMUM_INTERSECTION_AREA_M2 = 1.0
DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_DIRECTORY_PAGES = 150
DEFAULT_MAX_DIRECTORY_DEPTH = 3
DEFAULT_FGDB_DIRECTORY_URL = (
    "https://ftp.maps.canada.ca/pub/nrcan_rncan/"
    "vector/geobase_nhn_rhn/gdb_en/"
)

SELECTED_CSV = "selected_nhn_work_units.csv"
SELECTED_GEOJSON = "selected_nhn_work_units_wgs84.geojson"
DOWNLOAD_MANIFEST_CSV = "nhn_fgdb_download_manifest.csv"
AUDIT_JSON = "nhn_work_unit_selection_audit.json"
REPORT_MD = "nhn_work_unit_selection_report.md"

EXACT_ID_COLUMN_CANDIDATES = (
    "work_unit_id",
    "workunit_id",
    "workunitid",
    "work_unit",
    "workunit",
    "wscssda",
    "wsc_ssda",
    "subsubdrain",
    "subsub_drain",
    "subsubdrainage",
    "drainageid",
    "drainage_id",
    "unit_id",
    "unitid",
    "identifier",
    "nhn_id",
    "nhnid",
)

ID_COLUMN_NAME_HINTS = (
    "work",
    "unit",
    "wsc",
    "ssda",
    "drain",
    "hydro",
    "nhn",
    "id",
    "code",
)

NON_ID_COLUMN_HINTS = (
    "area",
    "shape",
    "length",
    "perimeter",
    "name",
    "nom",
    "province",
    "prov",
    "date",
    "version",
    "url",
    "path",
    "file",
    "geometry",
)

URL_COLUMN_HINTS = ("url", "download", "href", "link", "lien")
FILENAME_COLUMN_HINTS = ("file", "filename", "package", "archive", "zip")


class WorkUnitSelectionError(RuntimeError):
    """Raised when the NHN work-unit selection contract cannot be satisfied."""


class LinkParser(HTMLParser):
    """Collect href attributes from a simple directory-listing page."""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag.casefold() != "a":
            return
        for key, value in attrs:
            if key.casefold() == "href" and value:
                self.hrefs.append(html.unescape(value))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select official NHN work units intersecting the exact buffered "
            "Montréal LiDAR hydrology domain."
        )
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"NHN work-unit index Shapefile. Default: {DEFAULT_INDEX_PATH}",
    )
    parser.add_argument(
        "--stage4-audit",
        type=Path,
        default=DEFAULT_STAGE4_AUDIT,
        help=f"Stage 4 hydrological DEM audit. Default: {DEFAULT_STAGE4_AUDIT}",
    )
    parser.add_argument(
        "--benchmark-path",
        type=Path,
        default=None,
        help=(
            "Optional canonical benchmark table override. By default, read "
            "the path from the Stage 4 audit."
        ),
    )
    parser.add_argument(
        "--geometry-path",
        type=Path,
        default=None,
        help=(
            "Optional canonical tract geometry override. By default, read the "
            "path from the Stage 4 audit."
        ),
    )
    parser.add_argument(
        "--benchmark-id-column",
        default=None,
        help=(
            "Optional benchmark identifier-column override. By default, read "
            "it from the Stage 4 audit."
        ),
    )
    parser.add_argument(
        "--geometry-id-column",
        default=None,
        help=(
            "Optional geometry identifier-column override. By default, read "
            "it from the Stage 4 audit."
        ),
    )
    parser.add_argument(
        "--buffer-m",
        type=float,
        default=None,
        help=(
            "Optional domain-buffer override. By default, use the Stage 4 "
            "audit parameter."
        ),
    )
    parser.add_argument(
        "--expected-zone-count",
        type=int,
        default=DEFAULT_EXPECTED_ZONE_COUNT,
        help=f"Expected benchmark zone count. Default: {DEFAULT_EXPECTED_ZONE_COUNT}",
    )
    parser.add_argument(
        "--work-unit-id-column",
        default=None,
        help=(
            "Explicit NHN work-unit identifier column. Omit to use strict "
            "schema inference."
        ),
    )
    parser.add_argument(
        "--minimum-intersection-area-m2",
        type=float,
        default=DEFAULT_MINIMUM_INTERSECTION_AREA_M2,
        help=(
            "Minimum positive overlap area needed to select a work unit. "
            f"Default: {DEFAULT_MINIMUM_INTERSECTION_AREA_M2}"
        ),
    )
    parser.add_argument(
        "--fgdb-directory-url",
        default=DEFAULT_FGDB_DIRECTORY_URL,
        help=(
            "Official English NHN FGDB directory used for exact package "
            f"resolution. Default: {DEFAULT_FGDB_DIRECTORY_URL}"
        ),
    )
    parser.add_argument(
        "--allow-unresolved-packages",
        action="store_true",
        help=(
            "Write spatial-selection outputs even when an exact official FGDB "
            "archive cannot be resolved. The default is fail-closed."
        ),
    )
    parser.add_argument(
        "--skip-directory-resolution",
        action="store_true",
        help=(
            "Do not inspect the online FGDB directory. Package rows will remain "
            "unresolved and the default run will fail closed."
        ),
    )
    parser.add_argument(
        "--http-timeout-seconds",
        type=float,
        default=DEFAULT_HTTP_TIMEOUT_SECONDS,
        help=f"HTTP timeout. Default: {DEFAULT_HTTP_TIMEOUT_SECONDS}",
    )
    parser.add_argument(
        "--max-directory-pages",
        type=int,
        default=DEFAULT_MAX_DIRECTORY_PAGES,
        help=(
            "Maximum number of directory-listing pages fetched while resolving "
            f"packages. Default: {DEFAULT_MAX_DIRECTORY_PAGES}"
        ),
    )
    parser.add_argument(
        "--max-directory-depth",
        type=int,
        default=DEFAULT_MAX_DIRECTORY_DEPTH,
        help=(
            "Maximum recursive directory depth during package resolution. "
            f"Default: {DEFAULT_MAX_DIRECTORY_DEPTH}"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--user-agent",
        default=(
            "VILLE_AI-NHN-work-unit-selector/"
            f"{SCRIPT_VERSION} (+research data acquisition)"
        ),
        help="HTTP User-Agent used for optional directory inspection.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing outputs.",
    )
    return parser.parse_args()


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


def ensure_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")


def load_json(path: Path) -> dict[str, Any]:
    ensure_file(path, "JSON input")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise WorkUnitSelectionError(f"Expected a JSON object: {path}")
    return value


def nested(mapping_value: Mapping[str, Any], *keys: str) -> Any:
    current: Any = mapping_value
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            raise WorkUnitSelectionError(
                "Missing Stage 4 audit key: " + ".".join(keys)
            )
        current = current[key]
    return current


def prepare_outputs(output_dir: Path, overwrite: bool) -> dict[str, Path]:
    outputs = {
        "selected_csv": output_dir / SELECTED_CSV,
        "selected_geojson": output_dir / SELECTED_GEOJSON,
        "manifest_csv": output_dir / DOWNLOAD_MANIFEST_CSV,
        "audit": output_dir / AUDIT_JSON,
        "report": output_dir / REPORT_MD,
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Selection outputs already exist. Re-run with --overwrite:\n- "
            + "\n- ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return outputs


def make_valid_geometry(geometry: Any) -> Any:
    if geometry is None or geometry.is_empty:
        return geometry
    if geometry.is_valid:
        return geometry
    if shapely_make_valid is not None:
        return shapely_make_valid(geometry)
    return geometry.buffer(0)


def read_tabular(path: Path) -> pd.DataFrame:
    suffix = path.suffix.casefold()
    if suffix in {".parquet", ".geoparquet"}:
        return pd.read_parquet(path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise WorkUnitSelectionError(
        f"Unsupported benchmark-table format: {path}"
    )


def read_geospatial(path: Path) -> gpd.GeoDataFrame:
    suffix = path.suffix.casefold()
    if suffix in {".parquet", ".geoparquet"}:
        return gpd.read_parquet(path)
    return gpd.read_file(path)


def canonical_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalized_code(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", canonical_text(value).upper())


def infer_id_column(
    frame: pd.DataFrame,
    explicit_column: str | None,
) -> tuple[str, dict[str, Any]]:
    non_geometry_columns = [
        column
        for column in frame.columns
        if column != getattr(frame, "geometry", pd.Series()).name
    ]

    if explicit_column is not None:
        if explicit_column not in frame.columns:
            raise WorkUnitSelectionError(
                f"--work-unit-id-column={explicit_column!r} is absent. "
                f"Available columns: {list(frame.columns)}"
            )
        diagnostics = score_id_column(frame, explicit_column)
        if diagnostics["nonempty_count"] == 0:
            raise WorkUnitSelectionError(
                f"Explicit identifier column {explicit_column!r} is empty."
            )
        return explicit_column, {
            "method": "explicit",
            "selected_column": explicit_column,
            "candidate_scores": [diagnostics],
        }

    normalized_names = {
        re.sub(r"[^a-z0-9]", "", column.casefold()): column
        for column in non_geometry_columns
    }
    for candidate in EXACT_ID_COLUMN_CANDIDATES:
        normalized_candidate = re.sub(r"[^a-z0-9]", "", candidate.casefold())
        if normalized_candidate in normalized_names:
            column = normalized_names[normalized_candidate]
            diagnostics = score_id_column(frame, column)
            if (
                diagnostics["nonempty_count"] > 0
                and diagnostics["uniqueness_fraction_nonempty"] >= 0.95
                and diagnostics["identifier_like_fraction_nonempty"] >= 0.80
            ):
                return column, {
                    "method": "exact_name_and_value_contract",
                    "selected_column": column,
                    "candidate_scores": [diagnostics],
                }

    scored = [
        score_id_column(frame, column)
        for column in non_geometry_columns
    ]
    scored.sort(
        key=lambda item: (
            item["score"],
            item["identifier_like_fraction_nonempty"],
            item["uniqueness_fraction_nonempty"],
        ),
        reverse=True,
    )
    viable = [
        item
        for item in scored
        if item["nonempty_count"] > 0
        and item["uniqueness_fraction_nonempty"] >= 0.95
        and item["identifier_like_fraction_nonempty"] >= 0.80
        and item["score"] >= 70.0
    ]

    if not viable:
        raise WorkUnitSelectionError(
            "Could not identify a high-confidence work-unit ID column. "
            "Re-run with --work-unit-id-column. Candidate diagnostics: "
            + json.dumps(json_safe(scored[:10]), ensure_ascii=False)
        )

    if len(viable) > 1:
        score_gap = viable[0]["score"] - viable[1]["score"]
        if score_gap < 15.0:
            raise WorkUnitSelectionError(
                "Work-unit ID inference is ambiguous. Re-run with "
                "--work-unit-id-column. Leading candidates: "
                + json.dumps(json_safe(viable[:5]), ensure_ascii=False)
            )

    return viable[0]["column"], {
        "method": "strict_scored_inference",
        "selected_column": viable[0]["column"],
        "candidate_scores": scored[:10],
    }


def score_id_column(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    values = frame[column].map(canonical_text)
    nonempty = values[values != ""]
    nonempty_count = len(nonempty)
    if nonempty_count == 0:
        return {
            "column": column,
            "score": -1000.0,
            "nonempty_count": 0,
            "unique_nonempty_count": 0,
            "uniqueness_fraction_nonempty": 0.0,
            "identifier_like_fraction_nonempty": 0.0,
            "short_code_fraction_nonempty": 0.0,
            "name_hint_score": 0.0,
            "penalty_score": 0.0,
            "sample_values": [],
        }

    normalized = nonempty.map(normalized_code)
    identifier_like = normalized.str.fullmatch(r"[0-9A-Z]{2,16}", na=False)
    short_code = normalized.str.fullmatch(
        r"(?:[0-9]{2}[0-9A-Z]{2,10}|[0-9A-Z]{4,12})",
        na=False,
    )
    uniqueness = nonempty.nunique(dropna=True) / nonempty_count
    identifier_fraction = float(identifier_like.mean())
    short_fraction = float(short_code.mean())

    name = column.casefold()
    normalized_name = re.sub(r"[^a-z0-9]", "", name)
    exact_bonus = 50.0 if any(
        normalized_name
        == re.sub(r"[^a-z0-9]", "", candidate.casefold())
        for candidate in EXACT_ID_COLUMN_CANDIDATES
    ) else 0.0
    hint_score = sum(
        8.0 for hint in ID_COLUMN_NAME_HINTS if hint in name
    )
    penalty = sum(
        15.0 for hint in NON_ID_COLUMN_HINTS if hint in name
    )

    score = (
        exact_bonus
        + hint_score
        + 35.0 * uniqueness
        + 35.0 * identifier_fraction
        + 20.0 * short_fraction
        - penalty
    )
    return {
        "column": column,
        "score": float(score),
        "nonempty_count": int(nonempty_count),
        "unique_nonempty_count": int(nonempty.nunique(dropna=True)),
        "uniqueness_fraction_nonempty": float(uniqueness),
        "identifier_like_fraction_nonempty": identifier_fraction,
        "short_code_fraction_nonempty": short_fraction,
        "name_hint_score": float(hint_score + exact_bonus),
        "penalty_score": float(penalty),
        "sample_values": nonempty.head(10).tolist(),
    }


def infer_auxiliary_columns(
    frame: pd.DataFrame,
) -> dict[str, list[str]]:
    result = {"url_columns": [], "filename_columns": []}
    for column in frame.columns:
        if column == frame.geometry.name:
            continue
        name = column.casefold()
        if any(hint in name for hint in URL_COLUMN_HINTS):
            result["url_columns"].append(column)
        if any(hint in name for hint in FILENAME_COLUMN_HINTS):
            result["filename_columns"].append(column)
    return result


def load_domain_contract(
    *,
    audit: Mapping[str, Any],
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
                    audit,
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
                    audit,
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
                audit,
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
                audit,
                "inputs",
                "benchmark_and_geometries",
                "geometry_id_column",
            )
        )
    )
    buffer_m = (
        float(buffer_override)
        if buffer_override is not None
        else float(nested(audit, "parameters", "buffer_m"))
    )
    routing_crs_wkt = str(
        nested(audit, "grid", "crs_wkt")
    )

    ensure_file(benchmark_path, "Canonical benchmark table")
    ensure_file(geometry_path, "Canonical tract geometry layer")

    benchmark = read_tabular(benchmark_path)
    if benchmark_id_column not in benchmark.columns:
        raise WorkUnitSelectionError(
            f"Benchmark ID column {benchmark_id_column!r} is absent."
        )

    benchmark_ids = benchmark[benchmark_id_column].map(canonical_text)
    if (benchmark_ids == "").any():
        raise WorkUnitSelectionError("Benchmark contains empty zone IDs.")
    if benchmark_ids.duplicated().any():
        duplicates = benchmark_ids[benchmark_ids.duplicated()].unique()[:10]
        raise WorkUnitSelectionError(
            f"Benchmark zone IDs are duplicated: {list(duplicates)}"
        )
    if len(benchmark_ids) != expected_zone_count:
        raise WorkUnitSelectionError(
            f"Expected {expected_zone_count} benchmark zones, found "
            f"{len(benchmark_ids)}."
        )

    geometries = read_geospatial(geometry_path)
    if geometries.crs is None:
        raise WorkUnitSelectionError(
            f"Tract geometry layer has no CRS: {geometry_path}"
        )
    if geometry_id_column not in geometries.columns:
        raise WorkUnitSelectionError(
            f"Geometry ID column {geometry_id_column!r} is absent."
        )

    geometries = geometries.copy()
    geometries["_canonical_zone_id"] = geometries[
        geometry_id_column
    ].map(canonical_text)
    geometries = geometries.loc[
        geometries["_canonical_zone_id"].isin(set(benchmark_ids))
    ].copy()

    if len(geometries) != expected_zone_count:
        found = set(geometries["_canonical_zone_id"])
        missing = sorted(set(benchmark_ids) - found)
        duplicates = geometries.loc[
            geometries["_canonical_zone_id"].duplicated(keep=False),
            "_canonical_zone_id",
        ].unique()
        raise WorkUnitSelectionError(
            f"Expected {expected_zone_count} matched tract geometries, found "
            f"{len(geometries)}. Missing sample={missing[:10]}, "
            f"duplicate sample={list(duplicates[:10])}."
        )

    geometries.geometry = geometries.geometry.map(make_valid_geometry)
    invalid = (
        geometries.geometry.isna()
        | geometries.geometry.is_empty
        | ~geometries.geometry.is_valid
    )
    if invalid.any():
        raise WorkUnitSelectionError(
            f"{int(invalid.sum())} tract geometries remain invalid."
        )

    geometries_routing = geometries.to_crs(routing_crs_wkt)
    union_geometry = make_valid_geometry(
        unary_union(list(geometries_routing.geometry))
    )
    if union_geometry is None or union_geometry.is_empty:
        raise WorkUnitSelectionError("Tract-union geometry is empty.")

    domain_geometry = make_valid_geometry(union_geometry.buffer(buffer_m))
    if domain_geometry is None or domain_geometry.is_empty:
        raise WorkUnitSelectionError("Buffered domain geometry is empty.")

    domain = gpd.GeoDataFrame(
        [{"domain_name": "montreal_lidar_hydrology_domain"}],
        geometry=[domain_geometry],
        crs=routing_crs_wkt,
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
        "matched_geometry_count": len(geometries),
        "geometry_source_crs": geometries.crs.to_wkt(),
        "routing_crs_wkt": routing_crs_wkt,
        "buffer_m": buffer_m,
        "unbuffered_union_area_m2": float(union_geometry.area),
        "buffered_domain_area_m2": float(domain_geometry.area),
        "buffered_domain_bounds": tuple(domain_geometry.bounds),
    }
    return domain, contract


def select_work_units(
    *,
    index_path: Path,
    domain: gpd.GeoDataFrame,
    id_column_override: str | None,
    minimum_intersection_area_m2: float,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    ensure_file(index_path, "NHN work-unit index")
    index = gpd.read_file(index_path)

    if index.empty:
        raise WorkUnitSelectionError(f"NHN index is empty: {index_path}")
    if index.crs is None:
        raise WorkUnitSelectionError(f"NHN index has no CRS: {index_path}")

    original_row_count = len(index)
    index = index.copy()
    index.geometry = index.geometry.map(make_valid_geometry)
    usable_mask = (
        index.geometry.notna()
        & ~index.geometry.is_empty
        & index.geometry.is_valid
    )
    invalid_count = int((~usable_mask).sum())
    index = index.loc[usable_mask].copy()
    if index.empty:
        raise WorkUnitSelectionError(
            "NHN index contains no usable geometries."
        )

    id_column, id_inference = infer_id_column(index, id_column_override)
    auxiliary_columns = infer_auxiliary_columns(index)

    index["_work_unit_id_raw"] = index[id_column].map(canonical_text)
    index["_work_unit_code"] = index["_work_unit_id_raw"].map(normalized_code)
    if (index["_work_unit_code"] == "").any():
        raise WorkUnitSelectionError(
            f"Selected ID column {id_column!r} contains empty identifiers."
        )
    if index["_work_unit_code"].duplicated().any():
        duplicate_codes = index.loc[
            index["_work_unit_code"].duplicated(keep=False),
            "_work_unit_code",
        ].unique()
        raise WorkUnitSelectionError(
            "Normalized work-unit identifiers are not unique. "
            f"Duplicate sample: {list(duplicate_codes[:20])}. "
            "Specify --work-unit-id-column if this is the wrong field."
        )

    routing_crs = domain.crs
    index_routing = index.to_crs(routing_crs)
    domain_geometry = domain.geometry.iloc[0]

    candidate_positions = list(
        index_routing.sindex.query(
            domain_geometry,
            predicate="intersects",
        )
    )
    candidate = index_routing.iloc[candidate_positions].copy()
    if candidate.empty:
        raise WorkUnitSelectionError(
            "No NHN work units intersect the buffered Montréal domain."
        )

    candidate["_intersection_area_m2"] = candidate.geometry.map(
        lambda geometry: float(geometry.intersection(domain_geometry).area)
    )
    candidate["_work_unit_area_m2"] = candidate.geometry.area.astype(float)
    candidate["_domain_overlap_fraction"] = (
        candidate["_intersection_area_m2"]
        / candidate["_work_unit_area_m2"]
    )
    candidate = candidate.loc[
        candidate["_intersection_area_m2"]
        >= minimum_intersection_area_m2
    ].copy()

    if candidate.empty:
        raise WorkUnitSelectionError(
            "NHN work units only touched the domain with less than the "
            "configured minimum positive overlap area."
        )

    domain_area = float(domain_geometry.area)
    intersection_union = unary_union(
        [
            geometry.intersection(domain_geometry)
            for geometry in candidate.geometry
        ]
    )
    covered_domain_area = float(intersection_union.area)
    uncovered_domain_area = max(0.0, domain_area - covered_domain_area)
    coverage_fraction = (
        covered_domain_area / domain_area if domain_area > 0 else 0.0
    )

    internal_columns = {
        "_work_unit_code",
        "_work_unit_id_raw",
        "_intersection_area_m2",
        "_work_unit_area_m2",
        "_domain_overlap_fraction",
    }
    source_attribute_columns = [
        column
        for column in candidate.columns
        if column != candidate.geometry.name
        and column not in internal_columns
    ]
    keep_columns = [
        "_work_unit_code",
        "_work_unit_id_raw",
        *source_attribute_columns,
        "_intersection_area_m2",
        "_work_unit_area_m2",
        "_domain_overlap_fraction",
        candidate.geometry.name,
    ]

    selected = candidate[keep_columns].copy()
    selected = selected.rename(
        columns={
            "_work_unit_code": "work_unit_code",
            "_work_unit_id_raw": "work_unit_id_raw",
            "_intersection_area_m2": "intersection_area_m2",
            "_work_unit_area_m2": "work_unit_area_m2",
            "_domain_overlap_fraction": "domain_overlap_fraction",
        }
    )
    selected["intersection_area_km2"] = (
        selected["intersection_area_m2"] / 1_000_000.0
    )
    selected["work_unit_area_km2"] = (
        selected["work_unit_area_m2"] / 1_000_000.0
    )
    selected = selected.sort_values(
        ["work_unit_code"],
        kind="stable",
    ).reset_index(drop=True)

    diagnostics = {
        "index_path": str(index_path),
        "index_component_files": shapefile_component_hashes(index_path),
        "source_crs_wkt": index.crs.to_wkt(),
        "routing_crs_wkt": CRS.from_user_input(routing_crs).to_wkt(),
        "original_row_count": original_row_count,
        "usable_geometry_count": len(index),
        "invalid_or_empty_geometry_count": invalid_count,
        "available_columns": list(index.columns),
        "identifier_column": id_column,
        "identifier_inference": id_inference,
        "auxiliary_columns": auxiliary_columns,
        "preserved_source_attribute_columns": source_attribute_columns,
        "minimum_intersection_area_m2": minimum_intersection_area_m2,
        "selected_work_unit_count": len(selected),
        "selected_work_unit_codes": selected["work_unit_code"].tolist(),
        "domain_area_m2": domain_area,
        "selected_union_coverage_area_m2": covered_domain_area,
        "uncovered_domain_area_m2": uncovered_domain_area,
        "domain_coverage_fraction": coverage_fraction,
    }
    return selected, diagnostics


def shapefile_component_hashes(shp_path: Path) -> list[dict[str, Any]]:
    stem = shp_path.with_suffix("")
    records: list[dict[str, Any]] = []
    for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        path = stem.with_suffix(suffix)
        if path.exists():
            records.append(
                {
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    if not records:
        raise WorkUnitSelectionError(
            f"No Shapefile components were found for {shp_path}"
        )
    return records


def fetch_links(
    url: str,
    *,
    timeout_seconds: float,
    user_agent: str,
) -> list[str]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        content_type = response.headers.get_content_type()
        payload = response.read()
        encoding = response.headers.get_content_charset() or "utf-8"

    if content_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
        raise WorkUnitSelectionError(
            f"Unexpected directory-listing content type {content_type!r} "
            f"from {url}"
        )
    parser = LinkParser()
    parser.feed(payload.decode(encoding, errors="replace"))
    return parser.hrefs


def directory_relevant(
    directory_url: str,
    selected_codes: Sequence[str],
    depth: int,
) -> bool:
    if depth == 0:
        return True

    parsed = urllib.parse.urlparse(directory_url)
    final_segment = urllib.parse.unquote(
        Path(parsed.path.rstrip("/")).name
    ).upper()
    normalized_segment = normalized_code(final_segment)
    if not normalized_segment:
        return True

    drainage_prefixes = {
        code[:2]
        for code in selected_codes
        if len(code) >= 2
    }
    if normalized_segment in drainage_prefixes:
        return True
    if any(
        normalized_segment.startswith(prefix)
        for prefix in drainage_prefixes
    ):
        return True

    generic_tokens = (
        "GDB",
        "FGDB",
        "EN",
        "DATA",
        "DOWNLOAD",
        "NHN",
        "RHN",
        "VECTOR",
    )
    return any(token in normalized_segment for token in generic_tokens)


def looks_like_directory_link(
    href: str,
    absolute_url: str,
) -> bool:
    if href in {"../", "..", "./", "."}:
        return False

    parsed = urllib.parse.urlparse(absolute_url)
    name = Path(parsed.path.rstrip("/")).name
    if not name:
        return False

    lower_name = name.casefold()
    known_file_suffixes = (
        ".zip",
        ".gpkg",
        ".gdb",
        ".7z",
        ".tar",
        ".gz",
        ".xml",
        ".json",
        ".csv",
        ".txt",
        ".pdf",
        ".html",
        ".htm",
    )
    return not lower_name.endswith(known_file_suffixes)


def crawl_package_directory(
    root_url: str,
    *,
    selected_codes: Sequence[str],
    timeout_seconds: float,
    user_agent: str,
    max_pages: int,
    max_depth: int,
) -> dict[str, Any]:
    normalized_root = root_url.rstrip("/") + "/"
    root_parsed = urllib.parse.urlparse(normalized_root)

    queue: deque[tuple[str, int]] = deque([(normalized_root, 0)])
    visited: set[str] = set()
    package_urls: set[str] = set()
    errors: list[dict[str, str]] = []

    while queue and len(visited) < max_pages:
        page_url, depth = queue.popleft()
        if page_url in visited:
            continue
        visited.add(page_url)

        try:
            hrefs = fetch_links(
                page_url,
                timeout_seconds=timeout_seconds,
                user_agent=user_agent,
            )
        except Exception as error:
            errors.append(
                {
                    "url": page_url,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            continue

        for href in hrefs:
            href = href.strip()
            if not href or href.startswith(
                ("#", "mailto:", "javascript:", "?")
            ):
                continue

            absolute = urllib.parse.urljoin(page_url, href)
            parsed = urllib.parse.urlparse(absolute)
            if parsed.scheme not in {"http", "https"}:
                continue
            if parsed.netloc != root_parsed.netloc:
                continue
            if not parsed.path.startswith(root_parsed.path):
                continue

            clean_url = urllib.parse.urlunparse(
                (
                    parsed.scheme,
                    parsed.netloc,
                    parsed.path,
                    "",
                    "",
                    "",
                )
            )
            lower_path = parsed.path.casefold()

            if lower_path.endswith(".zip"):
                package_urls.add(clean_url)
                continue

            if (
                depth < max_depth
                and clean_url.rstrip("/") != page_url.rstrip("/")
                and clean_url not in visited
                and looks_like_directory_link(href, clean_url)
                and directory_relevant(
                    clean_url,
                    selected_codes,
                    depth + 1,
                )
            ):
                queue.append((clean_url.rstrip("/") + "/", depth + 1))

    return {
        "root_url": normalized_root,
        "visited_page_count": len(visited),
        "visited_pages": sorted(visited),
        "package_url_count": len(package_urls),
        "package_urls": sorted(package_urls),
        "errors": errors,
        "max_pages_reached": bool(queue and len(visited) >= max_pages),
    }

def work_unit_aliases(selected_row: pd.Series) -> list[str]:
    preferred_columns = (
        "work_unit_code",
        "work_unit_id_raw",
        "DATASETNAM",
        "WSCSSDA",
        "FDA",
        "WSCSDA",
        "WSCMDA",
    )
    aliases: list[str] = []
    for column in preferred_columns:
        if column not in selected_row.index:
            continue
        value = normalized_code(selected_row[column])
        if len(value) >= 2 and value not in aliases:
            aliases.append(value)
    return aliases


def package_match_score(
    package_url: str,
    aliases: Sequence[str],
) -> tuple[float, dict[str, Any]]:
    filename = urllib.parse.unquote(
        Path(urllib.parse.urlparse(package_url).path).name
    )
    upper_filename = filename.upper()
    normalized_filename = normalized_code(filename)
    tokens = {
        normalized_code(token)
        for token in re.split(r"[^A-Za-z0-9]+", filename)
        if token
    }

    exact_token_aliases = [
        alias for alias in aliases if alias in tokens
    ]
    substring_aliases = [
        alias
        for alias in aliases
        if alias not in exact_token_aliases
        and len(alias) >= 4
        and alias in normalized_filename
    ]

    score = 0.0
    if exact_token_aliases:
        score += 200.0
        score += max(len(alias) for alias in exact_token_aliases)
    elif substring_aliases:
        score += 100.0
        score += max(len(alias) for alias in substring_aliases)
    else:
        return 0.0, {
            "filename": filename,
            "exact_token_aliases": [],
            "substring_aliases": [],
            "score": 0.0,
        }

    if "GDB" in upper_filename or "FGDB" in upper_filename:
        score += 30.0
    if upper_filename.endswith(".ZIP"):
        score += 20.0
    if "NHN" in upper_filename:
        score += 10.0
    if "RHN" in upper_filename:
        score += 5.0
    if "_EN" in upper_filename or "ENGLISH" in upper_filename:
        score += 2.0

    return score, {
        "filename": filename,
        "exact_token_aliases": exact_token_aliases,
        "substring_aliases": substring_aliases,
        "score": score,
    }


def source_hint_values(
    selected_row: pd.Series,
    columns: Iterable[str],
) -> list[str]:
    values: list[str] = []
    for column in columns:
        if column not in selected_row.index:
            continue
        value = canonical_text(selected_row[column])
        if value:
            values.append(value)
    return values


def build_download_manifest(
    selected: gpd.GeoDataFrame,
    *,
    auxiliary_columns: Mapping[str, Sequence[str]],
    directory_url: str,
    skip_directory_resolution: bool,
    timeout_seconds: float,
    user_agent: str,
    max_pages: int,
    max_depth: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    selected_codes = selected["work_unit_code"].astype(str).tolist()

    if skip_directory_resolution:
        crawl = {
            "skipped": True,
            "reason": "explicitly_skipped",
            "root_url": directory_url.rstrip("/") + "/",
            "visited_page_count": 0,
            "package_url_count": 0,
            "package_urls": [],
            "errors": [],
            "max_pages_reached": False,
        }
    else:
        crawl = crawl_package_directory(
            directory_url,
            selected_codes=selected_codes,
            timeout_seconds=timeout_seconds,
            user_agent=user_agent,
            max_pages=max_pages,
            max_depth=max_depth,
        )
        crawl["skipped"] = False

    package_urls = crawl["package_urls"]
    records: list[dict[str, Any]] = []

    for _, row in selected.iterrows():
        code = str(row["work_unit_code"])
        aliases = work_unit_aliases(row)
        scored_matches: list[tuple[float, str, dict[str, Any]]] = []

        for package_url in package_urls:
            score, details = package_match_score(
                package_url,
                aliases,
            )
            if score > 0:
                scored_matches.append(
                    (score, package_url, details)
                )
        scored_matches.sort(key=lambda item: (-item[0], item[1]))

        index_urls = source_hint_values(
            row,
            auxiliary_columns.get("url_columns", []),
        )
        index_filenames = source_hint_values(
            row,
            auxiliary_columns.get("filename_columns", []),
        )

        exact_best_matches: list[
            tuple[float, str, dict[str, Any]]
        ] = []
        if scored_matches:
            best_score = scored_matches[0][0]
            exact_best_matches = [
                item
                for item in scored_matches
                if math.isclose(item[0], best_score)
            ]

        if len(exact_best_matches) == 1:
            selected_match = exact_best_matches[0]
            package_url = selected_match[1]
            package_filename = selected_match[2]["filename"]
            resolution_status = "resolved_exact_unique"
            match_score = selected_match[0]
            matched_aliases = "|".join(
                selected_match[2]["exact_token_aliases"]
                or selected_match[2]["substring_aliases"]
            )
            alternative_urls = ""
        elif len(exact_best_matches) > 1:
            package_url = ""
            package_filename = ""
            resolution_status = "unresolved_ambiguous_official_matches"
            match_score = exact_best_matches[0][0]
            matched_aliases = "|".join(
                exact_best_matches[0][2]["exact_token_aliases"]
                or exact_best_matches[0][2]["substring_aliases"]
            )
            alternative_urls = "|".join(
                item[1] for item in exact_best_matches
            )
        elif index_urls:
            zip_urls = [
                value
                for value in index_urls
                if urllib.parse.urlparse(value).path.casefold().endswith(
                    ".zip"
                )
            ]
            if len(zip_urls) == 1:
                package_url = zip_urls[0]
                package_filename = (
                    index_filenames[0]
                    if len(index_filenames) == 1
                    else Path(
                        urllib.parse.urlparse(package_url).path
                    ).name
                )
                resolution_status = "resolved_unique_index_zip_url"
                match_score = math.nan
                matched_aliases = ""
                alternative_urls = ""
            else:
                package_url = ""
                package_filename = ""
                resolution_status = "unresolved_no_exact_official_match"
                match_score = math.nan
                matched_aliases = ""
                alternative_urls = "|".join(zip_urls)
        else:
            package_url = ""
            package_filename = ""
            resolution_status = "unresolved_no_exact_official_match"
            match_score = math.nan
            matched_aliases = ""
            alternative_urls = ""

        download_ready = resolution_status in {
            "resolved_exact_unique",
            "resolved_unique_index_zip_url",
        }
        destination = (
            str(
                Path("raw")
                / "downloaded_work_units"
                / package_filename
            )
            if download_ready
            else ""
        )

        records.append(
            {
                "work_unit_code": code,
                "work_unit_id_raw": row["work_unit_id_raw"],
                "DATASETNAM": canonical_text(
                    row.get("DATASETNAM", "")
                ),
                "WSCMDA": canonical_text(row.get("WSCMDA", "")),
                "WSCSDA": canonical_text(row.get("WSCSDA", "")),
                "WSCSSDA": canonical_text(row.get("WSCSSDA", "")),
                "FDA": canonical_text(row.get("FDA", "")),
                "resolution_aliases": "|".join(aliases),
                "intersection_area_m2": float(
                    row["intersection_area_m2"]
                ),
                "package_filename": package_filename,
                "download_url": package_url,
                "resolution_status": resolution_status,
                "directory_match_score": match_score,
                "matched_aliases": matched_aliases,
                "alternative_official_match_urls": alternative_urls,
                "index_url_hints": "|".join(index_urls),
                "index_filename_hints": "|".join(index_filenames),
                "download_ready": download_ready,
                "destination_relative_path": destination,
            }
        )

    manifest = pd.DataFrame.from_records(records)
    status_counts = (
        manifest["resolution_status"]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    exact_statuses = {
        "resolved_exact_unique",
        "resolved_unique_index_zip_url",
    }
    all_resolved = bool(
        manifest["resolution_status"].isin(exact_statuses).all()
    )
    resolution_audit = {
        **crawl,
        "resolution_status_counts": {
            str(key): int(value)
            for key, value in status_counts.items()
        },
        "all_selected_units_resolved_exactly": all_resolved,
        "unresolved_work_unit_codes": manifest.loc[
            ~manifest["resolution_status"].isin(exact_statuses),
            "work_unit_code",
        ].astype(str).tolist(),
        "fabricated_candidate_urls_created": False,
    }
    return manifest, resolution_audit

def write_selected_outputs(
    selected: gpd.GeoDataFrame,
    outputs: Mapping[str, Path],
) -> None:
    tabular = pd.DataFrame(
        selected.drop(columns=selected.geometry.name)
    )
    tabular.to_csv(outputs["selected_csv"], index=False)

    selected_wgs84 = selected.to_crs("EPSG:4326")
    selected_wgs84.to_file(
        outputs["selected_geojson"],
        driver="GeoJSON",
        index=False,
    )


def output_metadata(
    path: Path,
    *,
    row_count: int | None = None,
) -> dict[str, Any]:
    result = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else "",
    }
    if row_count is not None:
        result["row_count"] = row_count
    return result


def markdown_table(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> str:
    if frame.empty:
        return "_No rows._"
    subset = frame.loc[:, list(columns)]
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
    selected: gpd.GeoDataFrame,
    manifest: pd.DataFrame,
    path: Path,
) -> None:
    selected_table = markdown_table(
        pd.DataFrame(selected.drop(columns=selected.geometry.name)),
        [
            "work_unit_code",
            "work_unit_id_raw",
            "intersection_area_km2",
            "domain_overlap_fraction",
        ],
    )
    manifest_table = markdown_table(
        manifest,
        [
            "work_unit_code",
            "package_filename",
            "resolution_status",
            "download_url",
        ],
    )

    report = f"""# NHN work-unit selection for Montréal

## Status

```text
selection and package resolution: {audit['status']}
selected work units: {audit['selection']['selected_work_unit_count']}
domain coverage: {audit['selection']['domain_coverage_fraction']:.10f}
all packages resolved exactly: {str(audit['package_resolution']['all_selected_units_resolved_exactly']).lower()}
```

## Domain contract

- Canonical zones: {audit['domain']['benchmark_unique_zone_count']}
- Matched geometries: {audit['domain']['matched_geometry_count']}
- Buffer: {audit['domain']['buffer_m']} m
- Routing CRS: `{audit['domain']['routing_crs_wkt']}`
- Buffered domain area: {audit['domain']['buffered_domain_area_m2'] / 1_000_000.0:.6f} km²

The domain is reconstructed from the same benchmark, tract geometry source,
routing CRS, and buffer recorded by Stage 4.

## Work-unit identifier

- Selected index field: `{audit['selection']['identifier_column']}`
- Inference method: `{audit['selection']['identifier_inference']['method']}`

The selector fails rather than silently choosing an ambiguous identifier field.

## Selected work units

{selected_table}

## FGDB download manifest

{manifest_table}

Only rows with `download_ready = true` contain an accepted official archive URL. Unresolved rows intentionally contain no fabricated URL.

## Outputs

- Selection CSV: `{audit['outputs']['selected_csv']['path']}`
- Selection GeoJSON: `{audit['outputs']['selected_geojson']['path']}`
- FGDB manifest: `{audit['outputs']['manifest_csv']['path']}`
- Audit: `{audit['outputs']['audit_json']['path']}`
- Report: `{audit['outputs']['report_md']['path']}`
"""
    path.write_text(report, encoding="utf-8")


def main() -> int:
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    args = parse_arguments()

    if args.expected_zone_count <= 0:
        raise WorkUnitSelectionError(
            "--expected-zone-count must be positive."
        )
    if (
        args.minimum_intersection_area_m2 < 0
        or not math.isfinite(args.minimum_intersection_area_m2)
    ):
        raise WorkUnitSelectionError(
            "--minimum-intersection-area-m2 must be finite and nonnegative."
        )
    if (
        args.buffer_m is not None
        and (
            args.buffer_m < 0
            or not math.isfinite(args.buffer_m)
        )
    ):
        raise WorkUnitSelectionError(
            "--buffer-m must be finite and nonnegative."
        )
    if args.http_timeout_seconds <= 0:
        raise WorkUnitSelectionError(
            "--http-timeout-seconds must be positive."
        )
    if args.max_directory_pages <= 0:
        raise WorkUnitSelectionError(
            "--max-directory-pages must be positive."
        )
    if args.max_directory_depth < 0:
        raise WorkUnitSelectionError(
            "--max-directory-depth must be nonnegative."
        )

    outputs = prepare_outputs(args.output_dir, args.overwrite)
    audit_stage4 = load_json(args.stage4_audit)
    if audit_stage4.get("status") != "PASS":
        raise WorkUnitSelectionError(
            "Stage 4 audit status is not PASS."
        )

    print("Reconstructing the Stage 4 Montréal hydrology domain...")
    domain, domain_contract = load_domain_contract(
        audit=audit_stage4,
        benchmark_override=args.benchmark_path,
        geometry_override=args.geometry_path,
        benchmark_id_override=args.benchmark_id_column,
        geometry_id_override=args.geometry_id_column,
        buffer_override=args.buffer_m,
        expected_zone_count=args.expected_zone_count,
    )

    print("Selecting intersecting NHN work units...")
    selected, selection_audit = select_work_units(
        index_path=args.index,
        domain=domain,
        id_column_override=args.work_unit_id_column,
        minimum_intersection_area_m2=(
            args.minimum_intersection_area_m2
        ),
    )
    write_selected_outputs(selected, outputs)

    print("Resolving official NHN FGDB package names...")
    manifest, package_resolution = build_download_manifest(
        selected,
        auxiliary_columns=selection_audit["auxiliary_columns"],
        directory_url=args.fgdb_directory_url,
        skip_directory_resolution=args.skip_directory_resolution,
        timeout_seconds=args.http_timeout_seconds,
        user_agent=args.user_agent,
        max_pages=args.max_directory_pages,
        max_depth=args.max_directory_depth,
    )
    manifest.to_csv(outputs["manifest_csv"], index=False)

    package_resolution_passed = bool(
        package_resolution["all_selected_units_resolved_exactly"]
    )
    overall_status = (
        "PASS"
        if package_resolution_passed
        or args.allow_unresolved_packages
        else "FAIL"
    )

    finished_at = datetime.now(timezone.utc)
    audit: dict[str, Any] = {
        "status": overall_status,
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
            "stage4_audit": {
                "path": str(args.stage4_audit),
                "sha256": sha256_file(args.stage4_audit),
                "status": audit_stage4.get("status"),
                "script_version": nested(
                    audit_stage4,
                    "script",
                    "version",
                ),
            },
            "nhn_work_unit_index": {
                "path": str(args.index),
                "component_files": shapefile_component_hashes(
                    args.index
                ),
            },
        },
        "parameters": {
            "expected_zone_count": args.expected_zone_count,
            "minimum_intersection_area_m2": (
                args.minimum_intersection_area_m2
            ),
            "work_unit_id_column_override": (
                args.work_unit_id_column
            ),
            "fgdb_directory_url": args.fgdb_directory_url,
            "allow_unresolved_packages": args.allow_unresolved_packages,
            "skip_directory_resolution": (
                args.skip_directory_resolution
            ),
            "http_timeout_seconds": args.http_timeout_seconds,
            "max_directory_pages": args.max_directory_pages,
            "max_directory_depth": args.max_directory_depth,
        },
        "domain": domain_contract,
        "selection": selection_audit,
        "package_resolution": package_resolution,
        "validation": {
            "stage4_audit_passed": True,
            "benchmark_zone_count_matches_expected": (
                domain_contract["benchmark_unique_zone_count"]
                == args.expected_zone_count
            ),
            "matched_geometry_count_matches_expected": (
                domain_contract["matched_geometry_count"]
                == args.expected_zone_count
            ),
            "selected_work_unit_count_positive": len(selected) > 0,
            "selected_work_unit_codes_unique": (
                selected["work_unit_code"].is_unique
            ),
            "selected_intersection_areas_positive": bool(
                (
                    selected["intersection_area_m2"]
                    >= args.minimum_intersection_area_m2
                ).all()
            ),
            "domain_fully_covered_by_selected_index_units": (
                selection_audit["domain_coverage_fraction"]
                >= 0.999999
            ),
            "all_selected_units_have_exact_official_packages": (
                package_resolution_passed
            ),
            "unresolved_packages_allowed": (
                args.allow_unresolved_packages
            ),
        },
        "next_step": (
            "Download only manifest rows with download_ready=true, then build "
            "the NHN acquisition stage."
        ),
        "outputs": {
            "selected_csv": output_metadata(
                outputs["selected_csv"],
                row_count=len(selected),
            ),
            "selected_geojson": output_metadata(
                outputs["selected_geojson"],
                row_count=len(selected),
            ),
            "manifest_csv": output_metadata(
                outputs["manifest_csv"],
                row_count=len(manifest),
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
        selected=selected,
        manifest=manifest,
        path=outputs["report"],
    )

    audit["outputs"]["audit_json"].update(
        output_metadata(outputs["audit"])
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
    print("===== NHN WORK-UNIT SELECTION =====")
    print(f"status: {overall_status}")
    print(f"selected work units: {len(selected):,}")
    print(
        "work-unit codes: "
        + ", ".join(selected["work_unit_code"].tolist())
    )
    print(
        "domain coverage fraction: "
        f"{selection_audit['domain_coverage_fraction']:.10f}"
    )
    print(
        "package resolution: "
        + ", ".join(
            f"{key}={value}"
            for key, value in package_resolution[
                "resolution_status_counts"
            ].items()
        )
    )
    print(f"selection: {outputs['selected_csv']}")
    print(f"manifest: {outputs['manifest_csv']}")
    print(f"audit: {outputs['audit']}")
    print(f"report: {outputs['report']}")
    if overall_status != "PASS":
        print(
            "ERROR: exact official FGDB package resolution failed for: "
            + ", ".join(
                package_resolution["unresolved_work_unit_codes"]
            ),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        WorkUnitSelectionError,
        FileNotFoundError,
        FileExistsError,
        urllib.error.URLError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
