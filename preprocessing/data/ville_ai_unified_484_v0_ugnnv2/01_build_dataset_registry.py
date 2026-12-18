#!/usr/bin/env python3
"""
Build the Stage 1 authoritative source-artifact and feature/relation candidate
registries for ``ville_ai_unified_484_v0_ugnnv2``.

Repository target
-----------------
    data/ville_ai_unified_484_v0_ugnnv2/
        01_build_dataset_registry.py

Stage 1 does not merge or rewrite upstream datasets. It verifies the frozen
Stage 0 geographic contract, discovers model-facing artifacts already present
in the repository, inspects their schemas and tract coverage using lightweight
column reads, classifies their intended UGNN role, and writes a deterministic
registry for the later compilers.

The central contract is one unified release with typed blocks rather than one
flat table. Candidate artifacts are classified as one or more of:

* geography;
* census-tract node features (static or annual);
* node-memory/history inputs;
* hazard/query context;
* typed node tables;
* typed edge tables and edge attributes;
* targets;
* split definitions;
* provenance/audit material;
* auxiliary/future integration material.

Stage 1 is deliberately conservative. A discovered artifact is marked READY
only when its schema and geographic relationship are sufficiently clear. An
unresolved artifact is retained in the registry with REVIEW status rather than
being silently ignored or guessed into the model.

Typical execution
-----------------
    python data/ville_ai_unified_484_v0_ugnnv2/\
        01_build_dataset_registry.py

Dependencies
------------
    pandas, numpy, pyarrow

Optional dependencies
---------------------
    geopandas (only for lightweight GeoJSON inspection when encountered)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.feather as feather
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - environment failure
    raise SystemExit(
        "Missing dependency. Install pandas, numpy, pyarrow, and Parquet "
        "support in the active environment."
    ) from exc

try:  # Optional, used only for GeoJSON when small enough.
    import geopandas as gpd
except ImportError:  # pragma: no cover - optional dependency
    gpd = None


SCRIPT_NAME = "01_build_dataset_registry.py"
SCRIPT_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"

EXPECTED_COHORT_TRACTS = 484
EXPECTED_UNIVERSE_TRACTS = 540
CMA_PREFIX = "462"

DEFAULT_RELEASE_ROOT = Path("data/ville_ai_unified_484_v0_ugnnv2")
DEFAULT_GEOGRAPHY_DIR = DEFAULT_RELEASE_ROOT / "geography"
DEFAULT_REGISTRY_DIR = DEFAULT_RELEASE_ROOT / "registry"
DEFAULT_STAGE0_AUDIT = DEFAULT_GEOGRAPHY_DIR / "cohort_audit.json"

DEFAULT_SCAN_ROOTS = (
    Path("data"),
    Path("urban_graph_benchmark/outputs/mtl_311_water_v0"),
)

SUPPORTED_EXTENSIONS = {
    ".parquet",
    ".pq",
    ".csv",
    ".feather",
    ".geojson",
    ".json",
    ".gpkg",
    ".npz",
    ".npy",
    ".pt",
    ".pth",
}

TABULAR_EXTENSIONS = {".parquet", ".pq", ".csv", ".feather"}
GEOSPATIAL_EXTENSIONS = {".geojson", ".gpkg"}
TENSOR_EXTENSIONS = {".npz", ".npy", ".pt", ".pth"}

# Raw or implementation-only directories are intentionally pruned. Canonical
# model-facing outputs remain discoverable through output/outputs/datasets.
SKIP_DIRECTORY_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "raw",
    "downloads",
    "download",
    "downloaded_work_units",
    "cache",
    "caches",
    "tmp",
    "temp",
    "temporary",
    "backup",
    "backups",
    "archive",
    "archives",
    "notebook_dependencies",
    "notebooks",
    "technical_notes",
    "inspection",
    "intermediate",
    "intermediates",
}

MODEL_FACING_PARENT_NAMES = {
    "output",
    "outputs",
    "dataset",
    "datasets",
    "processed",
    "prepared",
    "canonical",
    "artifacts",
    "graph",
    "graphs",
}

TRACT_ID_CANDIDATES = (
    "DGUID",
    "dguid",
    "zone_id",
    "unit_id",
    "CTUID",
    "ctuid",
    "ct_2021",
    "CTNAME",
    "ctname",
    "tract_id",
    "census_tract_id",
)

TIME_COLUMN_CANDIDATES = (
    "period_month",
    "target_month",
    "month_start",
    "year_month",
    "date",
    "event_date",
    "day",
    "year",
    "census_year",
    "snapshot_year",
    "epoch",
    "period_year",
    "month",
)

SOURCE_ENDPOINT_CANDIDATES = (
    "source_zone_id",
    "src_zone_id",
    "from_zone_id",
    "source_tract_id",
    "source_node_id",
    "src_node_id",
    "from_node_id",
    "source_id",
    "src",
    "u",
)

TARGET_ENDPOINT_CANDIDATES = (
    "target_zone_id",
    "dst_zone_id",
    "to_zone_id",
    "target_tract_id",
    "target_node_id",
    "dst_node_id",
    "to_node_id",
    "target_id",
    "dst",
    "v",
)

RELATION_COLUMN_CANDIDATES = (
    "relation_type",
    "edge_type",
    "relation",
    "edge_relation",
)

NODE_ID_CANDIDATES = (
    "node_id",
    "facility_id",
    "site_id",
    "asset_id",
    "structure_id",
    "outfall_id",
    "water_body_id",
)

SPLIT_COLUMN_HINTS = (
    "split",
    "split_label",
    "train_mask",
    "validation_mask",
    "val_mask",
    "test_mask",
    "spatial_block",
    "fold",
)

TARGET_COLUMN_HINTS = (
    "water_drainage_count",
    "target",
    "target_count",
    "label",
    "future_count",
    "overflow_duration",
    "overflow_event_count",
)

PROVENANCE_NAME_HINTS = (
    "audit",
    "report",
    "manifest",
    "schema",
    "inventory",
    "dictionary",
    "metadata",
)

SENSITIVE_CENSUS_HINTS = (
    "black",
    "indigenous",
    "chinese",
    "south_asian",
    "latin_american",
    "visible_minority",
    "no_official_language",
    "recent_immigrant",
    "immigrant",
)

NON_MODEL_FEATURE_HINTS = (
    "source",
    "quality",
    "flag",
    "method",
    "basis",
    "sha256",
    "hash",
    "crs",
    "geometry",
    "benchmark_order",
    "index",
)


@dataclass(slots=True)
class Issue:
    severity: str
    code: str
    message: str
    artifact_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "artifact_id": self.artifact_id,
        }


@dataclass(slots=True)
class ArtifactInspection:
    path: Path
    artifact_id: str
    file_format: str
    file_size_bytes: int
    modified_at_utc: str
    sha256: str | None
    row_count: int | None
    columns: list[str] = field(default_factory=list)
    dtypes: dict[str, str] = field(default_factory=dict)
    schema_fingerprint_sha256: str | None = None
    key_frame: pd.DataFrame | None = None
    geometry_column: str | None = None
    crs: str | None = None
    inspection_error: str | None = None


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def repo_relative(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_from_repo(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return repo_root / path


def find_column(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    exact = {str(column): str(column) for column in columns}
    folded = {str(column).casefold(): str(column) for column in columns}
    for candidate in candidates:
        if candidate in exact:
            return exact[candidate]
        match = folded.get(candidate.casefold())
        if match is not None:
            return match
    return None


def find_columns(columns: Sequence[str], candidates: Sequence[str]) -> list[str]:
    found: list[str] = []
    for candidate in candidates:
        column = find_column(columns, (candidate,))
        if column is not None and column not in found:
            found.append(column)
    return found


def artifact_id_for_path(path: Path, repo_root: Path) -> str:
    relative = repo_relative(path, repo_root)
    stem = re.sub(r"[^a-z0-9]+", "_", path.stem.casefold()).strip("_")
    digest = sha256_text(relative)[:12]
    return f"{stem or 'artifact'}__{digest}"


def modified_time_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Stage 0 contract verification
# ---------------------------------------------------------------------------


def verify_stage0_contract(
    audit_path: Path,
    repo_root: Path,
) -> tuple[dict[str, Any], pd.DataFrame, set[str], set[str], list[Issue]]:
    issues: list[Issue] = []
    if not audit_path.exists():
        raise FileNotFoundError(
            f"Stage 0 audit not found: {audit_path}. Run "
            "00_build_claudia_484_cohort.py first."
        )

    with audit_path.open("r", encoding="utf-8") as handle:
        audit = json.load(handle)

    if str(audit.get("status", "")) != "PASS":
        raise ValueError(
            f"Stage 0 audit status is {audit.get('status')!r}, not PASS."
        )

    outputs = audit.get("outputs", {})
    for output_name, payload in outputs.items():
        if not isinstance(payload, Mapping) or "path" not in payload:
            continue
        output_path = resolve_from_repo(str(payload["path"]), repo_root)
        if not output_path.exists():
            raise FileNotFoundError(
                f"Stage 0 output {output_name!r} is missing: {output_path}"
            )
        expected_hash = payload.get("sha256")
        if expected_hash:
            actual_hash = sha256_file(output_path)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Stage 0 output {output_name!r} does not match its recorded "
                    f"SHA-256: {output_path}"
                )

    cohort_payload = outputs.get("cohort", {})
    crosswalk_payload = outputs.get("crosswalk", {})
    cohort_path = resolve_from_repo(str(cohort_payload["path"]), repo_root)
    crosswalk_path = resolve_from_repo(str(crosswalk_payload["path"]), repo_root)

    cohort = pd.read_parquet(cohort_path)
    crosswalk = pd.read_parquet(crosswalk_path)
    if "zone_id" not in cohort.columns or "zone_id" not in crosswalk.columns:
        raise KeyError("Stage 0 cohort/crosswalk is missing zone_id.")

    cohort_ids = set(cohort["zone_id"].astype(str))
    universe_ids = set(crosswalk["zone_id"].astype(str))
    if len(cohort) != EXPECTED_COHORT_TRACTS or len(cohort_ids) != EXPECTED_COHORT_TRACTS:
        raise ValueError(
            f"Expected {EXPECTED_COHORT_TRACTS} Stage 0 cohort tracts, observed "
            f"{len(cohort)} rows and {len(cohort_ids)} unique IDs."
        )
    if len(crosswalk) != EXPECTED_UNIVERSE_TRACTS or len(universe_ids) != EXPECTED_UNIVERSE_TRACTS:
        raise ValueError(
            f"Expected {EXPECTED_UNIVERSE_TRACTS} Stage 0 universe tracts, observed "
            f"{len(crosswalk)} rows and {len(universe_ids)} unique IDs."
        )
    if not cohort_ids.issubset(universe_ids):
        raise ValueError("Stage 0 cohort is not a subset of its 540-tract universe.")

    return audit, cohort, cohort_ids, universe_ids, issues


# ---------------------------------------------------------------------------
# Census-tract identifier normalization
# ---------------------------------------------------------------------------


def _clean_scalar(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def canonical_zone_id(value: Any) -> str:
    text = _clean_scalar(value)
    if not text:
        return ""
    match = re.fullmatch(r"(?:2021S0507)?(\d{7})(?:\.(\d{1,2}))?", text)
    if not match:
        return ""
    integer_part = match.group(1)
    decimal_part = (match.group(2) or "00").ljust(2, "0")
    return f"{integer_part}.{decimal_part}"


def canonical_ctname(value: Any) -> str:
    text = _clean_scalar(value)
    if not text:
        return ""
    full_zone = canonical_zone_id(text)
    if full_zone:
        return full_zone[3:]
    match = re.fullmatch(r"(\d{1,4})(?:\.(\d{1,2}))?", text)
    if not match:
        return ""
    integer_part = match.group(1).zfill(4)
    decimal_part = (match.group(2) or "00").ljust(2, "0")
    return f"{integer_part}.{decimal_part}"


def available_identity_columns(columns: Sequence[str]) -> list[str]:
    return find_columns(columns, TRACT_ID_CANDIDATES)


def derive_zone_ids_from_key_frame(
    frame: pd.DataFrame,
) -> tuple[pd.Series | None, int, int, list[str]]:
    identity_columns = available_identity_columns(frame.columns)
    if not identity_columns:
        return None, 0, 0, []

    normalized: dict[str, pd.Series] = {}
    for column in identity_columns:
        folded = column.casefold()
        if folded in {"ctname", "ct_2021"}:
            normalized[column] = frame[column].map(
                lambda value: (
                    f"{CMA_PREFIX}{canonical_ctname(value)}"
                    if canonical_ctname(value)
                    else ""
                )
            )
        else:
            normalized[column] = frame[column].map(canonical_zone_id)

    identity_frame = pd.DataFrame(normalized, index=frame.index)
    result: list[str] = []
    mismatch_count = 0
    missing_count = 0
    for _, row in identity_frame.iterrows():
        observed = {str(value) for value in row.tolist() if str(value)}
        if not observed:
            missing_count += 1
            result.append("")
        elif len(observed) > 1:
            mismatch_count += 1
            result.append(sorted(observed)[0])
        else:
            result.append(next(iter(observed)))
    return pd.Series(result, index=frame.index, dtype="string"), mismatch_count, missing_count, identity_columns


# ---------------------------------------------------------------------------
# Candidate discovery
# ---------------------------------------------------------------------------


def should_prune_directory(path: Path, release_root: Path) -> bool:
    if path.resolve() == release_root.resolve():
        return True
    return path.name.casefold() in SKIP_DIRECTORY_NAMES


def is_model_facing_location(path: Path) -> bool:
    folded_parts = {part.casefold() for part in path.parts}
    if "urban_graph_benchmark" in folded_parts:
        return True
    if folded_parts & MODEL_FACING_PARENT_NAMES:
        return True
    # Root-level finalized tables occasionally live directly in a data-variable
    # folder and use canonical naming.
    folded_name = path.name.casefold()
    return any(
        token in folded_name
        for token in (
            "final",
            "canonical",
            "features",
            "nodes",
            "edges",
            "targets",
            "splits",
            "panel",
        )
    )


def discover_candidate_files(
    repo_root: Path,
    scan_roots: Sequence[Path],
    release_root: Path,
) -> tuple[list[Path], list[dict[str, Any]], list[Issue]]:
    candidates: dict[str, Path] = {}
    excluded: list[dict[str, Any]] = []
    issues: list[Issue] = []

    for scan_root_value in scan_roots:
        scan_root = resolve_from_repo(scan_root_value, repo_root)
        if not scan_root.exists():
            issues.append(
                Issue(
                    "WARNING",
                    "scan_root_missing",
                    f"Configured scan root does not exist: {scan_root}",
                )
            )
            continue

        for current_root, directory_names, file_names in os.walk(scan_root):
            current = Path(current_root)
            retained_directories: list[str] = []
            for directory_name in directory_names:
                directory = current / directory_name
                if should_prune_directory(directory, resolve_from_repo(release_root, repo_root)):
                    excluded.append(
                        {
                            "path": repo_relative(directory, repo_root),
                            "reason": "pruned_directory",
                        }
                    )
                else:
                    retained_directories.append(directory_name)
            directory_names[:] = retained_directories

            for file_name in file_names:
                path = current / file_name
                suffix = path.suffix.casefold()
                if suffix not in SUPPORTED_EXTENSIONS:
                    continue
                if path.name.startswith("."):
                    continue
                if not is_model_facing_location(path):
                    excluded.append(
                        {
                            "path": repo_relative(path, repo_root),
                            "reason": "not_model_facing_location",
                        }
                    )
                    continue
                candidates[str(path.resolve())] = path

    ordered = sorted(candidates.values(), key=lambda item: repo_relative(item, repo_root))
    return ordered, excluded, issues


def stage0_known_artifact_paths(audit: Mapping[str, Any], repo_root: Path) -> list[Path]:
    paths: list[Path] = []
    for section_name in ("inputs",):
        section = audit.get(section_name, {})
        if isinstance(section, Mapping):
            for payload in section.values():
                if isinstance(payload, Mapping) and payload.get("path"):
                    paths.append(resolve_from_repo(str(payload["path"]), repo_root))
    for payload in audit.get("verification_tables", []):
        if isinstance(payload, Mapping) and payload.get("source_path"):
            paths.append(resolve_from_repo(str(payload["source_path"]), repo_root))
    return paths


# ---------------------------------------------------------------------------
# Lightweight schema inspection
# ---------------------------------------------------------------------------


def candidate_key_columns(columns: Sequence[str]) -> list[str]:
    selected: list[str] = []
    groups = (
        TRACT_ID_CANDIDATES,
        TIME_COLUMN_CANDIDATES,
        SOURCE_ENDPOINT_CANDIDATES,
        TARGET_ENDPOINT_CANDIDATES,
        RELATION_COLUMN_CANDIDATES,
        NODE_ID_CANDIDATES,
        SPLIT_COLUMN_HINTS,
        TARGET_COLUMN_HINTS,
    )
    for group in groups:
        for column in find_columns(columns, group):
            if column not in selected:
                selected.append(column)
    return selected


def schema_fingerprint(columns: Sequence[str], dtypes: Mapping[str, str]) -> str:
    payload = json.dumps(
        [(str(column), str(dtypes.get(str(column), "unknown"))) for column in columns],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return sha256_text(payload)


def inspect_parquet(path: Path) -> tuple[int, list[str], dict[str, str], pd.DataFrame | None, str | None, str | None]:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    columns = [str(name) for name in schema.names]
    dtypes = {str(field.name): str(field.type) for field in schema}
    row_count = int(parquet.metadata.num_rows)
    selected = candidate_key_columns(columns)
    key_frame = pd.read_parquet(path, columns=selected) if selected else None

    metadata = schema.metadata or {}
    geometry_column: str | None = None
    crs: str | None = None
    geo_metadata = metadata.get(b"geo")
    if geo_metadata:
        try:
            parsed = json.loads(geo_metadata.decode("utf-8"))
            geometry_column = parsed.get("primary_column")
            geometry_info = parsed.get("columns", {}).get(geometry_column, {})
            crs_value = geometry_info.get("crs")
            crs = json.dumps(crs_value, ensure_ascii=False, sort_keys=True) if crs_value else None
        except Exception:
            geometry_column = "geometry" if "geometry" in columns else None
    elif "geometry" in columns:
        geometry_column = "geometry"

    return row_count, columns, dtypes, key_frame, geometry_column, crs


def count_csv_rows(path: Path) -> int:
    # Python's CSV parser is slower than line counting but correctly handles
    # quoted embedded newlines. It only materializes one row at a time.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def inspect_csv(path: Path) -> tuple[int, list[str], dict[str, str], pd.DataFrame | None]:
    header = pd.read_csv(path, nrows=0, low_memory=False)
    columns = [str(column) for column in header.columns]
    selected = candidate_key_columns(columns)
    key_frame = (
        pd.read_csv(path, usecols=selected, dtype=str, low_memory=False)
        if selected
        else None
    )
    row_count = int(len(key_frame)) if key_frame is not None else count_csv_rows(path)
    # CSV has no authoritative physical types without a full read. Keep the
    # type contract explicit rather than guessing from a small sample.
    dtypes = {column: "csv_untyped" for column in columns}
    return row_count, columns, dtypes, key_frame


def inspect_feather(path: Path) -> tuple[int, list[str], dict[str, str], pd.DataFrame | None]:
    table = feather.read_table(path, memory_map=True)
    columns = [str(name) for name in table.column_names]
    dtypes = {str(field.name): str(field.type) for field in table.schema}
    row_count = int(table.num_rows)
    selected = candidate_key_columns(columns)
    key_frame = table.select(selected).to_pandas() if selected else None
    return row_count, columns, dtypes, key_frame


def inspect_json_metadata(path: Path) -> tuple[int | None, list[str], dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return None, [], {}
    if isinstance(payload, Mapping):
        columns = [str(key) for key in payload.keys()]
        return 1, columns, {column: "json_field" for column in columns}
    if isinstance(payload, list):
        if payload and isinstance(payload[0], Mapping):
            columns = [str(key) for key in payload[0].keys()]
        else:
            columns = []
        return len(payload), columns, {column: "json_field" for column in columns}
    return 1, [], {}


def inspect_geojson(path: Path, max_geojson_bytes: int) -> tuple[int | None, list[str], dict[str, str], pd.DataFrame | None, str | None, str | None]:
    if path.stat().st_size > max_geojson_bytes or gpd is None:
        return None, [], {}, None, "geometry", None
    frame = gpd.read_file(path)
    columns = [str(column) for column in frame.columns]
    dtypes = {str(column): str(dtype) for column, dtype in frame.dtypes.items()}
    selected = candidate_key_columns(columns)
    key_frame = pd.DataFrame(frame[selected].copy()) if selected else None
    return int(len(frame)), columns, dtypes, key_frame, frame.geometry.name, str(frame.crs) if frame.crs else None


def inspect_artifact(
    path: Path,
    repo_root: Path,
    *,
    hash_mode: str,
    max_geojson_bytes: int,
) -> ArtifactInspection:
    artifact_id = artifact_id_for_path(path, repo_root)
    suffix = path.suffix.casefold()
    inspection = ArtifactInspection(
        path=path,
        artifact_id=artifact_id,
        file_format=suffix.lstrip("."),
        file_size_bytes=int(path.stat().st_size),
        modified_at_utc=modified_time_iso(path),
        sha256=sha256_file(path) if hash_mode == "sha256" else None,
        row_count=None,
    )

    try:
        if suffix in {".parquet", ".pq"}:
            (
                inspection.row_count,
                inspection.columns,
                inspection.dtypes,
                inspection.key_frame,
                inspection.geometry_column,
                inspection.crs,
            ) = inspect_parquet(path)
        elif suffix == ".csv":
            (
                inspection.row_count,
                inspection.columns,
                inspection.dtypes,
                inspection.key_frame,
            ) = inspect_csv(path)
        elif suffix == ".feather":
            (
                inspection.row_count,
                inspection.columns,
                inspection.dtypes,
                inspection.key_frame,
            ) = inspect_feather(path)
        elif suffix == ".geojson":
            (
                inspection.row_count,
                inspection.columns,
                inspection.dtypes,
                inspection.key_frame,
                inspection.geometry_column,
                inspection.crs,
            ) = inspect_geojson(path, max_geojson_bytes)
        elif suffix == ".json":
            inspection.row_count, inspection.columns, inspection.dtypes = inspect_json_metadata(path)
        elif suffix == ".gpkg":
            inspection.geometry_column = "geometry"
        elif suffix in TENSOR_EXTENSIONS:
            pass

        inspection.schema_fingerprint_sha256 = schema_fingerprint(
            inspection.columns,
            inspection.dtypes,
        )
    except Exception as exc:
        inspection.inspection_error = f"{type(exc).__name__}: {exc}"
    return inspection


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def infer_dataset_family(path: Path) -> str:
    text = path.as_posix().casefold()
    rules = (
        ("ville_ia_long_term_forecasting_models", "claudia_long_term"),
        ("facility_accessibility", "facility_accessibility"),
        ("lidar", "lidar_terrain_hydrology"),
        ("cuvette", "cuvettes"),
        ("canopy", "canopy"),
        ("heat", "heat"),
        ("debord", "overflow"),
        ("overflow", "overflow"),
        ("nhn", "surface_water"),
        ("weather", "weather"),
        ("climate", "weather"),
        ("sovi", "sovi"),
        ("svi", "svi"),
        ("spatial_frame_population", "geography_population"),
        ("urban_graph_benchmark", "benchmark_v0"),
    )
    for token, family in rules:
        if token in text:
            if family == "claudia_long_term":
                if "census_panel" in text:
                    return "claudia_census"
                if "remote_sensing" in text:
                    return "claudia_remote_sensing"
                if "static_covariates" in text:
                    return "claudia_static_covariates"
            return family
    parent = path.parent.name.casefold().replace(" ", "_")
    return re.sub(r"[^a-z0-9_]+", "_", parent).strip("_") or "unclassified"


def infer_time_columns(columns: Sequence[str]) -> list[str]:
    return find_columns(columns, TIME_COLUMN_CANDIDATES)


def infer_grain(
    columns: Sequence[str],
    tract_column_present: bool,
    source_endpoint: str | None,
    target_endpoint: str | None,
    node_id_column: str | None,
    time_columns: Sequence[str],
) -> str:
    folded_times = {column.casefold() for column in time_columns}
    if source_endpoint and target_endpoint:
        return "edge"
    if node_id_column and not tract_column_present:
        return "node"
    if tract_column_present:
        if folded_times & {"period_month", "target_month", "month_start", "year_month"}:
            return "tract_month"
        if ("year" in folded_times or "census_year" in folded_times) and "month" in folded_times:
            return "tract_month"
        if folded_times & {"date", "event_date", "day"}:
            return "tract_day_or_event"
        if folded_times & {"year", "census_year", "snapshot_year", "epoch", "period_year"}:
            return "tract_year_or_epoch"
        return "tract"
    if time_columns:
        return "temporal_nontract"
    return "artifact"


def infer_target_columns(
    columns: Sequence[str],
    *,
    excluded_columns: Sequence[str] = (),
) -> list[str]:
    excluded = {column for column in excluded_columns if column}
    exact_hints = {hint.casefold() for hint in TARGET_COLUMN_HINTS}
    targets: list[str] = []
    for column in columns:
        if column in excluded:
            continue
        folded = column.casefold()
        if folded in exact_hints:
            targets.append(column)
        elif (folded.startswith("target_") or folded.endswith("_target")) and not folded.endswith(
            ("_id", "_zone_id", "_node_id", "_tract_id")
        ):
            targets.append(column)
    return targets


def infer_split_columns(columns: Sequence[str]) -> list[str]:
    result: list[str] = []
    for column in columns:
        folded = column.casefold()
        if folded in {hint.casefold() for hint in SPLIT_COLUMN_HINTS}:
            result.append(column)
        elif folded.startswith("split_") or folded.endswith("_split"):
            result.append(column)
    return result


def infer_node_type(path: Path, columns: Sequence[str]) -> str | None:
    text = f"{path.as_posix()} {' '.join(columns)}".casefold()
    if "facility" in text:
        return "service_facility"
    if "outfall" in text:
        return "outfall"
    if "overflow" in text or "debord" in text:
        if find_column(columns, ("site_id", "structure_id", "overflow_structure_id")):
            return "overflow_structure"
    if "water_body" in text or "waterbody" in text:
        return "water_body"
    if "flood_zone" in text:
        return "flood_zone"
    if available_identity_columns(columns):
        return "census_tract"
    return None


def infer_relation_type(path: Path, columns: Sequence[str], key_frame: pd.DataFrame | None) -> str | None:
    relation_column = find_column(columns, RELATION_COLUMN_CANDIDATES)
    if relation_column and key_frame is not None and relation_column in key_frame.columns:
        values = sorted(
            str(value)
            for value in key_frame[relation_column].dropna().astype(str).unique().tolist()
            if str(value).strip()
        )
        if len(values) == 1:
            return values[0]
        if values:
            return "|".join(values[:50])

    text = path.as_posix().casefold()
    rules = (
        (("surface_flow",), "surface_flow_to"),
        (("d8",), "surface_flow_to"),
        (("temporal", "lag"), "temporal_self_lag"),
        (("adjacency", "contigu"), "spatial_adjacency"),
        (("knn",), "centroid_knn"),
        (("placebo", "random"), "random_spatial_placebo"),
        (("walk", "facility"), "walk_access"),
        (("drive", "facility"), "drive_access"),
        (("facility",), "tract_facility_access"),
    )
    for tokens, relation in rules:
        if all(token in text for token in tokens):
            return relation
    return None


def infer_roles(
    path: Path,
    columns: Sequence[str],
    grain: str,
    source_endpoint: str | None,
    target_endpoint: str | None,
    node_id_column: str | None,
    target_columns: Sequence[str],
    split_columns: Sequence[str],
    geometry_column: str | None,
) -> list[str]:
    roles: list[str] = []
    name = path.name.casefold()
    path_text = path.as_posix().casefold()

    if any(hint in name for hint in PROVENANCE_NAME_HINTS) and path.suffix.casefold() == ".json":
        roles.append("provenance_audit")
    if geometry_column or "geometry" in {column.casefold() for column in columns}:
        roles.append("geography")
    if source_endpoint and target_endpoint:
        roles.extend(("edge_table", "edge_attributes"))
    elif node_id_column and grain == "node":
        roles.append("node_table")

    if target_columns:
        roles.append("target")
    if split_columns:
        roles.append("split_definition")

    if grain == "tract":
        roles.append("tract_node_features_static")
    elif grain == "tract_year_or_epoch":
        roles.append("tract_node_features_annual")
    elif grain in {"tract_month", "tract_day_or_event"}:
        roles.append("node_memory_history")

    recent_path_text = "/".join(part.casefold() for part in path.parts[-5:])
    if any(token in recent_path_text for token in ("weather", "hazard", "query_context", "forecast_context")):
        roles.append("hazard_query_context")
    if any(token in path_text for token in ("overflow", "debord")) and grain == "temporal_nontract":
        roles.append("future_typed_node_memory")
    if path.suffix.casefold() in TENSOR_EXTENSIONS:
        roles.append("legacy_tensor_artifact")
    if not roles:
        roles.append("auxiliary_or_unresolved")
    return list(dict.fromkeys(roles))


def infer_primary_role(roles: Sequence[str]) -> str:
    priority = (
        "target",
        "edge_table",
        "node_table",
        "node_memory_history",
        "hazard_query_context",
        "tract_node_features_annual",
        "tract_node_features_static",
        "split_definition",
        "geography",
        "provenance_audit",
        "future_typed_node_memory",
        "legacy_tensor_artifact",
        "auxiliary_or_unresolved",
    )
    for role in priority:
        if role in roles:
            return role
    return roles[0] if roles else "auxiliary_or_unresolved"


def nearest_documentation(path: Path, repo_root: Path) -> str | None:
    current = path.parent
    for _ in range(4):
        if not current.exists():
            break
        candidates = sorted(
            [
                item
                for item in current.iterdir()
                if item.is_file()
                and item.suffix.casefold() == ".md"
                and any(
                    token in item.name.casefold()
                    for token in ("readme", "guide", "data", "report")
                )
            ],
            key=lambda item: ("readme" not in item.name.casefold(), item.name.casefold()),
        )
        if candidates:
            return repo_relative(candidates[0], repo_root)
        if current.resolve() == repo_root.resolve():
            break
        current = current.parent
    return None


def feature_candidate_status(column: str, role: str) -> tuple[bool, str, str | None]:
    folded = column.casefold()
    if folded.endswith("_pctile") or folded.endswith("_z"):
        return False, "precomputed_transform_recompute_from_training_data", None
    if any(token in folded for token in NON_MODEL_FEATURE_HINTS):
        return False, "metadata_or_quality_field", None
    sensitivity = (
        "sensitive_demographic"
        if any(token in folded for token in SENSITIVE_CENSUS_HINTS)
        else None
    )
    if role in {"tract_node_features_static", "tract_node_features_annual", "node_memory_history", "hazard_query_context"}:
        return True, "candidate_model_input", sensitivity
    return False, "not_a_feature_role", sensitivity


def classify_artifact(
    inspection: ArtifactInspection,
    repo_root: Path,
    cohort_ids: set[str],
    universe_ids: set[str],
    known_stage0_paths: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[Issue]]:
    issues: list[Issue] = []
    columns = inspection.columns
    key_frame = inspection.key_frame
    tract_columns = available_identity_columns(columns)
    tract_column_present = bool(tract_columns)
    time_columns = infer_time_columns(columns)
    source_endpoint = find_column(columns, SOURCE_ENDPOINT_CANDIDATES)
    target_endpoint = find_column(columns, TARGET_ENDPOINT_CANDIDATES)
    relation_column = find_column(columns, RELATION_COLUMN_CANDIDATES)
    node_id_column = find_column(columns, NODE_ID_CANDIDATES)
    target_columns = infer_target_columns(
        columns,
        excluded_columns=(source_endpoint, target_endpoint),
    )
    split_columns = infer_split_columns(columns)
    grain = infer_grain(
        columns,
        tract_column_present,
        source_endpoint,
        target_endpoint,
        node_id_column,
        time_columns,
    )
    roles = infer_roles(
        inspection.path,
        columns,
        grain,
        source_endpoint,
        target_endpoint,
        node_id_column,
        target_columns,
        split_columns,
        inspection.geometry_column,
    )
    primary_role = infer_primary_role(roles)
    dataset_family = infer_dataset_family(inspection.path)
    node_type = infer_node_type(inspection.path, columns)
    relation_type = infer_relation_type(inspection.path, columns, key_frame)

    cohort_relation = "not_applicable"
    unique_tract_count: int | None = None
    cohort_overlap_count: int | None = None
    missing_cohort_count: int | None = None
    outside_cohort_count: int | None = None
    identity_mismatch_count = 0
    missing_identity_count = 0
    duplicate_primary_key_count: int | None = None
    tract_key_columns = tract_columns

    normalized_zone_ids: pd.Series | None = None
    if key_frame is not None and tract_columns:
        (
            normalized_zone_ids,
            identity_mismatch_count,
            missing_identity_count,
            tract_key_columns,
        ) = derive_zone_ids_from_key_frame(key_frame)
        valid_ids = set(
            normalized_zone_ids[normalized_zone_ids.ne("")].astype(str).tolist()
        )
        unique_tract_count = len(valid_ids)
        cohort_overlap_count = len(valid_ids & cohort_ids)
        missing_cohort_count = len(cohort_ids - valid_ids)
        outside_cohort_count = len(valid_ids - cohort_ids)
        if valid_ids == cohort_ids:
            cohort_relation = "exact_484"
        elif cohort_ids.issubset(valid_ids):
            cohort_relation = "contains_484"
        elif valid_ids and valid_ids.issubset(cohort_ids):
            cohort_relation = "subset_of_484"
        elif valid_ids & cohort_ids:
            cohort_relation = "partial_overlap"
        elif valid_ids:
            cohort_relation = "disjoint"
        else:
            cohort_relation = "invalid_or_missing_ids"

        primary_key_columns = list(tract_key_columns) + list(time_columns)
        if primary_key_columns:
            key_copy = key_frame.copy()
            key_copy["__zone_id"] = normalized_zone_ids
            duplicate_columns = ["__zone_id"] + [
                column for column in time_columns if column in key_copy.columns
            ]
            duplicate_primary_key_count = int(
                key_copy[key_copy["__zone_id"].ne("")]
                .duplicated(duplicate_columns, keep=False)
                .sum()
            )

    endpoint_coverage: dict[str, Any] = {}
    if key_frame is not None and source_endpoint and target_endpoint:
        for endpoint_role, endpoint_column in (
            ("source", source_endpoint),
            ("target", target_endpoint),
        ):
            values = key_frame[endpoint_column].map(canonical_zone_id)
            valid = set(values[values.ne("")].astype(str))
            endpoint_coverage[endpoint_role] = {
                "column": endpoint_column,
                "canonical_tract_id_count": len(valid),
                "cohort_overlap_count": len(valid & cohort_ids),
                "outside_cohort_count": len(valid - cohort_ids),
            }

    integration_action = "needs_review"
    integration_status = "REVIEW"
    notes: list[str] = []

    if inspection.inspection_error:
        integration_action = "inspect_manually"
        integration_status = "REVIEW"
        notes.append(inspection.inspection_error)
    elif primary_role == "provenance_audit":
        integration_action = "register_provenance_only"
        integration_status = "READY"
    elif primary_role == "legacy_tensor_artifact":
        integration_action = "preserve_legacy_reference"
        integration_status = "REVIEW"
    elif primary_role == "edge_table":
        source_tract_count = int(
            endpoint_coverage.get("source", {}).get("canonical_tract_id_count", 0)
        )
        target_tract_count = int(
            endpoint_coverage.get("target", {}).get("canonical_tract_id_count", 0)
        )
        if source_tract_count and target_tract_count:
            integration_action = "induce_484_tract_subgraph_and_reindex"
            integration_status = "READY"
        elif source_tract_count or target_tract_count:
            integration_action = "filter_tract_endpoint_to_484_then_prune_orphan_nodes"
            integration_status = "READY"
        else:
            integration_action = "review_nontract_or_index_encoded_edge_endpoints"
            integration_status = "REVIEW"
    elif primary_role == "node_table" and node_type == "service_facility":
        integration_action = "preserve_then_prune_orphans_after_edge_filter"
        integration_status = "READY"
    elif tract_column_present:
        if identity_mismatch_count or missing_identity_count:
            integration_action = "repair_identity_before_integration"
            integration_status = "REVIEW"
        elif cohort_relation == "exact_484":
            integration_action = "validate_and_standardize_exact_484"
            integration_status = "READY"
        elif cohort_relation == "contains_484":
            integration_action = "filter_to_484_by_semijoin"
            integration_status = "READY"
        elif cohort_relation == "subset_of_484":
            integration_action = "left_join_with_observation_mask"
            integration_status = "READY"
            notes.append("Artifact covers only a subset of cohort tracts; preserve explicit observation masks.")
        elif cohort_relation == "partial_overlap":
            integration_action = "review_partial_coverage_then_mask_or_exclude"
            integration_status = "REVIEW"
        else:
            integration_action = "review_tract_identity_scope"
            integration_status = "REVIEW"
    elif primary_role in {"geography", "split_definition"}:
        integration_action = "register_and_validate"
        integration_status = "READY"
    elif primary_role in {"future_typed_node_memory", "auxiliary_or_unresolved"}:
        integration_action = "preserve_for_future_typed_integration"
        integration_status = "REVIEW"

    if duplicate_primary_key_count and grain in {"tract", "tract_year_or_epoch", "tract_month"}:
        integration_status = "REVIEW"
        notes.append(
            f"Observed {duplicate_primary_key_count} rows participating in duplicate inferred primary keys."
        )
    if identity_mismatch_count:
        issues.append(
            Issue(
                "WARNING",
                "identity_column_disagreement",
                f"{identity_mismatch_count} rows have disagreeing tract identity columns.",
                inspection.artifact_id,
            )
        )
    if missing_identity_count:
        issues.append(
            Issue(
                "WARNING",
                "missing_tract_identity",
                f"{missing_identity_count} rows have no valid tract identity.",
                inspection.artifact_id,
            )
        )

    relative_path = repo_relative(inspection.path, repo_root)
    stage0_verified = relative_path in known_stage0_paths
    # Stage 1 only treats sources already frozen by Stage 0 as mandatory. Other
    # discovered artifacts may remain in REVIEW without blocking the inventory;
    # Stage 2 will promote selected registry rows into its explicit required set.
    required_for_v0 = bool(stage0_verified)

    reserved_columns = set(
        tract_columns
        + time_columns
        + [
            column
            for column in (
                source_endpoint,
                target_endpoint,
                relation_column,
                node_id_column,
                inspection.geometry_column,
            )
            if column
        ]
        + target_columns
        + split_columns
    )
    feature_columns = [column for column in columns if column not in reserved_columns]

    registry_row = {
        "artifact_id": inspection.artifact_id,
        "dataset_family": dataset_family,
        "artifact_name": inspection.path.name,
        "source_path": relative_path,
        "documentation_path": nearest_documentation(inspection.path, repo_root),
        "file_format": inspection.file_format,
        "file_size_bytes": inspection.file_size_bytes,
        "modified_at_utc": inspection.modified_at_utc,
        "sha256": inspection.sha256,
        "row_count": inspection.row_count,
        "column_count": len(columns),
        "columns_json": json.dumps(columns, ensure_ascii=False),
        "dtypes_json": json.dumps(inspection.dtypes, ensure_ascii=False, sort_keys=True),
        "schema_fingerprint_sha256": inspection.schema_fingerprint_sha256,
        "geometry_column": inspection.geometry_column,
        "crs": inspection.crs,
        "grain": grain,
        "primary_role": primary_role,
        "ugnn_roles_json": json.dumps(roles, ensure_ascii=False),
        "node_type": node_type,
        "relation_type": relation_type,
        "tract_key_columns_json": json.dumps(tract_columns, ensure_ascii=False),
        "time_columns_json": json.dumps(time_columns, ensure_ascii=False),
        "source_endpoint_column": source_endpoint,
        "target_endpoint_column": target_endpoint,
        "relation_column": relation_column,
        "node_id_column": node_id_column,
        "target_columns_json": json.dumps(target_columns, ensure_ascii=False),
        "split_columns_json": json.dumps(split_columns, ensure_ascii=False),
        "feature_columns_json": json.dumps(feature_columns, ensure_ascii=False),
        "cohort_relation": cohort_relation,
        "source_unique_tract_count": unique_tract_count,
        "cohort_overlap_count": cohort_overlap_count,
        "missing_cohort_count": missing_cohort_count,
        "outside_cohort_count": outside_cohort_count,
        "identity_mismatch_count": identity_mismatch_count,
        "missing_identity_count": missing_identity_count,
        "duplicate_primary_key_count": duplicate_primary_key_count,
        "endpoint_coverage_json": json.dumps(endpoint_coverage, ensure_ascii=False, sort_keys=True),
        "integration_action": integration_action,
        "integration_status": integration_status,
        "stage0_verified_source": stage0_verified,
        "required_for_v0": required_for_v0,
        "notes": " | ".join(notes),
        "inspection_error": inspection.inspection_error,
    }

    feature_rows: list[dict[str, Any]] = []
    feature_roles = {
        "tract_node_features_static",
        "tract_node_features_annual",
        "node_memory_history",
        "hazard_query_context",
    }
    selected_feature_role = next((role for role in roles if role in feature_roles), None)
    if selected_feature_role:
        for column in feature_columns:
            default_input, reason, sensitivity = feature_candidate_status(
                column,
                selected_feature_role,
            )
            feature_rows.append(
                {
                    "feature_id": f"{inspection.artifact_id}::{column}",
                    "artifact_id": inspection.artifact_id,
                    "dataset_family": dataset_family,
                    "source_path": relative_path,
                    "source_column": column,
                    "dtype": inspection.dtypes.get(column, "unknown"),
                    "ugnn_role": selected_feature_role,
                    "node_type": node_type or "census_tract",
                    "temporal_grain": grain,
                    "default_model_input": default_input,
                    "default_input_reason": reason,
                    "sensitivity_group": sensitivity,
                    "integration_status": integration_status,
                }
            )

    relation_rows: list[dict[str, Any]] = []
    if "edge_table" in roles:
        relation_rows.append(
            {
                "relation_candidate_id": inspection.artifact_id,
                "artifact_id": inspection.artifact_id,
                "source_path": relative_path,
                "relation_type": relation_type,
                "source_endpoint_column": source_endpoint,
                "target_endpoint_column": target_endpoint,
                "relation_column": relation_column,
                "edge_attribute_columns_json": json.dumps(feature_columns, ensure_ascii=False),
                "integration_action": integration_action,
                "integration_status": integration_status,
            }
        )

    return registry_row, feature_rows, relation_rows, issues


# ---------------------------------------------------------------------------
# Output contracts
# ---------------------------------------------------------------------------


def build_schema_document() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": 1,
        "dataset_registry": {
            "primary_key": ["artifact_id"],
            "description": (
                "One row per discovered model-facing source artifact. The registry "
                "records immutable source identity, schema, inferred data grain, UGNN "
                "roles, 484-cohort relationship, and the later integration action."
            ),
            "integration_status_values": ["READY", "REVIEW"],
            "cohort_relation_values": [
                "exact_484",
                "contains_484",
                "subset_of_484",
                "partial_overlap",
                "disjoint",
                "invalid_or_missing_ids",
                "not_applicable",
            ],
        },
        "feature_candidate_registry": {
            "primary_key": ["feature_id"],
            "description": (
                "One row per candidate feature column. Precomputed percentile and "
                "z-score columns are retained for reproduction but disabled by default "
                "so transformations can be fitted on training data only."
            ),
        },
        "relation_candidate_registry": {
            "primary_key": ["relation_candidate_id"],
            "description": (
                "One row per candidate edge artifact, including endpoint columns, "
                "relation identity, edge attributes, and induced-subgraph action."
            ),
        },
    }


def build_report(
    registry: pd.DataFrame,
    feature_registry: pd.DataFrame,
    relation_registry: pd.DataFrame,
    issues: Sequence[Issue],
    status: str,
) -> str:
    status_counts = registry["integration_status"].value_counts().to_dict() if not registry.empty else {}
    role_counts = registry["primary_role"].value_counts().to_dict() if not registry.empty else {}
    family_counts = registry["dataset_family"].value_counts().to_dict() if not registry.empty else {}
    lines = [
        "# VILLE_IA unified 484 — Stage 1 registry report",
        "",
        f"- Status: **{status}**",
        f"- Artifacts registered: **{len(registry)}**",
        f"- Candidate feature columns: **{len(feature_registry)}**",
        f"- Candidate relation artifacts: **{len(relation_registry)}**",
        f"- Issues recorded: **{len(issues)}**",
        "",
        "## Integration status",
        "",
    ]
    for key, value in sorted(status_counts.items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Primary UGNN roles", ""])
    for key, value in sorted(role_counts.items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Dataset families", ""])
    for key, value in sorted(family_counts.items()):
        lines.append(f"- `{key}`: {value}")

    review = registry[registry["integration_status"] == "REVIEW"] if not registry.empty else registry
    lines.extend(["", "## Artifacts requiring review", ""])
    if review.empty:
        lines.append("None.")
    else:
        for _, row in review.sort_values("source_path").iterrows():
            lines.append(
                f"- `{row['source_path']}` — {row['primary_role']} — "
                f"{row['integration_action']}"
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Stage 1 does not merge values. `READY` means the artifact has a clear "
            "model-facing contract for the later compiler. `REVIEW` means the "
            "artifact remains inventoried but must not enter the model automatically.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    release_root = resolve_from_repo(args.release_root, repo_root)
    registry_dir = resolve_from_repo(args.output_dir, repo_root)
    audit_path = resolve_from_repo(args.stage0_audit, repo_root)

    stage0_audit, _, cohort_ids, universe_ids, issues = verify_stage0_contract(
        audit_path,
        repo_root,
    )

    configured_scan_roots = (
        tuple(Path(value) for value in args.scan_root)
        if args.scan_root
        else DEFAULT_SCAN_ROOTS
    )
    discovered, excluded_scan_entries, discovery_issues = discover_candidate_files(
        repo_root,
        configured_scan_roots,
        release_root,
    )
    issues.extend(discovery_issues)

    # Stage 0 already validated these sources, so include them even if a generic
    # scan rule would otherwise omit one.
    known_paths = stage0_known_artifact_paths(stage0_audit, repo_root)
    all_paths = {
        str(path.resolve()): path
        for path in [*discovered, *known_paths]
        if path.exists() and path.suffix.casefold() in SUPPORTED_EXTENSIONS
    }
    ordered_paths = sorted(all_paths.values(), key=lambda item: repo_relative(item, repo_root))
    known_relative_paths = {repo_relative(path, repo_root) for path in known_paths if path.exists()}

    registry_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    relation_rows: list[dict[str, Any]] = []

    for index, path in enumerate(ordered_paths, start=1):
        print(f"[{index}/{len(ordered_paths)}] Inspecting {repo_relative(path, repo_root)}")
        inspection = inspect_artifact(
            path,
            repo_root,
            hash_mode=args.hash_mode,
            max_geojson_bytes=args.max_geojson_bytes,
        )
        registry_row, artifact_features, artifact_relations, artifact_issues = classify_artifact(
            inspection,
            repo_root,
            cohort_ids,
            universe_ids,
            known_relative_paths,
        )
        registry_rows.append(registry_row)
        feature_rows.extend(artifact_features)
        relation_rows.extend(artifact_relations)
        issues.extend(artifact_issues)

    registry = pd.DataFrame(registry_rows)
    if not registry.empty:
        registry = registry.sort_values(
            ["required_for_v0", "dataset_family", "source_path"],
            ascending=[False, True, True],
            kind="stable",
        ).reset_index(drop=True)
    feature_registry = pd.DataFrame(feature_rows)
    if not feature_registry.empty:
        feature_registry = feature_registry.sort_values(
            ["dataset_family", "source_path", "source_column"],
            kind="stable",
        ).reset_index(drop=True)
    relation_registry = pd.DataFrame(relation_rows)
    if not relation_registry.empty:
        relation_registry = relation_registry.sort_values("source_path", kind="stable").reset_index(drop=True)

    unresolved = (
        registry[registry["integration_status"] == "REVIEW"].copy()
        if not registry.empty
        else registry.copy()
    )
    excluded_scan = pd.DataFrame(excluded_scan_entries)

    required_review_count = int(
        (
            (registry["required_for_v0"].astype(bool))
            & (registry["integration_status"] != "READY")
        ).sum()
    ) if not registry.empty else 0
    fail_issues = [issue for issue in issues if issue.severity == "FAIL"]
    review_count = int(len(unresolved))
    if fail_issues or required_review_count:
        status = "FAIL"
    elif review_count or any(issue.severity == "WARNING" for issue in issues):
        status = "PASS_WITH_REVIEW"
    else:
        status = "PASS"

    registry_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "dataset_registry_csv": registry_dir / "dataset_registry.csv",
        "dataset_registry_parquet": registry_dir / "dataset_registry.parquet",
        "feature_registry_csv": registry_dir / "feature_candidate_registry.csv",
        "feature_registry_parquet": registry_dir / "feature_candidate_registry.parquet",
        "relation_registry_csv": registry_dir / "relation_candidate_registry.csv",
        "relation_registry_parquet": registry_dir / "relation_candidate_registry.parquet",
        "unresolved_csv": registry_dir / "unresolved_artifacts.csv",
        "excluded_scan_csv": registry_dir / "excluded_scan_paths.csv",
        "schema": registry_dir / "registry_schema.json",
        "report": registry_dir / "stage1_registry_report.md",
        "audit": registry_dir / "stage1_registry_audit.json",
    }

    atomic_write_csv(registry, outputs["dataset_registry_csv"])
    atomic_write_parquet(registry, outputs["dataset_registry_parquet"])
    atomic_write_csv(feature_registry, outputs["feature_registry_csv"])
    atomic_write_parquet(feature_registry, outputs["feature_registry_parquet"])
    atomic_write_csv(relation_registry, outputs["relation_registry_csv"])
    atomic_write_parquet(relation_registry, outputs["relation_registry_parquet"])
    atomic_write_csv(unresolved, outputs["unresolved_csv"])
    atomic_write_csv(excluded_scan, outputs["excluded_scan_csv"])
    atomic_write_json(outputs["schema"], build_schema_document())
    atomic_write_text(
        outputs["report"],
        build_report(registry, feature_registry, relation_registry, issues, status),
    )

    audit_payload = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "generated_at_utc": utc_now_iso(),
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "pyarrow_version": pa.__version__,
        },
        "stage0_contract": {
            "audit_path": repo_relative(audit_path, repo_root),
            "audit_sha256": sha256_file(audit_path),
            "cohort_count": len(cohort_ids),
            "universe_count": len(universe_ids),
            "status": stage0_audit.get("status"),
        },
        "scan": {
            "roots": [repo_relative(resolve_from_repo(root, repo_root), repo_root) for root in configured_scan_roots],
            "discovered_candidate_count": len(discovered),
            "known_stage0_source_count": len(known_paths),
            "registered_artifact_count": len(registry),
            "excluded_scan_path_count": len(excluded_scan),
            "hash_mode": args.hash_mode,
        },
        "registry_summary": {
            "integration_status_counts": registry["integration_status"].value_counts().to_dict() if not registry.empty else {},
            "primary_role_counts": registry["primary_role"].value_counts().to_dict() if not registry.empty else {},
            "dataset_family_counts": registry["dataset_family"].value_counts().to_dict() if not registry.empty else {},
            "required_for_v0_count": int(registry["required_for_v0"].sum()) if not registry.empty else 0,
            "required_for_v0_review_count": required_review_count,
            "feature_candidate_count": len(feature_registry),
            "relation_candidate_count": len(relation_registry),
            "unresolved_artifact_count": review_count,
        },
        "issues": [issue.as_dict() for issue in issues],
        "outputs": {},
    }

    # Record output hashes only after all pre-audit files have been finalized.
    for name, path in outputs.items():
        if name == "audit":
            continue
        audit_payload["outputs"][name] = {
            "path": repo_relative(path, repo_root),
            "sha256": sha256_file(path),
            "row_count": (
                len(registry)
                if "dataset_registry" in name
                else len(feature_registry)
                if "feature_registry" in name
                else len(relation_registry)
                if "relation_registry" in name
                else len(unresolved)
                if name == "unresolved_csv"
                else len(excluded_scan)
                if name == "excluded_scan_csv"
                else None
            ),
        }
    atomic_write_json(outputs["audit"], audit_payload)

    print(
        f"{status}: registered {len(registry)} artifacts, "
        f"{len(feature_registry)} feature candidates, and "
        f"{len(relation_registry)} relation candidates."
    )
    print(f"Audit: {repo_relative(outputs['audit'], repo_root)}")
    if status == "FAIL":
        return 1
    if status == "PASS_WITH_REVIEW" and args.strict:
        print("Strict mode treats PASS_WITH_REVIEW as a failure.", file=sys.stderr)
        return 1
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Repository root. Defaults to the current working directory.",
    )
    parser.add_argument(
        "--release-root",
        default=str(DEFAULT_RELEASE_ROOT),
        help="Unified release root relative to the repository.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_REGISTRY_DIR),
        help="Stage 1 registry output directory.",
    )
    parser.add_argument(
        "--stage0-audit",
        default=str(DEFAULT_STAGE0_AUDIT),
        help="Frozen Stage 0 cohort audit.",
    )
    parser.add_argument(
        "--scan-root",
        action="append",
        default=[],
        help=(
            "Additional/override scan root. Repeat for multiple roots. When omitted, "
            "the script scans data/ and the frozen benchmark output root."
        ),
    )
    parser.add_argument(
        "--hash-mode",
        choices=("sha256", "none"),
        default="sha256",
        help="Whether to hash every registered source artifact.",
    )
    parser.add_argument(
        "--max-geojson-bytes",
        type=int,
        default=50 * 1024 * 1024,
        help="Maximum GeoJSON size to inspect with GeoPandas.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return nonzero when any artifact remains in REVIEW status.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        if os.environ.get("VILLE_IA_DEBUG") == "1":
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
