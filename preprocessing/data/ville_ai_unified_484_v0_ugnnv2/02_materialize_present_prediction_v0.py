#!/usr/bin/env python3
"""
Materialize the curated ``present_prediction_v0`` profile into a deterministic,
model-independent 484-tract data release.

Repository target
-----------------
    data/ville_ai_unified_484_v0_ugnnv2/
        02_materialize_present_prediction_v0.py

Stage 01b decides which datasets and features are authoritative and enabled.
This Stage 02 compiler executes that contract. It does not rediscover sources,
fit scalers, impute values, train a model, or change cohort membership.

The compiler produces:

* canonical tract nodes and GeoParquet geometry;
* a 484-row static feature table;
* raw and as-of heat-island snapshot tables;
* raw monthly observation history and a causal lag-1 view;
* a separate water/drainage target table;
* frozen split assignments induced onto the 484-tract cohort;
* a target/origin supervision index for a configurable forecast horizon;
* feature-availability masks, quality summaries, and source-quality flags;
* feature/dataset dictionaries, full provenance, hashes, and a fail-fast audit.

The default forecast contract is one month ahead:

    history cutoff month t-1  ->  prediction issued at start of target month t
    ->  target observations accumulated during month t

Monthly history is never joined contemporaneously to its own target month.
Year-labelled snapshots are conservatively treated as available on January 1
of the following year by default. This release-lag assumption is explicit and
configurable; the raw snapshot table is always preserved unchanged.

Typical execution
-----------------
    python data/ville_ai_unified_484_v0_ugnnv2/\
        02_materialize_present_prediction_v0.py

Dependencies
------------
    pandas, numpy, pyarrow, geopandas, shapely
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tarfile
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import pyarrow
except ImportError as exc:  # pragma: no cover - environment failure
    raise SystemExit(
        "Missing dependency. Install pandas, numpy, pyarrow, geopandas, and "
        "shapely in the active environment."
    ) from exc


SCRIPT_NAME = "02_materialize_present_prediction_v0.py"
SCRIPT_VERSION = "1.0.3"
SCHEMA_VERSION = "1.1"
PROFILE_NAME = "present_prediction_v0"

EXPECTED_TRACTS = 484
EXPECTED_MONTHS = 53
EXPECTED_TARGET_ROWS = EXPECTED_TRACTS * EXPECTED_MONTHS
EXPECTED_ENABLED_DATASETS = 26
EXPECTED_ENABLED_FEATURES = 123
EXPECTED_ENABLED_RELATIONS = 0
CMA_PREFIX = "462"

DEFAULT_RELEASE_ROOT = Path("data/ville_ai_unified_484_v0_ugnnv2")
DEFAULT_REGISTRY_ROOT = DEFAULT_RELEASE_ROOT / "registry"
DEFAULT_PROFILE_DIR = DEFAULT_REGISTRY_ROOT / "profiles" / PROFILE_NAME
DEFAULT_CURATION_AUDIT = DEFAULT_REGISTRY_ROOT / "curation_audit.json"
DEFAULT_OUTPUT_ROOT = DEFAULT_RELEASE_ROOT / "materialized" / PROFILE_NAME
DEFAULT_ARCHIVE_PATH = (
    DEFAULT_RELEASE_ROOT / "materialized" / f"{PROFILE_NAME}_bundle.tar.gz"
)

DEFAULT_FORECAST_HORIZON_MONTHS = 1
DEFAULT_SNAPSHOT_RELEASE_LAG_YEARS = 1

IDENTIFIER_OUTPUT_COLUMNS = (
    "zone_id",
    "CTUID",
    "CTNAME",
    "DGUID",
    "benchmark_tract_index",
)

STATIC_MODEL_ROLES = {"tract_static_features", "geography_and_population"}
STATIC_TEMPORAL_ROLES = {"static_snapshot"}
HISTORY_MODEL_ROLE = "node_memory_history"
SNAPSHOT_MODEL_ROLE = "tract_snapshot_features"
TARGET_MODEL_ROLE = "target"
SPLIT_MODEL_ROLE = "split_definition"

QUALITY_EXACT_COLUMNS = {
    "has_positive_population",
    "canopy_mhc_valid_coverage_fraction",
    "canopy_mhc_coverage_quality",
    "canopy_height_features_reliable",
    "canopy_height_warning_present",
    "canopy_height_warning_pixel_count",
    "canopy_mask_rasterization_ratio",
    "canopy_ge_3m_materially_exceeds_vector_mask",
    "valid_elevation_pixel_count",
    "valid_slope_pixel_count",
    "elevation_coverage_fraction",
    "slope_coverage_fraction",
    "heat_layer_coverage_fraction",
    "heat_layer_coverage_status",
    "heat_layer_has_coverage",
    "heat_layer_full_coverage",
    "class_area_partition_difference_m2",
}
QUALITY_COLUMN_PATTERN = re.compile(
    r"(?:quality|coverage|reliable|warning|(?:^|_)valid(?:_|$)|"
    r"(?:^|_)available(?:_|$)|(?:^|_)status(?:_|$)|(?:^|_)flag(?:_|$))",
    flags=re.IGNORECASE,
)


class MaterializationError(RuntimeError):
    """Raised when a frozen materialization contract is violated."""


@dataclass(slots=True)
class SourceRecord:
    artifact_id: str
    canonical_name: str
    source_path: str
    source_sha256: str
    input_row_count: int
    selected_row_count: int
    selected_feature_count: int
    model_role: str
    temporal_role: str
    cohort_action: str
    source_audit_path: str | None
    source_audit_status: str | None
    identity_columns: list[str] = field(default_factory=list)
    time_column: str | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "canonical_name": self.canonical_name,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "input_row_count": self.input_row_count,
            "selected_row_count": self.selected_row_count,
            "selected_feature_count": self.selected_feature_count,
            "model_role": self.model_role,
            "temporal_role": self.temporal_role,
            "cohort_action": self.cohort_action,
            "source_audit_path": self.source_audit_path,
            "source_audit_status": self.source_audit_status,
            "identity_columns": self.identity_columns,
            "time_column": self.time_column,
            "notes": self.notes,
        }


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
    if isinstance(value, pd.Period):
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


def atomic_write_geoparquet(frame: gpd.GeoDataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def parse_json_list(value: Any) -> list[str]:
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value).strip()
    if not text:
        return []
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise MaterializationError(f"Expected JSON list, observed {type(parsed).__name__}.")
    return [str(item) for item in parsed]


def bool_value(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip().casefold() in {"true", "1", "yes", "y", "enabled", "required"}


def bool_series(series: pd.Series) -> pd.Series:
    return series.map(bool_value).astype(bool)


def resolve_repo_path(repo_root: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else repo_root / path


def relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def find_column(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    *,
    required: bool = False,
) -> str | None:
    folded = {str(column).casefold(): str(column) for column in frame.columns}
    for candidate in candidates:
        if candidate.casefold() in folded:
            return folded[candidate.casefold()]
    if required:
        raise MaterializationError(
            f"None of the required columns {tuple(candidates)} were found. "
            f"Observed: {tuple(str(column) for column in frame.columns)}"
        )
    return None


def ensure_unique_columns(frame: pd.DataFrame, label: str) -> None:
    duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
    if duplicates:
        raise MaterializationError(f"{label} contains duplicate columns: {duplicates[:20]}")


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input table not found: {path}")
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        frame = pd.read_csv(path, low_memory=False)
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        raise MaterializationError(f"Unsupported tabular input format: {path}")
    ensure_unique_columns(frame, str(path))
    return frame


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON input not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise MaterializationError(f"Expected JSON object in {path}.")
    return payload


def status_from_json(payload: Mapping[str, Any]) -> str | None:
    for key in ("status", "overall_status", "validation_status"):
        value = payload.get(key)
        if value is not None:
            return str(value)
    return None


def canonical_status(value: str | None) -> str | None:
    if value is None:
        return None
    return str(value).strip().upper().replace("-", "_").replace(" ", "_")


def verify_json_audit(path: Path, *, required_pass: bool) -> str | None:
    payload = read_json(path)
    status = canonical_status(status_from_json(payload))
    if required_pass and status not in {"PASS", "PASSED"}:
        raise MaterializationError(
            f"Required source audit is not PASS: {path} (status={status!r})."
        )
    return status


def output_metadata(
    path: Path,
    row_count: int | None = None,
    *,
    recorded_path: str | Path | None = None,
) -> dict[str, Any]:
    """Describe a materialized file while separating I/O and recorded paths.

    ``path`` is the file that currently exists and is hashed. During the atomic
    build this is normally inside the staging directory. ``recorded_path`` is
    the durable path that downstream consumers should use after the staging
    directory is renamed into the final release directory.
    """

    payload: dict[str, Any] = {
        "path": str(recorded_path if recorded_path is not None else path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }
    if row_count is not None:
        payload["row_count"] = int(row_count)
    return payload


def final_output_path(
    staging_path: Path,
    *,
    staging_root: Path,
    final_output_root: Path,
) -> Path:
    """Map a staging-tree path to its durable final-release path."""

    try:
        relative = staging_path.relative_to(staging_root)
    except ValueError as exc:
        raise MaterializationError(
            f"Output path is not inside the staging tree: {staging_path}"
        ) from exc
    return final_output_root / relative


def create_tar_gz(source_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_name(f".{archive_path.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    with tarfile.open(temporary, "w:gz") as archive:
        for path in sorted(source_dir.rglob("*"), key=lambda item: str(item)):
            if path.is_file():
                arcname = Path(source_dir.name) / path.relative_to(source_dir)
                archive.add(path, arcname=str(arcname), recursive=False)
    temporary.replace(archive_path)


# ---------------------------------------------------------------------------
# Census-tract identity normalization (same contract as frozen Stage 0)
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


def canonical_dguid(zone_id: str) -> str:
    if not re.fullmatch(r"\d{7}\.\d{2}", zone_id):
        raise MaterializationError(f"Invalid canonical zone_id: {zone_id!r}")
    return f"2021S0507{zone_id}"


def derive_zone_ids(
    frame: pd.DataFrame,
    *,
    source_label: str,
) -> tuple[pd.Series, list[str]]:
    """Resolve canonical tract IDs without treating short tract names as global IDs.

    DGUID, zone_id/unit_id, and CTUID are globally identifying fields. CTNAME,
    geo_name, and Claudia's ct_2021 are only local tract-name representations.
    When a strong identifier exists, local names are checked only against the
    suffix of the resolved CTUID. They must never be prefixed with Montréal's
    CMA code across a province- or Canada-wide source.
    """

    strong_identity_series: dict[str, pd.Series] = {}
    for column_name in (
        find_column(frame, ("DGUID", "dguid", "statcan_dguid")),
        find_column(frame, ("zone_id", "unit_id")),
        find_column(frame, ("CTUID", "ctuid")),
    ):
        if column_name and column_name not in strong_identity_series:
            strong_identity_series[column_name] = frame[column_name].map(canonical_zone_id)

    used_columns: list[str] = list(strong_identity_series)

    if strong_identity_series:
        identity_frame = pd.DataFrame(strong_identity_series, index=frame.index)
        missing_mask = identity_frame.eq("").all(axis=1)
        if missing_mask.any():
            raise MaterializationError(
                f"{source_label} has {int(missing_mask.sum())} rows without a valid "
                "strong tract identity."
            )

        disagreements: list[Any] = []
        for index, row in identity_frame.iterrows():
            observed = {str(value) for value in row.tolist() if str(value)}
            if len(observed) > 1:
                disagreements.append(index)
        if disagreements:
            raise MaterializationError(
                f"{source_label} has {len(disagreements)} rows whose strong identity "
                f"columns disagree. Examples: {disagreements[:20]}"
            )

        canonical = (
            identity_frame.replace("", pd.NA).bfill(axis=1).iloc[:, 0].astype("string")
        )

        # CTNAME/geo_name are only the local six-character tract-name suffix.
        # Validate them against the resolved global identifier when parseable.
        for weak_column in (
            find_column(frame, ("CTNAME", "ctname")),
            find_column(frame, ("geo_name",)),
        ):
            if not weak_column or weak_column in used_columns:
                continue
            weak_names = frame[weak_column].map(canonical_ctname).astype("string")
            parseable = weak_names.ne("")
            mismatch = parseable & weak_names.ne(canonical.str[-7:])
            if mismatch.any():
                examples = mismatch[mismatch].index.tolist()[:20]
                raise MaterializationError(
                    f"{source_label} has {int(mismatch.sum())} rows whose {weak_column} "
                    f"does not match the resolved tract-name suffix. Examples: {examples}"
                )
            used_columns.append(weak_column)

        # Claudia's ct_2021 is also a local tract name, but all Claudia tables
        # are explicitly scoped to Montréal. Validate it as a suffix if present.
        ct_2021_column = find_column(frame, ("ct_2021",))
        if ct_2021_column and ct_2021_column not in used_columns:
            weak_names = frame[ct_2021_column].map(canonical_ctname).astype("string")
            parseable = weak_names.ne("")
            mismatch = parseable & weak_names.ne(canonical.str[-7:])
            if mismatch.any():
                examples = mismatch[mismatch].index.tolist()[:20]
                raise MaterializationError(
                    f"{source_label} has {int(mismatch.sum())} rows whose ct_2021 "
                    f"does not match the resolved tract-name suffix. Examples: {examples}"
                )
            used_columns.append(ct_2021_column)

        return canonical, used_columns

    # No globally identifying field exists. Claudia's ct_2021 and explicit
    # CTNAME fields may be resolved with the known Montréal CMA prefix.
    weak_identity_series: dict[str, pd.Series] = {}
    ct_2021_column = find_column(frame, ("ct_2021",))
    if ct_2021_column:
        weak_identity_series[ct_2021_column] = frame[ct_2021_column].map(
            lambda value: (
                f"{CMA_PREFIX}{canonical_ctname(value)}"
                if canonical_ctname(value)
                else ""
            )
        )

    ctname_column = find_column(frame, ("CTNAME", "ctname"))
    if ctname_column and ctname_column not in weak_identity_series:
        weak_identity_series[ctname_column] = frame[ctname_column].map(
            lambda value: (
                f"{CMA_PREFIX}{canonical_ctname(value)}"
                if canonical_ctname(value)
                else ""
            )
        )

    if not weak_identity_series:
        raise MaterializationError(
            f"No safe tract identity column found in {source_label}. Expected a global "
            "DGUID/statcan_dguid, zone_id/unit_id, or CTUID field; Montréal-scoped "
            "tables may alternatively provide ct_2021 or CTNAME."
        )

    identity_frame = pd.DataFrame(weak_identity_series, index=frame.index)
    missing_mask = identity_frame.eq("").all(axis=1)
    if missing_mask.any():
        raise MaterializationError(
            f"{source_label} has {int(missing_mask.sum())} rows without a valid tract identity."
        )

    disagreements: list[Any] = []
    for index, row in identity_frame.iterrows():
        observed = {str(value) for value in row.tolist() if str(value)}
        if len(observed) > 1:
            disagreements.append(index)
    if disagreements:
        raise MaterializationError(
            f"{source_label} has {len(disagreements)} rows whose local identity "
            f"columns disagree. Examples: {disagreements[:20]}"
        )

    canonical = (
        identity_frame.replace("", pd.NA).bfill(axis=1).iloc[:, 0].astype("string")
    )
    return canonical, list(identity_frame.columns)


# ---------------------------------------------------------------------------
# Registry and profile contract
# ---------------------------------------------------------------------------


def verify_curation_contract(
    repo_root: Path,
    curation_audit_path: Path,
    profile_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    audit = read_json(curation_audit_path)
    if canonical_status(status_from_json(audit)) != "PASS":
        raise MaterializationError(
            f"Stage 01b curation audit is not PASS: {curation_audit_path}"
        )

    profile_paths = {
        "profile_datasets": profile_dir / f"{PROFILE_NAME}_datasets.csv",
        "profile_features": profile_dir / f"{PROFILE_NAME}_features.csv",
        "profile_relations": profile_dir / f"{PROFILE_NAME}_relations.csv",
        "profile_json": profile_dir / f"{PROFILE_NAME}_profile.json",
    }
    outputs = audit.get("outputs", {})
    for key, path in profile_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Curated profile artifact missing: {path}")
        expected = outputs.get(key, {}).get("sha256")
        if expected:
            observed = sha256_file(path)
            if observed != expected:
                raise MaterializationError(
                    f"Curated profile hash changed for {path}: expected {expected}, observed {observed}."
                )

    datasets = pd.read_csv(profile_paths["profile_datasets"], low_memory=False)
    features = pd.read_csv(profile_paths["profile_features"], low_memory=False)
    relations = pd.read_csv(profile_paths["profile_relations"], low_memory=False)
    profile = read_json(profile_paths["profile_json"])

    for label, frame in (
        ("profile datasets", datasets),
        ("profile features", features),
        ("profile relations", relations),
    ):
        ensure_unique_columns(frame, label)

    return audit, datasets, features, relations, profile


def select_enabled_contract(
    datasets: pd.DataFrame,
    features: pd.DataFrame,
    relations: pd.DataFrame,
    *,
    expected_datasets: int,
    expected_features: int,
    expected_relations: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required_dataset_columns = {
        "artifact_id",
        "canonical_name",
        "source_path",
        "current_sha256",
        "sha256",
        "present_prediction_v0_enabled",
        "present_prediction_v0_mode",
        "model_role",
        "temporal_role",
        "cohort_action",
        "source_audit_path",
        "source_dictionary_path",
        "target_columns_json",
        "split_columns_json",
        "feature_columns_json",
    }
    missing = sorted(required_dataset_columns - set(datasets.columns))
    if missing:
        raise MaterializationError(f"Dataset profile missing required columns: {missing}")

    required_feature_columns = {
        "feature_id",
        "artifact_id",
        "source_column",
        "present_prediction_v0_enabled",
        "dataset_model_role",
        "dataset_temporal_role",
        "availability_constraint",
    }
    missing = sorted(required_feature_columns - set(features.columns))
    if missing:
        raise MaterializationError(f"Feature profile missing required columns: {missing}")

    enabled_datasets = datasets[bool_series(datasets["present_prediction_v0_enabled"])].copy()
    enabled_features = features[bool_series(features["present_prediction_v0_enabled"])].copy()
    enabled_relations = relations[
        bool_series(relations["present_prediction_v0_enabled"])
        if "present_prediction_v0_enabled" in relations.columns
        else pd.Series(False, index=relations.index)
    ].copy()

    if len(enabled_datasets) != expected_datasets:
        raise MaterializationError(
            f"Expected {expected_datasets} enabled datasets, observed {len(enabled_datasets)}."
        )
    if len(enabled_features) != expected_features:
        raise MaterializationError(
            f"Expected {expected_features} enabled features, observed {len(enabled_features)}."
        )
    if len(enabled_relations) != expected_relations:
        raise MaterializationError(
            f"Expected {expected_relations} enabled relations, observed {len(enabled_relations)}."
        )

    if enabled_datasets["artifact_id"].duplicated().any():
        raise MaterializationError("Enabled dataset artifact IDs are not unique.")
    if enabled_features["feature_id"].duplicated().any():
        raise MaterializationError("Enabled feature IDs are not unique.")
    if enabled_features["source_column"].duplicated().any():
        duplicates = enabled_features.loc[
            enabled_features["source_column"].duplicated(keep=False), "source_column"
        ].tolist()
        raise MaterializationError(
            "Enabled output feature names are not globally unique: "
            f"{duplicates[:20]}"
        )

    dataset_ids = set(enabled_datasets["artifact_id"].astype(str))
    orphan_features = sorted(set(enabled_features["artifact_id"].astype(str)) - dataset_ids)
    if orphan_features:
        raise MaterializationError(
            f"Enabled features reference non-enabled datasets: {orphan_features[:20]}"
        )

    return enabled_datasets, enabled_features, enabled_relations


def dataset_row_by_role(
    enabled_datasets: pd.DataFrame,
    role: str,
    *,
    exactly_one: bool = True,
) -> pd.Series | pd.DataFrame:
    rows = enabled_datasets[enabled_datasets["model_role"].astype(str).eq(role)]
    if exactly_one:
        if len(rows) != 1:
            raise MaterializationError(
                f"Expected exactly one enabled dataset with model_role={role!r}; observed {len(rows)}."
            )
        return rows.iloc[0]
    return rows


def dataset_row_by_canonical_name(
    enabled_datasets: pd.DataFrame,
    canonical_name: str,
) -> pd.Series:
    rows = enabled_datasets[
        enabled_datasets["canonical_name"].astype(str).eq(canonical_name)
    ]
    if len(rows) != 1:
        raise MaterializationError(
            f"Expected exactly one enabled dataset named {canonical_name!r}; observed {len(rows)}."
        )
    return rows.iloc[0]


def optional_dataset_row_by_canonical_name(
    enabled_datasets: pd.DataFrame,
    canonical_name: str,
) -> pd.Series | None:
    rows = enabled_datasets[
        enabled_datasets["canonical_name"].astype(str).eq(canonical_name)
    ]
    if len(rows) > 1:
        raise MaterializationError(
            f"Expected at most one enabled dataset named {canonical_name!r}; observed {len(rows)}."
        )
    return None if rows.empty else rows.iloc[0]


def expected_source_hash(row: pd.Series) -> str:
    for column in ("current_sha256", "sha256"):
        value = row.get(column)
        if value is not None and not pd.isna(value) and str(value).strip():
            return str(value).strip()
    raise MaterializationError(
        f"No source hash recorded for enabled artifact {row.get('artifact_id')!r}."
    )


def verify_enabled_sources(
    repo_root: Path,
    enabled_datasets: pd.DataFrame,
) -> dict[str, tuple[Path, str | None]]:
    verified: dict[str, tuple[Path, str | None]] = {}
    for _, row in enabled_datasets.iterrows():
        artifact_id = str(row["artifact_id"])
        path = resolve_repo_path(repo_root, row["source_path"])
        if not path.exists():
            raise FileNotFoundError(f"Enabled source missing: {path}")
        observed = sha256_file(path)
        expected = expected_source_hash(row)
        if observed != expected:
            raise MaterializationError(
                f"Enabled source hash mismatch for {path}: expected {expected}, observed {observed}."
            )

        audit_status: str | None = None
        audit_value = row.get("source_audit_path")
        if audit_value is not None and not pd.isna(audit_value) and str(audit_value).strip():
            audit_path = resolve_repo_path(repo_root, audit_value)
            if not audit_path.exists():
                raise FileNotFoundError(
                    f"Referenced source audit missing for {artifact_id}: {audit_path}"
                )
            payload = read_json(audit_path)
            audit_status = canonical_status(status_from_json(payload))
            if audit_status is not None and audit_status not in {"PASS", "PASSED"}:
                raise MaterializationError(
                    f"Enabled source audit is not PASS for {artifact_id}: "
                    f"{audit_path} (status={audit_status})."
                )
        verified[artifact_id] = (path, audit_status)
    return verified


# ---------------------------------------------------------------------------
# Alignment and feature conversion
# ---------------------------------------------------------------------------


def load_cohort(path: Path, *, expected_tracts: int) -> pd.DataFrame:
    cohort = pd.read_parquet(path)
    ensure_unique_columns(cohort, str(path))
    required = {"zone_id", "CTUID", "CTNAME", "DGUID", "benchmark_tract_index"}
    missing = sorted(required - set(cohort.columns))
    if missing:
        raise MaterializationError(f"Frozen cohort missing required columns: {missing}")

    cohort = cohort.copy()
    cohort["zone_id"] = cohort["zone_id"].map(canonical_zone_id).astype("string")
    if cohort["zone_id"].eq("").any() or cohort["zone_id"].isna().any():
        raise MaterializationError("Frozen cohort contains invalid zone_id values.")
    if len(cohort) != expected_tracts or cohort["zone_id"].nunique() != expected_tracts:
        raise MaterializationError(
            f"Frozen cohort expected {expected_tracts} unique tracts; observed "
            f"{len(cohort)} rows and {cohort['zone_id'].nunique()} unique IDs."
        )
    if cohort["zone_id"].duplicated().any():
        raise MaterializationError("Frozen cohort zone_id is not unique.")

    cohort["benchmark_tract_index"] = pd.to_numeric(
        cohort["benchmark_tract_index"], errors="raise"
    ).astype("int64")
    cohort = cohort.sort_values("benchmark_tract_index", kind="stable").reset_index(drop=True)
    expected_indices = list(range(expected_tracts))
    if cohort["benchmark_tract_index"].tolist() != expected_indices:
        raise MaterializationError(
            f"Frozen benchmark_tract_index must be contiguous 0..{expected_tracts - 1}."
        )

    cohort["CTUID"] = cohort["zone_id"]
    cohort["CTNAME"] = cohort["zone_id"].str[3:]
    cohort["DGUID"] = cohort["zone_id"].map(canonical_dguid)
    return cohort[list(IDENTIFIER_OUTPUT_COLUMNS)].copy()


def align_table_to_cohort(
    frame: pd.DataFrame,
    cohort: pd.DataFrame,
    *,
    source_label: str,
    allow_multiple_per_tract: bool,
) -> tuple[pd.DataFrame, list[str]]:
    zone_ids, identity_columns = derive_zone_ids(frame, source_label=source_label)
    working = frame.copy()
    working["__zone_id"] = zone_ids.astype("string")
    cohort_ids = set(cohort["zone_id"].astype(str))
    working = working[working["__zone_id"].astype(str).isin(cohort_ids)].copy()

    observed = set(working["__zone_id"].astype(str))
    missing = sorted(cohort_ids - observed)
    if missing:
        raise MaterializationError(
            f"{source_label} is missing {len(missing)} cohort tracts. Examples: {missing[:20]}"
        )

    if not allow_multiple_per_tract and working["__zone_id"].duplicated().any():
        duplicates = (
            working.loc[working["__zone_id"].duplicated(keep=False), "__zone_id"]
            .astype(str)
            .unique()
            .tolist()
        )
        raise MaterializationError(
            f"{source_label} has duplicate rows for static tract keys: {duplicates[:20]}"
        )

    return working, identity_columns


def coerce_numeric_feature(series: pd.Series, *, label: str) -> pd.Series:
    original_non_null = series.notna()
    numeric = pd.to_numeric(series, errors="coerce")
    bad = original_non_null & numeric.isna()
    if bad.any():
        examples = series[bad].astype(str).head(10).tolist()
        raise MaterializationError(
            f"Enabled feature {label} contains {int(bad.sum())} nonnumeric values. "
            f"Examples: {examples}"
        )
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise MaterializationError(f"Enabled feature {label} contains infinite values.")
    return numeric


def normalize_period_month(frame: pd.DataFrame, *, source_label: str) -> pd.Series:
    period_column = find_column(frame, ("period_month", "month_period"))
    if period_column:
        try:
            periods = pd.PeriodIndex(frame[period_column].astype(str), freq="M")
        except Exception as exc:
            raise MaterializationError(
                f"Could not parse monthly period column {period_column!r} in {source_label}."
            ) from exc
        return pd.Series(periods.astype(str), index=frame.index, dtype="string")

    year_column = find_column(frame, ("year", "period_year"))
    month_column = find_column(frame, ("month", "period_month_number"))
    if year_column and month_column:
        years = pd.to_numeric(frame[year_column], errors="coerce")
        months = pd.to_numeric(frame[month_column], errors="coerce")
        if years.isna().any() or months.isna().any():
            raise MaterializationError(f"Invalid year/month keys in {source_label}.")
        values = [f"{int(year):04d}-{int(month):02d}" for year, month in zip(years, months)]
        return pd.Series(values, index=frame.index, dtype="string")

    raise MaterializationError(
        f"No monthly key found in {source_label}; expected period_month or year+month."
    )


def add_months(periods: pd.Series, months: int) -> pd.Series:
    return periods.astype(str).map(
        lambda value: str(pd.Period(value, freq="M") + months)
    ).astype("string")


def feature_rows_for_artifact(
    enabled_features: pd.DataFrame,
    artifact_id: str,
) -> pd.DataFrame:
    return enabled_features[
        enabled_features["artifact_id"].astype(str).eq(str(artifact_id))
    ].copy()


def canonical_id_frame(cohort: pd.DataFrame) -> pd.DataFrame:
    return cohort[list(IDENTIFIER_OUTPUT_COLUMNS)].copy()


def static_source_frame(
    source: pd.DataFrame,
    cohort: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    source_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    working, identity_columns = align_table_to_cohort(
        source,
        cohort,
        source_label=source_label,
        allow_multiple_per_tract=False,
    )
    missing_columns = sorted(set(feature_columns) - set(working.columns))
    if missing_columns:
        raise MaterializationError(
            f"{source_label} is missing enabled features: {missing_columns}"
        )

    values = working[["__zone_id", *feature_columns]].copy()
    values = values.rename(columns={"__zone_id": "zone_id"})
    for column in feature_columns:
        values[column] = coerce_numeric_feature(
            values[column], label=f"{source_label}::{column}"
        )
    values = cohort[["zone_id"]].merge(values, on="zone_id", how="left", validate="one_to_one")
    if values["zone_id"].tolist() != cohort["zone_id"].tolist():
        raise MaterializationError(f"Static alignment order failed for {source_label}.")

    quality = collect_quality_long(
        working,
        artifact_id=source_label,
        zone_column="__zone_id",
        time_column=None,
        excluded_columns=set(feature_columns) | set(identity_columns),
    )
    return values, quality, identity_columns


def detect_quality_columns(
    frame: pd.DataFrame,
    *,
    excluded_columns: set[str],
) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        name = str(column)
        if name in excluded_columns or name.startswith("__"):
            continue
        if name in QUALITY_EXACT_COLUMNS or QUALITY_COLUMN_PATTERN.search(name):
            columns.append(name)
    return columns


def collect_quality_long(
    frame: pd.DataFrame,
    *,
    artifact_id: str,
    zone_column: str,
    time_column: str | None,
    excluded_columns: set[str],
) -> pd.DataFrame:
    quality_columns = detect_quality_columns(frame, excluded_columns=excluded_columns)
    if not quality_columns:
        return pd.DataFrame(
            columns=[
                "artifact_id",
                "zone_id",
                "time_value",
                "quality_column",
                "quality_value",
                "quality_value_numeric",
            ]
        )

    key_columns = [zone_column]
    if time_column:
        key_columns.append(time_column)
    chunks: list[pd.DataFrame] = []
    for column in quality_columns:
        part = frame[key_columns + [column]].copy()
        part = part.rename(columns={zone_column: "zone_id", column: "quality_value_raw"})
        if time_column:
            part = part.rename(columns={time_column: "time_value"})
        else:
            part["time_value"] = pd.NA
        part["artifact_id"] = artifact_id
        part["quality_column"] = column
        part["quality_value"] = part["quality_value_raw"].map(
            lambda value: "" if pd.isna(value) else str(value)
        )
        part["quality_value_numeric"] = pd.to_numeric(
            part["quality_value_raw"], errors="coerce"
        )
        chunks.append(
            part[
                [
                    "artifact_id",
                    "zone_id",
                    "time_value",
                    "quality_column",
                    "quality_value",
                    "quality_value_numeric",
                ]
            ]
        )
    return pd.concat(chunks, ignore_index=True)


def availability_mask(
    frame: pd.DataFrame,
    *,
    key_columns: Sequence[str],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    result = frame[list(key_columns)].copy()
    for column in feature_columns:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        finite = numeric.notna() & np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
        result[column] = finite.astype(bool)
    return result


def feature_summary_rows(
    frame: pd.DataFrame,
    *,
    feature_rows: pd.DataFrame,
    materialized_table: str,
    default_input_table: str,
    materialized_column_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    materialized_column_map = materialized_column_map or {}
    for _, registry_row in feature_rows.iterrows():
        source_column = str(registry_row["source_column"])
        actual_column = materialized_column_map.get(source_column, source_column)
        if actual_column not in frame.columns:
            raise MaterializationError(
                f"Materialized feature {actual_column!r} absent from {materialized_table}."
            )
        series = pd.to_numeric(frame[actual_column], errors="coerce")
        finite_mask = series.notna() & np.isfinite(
            series.to_numpy(dtype=float, na_value=np.nan)
        )
        finite = series[finite_mask]
        row = registry_row.to_dict()
        row.update(
            {
                "materialized_table": materialized_table,
                "materialized_column": actual_column,
                "default_model_input_table": default_input_table,
                "default_model_input_column": actual_column,
                "materialized_row_count": int(len(frame)),
                "materialized_available_count": int(finite_mask.sum()),
                "materialized_missing_count": int((~finite_mask).sum()),
                "materialized_missing_fraction": float((~finite_mask).mean()),
                "materialized_unique_non_null_count": int(finite.nunique(dropna=True)),
                "materialized_is_constant_non_null": bool(finite.nunique(dropna=True) <= 1),
                "materialized_min": float(finite.min()) if len(finite) else None,
                "materialized_max": float(finite.max()) if len(finite) else None,
                "materialized_mean": float(finite.mean()) if len(finite) else None,
            }
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Materializers
# ---------------------------------------------------------------------------


def materialize_static_features(
    repo_root: Path,
    enabled_datasets: pd.DataFrame,
    enabled_features: pd.DataFrame,
    verified_sources: Mapping[str, tuple[Path, str | None]],
    cohort: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[SourceRecord], list[dict[str, Any]]]:
    static_features = enabled_features[
        enabled_features["dataset_model_role"].astype(str).isin(STATIC_MODEL_ROLES)
        & enabled_features["dataset_temporal_role"].astype(str).isin(STATIC_TEMPORAL_ROLES)
    ].copy()
    if static_features.empty:
        raise MaterializationError("No enabled static features were found.")

    output = canonical_id_frame(cohort)
    quality_parts: list[pd.DataFrame] = []
    records: list[SourceRecord] = []

    for artifact_id, feature_group in static_features.groupby("artifact_id", sort=False):
        dataset_rows = enabled_datasets[
            enabled_datasets["artifact_id"].astype(str).eq(str(artifact_id))
        ]
        if len(dataset_rows) != 1:
            raise MaterializationError(f"Static artifact lookup failed for {artifact_id}.")
        dataset_row = dataset_rows.iloc[0]
        path, audit_status = verified_sources[str(artifact_id)]
        source = read_table(path)
        columns = feature_group["source_column"].astype(str).tolist()
        aligned, quality, identities = static_source_frame(
            source,
            cohort,
            columns,
            source_label=str(artifact_id),
        )
        output = output.merge(aligned, on="zone_id", how="left", validate="one_to_one")
        if not quality.empty:
            quality_parts.append(quality)
        records.append(
            SourceRecord(
                artifact_id=str(artifact_id),
                canonical_name=str(dataset_row["canonical_name"]),
                source_path=relative_to_repo(path, repo_root),
                source_sha256=sha256_file(path),
                input_row_count=int(len(source)),
                selected_row_count=int(len(aligned)),
                selected_feature_count=len(columns),
                model_role=str(dataset_row["model_role"]),
                temporal_role=str(dataset_row["temporal_role"]),
                cohort_action=str(dataset_row.get("cohort_action", "")),
                source_audit_path=(
                    None
                    if pd.isna(dataset_row.get("source_audit_path"))
                    else str(dataset_row.get("source_audit_path"))
                ),
                source_audit_status=audit_status,
                identity_columns=identities,
            )
        )

    feature_order = static_features["source_column"].astype(str).tolist()
    expected_columns = [*IDENTIFIER_OUTPUT_COLUMNS, *feature_order]
    missing = sorted(set(expected_columns) - set(output.columns))
    if missing:
        raise MaterializationError(f"Static output missing columns after merge: {missing}")
    output = output[expected_columns].copy()
    if len(output) != len(cohort) or output["zone_id"].duplicated().any():
        raise MaterializationError("Static output violates the one-row-per-tract contract.")

    quality = (
        pd.concat(quality_parts, ignore_index=True)
        if quality_parts
        else pd.DataFrame(
            columns=[
                "artifact_id",
                "zone_id",
                "time_value",
                "quality_column",
                "quality_value",
                "quality_value_numeric",
            ]
        )
    )
    summaries = feature_summary_rows(
        output,
        feature_rows=static_features,
        materialized_table="features/tract_static_features.parquet",
        default_input_table="features/tract_static_features.parquet",
    )
    return output, quality, records, summaries


def materialize_monthly_history(
    repo_root: Path,
    dataset_row: pd.Series,
    feature_rows: pd.DataFrame,
    verified_sources: Mapping[str, tuple[Path, str | None]],
    cohort: pd.DataFrame,
    *,
    expected_months: int,
) -> tuple[pd.DataFrame, SourceRecord, list[dict[str, Any]]]:
    artifact_id = str(dataset_row["artifact_id"])
    path, audit_status = verified_sources[artifact_id]
    source = read_table(path)
    working, identity_columns = align_table_to_cohort(
        source,
        cohort,
        source_label=artifact_id,
        allow_multiple_per_tract=True,
    )
    working["period_month"] = normalize_period_month(working, source_label=artifact_id)
    if working.duplicated(["__zone_id", "period_month"]).any():
        raise MaterializationError("Monthly history has duplicate zone-month keys.")

    months = sorted(working["period_month"].astype(str).unique().tolist())
    if len(months) != expected_months:
        raise MaterializationError(
            f"Monthly history expected {expected_months} months; observed {len(months)}."
        )
    expected_rows = len(cohort) * expected_months
    if len(working) != expected_rows:
        raise MaterializationError(
            f"Monthly history expected {expected_rows} cohort rows; observed {len(working)}."
        )

    columns = feature_rows["source_column"].astype(str).tolist()
    missing = sorted(set(columns) - set(working.columns))
    if missing:
        raise MaterializationError(f"Monthly history missing enabled columns: {missing}")

    values = working[["__zone_id", "period_month", *columns]].copy()
    values = values.rename(columns={"__zone_id": "zone_id"})
    for column in columns:
        values[column] = coerce_numeric_feature(
            values[column], label=f"{artifact_id}::{column}"
        )
    values = values.merge(
        cohort[list(IDENTIFIER_OUTPUT_COLUMNS)],
        on="zone_id",
        how="left",
        validate="many_to_one",
    )
    values["available_from_period_month"] = add_months(values["period_month"], 1)
    values = values[
        [
            *IDENTIFIER_OUTPUT_COLUMNS,
            "period_month",
            "available_from_period_month",
            *columns,
        ]
    ].sort_values(["period_month", "benchmark_tract_index"], kind="stable")
    values = values.reset_index(drop=True)

    record = SourceRecord(
        artifact_id=artifact_id,
        canonical_name=str(dataset_row["canonical_name"]),
        source_path=relative_to_repo(path, repo_root),
        source_sha256=sha256_file(path),
        input_row_count=int(len(source)),
        selected_row_count=int(len(values)),
        selected_feature_count=len(columns),
        model_role=str(dataset_row["model_role"]),
        temporal_role=str(dataset_row["temporal_role"]),
        cohort_action=str(dataset_row.get("cohort_action", "")),
        source_audit_path=(
            None
            if pd.isna(dataset_row.get("source_audit_path"))
            else str(dataset_row.get("source_audit_path"))
        ),
        source_audit_status=audit_status,
        identity_columns=identity_columns,
        time_column="period_month",
    )
    summaries = feature_summary_rows(
        values,
        feature_rows=feature_rows,
        materialized_table="history/tract_month_history.parquet",
        default_input_table="history/tract_month_history_lag1.parquet",
    )
    # Statistics for history features must describe the raw observations; the
    # lag-1 column mapping is applied after the lag table exists.
    for row in summaries:
        row["materialized_column"] = row["source_column"]
        row["default_model_input_column"] = f"lag1__{row['source_column']}"
    return values, record, summaries


def materialize_target(
    repo_root: Path,
    dataset_row: pd.Series,
    verified_sources: Mapping[str, tuple[Path, str | None]],
    cohort: pd.DataFrame,
    *,
    expected_months: int,
) -> tuple[pd.DataFrame, SourceRecord]:
    artifact_id = str(dataset_row["artifact_id"])
    path, audit_status = verified_sources[artifact_id]
    source = read_table(path)
    working, identity_columns = align_table_to_cohort(
        source,
        cohort,
        source_label=artifact_id,
        allow_multiple_per_tract=True,
    )
    working["period_month"] = normalize_period_month(working, source_label=artifact_id)
    if working.duplicated(["__zone_id", "period_month"]).any():
        raise MaterializationError("Target source has duplicate zone-month keys.")

    target_columns = parse_json_list(dataset_row.get("target_columns_json"))
    metadata_columns = parse_json_list(dataset_row.get("feature_columns_json"))
    columns = list(dict.fromkeys([*target_columns, *metadata_columns]))
    columns = [column for column in columns if column in working.columns]
    if "water_drainage_count" not in working.columns:
        raise MaterializationError("Target source lacks water_drainage_count.")
    if "water_drainage_count" not in columns:
        columns.insert(0, "water_drainage_count")

    values = working[["__zone_id", "period_month", *columns]].copy()
    values = values.rename(columns={"__zone_id": "zone_id"})
    numeric_candidates = {
        "water_drainage_count",
        "water_drainage_binary",
        "total_311_count_all",
        "total_311_count_non_water_drainage",
    }
    for column in columns:
        if column in numeric_candidates:
            values[column] = coerce_numeric_feature(
                values[column], label=f"{artifact_id}::{column}"
            )

    target = pd.to_numeric(values["water_drainage_count"], errors="coerce")
    if target.isna().any() or (target < 0).any():
        raise MaterializationError("Target contains missing or negative water_drainage_count values.")

    values = values.merge(
        cohort[list(IDENTIFIER_OUTPUT_COLUMNS)],
        on="zone_id",
        how="left",
        validate="many_to_one",
    )
    values = values[
        [*IDENTIFIER_OUTPUT_COLUMNS, "period_month", *columns]
    ].sort_values(["period_month", "benchmark_tract_index"], kind="stable")
    values = values.reset_index(drop=True)

    expected_rows = len(cohort) * expected_months
    if len(values) != expected_rows or values["period_month"].nunique() != expected_months:
        raise MaterializationError(
            f"Target expected {expected_rows} rows and {expected_months} months; "
            f"observed {len(values)} rows and {values['period_month'].nunique()} months."
        )

    record = SourceRecord(
        artifact_id=artifact_id,
        canonical_name=str(dataset_row["canonical_name"]),
        source_path=relative_to_repo(path, repo_root),
        source_sha256=sha256_file(path),
        input_row_count=int(len(source)),
        selected_row_count=int(len(values)),
        selected_feature_count=0,
        model_role=str(dataset_row["model_role"]),
        temporal_role=str(dataset_row["temporal_role"]),
        cohort_action=str(dataset_row.get("cohort_action", "")),
        source_audit_path=(
            None
            if pd.isna(dataset_row.get("source_audit_path"))
            else str(dataset_row.get("source_audit_path"))
        ),
        source_audit_status=audit_status,
        identity_columns=identity_columns,
        time_column="period_month",
    )
    return values, record


def materialize_splits(
    repo_root: Path,
    dataset_row: pd.Series,
    verified_sources: Mapping[str, tuple[Path, str | None]],
    cohort: pd.DataFrame,
    target_keys: pd.DataFrame,
) -> tuple[pd.DataFrame, SourceRecord]:
    artifact_id = str(dataset_row["artifact_id"])
    path, audit_status = verified_sources[artifact_id]
    source = read_table(path)
    working, identity_columns = align_table_to_cohort(
        source,
        cohort,
        source_label=artifact_id,
        allow_multiple_per_tract=True,
    )
    working["period_month"] = normalize_period_month(working, source_label=artifact_id)
    if working.duplicated(["__zone_id", "period_month"]).any():
        raise MaterializationError("Split source has duplicate zone-month keys.")

    split_columns = parse_json_list(dataset_row.get("split_columns_json"))
    class_columns = parse_json_list(dataset_row.get("feature_columns_json"))
    columns = [column for column in dict.fromkeys([*split_columns, *class_columns]) if column in working.columns]
    missing_split_columns = sorted(set(split_columns) - set(working.columns))
    if missing_split_columns:
        raise MaterializationError(f"Split source missing split labels: {missing_split_columns}")

    values = working[["__zone_id", "period_month", *columns]].copy()
    values = values.rename(columns={"__zone_id": "zone_id"})
    values = values.merge(
        cohort[list(IDENTIFIER_OUTPUT_COLUMNS)],
        on="zone_id",
        how="left",
        validate="many_to_one",
    )
    values = values[
        [*IDENTIFIER_OUTPUT_COLUMNS, "period_month", *columns]
    ].sort_values(["period_month", "benchmark_tract_index"], kind="stable")
    values = values.reset_index(drop=True)

    expected_keys = set(map(tuple, target_keys[["zone_id", "period_month"]].astype(str).to_numpy()))
    observed_keys = set(map(tuple, values[["zone_id", "period_month"]].astype(str).to_numpy()))
    if observed_keys != expected_keys:
        missing = list(expected_keys - observed_keys)[:10]
        extra = list(observed_keys - expected_keys)[:10]
        raise MaterializationError(
            f"Split keys do not equal target keys. Missing={missing}, extra={extra}."
        )
    for column in split_columns:
        if values[column].isna().any():
            raise MaterializationError(f"Split label {column} contains missing values.")

    record = SourceRecord(
        artifact_id=artifact_id,
        canonical_name=str(dataset_row["canonical_name"]),
        source_path=relative_to_repo(path, repo_root),
        source_sha256=sha256_file(path),
        input_row_count=int(len(source)),
        selected_row_count=int(len(values)),
        selected_feature_count=0,
        model_role=str(dataset_row["model_role"]),
        temporal_role=str(dataset_row["temporal_role"]),
        cohort_action=str(dataset_row.get("cohort_action", "")),
        source_audit_path=(
            None
            if pd.isna(dataset_row.get("source_audit_path"))
            else str(dataset_row.get("source_audit_path"))
        ),
        source_audit_status=audit_status,
        identity_columns=identity_columns,
        time_column="period_month",
    )
    return values, record


def materialize_snapshots(
    repo_root: Path,
    dataset_row: pd.Series,
    feature_rows: pd.DataFrame,
    verified_sources: Mapping[str, tuple[Path, str | None]],
    cohort: pd.DataFrame,
    supervision: pd.DataFrame,
    *,
    release_lag_years: int,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    SourceRecord,
    list[dict[str, Any]],
]:
    artifact_id = str(dataset_row["artifact_id"])
    path, audit_status = verified_sources[artifact_id]
    source = read_table(path)
    working, identity_columns = align_table_to_cohort(
        source,
        cohort,
        source_label=artifact_id,
        allow_multiple_per_tract=True,
    )
    time_column = find_column(
        working,
        ("source_year", "snapshot_year", "year", "census_year"),
        required=True,
    )
    years = pd.to_numeric(working[time_column], errors="coerce")
    if years.isna().any():
        raise MaterializationError(f"Snapshot source has invalid years in {time_column}.")
    working["source_year"] = years.astype("int64")
    if working.duplicated(["__zone_id", "source_year"]).any():
        raise MaterializationError("Snapshot source has duplicate zone-year keys.")

    unique_years = sorted(working["source_year"].unique().tolist())
    for year, group in working.groupby("source_year"):
        if len(group) != len(cohort) or group["__zone_id"].nunique() != len(cohort):
            raise MaterializationError(
                f"Snapshot year {year} does not contain exactly {len(cohort)} cohort tracts."
            )

    columns = feature_rows["source_column"].astype(str).tolist()
    missing = sorted(set(columns) - set(working.columns))
    if missing:
        raise MaterializationError(f"Snapshot source missing enabled features: {missing}")

    raw = working[["__zone_id", "source_year", *columns]].copy()
    raw = raw.rename(columns={"__zone_id": "zone_id"})
    for column in columns:
        raw[column] = coerce_numeric_feature(raw[column], label=f"{artifact_id}::{column}")
    raw = raw.merge(
        cohort[list(IDENTIFIER_OUTPUT_COLUMNS)],
        on="zone_id",
        how="left",
        validate="many_to_one",
    )
    raw["effective_from_period_month"] = raw["source_year"].map(
        lambda year: f"{int(year) + release_lag_years:04d}-01"
    ).astype("string")
    effective_by_year = {
        year: pd.Period(f"{int(year) + release_lag_years:04d}-01", freq="M")
        for year in unique_years
    }
    next_effective: dict[int, str | None] = {}
    for index, year in enumerate(unique_years):
        if index + 1 < len(unique_years):
            next_period = effective_by_year[unique_years[index + 1]] - 1
            next_effective[year] = str(next_period)
        else:
            next_effective[year] = None
    raw["effective_until_period_month"] = raw["source_year"].map(next_effective).astype("string")
    raw = raw[
        [
            *IDENTIFIER_OUTPUT_COLUMNS,
            "source_year",
            "effective_from_period_month",
            "effective_until_period_month",
            *columns,
        ]
    ].sort_values(["source_year", "benchmark_tract_index"], kind="stable")
    raw = raw.reset_index(drop=True)

    quality = collect_quality_long(
        working,
        artifact_id=artifact_id,
        zone_column="__zone_id",
        time_column="source_year",
        excluded_columns=set(columns) | set(identity_columns),
    )

    # Select the latest conservatively available snapshot at the prediction origin.
    # The prediction origin is the first instant of prediction_origin_period_month;
    # for a one-month-ahead forecast this is the first day of the target month.
    example_keys = supervision[
        [
            "example_id",
            *IDENTIFIER_OUTPUT_COLUMNS,
            "history_cutoff_period_month",
            "prediction_origin_period_month",
            "target_period_month",
        ]
    ].copy()
    asof_parts: list[pd.DataFrame] = []
    raw_merge = raw[
        [
            "zone_id",
            "source_year",
            "effective_from_period_month",
            "effective_until_period_month",
            *columns,
        ]
    ].copy()
    raw_merge["effective_ordinal"] = raw_merge["effective_from_period_month"].map(
        lambda value: pd.Period(value, freq="M").ordinal
    )
    example_keys["prediction_origin_ordinal"] = example_keys[
        "prediction_origin_period_month"
    ].map(lambda value: pd.Period(value, freq="M").ordinal)

    for zone_id, examples in example_keys.groupby("zone_id", sort=False):
        snapshots = raw_merge[raw_merge["zone_id"].astype(str).eq(str(zone_id))].copy()
        snapshots = snapshots.sort_values("effective_ordinal", kind="stable")
        examples = examples.sort_values("prediction_origin_ordinal", kind="stable")
        merged = pd.merge_asof(
            examples,
            snapshots.drop(columns=["zone_id"]),
            left_on="prediction_origin_ordinal",
            right_on="effective_ordinal",
            direction="backward",
            allow_exact_matches=True,
        )
        asof_parts.append(merged)

    asof = pd.concat(asof_parts, ignore_index=True)
    asof["snapshot_available"] = asof["source_year"].notna()
    asof = asof[
        [
            "example_id",
            *IDENTIFIER_OUTPUT_COLUMNS,
            "history_cutoff_period_month",
            "prediction_origin_period_month",
            "target_period_month",
            "snapshot_available",
            "source_year",
            "effective_from_period_month",
            "effective_until_period_month",
            *columns,
        ]
    ].sort_values(["target_period_month", "benchmark_tract_index"], kind="stable")
    asof = asof.reset_index(drop=True)

    record = SourceRecord(
        artifact_id=artifact_id,
        canonical_name=str(dataset_row["canonical_name"]),
        source_path=relative_to_repo(path, repo_root),
        source_sha256=sha256_file(path),
        input_row_count=int(len(source)),
        selected_row_count=int(len(raw)),
        selected_feature_count=len(columns),
        model_role=str(dataset_row["model_role"]),
        temporal_role=str(dataset_row["temporal_role"]),
        cohort_action=str(dataset_row.get("cohort_action", "")),
        source_audit_path=(
            None
            if pd.isna(dataset_row.get("source_audit_path"))
            else str(dataset_row.get("source_audit_path"))
        ),
        source_audit_status=audit_status,
        identity_columns=identity_columns,
        time_column=time_column,
        notes=[
            f"Year-labelled snapshots become effective January 1 after {release_lag_years} release-lag year(s).",
            "Relative heat classes are preserved as source-defined and are not treated as a common absolute-temperature scale.",
        ],
    )
    summaries = feature_summary_rows(
        asof,
        feature_rows=feature_rows,
        materialized_table="features/tract_snapshot_features_long.parquet",
        default_input_table="features/tract_month_snapshot_features_asof.parquet",
    )
    for row in summaries:
        row["materialized_raw_table"] = "features/tract_snapshot_features_long.parquet"
        row["materialized_table"] = "features/tract_month_snapshot_features_asof.parquet"
        row["snapshot_release_lag_years"] = release_lag_years
    return raw, asof, quality, record, summaries


def build_supervision_index(
    target: pd.DataFrame,
    splits: pd.DataFrame,
    *,
    forecast_horizon_months: int,
) -> pd.DataFrame:
    split_payload_columns = [
        column
        for column in splits.columns
        if column not in set(IDENTIFIER_OUTPUT_COLUMNS) | {"period_month"}
    ]
    supervision = target[
        [*IDENTIFIER_OUTPUT_COLUMNS, "period_month"]
    ].rename(columns={"period_month": "target_period_month"})

    # ``history_cutoff_period_month`` is the latest complete observation month.
    # ``prediction_origin_period_month`` contains the prediction timestamp at its
    # first instant. For horizon=1, the prediction is issued at the start of the
    # target month using the complete preceding month.
    supervision["history_cutoff_period_month"] = add_months(
        supervision["target_period_month"], -forecast_horizon_months
    )
    supervision["prediction_origin_period_month"] = add_months(
        supervision["history_cutoff_period_month"], 1
    )

    split_view = splits[
        ["zone_id", "period_month", *split_payload_columns]
    ].rename(columns={"period_month": "target_period_month"})
    supervision = supervision.merge(
        split_view,
        on=["zone_id", "target_period_month"],
        how="left",
        validate="one_to_one",
    )
    supervision["forecast_horizon_months"] = int(forecast_horizon_months)
    supervision["example_id"] = (
        supervision["zone_id"].astype(str)
        + "__target_"
        + supervision["target_period_month"].astype(str)
    )
    supervision = supervision[
        [
            "example_id",
            *IDENTIFIER_OUTPUT_COLUMNS,
            "history_cutoff_period_month",
            "prediction_origin_period_month",
            "target_period_month",
            "forecast_horizon_months",
            *split_payload_columns,
        ]
    ].sort_values(["target_period_month", "benchmark_tract_index"], kind="stable")
    return supervision.reset_index(drop=True)


def build_lag1_history(
    raw_history: pd.DataFrame,
    supervision: pd.DataFrame,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    history_view = raw_history[
        [
            "zone_id",
            "period_month",
            "available_from_period_month",
            *feature_columns,
        ]
    ].copy()
    history_view = history_view.rename(
        columns={
            "period_month": "history_cutoff_period_month",
            "available_from_period_month": "history_available_from_period_month",
            **{column: f"lag1__{column}" for column in feature_columns},
        }
    )
    history_view["history_source_period_month"] = history_view[
        "history_cutoff_period_month"
    ]
    lagged = supervision[
        [
            "example_id",
            *IDENTIFIER_OUTPUT_COLUMNS,
            "history_cutoff_period_month",
            "prediction_origin_period_month",
            "target_period_month",
            "forecast_horizon_months",
        ]
    ].merge(
        history_view,
        on=["zone_id", "history_cutoff_period_month"],
        how="left",
        validate="one_to_one",
    )

    source_present = lagged["history_source_period_month"].notna()
    available_in_time = (
        lagged["history_available_from_period_month"].notna()
        & (
            lagged["history_available_from_period_month"].map(
                lambda value: pd.Period(value, freq="M").ordinal
                if pd.notna(value)
                else pd.NA
            )
            <= lagged["prediction_origin_period_month"].map(
                lambda value: pd.Period(value, freq="M").ordinal
            )
        )
    ).fillna(False)
    lagged["history_row_available"] = source_present & available_in_time

    # A late-arriving row must not expose values merely because its period key
    # exists. Keep the keys for diagnostics but mask all model inputs.
    late_mask = source_present & ~available_in_time
    if late_mask.any():
        lagged.loc[late_mask, [f"lag1__{column}" for column in feature_columns]] = np.nan

    lagged = lagged[
        [
            "example_id",
            *IDENTIFIER_OUTPUT_COLUMNS,
            "history_cutoff_period_month",
            "prediction_origin_period_month",
            "target_period_month",
            "forecast_horizon_months",
            "history_source_period_month",
            "history_available_from_period_month",
            "history_row_available",
            *[f"lag1__{column}" for column in feature_columns],
        ]
    ].sort_values(["target_period_month", "benchmark_tract_index"], kind="stable")
    return lagged.reset_index(drop=True)


def validate_crosswalk(
    path: Path,
    cohort: pd.DataFrame,
) -> pd.DataFrame:
    crosswalk = pd.read_parquet(path)
    ensure_unique_columns(crosswalk, str(path))
    required = {"zone_id", "included_in_claudia_484"}
    missing = sorted(required - set(crosswalk.columns))
    if missing:
        raise MaterializationError(f"Frozen crosswalk missing required columns: {missing}")
    crosswalk = crosswalk.copy()
    crosswalk["zone_id"] = crosswalk["zone_id"].map(canonical_zone_id).astype("string")
    if crosswalk["zone_id"].eq("").any() or crosswalk["zone_id"].duplicated().any():
        raise MaterializationError("Frozen crosswalk contains invalid or duplicate zone IDs.")
    included = crosswalk[bool_series(crosswalk["included_in_claudia_484"])].copy()
    if set(included["zone_id"].astype(str)) != set(cohort["zone_id"].astype(str)):
        raise MaterializationError("Frozen crosswalk included set does not equal the frozen cohort.")
    return crosswalk


def load_geometry_and_nodes(
    geometry_path: Path,
    cohort: pd.DataFrame,
    static_features: pd.DataFrame,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    geometry = gpd.read_parquet(geometry_path)
    ensure_unique_columns(geometry, str(geometry_path))
    if geometry.crs is None:
        raise MaterializationError("Frozen cohort geometry has no CRS.")
    zone_ids, _ = derive_zone_ids(geometry, source_label=str(geometry_path))
    geometry = geometry.copy()
    geometry["zone_id"] = zone_ids.astype("string")
    geometry = geometry[geometry["zone_id"].isin(set(cohort["zone_id"]))].copy()
    if len(geometry) != len(cohort) or geometry["zone_id"].duplicated().any():
        raise MaterializationError("Frozen cohort geometry does not align one-to-one to cohort.")
    geometry_column = geometry.geometry.name
    aligned = cohort.merge(
        geometry[["zone_id", geometry_column]],
        on="zone_id",
        how="left",
        validate="one_to_one",
    )
    aligned = gpd.GeoDataFrame(aligned, geometry=geometry_column, crs=geometry.crs)
    if aligned.geometry.isna().any() or aligned.geometry.is_empty.any():
        raise MaterializationError("Aligned cohort geometry contains missing or empty shapes.")
    if (~aligned.geometry.is_valid).any():
        bad = aligned.loc[~aligned.geometry.is_valid, "zone_id"].tolist()
        raise MaterializationError(f"Aligned cohort geometry contains invalid shapes: {bad[:20]}")

    centroids = aligned.geometry.centroid
    node_columns = [*IDENTIFIER_OUTPUT_COLUMNS]
    for column in ("population_total", "land_area_km2"):
        if column in static_features.columns:
            node_columns.append(column)
    nodes = cohort.merge(
        static_features[["zone_id", *[c for c in node_columns if c not in IDENTIFIER_OUTPUT_COLUMNS]]],
        on="zone_id",
        how="left",
        validate="one_to_one",
    )
    nodes["centroid_x"] = centroids.x.to_numpy()
    nodes["centroid_y"] = centroids.y.to_numpy()
    nodes["geometry_crs"] = str(aligned.crs)
    nodes["node_type"] = "census_tract"
    nodes = nodes[
        [
            *IDENTIFIER_OUTPUT_COLUMNS,
            "node_type",
            *[c for c in ("population_total", "land_area_km2") if c in nodes.columns],
            "centroid_x",
            "centroid_y",
            "geometry_crs",
        ]
    ]
    return aligned, nodes


# ---------------------------------------------------------------------------
# Reports and schemas
# ---------------------------------------------------------------------------


def schema_payload(
    *,
    forecast_horizon_months: int,
    snapshot_release_lag_years: int,
    static_feature_count: int,
    history_feature_count: int,
    snapshot_feature_count: int,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "identity_contract": {
            "primary_tract_key": "zone_id",
            "zone_id_format": "seven digits plus two decimals",
            "canonical_order": "benchmark_tract_index 0..483 from frozen Stage 0 cohort",
            "identifier_columns": list(IDENTIFIER_OUTPUT_COLUMNS),
        },
        "forecast_contract": {
            "forecast_horizon_months": forecast_horizon_months,
            "history_cutoff_definition": "target_period_month minus forecast_horizon_months",
            "prediction_origin_definition": "first instant of history_cutoff_period_month plus one month",
            "monthly_history_policy": "default compiled view uses the history cutoff month only when available_from_period_month is not later than prediction_origin_period_month",
            "target_policy": "target observations occur at or after the prediction-origin boundary",
        },
        "snapshot_contract": {
            "raw_table_preserved": True,
            "release_lag_years": snapshot_release_lag_years,
            "effective_from_rule": "January 1 of source_year + release_lag_years",
            "selection_rule": "latest effective snapshot at or before prediction_origin_period_month",
            "scientific_warning": "Relative heat classes from different years are not assumed to share an absolute-temperature scale.",
        },
        "feature_counts": {
            "static": static_feature_count,
            "monthly_history_base": history_feature_count,
            "snapshot": snapshot_feature_count,
            "total_enabled_registry_features": static_feature_count
            + history_feature_count
            + snapshot_feature_count,
        },
        "missingness_contract": {
            "imputation": "none",
            "scaling": "none",
            "availability_masks": "True only for finite numeric values",
            "training_fit_required_downstream": True,
        },
        "output_tables": {
            "nodes/tract_nodes.parquet": "One row per canonical tract node.",
            "nodes/tract_geometries.parquet": "Frozen cohort GeoParquet.",
            "features/tract_static_features.parquet": "One row per tract; direct static model candidates.",
            "features/tract_snapshot_features_long.parquet": "Raw source-year snapshots.",
            "features/tract_month_snapshot_features_asof.parquet": "Origin-time as-of snapshot selection.",
            "history/tract_month_history.parquet": "Raw observed monthly history with explicit available-from month.",
            "history/tract_month_history_lag1.parquet": "One-month-ahead causal view aligned to each target example.",
            "targets/water_drainage_target.parquet": "Target and target metadata, separate from features.",
            "splits/split_assignments.parquet": "Frozen split assignments induced onto 484 tracts.",
            "supervision/tract_month_supervision_index.parquet": "Target, prediction-origin, and history-cutoff keys with split metadata and no target values.",
        },
    }


def build_report(
    *,
    args: argparse.Namespace,
    counts: Mapping[str, Any],
    source_records: Sequence[SourceRecord],
    output_root: Path,
) -> str:
    lines = [
        f"# Stage 02 materialization report — `{PROFILE_NAME}`",
        "",
        "- **Status:** PASS",
        f"- **Generated at:** {utc_now_iso()}",
        f"- **Script version:** `{SCRIPT_VERSION}`",
        f"- **Output root:** `{output_root}`",
        f"- **Forecast horizon:** {args.forecast_horizon_months} month(s)",
        f"- **Snapshot release lag:** {args.snapshot_release_lag_years} year(s)",
        "",
        "## Materialized dimensions",
        "",
        f"- Tracts: **{counts['tract_count']}**",
        f"- Target months: **{counts['month_count']}**",
        f"- Target/split rows: **{counts['target_row_count']}**",
        f"- Static features: **{counts['static_feature_count']}**",
        f"- Monthly history features: **{counts['history_feature_count']}**",
        f"- Snapshot features: **{counts['snapshot_feature_count']}**",
        f"- Raw snapshot rows: **{counts['snapshot_raw_row_count']}**",
        f"- As-of snapshot rows: **{counts['snapshot_asof_row_count']}**",
        f"- Causal lag-1 history rows: **{counts['lag1_row_count']}**",
        "",
        "## Causal contract",
        "",
        "The target table remains separate from all feature tables. For each target month, "
        "the supervision index records both the prediction-origin month and the latest complete "
        "history-cutoff month. The default history view uses the cutoff month only when its "
        "declared available-from month is not later than the prediction origin. Same-target-month "
        "311 values are never exposed in the lag-1 input table.",
        "",
        "## Snapshot contract",
        "",
        "Raw heat-island snapshots are retained in long form. The as-of table selects the "
        "latest snapshot whose conservative effective date is not later than the first instant "
        "of the prediction-origin month. Year-relative heat classes remain source-defined; no common absolute thermal "
        "scale is inferred across years.",
        "",
        "## No hidden preprocessing",
        "",
        "- No missing-value imputation.",
        "- No standardization or normalization.",
        "- No train/test-dependent transformation.",
        "- No model fitting.",
        "- No relation graph is mandatory in this profile.",
        "",
        "## Source materialization",
        "",
        "| Canonical dataset | Role | Input rows | Selected rows | Features | Source |",
        "|---|---|---:|---:|---:|---|",
    ]
    for record in source_records:
        lines.append(
            "| `{}` | `{}` | {} | {} | {} | `{}` |".format(
                record.canonical_name,
                record.model_role,
                record.input_row_count,
                record.selected_row_count,
                record.selected_feature_count,
                record.source_path,
            )
        )
    lines.extend(
        [
            "",
            "## Downstream use",
            "",
            "Downstream training code must fit imputers, scalers, thresholds, and any other "
            "learned preprocessing on training rows only. The temporal split is the primary "
            "scientific split; the random split remains debugging-only.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--release-root", type=Path, default=DEFAULT_RELEASE_ROOT)
    parser.add_argument("--registry-root", type=Path, default=DEFAULT_REGISTRY_ROOT)
    parser.add_argument("--profile-dir", type=Path, default=DEFAULT_PROFILE_DIR)
    parser.add_argument("--curation-audit", type=Path, default=DEFAULT_CURATION_AUDIT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--archive-path", type=Path, default=DEFAULT_ARCHIVE_PATH)
    parser.add_argument(
        "--forecast-horizon-months",
        type=int,
        default=DEFAULT_FORECAST_HORIZON_MONTHS,
    )
    parser.add_argument(
        "--snapshot-release-lag-years",
        type=int,
        default=DEFAULT_SNAPSHOT_RELEASE_LAG_YEARS,
    )
    parser.add_argument("--expected-tracts", type=int, default=EXPECTED_TRACTS)
    parser.add_argument("--expected-months", type=int, default=EXPECTED_MONTHS)
    parser.add_argument(
        "--expected-enabled-datasets",
        type=int,
        default=EXPECTED_ENABLED_DATASETS,
    )
    parser.add_argument(
        "--expected-enabled-features",
        type=int,
        default=EXPECTED_ENABLED_FEATURES,
    )
    parser.add_argument(
        "--expected-enabled-relations",
        type=int,
        default=EXPECTED_ENABLED_RELATIONS,
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.forecast_horizon_months < 1:
        raise MaterializationError("forecast_horizon_months must be at least 1.")
    if args.snapshot_release_lag_years < 0:
        raise MaterializationError("snapshot_release_lag_years cannot be negative.")

    repo_root = args.repo_root.resolve()
    release_root = resolve_repo_path(repo_root, args.release_root)
    registry_root = resolve_repo_path(repo_root, args.registry_root)
    profile_dir = resolve_repo_path(repo_root, args.profile_dir)
    curation_audit_path = resolve_repo_path(repo_root, args.curation_audit)
    final_output_root = resolve_repo_path(repo_root, args.output_root)
    archive_path = resolve_repo_path(repo_root, args.archive_path)

    staging_root = final_output_root.with_name(
        f".{final_output_root.name}.stage02-building-{os.getpid()}"
    )
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=False)

    try:
        curation_audit, datasets, features, relations, profile = verify_curation_contract(
            repo_root,
            curation_audit_path,
            profile_dir,
        )
        enabled_datasets, enabled_features, enabled_relations = select_enabled_contract(
            datasets,
            features,
            relations,
            expected_datasets=args.expected_enabled_datasets,
            expected_features=args.expected_enabled_features,
            expected_relations=args.expected_enabled_relations,
        )
        verified_sources = verify_enabled_sources(repo_root, enabled_datasets)

        cohort_dataset = dataset_row_by_canonical_name(
            enabled_datasets, "claudia_city_montreal_484_cohort"
        )
        geometry_dataset = dataset_row_by_canonical_name(
            enabled_datasets, "claudia_city_montreal_484_geometries"
        )
        cohort_path = verified_sources[str(cohort_dataset["artifact_id"])][0]
        geometry_path = verified_sources[str(geometry_dataset["artifact_id"])][0]
        cohort = load_cohort(cohort_path, expected_tracts=args.expected_tracts)
        crosswalk_dataset = optional_dataset_row_by_canonical_name(
            enabled_datasets, "tract_540_to_claudia_484_crosswalk"
        )
        crosswalk: pd.DataFrame | None = None
        crosswalk_path: Path | None = None
        if crosswalk_dataset is not None:
            crosswalk_path = verified_sources[str(crosswalk_dataset["artifact_id"])][0]
            crosswalk = validate_crosswalk(crosswalk_path, cohort)

        source_records: list[SourceRecord] = [
            SourceRecord(
                artifact_id=str(cohort_dataset["artifact_id"]),
                canonical_name=str(cohort_dataset["canonical_name"]),
                source_path=relative_to_repo(cohort_path, repo_root),
                source_sha256=sha256_file(cohort_path),
                input_row_count=int(len(cohort)),
                selected_row_count=int(len(cohort)),
                selected_feature_count=0,
                model_role=str(cohort_dataset["model_role"]),
                temporal_role=str(cohort_dataset["temporal_role"]),
                cohort_action=str(cohort_dataset.get("cohort_action", "")),
                source_audit_path=None,
                source_audit_status=None,
                identity_columns=["zone_id", "CTUID", "CTNAME", "DGUID"],
            ),
        ]
        if crosswalk_dataset is not None and crosswalk is not None and crosswalk_path is not None:
            source_records.append(
                SourceRecord(
                    artifact_id=str(crosswalk_dataset["artifact_id"]),
                    canonical_name=str(crosswalk_dataset["canonical_name"]),
                    source_path=relative_to_repo(crosswalk_path, repo_root),
                    source_sha256=sha256_file(crosswalk_path),
                    input_row_count=int(len(crosswalk)),
                    selected_row_count=int(len(crosswalk)),
                    selected_feature_count=0,
                    model_role=str(crosswalk_dataset["model_role"]),
                    temporal_role=str(crosswalk_dataset["temporal_role"]),
                    cohort_action=str(crosswalk_dataset.get("cohort_action", "")),
                    source_audit_path=None,
                    source_audit_status=None,
                    identity_columns=["zone_id"],
                )
            )
        feature_dictionary_rows: list[dict[str, Any]] = []
        quality_parts: list[pd.DataFrame] = []

        static, static_quality, static_records, static_summaries = materialize_static_features(
            repo_root,
            enabled_datasets,
            enabled_features,
            verified_sources,
            cohort,
        )
        source_records.extend(static_records)
        feature_dictionary_rows.extend(static_summaries)
        if not static_quality.empty:
            quality_parts.append(static_quality)

        history_dataset = dataset_row_by_role(enabled_datasets, HISTORY_MODEL_ROLE)
        history_features = feature_rows_for_artifact(
            enabled_features, str(history_dataset["artifact_id"])
        )
        history, history_record, history_summaries = materialize_monthly_history(
            repo_root,
            history_dataset,
            history_features,
            verified_sources,
            cohort,
            expected_months=args.expected_months,
        )
        source_records.append(history_record)

        target_dataset = dataset_row_by_role(enabled_datasets, TARGET_MODEL_ROLE)
        target, target_record = materialize_target(
            repo_root,
            target_dataset,
            verified_sources,
            cohort,
            expected_months=args.expected_months,
        )
        source_records.append(target_record)

        split_dataset = dataset_row_by_role(enabled_datasets, SPLIT_MODEL_ROLE)
        splits, split_record = materialize_splits(
            repo_root,
            split_dataset,
            verified_sources,
            cohort,
            target[["zone_id", "period_month"]],
        )
        source_records.append(split_record)

        supervision = build_supervision_index(
            target,
            splits,
            forecast_horizon_months=args.forecast_horizon_months,
        )
        history_columns = history_features["source_column"].astype(str).tolist()
        lag1 = build_lag1_history(history, supervision, history_columns)

        # Now compute history summaries against the actual lag-1 output.
        lag_map = {column: f"lag1__{column}" for column in history_columns}
        for row in history_summaries:
            source_column = str(row["source_column"])
            lag_column = lag_map[source_column]
            series = pd.to_numeric(lag1[lag_column], errors="coerce")
            finite_mask = series.notna() & np.isfinite(
                series.to_numpy(dtype=float, na_value=np.nan)
            )
            finite = series[finite_mask]
            row.update(
                {
                    "materialized_table": "history/tract_month_history.parquet",
                    "materialized_column": source_column,
                    "default_model_input_table": "history/tract_month_history_lag1.parquet",
                    "default_model_input_column": lag_column,
                    "default_input_available_count": int(finite_mask.sum()),
                    "default_input_missing_count": int((~finite_mask).sum()),
                    "default_input_missing_fraction": float((~finite_mask).mean()),
                    "default_input_min": float(finite.min()) if len(finite) else None,
                    "default_input_max": float(finite.max()) if len(finite) else None,
                }
            )
        feature_dictionary_rows.extend(history_summaries)

        snapshot_dataset = dataset_row_by_role(enabled_datasets, SNAPSHOT_MODEL_ROLE)
        snapshot_features = feature_rows_for_artifact(
            enabled_features, str(snapshot_dataset["artifact_id"])
        )
        snapshots_raw, snapshots_asof, snapshot_quality, snapshot_record, snapshot_summaries = (
            materialize_snapshots(
                repo_root,
                snapshot_dataset,
                snapshot_features,
                verified_sources,
                cohort,
                supervision,
                release_lag_years=args.snapshot_release_lag_years,
            )
        )
        source_records.append(snapshot_record)
        feature_dictionary_rows.extend(snapshot_summaries)
        if not snapshot_quality.empty:
            quality_parts.append(snapshot_quality)

        geometries, nodes = load_geometry_and_nodes(
            geometry_path,
            cohort,
            static,
        )
        source_records.append(
            SourceRecord(
                artifact_id=str(geometry_dataset["artifact_id"]),
                canonical_name=str(geometry_dataset["canonical_name"]),
                source_path=relative_to_repo(geometry_path, repo_root),
                source_sha256=sha256_file(geometry_path),
                input_row_count=int(len(geometries)),
                selected_row_count=int(len(geometries)),
                selected_feature_count=0,
                model_role=str(geometry_dataset["model_role"]),
                temporal_role=str(geometry_dataset["temporal_role"]),
                cohort_action=str(geometry_dataset.get("cohort_action", "")),
                source_audit_path=None,
                source_audit_status=None,
                identity_columns=["zone_id", "CTUID", "CTNAME", "DGUID"],
            )
        )

        # Add availability indicators to supervision without joining feature values.
        lag_availability = lag1[["example_id", "history_row_available"]]
        snapshot_availability = snapshots_asof[["example_id", "snapshot_available"]].copy()
        supervision = supervision.merge(
            lag_availability,
            on="example_id",
            how="left",
            validate="one_to_one",
        )
        supervision = supervision.merge(
            snapshot_availability,
            on="example_id",
            how="left",
            validate="one_to_one",
        )
        supervision["history_row_available"] = supervision["history_row_available"].fillna(False).astype(bool)
        supervision["snapshot_available"] = supervision["snapshot_available"].fillna(False).astype(bool)

        # Availability masks.
        static_feature_columns = (
            enabled_features[
                enabled_features["dataset_model_role"].astype(str).isin(STATIC_MODEL_ROLES)
                & enabled_features["dataset_temporal_role"].astype(str).isin(STATIC_TEMPORAL_ROLES)
            ]["source_column"]
            .astype(str)
            .tolist()
        )
        snapshot_feature_columns = snapshot_features["source_column"].astype(str).tolist()
        static_mask = availability_mask(
            static,
            key_columns=IDENTIFIER_OUTPUT_COLUMNS,
            feature_columns=static_feature_columns,
        )
        history_mask = availability_mask(
            history,
            key_columns=[*IDENTIFIER_OUTPUT_COLUMNS, "period_month"],
            feature_columns=history_columns,
        )
        lag1_mask = availability_mask(
            lag1,
            key_columns=[
                "example_id",
                *IDENTIFIER_OUTPUT_COLUMNS,
                "history_cutoff_period_month",
                "prediction_origin_period_month",
                "target_period_month",
            ],
            feature_columns=[f"lag1__{column}" for column in history_columns],
        )
        snapshot_mask = availability_mask(
            snapshots_raw,
            key_columns=[*IDENTIFIER_OUTPUT_COLUMNS, "source_year"],
            feature_columns=snapshot_feature_columns,
        )
        snapshot_asof_mask = availability_mask(
            snapshots_asof,
            key_columns=[
                "example_id",
                *IDENTIFIER_OUTPUT_COLUMNS,
                "history_cutoff_period_month",
                "prediction_origin_period_month",
                "target_period_month",
                "source_year",
            ],
            feature_columns=snapshot_feature_columns,
        )

        quality_flags = (
            pd.concat(quality_parts, ignore_index=True)
            if quality_parts
            else pd.DataFrame(
                columns=[
                    "artifact_id",
                    "zone_id",
                    "time_value",
                    "quality_column",
                    "quality_value",
                    "quality_value_numeric",
                ]
            )
        )

        feature_dictionary = pd.DataFrame(feature_dictionary_rows)
        if len(feature_dictionary) != args.expected_enabled_features:
            raise MaterializationError(
                f"Feature dictionary expected {args.expected_enabled_features} rows; "
                f"observed {len(feature_dictionary)}."
            )

        # Self-contained copies of the enabled contract.
        enabled_datasets_copy = enabled_datasets.copy()
        enabled_features_copy = enabled_features.copy()
        enabled_relations_copy = enabled_relations.copy()

        # Output paths inside staging.
        paths = {
            "tract_cohort": staging_root / "nodes" / "tract_cohort.parquet",
            "tract_nodes": staging_root / "nodes" / "tract_nodes.parquet",
            "tract_geometries": staging_root / "nodes" / "tract_geometries.parquet",
            "static_features": staging_root / "features" / "tract_static_features.parquet",
            "snapshot_raw": staging_root / "features" / "tract_snapshot_features_long.parquet",
            "snapshot_asof": staging_root / "features" / "tract_month_snapshot_features_asof.parquet",
            "history_raw": staging_root / "history" / "tract_month_history.parquet",
            "history_lag1": staging_root / "history" / "tract_month_history_lag1.parquet",
            "target": staging_root / "targets" / "water_drainage_target.parquet",
            "splits": staging_root / "splits" / "split_assignments.parquet",
            "supervision": staging_root / "supervision" / "tract_month_supervision_index.parquet",
            "static_mask": staging_root / "quality" / "static_feature_availability_mask.parquet",
            "history_mask": staging_root / "quality" / "history_feature_availability_mask.parquet",
            "lag1_mask": staging_root / "quality" / "lag1_feature_availability_mask.parquet",
            "snapshot_mask": staging_root / "quality" / "snapshot_feature_availability_mask.parquet",
            "snapshot_asof_mask": staging_root / "quality" / "snapshot_asof_feature_availability_mask.parquet",
            "source_quality": staging_root / "quality" / "source_quality_flags.parquet",
            "feature_dictionary": staging_root / "metadata" / "feature_dictionary.csv",
            "source_manifest": staging_root / "metadata" / "source_materialization_manifest.csv",
            "dataset_manifest": staging_root / "metadata" / "dataset_manifest.json",
            "provenance": staging_root / "metadata" / "provenance.json",
            "schema": staging_root / "metadata" / "materialization_schema.json",
            "report": staging_root / "metadata" / "materialization_report.md",
            "audit": staging_root / "metadata" / "materialization_audit.json",
            "profile_datasets": staging_root / "metadata" / "enabled_profile_datasets.csv",
            "profile_features": staging_root / "metadata" / "enabled_profile_features.csv",
            "profile_relations": staging_root / "metadata" / "enabled_profile_relations.csv",
            "profile_json": staging_root / "metadata" / f"{PROFILE_NAME}_profile.json",
            "relation_manifest": staging_root / "relations" / "relation_manifest.json",
            "enabled_relations": staging_root / "relations" / "enabled_relations.csv",
        }

        if crosswalk is not None:
            paths["tract_crosswalk"] = (
                staging_root / "nodes" / "tract_540_to_484_crosswalk.parquet"
            )

        atomic_write_parquet(cohort, paths["tract_cohort"])
        atomic_write_parquet(nodes, paths["tract_nodes"])
        atomic_write_geoparquet(geometries, paths["tract_geometries"])
        if crosswalk is not None:
            atomic_write_parquet(crosswalk, paths["tract_crosswalk"])
        atomic_write_parquet(static, paths["static_features"])
        atomic_write_parquet(snapshots_raw, paths["snapshot_raw"])
        atomic_write_parquet(snapshots_asof, paths["snapshot_asof"])
        atomic_write_parquet(history, paths["history_raw"])
        atomic_write_parquet(lag1, paths["history_lag1"])
        atomic_write_parquet(target, paths["target"])
        atomic_write_parquet(splits, paths["splits"])
        atomic_write_parquet(supervision, paths["supervision"])
        atomic_write_parquet(static_mask, paths["static_mask"])
        atomic_write_parquet(history_mask, paths["history_mask"])
        atomic_write_parquet(lag1_mask, paths["lag1_mask"])
        atomic_write_parquet(snapshot_mask, paths["snapshot_mask"])
        atomic_write_parquet(snapshot_asof_mask, paths["snapshot_asof_mask"])
        atomic_write_parquet(quality_flags, paths["source_quality"])
        atomic_write_csv(feature_dictionary, paths["feature_dictionary"])
        source_manifest = pd.DataFrame([record.as_dict() for record in source_records])
        atomic_write_csv(source_manifest, paths["source_manifest"])
        atomic_write_csv(enabled_datasets_copy, paths["profile_datasets"])
        atomic_write_csv(enabled_features_copy, paths["profile_features"])
        atomic_write_csv(enabled_relations_copy, paths["profile_relations"])
        atomic_write_json(paths["profile_json"], profile)
        atomic_write_json(
            paths["relation_manifest"],
            {
                "schema_version": SCHEMA_VERSION,
                "profile_name": PROFILE_NAME,
                "enabled_relation_count": int(len(enabled_relations)),
                "policy": profile.get("relation_policy"),
                "status": "NO_RELATION_REQUIRED",
                "note": "Stage 02 does not fabricate hydrological or typed-facility relations. They remain optional or adapter-dependent in Stage 01b.",
            },
        )
        atomic_write_csv(enabled_relations_copy, paths["enabled_relations"])

        counts = {
            "tract_count": int(len(cohort)),
            "month_count": int(target["period_month"].nunique()),
            "target_row_count": int(len(target)),
            "split_row_count": int(len(splits)),
            "supervision_row_count": int(len(supervision)),
            "static_feature_count": len(static_feature_columns),
            "history_feature_count": len(history_columns),
            "snapshot_feature_count": len(snapshot_feature_columns),
            "snapshot_raw_row_count": int(len(snapshots_raw)),
            "snapshot_asof_row_count": int(len(snapshots_asof)),
            "lag1_row_count": int(len(lag1)),
            "enabled_dataset_count": int(len(enabled_datasets)),
            "enabled_feature_count": int(len(enabled_features)),
            "enabled_relation_count": int(len(enabled_relations)),
        }

        if len(source_records) != len(enabled_datasets):
            materialized_ids = {record.artifact_id for record in source_records}
            missing_ids = sorted(set(enabled_datasets["artifact_id"].astype(str)) - materialized_ids)
            extra_ids = sorted(materialized_ids - set(enabled_datasets["artifact_id"].astype(str)))
            raise MaterializationError(
                "Not every enabled dataset was represented in the materialization manifest. "
                f"Missing={missing_ids}, extra={extra_ids}."
            )
        if counts["target_row_count"] != args.expected_tracts * args.expected_months:
            raise MaterializationError("Final target row count violates expected complete panel size.")
        if counts["static_feature_count"] + counts["history_feature_count"] + counts["snapshot_feature_count"] != args.expected_enabled_features:
            raise MaterializationError("Final feature partition does not sum to enabled feature count.")

        schema = schema_payload(
            forecast_horizon_months=args.forecast_horizon_months,
            snapshot_release_lag_years=args.snapshot_release_lag_years,
            static_feature_count=counts["static_feature_count"],
            history_feature_count=counts["history_feature_count"],
            snapshot_feature_count=counts["snapshot_feature_count"],
        )
        atomic_write_json(paths["schema"], schema)

        dataset_manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "generated_at_utc": utc_now_iso(),
            "cohort": {
                "tract_count": args.expected_tracts,
                "cohort_source": relative_to_repo(cohort_path, repo_root),
                "cohort_source_sha256": sha256_file(cohort_path),
                "geometry_source": relative_to_repo(geometry_path, repo_root),
                "geometry_source_sha256": sha256_file(geometry_path),
            },
            "counts": counts,
            "sources": [record.as_dict() for record in source_records],
            "outputs": {
                key: relative_to_repo(
                    final_output_path(
                        path,
                        staging_root=staging_root,
                        final_output_root=final_output_root,
                    ),
                    repo_root,
                )
                for key, path in paths.items()
            },
        }
        atomic_write_json(paths["dataset_manifest"], dataset_manifest)

        provenance_features: list[dict[str, Any]] = []
        for _, row in feature_dictionary.iterrows():
            provenance_features.append(
                {
                    "feature_id": row.get("feature_id"),
                    "source_artifact_id": row.get("artifact_id"),
                    "source_path": row.get("source_path"),
                    "source_column": row.get("source_column"),
                    "materialized_table": row.get("materialized_table"),
                    "materialized_column": row.get("materialized_column"),
                    "default_model_input_table": row.get("default_model_input_table"),
                    "default_model_input_column": row.get("default_model_input_column", row.get("materialized_column")),
                    "availability_constraint": row.get("availability_constraint"),
                    "transformation": (
                        "history_cutoff_month_available_by_prediction_origin"
                        if str(row.get("dataset_model_role")) == HISTORY_MODEL_ROLE
                        else (
                            "latest_snapshot_effective_as_of_prediction_origin"
                            if str(row.get("dataset_model_role")) == SNAPSHOT_MODEL_ROLE
                            else "none"
                        )
                    ),
                    "imputation": "none",
                    "scaling": "none",
                }
            )
        provenance = {
            "schema_version": SCHEMA_VERSION,
            "profile_name": PROFILE_NAME,
            "generated_at_utc": utc_now_iso(),
            "stage01b_audit": {
                "path": relative_to_repo(curation_audit_path, repo_root),
                "sha256": sha256_file(curation_audit_path),
                "script_version": curation_audit.get("script", {}).get("version"),
                "script_sha256": curation_audit.get("script", {}).get("sha256"),
            },
            "stage02_script": {
                "name": SCRIPT_NAME,
                "version": SCRIPT_VERSION,
                "path": relative_to_repo(Path(__file__).resolve(), repo_root),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "cohort_filter": "Exact semi-join to frozen Stage 0 cohort; canonical benchmark_tract_index order.",
            "forecast_horizon_months": args.forecast_horizon_months,
            "snapshot_release_lag_years": args.snapshot_release_lag_years,
            "features": provenance_features,
        }
        atomic_write_json(paths["provenance"], provenance)

        report = build_report(
            args=args,
            counts=counts,
            source_records=source_records,
            output_root=final_output_root,
        )
        atomic_write_text(paths["report"], report)

        # Hash all files except the audit, then write the audit last.
        output_records: dict[str, dict[str, Any]] = {}
        for key, path in paths.items():
            if key == "audit":
                continue
            row_count = None
            if path.suffix == ".parquet":
                row_count = len(pd.read_parquet(path))
            elif path.suffix == ".csv":
                row_count = len(pd.read_csv(path, low_memory=False))
            durable_path = final_output_path(
                path,
                staging_root=staging_root,
                final_output_root=final_output_root,
            )
            output_records[key] = output_metadata(
                path,
                row_count,
                recorded_path=relative_to_repo(durable_path, repo_root),
            )

        audit = {
            "schema_version": SCHEMA_VERSION,
            "status": "PASS",
            "generated_at_utc": utc_now_iso(),
            "script": {
                "name": SCRIPT_NAME,
                "version": SCRIPT_VERSION,
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
                "python_version": platform.python_version(),
                "pandas_version": pd.__version__,
                "numpy_version": np.__version__,
                "pyarrow_version": pyarrow.__version__,
                "geopandas_version": gpd.__version__,
            },
            "profile": {
                "name": PROFILE_NAME,
                "stage01b_audit_path": relative_to_repo(curation_audit_path, repo_root),
                "stage01b_audit_sha256": sha256_file(curation_audit_path),
                "enabled_dataset_count": len(enabled_datasets),
                "enabled_feature_count": len(enabled_features),
                "enabled_relation_count": len(enabled_relations),
            },
            "parameters": {
                "forecast_horizon_months": args.forecast_horizon_months,
                "snapshot_release_lag_years": args.snapshot_release_lag_years,
                "expected_tracts": args.expected_tracts,
                "expected_months": args.expected_months,
            },
            "validation": {
                "checks": [
                    "curation_audit_pass",
                    "curated_profile_hashes_match",
                    "enabled_source_hashes_match",
                    "frozen_cohort_exact",
                    "static_sources_exact_484_alignment",
                    "monthly_history_complete_tract_month_panel",
                    "target_complete_and_nonnegative",
                    "split_keys_equal_target_keys",
                    "target_separate_from_feature_tables",
                    "monthly_history_cutoff_before_target_and_available_by_prediction_origin",
                    "snapshot_asof_not_after_prediction_origin",
                    "no_imputation_or_scaling",
                    "output_feature_names_unique",
                    "feature_partition_sums_to_123",
                ],
                "counts": counts,
                "target_separate_from_features": True,
                "same_month_history_exposed_to_default_input": False,
                "snapshot_policy_explicit": True,
                "imputation_applied": False,
                "scaling_applied": False,
            },
            "sources": [record.as_dict() for record in source_records],
            "outputs": output_records,
        }
        atomic_write_json(paths["audit"], audit)

        # Replace the final directory only after every validation and write succeeds.
        backup_root = final_output_root.with_name(f".{final_output_root.name}.previous")
        if backup_root.exists():
            shutil.rmtree(backup_root)
        final_output_root.parent.mkdir(parents=True, exist_ok=True)
        if final_output_root.exists():
            final_output_root.replace(backup_root)
        staging_root.replace(final_output_root)
        if backup_root.exists():
            shutil.rmtree(backup_root)

        # The audit and dataset manifest must reference the durable release,
        # never the process-specific staging directory that no longer exists.
        finalized_audit = read_json(
            final_output_root / "metadata" / "materialization_audit.json"
        )
        for output_key, metadata in finalized_audit.get("outputs", {}).items():
            recorded = str(metadata.get("path", ""))
            if ".stage02-building-" in recorded:
                raise MaterializationError(
                    f"Final audit retained a staging path for {output_key}: {recorded}"
                )
            durable_path = resolve_repo_path(repo_root, recorded)
            if not durable_path.exists():
                raise MaterializationError(
                    f"Final audit path does not exist for {output_key}: {durable_path}"
                )
            observed_hash = sha256_file(durable_path)
            expected_hash = str(metadata.get("sha256", ""))
            if observed_hash != expected_hash:
                raise MaterializationError(
                    f"Final audit hash mismatch for {output_key}: "
                    f"expected {expected_hash}, observed {observed_hash}."
                )

        finalized_manifest = read_json(
            final_output_root / "metadata" / "dataset_manifest.json"
        )
        for output_key, recorded in finalized_manifest.get("outputs", {}).items():
            recorded_text = str(recorded)
            if ".stage02-building-" in recorded_text:
                raise MaterializationError(
                    f"Dataset manifest retained a staging path for {output_key}: "
                    f"{recorded_text}"
                )
            if not resolve_repo_path(repo_root, recorded_text).exists():
                raise MaterializationError(
                    f"Dataset manifest path does not exist for {output_key}: "
                    f"{recorded_text}"
                )

        create_tar_gz(final_output_root, archive_path)
        archive_manifest_path = archive_path.with_name(
            f"{archive_path.name}.manifest.json"
        )
        atomic_write_json(
            archive_manifest_path,
            {
                "schema_version": SCHEMA_VERSION,
                "profile_name": PROFILE_NAME,
                "archive": output_metadata(
                    archive_path,
                    recorded_path=relative_to_repo(archive_path, repo_root),
                ),
                "authoritative_release_audit": relative_to_repo(
                    final_output_root / "metadata" / "materialization_audit.json",
                    repo_root,
                ),
            },
        )

        return read_json(final_output_root / "metadata" / "materialization_audit.json")

    except Exception:
        failure = {
            "schema_version": SCHEMA_VERSION,
            "status": "FAIL",
            "generated_at_utc": utc_now_iso(),
            "script": {
                "name": SCRIPT_NAME,
                "version": SCRIPT_VERSION,
                "path": str(Path(__file__).resolve()),
            },
            "error": {
                "type": type(sys.exc_info()[1]).__name__,
                "message": str(sys.exc_info()[1]),
                "traceback": traceback.format_exc(),
            },
            "staging_root": str(staging_root),
            "preserved_previous_output": final_output_root.exists(),
        }
        failure_path = final_output_root.parent / f"{PROFILE_NAME}_stage02_failure_audit.json"
        atomic_write_json(failure_path, failure)
        if staging_root.exists():
            shutil.rmtree(staging_root)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        audit = run(args)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    counts = audit["validation"]["counts"]
    output_root = resolve_repo_path(args.repo_root.resolve(), args.output_root)
    archive_path = resolve_repo_path(args.repo_root.resolve(), args.archive_path)
    print(
        "PASS: materialized present_prediction_v0 with "
        f"{counts['tract_count']} tracts, {counts['target_row_count']} target rows, "
        f"and {counts['enabled_feature_count']} curated features."
    )
    print(f"Static features:   {counts['static_feature_count']}")
    print(f"History features:  {counts['history_feature_count']}")
    print(f"Snapshot features: {counts['snapshot_feature_count']}")
    print(f"Audit:   {output_root / 'metadata' / 'materialization_audit.json'}")
    print(f"Archive: {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
